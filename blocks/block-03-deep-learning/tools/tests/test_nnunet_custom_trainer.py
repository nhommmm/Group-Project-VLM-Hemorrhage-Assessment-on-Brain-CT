"""0-GPU pure-Python/AST/mock unit tests for Phase 3B-2 custom nnU-Net v2 trainer and installer."""

from __future__ import annotations

import ast
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
import types

import pytest

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
if str(TOOLS_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(TOOLS_SCRIPTS))

from install_nnunet_custom_trainer import (  # noqa: E402
    DEFAULT_SOURCE_PATH,
    DEFAULT_TRAINER_NAME,
    install_custom_trainer,
)


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Class {name!r} not found")


def _find_method(cls_node: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Method {name!r} not found on {cls_node.name}")


def test_nnunet_trainer_500epochs_nbcalib_ast_and_locked_hyperparams() -> None:
    """Verify AST: NO custom __init__, locked hyperparams in initialize() before super().initialize(), 0 test.csv."""
    assert DEFAULT_SOURCE_PATH.is_file()
    src = DEFAULT_SOURCE_PATH.read_text(encoding="utf-8")
    assert "test.csv" not in src

    tree = ast.parse(src, filename=str(DEFAULT_SOURCE_PATH))
    cls_node = _find_class(tree, DEFAULT_TRAINER_NAME)
    base_names = [b.id for b in cls_node.bases if isinstance(b, ast.Name)]
    assert base_names == ["nnUNetTrainer"]

    # MUST NOT override __init__ (prevents nnUNetTrainer my_init_kwargs KeyError: 'args').
    method_names = [node.name for node in cls_node.body if isinstance(node, ast.FunctionDef)]
    assert "__init__" not in method_names
    assert "initialize" in method_names
    assert "get_dataloaders" in method_names
    assert "_build_loss" in method_names

    # Check initialize() sets all 4 hyperparameters BEFORE calling super().initialize().
    init_fn = _find_method(cls_node, "initialize")
    assigned: dict[str, object] = {}
    super_init_idx: int | None = None
    assign_indices: dict[str, int] = {}
    for idx, stmt in enumerate(init_fn.body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                if isinstance(stmt.value, ast.Constant):
                    assigned[tgt.attr] = stmt.value.value
                    assign_indices[tgt.attr] = idx
        elif isinstance(stmt, ast.Expr) and ast.unparse(stmt) == "super().initialize()":
            super_init_idx = idx

    assert super_init_idx is not None
    assert assigned["num_epochs"] == 500
    assert assigned["save_every"] == 25
    assert assigned["oversample_foreground_percent"] == 0.33
    assert assigned["probabilistic_oversampling"] is True
    for key in ("num_epochs", "save_every", "oversample_foreground_percent", "probabilistic_oversampling"):
        assert assign_indices[key] < super_init_idx

    # Check _build_loss delegates to super()._build_loss() and sets weight_ce = 1.5 with assertions.
    loss_fn = _find_method(cls_node, "_build_loss")
    loss_src = ast.unparse(loss_fn)
    assert "super()._build_loss()" in loss_src
    assert "weight_ce = 1.5" in loss_src
    assert "weight_dice == 1.0" in loss_src


def _load_custom_trainer_with_fake_base(monkeypatch: pytest.MonkeyPatch, fake_base_cls: type) -> type:
    """Load nnUNetTrainer_500epochs_NBCalib.py in 0-GPU Python using a mocked nnUNetTrainer base class."""
    pkg_nn = types.ModuleType("nnunetv2")
    pkg_tr = types.ModuleType("nnunetv2.training")
    pkg_tr_dir = types.ModuleType("nnunetv2.training.nnUNetTrainer")
    mod_base = types.ModuleType("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
    mod_base.nnUNetTrainer = fake_base_cls  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "nnunetv2", pkg_nn)
    monkeypatch.setitem(sys.modules, "nnunetv2.training", pkg_tr)
    monkeypatch.setitem(sys.modules, "nnunetv2.training.nnUNetTrainer", pkg_tr_dir)
    monkeypatch.setitem(sys.modules, "nnunetv2.training.nnUNetTrainer.nnUNetTrainer", mod_base)

    spec = importlib.util.spec_from_file_location("test_nbcalib_mod", DEFAULT_SOURCE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, DEFAULT_TRAINER_NAME)


def test_nnunet_trainer_500epochs_nbcalib_my_init_kwargs_initialize_and_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate real nnUNetTrainer my_init_kwargs inspection, pre-super initialize() order, and _build_loss()."""

    class FakeDCAndCELoss:
        def __init__(self, weight_ce: float = 1.0, weight_dice: float = 1.0):
            self.weight_ce = weight_ce
            self.weight_dice = weight_dice

    class FakeDeepSupervisionWrapper:
        def __init__(self, loss):
            self.loss = loss

    class FakeOtherLoss:
        pass

    class FakeScheduler:
        def __init__(self, max_steps: int):
            self.max_steps = max_steps

    class FakeBaseTrainer:
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: str = "cpu"):
            # Exact upstream nnUNetTrainer.__init__ introspection mechanism that breaks if __init__ uses *args/**kwargs!
            self.my_init_kwargs = {}
            for k in inspect.signature(self.__init__).parameters.keys():
                self.my_init_kwargs[k] = locals()[k]
            self.num_epochs = 1000
            self.save_every = 50
            self.oversample_foreground_percent = 0.33
            self.probabilistic_oversampling = False
            self.lr_scheduler = None
            self.loss = None
            self.seen_in_super_init: dict[str, object] = {}
            self._fake_loss_mode = "wrapped"

        def initialize(self):
            # Capture attribute values visible when super().initialize() builds PolyLRScheduler & loss.
            self.seen_in_super_init = {
                "num_epochs": self.num_epochs,
                "save_every": self.save_every,
                "oversample_foreground_percent": self.oversample_foreground_percent,
                "probabilistic_oversampling": self.probabilistic_oversampling,
            }
            self.lr_scheduler = FakeScheduler(max_steps=self.num_epochs)
            self.loss = self._build_loss()

        def _build_loss(self):
            if self._fake_loss_mode == "wrapped":
                return FakeDeepSupervisionWrapper(FakeDCAndCELoss(weight_ce=1.0, weight_dice=1.0))
            if self._fake_loss_mode == "unwrapped":
                return FakeDCAndCELoss(weight_ce=1.0, weight_dice=1.0)
            return FakeDeepSupervisionWrapper(FakeOtherLoss())

    TrainerCls = _load_custom_trainer_with_fake_base(monkeypatch, FakeBaseTrainer)
    # 1. __init__ MUST NOT raise KeyError: 'args' and MUST populate my_init_kwargs cleanly.
    tr = TrainerCls(plans={"p": 1}, configuration="3d_fullres", fold=0, dataset_json={"d": 1}, device="cpu")
    assert tr.my_init_kwargs == {
        "plans": {"p": 1},
        "configuration": "3d_fullres",
        "fold": 0,
        "dataset_json": {"d": 1},
        "device": "cpu",
    }

    # 2. initialize() MUST set all 4 hyperparameters BEFORE super().initialize() builds lr_scheduler & loss.
    tr.initialize()
    assert tr.seen_in_super_init == {
        "num_epochs": 500,
        "save_every": 25,
        "oversample_foreground_percent": 0.33,
        "probabilistic_oversampling": True,
    }
    assert tr.lr_scheduler is not None and tr.lr_scheduler.max_steps == 500
    assert isinstance(tr.loss, FakeDeepSupervisionWrapper)
    assert tr.loss.loss.weight_ce == 1.5
    assert tr.loss.loss.weight_dice == 1.0

    # 3. Unwrapped DC_and_CE_loss -> also sets weight_ce == 1.5 cleanly.
    tr._fake_loss_mode = "unwrapped"
    unwrapped_loss = tr._build_loss()
    assert isinstance(unwrapped_loss, FakeDCAndCELoss)
    assert unwrapped_loss.weight_ce == 1.5
    assert unwrapped_loss.weight_dice == 1.0

    # 4. Unexpected non-DC_and_CE loss -> MUST raise clear RuntimeError!
    tr._fake_loss_mode = "other"
    with pytest.raises(RuntimeError, match="Expected DC_and_CE_loss"):
        tr._build_loss()


def test_nnunet_trainer_500epochs_nbcalib_get_dataloaders_fail_fast_verification(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """get_dataloaders() passes when pre-fork probabilistic oversampling is active, and raises RuntimeError otherwise."""

    class FakeTrainDL:
        def __init__(self, oversample: float = 0.33, probabilistic: bool = True):
            self.oversample_foreground_percent = oversample
            self.get_do_oversample = (
                self._probabilistic_oversampling if probabilistic else self._oversample_last_XX_percent
            )

        def _oversample_last_XX_percent(self, sample_idx: int) -> bool:
            return sample_idx >= 1

        def _probabilistic_oversampling(self, sample_idx: int) -> bool:
            return False

    class FakeBrokenTrainDL:
        def __init__(self):
            self.oversample_foreground_percent = 0.33

    class FakeGeneratorWrapper:
        def __init__(self, gen):
            self.generator = gen

    class FakeDataLoaderWrapper:
        def __init__(self, dl):
            self.data_loader = dl

    class FakeBaseTrainer:
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict):
            self._wrapper_mode = "generator_prob"

        def get_dataloaders(self):
            if self._wrapper_mode == "generator_prob":
                return FakeGeneratorWrapper(FakeTrainDL(0.33, probabilistic=True)), object()
            if self._wrapper_mode == "data_loader_prob":
                return FakeDataLoaderWrapper(FakeTrainDL(0.33, probabilistic=True)), object()
            if self._wrapper_mode == "deterministic_not_passed":
                return FakeGeneratorWrapper(FakeTrainDL(0.33, probabilistic=False)), object()
            return FakeGeneratorWrapper(FakeBrokenTrainDL()), object()

    TrainerCls = _load_custom_trainer_with_fake_base(monkeypatch, FakeBaseTrainer)
    tr = TrainerCls(plans={}, configuration="3d_fullres", fold=0, dataset_json={})

    # 1. Wrapper exposing .generator with pre-fork _probabilistic_oversampling -> PASS & log.
    tr._wrapper_mode = "generator_prob"
    mt_tr, _ = tr.get_dataloaders()
    assert mt_tr.generator.get_do_oversample == mt_tr.generator._probabilistic_oversampling
    assert "[NBCalib] Train dataloader verified: oversample_foreground_percent=0.33, probabilistic_oversampling=True" in capsys.readouterr().out

    # 2. Wrapper exposing .data_loader with pre-fork _probabilistic_oversampling -> PASS & log.
    tr._wrapper_mode = "data_loader_prob"
    mt_tr2, _ = tr.get_dataloaders()
    assert mt_tr2.data_loader.get_do_oversample == mt_tr2.data_loader._probabilistic_oversampling
    assert "[NBCalib] Train dataloader verified: oversample_foreground_percent=0.33, probabilistic_oversampling=True" in capsys.readouterr().out

    # 3. Deterministic _oversample_last_XX_percent still active -> MUST fail-fast with RuntimeError (no post-fork mutation!).
    tr._wrapper_mode = "deterministic_not_passed"
    with pytest.raises(RuntimeError, match="before forking workers"):
        tr.get_dataloaders()

    # 4. Dataloader missing _probabilistic_oversampling -> MUST fail-fast with RuntimeError!
    tr._wrapper_mode = "broken"
    with pytest.raises(RuntimeError, match="_probabilistic_oversampling"):
        tr.get_dataloaders()


def test_install_nnunet_custom_trainer_target_dir_0gpu(tmp_path: Path) -> None:
    """install_nnunet_custom_trainer.py copies cleanly into --target-dir with 0 torch/nnunetv2 required."""
    api_dir = tmp_path / "variants_api"
    res = install_custom_trainer(target_dir=api_dir)
    installed_api = Path(res["installed_path"])
    assert installed_api == api_dir / f"{DEFAULT_TRAINER_NAME}.py"
    assert installed_api.is_file()
    assert installed_api.read_bytes() == DEFAULT_SOURCE_PATH.read_bytes()
    assert res["ast_verified"] is True
    assert res["nnunet_discovery_verified"] is False

    # Also test CLI invocation end-to-end via subprocess in 0-GPU venv.
    cli_dir = tmp_path / "variants_cli"
    script_path = TOOLS_SCRIPTS / "install_nnunet_custom_trainer.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--target-dir", str(cli_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    installed_cli = cli_dir / f"{DEFAULT_TRAINER_NAME}.py"
    assert installed_cli.is_file()
    assert installed_cli.read_bytes() == DEFAULT_SOURCE_PATH.read_bytes()
    assert DEFAULT_TRAINER_NAME in proc.stdout
