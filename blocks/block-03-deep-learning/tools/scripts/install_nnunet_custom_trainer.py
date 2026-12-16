#!/usr/bin/env python3
"""Install custom Block-3 nnU-Net v2 trainer(s) into nnunetv2's variants directory.

Usage on Colab (after `pip install nnunetv2`):
    python blocks/block-03-deep-learning/tools/scripts/install_nnunet_custom_trainer.py

Usage in 0-GPU local tests (no torch/nnunetv2 required):
    python blocks/block-03-deep-learning/tools/scripts/install_nnunet_custom_trainer.py --target-dir /tmp/variants
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
from pathlib import Path
import shutil
from typing import Any

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAINER_NAME = "nnUNetTrainer_500epochs_NBCalib"
DEFAULT_SOURCE_PATH = BLOCK3_ROOT / "tools" / "nnunet_custom" / f"{DEFAULT_TRAINER_NAME}.py"


def resolve_nnunetv2_variants_dir() -> Path:
    """Locate `<nnunetv2>/training/nnUNetTrainer/variants` via importlib without importing torch."""
    spec = importlib.util.find_spec("nnunetv2")
    if spec is None:
        raise RuntimeError("nnunetv2 package is not installed in this Python environment.")
    if spec.submodule_search_locations:
        pkg_root = Path(next(iter(spec.submodule_search_locations)))
    elif spec.origin is not None:
        pkg_root = Path(spec.origin).resolve().parent
    else:
        raise RuntimeError("Could not determine nnunetv2 package root from importlib spec.")

    variants_dir = pkg_root / "training" / "nnUNetTrainer" / "variants"
    if not variants_dir.is_dir():
        raise FileNotFoundError(f"Expected nnunetv2 variants directory not found: {variants_dir}")
    return variants_dir


def _verify_trainer_ast(trainer_path: Path, trainer_name: str) -> None:
    """0-GPU static check that the installed file parses cleanly and defines `trainer_name`."""
    tree = ast.parse(trainer_path.read_text(encoding="utf-8"), filename=str(trainer_path))
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    if trainer_name not in classes:
        raise ValueError(f"Class {trainer_name!r} not found in {trainer_path} (found: {classes})")


def _verify_nnunetv2_discovery(trainer_name: str) -> str:
    """Verify nnunetv2's `recursive_find_python_class` discovers and imports `trainer_name`."""
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    trainer_root = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer"
    cls = recursive_find_python_class(
        str(trainer_root),
        trainer_name,
        current_module="nnunetv2.training.nnUNetTrainer",
    )
    if cls is None or getattr(cls, "__name__", None) != trainer_name:
        raise RuntimeError(
            f"nnunetv2 recursive_find_python_class failed to resolve {trainer_name!r} under {trainer_root}"
        )
    return f"{cls.__module__}.{cls.__name__}"


def install_custom_trainer(
    source_path: Path = DEFAULT_SOURCE_PATH,
    target_dir: Path | None = None,
    trainer_name: str = DEFAULT_TRAINER_NAME,
    verify_nnunet: bool | None = None,
) -> dict[str, Any]:
    """Copy custom trainer module into nnunetv2 variants (or target_dir) and verify discovery."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Custom trainer source file not found: {src}")

    _verify_trainer_ast(src, trainer_name)

    using_default_nnunet = target_dir is None
    dst_dir = resolve_nnunetv2_variants_dir() if using_default_nnunet else Path(target_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / src.name
    shutil.copy2(src, dst_path)
    _verify_trainer_ast(dst_path, trainer_name)

    do_verify_nnunet = using_default_nnunet if verify_nnunet is None else bool(verify_nnunet)
    resolved_fqn: str | None = None
    if do_verify_nnunet:
        resolved_fqn = _verify_nnunetv2_discovery(trainer_name)

    return {
        "trainer_name": trainer_name,
        "source_path": str(src),
        "installed_path": str(dst_path),
        "ast_verified": True,
        "nnunet_discovery_verified": bool(do_verify_nnunet),
        "resolved_class": resolved_fqn,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install Block-3 custom nnU-Net v2 trainer into nnunetv2 variants directory."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Optional target directory override (for 0-GPU local testing without nnunetv2).",
    )
    parser.add_argument("--trainer-name", type=str, default=DEFAULT_TRAINER_NAME)
    parser.add_argument(
        "--skip-nnunet-verify",
        action="store_true",
        help="Skip runtime nnunetv2 recursive_find_python_class import verification.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    verify_nnunet = False if (args.skip_nnunet_verify or args.target_dir is not None) else True
    result = install_custom_trainer(
        source_path=args.source,
        target_dir=args.target_dir,
        trainer_name=args.trainer_name,
        verify_nnunet=verify_nnunet,
    )
    print(f"Installed {result['trainer_name']} -> {result['installed_path']}")
    if result["nnunet_discovery_verified"]:
        print(f"Verified nnUNetv2 discovery: {result['resolved_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
