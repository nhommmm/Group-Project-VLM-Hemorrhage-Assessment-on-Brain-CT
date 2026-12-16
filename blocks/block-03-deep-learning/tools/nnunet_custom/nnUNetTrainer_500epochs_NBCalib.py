"""Custom nnU-Net v2 trainer for Phase 3B-2: 500 epochs from scratch with NB80 FP calibration.

Design locked for Phase 3B-2 (0 resume from nnUNetTrainer_250epochs — strictly train FROM SCRATCH):
- Inherits nnUNetTrainer.__init__ verbatim (NO custom __init__) so nnUNetTrainer's
  `inspect.signature(self.__init__)` -> `self.my_init_kwargs` matches `locals()` 100% across all
  nnunetv2 versions (prevents `KeyError: 'args'`).
- Overrides initialize(self) to set locked hyperparameters BEFORE `super().initialize()`:
  * num_epochs = 500 (PolyLRScheduler receives max_steps = 500 cleanly)
  * save_every = 25 (halves checkpoint-loss risk on Colab Pro disconnects)
  * oversample_foreground_percent = 0.33 (preserves rare EDH sampling)
  * probabilistic_oversampling = True (allows all-normal NB250 batches instead of hard 50% FG lock)
- Overrides get_dataloaders(self): fail-fast verifies (without post-fork mutation) that
  super().get_dataloaders() already wired `probabilistic_oversampling=True` BEFORE calling
  `next(mt_gen_train)` / forking workers (`dl_tr.get_do_oversample == dl_tr._probabilistic_oversampling`)
  and `oversample_foreground_percent == 0.33`, raising RuntimeError otherwise.
- Overrides _build_loss(self): delegates to super()._build_loss() to preserve upstream
  MemoryEfficientSoftDiceLoss, ddp, ignore_label, torch.compile, and DeepSupervisionWrapper,
  then sets base_loss.weight_ce = 1.5 with strict assertions (weight_ce == 1.5, weight_dice == 1.0).
"""

from __future__ import annotations

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_500epochs_NBCalib(nnUNetTrainer):
    """500-epoch from-scratch nnUNetTrainer with probabilistic oversampling and weight_ce=1.5."""

    def initialize(self):
        self.num_epochs = 500
        self.save_every = 25
        self.oversample_foreground_percent = 0.33
        self.probabilistic_oversampling = True
        super().initialize()

    def get_dataloaders(self):
        mt_gen_train, mt_gen_val = super().get_dataloaders()
        dl_tr = getattr(mt_gen_train, "generator", getattr(mt_gen_train, "data_loader", mt_gen_train))
        if not hasattr(dl_tr, "_probabilistic_oversampling"):
            raise RuntimeError(
                f"Train dataloader {type(dl_tr).__name__} lacks '_probabilistic_oversampling'; "
                "cannot verify probabilistic foreground oversampling."
            )
        if getattr(dl_tr, "get_do_oversample", None) != dl_tr._probabilistic_oversampling:
            raise RuntimeError(
                "Fail-fast: super().get_dataloaders() did not pass probabilistic_oversampling=True "
                f"before forking workers (dl_tr.get_do_oversample={getattr(dl_tr, 'get_do_oversample', None)!r} "
                f"!= {dl_tr._probabilistic_oversampling!r}). Refusing silent post-fork mutation."
            )
        assert abs(float(dl_tr.oversample_foreground_percent) - 0.33) < 1e-9, (
            f"Expected dl_tr.oversample_foreground_percent == 0.33, got {dl_tr.oversample_foreground_percent}"
        )
        print(
            "[NBCalib] Train dataloader verified: oversample_foreground_percent=0.33, "
            "probabilistic_oversampling=True",
            flush=True,
        )
        return mt_gen_train, mt_gen_val

    def _build_loss(self):
        loss = super()._build_loss()
        base_loss = loss.loss if hasattr(loss, "loss") else loss
        if not (hasattr(base_loss, "weight_ce") and hasattr(base_loss, "weight_dice")):
            raise RuntimeError(
                f"Expected DC_and_CE_loss with weight_ce/weight_dice attributes, got {type(base_loss).__name__}"
            )
        base_loss.weight_ce = 1.5
        assert base_loss.weight_ce == 1.5, f"Expected weight_ce == 1.5, got {base_loss.weight_ce}"
        assert base_loss.weight_dice == 1.0, f"Expected weight_dice == 1.0, got {base_loss.weight_dice}"
        return loss
