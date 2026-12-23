# ------------------------------------------------------------------------
# COMET3D: detrpose_v2 for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Plateau-triggered LR decay (``adaptive``, ``flat_cosine``) or LR cut / SWA switch / stop (``plateau_swa``)."""

from __future__ import annotations

import math
from typing import Any

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

from rfdetr.training.plateau_swa import PlateauSWALambda, find_plateau_swa
from rfdetr.utilities.logger import get_logger

logger = get_logger()


class PlateauLRScaleCallback(Callback):
    """Lower the LR scale by ``factor`` after ``patience`` validations without improvement.

    ``adaptive``: the scale moves smoothly (half cosine over ``transition_epochs``). ``flat_cosine``: the multiplier
    of the warmup → flat → cosine curve drops at once. ``plateau_swa`` (see :mod:`rfdetr.training.plateau_swa`): the
    LR factor is multiplied by ``factor`` at once; stalled at its floor, training switches to SWA cycles; in SWA, the
    run stops once at least ``swa_min_cycles`` cycles are averaged and the metric has stalled for ``patience``
    validations. Under ``plateau_swa`` the patience is counted afresh at each job start (the best value is kept).
    Improvement means the monitored value rose by more than ``min_delta`` over the best seen so far. Validations
    where the metric is absent (``eval_interval``) are skipped.

    COMET3D: with ``part_monitors`` a validation is a stall only when neither the monitored value nor any of these
    part metrics rose by more than ``min_delta`` over its own best. A run whose hands or face still rise while the
    whole-body score is flat keeps its LR (run comet2d_HD_1032, 2026-12-23: hands set a new best at every epoch
    from 12 to 16 and the whole-body-only rule cut the LR at epoch 17).

    Args:
        monitor: Metric key in ``trainer.callback_metrics`` (higher is better).
        patience: Validations without improvement before a drop.
        factor: Multiplier applied per drop.
        min_scale: Floor of the accumulated scale.
        min_delta: Minimum increase that counts as improvement.
        transition_epochs: ``adaptive`` only: length of the smooth scale transition.
        swa_min_cycles: ``plateau_swa`` only: SWA cycles averaged before the run may stop.
        part_monitors: COMET3D. More metric keys (higher is better) whose new best also counts as improvement;
            keys absent from ``trainer.callback_metrics`` are skipped.

    Examples:
        >>> cb = PlateauLRScaleCallback("val/ema_keypoint_map_weighted", patience=4)
        >>> cb.state_dict()["wait"]
        0
        >>> PlateauLRScaleCallback("val/m", patience=4, part_monitors=("val/m_face",)).part_monitors
        ('val/m_face',)
    """

    def __init__(
        self,
        monitor: str,
        patience: int,
        factor: float = 0.3,
        min_scale: float = 0.01,
        min_delta: float = 0.001,
        transition_epochs: float = 3.0,
        swa_min_cycles: int = 12,
        part_monitors: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.transition_epochs = float(transition_epochs)
        self.monitor = monitor
        self.patience = int(patience)
        self.factor = float(factor)
        self.min_scale = float(min_scale)
        self.min_delta = float(min_delta)
        self.swa_min_cycles = int(swa_min_cycles)
        self.part_monitors = tuple(part_monitors)
        self.best = -math.inf
        self.best_parts: dict[str, float] = {}
        self.wait = 0

    def _parts_improved(self, trainer: pl.Trainer) -> list[str]:
        """Update the best of every part metric present; return the keys that rose by more than ``min_delta``."""
        improved = []
        for key in self.part_monitors:
            value = trainer.callback_metrics.get(key)
            if value is None or not math.isfinite(float(value)):
                continue
            if float(value) > self.best_parts.get(key, -math.inf) + self.min_delta:
                self.best_parts[key] = float(value)
                improved.append(key)
        return improved

    def _lambdas(self, trainer: pl.Trainer) -> list[tuple[Any, Any]]:
        """Distinct managed LR lambdas (``LambdaLR`` repeats one lambda object per parameter group)."""
        from rfdetr.training.module_model import AdaptiveDecayLambda, FlatCosineLambda

        found = []
        seen: set[int] = set()
        for config in trainer.lr_scheduler_configs:
            for lr_lambda in getattr(config.scheduler, "lr_lambdas", []):
                if isinstance(lr_lambda, (FlatCosineLambda, AdaptiveDecayLambda)):
                    if id(lr_lambda) not in seen:
                        seen.add(id(lr_lambda))
                        found.append((config.scheduler, lr_lambda))
        return found

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """``plateau_swa``: count the patience afresh from the start of each job (the best value is kept)."""
        if find_plateau_swa(trainer) is not None:
            self.wait = 0

    def _act_plateau_swa(self, trainer: pl.Trainer, scheduler: Any, lr_lambda: PlateauSWALambda) -> None:
        """After a validation without a new best: cut the LR, switch to SWA at the floor, or stop a stalled SWA."""
        step = int(scheduler.last_epoch)
        if lr_lambda.in_swa(step):
            cycles = lr_lambda.cycles_done(step)
            if self.wait >= self.patience and cycles >= self.swa_min_cycles:
                trainer.should_stop = True
                logger.info(
                    "%s has not improved for %d validations after %d SWA cycles (best %.4f): stopping",
                    self.monitor,
                    self.wait,
                    cycles,
                    self.best,
                )
            return
        if self.wait < self.patience:
            return
        self.wait = 0
        before = lr_lambda(step)
        if lr_lambda.at_floor():
            lr_lambda.start_swa(step)
            scheduler.refresh()
            logger.info(
                "%s has not improved for %d validations at the LR floor (best %.4f): SWA from step %d, one cosine LR "
                "cycle per epoch (factor 1 -> %.4g), cycle-end weights averaged",
                self.monitor,
                self.patience,
                self.best,
                step,
                lr_lambda.min_factor,
            )
            return
        lr_lambda.cut(self.factor)
        scheduler.refresh()
        logger.info(
            "%s has not improved for %d validations (best %.4f): LR factor %.4g -> %.4g (cut %d)",
            self.monitor,
            self.patience,
            self.best,
            before,
            lr_lambda(step),
            lr_lambda.cuts,
        )

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Update the patience counter and drop the LR scale when it runs out."""
        if trainer.sanity_checking or self.patience <= 0:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        current = float(value)
        parts_improved = self._parts_improved(trainer)  # every part's best is updated, whatever the monitor did
        if current > self.best + self.min_delta:
            self.best = current
            self.wait = 0
            return
        if parts_improved:
            self.wait = 0
            return
        self.wait += 1
        plateau_swa = find_plateau_swa(trainer)
        if plateau_swa is not None:
            scheduler, swa_lambda = plateau_swa
            self._act_plateau_swa(trainer, scheduler, swa_lambda)
            return
        if self.wait < self.patience:
            return
        self.wait = 0
        from rfdetr.training.module_model import AdaptiveDecayLambda

        for scheduler, lr_lambda in self._lambdas(trainer):
            if isinstance(lr_lambda, AdaptiveDecayLambda):
                step = int(scheduler.last_epoch)
                before = lr_lambda.scale(step)
                lr_lambda.begin_decay(
                    step,
                    self.factor,
                    int(self.transition_epochs * lr_lambda.steps_per_epoch),
                    self.min_scale,
                )
                logger.info(
                    "%s has not improved for %d validations (best %.4f): LR scale %.4g -> %.4g over %.1f epochs",
                    self.monitor,
                    self.patience,
                    self.best,
                    before,
                    lr_lambda.scale_to,
                    self.transition_epochs,
                )
                continue
            new_scale = max(self.min_scale, lr_lambda.scale * self.factor)
            if new_scale < lr_lambda.scale:
                logger.info(
                    "%s has not improved for %d validations (best %.4f): LR scale %.4g -> %.4g",
                    self.monitor,
                    self.patience,
                    self.best,
                    lr_lambda.scale,
                    new_scale,
                )
                lr_lambda.scale = new_scale

    def state_dict(self) -> dict[str, Any]:
        """Persist the patience state (the scale itself lives in the scheduler state)."""
        return {"best": self.best, "wait": self.wait, "best_parts": dict(self.best_parts)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the patience state."""
        self.best = float(state_dict.get("best", -math.inf))
        self.wait = int(state_dict.get("wait", 0))
        self.best_parts = {str(k): float(v) for k, v in state_dict.get("best_parts", {}).items()}
