# ------------------------------------------------------------------------
# COMET3D: detrpose_v2 for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``lr_scheduler: plateau_swa``: stall-driven LR cuts, then cyclic-LR stochastic weight averaging.

No phase depends on the run length (``epochs`` only caps a job):

1. While the monitored metric improves, the LR factor stays constant.
2. After ``plateau_patience`` validations without a new best, the factor is divided by 10 ("the learning rate starts
   from 0.1 and is divided by 10 when the error plateaus": He et al. 2016, "Deep Residual Learning for Image
   Recognition", https://arxiv.org/abs/1512.03385), down to the floor ``min_factor``.
3. Stalled at the floor, training switches to SWA (Zhang et al. 2020, "SWA Object Detection",
   https://arxiv.org/abs/2012.12645): every epoch is one cycle whose LR falls by cosine from the original peak
   (factor 1) to 1/100 of it at each iteration; the weights at each cycle end are averaged with equal weights
   (``RFDETREMACallback``), and the average is the model that is validated and checkpointed.

:class:`~rfdetr.training.callbacks.lr_plateau.PlateauLRScaleCallback` makes the decisions; this module holds the LR
factor and phase, which live in the scheduler state so they survive a resume.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from rfdetr.utilities.logger import get_logger

logger = get_logger()


class PlateauSWALambda:
    """LR factor of ``plateau_swa``: constant factor with stall cuts, then per-epoch cosine cycles from factor 1.

    Args:
        warmup_steps: Linear warmup of a fresh run (no warmup when continuing from another schedule).
        cycle_steps: Steps per SWA cycle (one epoch).
        min_factor: Floor of the factor, and the end of each SWA cycle.
        swa_at_switch: Start SWA at once when resuming from a checkpoint trained with another schedule.

    Examples:
        >>> f = PlateauSWALambda(warmup_steps=10, cycle_steps=5, min_factor=0.01, swa_at_switch=False)
        >>> f(5), f(10), f(500)
        (0.5, 1.0, 1.0)
        >>> f.cut(0.1); f(500)
        0.1
        >>> f.cut(0.1); f.at_floor()
        True
        >>> f.start_swa(500); f(500), f(504), f.is_cycle_end(505), f.cycles_done(510)
        (1.0, 0.01, True, 2)
    """

    def __init__(self, warmup_steps: int, cycle_steps: int, min_factor: float, swa_at_switch: bool) -> None:
        self.warmup_steps = int(warmup_steps)
        self.cycle_steps = max(1, int(cycle_steps))
        self.min_factor = float(min_factor)
        self.swa_at_switch = bool(swa_at_switch)
        self.factor = 1.0
        self.cuts = 0
        self.swa_start: int | None = None

    def __call__(self, current_step: int) -> float:
        if self.in_swa(current_step):
            position = (current_step - self.swa_start) % self.cycle_steps  # type: ignore[operator]
            progress = position / max(1, self.cycle_steps - 1)
            return self.min_factor + (1.0 - self.min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        if current_step < self.warmup_steps:
            return self.factor * current_step / self.warmup_steps
        return max(self.min_factor, self.factor)

    def in_swa(self, step: int) -> bool:
        """Whether ``step`` belongs to the SWA phase."""
        return self.swa_start is not None and step >= self.swa_start

    def at_floor(self) -> bool:
        """Whether a cut can no longer lower the factor."""
        return self.factor <= self.min_factor * (1.0 + 1e-6)

    def cut(self, factor: float) -> None:
        """Multiply the factor by ``factor`` from now on (floored at ``min_factor``)."""
        self.factor = max(self.min_factor, self.factor * float(factor))
        self.cuts += 1

    def start_swa(self, step: int) -> None:
        """Start the SWA cycles at ``step`` (an epoch boundary)."""
        self.swa_start = int(step)

    def cycles_done(self, step: int) -> int:
        """Completed SWA cycles at ``step`` (0 outside SWA)."""
        if not self.in_swa(step):
            return 0
        return (step - self.swa_start) // self.cycle_steps  # type: ignore[operator]

    def is_cycle_end(self, step: int) -> bool:
        """Whether ``step`` completed steps end an SWA cycle (the weights then enter the average)."""
        return self.in_swa(step) and step > self.swa_start and (step - self.swa_start) % self.cycle_steps == 0  # type: ignore[operator]

    def resume(self, stored: dict[str, Any] | None, step: int, factor: float) -> None:
        """Continue from a checkpoint stopped at ``step`` with LR factor ``factor``.

        Args:
            stored: The checkpoint's saved state of its LR lambda (``None`` for a plain function).
            step: Scheduler step of the checkpoint.
            factor: LR factor the checkpoint applied at ``step``.
        """
        if stored is not None and "swa_start" in stored:
            self.factor = max(self.min_factor, float(stored["factor"]))
            self.cuts = int(stored.get("cuts", 0))
            start = stored["swa_start"]
            if start is not None:
                start = int(start)
                stored_cycle = max(1, int(stored["cycle_steps"]))
                # Same cycle length: keep the alignment. Changed: keep the completed cycles, restart at ``step``.
                done = (step - start) // stored_cycle
                self.swa_start = start if stored_cycle == self.cycle_steps else step - done * self.cycle_steps
            return
        # Another schedule (e.g. ``adaptive``): continue at the checkpoint's LR, no warmup.
        self.warmup_steps = 0
        self.factor = max(self.min_factor, min(1.0, float(factor)))
        if self.swa_at_switch:
            self.start_swa(step)


class PlateauSWALR(torch.optim.lr_scheduler.LambdaLR):
    """``LambdaLR`` that resumes :class:`PlateauSWALambda` through :meth:`PlateauSWALambda.resume`.

    ``LambdaLR.load_state_dict`` would copy the checkpoint's lambda attributes over the new ones, which breaks a
    switch from another schedule and a changed cycle length. Here only the step and LRs are restored, then the lambda
    continues from the checkpoint.
    """

    def refresh(self) -> None:
        """Apply the lambda's current factor to the optimizer now (``LambdaLR`` would only do so at its next step).

        Called after the factor or phase changes (a cut, the SWA start, a resume), so the very next optimizer step
        already uses the new LR.
        """
        values: list[float | torch.Tensor] = [
            float(base) * lr_lambda(self.last_epoch) for base, lr_lambda in zip(self.base_lrs, self.lr_lambdas)
        ]
        for group, value in zip(self.optimizer.param_groups, values):
            group["lr"] = value
        self._last_lr = values

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore step / LRs, let each distinct lambda continue from the checkpoint, and apply the resumed LR."""
        state = dict(state_dict)
        stored = list(state.pop("lr_lambdas", None) or [])
        state["lr_lambdas"] = [None] * len(self.lr_lambdas)
        super().load_state_dict(state)
        seen: set[int] = set()
        for index, lr_lambda in enumerate(self.lr_lambdas):
            if id(lr_lambda) in seen or not isinstance(lr_lambda, PlateauSWALambda):
                continue
            seen.add(id(lr_lambda))
            base = float(self.base_lrs[index])
            factor = float(self._last_lr[index]) / base if base > 0 else 0.0
            step = int(self.last_epoch)
            lr_lambda.resume(stored[index] if index < len(stored) else None, step, factor)
            if lr_lambda.in_swa(step):
                logger.info(
                    "plateau_swa resume at step %d: SWA cycle %d (cycle %d steps, LR factor 1 -> %.4g per cycle)",
                    step,
                    lr_lambda.cycles_done(step) + 1,
                    lr_lambda.cycle_steps,
                    lr_lambda.min_factor,
                )
            else:
                logger.info(
                    "plateau_swa resume at step %d: LR factor %.4g (checkpoint %.4g, floor %.4g, %d cuts)",
                    step,
                    lr_lambda(step),
                    factor,
                    lr_lambda.min_factor,
                    lr_lambda.cuts,
                )
        self.refresh()


def find_plateau_swa(trainer: Any) -> tuple[Any, PlateauSWALambda] | None:
    """Return ``(scheduler, lambda)`` of the trainer's ``plateau_swa`` schedule, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> find_plateau_swa(SimpleNamespace(lr_scheduler_configs=[])) is None
        True
    """
    for config in getattr(trainer, "lr_scheduler_configs", None) or []:
        for lr_lambda in getattr(config.scheduler, "lr_lambdas", []):
            if isinstance(lr_lambda, PlateauSWALambda):
                return config.scheduler, lr_lambda
    return None
