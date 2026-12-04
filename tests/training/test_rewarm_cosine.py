# ------------------------------------------------------------------------
# COMET3D: detrpose_v2 for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``lr_scheduler: rewarm_cosine``: curve, resume / schedule switch, and stall-triggered re-warm."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from rfdetr.config import TrainConfig
from rfdetr.training.callbacks.lr_plateau import PlateauLRScaleCallback
from rfdetr.training.module_model import AdaptiveDecayLambda, RewarmCosineLambda, RewarmCosineLR

BASE_LR = 1e-3


def _optimizer(groups: int = 2) -> torch.optim.Optimizer:
    """SGD over ``groups`` one-parameter groups with LR ``BASE_LR``.

    Examples:
        >>> len(_optimizer(3).param_groups)
        3
    """
    return torch.optim.SGD([{"params": [torch.nn.Parameter(torch.zeros(1))]} for _ in range(groups)], lr=BASE_LR)


def _rewarm(total: int, warmup: int = 10, rewarm_at_switch: bool = False, max_rewarms: int = 1) -> RewarmCosineLR:
    """``rewarm_cosine`` scheduler with floor 0.01 and a 10 % re-warm.

    Examples:
        >>> _rewarm(100).lr_lambdas[0].total_steps
        100
    """
    lr_lambda = RewarmCosineLambda(warmup, total, 0.01, 0.1, max_rewarms, rewarm_at_switch)
    return RewarmCosineLR(_optimizer(), lr_lambda=lr_lambda)


def _run(scheduler: torch.optim.lr_scheduler.LRScheduler, steps: int) -> list[float]:
    """Step ``scheduler`` ``steps`` times and return the LR factor of group 0 after each step.

    Examples:
        >>> len(_run(_rewarm(100), 5))
        5
    """
    factors = []
    for _ in range(steps):
        scheduler.optimizer.step()
        scheduler.step()
        factors.append(scheduler.get_last_lr()[0] / BASE_LR)
    return factors


def _adaptive_state(steps: int) -> dict:
    """State dict of an ``adaptive`` LambdaLR after ``steps`` steps (half-life 50 steps, floor 0.01).

    Examples:
        >>> _adaptive_state(5)["last_epoch"]
        5
    """
    scheduler = torch.optim.lr_scheduler.LambdaLR(_optimizer(), AdaptiveDecayLambda(10, 1, 50, 0.01))
    _run(scheduler, steps)
    return scheduler.state_dict()


class TestCurve:
    def test_fresh_run_is_warmup_then_cosine_to_floor_at_end(self) -> None:
        factors = _run(_rewarm(100), 120)
        assert factors[4] == pytest.approx(0.5)
        assert factors[9] == pytest.approx(1.0)
        assert factors[54] == pytest.approx(0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 45 / 90)))
        assert factors[99] == pytest.approx(0.01)
        assert factors[119] == pytest.approx(0.01)

    def test_cosine_is_monotonic_after_warmup(self) -> None:
        factors = _run(_rewarm(100), 100)[9:]
        assert all(a >= b for a, b in zip(factors, factors[1:]))


class TestSwitchFromAdaptive:
    def test_continues_from_the_checkpoint_lr_without_a_jump(self) -> None:
        state = _adaptive_state(60)
        old = state["_last_lr"][0] / BASE_LR
        scheduler = _rewarm(200)
        scheduler.load_state_dict(state)
        factors = _run(scheduler, 140)
        assert factors[0] == pytest.approx(old, rel=1e-3)
        assert all(a >= b for a, b in zip(factors, factors[1:]))
        assert factors[-1] == pytest.approx(0.01)
        assert scheduler.lr_lambdas[0].rewarms == 0

    def test_rewarm_at_switch_ramps_to_peak_over_the_fraction_of_remaining_steps(self) -> None:
        scheduler = _rewarm(200, rewarm_at_switch=True)
        scheduler.load_state_dict(_adaptive_state(100))
        factors = _run(scheduler, 100)
        # 10 % of the 100 remaining steps: peak at step 110, floor at 200.
        assert factors[9] == pytest.approx(1.0)
        assert max(factors) == pytest.approx(1.0)
        assert factors[-1] == pytest.approx(0.01)
        assert scheduler.lr_lambdas[0].rewarms == 1

    def test_restores_step_and_base_lrs(self) -> None:
        scheduler = _rewarm(200)
        scheduler.load_state_dict(_adaptive_state(60))
        assert scheduler.last_epoch == 60
        assert scheduler.base_lrs == [BASE_LR, BASE_LR]


class TestResumeSameSchedule:
    def test_same_budget_resumes_the_identical_curve(self) -> None:
        reference = _run(_rewarm(100, rewarm_at_switch=True), 100)
        first = _rewarm(100, rewarm_at_switch=True)
        _run(first, 40)
        second = _rewarm(100, rewarm_at_switch=True)
        second.load_state_dict(first.state_dict())
        assert _run(second, 60) == pytest.approx(reference[40:])

    def test_new_budget_continues_from_current_lr_to_new_end(self) -> None:
        first = _rewarm(100)
        _run(first, 40)
        old = first.get_last_lr()[0] / BASE_LR
        second = _rewarm(150)
        second.load_state_dict(first.state_dict())
        factors = _run(second, 110)
        assert factors[0] == pytest.approx(old, rel=1e-3)
        assert factors[109] == pytest.approx(0.01)
        assert factors[59] > 0.01

    def test_resume_inside_a_rewarm_finishes_it(self) -> None:
        first = _rewarm(200)
        _run(first, 100)
        first.lr_lambdas[0].rewarm(100)  # 10 steps: peak at 110
        _run(first, 5)
        second = _rewarm(300)
        second.load_state_dict(first.state_dict())
        factors = _run(second, 195)
        assert factors[4] == pytest.approx(1.0)
        assert factors[-1] == pytest.approx(0.01)
        assert second.lr_lambdas[0].rewarms == 1


class TestRewarmLimit:
    def test_no_rewarm_once_used(self) -> None:
        lr_lambda = RewarmCosineLambda(10, 100, 0.01, 0.1, 1, False)
        lr_lambda.rewarm(50)
        assert not lr_lambda.can_rewarm(60)

    def test_no_rewarm_past_the_end(self) -> None:
        assert not RewarmCosineLambda(10, 100, 0.01, 0.1, 1, False).can_rewarm(100)


def _trainer(scheduler: torch.optim.lr_scheduler.LRScheduler, value: float) -> SimpleNamespace:
    """Minimal trainer for ``PlateauLRScaleCallback.on_validation_end``.

    Examples:
        >>> _trainer(_rewarm(10), 0.5).callback_metrics["m"]
        tensor(0.5000)
    """
    return SimpleNamespace(
        sanity_checking=False,
        callback_metrics={"m": torch.tensor(value)},
        lr_scheduler_configs=[SimpleNamespace(scheduler=scheduler)],
    )


class TestStallRewarm:
    def test_stall_rewarms_once_with_shared_lambda_across_groups(self) -> None:
        scheduler = _rewarm(200)
        _run(scheduler, 100)
        callback = PlateauLRScaleCallback("m", patience=2, min_delta=0.0)
        for value in (0.5, 0.5, 0.5):
            callback.on_validation_end(_trainer(scheduler, value), None)
        lr_lambda = scheduler.lr_lambdas[0]
        assert lr_lambda.rewarms == 1
        assert lr_lambda.decay_step == 110
        assert _run(scheduler, 10)[-1] == pytest.approx(1.0)

    def test_second_stall_is_ignored_when_rewarms_are_used(self) -> None:
        scheduler = _rewarm(300)
        _run(scheduler, 100)
        callback = PlateauLRScaleCallback("m", patience=1, min_delta=0.0)
        for value in (0.5, 0.5, 0.5, 0.5):
            callback.on_validation_end(_trainer(scheduler, value), None)
        assert scheduler.lr_lambdas[0].rewarms == 1


class TestConfig:
    def test_accepts_rewarm_kwargs(self) -> None:
        config = TrainConfig(
            dataset_dir="/tmp",
            lr_scheduler="rewarm_cosine",
            lr_scheduler_kwargs={"rewarm_at_switch": True, "rewarm_warmup_fraction": 0.01, "max_rewarms": 1},
        )
        assert config.lr_scheduler == "rewarm_cosine"

    def test_rejects_unknown_kwarg(self) -> None:
        with pytest.raises(ValueError, match="accepts only"):
            TrainConfig(dataset_dir="/tmp", lr_scheduler="rewarm_cosine", lr_scheduler_kwargs={"rewarm_peak": 2})
