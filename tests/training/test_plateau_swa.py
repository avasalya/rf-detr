# ------------------------------------------------------------------------
# COMET3D: detrpose_v2 for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``lr_scheduler: plateau_swa``: LR curve, resume, stall decisions, SWA averaging, and real Lightning runs."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import pytorch_lightning as pl
import torch
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, TensorDataset

from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr.training import build_trainer
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.callbacks.lr_plateau import PlateauLRScaleCallback
from rfdetr.training.module_model import AdaptiveDecayLambda, _build_managed_scheduler
from rfdetr.training.plateau_swa import PlateauSWALambda, PlateauSWALR

BASE_LR = 0.1
FLOOR = 0.01
STEPS = 4  # optimizer steps per epoch in the Lightning runs (= SWA cycle length)
MONITOR = "val/ema_m"


def _cycle_factor(position: int, cycle_steps: int = STEPS) -> float:
    """Expected SWA factor at ``position`` within a cycle (cosine from 1 to ``FLOOR`` over the cycle's steps).

    Examples:
        >>> _cycle_factor(0), _cycle_factor(3)
        (1.0, 0.01)
    """
    return FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * position / (cycle_steps - 1)))


def _optimizer(groups: int = 2) -> torch.optim.Optimizer:
    """SGD over ``groups`` one-parameter groups with LR ``BASE_LR``.

    Examples:
        >>> len(_optimizer(3).param_groups)
        3
    """
    return torch.optim.SGD([{"params": [torch.nn.Parameter(torch.zeros(1))]} for _ in range(groups)], lr=BASE_LR)


def _scheduler(cycle_steps: int = 10, warmup: int = 0, swa_at_switch: bool = False) -> PlateauSWALR:
    """``plateau_swa`` scheduler (floor ``FLOOR``) over two parameter groups sharing one lambda.

    Examples:
        >>> _scheduler(cycle_steps=7).lr_lambdas[0].cycle_steps
        7
    """
    lr_lambda = PlateauSWALambda(warmup, cycle_steps, FLOOR, swa_at_switch)
    return PlateauSWALR(_optimizer(), lr_lambda=lr_lambda)


def _run(scheduler: torch.optim.lr_scheduler.LRScheduler, steps: int) -> list[float]:
    """Step ``scheduler`` ``steps`` times; return the LR factor of group 0 used by each step.

    Examples:
        >>> _run(_scheduler(), 2)
        [1.0, 1.0]
    """
    factors = []
    for _ in range(steps):
        factors.append(scheduler.get_last_lr()[0] / BASE_LR)
        scheduler.optimizer.step()
        scheduler.step()
    return factors


def _adaptive_state(steps: int) -> dict[str, Any]:
    """State dict of an ``adaptive`` LambdaLR after ``steps`` steps (half-life 50 steps, floor 0.01).

    Examples:
        >>> _adaptive_state(5)["last_epoch"]
        5
    """
    scheduler = torch.optim.lr_scheduler.LambdaLR(_optimizer(), AdaptiveDecayLambda(10, 1, 50, 0.01))
    _run(scheduler, steps)
    return scheduler.state_dict()


class TestCurve:
    def test_fresh_run_warms_up_then_holds_the_peak(self) -> None:
        assert _run(_scheduler(warmup=4), 6) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0, 1.0])

    def test_cut_applies_from_the_next_step(self) -> None:
        scheduler = _scheduler()
        _run(scheduler, 3)
        scheduler.lr_lambdas[0].cut(0.1)
        scheduler.refresh()
        assert _run(scheduler, 2) == pytest.approx([0.1, 0.1])

    def test_refresh_sets_every_group(self) -> None:
        scheduler = _scheduler()
        scheduler.lr_lambdas[0].cut(0.1)
        scheduler.refresh()
        assert [group["lr"] for group in scheduler.optimizer.param_groups] == pytest.approx([0.01, 0.01])

    def test_cuts_stop_at_the_floor(self) -> None:
        lr_lambda = PlateauSWALambda(0, 10, FLOOR, False)
        for _ in range(3):
            lr_lambda.cut(0.1)
        assert (lr_lambda(0), lr_lambda.at_floor(), lr_lambda.cuts) == (FLOOR, True, 3)

    def test_swa_cycles_restart_at_the_peak_every_cycle(self) -> None:
        scheduler = _scheduler(cycle_steps=STEPS)
        _run(scheduler, 5)
        scheduler.lr_lambdas[0].start_swa(5)
        expected = [_cycle_factor(position) for position in range(STEPS)] * 2
        assert _run(scheduler, 2 * STEPS) == pytest.approx(expected)

    def test_cycle_bookkeeping(self) -> None:
        lr_lambda = PlateauSWALambda(0, STEPS, FLOOR, False)
        lr_lambda.start_swa(8)
        ends = [step for step in range(30) if lr_lambda.is_cycle_end(step)]
        assert (ends, lr_lambda.cycles_done(15), lr_lambda.cycles_done(7)) == ([12, 16, 20, 24, 28], 1, 0)


class TestResume:
    def test_switch_from_adaptive_continues_at_the_checkpoint_lr(self) -> None:
        state = _adaptive_state(60)
        scheduler = _scheduler(warmup=100)
        scheduler.load_state_dict(state)
        expected = state["_last_lr"][0] / BASE_LR
        assert _run(scheduler, 3) == pytest.approx([expected] * 3)

    def test_switch_from_adaptive_restores_step_and_base_lrs(self) -> None:
        scheduler = _scheduler()
        scheduler.load_state_dict(_adaptive_state(60))
        assert (scheduler.last_epoch, scheduler.base_lrs) == (60, [BASE_LR, BASE_LR])

    def test_swa_at_switch_starts_cycles_at_the_checkpoint_step(self) -> None:
        scheduler = _scheduler(cycle_steps=STEPS, swa_at_switch=True)
        scheduler.load_state_dict(_adaptive_state(60))
        assert _run(scheduler, STEPS) == pytest.approx([_cycle_factor(position) for position in range(STEPS)])

    def test_same_schedule_keeps_the_cut_factor(self) -> None:
        first = _scheduler()
        _run(first, 5)
        first.lr_lambdas[0].cut(0.1)
        second = _scheduler()
        second.load_state_dict(first.state_dict())
        assert (_run(second, 2), second.lr_lambdas[0].cuts) == (pytest.approx([0.1, 0.1]), 1)

    def test_same_schedule_mid_swa_continues_the_identical_cycles(self) -> None:
        first = _scheduler(cycle_steps=STEPS)
        _run(first, 8)
        first.lr_lambdas[0].start_swa(8)
        _run(first, 6)
        second = _scheduler(cycle_steps=STEPS)
        second.load_state_dict(first.state_dict())
        assert _run(second, 6) == pytest.approx(_run(first, 6))

    def test_changed_cycle_length_keeps_completed_cycles(self) -> None:
        first = _scheduler(cycle_steps=STEPS)
        first.lr_lambdas[0].start_swa(0)
        _run(first, 3 * STEPS)
        second = _scheduler(cycle_steps=2 * STEPS)
        second.load_state_dict(first.state_dict())
        lr_lambda = second.lr_lambdas[0]
        assert (lr_lambda.cycles_done(3 * STEPS), lr_lambda(3 * STEPS)) == (3, 1.0)


def _stall_trainer(scheduler: PlateauSWALR, value: float) -> SimpleNamespace:
    """Minimal trainer for ``PlateauLRScaleCallback.on_validation_end``.

    Examples:
        >>> float(_stall_trainer(_scheduler(), 0.5).callback_metrics[MONITOR])
        0.5
    """
    return SimpleNamespace(
        sanity_checking=False,
        should_stop=False,
        callback_metrics={MONITOR: torch.tensor(value)},
        lr_scheduler_configs=[SimpleNamespace(scheduler=scheduler)],
    )


def _validate(callback: PlateauLRScaleCallback, scheduler: PlateauSWALR, values: list[float]) -> SimpleNamespace:
    """Report one validation per value, stepping ``scheduler`` one cycle in between; return the last trainer.

    Examples:
        >>> cb = PlateauLRScaleCallback(MONITOR, patience=5, min_delta=0.0)
        >>> _validate(cb, _scheduler(), [0.5, 0.5]).should_stop, cb.wait
        (False, 1)
    """
    trainer = _stall_trainer(scheduler, values[0])
    for value in values:
        _run(scheduler, scheduler.lr_lambdas[0].cycle_steps)
        trainer.callback_metrics[MONITOR] = torch.tensor(value)
        callback.on_validation_end(trainer, None)
    return trainer


def _callback(patience: int = 2, swa_min_cycles: int = 3) -> PlateauLRScaleCallback:
    """Stall callback as ``build_trainer`` makes it for ``plateau_swa`` (cut x0.1, no min_delta).

    Examples:
        >>> _callback().factor
        0.1
    """
    return PlateauLRScaleCallback(MONITOR, patience=patience, factor=0.1, min_delta=0.0, swa_min_cycles=swa_min_cycles)


class TestStallDecisions:
    def test_two_stalls_cut_the_lr_by_ten(self) -> None:
        scheduler = _scheduler()
        _validate(_callback(), scheduler, [0.5, 0.5, 0.5])
        assert scheduler.lr_lambdas[0].factor == pytest.approx(0.1)

    def test_stalls_at_the_floor_start_swa(self) -> None:
        scheduler = _scheduler()
        _validate(_callback(), scheduler, [0.5] * 7)
        lr_lambda = scheduler.lr_lambdas[0]
        assert (lr_lambda.cuts, lr_lambda.swa_start) == (2, 70)

    def test_one_stall_changes_nothing(self) -> None:
        scheduler = _scheduler()
        _validate(_callback(), scheduler, [0.5, 0.5])
        assert (scheduler.lr_lambdas[0].factor, scheduler.lr_lambdas[0].cuts) == (1.0, 0)

    def test_new_best_resets_the_counter(self) -> None:
        callback = _callback()
        scheduler = _scheduler()
        _validate(callback, scheduler, [0.5, 0.5, 0.6, 0.6])
        assert (scheduler.lr_lambdas[0].cuts, callback.wait) == (0, 1)

    def test_swa_stall_before_min_cycles_does_not_stop(self) -> None:
        scheduler = _scheduler()
        scheduler.lr_lambdas[0].start_swa(0)
        trainer = _validate(_callback(swa_min_cycles=4), scheduler, [0.5, 0.5, 0.5])
        assert trainer.should_stop is False

    def test_swa_stall_after_min_cycles_stops(self) -> None:
        scheduler = _scheduler()
        scheduler.lr_lambdas[0].start_swa(0)
        trainer = _validate(_callback(swa_min_cycles=3), scheduler, [0.5, 0.5, 0.5])
        assert trainer.should_stop is True

    def test_swa_improving_after_min_cycles_continues(self) -> None:
        scheduler = _scheduler()
        scheduler.lr_lambdas[0].start_swa(0)
        trainer = _validate(_callback(swa_min_cycles=1), scheduler, [0.5, 0.6, 0.7, 0.8])
        assert trainer.should_stop is False

    def test_a_part_best_keeps_the_lr_while_the_monitor_is_flat(self) -> None:
        """Whole-body flat, one part rising at every validation: no cut (the same values cut without parts)."""
        part = MONITOR + "_hand"
        callback = PlateauLRScaleCallback(MONITOR, patience=2, factor=0.1, min_delta=0.0, part_monitors=(part,))
        scheduler = _scheduler()
        trainer = _stall_trainer(scheduler, 0.5)
        for hand in (0.30, 0.31, 0.32, 0.33, 0.34):
            trainer.callback_metrics[part] = torch.tensor(hand)
            callback.on_validation_end(trainer, None)
        assert (scheduler.lr_lambdas[0].cuts, callback.wait, callback.best_parts[part]) == (0, 0, pytest.approx(0.34))

    def test_flat_parts_and_flat_monitor_still_cut(self) -> None:
        part = MONITOR + "_hand"
        callback = PlateauLRScaleCallback(MONITOR, patience=2, factor=0.1, min_delta=0.0, part_monitors=(part,))
        scheduler = _scheduler()
        trainer = _stall_trainer(scheduler, 0.5)
        trainer.callback_metrics[part] = torch.tensor(0.3)
        for _ in range(3):
            callback.on_validation_end(trainer, None)
        assert scheduler.lr_lambdas[0].cuts == 1

    def test_part_rise_below_min_delta_is_a_stall(self) -> None:
        part = MONITOR + "_hand"
        callback = PlateauLRScaleCallback(MONITOR, patience=2, factor=0.1, min_delta=0.001, part_monitors=(part,))
        scheduler = _scheduler()
        trainer = _stall_trainer(scheduler, 0.5)
        for hand in (0.3000, 0.3002, 0.3004):
            trainer.callback_metrics[part] = torch.tensor(hand)
            callback.on_validation_end(trainer, None)
        assert scheduler.lr_lambdas[0].cuts == 1

    def test_absent_part_metric_is_skipped(self) -> None:
        callback = PlateauLRScaleCallback(MONITOR, patience=2, factor=0.1, min_delta=0.0, part_monitors=("val/none",))
        scheduler = _scheduler()
        _validate(callback, scheduler, [0.5, 0.5, 0.5])
        assert (scheduler.lr_lambdas[0].cuts, callback.best_parts) == (1, {})

    def test_part_bests_survive_a_state_round_trip(self) -> None:
        part = MONITOR + "_hand"
        callback = PlateauLRScaleCallback(MONITOR, patience=2, part_monitors=(part,))
        callback.best_parts[part] = 0.4
        restored = PlateauLRScaleCallback(MONITOR, patience=2, part_monitors=(part,))
        restored.load_state_dict(callback.state_dict())
        assert restored.best_parts == {part: 0.4}

    def test_old_state_without_part_bests_loads(self) -> None:
        callback = PlateauLRScaleCallback(MONITOR, patience=2, part_monitors=(MONITOR + "_hand",))
        callback.load_state_dict({"best": 0.6, "wait": 1})
        assert (callback.best, callback.wait, callback.best_parts) == (0.6, 1, {})

    def test_train_start_resets_the_counter_and_keeps_the_best(self) -> None:
        callback = _callback()
        callback.load_state_dict({"best": 0.6, "wait": 1})
        callback.on_train_start(_stall_trainer(_scheduler(), 0.5), None)
        assert (callback.best, callback.wait) == (0.6, 0)


class TestSWAAverage:
    def test_cycle_end_weights_are_averaged_equally(self) -> None:
        live = torch.nn.Linear(2, 1)
        callback = RFDETREMACallback()
        callback._average_model = AveragedModel(live)
        for value in (1.0, 2.0, 6.0):
            with torch.no_grad():
                for tensor in live.parameters():
                    tensor.fill_(value)
            callback._swa_average(live)
        averaged = [tensor.detach() for tensor in callback._average_model.module.parameters()]
        assert all(torch.allclose(tensor, torch.full_like(tensor, 3.0)) for tensor in averaged)

    def test_state_round_trip_keeps_the_count(self) -> None:
        callback = RFDETREMACallback()
        callback._swa_count, callback._swa_last_step = 4, 40
        restored = RFDETREMACallback()
        restored.load_state_dict(callback.state_dict())
        assert (restored._swa_count, restored._swa_last_step) == (4, 40)

    def test_fused_optimizer_is_rejected(self) -> None:
        callback = RFDETREMACallback()
        callback._average_model = AveragedModel(torch.nn.Linear(1, 1))
        fused = SimpleNamespace(_fuses_ema=True, attach_ema_model=lambda model: None)
        trainer = SimpleNamespace(
            optimizers=[fused],
            global_step=0,
            lr_scheduler_configs=[SimpleNamespace(scheduler=_scheduler())],
        )
        module = SimpleNamespace(device=torch.device("cpu"))
        with pytest.raises(RuntimeError, match="plateau_swa"):
            callback.on_train_start(trainer, module)


class _TinyModule(pl.LightningModule):
    """Linear regression whose validation metric follows ``metrics`` (one value per epoch) to script stalls.

    Records the LR of every step and the weights at every validation (= the end of each epoch / SWA cycle).

    Examples:
        >>> _TinyModule([0.5], manual=True).automatic_optimization
        False
    """

    def __init__(self, metrics: list[float], manual: bool) -> None:
        super().__init__()
        self.automatic_optimization = not manual
        torch.manual_seed(0)
        self.layer = torch.nn.Linear(2, 1)
        self.metrics = metrics
        self.lrs: list[float] = []
        self.epoch_end_weights: list[torch.Tensor] = []

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor | None:
        inputs, targets = batch
        loss = torch.nn.functional.mse_loss(self.layer(inputs), targets)
        self.lrs.append(self.trainer.optimizers[0].param_groups[0]["lr"])
        if self.automatic_optimization:
            return loss
        optimizer = self.optimizers()
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()
        self.lr_schedulers().step()  # type: ignore[union-attr]
        return None

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        return None

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return
        self.log(MONITOR, self.metrics[min(self.current_epoch, len(self.metrics) - 1)])
        self.epoch_end_weights.append(torch.cat([p.detach().flatten() for p in self.parameters()]).clone())

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.SGD(self.parameters(), lr=BASE_LR)
        scheduler = PlateauSWALR(optimizer, lr_lambda=PlateauSWALambda(0, STEPS, FLOOR, False))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def _loader() -> DataLoader:
    """Fixed regression data: ``STEPS`` batches of 4 samples, no shuffling.

    Examples:
        >>> len(_loader())
        4
    """
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(4 * STEPS, 2, generator=generator)
    targets = inputs @ torch.tensor([[2.0], [-1.0]]) + 0.5
    return DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)


def _fit(module: _TinyModule, max_epochs: int, root: Path, ckpt_path: Path | None = None) -> pl.Trainer:
    """Train ``module`` on CPU with the real EMA and stall callbacks (patience 2, cut x0.1, 3 SWA cycles minimum).

    Examples:
        >>> callable(_fit)
        True
    """
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(root),
        callbacks=[RFDETREMACallback(decay=0.9, tau=0), _callback(patience=2, swa_min_cycles=3)],
    )
    trainer.fit(module, _loader(), _loader(), ckpt_path=str(ckpt_path) if ckpt_path else None)
    return trainer


def _ema(trainer: pl.Trainer) -> RFDETREMACallback:
    """The trainer's EMA callback.

    Examples:
        >>> _ema(SimpleNamespace(callbacks=[RFDETREMACallback()])).__class__.__name__
        'RFDETREMACallback'
    """
    return next(callback for callback in trainer.callbacks if isinstance(callback, RFDETREMACallback))


def _averaged_weights(trainer: pl.Trainer) -> torch.Tensor:
    """Flattened weights of the averaged (EMA / SWA) model.

    Examples:
        >>> callable(_averaged_weights)
        True
    """
    module = _ema(trainer)._average_model.module  # type: ignore[union-attr]
    return torch.cat([p.detach().flatten() for p in module.parameters()])


def _expected_lrs(epochs: int) -> list[float]:
    """LR of every step for a metric that never improves after epoch 0 (patience 2, cut x0.1, floor 0.01).

    Epochs 0-2 at the peak, 3-4 after one cut, 5-6 at the floor, SWA cycles from epoch 7.

    Examples:
        >>> len(_expected_lrs(8)) == 8 * STEPS
        True
    """
    factors = [1.0] * 3 * STEPS + [0.1] * 2 * STEPS + [FLOOR] * 2 * STEPS
    factors += [_cycle_factor(position) for position in range(STEPS)] * (epochs - 7)
    return [BASE_LR * factor for factor in factors]


@pytest.mark.parametrize("manual", [True, False], ids=["manual_optimization", "automatic_optimization"])
class TestLightningRun:
    def test_lr_follows_cut_cut_swa(self, tmp_path: Path, manual: bool) -> None:
        module = _TinyModule([0.5], manual)
        _fit(module, 30, tmp_path)
        assert module.lrs == pytest.approx(_expected_lrs(10))

    def test_stops_after_min_cycles_once_stalled(self, tmp_path: Path, manual: bool) -> None:
        module = _TinyModule([0.5], manual)
        trainer = _fit(module, 30, tmp_path)
        assert (trainer.current_epoch, _ema(trainer)._swa_count) == (10, 3)

    def test_averaged_model_is_the_mean_of_cycle_end_weights(self, tmp_path: Path, manual: bool) -> None:
        module = _TinyModule([0.5], manual)
        trainer = _fit(module, 30, tmp_path)
        expected = torch.stack(module.epoch_end_weights[7:10]).mean(dim=0)
        assert torch.allclose(_averaged_weights(trainer), expected, atol=1e-6)

    def test_resume_mid_swa_continues_the_cycles_and_the_average(self, tmp_path: Path, manual: bool) -> None:
        first = _TinyModule([0.5], manual)
        first_trainer = _fit(first, 9, tmp_path / "first")
        checkpoint = tmp_path / "mid_swa.ckpt"
        first_trainer.save_checkpoint(checkpoint)
        second = _TinyModule([0.5], manual)
        second_trainer = _fit(second, 30, tmp_path / "second", ckpt_path=checkpoint)
        # The stall counter restarts at the job start: two more cycles (epochs 9, 10) before the stop.
        cycle_ends = first.epoch_end_weights[7:9] + second.epoch_end_weights
        expected = torch.stack(cycle_ends).mean(dim=0)
        assert (second_trainer.current_epoch, len(cycle_ends), second.lrs) == (
            11,
            4,
            pytest.approx(_expected_lrs(11)[9 * STEPS :]),
        )
        assert torch.allclose(_averaged_weights(second_trainer), expected, atol=1e-6)


class TestConfig:
    def test_builder_makes_one_epoch_cycles(self) -> None:
        config = TrainConfig(
            dataset_dir="/tmp", lr_scheduler="plateau_swa", lr_scheduler_kwargs={"plateau_patience": 2}
        )
        scheduler = _build_managed_scheduler(_optimizer(), config, 1000, 100, 0)
        assert (type(scheduler), scheduler.lr_lambdas[0].cycle_steps) == (PlateauSWALR, 100)

    def test_builder_passes_swa_at_switch(self) -> None:
        config = TrainConfig(
            dataset_dir="/tmp",
            lr_scheduler="plateau_swa",
            lr_scheduler_kwargs={"plateau_patience": 2, "swa_at_switch": True},
        )
        scheduler = _build_managed_scheduler(_optimizer(), config, 1000, 100, 0)
        assert scheduler.lr_lambdas[0].swa_at_switch is True

    def test_requires_ema(self) -> None:
        with pytest.raises(ValueError, match="use_ema"):
            TrainConfig(
                dataset_dir="/tmp",
                use_ema=False,
                lr_scheduler="plateau_swa",
                lr_scheduler_kwargs={"plateau_patience": 2},
            )

    def test_requires_patience(self) -> None:
        with pytest.raises(ValueError, match="plateau_patience"):
            TrainConfig(dataset_dir="/tmp", lr_scheduler="plateau_swa")

    def test_rejects_unknown_kwarg(self) -> None:
        with pytest.raises(ValueError, match="accepts only"):
            TrainConfig(
                dataset_dir="/tmp",
                lr_scheduler="plateau_swa",
                lr_scheduler_kwargs={"plateau_patience": 2, "max_rewarms": 1},
            )

    def test_build_trainer_passes_swa_min_cycles(self, tmp_path: Path) -> None:
        config = TrainConfig(
            dataset_dir=str(tmp_path / "ds"),
            output_dir=str(tmp_path / "out"),
            epochs=1,
            batch_size=2,
            num_workers=0,
            tensorboard=False,
            wandb=False,
            mlflow=False,
            clearml=False,
            lr_scheduler="plateau_swa",
            lr_scheduler_kwargs={"plateau_patience": 2, "plateau_factor": 0.1, "swa_min_cycles": 7},
        )
        captured: dict[str, Any] = {}

        def _fake_trainer(**kwargs: Any) -> MagicMock:
            captured.update(kwargs)
            return MagicMock()

        with patch("rfdetr.training.trainer.Trainer", side_effect=_fake_trainer):
            build_trainer(config, RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=3))
        plateau = [callback for callback in captured["callbacks"] if isinstance(callback, PlateauLRScaleCallback)]
        assert [(callback.swa_min_cycles, callback.patience, callback.factor) for callback in plateau] == [(7, 2, 0.1)]
