# ------------------------------------------------------------------------
# COMET3D: last epochs without scale augmentation for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The last epochs train without scale jitter and multi-scale; the switch rebuilds only the training dataset."""

from __future__ import annotations

import types
from typing import Any
from unittest.mock import patch

import pytest

from rfdetr.config import MultiScale, RFDETRBaseConfig, TrainConfig
from rfdetr.training.callbacks.no_aug_tail import NoAugTailCallback, no_aug_start_epoch
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.trainer import build_trainer


def _train_config(**overrides: object) -> TrainConfig:
    """Minimal training config with scale jitter and per-batch multi-scale on.

    Examples:
        >>> _train_config(no_aug_epochs=10).no_aug_epochs
        10
    """
    defaults: dict[str, object] = dict(
        dataset_dir="/nonexistent/dataset",
        output_dir="/nonexistent/output",
        epochs=60,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
    )
    defaults.update(overrides)
    return TrainConfig(**defaults)  # type: ignore[arg-type]


def _run(epoch: int, hook: str, start_epoch: int = 50) -> tuple[Any, Any, Any]:
    """Call one hook of the callback at ``epoch`` on stand-in trainer objects; returns (datamodule, module, trainer).

    The datamodule stand-in records ``setup`` calls and holds a training and a validation dataset.

    Examples:
        >>> datamodule, module, trainer = _run(49, "on_train_epoch_end")
        >>> datamodule.no_aug_active, module.no_aug_active, datamodule.setup_calls
        (True, True, ['fit'])
    """
    datamodule = types.SimpleNamespace(
        train_config=_train_config(),
        model_config=types.SimpleNamespace(resolution=672),
        no_aug_active=False,
        _dataset_train="train",
        _dataset_val="val",
        setup_calls=[],
    )
    datamodule.setup = datamodule.setup_calls.append
    module = types.SimpleNamespace(no_aug_active=False)
    trainer = types.SimpleNamespace(
        datamodule=datamodule, current_epoch=epoch, fit_loop=types.SimpleNamespace(_combined_loader=None)
    )
    getattr(NoAugTailCallback(start_epoch), hook)(trainer, module)  # type: ignore[arg-type]
    return datamodule, module, trainer


class TestNoAugTail:
    def test_start_epoch(self) -> None:
        """60 epochs with 10 at the end start the switch at epoch 50; it never goes below 0."""
        assert no_aug_start_epoch(60, 10) == 50
        assert no_aug_start_epoch(5, 8) == 0

    @pytest.mark.parametrize("epoch", [0, 48])
    def test_earlier_epochs_keep_the_augmentation(self, epoch: int) -> None:
        """Before the last epoch with augmentation ends, nothing changes and no dataset is rebuilt."""
        datamodule, module, _ = _run(epoch, "on_train_epoch_end")

        assert (datamodule.no_aug_active, module.no_aug_active) == (False, False)
        assert datamodule.setup_calls == []
        assert datamodule._dataset_train == "train"

    def test_switch_at_the_end_of_the_last_augmented_epoch(self) -> None:
        """At the end of epoch 49 both flags are set, only the training set is rebuilt, and the configs are as given."""
        datamodule, module, trainer = _run(49, "on_train_epoch_end")

        assert (datamodule.no_aug_active, module.no_aug_active) == (True, True)
        assert datamodule.setup_calls == ["fit"]
        assert datamodule._dataset_train is None
        assert datamodule._dataset_val == "val"
        assert trainer.fit_loop._combined_loader is None
        assert datamodule.train_config.multi_scale is MultiScale.PER_BATCH
        assert datamodule.train_config.scale_jitter is True

    def test_resume_past_the_switch_applies_it(self) -> None:
        """A run resumed at epoch 55 starts without scale augmentation."""
        datamodule, module, _ = _run(55, "on_train_start")

        assert (datamodule.no_aug_active, module.no_aug_active) == (True, True)
        assert datamodule.setup_calls == ["fit"]

    def test_resume_before_the_switch_changes_nothing(self) -> None:
        """A run resumed at epoch 49 still trains that epoch with augmentation."""
        datamodule, module, _ = _run(49, "on_train_start")

        assert (datamodule.no_aug_active, module.no_aug_active) == (False, False)
        assert datamodule.setup_calls == []

    def test_second_call_does_not_rebuild_again(self) -> None:
        """Once the switch is applied, later epochs do not rebuild the training dataset."""
        datamodule, module, trainer = _run(49, "on_train_epoch_end")
        trainer.current_epoch = 50
        NoAugTailCallback(50).on_train_epoch_end(trainer, module)  # type: ignore[arg-type]

        assert datamodule.setup_calls == ["fit"]

    def test_datamodule_builds_the_training_set_without_scale_augmentation(self) -> None:
        """With the flag set, setup builds the datasets with multi_scale and scale_jitter off; else as configured."""
        model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=5)
        seen: list[tuple[str, MultiScale, bool]] = []

        def record(image_set: str, args: Any, resolution: int) -> str:
            seen.append((image_set, MultiScale.from_value(args.multi_scale), bool(args.scale_jitter)))
            return image_set

        for active in (False, True):
            datamodule = RFDETRDataModule(model_config, _train_config())
            datamodule.no_aug_active = active
            with patch("rfdetr.training.module_data.build_dataset", side_effect=record):
                datamodule.setup("fit")

        assert seen == [
            ("train", MultiScale.PER_BATCH, True),
            ("val", MultiScale.PER_BATCH, True),
            ("train", MultiScale.OFF, False),
            ("val", MultiScale.OFF, False),
        ]

    @pytest.mark.parametrize(("no_aug_epochs", "expected"), [(0, []), (10, [50])])
    def test_trainer_registers_the_callback(self, no_aug_epochs: int, expected: list[int], tmp_path: Any) -> None:
        """build_trainer adds the callback, with its start epoch, only when no_aug_epochs is set."""
        model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=5)
        trainer = build_trainer(
            _train_config(no_aug_epochs=no_aug_epochs, output_dir=str(tmp_path)), model_config, accelerator="cpu"
        )

        found = [callback.start_epoch for callback in trainer.callbacks if isinstance(callback, NoAugTailCallback)]
        assert found == expected
