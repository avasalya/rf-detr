# ------------------------------------------------------------------------
# COMET3D: short epochs for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Short epochs: disjoint parts per pass, fixed by (seed, epoch), read by the training DataLoader."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch
from pytorch_lightning.utilities.combined_loader import CombinedLoader
from torch.utils.data import DataLoader, TensorDataset

from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr.training.callbacks.epoch_split import EpochSplitCallback, epoch_split_indices
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.trainer import build_trainer


def _train_config(**overrides: object) -> TrainConfig:
    """Minimal training config for one process.

    Examples:
        >>> _train_config(epoch_splits=4).epoch_splits
        4
    """
    defaults: dict[str, object] = dict(
        dataset_dir="/nonexistent/dataset",
        output_dir="/nonexistent/output",
        epochs=8,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        multi_scale=False,
        expanded_scales=False,
        tensorboard=False,
        seed=7,
    )
    defaults.update(overrides)
    return TrainConfig(**defaults)  # type: ignore[arg-type]


def _loader_indices(epoch: int, length: int = 400, **overrides: object) -> list[int]:
    """Sorted dataset indices the training DataLoader of ``epoch`` reads (dataset item = its own index).

    Examples:
        >>> len(_loader_indices(0, epoch_splits=4))
        100
    """
    model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=5)
    datamodule = RFDETRDataModule(model_config, _train_config(**overrides))
    datamodule._dataset_train = TensorDataset(torch.arange(length))
    trainer = types.SimpleNamespace(current_epoch=epoch, world_size=1, accumulate_grad_batches=1)
    datamodule.trainer = trainer  # type: ignore[assignment]
    loader = datamodule.train_dataloader()
    return sorted(int(loader.dataset[position][0]) for position in range(len(loader.dataset)))  # type: ignore[arg-type]


class TestEpochSplitIndices:
    """The part of an epoch depends only on (length, splits, epoch, seed)."""

    def test_parts_of_one_pass_are_disjoint_and_equal_sized(self) -> None:
        """Four epochs of one pass: 25 samples each, no sample twice."""
        parts = [epoch_split_indices(103, 4, epoch, seed=0) for epoch in range(4)]
        assert [len(part) for part in parts] == [25, 25, 25, 25]
        assert len({index for part in parts for index in part}) == 100

    def test_same_arguments_give_the_same_part(self) -> None:
        """A resumed run and every DDP rank compute the identical part."""
        assert epoch_split_indices(103, 4, 6, seed=3) == epoch_split_indices(103, 4, 6, seed=3)

    def test_next_pass_is_reshuffled(self) -> None:
        """Epoch 4 (pass 1, part 0) is not epoch 0 (pass 0, part 0)."""
        assert epoch_split_indices(1000, 4, 0, seed=0) != epoch_split_indices(1000, 4, 4, seed=0)

    def test_seed_changes_the_parts(self) -> None:
        """Another seed gives another split."""
        assert epoch_split_indices(1000, 4, 0, seed=0) != epoch_split_indices(1000, 4, 0, seed=1)

    def test_one_split_is_the_whole_set_in_order(self) -> None:
        """``splits=1`` keeps every sample."""
        assert epoch_split_indices(5, 1, 3, seed=0) == [0, 1, 2, 3, 4]

    def test_more_splits_than_samples_rejected(self) -> None:
        """A part needs at least one sample."""
        with pytest.raises(ValueError, match="leaves no sample"):
            epoch_split_indices(3, 4, 0, seed=0)


class TestTrainDataloader:
    """The training DataLoader reads the part of the trainer's current epoch."""

    def test_default_reads_the_whole_set(self) -> None:
        """Without ``epoch_splits`` every sample is in the loader."""
        assert _loader_indices(0) == list(range(400))

    def test_epoch_reads_its_part(self) -> None:
        """Epoch 5 reads exactly ``epoch_split_indices(400, 4, 5, seed)``."""
        assert _loader_indices(5, epoch_splits=4) == sorted(epoch_split_indices(400, 4, 5, seed=7))

    def test_one_pass_covers_the_set_once(self) -> None:
        """Epochs 0 to 3 together read every sample exactly once."""
        seen = [index for epoch in range(4) for index in _loader_indices(epoch, epoch_splits=4)]
        assert sorted(seen) == list(range(400))

    def test_steps_per_epoch_are_constant(self) -> None:
        """Every epoch has the same number of samples, so the LR schedule's step count holds."""
        assert {len(_loader_indices(epoch, length=403, epoch_splits=4)) for epoch in range(8)} == {100}


class TestBuildTrainer:
    """``build_trainer`` adds the callback only for short epochs."""

    @pytest.mark.parametrize(("epoch_splits", "expected"), [(1, 0), (4, 1)])
    def test_callback_registered(self, tmp_path: Path, epoch_splits: int, expected: int) -> None:
        """One ``EpochSplitCallback`` when ``epoch_splits > 1``, none otherwise."""
        trainer = build_trainer(
            _train_config(epoch_splits=epoch_splits, output_dir=str(tmp_path / "output")),
            RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=5),
            accelerator="cpu",
        )
        assert sum(isinstance(callback, EpochSplitCallback) for callback in trainer.callbacks) == expected


class TestEpochSplitCallback:
    """The callback stops the old workers and makes Lightning rebuild the loader."""

    def test_loader_dropped_and_workers_stopped(self) -> None:
        """After an epoch the fit loop has no loader and the old workers are gone."""
        loader = DataLoader(TensorDataset(torch.arange(8.0)), batch_size=2, num_workers=2, persistent_workers=True)
        for _ in loader:
            pass
        workers = list(loader._iterator._workers)  # type: ignore[union-attr]
        fit_loop = types.SimpleNamespace(_combined_loader=CombinedLoader([loader], mode="sequential"))
        trainer = types.SimpleNamespace(fit_loop=fit_loop)
        EpochSplitCallback().on_train_epoch_end(trainer, None)  # type: ignore[arg-type]
        for worker in workers:
            worker.join(timeout=10)
        assert fit_loop._combined_loader is None
        assert not any(worker.is_alive() for worker in workers)

    def test_resume_rebuilds_at_train_start(self) -> None:
        """The loader built before the checkpoint's epoch was restored is dropped."""
        fit_loop = types.SimpleNamespace(_combined_loader=object())
        EpochSplitCallback().on_train_start(types.SimpleNamespace(fit_loop=fit_loop), None)  # type: ignore[arg-type]
        assert fit_loop._combined_loader is None
