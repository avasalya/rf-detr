# ------------------------------------------------------------------------
# COMET3D: short epochs for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Short epochs: every epoch trains on one of ``epoch_splits`` disjoint parts of the training set."""

from __future__ import annotations

import random

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

from rfdetr.training.callbacks.resolution_schedule import shutdown_workers


def epoch_split_indices(length: int, splits: int, epoch: int, seed: int) -> list[int]:
    """Return the dataset indices epoch ``epoch`` trains on.

    Epochs ``c * splits`` to ``c * splits + splits - 1`` form pass ``c``: the dataset is shuffled once per pass (from
    ``seed`` and ``c``) and cut into ``splits`` parts of ``length // splits`` samples, one per epoch. Parts of one pass
    never share a sample, and every part has the same size, so the number of steps per epoch is constant. The result
    depends only on the arguments: a resumed run and every DDP rank get the same part.

    Args:
        length: Number of samples in the training set.
        splits: Number of epochs that together cover the training set once.
        epoch: Zero-based epoch.
        seed: Run seed.

    Returns:
        ``length // splits`` indices.

    Examples:
        >>> parts = [epoch_split_indices(10, 3, epoch, seed=0) for epoch in range(3)]
        >>> [len(part) for part in parts], len({index for part in parts for index in part})
        ([3, 3, 3], 9)
        >>> epoch_split_indices(10, 3, 4, seed=0) == epoch_split_indices(10, 3, 4, seed=0)
        True
        >>> epoch_split_indices(4, 1, 7, seed=0)
        [0, 1, 2, 3]
    """
    if splits < 1:
        raise ValueError(f"splits must be >= 1, got {splits}")
    if splits == 1:
        return list(range(length))
    size = length // splits
    if size < 1:
        raise ValueError(f"epoch_splits={splits} leaves no sample per epoch for a training set of {length}")
    order = list(range(length))
    random.Random(seed * 1_000_003 + epoch // splits).shuffle(order)
    start = (epoch % splits) * size
    return order[start : start + size]


class EpochSplitCallback(Callback):
    """Make Lightning rebuild the training DataLoader before every epoch, so it reads that epoch's part.

    The old DataLoader's persistent workers are stopped first: each holds a copy of the dataset and would otherwise
    stay alive next to the new ones. On resume the DataLoader built before the checkpoint's epoch was restored is
    replaced in :meth:`on_train_start`.

    Examples:
        >>> isinstance(EpochSplitCallback(), Callback)
        True
    """

    def _reset(self, trainer: pl.Trainer) -> None:
        shutdown_workers(trainer.fit_loop._combined_loader)
        trainer.fit_loop._combined_loader = None

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Rebuild for the epoch the run starts or resumes at."""
        self._reset(trainer)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Rebuild for the next epoch."""
        self._reset(trainer)
