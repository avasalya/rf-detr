# ------------------------------------------------------------------------
# COMET3D: last epochs without scale augmentation for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Train the last epochs at the fixed model resolution, without scale jitter and multi-scale."""

from __future__ import annotations

import gc
from typing import Any

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

from rfdetr.training.callbacks.resolution_schedule import shutdown_workers
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def no_aug_start_epoch(epochs: int, no_aug_epochs: int) -> int:
    """Return the first (zero-based) epoch that trains without scale augmentation.

    Args:
        epochs: Length of the run in epochs.
        no_aug_epochs: Number of epochs at the end of the run without scale augmentation.

    Returns:
        ``epochs - no_aug_epochs``, not below 0.

    Examples:
        >>> no_aug_start_epoch(60, 10), no_aug_start_epoch(5, 8)
        (50, 0)
    """
    return max(0, epochs - no_aug_epochs)


class NoAugTailCallback(Callback):
    """Switch scale jitter and multi-scale training off from ``start_epoch`` on.

    The released configs of "Real-Time Object Detection Meets DINOv3" (https://arxiv.org/abs/2509.20787) end a run
    with epochs that train on images without the strong augmentations and at the evaluation size (``no_aug_epoch``,
    multi-scale stopped at ``stop_epoch``); the horizontal flip stays. Here the strong augmentations are the scale
    jitter (resize, random crop, resize) and the per-batch multi-scale resize: from ``start_epoch`` on every training
    image is resized straight to ``ModelConfig.resolution``, the size validation uses.

    The switch happens at the end of the previous epoch, after its validation; on resume :meth:`on_train_start`
    applies it for the restored epoch. Only the training dataset is rebuilt; the configs are not changed.

    Args:
        start_epoch: First (zero-based) epoch without scale augmentation.

    Examples:
        >>> NoAugTailCallback(50).start_epoch
        50
    """

    def __init__(self, start_epoch: int) -> None:
        super().__init__()
        self.start_epoch = int(start_epoch)

    def _apply(self, trainer: pl.Trainer, pl_module: pl.LightningModule, epoch: int) -> None:
        datamodule: Any = trainer.datamodule
        if datamodule is None or epoch < self.start_epoch or datamodule.no_aug_active:
            return
        logger.info(
            "No-augmentation epochs: scale jitter and multi-scale off from epoch %d on (fixed %d px)",
            epoch,
            datamodule.model_config.resolution,
        )
        # Plain flags, read by the training step (per-batch resize) and by the dataset build; the configs stay as
        # given, so a resumed run starts from the same configuration and this callback switches again.
        pl_module.no_aug_active = True  # type: ignore[assignment]
        datamodule.no_aug_active = True
        # Stop the old persistent workers and drop the old DataLoader first: each holds a copy of the dataset (see
        # ResolutionScheduleCallback). Lightning builds a new training DataLoader at the next epoch start.
        shutdown_workers(trainer.fit_loop._combined_loader)
        trainer.fit_loop._combined_loader = None
        datamodule._dataset_train = None
        gc.collect()
        datamodule.setup("fit")

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Resume: apply the switch if the restored epoch is past it."""
        self._apply(trainer, pl_module, trainer.current_epoch)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Switch before the next epoch when it is the first one without scale augmentation."""
        self._apply(trainer, pl_module, trainer.current_epoch + 1)
