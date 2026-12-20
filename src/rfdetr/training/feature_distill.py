# ------------------------------------------------------------------------
# COMET3D: feature distillation from a higher-resolution teacher during the normal training
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Feature distillation: the model trains as usual and its backbone maps also follow a frozen teacher's.

The loss is the feature loss of "PKD: General Distillation Framework for Object Detectors via Pearson Correlation
Coefficient" (https://arxiv.org/abs/2207.02039; code: mmrazor ``PKDLoss``): per map, the student's map is resized to
the teacher's grid, both are normalised per channel to zero mean and unit variance over the batch, and the loss is half
the mean squared difference; the maps' losses are summed. It is added to the normal training loss with
``TrainConfig.distill_weight`` (that paper: 10 with a one-stage teacher, 6 with a two-stage teacher).

The teacher is the backbone (encoder and projectors) of ``TrainConfig.distill_teacher``, a checkpoint of the same
architecture, and reads the same image at a higher resolution, as in "Multi-Scale Aligned Distillation for
Low-Resolution Detection" (https://arxiv.org/abs/2109.06875): the training images are built at
``TrainConfig.distill_teacher_resolution``; each batch goes to the teacher at that scale and, resized down, to the
model (:func:`split_batch`). The teacher runs in training only; the trained model is unchanged.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 -- project-conventional alias (see AGENTS.md)
from torch import Tensor, nn

from rfdetr.utilities.tensors import NestedTensor


def _normalise(feature: Tensor) -> Tensor:
    """Per channel, zero mean and unit variance over batch and positions (``PKDLoss.norm``)."""
    channels = feature.shape[1]
    flat = feature.permute(1, 0, 2, 3).reshape(channels, -1)
    flat = (flat - flat.mean(dim=-1, keepdim=True)) / (flat.std(dim=-1, keepdim=True) + 1e-6)
    return flat.reshape(channels, feature.shape[0], *feature.shape[2:]).permute(1, 0, 2, 3)


def pkd_loss(student: list[Tensor], teacher: list[Tensor]) -> Tensor:
    """PKD feature loss between two lists of ``[B, C, H, W]`` maps.

    Args:
        student: The model's maps (with gradient).
        teacher: The teacher's maps, one per student map, same channel count.

    Returns:
        Sum over the maps of half the mean squared difference of the normalised maps.

    Raises:
        ValueError: If the lists differ in length or a pair differs in channel count.

    Examples:
        >>> feature = torch.arange(32.0).reshape(1, 2, 4, 4)
        >>> round(float(pkd_loss([feature], [3 * feature + 5])), 6)  # the loss ignores scale and offset
        0.0
    """
    if len(student) != len(teacher):
        raise ValueError(f"feature distillation: {len(student)} student maps, {len(teacher)} teacher maps")
    loss = student[0].new_zeros((), dtype=torch.float32)
    for student_map, teacher_map in zip(student, teacher):
        source, target = student_map.float(), teacher_map.float()
        if source.shape[1] != target.shape[1]:
            raise ValueError(f"feature distillation: {source.shape[1]} student channels, {target.shape[1]} teacher's")
        if source.shape[-2:] != target.shape[-2:]:
            source = F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)
        loss = loss + F.mse_loss(_normalise(source), _normalise(target)) / 2
    return loss


def teacher_side(student_side: int, student_resolution: int, teacher_resolution: int, block: int) -> int:
    """Side of the teacher's input for a student input of ``student_side`` pixels.

    The student's side times ``teacher_resolution / student_resolution``, rounded to the nearest multiple of
    ``block`` (the backbone needs inputs divisible by ``patch_size * num_windows``).

    Examples:
        >>> teacher_side(672, 672, 1272, 24), teacher_side(600, 672, 1272, 24), teacher_side(768, 672, 1272, 24)
        (1272, 1128, 1464)
    """
    return max(block, round(student_side * teacher_resolution / student_resolution / block) * block)


def _resize(samples: NestedTensor, side: int) -> NestedTensor:
    """``samples`` resized to ``side`` x ``side`` (antialiased bilinear; the mask by nearest)."""
    tensors, mask = samples.tensors, samples.mask
    if tensors.shape[-2:] != (side, side):
        tensors = F.interpolate(tensors, size=(side, side), mode="bilinear", align_corners=False, antialias=True)
        if mask is not None:
            mask = F.interpolate(mask.unsqueeze(1).float(), size=(side, side), mode="nearest").squeeze(1).bool()
    return NestedTensor(tensors, mask, samples.no_padding)


def split_batch(samples: NestedTensor, student_side: int, teacher_input_side: int) -> NestedTensor:
    """Resize ``samples`` in place to the student's size and return the teacher's copy of the batch.

    Args:
        samples: The batch, built at the teacher's resolution. Changed in place to ``student_side``.
        student_side: Side of the model's input in pixels.
        teacher_input_side: Side of the teacher's input in pixels.

    Returns:
        The same images at ``teacher_input_side``.

    Examples:
        >>> batch = NestedTensor(torch.rand(2, 3, 48, 48), torch.zeros(2, 48, 48, dtype=torch.bool))
        >>> teacher_batch = split_batch(batch, 24, 48)
        >>> batch.tensors.shape, batch.mask.shape, teacher_batch.tensors.shape
        (torch.Size([2, 3, 24, 24]), torch.Size([2, 24, 24]), torch.Size([2, 3, 48, 48]))
    """
    with torch.no_grad():
        teacher_batch = _resize(samples, teacher_input_side)
        student_batch = _resize(samples, student_side)
    samples.tensors, samples.mask = student_batch.tensors, student_batch.mask
    return teacher_batch


def _maps(output: tuple[list[NestedTensor], list[NestedTensor] | None]) -> list[Tensor]:
    """The projector maps and, when there is a second projector, its maps, as one list of tensors."""
    maps, cross_maps = output
    return [m.tensors for m in maps] + [m.tensors for m in (cross_maps or [])]


class BackboneMapCapture:
    """Keeps the maps the model's backbone produced in its last forward pass (a forward hook on ``backbone[0]``).

    The distillation loss reads them, so the model's backbone runs once per step.

    Args:
        model: The model being trained; ``model.backbone[0]`` returns ``(maps, second projector maps | None)``.

    Examples:
        >>> class Maps(nn.Module):
        ...     def forward(self, x):
        ...         return [NestedTensor(x, None)], None
        >>> model = nn.ModuleDict({"backbone": nn.Sequential(Maps())})
        >>> capture = BackboneMapCapture(model)
        >>> _ = model["backbone"][0](torch.zeros(1, 2, 3, 3))
        >>> [m.shape for m in capture.take()]
        [torch.Size([1, 2, 3, 3])]
    """

    def __init__(self, model: nn.Module) -> None:
        self._maps: list[Tensor] | None = None
        cast(Any, model).backbone[0].register_forward_hook(self._hook)

    def _hook(self, _module: nn.Module, _args: Any, output: Any) -> None:
        self._maps = _maps(output)

    def take(self) -> list[Tensor]:
        """Return the maps of the last forward pass and forget them.

        Raises:
            RuntimeError: If the backbone has not run since the last call.
        """
        if self._maps is None:
            raise RuntimeError("feature distillation: the model's backbone produced no maps in this step")
        maps, self._maps = self._maps, None
        return maps


def feature_distill_loss(student_maps: list[Tensor], teacher: nn.Module, teacher_samples: NestedTensor) -> Tensor:
    """PKD loss of one step: the model's backbone maps against the frozen teacher's on the same images.

    Args:
        student_maps: The model's maps of this step (:meth:`BackboneMapCapture.take`).
        teacher: Frozen teacher backbone (``rfdetr.training.backbone_align.build_align_teacher``).
        teacher_samples: The batch at the teacher's size (:func:`split_batch`).

    Returns:
        Scalar loss.
    """
    with torch.no_grad():
        teacher_maps = _maps(cast(Any, teacher)[0](teacher_samples))
    return pkd_loss(student_maps, teacher_maps)
