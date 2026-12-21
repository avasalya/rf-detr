# ------------------------------------------------------------------------
# COMET3D: align a new backbone to the feature maps of the backbone a trained decoder was trained on
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Backbone alignment: a new encoder and its projectors learn the feature maps of a frozen teacher backbone.

A checkpoint's decoder and heads were trained on the maps of that checkpoint's backbone. When the model gets another
encoder (``rfdetr.models.weights.drop_foreign_backbone``), the new encoder and the fresh projectors can first be
trained to reproduce those maps, with the old backbone as a frozen teacher and a plain L2 loss between the maps (the
hint loss of "FitNets: Hints for Thin Deep Nets", https://arxiv.org/abs/1412.6550), plus the error of the worst token
of each map (a few wrong tokens are enough to break the frozen two-stage head). No decoder runs and no label is
used in such a step; the decoder, the heads and every other part outside the backbone stay frozen, so a validation of
the whole model shows how well the trained decoder reads the new maps.

Enabled by ``TrainConfig.backbone_align_teacher`` (the teacher checkpoint) and
``TrainConfig.backbone_align_teacher_config`` (the model settings in which the teacher's backbone differs).
"""

from __future__ import annotations

import copy
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 -- project-conventional alias (see AGENTS.md)
from torch import Tensor, nn

from rfdetr.models.backbone import Joiner
from rfdetr.models.lwdetr import build_backbone_from_args
from rfdetr.utilities.io import _safe_torch_load
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import NestedTensor

logger = get_logger()

BACKBONE_PREFIX = "backbone."


def teacher_backbone_state(checkpoint: dict[str, Any]) -> dict[str, Tensor]:
    """Return the backbone weights of a checkpoint, named as the backbone module itself names them.

    Args:
        checkpoint: A loaded RF-DETR checkpoint (``"model"`` weights) or Lightning checkpoint (``"state_dict"`` with
            ``model.`` prefixes).

    Returns:
        The ``backbone.*`` weights without that prefix.

    Raises:
        ValueError: If the checkpoint holds no backbone weight.

    Examples:
        >>> state = teacher_backbone_state({"model": {"backbone.0.encoder.w": 1, "transformer.w": 2}})
        >>> list(state)
        ['0.encoder.w']
        >>> list(teacher_backbone_state({"state_dict": {"model.backbone.0.projector.w": 1, "model.class_embed.w": 2}}))
        ['0.projector.w']
    """
    if "model" in checkpoint:
        model_state = checkpoint["model"]
    else:
        lightning_state = checkpoint.get("state_dict", {})
        model_state = {k[len("model.") :]: v for k, v in lightning_state.items() if k.startswith("model.")}
    state = {
        key[len(BACKBONE_PREFIX) :]: value for key, value in model_state.items() if key.startswith(BACKBONE_PREFIX)
    }
    if not state:
        raise ValueError("The teacher checkpoint holds no backbone.* weight")
    return state


def build_align_teacher(args: Any, checkpoint_path: str, overrides: dict[str, Any]) -> Joiner:
    """Build the frozen teacher backbone and load its weights from ``checkpoint_path``.

    Args:
        args: Builder namespace of the model being trained (the student).
        checkpoint_path: Checkpoint whose backbone is the teacher.
        overrides: Namespace fields in which the teacher's backbone differs from the student's (``encoder``,
            ``patch_size``, ``num_windows``, ``positional_encoding_size``, ``resolution``, ...).

    Returns:
        The teacher backbone in eval mode, every weight loaded from the checkpoint and frozen.

    Raises:
        ValueError: If an override names a field the namespace does not have.
        RuntimeError: If the checkpoint's backbone weights do not fit the teacher exactly (``strict=True``).
    """
    unknown = sorted(key for key in overrides if not hasattr(args, key))
    if unknown:
        raise ValueError(f"backbone_align_teacher_config names unknown model settings: {unknown}")
    teacher_args = copy.copy(args)
    for key, value in overrides.items():
        setattr(teacher_args, key, value)
    # Every teacher weight comes from the checkpoint: no hub download, and nothing outside the backbone is built.
    teacher_args.pretrain_weights = checkpoint_path
    teacher_args.load_encoder_weights = False
    teacher_args.freeze_encoder = False
    teacher_args.backbone_lora = False
    teacher = build_backbone_from_args(teacher_args)
    state = teacher_backbone_state(_safe_torch_load(checkpoint_path))
    teacher.load_state_dict(state, strict=True)
    teacher.requires_grad_(False)
    teacher.eval()
    logger.info(
        "Backbone alignment: teacher %s (patch %s, %d tensors) loaded from %s",
        teacher_args.encoder,
        teacher_args.patch_size,
        len(state),
        checkpoint_path,
    )
    return teacher


def freeze_all_but_backbone(model: nn.Module) -> int:
    """Freeze every parameter outside ``model.backbone`` and return the number of parameters left trainable.

    Args:
        model: The model being aligned.

    Returns:
        Number of trainable parameter tensors (all of them under ``backbone.``).

    Raises:
        ValueError: If no backbone parameter is trainable.

    Examples:
        >>> model = nn.ModuleDict({"backbone": nn.Linear(2, 2), "transformer": nn.Linear(2, 2)})
        >>> freeze_all_but_backbone(model)
        2
        >>> [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        ['backbone.weight', 'backbone.bias']
    """
    trainable = 0
    for name, parameter in model.named_parameters():
        if name.startswith(BACKBONE_PREFIX):
            trainable += int(parameter.requires_grad)
        else:
            parameter.requires_grad_(False)
    if trainable == 0:
        raise ValueError("Backbone alignment needs trainable backbone parameters")
    return trainable


def _paired_maps(
    student: list[NestedTensor], teacher: list[NestedTensor], name: str
) -> list[tuple[Tensor, Tensor, Tensor | None]]:
    """Pair each student level with the teacher map it learns, the teacher's resized to the student's grid.

    A single-level teacher (the DINOv2 P4 map) and a multi-level student (HGNetV2 P3 / P4 / P5): every student level
    learns the teacher's map resized to its own grid. The decoder's cross-attention, inflated from one level to
    several (``rfdetr.models.weights.inflate_deform_attn_levels``), then reads at every level what it read before.

    Args:
        student: Feature maps of the student, one per level.
        teacher: Feature maps of the teacher, one per level, or one map for every student level.
        name: Name of the map list, for error messages.

    Returns:
        Per student level: its map (float), the teacher's map on the same grid (float) and the student's padding mask
        (``True`` = padding) or ``None``.

    Raises:
        ValueError: If the two lists differ in length (and the teacher has more than one level) or channel count.
    """
    if len(teacher) == 1 and len(student) > 1:
        teacher = teacher * len(student)
    if len(student) != len(teacher):
        raise ValueError(f"Backbone alignment: {name} has {len(student)} levels, the teacher's {len(teacher)}")
    pairs = []
    for student_map, teacher_map in zip(student, teacher):
        source = student_map.tensors.float()
        target = teacher_map.tensors.float()
        if source.shape[1] != target.shape[1]:
            raise ValueError(
                f"Backbone alignment: {name} has {source.shape[1]} channels, the teacher's {target.shape[1]}"
            )
        if target.shape[-2:] != source.shape[-2:]:
            # Antialiased: a finer teacher grid (patch 12) is averaged onto a coarser student grid (patch 16,
            # stride 32), not sampled; onto a finer one (stride 8) this is plain bilinear upsampling.
            target = F.interpolate(target, size=source.shape[-2:], mode="bilinear", align_corners=False, antialias=True)
        pairs.append((source, target, student_map.mask))
    return pairs


def _map_losses(student: list[NestedTensor], teacher: list[NestedTensor], name: str) -> list[Tensor]:
    """L2 losses between two lists of feature maps, one per student level (see :func:`_paired_maps`).

    Args:
        student: Feature maps of the student, one per level.
        teacher: Feature maps of the teacher, one per level, or one map for every student level.
        name: Name of the map list, for error messages.

    Returns:
        The mean squared difference of each student level.

    Raises:
        ValueError: If the two lists differ in length (and the teacher has more than one level) or channel count.
    """
    return [F.mse_loss(source, target) for source, target, _ in _paired_maps(student, teacher, name)]


def _worst_token_losses(student: list[NestedTensor], teacher: list[NestedTensor], name: str) -> list[Tensor]:
    """Squared error of the worst token of each student level (mean over channels, max over the image, batch mean).

    The mean over all tokens hides a few wrong ones: job 276993 (HGNetV2-B4 aligned to ref 1272, 10,446 steps) ended
    with a mean error of 0.006 per level while a 3 x 3 patch in the top-right corner had 0.37 (student token norm 9
    against the teacher's 3.3). Those 9 of 24,336 P3 tokens added 0.0001 to the mean, so nothing pulled them back,
    but the frozen two-stage head picked its proposals there and every query started in that corner (whole-body AP
    0.00). This term costs each level its worst token's error, so one wrong token costs as much as all tokens wrong.

    Args:
        student: Feature maps of the student, one per level.
        teacher: Feature maps of the teacher, one per level, or one map for every student level.
        name: Name of the map list, for error messages.

    Returns:
        The worst token's squared difference of each student level, averaged over the batch; padding is skipped.

    Raises:
        ValueError: If the two lists differ in length (and the teacher has more than one level) or channel count.
    """
    losses = []
    for source, target, mask in _paired_maps(student, teacher, name):
        error = (source - target).pow(2).mean(dim=1)
        if mask is not None:
            error = error.masked_fill(mask, 0.0)
        losses.append(error.flatten(1).max(dim=1).values.mean())
    return losses


def _output_norms(projector: nn.Module, levels: int, name: str) -> list[nn.Module]:
    """The channel LayerNorm that ends each output level of a projector.

    Args:
        projector: A projector whose ``norms`` hold one channel LayerNorm per output level (the hybrid encoder
            projector and the hybrid keypoint projector of the HD model).
        levels: Number of output levels.
        name: Name of the projector, for error messages.

    Returns:
        One norm per level.

    Raises:
        ValueError: If the projector has no such norms.

    Examples:
        >>> from rfdetr.models.backbone.projector import LayerNorm
        >>> projector = nn.Module()
        >>> projector.norms = nn.ModuleList([LayerNorm(4), LayerNorm(4)])
        >>> len(_output_norms(projector, 2, "maps"))
        2
    """
    norms = getattr(projector, "norms", None)
    if not isinstance(norms, nn.ModuleList) or len(norms) != levels:
        raise ValueError(f"Backbone alignment calibration: {name} needs one output norm per level")
    for norm in norms:
        weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
        if not isinstance(weight, Tensor) or not isinstance(bias, Tensor) or weight.dim() != 1:
            raise ValueError(f"Backbone alignment calibration: {name} output norms need a per-channel weight and bias")
    return list(norms)


def _channel_moments(maps: Tensor, mask: Tensor | None) -> Tensor:
    """Per-channel count, sum and sum of squares over every unpadded position (float64, summed over ranks).

    Args:
        maps: Feature maps ``(batch, channels, height, width)``.
        mask: Padding mask ``(batch, height, width)`` (``True`` = padding) or ``None``.

    Returns:
        Tensor ``(3, channels)``: count, sum, sum of squares.

    Examples:
        >>> moments = _channel_moments(torch.ones(1, 2, 2, 2), None)
        >>> moments[:, 0].tolist()
        [4.0, 4.0, 4.0]
    """
    values = maps.detach().double().permute(1, 0, 2, 3).flatten(1)
    if mask is not None:
        values = values[:, ~mask.flatten()]
    count = torch.full_like(values[:, 0], float(values.shape[1]))
    moments = torch.stack([count, values.sum(dim=1), values.pow(2).sum(dim=1)])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(moments)
    return moments


@torch.no_grad()
def calibrate_output_norms(model: nn.Module, teacher: Joiner, samples: NestedTensor) -> list[str]:
    """Set each output LayerNorm's per-channel scale and offset so its map has the teacher map's channel statistics.

    A fresh projector outputs maps of variance about 1 per channel, the teacher's have per-channel means spread by
    0.18 and per-channel spreads of about 0.08 (ref 1272, total variance 0.04). Job 277002 (HGNetV2-B4 aligned to ref
    1272) measured that 98% of the start error is this per-channel scale and offset: the map error fell from 1.03 to
    0.013 when each channel was only rescaled, and after 2,612 steps it was still 0.30 (0.007 rescaled), so the frozen
    decoder read nothing (whole-body AP 0.00). This sets the scale and offset from the data once, before the first
    step: the data-dependent initialisation of "Weight Normalization: A Simple Reparameterization to Accelerate
    Training of Deep Neural Networks" (https://arxiv.org/abs/1602.07868), with the teacher's statistics as the target
    in place of zero mean and unit variance. Statistics are summed over every rank, so all ranks set the same values.

    Args:
        model: The model being aligned (``model.backbone[0]`` with ``projector`` and, when present,
            ``cross_attn_projector``, each ending its levels with a channel LayerNorm).
        teacher: Frozen teacher backbone (:func:`build_align_teacher`).
        samples: The batch of images the statistics come from.

    Returns:
        Names (relative to ``model``) of the norm parameters that were set.
    """
    teacher_maps, teacher_cross = teacher[0](samples)
    backbone = cast(Any, model).backbone[0]
    student_maps, student_cross = backbone(samples)
    pyramids = [("projector", student_maps, teacher_maps)]
    if student_cross is not None and teacher_cross is not None:
        pyramids.append(("cross_attn_projector", student_cross, teacher_cross))
    calibrated: list[str] = []
    for attribute, student_list, teacher_list in pyramids:
        norms = _output_norms(getattr(backbone, attribute), len(student_list), attribute)
        for level, (norm, (source, target, mask)) in enumerate(
            zip(norms, _paired_maps(student_list, teacher_list, attribute))
        ):
            student_moments = _channel_moments(source, mask)
            teacher_moments = _channel_moments(target, mask)
            student_mean = student_moments[1] / student_moments[0]
            student_std = (student_moments[2] / student_moments[0] - student_mean.pow(2)).clamp_min(1e-12).sqrt()
            teacher_mean = teacher_moments[1] / teacher_moments[0]
            teacher_std = (teacher_moments[2] / teacher_moments[0] - teacher_mean.pow(2)).clamp_min(0.0).sqrt()
            gain = teacher_std / student_std
            # y = w * x_hat + b  ->  (y - mean) * gain + teacher_mean
            new_weight = norm.weight.double() * gain
            new_bias = (norm.bias.double() - student_mean) * gain + teacher_mean
            norm.weight.copy_(new_weight.to(norm.weight.dtype))
            norm.bias.copy_(new_bias.to(norm.bias.dtype))
            calibrated += [f"backbone.0.{attribute}.norms.{level}.weight", f"backbone.0.{attribute}.norms.{level}.bias"]
    logger.info("Backbone alignment: %d output-norm tensors set to the teacher's channel statistics", len(calibrated))
    return calibrated


def backbone_align_terms(model: nn.Module, teacher: Joiner, samples: NestedTensor) -> dict[str, Tensor]:
    """Per-map losses of one alignment step: the student's backbone maps against the frozen teacher's, same images.

    Both projector outputs are matched: the maps the decoder reads (``box_<level>``) and, when the model has a second
    projector, the maps the keypoint stream reads (``keypoint_<level>``), level 0 = the finest. Each map has a mean
    term and a worst-token term (``<map>_worst``, :func:`_worst_token_losses`). Only the backbones run.

    Args:
        model: The model being aligned (``model.backbone[0]`` is its encoder with the projectors).
        teacher: Frozen teacher backbone (:func:`build_align_teacher`).
        samples: The batch of images.

    Returns:
        One scalar loss per map, by name.

    Raises:
        ValueError: If one model has a second projector and the other has none, or the map lists do not match.
    """
    with torch.no_grad():
        teacher_maps, teacher_cross = teacher[0](samples)
    student_maps, student_cross = cast(Any, model).backbone[0](samples)
    if (student_cross is None) != (teacher_cross is None):
        raise ValueError("Backbone alignment: student and teacher must both have a second projector, or neither")
    terms: dict[str, Tensor] = {}
    pyramids = [("box", student_maps, teacher_maps, "the projector map")]
    if student_cross is not None and teacher_cross is not None:
        pyramids.append(("keypoint", student_cross, teacher_cross, "the second projector map"))
    for key, student_list, teacher_list, name in pyramids:
        terms.update({f"{key}_{i}": loss for i, loss in enumerate(_map_losses(student_list, teacher_list, name))})
        worst = _worst_token_losses(student_list, teacher_list, name)
        terms.update({f"{key}_{i}_worst": loss for i, loss in enumerate(worst)})
    return terms


def backbone_align_loss(model: nn.Module, teacher: Joiner, samples: NestedTensor) -> Tensor:
    """Loss of one alignment step: the sum of :func:`backbone_align_terms`.

    Args:
        model: The model being aligned (``model.backbone[0]`` is its encoder with the projectors).
        teacher: Frozen teacher backbone (:func:`build_align_teacher`).
        samples: The batch of images.

    Returns:
        Scalar loss.
    """
    return cast(Tensor, sum(backbone_align_terms(model, teacher, samples).values()))
