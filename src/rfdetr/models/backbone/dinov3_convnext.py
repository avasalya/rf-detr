# ------------------------------------------------------------------------
# COMET3D: DINOv3 ConvNeXt backbone for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""DINOv3 ConvNeXt encoder (``encoder: dinov3_convnext_<size>``) and its per-level projector.

DINOv3 (Simeoni et al., 2025, arXiv:2508.10104) distills its 7B ViT into ConvNeXt students (Sec. 7.2). Unlike the
windowed DINOv2 ViT (one stride-16 map), ConvNeXt has four stages at strides 4 / 8 / 16 / 32, so each pyramid level
the decoder reads comes from its own stage: P3 <- stage 1, P4 <- stage 2, P5 <- stage 3. Each level then goes through
the same C2f + LayerNorm block RF-DETR's ``MultiScaleProjector`` uses, so the decoder sees the same kind of input.

Input sides must be divisible by 32 (the stride of the last stage). RF-DETR pads every batch to a multiple of
``patch_size * num_windows``, so ConvNeXt configs set ``patch_size: 32, num_windows: 1``.

Layer-wise LR decay follows the official ConvNeXt detection recipe ("layer_wise" in
facebookresearch/ConvNeXt object_detection/mmcv_custom/layer_decay_optimizer_constructor.py): stem 0, stage 0 -> 1,
stage 1 -> 2, stage-2 blocks -> 3 + block // 3, stage 3 -> num_max_layer; 1-D parameters and biases get no weight decay.
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

from rfdetr.models.backbone.projector import C2f, get_norm
from rfdetr.utilities.logger import get_logger

logger = get_logger()

__all__ = [
    "CONVNEXT_ENCODER_PREFIX",
    "DinoV3ConvNeXt",
    "StageProjector",
    "convnext_layer_id",
    "convnext_param_groups",
    "is_convnext_encoder",
    "level_to_stage",
]

CONVNEXT_ENCODER_PREFIX = "dinov3_convnext_"
#: Hugging Face checkpoints of the DINOv3 ConvNeXt students (LVD-1689M pretraining). Gated: accept the DINOv3 license
#: on the model page and log in (``hf auth login``) before the first download.
HF_MODEL_IDS = {
    "tiny": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "small": "facebook/dinov3-convnext-small-pretrain-lvd1689m",
    "base": "facebook/dinov3-convnext-base-pretrain-lvd1689m",
    "large": "facebook/dinov3-convnext-large-pretrain-lvd1689m",
}
#: ConvNeXt widths / depths (Liu et al., 2022), used when the encoder is built without downloading weights.
ARCH = {
    "tiny": {"hidden_sizes": [96, 192, 384, 768], "depths": [3, 3, 9, 3]},
    "small": {"hidden_sizes": [96, 192, 384, 768], "depths": [3, 3, 27, 3]},
    "base": {"hidden_sizes": [128, 256, 512, 1024], "depths": [3, 3, 27, 3]},
    "large": {"hidden_sizes": [192, 384, 768, 1536], "depths": [3, 3, 27, 3]},
}
#: Output stride of stage i is 4 * 2**i, so P3 (stride 8) is stage 1, P4 stage 2, P5 stage 3.
_LEVEL_TO_STAGE = {"P3": 1, "P4": 2, "P5": 3}
#: Stride divisor every input side must satisfy.
SIZE_DIVISOR = 32


def is_convnext_encoder(name: str) -> bool:
    """Return True when *name* selects the DINOv3 ConvNeXt encoder (e.g. ``dinov3_convnext_tiny``)."""
    return name.startswith(CONVNEXT_ENCODER_PREFIX)


def level_to_stage(level: str) -> int:
    """Map a pyramid level name (``P3``/``P4``/``P5``) to the ConvNeXt stage with the same stride."""
    if level not in _LEVEL_TO_STAGE:
        raise ValueError(f"ConvNeXt backbone supports levels {sorted(_LEVEL_TO_STAGE)}, got {level!r}.")
    return _LEVEL_TO_STAGE[level]


def convnext_layer_id(name: str, num_max_layer: int) -> int:
    """Layer index of a ConvNeXt parameter for layer-wise LR decay (official ConvNeXt "layer_wise" mapping).

    Args:
        name: Parameter name relative to the encoder, e.g. ``stages.2.layers.4.pointwise_conv1.weight``.
        num_max_layer: Index given to stage 3 (``3 + ceil(depths[2] / 3)``: 6 for Tiny, 12 for Small/Base/Large).

    Returns:
        Layer index in ``[0, num_max_layer]``; anything outside the stages gets ``num_max_layer + 1``.

    Examples:
        >>> convnext_layer_id("stages.0.downsample_layers.0.weight", 6)
        0
        >>> convnext_layer_id("stages.2.layers.4.gamma", 6)
        4
        >>> convnext_layer_id("stages.3.layers.0.gamma", 6)
        6
    """
    parts = name.split(".")
    if len(parts) < 3 or parts[0] != "stages":
        return num_max_layer + 1
    stage = int(parts[1])
    if parts[2] == "downsample_layers":
        return {0: 0, 1: 2, 2: 3}.get(stage, num_max_layer)
    block = int(parts[3])
    if stage == 0:
        return 1
    if stage == 1:
        return 2
    if stage == 2:
        return 3 + block // 3
    return num_max_layer


class DinoV3ConvNeXt(nn.Module):
    """DINOv3 ConvNeXt stages returning the feature maps of ``out_stages`` (strides 4 * 2**i).

    Only the four stages are kept: the classification pooling and final LayerNorm of the Hugging Face model are not
    used by detection and would otherwise sit in the model as never-updated parameters.

    Args:
        size: ``tiny`` / ``small`` / ``base`` / ``large``.
        out_stages: Stage indices whose outputs are returned, ascending (e.g. ``[1, 2, 3]`` for P3/P4/P5).
        load_weights: Load the DINOv3 LVD-1689M weights from the Hugging Face hub; otherwise random init (the
            weights then come from an RF-DETR checkpoint).
        drop_path_rate: Stochastic depth, linearly increasing over all blocks (ConvNeXt default schedule).
        gradient_checkpointing: Recompute each stage in backward to save activation memory.
    """

    def __init__(
        self,
        size: str = "tiny",
        out_stages: list[int] | None = None,
        load_weights: bool = True,
        drop_path_rate: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if size not in ARCH:
            raise ValueError(f"Unknown DINOv3 ConvNeXt size {size!r}; expected one of {sorted(ARCH)}.")
        out_stages = sorted(out_stages if out_stages is not None else [1, 2, 3])
        if not out_stages or any(not 0 <= s <= 3 for s in out_stages) or len(set(out_stages)) != len(out_stages):
            raise ValueError(f"out_stages must be unique stage indices in [0, 3], got {out_stages}.")

        if load_weights:
            hf_model = DINOv3ConvNextModel.from_pretrained(HF_MODEL_IDS[size], drop_path_rate=drop_path_rate)
            logger.info("Loaded DINOv3 ConvNeXt-%s weights from %s", size, HF_MODEL_IDS[size])
        else:
            hf_model = DINOv3ConvNextModel(DINOv3ConvNextConfig(**ARCH[size], drop_path_rate=drop_path_rate))
        depths = list(hf_model.config.depths)

        # Stages after the last requested one are never run: drop them so DDP sees no unused parameters.
        self.stages = nn.ModuleList(list(hf_model.stages)[: out_stages[-1] + 1])
        self.out_stages = out_stages
        self.gradient_checkpointing = gradient_checkpointing
        self.num_max_layer = 3 + math.ceil(depths[2] / 3)
        self._out_feature_channels = [int(hf_model.config.hidden_sizes[s]) for s in out_stages]
        self._out_feature_strides = [4 * 2**s for s in out_stages]
        self._export = False

    def export(self) -> None:
        """Nothing to rewrite for export: the stages are plain convolutions and LayerNorms."""
        self._export = True

    def forward(self, x: Tensor) -> list[Tensor]:
        """Run the stages and return the requested stage outputs, highest resolution first."""
        if x.shape[2] % SIZE_DIVISOR or x.shape[3] % SIZE_DIVISOR:
            raise ValueError(f"DINOv3 ConvNeXt needs input sides divisible by {SIZE_DIVISOR}, got {tuple(x.shape)}.")
        outs = []
        for i, stage in enumerate(self.stages):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = cast(Tensor, checkpoint(stage, x, use_reentrant=False))
            else:
                x = stage(x)
            if i in self.out_stages:
                outs.append(x)
        return outs


class StageProjector(nn.Module):
    """Project ConvNeXt stage outputs to the decoder width, one pyramid level per stage of the same stride.

    Each level uses the block of RF-DETR's ``MultiScaleProjector`` (C2f with 3 bottlenecks, then LayerNorm), so only
    the input differs: a stage at the level's own stride instead of a resampled stride-16 ViT map.

    Args:
        stage_channels: Channels of each encoder output, aligned with ``stage_indices``.
        stage_indices: ConvNeXt stage index of each encoder output.
        levels: Pyramid levels to produce, ascending (``P3`` < ``P4`` < ``P5``).
        out_channels: Decoder width.
        layer_norm: Use LayerNorm instead of BatchNorm inside C2f (RF-DETR ``layer_norm``).
        rms_norm: Use RMSNorm inside C2f (RF-DETR ``rms_norm``).
    """

    def __init__(
        self,
        stage_channels: list[int],
        stage_indices: list[int],
        levels: list[str],
        out_channels: int,
        layer_norm: bool = False,
        rms_norm: bool = False,
    ) -> None:
        super().__init__()
        self.inputs: list[int] = []
        stages: list[nn.Module] = []
        for level in levels:
            stage = level_to_stage(level)
            if stage not in stage_indices:
                raise ValueError(
                    f"Level {level} needs ConvNeXt stage {stage}, but the encoder only outputs stages {stage_indices}."
                )
            position = stage_indices.index(stage)
            self.inputs.append(position)
            stages.append(
                nn.Sequential(
                    C2f(stage_channels[position], out_channels, 3, layer_norm=layer_norm, rms_norm=rms_norm),
                    cast(nn.Module, get_norm("LN", out_channels)),
                )
            )
        self.stages = nn.ModuleList(stages)

    def forward(self, x: list[Tensor]) -> list[Tensor]:
        """Return one ``(B, out_channels, H, W)`` map per level, highest resolution first."""
        return [stage(x[position]) for position, stage in zip(self.inputs, self.stages)]


def convnext_param_groups(encoder: DinoV3ConvNeXt, args: Any, prefix: str) -> dict[str, dict[str, Any]]:
    """Per-parameter LR / weight decay for the ConvNeXt encoder (official ConvNeXt layer-wise decay).

    ``lr = lr_encoder * lr_vit_layer_decay ** (num_max_layer + 1 - layer_id) * lr_component_decay ** 2`` -- the same
    exponent as the official ``decay_rate ** (num_layers - layer_id - 1)`` with ``num_layers = num_max_layer + 2``,
    and the same encoder LR scaling RF-DETR applies to DINOv2. 1-D parameters and biases get no weight decay.

    Args:
        encoder: The ConvNeXt encoder.
        args: Namespace with ``lr_encoder``, ``lr_vit_layer_decay``, ``lr_component_decay``, ``weight_decay``.
        prefix: Name prefix of the encoder inside the model (``backbone.0.encoder``).

    Returns:
        ``{full_name: {"params", "lr", "weight_decay"}}`` for every trainable encoder parameter.
    """
    groups = {}
    for name, param in encoder.named_parameters():
        if not param.requires_grad:
            continue
        layer_id = convnext_layer_id(name, encoder.num_max_layer)
        scale = args.lr_vit_layer_decay ** (encoder.num_max_layer + 1 - layer_id)
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        groups[f"{prefix}.{name}"] = {
            "params": param,
            "lr": args.lr_encoder * scale * args.lr_component_decay**2,
            "weight_decay": 0.0 if no_decay else args.weight_decay,
        }
    return groups
