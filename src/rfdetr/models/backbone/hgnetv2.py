# ------------------------------------------------------------------------
# COMET3D: HGNetV2 encoder + hybrid encoder (DETRPose-L) as an RF-DETR backbone
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# The network code below (HGNetV2, HybridEncoder and their blocks) is adapted from DETRPose
# (https://github.com/SebastianJanampa/DETRPose, src/nn/backbone/hgnetv2.py and src/models/detrpose/hybrid_encoder.py),
# itself from D-FINE (Copyright (c) 2024 The D-FINE Authors), RT-DETR (Copyright (c) 2023 lyuwenyu) and
# PaddleDetection (hgnet_v2.py), all Apache License 2.0. Module and attribute names are kept, so DETRPose
# checkpoints load by a prefix change only (:func:`load_detrpose_weights`).
# ------------------------------------------------------------------------
"""HGNetV2 encoder (``encoder: hgnetv2_b4``) and the DETRPose hybrid encoder as its projector.

"DETRPose: Real-Time End-to-End Multi-person Pose Estimation via Modified Transformer Decoder and Novel Denoising
Keypoints" (https://arxiv.org/abs/2506.13027) runs, for its L model, HGNetV2-B4 (stages at strides 4 / 8 / 16 / 32,
the last three read) and a hybrid encoder: a 1x1 projection of each stage to 256 channels, one transformer encoder
layer (AIFI) on the stride-32 map only, then a top-down and a bottom-up path (CCFM, RepNCSPELAN4 blocks with SCDown
downsampling). Its three outputs, at strides 8 / 16 / 32, are the decoder's P3 / P4 / P5.

Here the encoder is :class:`HGNetV2` and the hybrid encoder is the projector (:class:`HybridEncoderProjector`). One
addition: each output level ends with a channel LayerNorm, as every other RF-DETR projector does, so the decoder
reads maps of the same kind it was trained on (``MultiScaleProjector`` and ``StageProjector`` both end with one).

Settings of DETRPose-L (configs/detrpose/include/detrpose_hgnetv2.py): ``use_lab`` False, frozen batch norm in the
encoder (``freeze_norm`` True), hybrid encoder width 256, 8 heads, feed-forward 1024, GELU in the encoder layer,
SiLU elsewhere, expansion 1.0, depth multiplier 1.0, sine position temperature 20.

Input sides must be divisible by 32 (the stride of the last stage): RF-DETR pads every batch to a multiple of
``patch_size * num_windows``, so HGNetV2 configs set ``patch_size: 32, num_windows: 1``.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from rfdetr.models.backbone.projector import get_norm
from rfdetr.utilities.logger import get_logger

logger = get_logger()

__all__ = [
    "HGNETV2_ENCODER_PREFIX",
    "HGNetV2",
    "HybridEncoderProjector",
    "HybridKeypointProjector",
    "hgnetv2_param_groups",
    "is_hgnetv2_encoder",
    "load_detrpose_weights",
]

HGNETV2_ENCODER_PREFIX = "hgnetv2_"
#: Stride divisor every input side must satisfy.
SIZE_DIVISOR = 32
#: HGNetV2 architectures (PaddleDetection / D-FINE ``arch_configs``). Per stage: in channels, mid channels, out
#: channels, blocks, downsample, light block, kernel size, layers per block. B4 is the DETRPose-L encoder.
ARCH: dict[str, dict[str, Any]] = {
    "b4": {
        "stem_channels": [3, 32, 48],
        "stages": [
            [48, 48, 128, 1, False, False, 3, 6],
            [128, 96, 512, 1, True, False, 3, 6],
            [512, 192, 1024, 3, True, True, 5, 6],
            [1024, 384, 2048, 1, True, True, 5, 6],
        ],
    },
}
#: Output stride of stage i is 4 * 2**i: P3 (stride 8) is stage 1, P4 stage 2, P5 stage 3.
_LEVEL_TO_STAGE = {"P3": 1, "P4": 2, "P5": 3}
#: DETRPose checkpoint prefixes: its ``backbone`` is our encoder, its ``encoder`` our projector's hybrid encoder.
DETRPOSE_ENCODER_PREFIX = "backbone."
DETRPOSE_HYBRID_PREFIX = "encoder."


def is_hgnetv2_encoder(name: str) -> bool:
    """Return True when *name* selects the HGNetV2 encoder (e.g. ``hgnetv2_b4``).

    Examples:
        >>> is_hgnetv2_encoder("hgnetv2_b4"), is_hgnetv2_encoder("dinov2_windowed_small")
        (True, False)
    """
    return name.startswith(HGNETV2_ENCODER_PREFIX)


def hgnetv2_level_to_stage(level: str) -> int:
    """Map a pyramid level name (``P3``/``P4``/``P5``) to the HGNetV2 stage with the same stride.

    Examples:
        >>> hgnetv2_level_to_stage("P3"), hgnetv2_level_to_stage("P5")
        (1, 3)
    """
    if level not in _LEVEL_TO_STAGE:
        raise ValueError(f"HGNetV2 backbone supports levels {sorted(_LEVEL_TO_STAGE)}, got {level!r}.")
    return _LEVEL_TO_STAGE[level]


class FrozenBatchNorm2d(nn.Module):
    """Batch norm with fixed statistics and affine parameters (DETR / torchvision; DETRPose ``freeze_norm``)."""

    weight: Tensor
    bias: Tensor
    running_mean: Tensor
    running_var: Tensor

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.eps = eps
        self.num_features = num_features

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(  # type: ignore[no-untyped-call]
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the fixed affine normalisation."""
        scale = self.weight.reshape(1, -1, 1, 1) * (self.running_var.reshape(1, -1, 1, 1) + self.eps).rsqrt()
        bias = self.bias.reshape(1, -1, 1, 1) - self.running_mean.reshape(1, -1, 1, 1) * scale
        return x * scale + bias


class ConvBNAct(nn.Module):
    """Convolution, frozen batch norm, optional ReLU (HGNetV2 ``ConvBNAct`` with ``use_lab=False``)."""

    def __init__(
        self, in_chs: int, out_chs: int, kernel_size: int, stride: int = 1, groups: int = 1, use_act: bool = True
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_chs, out_chs, kernel_size, stride, padding=(kernel_size - 1) // 2, groups=groups, bias=False
        )
        self.bn = FrozenBatchNorm2d(out_chs)
        self.act: nn.Module = nn.ReLU() if use_act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Convolution, normalisation, activation."""
        return cast(Tensor, self.act(self.bn(self.conv(x))))


class LightConvBNAct(nn.Module):
    """1x1 convolution without activation, then a depthwise convolution with ReLU."""

    def __init__(self, in_chs: int, out_chs: int, kernel_size: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_chs, out_chs, kernel_size=1, use_act=False)
        self.conv2 = ConvBNAct(out_chs, out_chs, kernel_size=kernel_size, groups=out_chs, use_act=True)

    def forward(self, x: Tensor) -> Tensor:
        """Pointwise, then depthwise."""
        return cast(Tensor, self.conv2(self.conv1(x)))


#: Channel statistics of RF-DETR's input normalisation (``rfdetr.datasets.transforms.Normalize``, ``RFDETR.means``,
#: every exporter). DETRPose trains and evaluates HGNetV2 on plain [0, 1] pixels (``T.Normalize(mean=[0, 0, 0],
#: std=[1, 1, 1])`` in its configs/detrpose/include/dataset.py), so the stem undoes RF-DETR's normalisation.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class StemBlock(nn.Module):
    """HGNetV2 stem: stride 4 with a max-pool and a convolution branch.

    The input is RF-DETR's ImageNet-normalised image; it is mapped back to the [0, 1] pixels the DETRPose weights
    were trained on before the first convolution.

    Examples:
        >>> stem = StemBlock(3, 4, 8).eval()
        >>> pixels = torch.rand(1, 3, 16, 16)
        >>> normalised = (pixels - stem.mean) / stem.std
        >>> torch.allclose(stem(normalised), stem.features(pixels), atol=1e-5)
        True
    """

    mean: Tensor
    std: Tensor

    def __init__(self, in_chs: int, mid_chs: int, out_chs: int) -> None:
        super().__init__()
        # Not in the state dict: the DETRPose checkpoint loads strictly and has no such tensors.
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.stem1 = ConvBNAct(in_chs, mid_chs, kernel_size=3, stride=2)
        self.stem2a = ConvBNAct(mid_chs, mid_chs // 2, kernel_size=2, stride=1)
        self.stem2b = ConvBNAct(mid_chs // 2, mid_chs, kernel_size=2, stride=1)
        self.stem3 = ConvBNAct(mid_chs * 2, mid_chs, kernel_size=3, stride=2)
        self.stem4 = ConvBNAct(mid_chs, out_chs, kernel_size=1, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, ceil_mode=True)

    def forward(self, x: Tensor) -> Tensor:
        """Stride-4 stem features of an ImageNet-normalised image."""
        return self.features(x * self.std.to(x.dtype) + self.mean.to(x.dtype))

    def features(self, x: Tensor) -> Tensor:
        """Stride-4 stem features of [0, 1] pixels (DETRPose's input)."""
        x = F.pad(self.stem1(x), (0, 1, 0, 1))
        x2 = self.stem2b(F.pad(self.stem2a(x), (0, 1, 0, 1)))
        x = torch.cat([self.pool(x), x2], dim=1)
        return cast(Tensor, self.stem4(self.stem3(x)))


class HGBlock(nn.Module):
    """HGNetV2 block: a chain of convolutions whose outputs are all concatenated, then aggregated.

    Aggregation ``se`` (the default of DETRPose's ``HG_Stage``, which its HGNetv2 does not override): a 1x1
    convolution to half the output channels, then one to the output channels, both with batch norm and ReLU.
    """

    def __init__(
        self,
        in_chs: int,
        mid_chs: int,
        out_chs: int,
        layer_num: int,
        kernel_size: int,
        residual: bool,
        light_block: bool,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList(
            [
                LightConvBNAct(in_chs if i == 0 else mid_chs, mid_chs, kernel_size)
                if light_block
                else ConvBNAct(in_chs if i == 0 else mid_chs, mid_chs, kernel_size=kernel_size)
                for i in range(layer_num)
            ]
        )
        self.aggregation = nn.Sequential(
            ConvBNAct(in_chs + layer_num * mid_chs, out_chs // 2, kernel_size=1),
            ConvBNAct(out_chs // 2, out_chs, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Run the chain, aggregate, add the input in residual blocks."""
        identity = x
        outputs = [x]
        for layer in self.layers:
            x = layer(x)
            outputs.append(x)
        x = self.aggregation(torch.cat(outputs, dim=1))
        return cast(Tensor, x + identity) if self.residual else x


class HGStage(nn.Module):
    """Optional depthwise stride-2 downsampling, then the stage's blocks."""

    def __init__(
        self,
        in_chs: int,
        mid_chs: int,
        out_chs: int,
        block_num: int,
        downsample: bool,
        light_block: bool,
        kernel_size: int,
        layer_num: int,
    ) -> None:
        super().__init__()
        self.downsample: nn.Module = (
            ConvBNAct(in_chs, in_chs, kernel_size=3, stride=2, groups=in_chs, use_act=False)
            if downsample
            else nn.Identity()
        )
        self.blocks = nn.Sequential(
            *[
                HGBlock(in_chs if i == 0 else out_chs, mid_chs, out_chs, layer_num, kernel_size, i > 0, light_block)
                for i in range(block_num)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        """Downsample, then the blocks."""
        return cast(Tensor, self.blocks(self.downsample(x)))


class HGNetV2(nn.Module):
    """HGNetV2 stem and stages, returning the outputs of ``out_stages`` (strides 4 * 2**i).

    Every batch norm is frozen (DETRPose-L ``freeze_norm``). The weights come from a DETRPose checkpoint
    (:func:`load_detrpose_weights`) or from an RF-DETR checkpoint; no hub download.

    Args:
        size: Architecture key of :data:`ARCH` (``b4``).
        out_stages: Stage indices whose outputs are returned, ascending (``[1, 2, 3]`` for P3/P4/P5).
        gradient_checkpointing: Recompute each stage in backward to save activation memory.
    """

    def __init__(self, size: str = "b4", out_stages: list[int] | None = None, gradient_checkpointing: bool = False):
        super().__init__()
        if size not in ARCH:
            raise ValueError(f"Unknown HGNetV2 size {size!r}; expected one of {sorted(ARCH)}.")
        out_stages = sorted(out_stages if out_stages is not None else [1, 2, 3])
        if not out_stages or any(not 0 <= s <= 3 for s in out_stages) or len(set(out_stages)) != len(out_stages):
            raise ValueError(f"out_stages must be unique stage indices in [0, 3], got {out_stages}.")
        arch = ARCH[size]
        self.stem = StemBlock(*arch["stem_channels"])
        # Stages after the last requested one are never run: not built, so DDP sees no unused parameters.
        self.stages = nn.ModuleList([HGStage(*config) for config in arch["stages"][: out_stages[-1] + 1]])
        self.out_stages = out_stages
        self.gradient_checkpointing = gradient_checkpointing
        self._out_feature_channels = [int(arch["stages"][s][2]) for s in out_stages]
        self._out_feature_strides = [4 * 2**s for s in out_stages]
        self._export = False

    def export(self) -> None:
        """Nothing to rewrite for export: plain convolutions and fixed normalisations."""
        self._export = True

    def forward(self, x: Tensor) -> list[Tensor]:
        """Run stem and stages and return the requested stage outputs, highest resolution first."""
        if x.shape[2] % SIZE_DIVISOR or x.shape[3] % SIZE_DIVISOR:
            raise ValueError(f"HGNetV2 needs input sides divisible by {SIZE_DIVISOR}, got {tuple(x.shape)}.")
        x = self.stem(x)
        outs = []
        for i, stage in enumerate(self.stages):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = cast(Tensor, checkpoint(stage, x, use_reentrant=False))
            else:
                x = stage(x)
            if i in self.out_stages:
                outs.append(x)
        return outs


def _activation(name: str) -> nn.Module:
    """``silu`` / ``gelu`` / ``relu`` activation (in place where the module allows it)."""
    activations: dict[str, nn.Module] = {"silu": nn.SiLU(inplace=True), "gelu": nn.GELU(), "relu": nn.ReLU(True)}
    if name not in activations:
        raise ValueError(f"Unknown activation {name!r}")
    return activations[name]


class ConvNormLayer(nn.Module):
    """Convolution, batch norm, optional activation (hybrid encoder; its batch norms train)."""

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        kernel_size: int,
        stride: int,
        groups: int = 1,
        padding: int | None = None,
        act: str | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            groups=groups,
            padding=(kernel_size - 1) // 2 if padding is None else padding,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act: nn.Module = nn.Identity() if act is None else _activation(act)

    def forward(self, x: Tensor) -> Tensor:
        """Convolution, normalisation, activation."""
        return cast(Tensor, self.act(self.norm(self.conv(x))))


class SCDown(nn.Module):
    """Spatial-channel decoupled downsampling: 1x1 convolution, then a depthwise strided convolution."""

    def __init__(self, c1: int, c2: int, k: int, s: int) -> None:
        super().__init__()
        self.cv1 = ConvNormLayer(c1, c2, 1, 1)
        self.cv2 = ConvNormLayer(c2, c2, k, s, groups=c2)

    def forward(self, x: Tensor) -> Tensor:
        """Downsample."""
        return cast(Tensor, self.cv2(self.cv1(x)))


class VGGBlock(nn.Module):
    """RepVGG-style block: 3x3 and 1x1 branches summed, then the activation."""

    def __init__(self, ch_in: int, ch_out: int, act: str = "relu") -> None:
        super().__init__()
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0)
        self.act = _activation(act)

    def forward(self, x: Tensor) -> Tensor:
        """Sum of both branches, activated."""
        return cast(Tensor, self.act(self.conv1(x) + self.conv2(x)))


class CSPLayer(nn.Module):
    """Cross-stage partial layer with VGG bottlenecks."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, act: str) -> None:
        super().__init__()
        self.conv1 = ConvNormLayer(in_channels, out_channels, 1, 1, act=act)
        self.conv2 = ConvNormLayer(in_channels, out_channels, 1, 1, act=act)
        self.bottlenecks = nn.Sequential(*[VGGBlock(out_channels, out_channels, act=act) for _ in range(num_blocks)])
        self.conv3 = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Bottleneck branch plus the shortcut branch."""
        return cast(Tensor, self.conv3(self.bottlenecks(self.conv1(x)) + self.conv2(x)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN block of the hybrid encoder's top-down and bottom-up paths."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int, n: int, act: str = "silu") -> None:
        super().__init__()
        self.c = c3 // 2
        self.cv1 = ConvNormLayer(c1, c3, 1, 1, act=act)
        self.cv2 = nn.Sequential(CSPLayer(c3 // 2, c4, n, act), ConvNormLayer(c4, c4, 3, 1, act=act))
        self.cv3 = nn.Sequential(CSPLayer(c4, c4, n, act), ConvNormLayer(c4, c4, 3, 1, act=act))
        self.cv4 = ConvNormLayer(c3 + 2 * c4, c2, 1, 1, act=act)

    def forward(self, x: Tensor) -> Tensor:
        """Split, two chained CSP branches, concatenate, fuse."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return cast(Tensor, self.cv4(torch.cat(y, 1)))


class TransformerEncoderLayer(nn.Module):
    """Post-norm transformer encoder layer (the hybrid encoder's AIFI)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, activation: str) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _activation(activation)

    def forward(self, src: Tensor, pos_embed: Tensor) -> Tensor:
        """Self-attention with the position added to queries and keys, then the feed-forward."""
        q = k = src + pos_embed
        src = self.norm1(src + self.dropout1(self.self_attn(q, k, value=src, need_weights=False)[0]))
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return cast(Tensor, self.norm2(src + self.dropout2(src2)))


class TransformerEncoder(nn.Module):
    """A stack of :class:`TransformerEncoderLayer`."""

    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(self, src: Tensor, pos_embed: Tensor) -> Tensor:
        """Run every layer."""
        for layer in self.layers:
            src = layer(src, pos_embed)
        return src


def sine_position_embedding(width: int, height: int, dim: int, temperature: float, device: torch.device) -> Tensor:
    """2-D sine position embedding of the hybrid encoder, ``[1, h * w, 2 * dim]`` (DETRPose temperatures W = H).

    Examples:
        >>> sine_position_embedding(3, 2, 4, 20.0, torch.device("cpu")).shape
        torch.Size([1, 6, 8])
    """
    grid_w = torch.arange(1, width + 1, dtype=torch.float32, device=device)
    grid_h = torch.arange(1, height + 1, dtype=torch.float32, device=device)
    grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
    eps = 1e-6
    grid_w = grid_w / (width + eps) * 2 * math.pi
    grid_h = grid_h / (height + eps) * 2 * math.pi
    dim_t = torch.arange(dim, dtype=torch.float32, device=device)
    dim_t = temperature ** (2 * (dim_t // 2) / dim)
    pos_x = grid_w[..., None] / dim_t
    pos_y = grid_h[..., None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    pos = torch.cat((pos_y, pos_x), dim=2).permute(2, 0, 1)
    return pos[None].flatten(2).permute(0, 2, 1).contiguous()


class HybridEncoder(nn.Module):
    """DETRPose hybrid encoder: per-level 1x1 projection, AIFI on the coarsest level, top-down and bottom-up fusion.

    Args:
        in_channels: Channels of the encoder stages read, finest first.
        hidden_dim: Output width of every level.
        nhead: Heads of the AIFI layer.
        dim_feedforward: Feed-forward width of the AIFI layer.
        num_blocks: VGG bottlenecks per CSP layer (``round(3 * depth_mult)``).
        temperature: Sine position temperature.
    """

    def __init__(
        self,
        in_channels: list[int],
        hidden_dim: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        num_blocks: int = 3,
        temperature: float = 20.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_levels = len(in_channels)
        self.temperature = temperature
        self.use_encoder_idx = [self.n_levels - 1]
        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    OrderedDict(
                        [
                            ("conv", nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)),
                            ("norm", nn.BatchNorm2d(hidden_dim)),
                        ]
                    )
                )
                for channels in in_channels
            ]
        )
        layer = TransformerEncoderLayer(hidden_dim, nhead, dim_feedforward, dropout=0.0, activation="gelu")
        self.encoder = nn.ModuleList([TransformerEncoder(copy.deepcopy(layer), 1) for _ in self.use_encoder_idx])
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(self.n_levels - 1):
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act="silu"))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, hidden_dim // 2, num_blocks)
            )
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(self.n_levels - 1):
            self.downsample_convs.append(nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2)))
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, hidden_dim // 2, num_blocks)
            )
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)

    def forward(self, feats: list[Tensor]) -> list[Tensor]:
        """Return one ``(B, hidden_dim, H, W)`` map per input level, finest first."""
        if len(feats) != self.n_levels:
            raise ValueError(f"hybrid encoder: {self.n_levels} levels expected, got {len(feats)}")
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        for i, enc_idx in enumerate(self.use_encoder_idx):
            batch, channels, height, width = proj_feats[enc_idx].shape
            src_flatten = proj_feats[enc_idx].flatten(2).permute(0, 2, 1)
            pos_embed = sine_position_embedding(
                width, height, self.hidden_dim // 2, self.temperature, src_flatten.device
            ).to(src_flatten.dtype)
            proj_feats[enc_idx] = (
                self.encoder[i](src_flatten, pos_embed).permute(0, 2, 1).reshape(batch, channels, height, width)
            )
        inner_outs = [proj_feats[-1]]
        for idx in range(self.n_levels - 1, 0, -1):
            feat_high = self.lateral_convs[self.n_levels - 1 - idx](inner_outs[0])
            inner_outs[0] = feat_high
            upsample_feat = F.interpolate(feat_high, scale_factor=2.0, mode="nearest")
            inner_outs.insert(
                0, self.fpn_blocks[self.n_levels - 1 - idx](torch.cat([upsample_feat, proj_feats[idx - 1]], dim=1))
            )
        outs = [inner_outs[0]]
        for idx in range(self.n_levels - 1):
            downsample_feat = self.downsample_convs[idx](outs[-1])
            outs.append(self.pan_blocks[idx](torch.cat([downsample_feat, inner_outs[idx + 1]], dim=1)))
        return outs


class HybridEncoderProjector(nn.Module):
    """The hybrid encoder as RF-DETR projector: its P3 / P4 / P5 outputs, each ending with a channel LayerNorm.

    Args:
        stage_channels: Channels of each encoder output, aligned with ``stage_indices``.
        stage_indices: HGNetV2 stage index of each encoder output.
        levels: Pyramid levels to produce: the three of the hybrid encoder (``P3``, ``P4``, ``P5``).
        out_channels: Decoder width (256 in DETRPose-L).
    """

    def __init__(self, stage_channels: list[int], stage_indices: list[int], levels: list[str], out_channels: int):
        super().__init__()
        stages = [hgnetv2_level_to_stage(level) for level in levels]
        if stages != [1, 2, 3]:
            raise ValueError(f"the hybrid encoder outputs P3, P4 and P5 together, got levels {levels}")
        missing = sorted(set(stages) - set(stage_indices))
        if missing:
            raise ValueError(f"levels {levels} need HGNetV2 stages {missing}; the encoder outputs {stage_indices}")
        self.inputs = [stage_indices.index(stage) for stage in stages]
        self.hybrid = HybridEncoder([stage_channels[i] for i in self.inputs], hidden_dim=out_channels)
        self.norms = nn.ModuleList([cast(nn.Module, get_norm("LN", out_channels)) for _ in levels])

    def forward(self, x: list[Tensor]) -> list[Tensor]:
        """Return one ``(B, out_channels, H, W)`` map per level, highest resolution first."""
        outs = self.hybrid([x[i] for i in self.inputs])
        return [norm(out) for norm, out in zip(self.norms, outs)]


class HybridKeypointProjector(nn.Module):
    """Second projector of the HD model: the maps the keypoint tokens (and the keypoint fine map) read.

    Its inputs are the hybrid encoder's normalised outputs; per level, a 1x1 convolution and a channel LayerNorm give
    a map of its own, the counterpart of the second projector (``dual_projector_kp_only``) of the DINOv2 models the
    decoder is loaded from. Backbone alignment matches these maps to that second projector's map, and the hybrid
    encoder's levels to the first one's, so each trained reader keeps the map it was trained on. Every convolution
    starts as the identity: before alignment the maps are the hybrid encoder's own.

    Args:
        channels: Decoder width (input and output channels).
        levels: Indices into the hybrid encoder's outputs (0 = P3, 1 = P4, 2 = P5), one keypoint map each.

    Examples:
        >>> head = HybridKeypointProjector(4, [0, 1])
        >>> x = torch.randn(1, 4, 4, 4)
        >>> out = head([x, x[..., ::2, ::2], x[..., ::4, ::4]])
        >>> [tuple(m.shape) for m in out], bool(torch.equal(head.convs[1].weight[:, :, 0, 0], torch.eye(4)))
        ([(1, 4, 4, 4), (1, 4, 2, 2)], True)
    """

    def __init__(self, channels: int, levels: list[int]) -> None:
        super().__init__()
        if not levels or sorted(set(levels)) != list(levels):
            raise ValueError(f"keypoint map levels must be distinct and ascending, got {levels}")
        self.levels = list(levels)
        self.convs = nn.ModuleList([nn.Conv2d(channels, channels, 1) for _ in levels])
        with torch.no_grad():
            for conv in self.convs:
                conv.weight.copy_(torch.eye(channels)[:, :, None, None])
                conv.bias.zero_()
        self.norms = nn.ModuleList([cast(nn.Module, get_norm("LN", channels)) for _ in levels])

    def forward(self, maps: list[Tensor]) -> list[Tensor]:
        """Return one keypoint map per configured level, from the hybrid encoder's normalised outputs."""
        return [norm(conv(maps[level])) for level, conv, norm in zip(self.levels, self.convs, self.norms)]


def detrpose_state_parts(state: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Split a DETRPose model state into its encoder (``backbone.*``) and hybrid encoder (``encoder.*``) weights.

    Args:
        state: The DETRPose ``"model"`` (or ``"ema"`` ``"module"``) state dict.

    Returns:
        ``(encoder_state, hybrid_state)`` with those prefixes removed.

    Raises:
        ValueError: If either part is empty.

    Examples:
        >>> enc, hyb = detrpose_state_parts({"backbone.stem.w": 1, "encoder.input_proj.w": 2, "transformer.x": 3})
        >>> list(enc), list(hyb)
        (['stem.w'], ['input_proj.w'])
    """
    encoder_state = {k[len(DETRPOSE_ENCODER_PREFIX) :]: v for k, v in state.items() if k.startswith("backbone.")}
    hybrid_state = {k[len(DETRPOSE_HYBRID_PREFIX) :]: v for k, v in state.items() if k.startswith("encoder.")}
    if not encoder_state or not hybrid_state:
        raise ValueError("DETRPose checkpoint: no backbone.* or no encoder.* weights")
    return encoder_state, hybrid_state


def load_detrpose_weights(encoder: HGNetV2, projector: HybridEncoderProjector, path: str) -> tuple[int, int]:
    """Load the HGNetV2 and hybrid-encoder weights of a DETRPose checkpoint (e.g. the released DETRPose-L COCO one).

    The EMA weights are used when the checkpoint has them (``"ema"`` ``"module"``), else ``"model"``. Stages the
    encoder does not build are skipped; every other tensor must match by name and shape (strict on both modules
    except the projector's LayerNorms, which DETRPose does not have).

    Args:
        encoder: The HGNetV2 encoder.
        projector: The hybrid-encoder projector.
        path: Path of the DETRPose checkpoint.

    Returns:
        Numbers of tensors loaded into the encoder and into the hybrid encoder.

    Raises:
        RuntimeError: If a tensor of either module is missing from the checkpoint or has another shape.
    """
    from rfdetr.utilities.io import _safe_torch_load

    checkpoint = _safe_torch_load(path)
    if "ema" in checkpoint and isinstance(checkpoint["ema"], dict) and "module" in checkpoint["ema"]:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint["model"]
    encoder_state, hybrid_state = detrpose_state_parts(state)
    built = {name for name in encoder.state_dict()}
    encoder_state = {k: v for k, v in encoder_state.items() if k in built or not k.startswith("stages.")}
    encoder.load_state_dict(encoder_state, strict=True)
    projector.hybrid.load_state_dict(hybrid_state, strict=True)
    logger.info(
        "HGNetV2 + hybrid encoder: %d + %d tensors loaded from the DETRPose checkpoint %s",
        len(encoder_state),
        len(hybrid_state),
        path,
    )
    return len(encoder_state), len(hybrid_state)


def hgnetv2_param_groups(encoder: HGNetV2, args: Any, prefix: str) -> dict[str, dict[str, Any]]:
    """Per-parameter LR / weight decay of the HGNetV2 encoder: one encoder LR, no layer-wise decay.

    DETRPose-L trains its whole HGNetV2 at one LR (1e-5, a tenth of the rest; configs/detrpose/detrpose_hgnetv2_l.py)
    with one weight decay. Here that LR is ``lr_encoder * lr_component_decay ** 2``, the encoder LR rule of the other
    RF-DETR encoders. With frozen batch norm the encoder's trainable tensors are its convolutions.

    Args:
        encoder: The HGNetV2 encoder.
        args: Namespace with ``lr_encoder``, ``lr_component_decay``, ``weight_decay``.
        prefix: Name prefix of the encoder inside the model (``backbone.0.encoder``).

    Returns:
        ``{full_name: {"params", "lr", "weight_decay"}}`` for every trainable encoder parameter.
    """
    return {
        f"{prefix}.{name}": {
            "params": param,
            "lr": args.lr_encoder * args.lr_component_decay**2,
            "weight_decay": args.weight_decay,
        }
        for name, param in encoder.named_parameters()
        if param.requires_grad
    }
