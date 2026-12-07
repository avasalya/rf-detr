# ------------------------------------------------------------------------
# COMET3D: NAF feature upsampling for RF-DETR keypoints
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Re-implementation of NAF (https://github.com/valeoai/NAF, Apache-2.0):
#   Chambon et al. 2025, "NAF: Zero-Shot Feature Upsampling via Neighborhood Attention Filtering",
#   https://arxiv.org/abs/2511.18452
# Module names follow the original so its released weights (naf_release.pth) load unchanged.
# ------------------------------------------------------------------------
"""NAF: image-guided upsampling of a feature map, in plain PyTorch.

The original computes its cross-scale neighborhood attention with the ``natten`` CUDA extension. Here the same
attention is written with an index gather and a matrix product, so it needs no extra package and stays exportable:

1. The image encoder turns the image into a guide map at the output resolution, with a rotary position embedding.
2. Keys are the guide map average-pooled to the feature resolution; queries are the guide map itself.
3. Every output cell attends to the ``kernel x kernel`` feature cells around its parent cell (at the border the
   window is shifted inside the map, as ``natten`` does), and returns the attention-weighted mean of their features.

The output is therefore a per-cell weighted average of the input features: no new channels, no retraining of the
consumer. Only the image encoder has weights; they are frozen here.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from rfdetr.utilities.logger import get_logger

logger = get_logger()

__all__ = ["NAF", "NAFImageEncoder", "neighborhood_index", "neighborhood_attention"]


class _EncBlock(nn.Module):
    """Pre-norm block of the NAF image encoder: (GroupNorm, SiLU, conv) twice, no residual."""

    def __init__(self, channels: int, kernel_size: int, num_groups: int = 8) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.norm1 = nn.GroupNorm(num_groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=padding, padding_mode="reflect")
        self.norm2 = nn.GroupNorm(num_groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=padding, padding_mode="reflect")

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(F.silu(self.norm1(x)))
        out: Tensor = self.conv2(F.silu(self.norm2(x)))
        return out


def _encoder(channels: int, kernel_size: int, num_layers: int) -> nn.Sequential:
    """Input conv followed by ``num_layers`` blocks, all with the same kernel size."""
    return nn.Sequential(
        nn.Conv2d(3, channels, kernel_size, padding=kernel_size // 2, padding_mode="reflect"),
        *[_EncBlock(channels, kernel_size) for _ in range(num_layers)],
    )


class _RoPE(nn.Module):
    """Axial rotary position embedding with fixed periods (inference form: no coordinate augmentation)."""

    def __init__(self, embed_dim: int, num_heads: int, base: float = 100.0) -> None:
        super().__init__()
        if embed_dim % (4 * num_heads) != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by 4 * num_heads ({4 * num_heads})")
        self.num_heads = num_heads
        head_dim = embed_dim // num_heads
        self.register_buffer("periods", base ** (2 * torch.arange(head_dim // 4) / (head_dim // 2)), persistent=True)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        periods = torch.as_tensor(self.periods, dtype=torch.float32)
        ys = 2.0 * (torch.arange(height, device=x.device, dtype=torch.float32) + 0.5) / height - 1.0
        xs = 2.0 * (torch.arange(width, device=x.device, dtype=torch.float32) + 0.5) / width - 1.0
        coords = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).flatten(0, 1)  # [HW, 2]
        angles = (2 * math.pi * coords[:, :, None] / periods[None, None, :]).flatten(1, 2).tile(2)  # [HW, D]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        x = x.view(batch, self.num_heads, channels // self.num_heads, height * width).transpose(2, 3)  # [B, n, HW, D]
        first, second = x.chunk(2, dim=-1)
        x = x * cos + torch.cat([-second, first], dim=-1) * sin
        return x.transpose(2, 3).reshape(batch, channels, height, width)


class NAFImageEncoder(nn.Module):
    """Guide map of NAF: two conv encoders (1x1 and 3x3) on the image, pooled to the output size, then RoPE.

    Args:
        dim: Channels of the guide map (half from each encoder).
        heads_rope: Heads of the rotary position embedding.
        img_layers: Blocks per encoder.
        rope_base: Base of the rotary periods.
    """

    def __init__(self, dim: int = 256, heads_rope: int = 4, img_layers: int = 2, rope_base: float = 100.0) -> None:
        super().__init__()
        self.encoder = _encoder(dim // 2, 1, img_layers)
        self.sem_encoder = _encoder(dim // 2, 3, img_layers)
        self.rope = _RoPE(dim, heads_rope, rope_base)

    def forward(self, image: Tensor, output_size: tuple[int, int], guide_factor: int = 4) -> Tensor:
        """Encode ``image`` into a guide map of ``output_size``.

        Args:
            image: Normalized image ``[B, 3, H, W]``.
            output_size: ``(height, width)`` of the guide map.
            guide_factor: The image is first shrunk to at most ``guide_factor x output_size`` (4 in the original).

        Returns:
            Guide map ``[B, dim, *output_size]``.
        """
        max_h = min(image.shape[-2], guide_factor * output_size[0], guide_factor * output_size[1])
        max_w = min(image.shape[-1], guide_factor * output_size[1], guide_factor * output_size[0])
        if image.shape[-2] > guide_factor * output_size[0] or image.shape[-1] > guide_factor * output_size[1]:
            image = F.interpolate(image, size=(max_h, max_w), mode="bilinear", align_corners=False)
        x = torch.cat([self.encoder(image), self.sem_encoder(image)], dim=1)
        guide: Tensor = self.rope(F.adaptive_avg_pool2d(x, output_size))
        return guide


def neighborhood_index(height: int, width: int, kernel_size: int, device: torch.device | None = None) -> Tensor:
    """Flat indices of the ``kernel x kernel`` cells around every cell, the window shifted to stay inside the map.

    Args:
        height: Map height (>= ``kernel_size``).
        width: Map width (>= ``kernel_size``).
        kernel_size: Odd window size.
        device: Device of the result.

    Returns:
        ``[height * width, kernel_size ** 2]`` indices into the flattened ``height x width`` map.

    Examples:
        >>> neighborhood_index(3, 4, 3)[0].tolist()  # corner cell: the window is shifted inside
        [0, 1, 2, 4, 5, 6, 8, 9, 10]
        >>> neighborhood_index(3, 4, 3)[6].tolist()  # cell (1, 2): centered
        [1, 2, 3, 5, 6, 7, 9, 10, 11]
    """
    if kernel_size % 2 != 1 or height < kernel_size or width < kernel_size:
        raise ValueError(f"kernel_size {kernel_size} must be odd and fit in the {height} x {width} map")
    half = kernel_size // 2
    steps = torch.arange(kernel_size, device=device)
    rows = (torch.arange(height, device=device) - half).clamp(0, height - kernel_size)[:, None] + steps  # [h, k]
    cols = (torch.arange(width, device=device) - half).clamp(0, width - kernel_size)[:, None] + steps  # [w, k]
    index = rows[:, None, :, None] * width + cols[None, :, None, :]  # [h, w, k, k]
    return index.reshape(height * width, kernel_size * kernel_size)


def neighborhood_attention(queries: Tensor, keys: Tensor, values: Tensor, num_heads: int, kernel_size: int) -> Tensor:
    """Cross-scale neighborhood attention: every query cell averages the values around its parent cell.

    Args:
        queries: Guide map at the output resolution ``[B, C, h * s_h, w * s_w]``.
        keys: Guide map at the feature resolution ``[B, C, h, w]``.
        values: Features ``[B, V, h, w]`` (``V`` divisible by ``num_heads``).
        num_heads: Attention heads; head ``i`` of the queries weights head ``i`` of the values.
        kernel_size: Window size, in feature cells.

    Returns:
        Upsampled features ``[B, V, h * s_h, w * s_w]``.

    Examples:
        >>> q, k, v = torch.zeros(1, 8, 18, 18), torch.zeros(1, 8, 9, 9), torch.ones(1, 4, 9, 9)
        >>> out = neighborhood_attention(q, k, v, num_heads=4, kernel_size=9)
        >>> out.shape, bool(torch.allclose(out, torch.ones(())))
        (torch.Size([1, 4, 18, 18]), True)
    """
    batch, channels, out_h, out_w = queries.shape
    height, width = keys.shape[-2:]
    value_dim = values.shape[1]
    if out_h % height != 0 or out_w % width != 0:
        raise ValueError(f"output size {(out_h, out_w)} must be a multiple of the feature size {(height, width)}")
    if channels % num_heads != 0 or value_dim % num_heads != 0:
        raise ValueError(f"channels ({channels}, {value_dim}) must be divisible by num_heads {num_heads}")
    scale_h, scale_w = out_h // height, out_w // width
    head_dim = channels // num_heads
    cells, sub = height * width, scale_h * scale_w
    index = neighborhood_index(height, width, kernel_size, device=queries.device)  # [cells, window]

    # [B, n, cells, sub, d]: the sub = s_h * s_w output cells of every feature cell
    q = queries.view(batch, num_heads, head_dim, height, scale_h, width, scale_w)
    q = q.permute(0, 1, 3, 5, 4, 6, 2).reshape(batch, num_heads, cells, sub, head_dim)
    # [B, n, cells, window, d]: the neighbors of every feature cell
    k = keys.view(batch, num_heads, head_dim, cells)[:, :, :, index].permute(0, 1, 3, 4, 2)
    weights = (torch.matmul(q, k.transpose(-1, -2)) * head_dim**-0.5).softmax(dim=-1)  # [B, n, cells, sub, window]
    v = values.view(batch, num_heads, value_dim // num_heads, cells)[:, :, :, index].permute(0, 1, 3, 4, 2)
    out = torch.matmul(weights.to(v.dtype), v)  # [B, n, cells, sub, V / n]
    out = out.view(batch, num_heads, height, width, scale_h, scale_w, value_dim // num_heads)
    return out.permute(0, 1, 6, 2, 4, 3, 5).reshape(batch, value_dim, out_h, out_w)


class NAF(nn.Module):
    """Frozen NAF upsampler: ``features [B, V, h, w]`` -> ``[B, V, scale * h, scale * w]``, guided by the image.

    The image encoder is frozen and always in eval mode; gradients still flow to ``features`` (the output is a
    weighted average of them).

    Args:
        scale: Integer upsampling factor.
        weights: Path of the released ``naf_release.pth``; ``None`` leaves the image encoder at random init (tests).
        guide_factor: Image size given to the image encoder, as a multiple of the output size (original: 4).
        dim: Guide map channels.
        heads_attn: Attention heads.
        heads_rope: Rotary embedding heads.
        kernel_size: Attention window, in feature cells.

    Examples:
        >>> naf = NAF(scale=3)
        >>> naf(torch.zeros(1, 3, 108, 108), torch.ones(1, 16, 9, 9)).shape
        torch.Size([1, 16, 27, 27])
    """

    def __init__(
        self,
        scale: int = 3,
        weights: str | Path | None = None,
        guide_factor: int = 4,
        dim: int = 256,
        heads_attn: int = 4,
        heads_rope: int = 4,
        kernel_size: int = 9,
    ) -> None:
        super().__init__()
        if scale < 1 or guide_factor < 1:
            raise ValueError(f"scale ({scale}) and guide_factor ({guide_factor}) must be >= 1")
        self.scale = int(scale)
        self.guide_factor = int(guide_factor)
        self.heads_attn = heads_attn
        self.kernel_size = kernel_size
        self.image_encoder = NAFImageEncoder(dim=dim, heads_rope=heads_rope)
        if weights is not None:
            path = Path(weights)
            if not path.is_file():
                raise FileNotFoundError(f"NAF weights not found: {path}")
            self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            logger.info("NAF: loaded %s (scale %d, guide factor %d)", path, self.scale, self.guide_factor)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "NAF":
        """Stay in eval mode: the module is frozen."""
        return super().train(False)

    def forward(self, image: Tensor, features: Tensor) -> Tensor:
        """Upsample ``features`` by ``scale``.

        Args:
            image: Normalized input image ``[B, 3, H, W]``.
            features: Feature map ``[B, V, h, w]``.

        Returns:
            ``[B, V, scale * h, scale * w]``.
        """
        height, width = features.shape[-2:]
        output_size = (height * self.scale, width * self.scale)
        with torch.no_grad():
            queries = self.image_encoder(image, output_size, self.guide_factor)
            keys = F.adaptive_avg_pool2d(queries, (height, width))
        return neighborhood_attention(queries, keys, features, self.heads_attn, self.kernel_size)
