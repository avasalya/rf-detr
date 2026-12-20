# ------------------------------------------------------------------------
# COMET3D: DINOv3 ViT backbone for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""DINOv3 ViT encoder (``encoder: dinov3_vit_<size>``).

Wraps the Hugging Face ``DINOv3ViTBackbone`` ("DINOv3", Simeoni et al., 2025, https://arxiv.org/abs/2508.10104): patch
16, rotary position embeddings computed from the input size (no position table, so any input size works without
interpolation), 4 register tokens. The feature map of ``out_feature_indexes`` entry ``i`` is the output after ``i``
blocks, passed through the model's final LayerNorm, as ``DINOv3ViTBackbone`` returns it. The maps go to the same
``MultiScaleProjector`` the DINOv2 encoder feeds.

``num_windows = 1`` (default) is the released architecture: every block attends over the whole image. With
``num_windows = w > 1`` the blocks in ``window_block_indexes`` attend inside ``w x w`` windows, as the RF-DETR DINOv2
encoder does ("Exploring Plain Vision Transformer Backbones for Object Detection", Li et al., 2022,
https://arxiv.org/abs/2203.16527). Each window carries its own copy of the class and register tokens, and every patch
keeps the rotary angles of its place in the whole image. This departs from the pretraining and needs fine-tuning.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers import DINOv3ViTBackbone, DINOv3ViTConfig

from rfdetr.models.backbone.dinov2 import compute_window_block_indexes
from rfdetr.utilities.logger import get_logger

logger = get_logger()

__all__ = ["VIT_ENCODER_PREFIX", "DinoV3ViT", "is_dinov3_vit_encoder", "merge_windows", "split_windows"]

VIT_ENCODER_PREFIX = "dinov3_vit_"
#: Hugging Face checkpoints (LVD-1689M pretraining). Gated: accept the DINOv3 license on the model page and log in
#: (``hf auth login``) before the first download.
HF_MODEL_IDS = {
    "small": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "small_plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}
#: Architecture of each size, from ``get_dinov3_config`` in transformers'
#: ``models/dinov3_vit/convert_dinov3_vit_to_hf.py``. Used when the encoder is built without downloading weights.
ARCH = {
    "small": {
        "patch_size": 16,
        "hidden_size": 384,
        "intermediate_size": 1536,
        "num_hidden_layers": 12,
        "num_attention_heads": 6,
        "num_register_tokens": 4,
        "use_gated_mlp": False,
        "hidden_act": "gelu",
    },
    # ViT-S+: ViT-S with a gated (SwiGLU) MLP, 29 M parameters.
    "small_plus": {
        "patch_size": 16,
        "hidden_size": 384,
        "intermediate_size": 1536,
        "num_hidden_layers": 12,
        "num_attention_heads": 6,
        "num_register_tokens": 4,
        "use_gated_mlp": True,
        "hidden_act": "silu",
    },
    "base": {
        "patch_size": 16,
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "num_register_tokens": 4,
        "use_gated_mlp": False,
        "hidden_act": "gelu",
    },
}
#: Patch size of the released DINOv3 ViT models.
PATCH_SIZE = 16


def is_dinov3_vit_encoder(name: str) -> bool:
    """Return True when *name* selects the DINOv3 ViT encoder (e.g. ``dinov3_vit_small_plus``).

    Examples:
        >>> is_dinov3_vit_encoder("dinov3_vit_small_plus"), is_dinov3_vit_encoder("dinov3_convnext_tiny")
        (True, False)
    """
    return name.startswith(VIT_ENCODER_PREFIX)


def split_windows(tokens: Tensor, height: int, width: int, num_windows: int) -> Tensor:
    """Split a row-major grid of patch tokens into ``num_windows x num_windows`` windows.

    Args:
        tokens: ``(B, height * width, C)`` patch tokens, row-major.
        height: Grid rows; divisible by ``num_windows``.
        width: Grid columns; divisible by ``num_windows``.
        num_windows: Windows per side.

    Returns:
        ``(B * num_windows**2, height * width / num_windows**2, C)``: the windows of each image in row-major order,
        the tokens of a window row-major.

    Examples:
        >>> grid = torch.arange(16).view(1, 16, 1)  # 4 x 4 grid, values 0..15
        >>> split_windows(grid, 4, 4, 2)[:, :, 0].tolist()
        [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
    """
    batch, _, channels = tokens.shape
    win_h, win_w = height // num_windows, width // num_windows
    tokens = tokens.reshape(batch, num_windows, win_h, num_windows, win_w, channels)
    return tokens.permute(0, 1, 3, 2, 4, 5).reshape(batch * num_windows * num_windows, win_h * win_w, channels)


def merge_windows(tokens: Tensor, height: int, width: int, num_windows: int) -> Tensor:
    """Inverse of :func:`split_windows`.

    Args:
        tokens: ``(B * num_windows**2, height * width / num_windows**2, C)`` window tokens.
        height: Grid rows of the whole image.
        width: Grid columns of the whole image.
        num_windows: Windows per side.

    Returns:
        ``(B, height * width, C)`` patch tokens, row-major.

    Examples:
        >>> grid = torch.arange(16).view(1, 16, 1)
        >>> bool((merge_windows(split_windows(grid, 4, 4, 2), 4, 4, 2) == grid).all())
        True
    """
    channels = tokens.shape[-1]
    win_h, win_w = height // num_windows, width // num_windows
    tokens = tokens.reshape(-1, num_windows, num_windows, win_h, win_w, channels)
    return tokens.permute(0, 1, 3, 2, 4, 5).reshape(-1, height * width, channels)


class DinoV3ViT(nn.Module):
    """DINOv3 ViT returning the normalized patch maps after the blocks in ``out_feature_indexes``.

    Args:
        size: Model size: ``small`` (ViT-S/16, 21 M parameters), ``small_plus`` (ViT-S+/16, 29 M) or ``base``
            (ViT-B/16, 86 M).
        out_feature_indexes: Number of blocks after which a map is returned, ascending (e.g. ``[3, 6, 9, 12]``).
        load_weights: Load the DINOv3 LVD-1689M weights from the Hugging Face hub (or its local cache); otherwise
            random init (the weights then come from an RF-DETR checkpoint).
        patch_size: Must be 16, the patch size of the released models.
        num_windows: Windows per side for the windowed blocks; 1 keeps the released global attention everywhere.
        window_block_indexes: 0-indexed blocks that attend inside windows when ``num_windows > 1``. ``None`` uses
            RF-DETR's rule for DINOv2 (:func:`~rfdetr.models.backbone.dinov2.compute_window_block_indexes`).
        drop_path_rate: Stochastic depth of the last block; the rate rises linearly from 0 at the first block.
        gradient_checkpointing: Recompute each block in backward to save activation memory.
        shape: Input ``(height, width)`` the rotary angles are precomputed for at export.
    """

    def __init__(
        self,
        size: str = "base",
        out_feature_indexes: list[int] | None = None,
        load_weights: bool = True,
        patch_size: int = PATCH_SIZE,
        num_windows: int = 1,
        window_block_indexes: list[int] | None = None,
        drop_path_rate: float = 0.0,
        gradient_checkpointing: bool = False,
        shape: tuple[int, int] = (640, 640),
    ) -> None:
        super().__init__()
        if size not in ARCH:
            raise ValueError(f"Unknown DINOv3 ViT size {size!r}; expected one of {sorted(ARCH)}.")
        if patch_size != PATCH_SIZE:
            raise ValueError(f"DINOv3 ViT has patch size {PATCH_SIZE}, got patch_size={patch_size}.")
        if num_windows < 1:
            raise ValueError(f"num_windows must be >= 1, got {num_windows}.")
        depth = int(cast(int, ARCH[size]["num_hidden_layers"]))
        out_feature_indexes = list(out_feature_indexes) if out_feature_indexes is not None else [3, 6, 9, 12]
        if (
            not out_feature_indexes
            or sorted(set(out_feature_indexes)) != out_feature_indexes
            or not 1 <= out_feature_indexes[0]
            or out_feature_indexes[-1] > depth
        ):
            raise ValueError(
                f"out_feature_indexes must be ascending, unique and within [1, {depth}], got {out_feature_indexes}."
            )

        if load_weights:
            encoder = DINOv3ViTBackbone.from_pretrained(HF_MODEL_IDS[size])
            logger.info("Loaded DINOv3 ViT-%s weights from %s", size, HF_MODEL_IDS[size])
        else:
            encoder = DINOv3ViTBackbone(DINOv3ViTConfig(**ARCH[size]))
        self.encoder: DINOv3ViTBackbone = encoder
        # Blocks after the last returned map are never run: drop them so DDP sees no unused parameters.
        self.encoder.model.layer = nn.ModuleList(list(self.encoder.model.layer)[: out_feature_indexes[-1]])
        # Used only in DINOv3 pretraining (masked patches); frozen so the optimizer and DDP ignore it.
        self.encoder.embeddings.mask_token.requires_grad_(False)
        if drop_path_rate > 0.0:
            rates = torch.linspace(0, drop_path_rate, len(self.encoder.model.layer)).tolist()
            for layer, rate in zip(self.encoder.model.layer, rates):
                layer.drop_path = _DropPath(rate)

        if num_windows > 1:
            windowed = compute_window_block_indexes(out_feature_indexes, window_block_indexes)
            if len(set(windowed)) != len(windowed) or any(not 0 <= index < depth for index in windowed):
                raise ValueError(f"window_block_indexes must be unique and within [0, {depth}), got {windowed}.")
            self.window_block_indexes = sorted(index for index in windowed if index < out_feature_indexes[-1])
        else:
            self.window_block_indexes = []

        self.out_feature_indexes = out_feature_indexes
        self.patch_size = patch_size
        self.num_windows = num_windows
        self.num_prefix_tokens = 1 + int(self.encoder.config.num_register_tokens)
        self.gradient_checkpointing = gradient_checkpointing
        self.shape = shape
        self._out_feature_channels = [int(self.encoder.config.hidden_size)] * len(out_feature_indexes)
        self._export = False
        self._export_rope: tuple[Tensor, Tensor] | None = None

    def export(self) -> None:
        """Precompute the rotary angles for ``self.shape`` so the traced graph holds them as constants."""
        if self._export:
            return
        self._export = True
        device = self.encoder.embeddings.patch_embeddings.weight.device
        was_training = self.encoder.rope_embeddings.training
        self.encoder.rope_embeddings.eval()  # no coordinate augmentation
        with torch.no_grad():
            cos, sin = self.encoder.rope_embeddings(torch.zeros(1, 3, *self.shape, device=device))
        self.encoder.rope_embeddings.train(was_training)
        self._export_rope = (cos, sin)

    def _rope(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Rotary ``(cos, sin)`` of every patch, each ``(height * width, head_dim)``, row-major."""
        if self._export_rope is not None and tuple(x.shape[-2:]) == tuple(self.shape):
            cos, sin = self._export_rope
            return cos.to(device=x.device, dtype=x.dtype), sin.to(device=x.device, dtype=x.dtype)
        return cast("tuple[Tensor, Tensor]", self.encoder.rope_embeddings(x))

    def _block(self, index: int, tokens: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        """Run block ``index`` (with gradient checkpointing when enabled and training)."""
        layer = self.encoder.model.layer[index]
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return cast(
                Tensor,
                checkpoint(lambda t, c, s: layer(t, position_embeddings=(c, s)), tokens, *rope, use_reentrant=False),
            )
        return cast(Tensor, layer(tokens, position_embeddings=rope))

    def forward(self, x: Tensor) -> list[Tensor]:
        """Return one ``(B, C, H / 16, W / 16)`` map per entry of ``out_feature_indexes``."""
        block_size = self.patch_size * self.num_windows
        if x.shape[2] % block_size or x.shape[3] % block_size:
            raise ValueError(f"DINOv3 ViT needs input sides divisible by {block_size}, got {tuple(x.shape)}.")
        batch = x.shape[0]
        height, width = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        prefix, wins = self.num_prefix_tokens, self.num_windows * self.num_windows

        tokens = self.encoder.embeddings(x)  # (B, prefix + height * width, C)
        cos, sin = self._rope(x)
        if self.num_windows == 1:
            rope_global = (cos, sin)
            rope_window = rope_global
        else:
            # Window layout: (B * wins, prefix + patches of one window, C), every window with its own prefix tokens.
            # Global layout: (B, wins * prefix + height * width, C), all prefix tokens first, patches window by
            # window. The rotary angles follow the patches: (wins, n, head_dim) per window, flattened for global.
            cos_w = split_windows(cos[None], height, width, self.num_windows)
            sin_w = split_windows(sin[None], height, width, self.num_windows)
            rope_global = (cos_w.flatten(0, 1), sin_w.flatten(0, 1))
            rope_window = (cos_w.repeat(batch, 1, 1)[:, None], sin_w.repeat(batch, 1, 1)[:, None])
            patches = split_windows(tokens[:, prefix:], height, width, self.num_windows)
            tokens = torch.cat([tokens[:, :prefix].repeat_interleave(wins, dim=0), patches], dim=1)
        in_windows = self.num_windows > 1

        outs = []
        for index in range(len(self.encoder.model.layer)):
            windowed = index in self.window_block_indexes
            if windowed and not in_windows:
                tokens = self._to_windows(tokens, batch)
            elif not windowed and in_windows:
                tokens = self._to_global(tokens, batch)
            in_windows = windowed
            tokens = self._block(index, tokens, rope_window if windowed else rope_global)
            if index + 1 in self.out_feature_indexes:
                if self.num_windows == 1:
                    patches = tokens[:, prefix:]
                elif in_windows:
                    patches = merge_windows(tokens[:, prefix:], height, width, self.num_windows)
                else:
                    patches = merge_windows(
                        tokens[:, wins * prefix :].reshape(batch * wins, -1, tokens.shape[-1]),
                        height,
                        width,
                        self.num_windows,
                    )
                patches = self.encoder.norm(patches)
                outs.append(patches.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous())
        return outs

    def _to_global(self, tokens: Tensor, batch: int) -> Tensor:
        """Window layout -> global layout (see :meth:`forward`)."""
        prefix, channels = self.num_prefix_tokens, tokens.shape[-1]
        return torch.cat(
            [tokens[:, :prefix].reshape(batch, -1, channels), tokens[:, prefix:].reshape(batch, -1, channels)], dim=1
        )

    def _to_windows(self, tokens: Tensor, batch: int) -> Tensor:
        """Global layout -> window layout (see :meth:`forward`)."""
        prefix, wins, channels = self.num_prefix_tokens, self.num_windows * self.num_windows, tokens.shape[-1]
        return torch.cat(
            [
                tokens[:, : wins * prefix].reshape(batch * wins, prefix, channels),
                tokens[:, wins * prefix :].reshape(batch * wins, -1, channels),
            ],
            dim=1,
        )


class _DropPath(nn.Module):
    """Stochastic depth per sample ("Deep Networks with Stochastic Depth", https://arxiv.org/abs/1603.09382).

    Same computation as transformers' ``Dinov3ViTDropPath``; ``drop_prob`` may be changed during training (RF-DETR's
    drop schedule), including from 0.

    Args:
        drop_prob: Probability of dropping the residual branch of a sample.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Drop the whole tensor of a sample with probability ``drop_prob`` and rescale the kept ones."""
        if self.drop_prob == 0.0 or not self.training:
            return hidden_states
        keep_prob = 1 - self.drop_prob
        shape = (hidden_states.shape[0],) + (1,) * (hidden_states.ndim - 1)
        mask = torch.floor(torch.rand(shape, dtype=hidden_states.dtype, device=hidden_states.device) + keep_prob)
        return hidden_states.div(keep_prob) * mask
