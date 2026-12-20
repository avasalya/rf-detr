# ------------------------------------------------------------------------
# COMET3D: AnyUp's windowed cross-attention computed inside the windows only (same output, less memory)
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""AnyUp's cross-attention block with only the scores inside each query's window kept.

AnyUp ("AnyUp: Universal Feature Upsampling", ICLR 2026, https://arxiv.org/abs/2510.12764) lets every output cell
attend to the keys inside a window around it (``window_ratio`` of the image per side). The paper's code
(``rfdetr.models.anyup.layers.attention.CrossAttentionBlock``) builds a dense mask over all keys and runs
``torch.nn.MultiheadAttention`` on every query-key pair: batch x heads x queries x keys entries per copy, several
copies kept for the backward pass. On a 768 px training batch of 4 that is 4 x 4 x 36,864 x 4,096 = 2.4 G entries per
copy; it ran the comet2d_anyup training out of GPU memory (76 GB in use).

``WindowCrossAttentionBlock`` gives the same output from the same weights (state dict keys unchanged):

* the same windows (the paper's ``window2d``: a key is in the window when its row and column are in the bounds);
* the same attention weights (``MultiheadAttention`` with ``need_weights=True``: the input projection of queries and
  keys, the query scaled by ``head_dim ** -0.5``, softmax over the window, the mean over heads);
* applied to the raw features (``value``) as the paper's ``CrossAttention`` does.

Per chunk of queries the scores against all keys are computed, only the window's are kept (``gather``), and the
head-averaged weights are put back on the key grid (``scatter_add``) to weight the features. The backward pass then
keeps the window's weights and one head-averaged map, not the per-head dense scores.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from torch.utils.checkpoint import checkpoint as checkpoint_fn

from rfdetr.models.anyup.layers.attention.attention_masking import window2d
from rfdetr.models.anyup.layers.attention.chunked_attention import CrossAttention, CrossAttentionBlock
from rfdetr.models.anyup.utils.img import create_coordinate

# Queries per chunk. Memory only: the output does not depend on it (each query's weights use its own scores).
QUERY_CHUNK = 4096


@lru_cache(maxsize=32)
def window_index(
    height: int, width: int, key_height: int, key_width: int, ratio: float, device: str
) -> tuple[Tensor, Tensor]:
    """The keys inside each query's window, as the paper's ``compute_attention_mask`` allows them.

    Args:
        height: Query grid rows.
        width: Query grid columns.
        key_height: Key grid rows.
        key_width: Key grid columns.
        ratio: Window half size as a fraction of the image (``window_ratio``).
        device: Device of the returned tensors.

    Returns:
        ``(index, valid)``, both ``[height * width, n]`` with ``n`` the largest window: row-major key indices and
        whether the slot holds a key of the window (padding slots point to key 0).

    Examples:
        >>> index, valid = window_index(4, 4, 2, 2, 0.1, "cpu")
        >>> tuple(index.shape), int(valid.sum(1).min()) >= 1
        ((16, 1), True)
    """
    windows = window2d((key_height, key_width), (height, width), ratio, device=device).reshape(-1, 4)
    r0, r1, c0, c1 = windows.unbind(-1)
    rows_max = int((r1 - r0).max())
    cols_max = int((c1 - c0).max())
    rows = r0[:, None, None] + torch.arange(rows_max, device=device)[None, :, None]
    cols = c0[:, None, None] + torch.arange(cols_max, device=device)[None, None, :]
    valid = (rows < r1[:, None, None]) & (cols < c1[:, None, None])
    index = torch.where(valid, rows * key_width + cols, torch.zeros_like(rows))
    return index.reshape(len(windows), -1), valid.reshape(len(windows), -1)


def _chunk_output(query: Tensor, key: Tensor, value: Tensor, index: Tensor, valid: Tensor) -> Tensor:
    """One chunk of ``window_attention``: ``[B, heads, q, d]`` queries, ``[B, heads, K, d]`` keys -> ``[B, q, C]``."""
    batch, heads = query.shape[:2]
    scores = torch.matmul(query, key.transpose(-2, -1))
    scores = scores.gather(-1, index.expand(batch, heads, -1, -1))
    scores = scores.masked_fill(~valid, float("-inf"))
    weights = scores.softmax(-1).mean(1)
    dense = weights.new_zeros(batch, len(index), key.shape[2])
    dense = dense.scatter_add(-1, index.expand(batch, -1, -1), weights)
    return torch.matmul(dense.to(value.dtype), value)


def window_attention(
    attention: CrossAttention,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    index: Tensor,
    valid: Tensor,
    chunk: int,
    checkpoint: bool = False,
) -> Tensor:
    """``attention``'s output (the paper's ``CrossAttention`` with its window mask) from the window's scores only.

    Args:
        attention: The paper's ``CrossAttention`` (its norms and ``MultiheadAttention`` weights are used).
        query: ``[B, Q, D]`` queries.
        key: ``[B, K, D]`` keys.
        value: ``[B, K, C]`` features the weights are applied to.
        index: ``[Q, n]`` keys of each query's window (``window_index``).
        valid: ``[Q, n]`` slots that hold a key of the window.
        chunk: Queries per chunk.
        checkpoint: Keep no chunk's scores for the backward pass; each chunk is computed again there
            (``torch.utils.checkpoint``). Same output and gradients. With a large window (0.2 on 106 x 106 keys: about
            1,850 keys per query, 101,124 queries at 1272 px) the kept weights of a batch of 4 would need about
            18 GB per copy.

    Returns:
        ``[B, Q, C]``.
    """
    mha = attention.attention
    query = attention.norm_q(query)
    key = attention.norm_k(key)
    heads = mha.num_heads
    head_dim = mha.embed_dim // heads
    weight_q, weight_k, _ = mha.in_proj_weight.chunk(3)
    bias_q, bias_k = (None, None) if mha.in_proj_bias is None else mha.in_proj_bias.chunk(3)[:2]
    batch, num_queries, _ = query.shape
    num_keys = key.shape[1]
    q = F.linear(query, weight_q, bias_q).view(batch, num_queries, heads, head_dim).transpose(1, 2)
    q = q * head_dim**-0.5
    k = F.linear(key, weight_k, bias_k).view(batch, num_keys, heads, head_dim).transpose(1, 2)
    recompute = checkpoint and torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, value))
    outputs = []
    for start in range(0, num_queries, chunk):
        args = (q[:, :, start : start + chunk], k, value, index[start : start + chunk], valid[start : start + chunk])
        if recompute:
            outputs.append(checkpoint_fn(_chunk_output, *args, use_reentrant=False))
        else:
            outputs.append(_chunk_output(*args))
    return torch.cat(outputs, 1)


class WindowCrossAttentionBlock(CrossAttentionBlock):
    """The paper's ``CrossAttentionBlock`` (same parameters and output) computed inside the windows only.

    Without a window (``window_ratio`` 0) or when the attention map is asked for (``store_attn``, ``vis_attn``) the
    paper's dense code runs. ``checkpoint_chunks`` recomputes each query chunk in the backward pass
    (``window_attention(checkpoint=True)``).
    """

    checkpoint_chunks: bool = False

    def forward(  # type: ignore[override]
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        q_chunk_size: int | None = None,
        store_attn: bool | None = None,
        vis_attn: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        if self.window_ratio <= 0 or store_attn or vis_attn:
            return super().forward(q, k, v, q_chunk_size=q_chunk_size, store_attn=store_attn, vis_attn=vis_attn)
        q = self.conv2d(q)
        batch, _, height, width = q.shape
        _, _, key_height, key_width = k.shape
        channels = v.shape[1]
        index, valid = window_index(height, width, key_height, key_width, float(self.window_ratio), str(q.device))
        out = window_attention(
            self.cross_attn,
            q.permute(0, 2, 3, 1).reshape(batch, height * width, -1),
            k.permute(0, 2, 3, 1).reshape(batch, key_height * key_width, -1),
            v.permute(0, 2, 3, 1).reshape(batch, key_height * key_width, channels),
            index,
            valid,
            q_chunk_size or QUERY_CHUNK,
            checkpoint=self.checkpoint_chunks,
        )
        return out.view(batch, height, width, channels).permute(0, 3, 1, 2)


def use_window_attention(anyup: torch.nn.Module) -> None:
    """Swap ``anyup.cross_decode`` (the paper's block) for ``WindowCrossAttentionBlock`` with the same weights."""
    dense = anyup.cross_decode
    if not isinstance(dense, CrossAttentionBlock) or isinstance(dense, WindowCrossAttentionBlock):
        return
    mha = dense.cross_attn.attention
    block = WindowCrossAttentionBlock(mha.embed_dim, mha.num_heads, window_ratio=dense.window_ratio)
    block.load_state_dict(dense.state_dict())
    anyup.cross_decode = block.to(mha.in_proj_weight.device)


def anyup_upsample(
    anyup: torch.nn.Module,
    image: Tensor,
    key_features: Tensor,
    values: Tensor,
    output_size: tuple[int, int],
    checkpoint_keys: bool = False,
) -> Tensor:
    """AnyUp's forward with the attention computed from ``key_features`` and applied to ``values``.

    The paper's ``AnyUp.forward`` uses one map for both: the keys combine the image with the map, and the output is
    the attention-weighted mix of the same map. Here the keys come from ``key_features`` (the features AnyUp was
    trained on, e.g. the encoder's last block) and the same weights mix ``values``, any map on ``key_features``'
    grid (e.g. those features and a projector's map, concatenated). With ``values`` = ``key_features`` this is
    ``anyup(image, key_features, output_size)``.

    Args:
        anyup: ``rfdetr.models.anyup.model.AnyUp``.
        image: ``[B, 3, H, W]`` normalized images.
        key_features: ``[B, C, h, w]`` features the keys are built from.
        values: ``[B, C_v, h, w]`` maps the attention weights mix.
        output_size: ``(H_out, W_out)``.
        checkpoint_keys: Keep none of the feature unification's tensors for the backward pass; each image's is
            computed again there (``torch.utils.checkpoint``). Same output and gradients. Its softmax output is
            ``[128, C, h, w]`` per image: 661 M values (2.6 GB in float32) for 384 channels on 116 x 116 keys.

    Returns:
        ``[B, C_v, H_out, W_out]``.
    """
    if tuple(values.shape[-2:]) != tuple(key_features.shape[-2:]):
        raise ValueError(f"anyup_upsample: values {tuple(values.shape)} and keys {tuple(key_features.shape)} differ")
    model: Any = anyup
    enc = model.image_encoder(image)
    height = enc.shape[-2]
    coords = create_coordinate(height, enc.shape[-1], device=enc.device, dtype=enc.dtype)
    enc = enc.permute(0, 2, 3, 1).view(enc.shape[0], -1, enc.shape[1])
    enc = model.rope(enc, coords)
    enc = enc.view(enc.shape[0], height, -1, enc.shape[-1]).permute(0, 3, 1, 2)
    q = F.adaptive_avg_pool2d(model.query_encoder(enc), output_size=output_size)
    k = F.adaptive_avg_pool2d(model.key_encoder(enc), output_size=tuple(key_features.shape[-2:]))
    # AnyUp's feature unification builds a [B, 128 * C, h, w] tensor: with the 384 DINOv2 channels on the 106 x 106
    # grid of 1272 px, batch 4 passes 2**31 elements and the convolution fails (cuDNN 32-bit indexing; job check
    # 2026-12-18 at 1392 px). Its encoder normalizes with GroupNorm (per image), so one image at a time gives the
    # same keys.
    normalized = F.normalize(key_features, dim=1)
    recompute = checkpoint_keys and torch.is_grad_enabled() and normalized.requires_grad
    unified = torch.cat(
        [
            checkpoint_fn(model.key_features_encoder, one, use_reentrant=False)
            if recompute
            else model.key_features_encoder(one)
            for one in normalized.split(1)
        ],
        dim=0,
    )
    k = model.aggregation(torch.cat([k, unified], dim=1))
    return model.cross_decode(q, k, values)
