# ------------------------------------------------------------------------
# COMET3D: part tokens, finer backbone tokens for the image tiles with faces and hands
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Part tokens: a fixed number of image tiles get tokens at half the patch size, run by a few encoder blocks.

A hand covers few patch tokens (COCO-WholeBody val at 672 px: the median hand is 36 px wide, 5.7 tokens at patch 12).
The 1272 px model has 3.6x the tokens everywhere and gains 4.0 hand AP, at 3x the latency. Here only a fixed number of
tiles gets the finer tokens, and only a few encoder blocks run them:

* scorer: a linear layer on the tokens entering the first of those blocks (detached) gives every token a face / hand
  score; it is trained with the ground-truth part boxes (``loss_part_score``), after the foreground token selector of
  "Less is More: Focus Attention for Efficient DETR" (https://arxiv.org/abs/2307.12612). Its input is detached, so
  this loss changes no other weight.
* tiles: the image is cut into tiles of ``tile`` x ``tile`` tokens; the ``num_tiles`` best-scored tiles are kept
  (in training a tile with a labelled part ranks above every tile without one).
* tokens: a tile is enlarged ``zoom`` x (2 or 3) and embedded by the encoder's own patch embedding (the same as a
  patch embedding of 1 / ``zoom`` the patch size whose kernel is the trained one resized, see "FlexiViT: One Model
  for All Patch Sizes", https://arxiv.org/abs/2212.08013), and added to the tile's current tokens resized ``zoom`` x.
  No new embedding weights.
* blocks: the tokens of a tile, with the class / register tokens of its attention window, run the given encoder
  blocks (the encoder's own weights) as one sequence per tile.
* output: a normalisation and a linear layer whose weights start at zero map the result to the decoder width; it is
  resized to the keypoint fine map's cells of the tile and added there. Before training the model is unchanged.

The tokens entering the first block are taken by a forward pre-hook on that block (``bind``): the encoder's code is
not changed.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


def part_token_targets(
    targets: list[dict[str, Tensor]],
    groups: list[tuple[int, int]],
    mask: Tensor | None,
    patch_size: int,
    grid_hw: tuple[int, int],
) -> Tensor:
    """Per-token target of the part scorer: 1 inside a labelled part's box, 0 outside, -1 on padding.

    Args:
        targets: Per-image targets with ``keypoints`` ``[n, K, 3]`` (x, y normalised by the image's own size; v).
        groups: The parts as ``[start, end)`` keypoint ranges.
        mask: ``[B, H, W]`` padding mask of the batch (True on padding), or ``None``.
        patch_size: Patch size of the token grid.
        grid_hw: ``(Hc, Wc)`` of the token grid.

    Returns:
        ``[B, Hc, Wc]`` float tensor.

    Examples:
        >>> target = {"keypoints": torch.tensor([[[0.0, 0.0, 0.0], [0.30, 0.55, 2.0], [0.55, 0.70, 2.0]]])}
        >>> part_token_targets([target], [(1, 3)], None, 12, (4, 4)).int().tolist()
        [[[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]]]
    """
    height, width = grid_hw
    device = targets[0]["keypoints"].device if targets and "keypoints" in targets[0] else torch.device("cpu")
    result = torch.zeros(len(targets), height, width, device=device)
    for image, target in enumerate(targets):
        valid_h, valid_w = height * patch_size, width * patch_size
        if mask is not None:
            valid_h = int((~mask[image, :, 0]).sum())
            valid_w = int((~mask[image, 0, :]).sum())
            pad = mask[image, ::patch_size, ::patch_size][:height, :width]
            result[image][pad.to(result.device)] = -1.0
        keypoints = target.get("keypoints")
        if keypoints is None or keypoints.shape[0] == 0:
            continue
        for start, end in groups:
            part = keypoints[:, start:end]
            for instance in part:
                labelled = instance[:, 2] > 0
                if not bool(labelled.any()):
                    continue
                xy = instance[labelled, :2]
                x0 = int(float(xy[:, 0].min()) * valid_w) // patch_size
                x1 = int(float(xy[:, 0].max()) * valid_w) // patch_size
                y0 = int(float(xy[:, 1].min()) * valid_h) // patch_size
                y1 = int(float(xy[:, 1].max()) * valid_h) // patch_size
                x0, x1 = max(x0, 0), min(x1, width - 1)
                y0, y1 = max(y0, 0), min(y1, height - 1)
                if x1 < x0 or y1 < y0:
                    continue
                region = result[image, y0 : y1 + 1, x0 : x1 + 1]
                region[region >= 0] = 1.0
    return result


class PartTokens(nn.Module):
    """Finer tokens for the best-scored face / hand tiles, run by the given encoder blocks.

    Args:
        hidden_dim: Width of the encoder tokens.
        out_dim: Width of the keypoint fine map.
        blocks: Indices of the encoder blocks that run the part tokens (neighbouring, ascending).
        patch_size: Patch size of the encoder.
        fine_stride: Stride of the keypoint fine map the output is added to.
        num_tiles: Tiles kept per image. 8 covers the parts of 90% of the COCO-WholeBody val images that have any
            (7 parts at the 90th percentile).
        tile: Side of a tile in tokens. 4 tokens = 48 px at patch 12: above the median hand (36 px) and face (46 px).
        zoom: Enlargement of a tile before the patch embedding: ``zoom`` x ``zoom`` part tokens per patch token (2 =
            patch 6, 3 = patch 4, the keypoint fine map's stride 4 at patch 12).

    Raises:
        ValueError: If ``blocks`` is empty or not a run of neighbouring blocks, a tile is no whole number of
            fine-map cells, or ``zoom`` < 2.
    """

    def __init__(
        self,
        hidden_dim: int,
        out_dim: int,
        blocks: list[int],
        patch_size: int,
        fine_stride: int,
        num_tiles: int = 8,
        tile: int = 4,
        zoom: int = 2,
    ) -> None:
        super().__init__()
        self.blocks = [int(block) for block in blocks]
        if not self.blocks or self.blocks != list(range(self.blocks[0], self.blocks[0] + len(self.blocks))):
            raise ValueError(f"part tokens: blocks must be neighbouring and ascending, got {blocks}")
        if (tile * patch_size) % fine_stride:
            raise ValueError(
                f"part tokens: a tile of {tile * patch_size} px is no whole number of stride-{fine_stride} cells"
            )
        if zoom < 2:
            raise ValueError(f"part tokens: zoom must be at least 2, got {zoom}")
        self.zoom = int(zoom)
        self.patch_size = patch_size
        self.num_tiles = num_tiles
        self.tile = tile
        self.cells = tile * patch_size // fine_stride
        self.out_dim = out_dim
        self.scorer = nn.Linear(hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        # The encoder is the backbone's module, not this one's: kept in a tuple so it is not registered twice.
        self._encoder: tuple[Any, ...] = ()
        self._hidden: Tensor | None = None

    def bind(self, encoder: nn.Module) -> None:
        """Attach to the windowed DINOv2 ``encoder`` (``embeddings``, ``encoder.layer``, ``config``).

        Raises:
            ValueError: If the encoder has too few blocks or uses gradient checkpointing (the captured tokens would
                carry no gradient).
        """
        layers = encoder.encoder.layer  # type: ignore[union-attr]
        if self.blocks[-1] >= len(layers):
            raise ValueError(f"part tokens: the encoder has {len(layers)} blocks, got blocks {self.blocks}")
        if getattr(encoder.encoder, "gradient_checkpointing", False):
            raise ValueError("part tokens cannot be combined with gradient_checkpointing")
        self._encoder = (encoder,)
        layers[self.blocks[0]].register_forward_pre_hook(self._capture)

    def _capture(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        self._hidden = args[0]

    def _tiles(self, grid: Tensor, size: int, index: Tensor) -> Tensor:
        """``[B, Hy, Wx, D]`` cut into ``size`` x ``size`` tiles -> those at ``index``: ``[B, K, size, size, D]``."""
        batch, height, width, dim = grid.shape
        rows, columns = height // size, width // size
        tiles = grid[:, : rows * size, : columns * size].reshape(batch, rows, size, columns, size, dim)
        tiles = tiles.permute(0, 1, 3, 2, 4, 5).reshape(batch, rows * columns, size, size, dim)
        return torch.gather(tiles, 1, index[:, :, None, None, None].expand(-1, -1, size, size, dim))

    def forward(
        self, images: Tensor, mask: Tensor | None = None, token_targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Part-token features for the keypoint fine map, and the scorer's logits.

        Call after the backbone has run on ``images`` (the hook holds the tokens of that run).

        Args:
            images: ``[B, 3, H, W]`` normalized input images.
            mask: ``[B, H, W]`` padding mask (True on padding), or ``None`` (export).
            token_targets: ``[B, Hc, Wc]`` scorer targets (``part_token_targets``) in training, else ``None``.

        Returns:
            ``(features, scores)``: ``[B, out_dim, rows * cells, columns * cells]`` (zero outside the kept tiles;
            ``rows``, ``columns`` = whole tiles of the token grid) and ``[B, Hc, Wc]`` logits.

        Raises:
            RuntimeError: If the backbone has not run since the last call.
        """
        hidden = self._hidden
        if hidden is None or not self._encoder:
            raise RuntimeError("part tokens: no encoder tokens captured (bind the encoder and run the backbone first)")
        encoder = self._encoder[0]
        windows = int(encoder.config.num_windows)
        prefix_len = 1 + int(encoder.config.num_register_tokens)
        batch = images.shape[0]
        grid_h, grid_w = images.shape[-2] // self.patch_size, images.shape[-1] // self.patch_size
        window_h, window_w = grid_h // windows, grid_w // windows
        dim = hidden.shape[-1]
        prefix = hidden[:, :prefix_len].reshape(batch, windows * windows, prefix_len, dim)
        # Undo the encoder's windowing: [B * windows^2, window_h * window_w, C] -> [B, Hc, Wc, C].
        grid = hidden[:, prefix_len:].reshape(batch, windows, windows, window_h, window_w, dim)
        grid = grid.permute(0, 1, 3, 2, 4, 5).reshape(batch, grid_h, grid_w, dim)

        scores = self.scorer(grid.detach()).squeeze(-1)
        tile = self.tile
        rows, columns = grid_h // tile, grid_w // tile
        crop = (slice(None), slice(0, rows * tile), slice(0, columns * tile))
        tile_scores = F.avg_pool2d(scores.detach().sigmoid()[crop][:, None].float(), tile).flatten(1)
        if token_targets is not None:
            labelled = F.avg_pool2d(token_targets[crop][:, None].clamp(min=0).float(), tile).flatten(1)
            tile_scores = tile_scores + labelled + (labelled > 0).float()
        if mask is not None:
            padded = mask[:, :: self.patch_size, :: self.patch_size][:, :grid_h, :grid_w]
            tile_scores = tile_scores - 10.0 * F.avg_pool2d(padded[crop][:, None].float(), tile).flatten(1)
        kept = min(self.num_tiles, rows * columns)
        index = tile_scores.topk(kept, dim=1).indices  # [B, K]

        # Fine tokens of a tile: its current tokens resized ``zoom`` x + the tile enlarged ``zoom`` x through the patch
        # embedding.
        zoom = self.zoom
        coarse = self._tiles(grid, tile, index).reshape(batch * kept, tile, tile, dim).permute(0, 3, 1, 2)
        coarse = F.interpolate(coarse, scale_factor=zoom, mode="bilinear", align_corners=False)
        pixels = self._tiles(images.permute(0, 2, 3, 1), tile * self.patch_size, index)
        pixels = pixels.reshape(batch * kept, tile * self.patch_size, tile * self.patch_size, 3).permute(0, 3, 1, 2)
        pixels = F.interpolate(pixels, scale_factor=zoom, mode="bilinear", align_corners=False)
        patch_embeddings = encoder.embeddings.patch_embeddings
        detail = patch_embeddings(pixels.to(dtype=patch_embeddings.projection.weight.dtype))
        fine = coarse.flatten(2).transpose(1, 2) + detail.to(coarse.dtype)  # [B * K, (zoom * tile)^2, C]

        # The class / register tokens of the attention window a tile lies in.
        tile_row = torch.div(index, columns, rounding_mode="floor")
        tile_column = index - tile_row * columns
        window = torch.div(tile_row * tile, window_h, rounding_mode="floor") * windows + torch.div(
            tile_column * tile, window_w, rounding_mode="floor"
        )
        tile_prefix = torch.gather(prefix, 1, window[:, :, None, None].expand(-1, -1, prefix_len, dim))
        sequence = torch.cat([tile_prefix.reshape(batch * kept, prefix_len, dim), fine], dim=1)
        for block in self.blocks:
            sequence = encoder.encoder.layer[block](sequence, False, False)[0]
        self._hidden = None

        side = zoom * tile
        output = self.proj(self.norm(sequence[:, prefix_len:]))
        output = output.transpose(1, 2).reshape(batch * kept, self.out_dim, side, side)
        cells = self.cells
        if side != cells:
            output = F.interpolate(output, size=(cells, cells), mode="bilinear", align_corners=False)
        output = output.reshape(batch, kept, self.out_dim * cells * cells)
        features = output.new_zeros(batch, rows * columns, self.out_dim * cells * cells)
        features = features.scatter(1, index[:, :, None].expand(-1, -1, output.shape[-1]), output)
        features = features.reshape(batch, rows, columns, self.out_dim, cells, cells)
        features = features.permute(0, 3, 1, 4, 2, 5).reshape(batch, self.out_dim, rows * cells, columns * cells)
        return features, scores
