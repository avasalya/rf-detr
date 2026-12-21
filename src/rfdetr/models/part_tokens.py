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
  (in training a tile with a labelled part ranks above every tile without one). With ``centred`` the tiles are not
  cut on a fixed grid but placed where their mean score peaks, one after the other, none overlapping the ones
  before (on COCO-WholeBody val at 672 px a face or hand of at most a tile's size covers 4 fixed-grid tiles at the
  median: the grid splits it).
* scorer target from the decoder (``dam``, training only): the tokens that the face and hand keypoint tokens of the
  decoder sample most (their deformable attention weights at their sampling points, summed over every decoder
  layer, head and point and over the queries of the first query group) are added to the scorer's targets, after
  the "decoder cross-attention map" of "Sparse DETR: Efficient End-to-End Object Detection with Learnable Sparsity"
  (https://arxiv.org/abs/2111.14330). The share kept is the tiles' share of the token grid.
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

from typing import Any, NamedTuple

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


class TileChoice(NamedTuple):
    """The tiles of one forward: count, coarse features ``[B, K, t, t, D]``, pixels ``[B, K, t * p, t * p, 3]``,
    centre token ``[B, K]`` (row, column), and their place: ``index`` ``[B, K]`` on the fixed grid of ``rows`` x
    ``columns`` tiles, or ``top`` / ``left`` ``[B, K]`` (centred)."""

    kept: int
    coarse: Tensor
    pixels: Tensor
    centre_row: Tensor
    centre_column: Tensor
    index: Tensor | None
    top: Tensor | None
    left: Tensor | None
    rows: int
    columns: int


class PartTokens(nn.Module):
    """Finer tokens for the best-scored face / hand tiles, run by the given encoder blocks.

    Args:
        hidden_dim: Width of the encoder tokens.
        out_dim: Width of the keypoint fine map.
        blocks: Indices of the encoder blocks that run the part tokens (neighbouring, ascending).
        patch_size: Patch size of the encoder.
        fine_stride: Stride of the keypoint fine map the output is added to.
        num_tiles: Tiles kept per image. COCO-WholeBody val at 672 px, faces and hands of at most a tile's size, fixed
            grid: all of them fall in 8 tiles in 80% of the images with any, in 16 tiles in 94% (60% and 82% with 11
            to 14 people).
        tile: Side of a tile in tokens. 4 tokens = 48 px at patch 12: above the median hand (36 px) and face (46 px).
        zoom: Enlargement of a tile before the patch embedding: ``zoom`` x ``zoom`` part tokens per patch token (2 =
            patch 6, 3 = patch 4, the keypoint fine map's stride 4 at patch 12).
        centred: Place the tiles at the score peaks (no overlap) in place of the fixed tile grid.
        dam: In training, add the tokens the decoder's face and hand keypoint tokens sample most to the scorer's
            targets (``start_dam`` / ``record_dam`` / ``pop_dam``).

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
        centred: bool = False,
        dam: bool = False,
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
        if centred and patch_size % fine_stride:
            raise ValueError(
                f"part tokens: centred tiles need whole fine-map cells per token, got patch {patch_size} and "
                f"stride {fine_stride}"
            )
        self.zoom = int(zoom)
        self.centred = bool(centred)
        self.dam = bool(dam)
        self.fine_stride = fine_stride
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
        # Decoder attention map (``dam``): ``[B, Hc * Wc]`` summed over the decoder layers of one forward, or None.
        self._dam: Tensor | None = None
        self._dam_spec: tuple[int, int, int, Tensor, int, int] | None = None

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

    def start_dam(
        self, grid_hw: tuple[int, int], tokens_per_query: int, keypoints: Tensor, groups: int, queries_per_group: int
    ) -> None:
        """Start a decoder attention map for one training forward (``dam``).

        Args:
            grid_hw: ``(Hc, Wc)`` of the encoder token grid.
            tokens_per_query: Keypoint tokens per query in the keypoint cross-attention (K; GroupPose reads the
                keypoint tokens alone, the instance token does not read the map).
            keypoints: Indices of the face and hand keypoints (0-based, keypoint order = token order).
            groups: Query groups of this forward (Group DETR); only the first group is read.
            queries_per_group: Queries of a group (with its register tokens). Calls of another length (the part
                units' pass) are not recorded.
        """
        self._dam = None
        self._dam_spec = (
            int(grid_hw[0]),
            int(grid_hw[1]),
            int(tokens_per_query),
            keypoints.long(),
            int(groups),
            int(queries_per_group),
        )

    def record_dam(self, sampling_locations: Tensor, attention_weights: Tensor) -> None:
        """Add one decoder layer's keypoint cross-attention to the map (``MSDeformAttn.sampling_hook``).

        Args:
            sampling_locations: ``[B, Lq, heads, levels, points, 2]`` (x, y in 0..1 of the map read).
            attention_weights: ``[B, Lq, heads, levels * points]`` after the softmax.

        Examples:
            >>> module = PartTokens(8, 4, [0], 12, 4, dam=True)
            >>> module.start_dam((2, 2), 2, torch.tensor([0]), 1, 1)
            >>> locations = torch.tensor([0.75, 0.25]).expand(1, 2, 1, 1, 1, 2).clone()
            >>> module.record_dam(locations, torch.ones(1, 2, 1, 1))
            >>> module.pop_dam().tolist()
            [[[0.0, 1.0], [0.0, 0.0]]]
        """
        if self._dam_spec is None:
            return
        grid_h, grid_w, per_query, token_index, groups, queries = self._dam_spec
        batch, length, heads = attention_weights.shape[:3]
        if length != queries * groups * per_query:
            return
        locations = sampling_locations.detach()[:, : queries * per_query].float()
        weights = attention_weights.detach()[:, : queries * per_query].float()
        locations = locations.reshape(batch, queries, per_query, heads, -1, 2)[:, :, token_index.to(locations.device)]
        weights = weights.reshape(batch, queries, per_query, heads, -1)[:, :, token_index.to(weights.device)]
        x, y = locations[..., 0], locations[..., 1]
        inside = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
        column = (x * grid_w).floor().clamp(0, grid_w - 1).long()
        row = (y * grid_h).floor().clamp(0, grid_h - 1).long()
        index = (row * grid_w + column).reshape(batch, -1)
        values = (weights * inside.to(weights.dtype)).reshape(batch, -1)
        dam = values.new_zeros(batch, grid_h * grid_w).scatter_add(1, index, values)
        self._dam = dam if self._dam is None else self._dam + dam

    def pop_dam(self) -> Tensor | None:
        """The map of this forward ``[B, Hc, Wc]`` (None if nothing was recorded); stops recording."""
        dam, spec = self._dam, self._dam_spec
        self._dam, self._dam_spec = None, None
        if dam is None or spec is None:
            return None
        return dam.reshape(dam.shape[0], spec[0], spec[1])

    def dam_targets(self, targets: Tensor, dam: Tensor) -> Tensor:
        """Scorer targets with the decoder's most-sampled tokens added (Sparse DETR's binarised top share).

        The share kept per image is the tiles' share of its unpadded tokens: ``num_tiles * tile^2 / tokens``.

        Args:
            targets: ``[B, Hc, Wc]`` targets of ``part_token_targets`` (1 part, 0 not, -1 padding).
            dam: ``[B, Hc, Wc]`` decoder attention map.

        Examples:
            >>> module = PartTokens(8, 4, [0], 12, 4, num_tiles=1, tile=1, dam=True)
            >>> targets = torch.tensor([[[0.0, 0.0], [0.0, -1.0]]])
            >>> module.dam_targets(targets, torch.tensor([[[0.1, 0.5], [0.2, 0.9]]])).tolist()
            [[[0.0, 1.0], [0.0, -1.0]]]
        """
        valid = targets >= 0
        flat = dam.float().masked_fill(~valid, float("-inf")).flatten(1)
        counts = valid.flatten(1).sum(dim=1)
        keep = (counts.float() * min(1.0, self.num_tiles * self.tile * self.tile / float(flat.shape[1]))).ceil()
        keep = keep.long().clamp(min=1, max=flat.shape[1])
        ordered = flat.sort(dim=1, descending=True).values
        threshold = ordered.gather(1, (keep - 1)[:, None])
        top = (flat >= threshold) & (flat > 0) & valid.flatten(1)
        return torch.where(top.reshape(targets.shape), torch.ones_like(targets), targets)

    def _centred_tiles(
        self, scores: Tensor, token_targets: Tensor | None, padded: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Top-left token of each centred tile: ``num_tiles`` windows of ``tile`` x ``tile`` tokens, best mean score
        first, each overlapping none of the ones before.

        In training a window with labelled part tokens ranks above every window without one; padding counts against
        a window. Returns ``(top, left)``, each ``[B, K]`` (int64).

        Examples:
            >>> module = PartTokens(8, 4, [0], 12, 4, num_tiles=2, tile=2, centred=True)
            >>> scores = torch.full((1, 6, 6), -10.0)
            >>> scores[0, 3:5, 3:5] = 10.0
            >>> scores[0, 0:2, 1:3] = 10.0
            >>> top, left = module._centred_tiles(scores, None, None)
            >>> sorted(zip(top[0].tolist(), left[0].tolist()))
            [(0, 1), (3, 3)]
        """
        tile = self.tile
        value = scores.detach().sigmoid().float()[:, None]
        windows = F.avg_pool2d(value, tile, stride=1)[:, 0]  # [B, Hc - tile + 1, Wc - tile + 1]
        if token_targets is not None:
            labelled = F.avg_pool2d(token_targets.clamp(min=0).float()[:, None], tile, stride=1)[:, 0]
            windows = windows + labelled + (labelled > 0).float()
        if padded is not None:
            windows = windows - 10.0 * F.avg_pool2d(padded.float()[:, None], tile, stride=1)[:, 0]
        batch, rows, columns = windows.shape
        kept = min(self.num_tiles, rows * columns)
        flat = windows.flatten(1)
        row_of = torch.arange(rows, device=flat.device)[:, None].expand(rows, columns).reshape(1, -1)
        column_of = torch.arange(columns, device=flat.device)[None, :].expand(rows, columns).reshape(1, -1)
        tops, lefts = [], []
        for _ in range(kept):
            best = flat.argmax(dim=1)  # [B]
            top = torch.div(best, columns, rounding_mode="floor")
            left = best - top * columns
            tops.append(top)
            lefts.append(left)
            overlap = ((row_of - top[:, None]).abs() < tile) & ((column_of - left[:, None]).abs() < tile)
            flat = flat.masked_fill(overlap, float("-inf"))
        return torch.stack(tops, dim=1), torch.stack(lefts, dim=1)

    @staticmethod
    def _windows(grid: Tensor, top: Tensor, left: Tensor, size: int) -> Tensor:
        """``size`` x ``size`` windows of ``grid`` ``[B, H, W, D]`` at the top-left ``(top, left)`` ``[B, K]``.

        Returns ``[B, K, size, size, D]``.

        Examples:
            >>> grid = torch.arange(16.0).reshape(1, 4, 4, 1)
            >>> PartTokens._windows(grid, torch.tensor([[1]]), torch.tensor([[2]]), 2)[0, 0, :, :, 0].tolist()
            [[6.0, 7.0], [10.0, 11.0]]
        """
        batch, height, width, dim = grid.shape
        offsets = torch.arange(size, device=grid.device)
        rows = top[:, :, None, None] + offsets[:, None]  # [B, K, size, 1]
        columns = left[:, :, None, None] + offsets[None, :]  # [B, K, 1, size]
        index = (rows * width + columns).reshape(batch, -1)  # [B, K * size * size]
        picked = torch.gather(grid.reshape(batch, height * width, dim), 1, index[:, :, None].expand(-1, -1, dim))
        return picked.reshape(batch, top.shape[1], size, size, dim)

    def _place(self, output: Tensor, top: Tensor, left: Tensor, grid_h: int, grid_w: int) -> Tensor:
        """Add the tiles' outputs ``[B, K, C, cells, cells]`` at their place in a zero fine-map-sized tensor.

        Returns ``[B, C, grid_h * c, grid_w * c]`` with ``c`` = fine-map cells per token.

        Examples:
            >>> module = PartTokens(8, 1, [0], 12, 4, tile=1, centred=True)
            >>> out = module._place(torch.ones(1, 1, 1, 3, 3), torch.tensor([[1]]), torch.tensor([[0]]), 2, 2)
            >>> out.shape, out[0, 0].sum().item(), out[0, 0, 3:6, 0:3].sum().item()
            (torch.Size([1, 1, 6, 6]), 9.0, 9.0)
        """
        batch, kept, channels, cells, _ = output.shape
        per_token = self.patch_size // self.fine_stride
        height, width = grid_h * per_token, grid_w * per_token
        offsets = torch.arange(cells, device=output.device)
        rows = top[:, :, None, None] * per_token + offsets[:, None]
        columns = left[:, :, None, None] * per_token + offsets[None, :]
        index = (rows * width + columns).reshape(batch, 1, kept * cells * cells).expand(-1, channels, -1)
        values = output.permute(0, 2, 1, 3, 4).reshape(batch, channels, kept * cells * cells)
        features = output.new_zeros(batch, channels, height * width)
        features = features.scatter_add(2, index, values)
        return features.reshape(batch, channels, height, width)

    def _select(
        self, grid: Tensor, scores: Tensor, images: Tensor, mask: Tensor | None, token_targets: Tensor | None
    ) -> TileChoice:
        """Pick the tiles: their coarse features, their pixels and where they lie (fixed grid or centred).

        Args:
            grid: ``[B, Hc, Wc, D]`` features the tiles are scored on.
            scores: ``[B, Hc, Wc]`` scorer logits.
            images: ``[B, 3, H, W]`` input images (``H = Hc * patch_size``).
            mask: ``[B, H, W]`` padding mask, or ``None``.
            token_targets: ``[B, Hc, Wc]`` scorer targets in training, else ``None``.
        """
        grid_h, grid_w = grid.shape[1], grid.shape[2]
        padded = None if mask is None else mask[:, :: self.patch_size, :: self.patch_size][:, :grid_h, :grid_w]
        tile = self.tile
        if self.centred:
            top, left = self._centred_tiles(scores, token_targets, padded)
            pixels = self._windows(
                images.permute(0, 2, 3, 1), top * self.patch_size, left * self.patch_size, tile * self.patch_size
            )
            return TileChoice(
                top.shape[1],
                self._windows(grid, top, left, tile),
                pixels,
                top + tile // 2,
                left + tile // 2,
                None,
                top,
                left,
                0,
                0,
            )
        rows, columns = grid_h // tile, grid_w // tile
        crop = (slice(None), slice(0, rows * tile), slice(0, columns * tile))
        tile_scores = F.avg_pool2d(scores.detach().sigmoid()[crop][:, None].float(), tile).flatten(1)
        if token_targets is not None:
            labelled = F.avg_pool2d(token_targets[crop][:, None].clamp(min=0).float(), tile).flatten(1)
            tile_scores = tile_scores + labelled + (labelled > 0).float()
        if padded is not None:
            tile_scores = tile_scores - 10.0 * F.avg_pool2d(padded[crop][:, None].float(), tile).flatten(1)
        kept = min(self.num_tiles, rows * columns)
        index = tile_scores.topk(kept, dim=1).indices  # [B, K]
        tile_row = torch.div(index, columns, rounding_mode="floor")
        tile_column = index - tile_row * columns
        return TileChoice(
            kept,
            self._tiles(grid, tile, index),
            self._tiles(images.permute(0, 2, 3, 1), tile * self.patch_size, index),
            tile_row * tile,
            tile_column * tile,
            index,
            None,
            None,
            rows,
            columns,
        )

    def _assemble(self, output: Tensor, chosen: TileChoice, batch: int, grid_h: int, grid_w: int) -> Tensor:
        """The tiles' outputs ``[B * K, out_dim, side, side]`` resized to their fine-map cells and put in place.

        Returns ``[B, out_dim, h, w]``, zero outside the kept tiles.
        """
        kept, cells = chosen.kept, self.cells
        if output.shape[-1] != cells:
            output = F.interpolate(output, size=(cells, cells), mode="bilinear", align_corners=False)
        if self.centred:
            assert chosen.top is not None and chosen.left is not None
            return self._place(
                output.reshape(batch, kept, self.out_dim, cells, cells), chosen.top, chosen.left, grid_h, grid_w
            )
        assert chosen.index is not None
        rows, columns = chosen.rows, chosen.columns
        output = output.reshape(batch, kept, self.out_dim * cells * cells)
        features = output.new_zeros(batch, rows * columns, self.out_dim * cells * cells)
        features = features.scatter(1, chosen.index[:, :, None].expand(-1, -1, output.shape[-1]), output)
        features = features.reshape(batch, rows, columns, self.out_dim, cells, cells)
        return features.permute(0, 3, 1, 4, 2, 5).reshape(batch, self.out_dim, rows * cells, columns * cells)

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
        chosen = self._select(grid, scores, images, mask, token_targets)
        kept, coarse, pixels = chosen.kept, chosen.coarse, chosen.pixels
        centre_row, centre_column = chosen.centre_row, chosen.centre_column
        tile = self.tile
        zoom = self.zoom
        # Fine tokens of a tile: its current tokens resized ``zoom`` x + the tile enlarged ``zoom`` x through the patch
        # embedding.
        coarse = coarse.reshape(batch * kept, tile, tile, dim).permute(0, 3, 1, 2)
        coarse = F.interpolate(coarse, scale_factor=zoom, mode="bilinear", align_corners=False)
        pixels = pixels.reshape(batch * kept, tile * self.patch_size, tile * self.patch_size, 3).permute(0, 3, 1, 2)
        pixels = F.interpolate(pixels, scale_factor=zoom, mode="bilinear", align_corners=False)
        patch_embeddings = encoder.embeddings.patch_embeddings
        detail = patch_embeddings(pixels.to(dtype=patch_embeddings.projection.weight.dtype))
        fine = coarse.flatten(2).transpose(1, 2) + detail.to(coarse.dtype)  # [B * K, (zoom * tile)^2, C]

        # The class / register tokens of the attention window a tile lies in (centred tiles: the window of their
        # centre token).
        window_row = torch.div(centre_row, window_h, rounding_mode="floor").clamp(max=windows - 1)
        window_column = torch.div(centre_column, window_w, rounding_mode="floor").clamp(max=windows - 1)
        window = window_row * windows + window_column
        tile_prefix = torch.gather(prefix, 1, window[:, :, None, None].expand(-1, -1, prefix_len, dim))
        sequence = torch.cat([tile_prefix.reshape(batch * kept, prefix_len, dim), fine], dim=1)
        for block in self.blocks:
            sequence = encoder.encoder.layer[block](sequence, False, False)[0]
        self._hidden = None

        side = zoom * tile
        output = self.proj(self.norm(sequence[:, prefix_len:]))
        output = output.transpose(1, 2).reshape(batch * kept, self.out_dim, side, side)
        return self._assemble(output, chosen, batch, grid_h, grid_w), scores


class PartTokensCNN(PartTokens):
    """Part tokens on a CNN encoder (HGNetV2): the zoomed tiles run the encoder's own stem and first stages.

    The same design as :class:`PartTokens`, only the steps tied to a ViT change:

    * scored grid: the projector's P3 map (stride 8, the decoder width), taken by a forward hook on its last
      normalisation, in place of the tokens entering the first ViT block;
    * tokens of a tile: the tile's pixels, enlarged ``zoom`` x, go through the encoder's stem and stages
      ``blocks`` (from 0, neighbouring; a convolution runs on any crop size), with the encoder's own weights, in place
      of the ViT patch embedding and blocks;
    * output: a channel LayerNorm and a linear layer starting at zero map the last stage's channels to the decoder
      width; resized to the tile's fine-map cells and added there, as in :class:`PartTokens`.

    Args:
        score_dim: Channels of the scored P3 map.
        stage_dim: Channels of the last stage a tile runs through.
        stage_stride: Stride of that stage's output on the zoomed tile.
        out_dim: Width of the keypoint fine map.
        blocks: Encoder stages a tile runs through after the stem (``[0, 1, 2]``).
        grid_stride: Stride of the scored grid (8 for P3).
        fine_stride: Stride of the keypoint fine map.
        num_tiles: Tiles kept per image.
        tile: Side of a tile in grid cells.
        zoom: Enlargement of a tile before the stem.
        centred: Place the tiles at the score peaks.
        dam: Decoder attention map targets in training (see :class:`PartTokens`).

    Raises:
        ValueError: If ``blocks`` does not start at stage 0, or a zoomed tile is no whole number of the last stage's
            cells.

    Examples:
        >>> module = PartTokensCNN(8, 16, 16, 4, [0, 1, 2], 8, 4, tile=2, zoom=2)
        >>> module.cells, module.proj.weight.abs().sum().item()
        (4, 0.0)
    """

    def __init__(
        self,
        score_dim: int,
        stage_dim: int,
        stage_stride: int,
        out_dim: int,
        blocks: list[int],
        grid_stride: int,
        fine_stride: int,
        num_tiles: int = 8,
        tile: int = 4,
        zoom: int = 2,
        centred: bool = False,
        dam: bool = False,
    ) -> None:
        super().__init__(score_dim, out_dim, blocks, grid_stride, fine_stride, num_tiles, tile, zoom, centred, dam)
        if self.blocks[0] != 0:
            raise ValueError(f"part tokens (CNN): the stages must start at 0, got {blocks}")
        if (zoom * tile * grid_stride) % stage_stride:
            raise ValueError(
                f"part tokens (CNN): a zoomed tile of {zoom * tile * grid_stride} px is no whole number of "
                f"stride-{stage_stride} cells"
            )
        self.stage_stride = stage_stride
        self.norm = nn.LayerNorm(stage_dim)
        self.proj = nn.Linear(stage_dim, out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @classmethod
    def for_backbone(
        cls,
        backbone: nn.Module,
        out_dim: int,
        blocks: list[int],
        fine_stride: int,
        **kwargs: Any,
    ) -> PartTokensCNN:
        """Build for an RF-DETR ``Backbone`` with an HGNetV2 encoder and the hybrid-encoder projector, and bind it.

        Args:
            backbone: The ``Backbone`` (``encoder``: HGNetV2 with ``stem`` / ``stages``; ``projector.norms[0]``: P3).
            out_dim: Width of the keypoint fine map.
            blocks: Encoder stages a tile runs through after the stem.
            fine_stride: Stride of the keypoint fine map.
            **kwargs: ``num_tiles``, ``tile``, ``zoom``, ``centred``, ``dam``.
        """
        encoder = backbone.encoder  # type: ignore[union-attr]
        arch_channels = [int(stage.blocks[-1].aggregation[-1].conv.out_channels) for stage in encoder.stages]
        last = max(int(block) for block in blocks)
        if last >= len(arch_channels):
            raise ValueError(f"part tokens (CNN): the encoder builds {len(arch_channels)} stages, got {blocks}")
        module = cls(
            int(backbone.projector.norms[0].weight.shape[0]),  # type: ignore[union-attr,index]
            arch_channels[last],
            4 * 2**last,
            out_dim,
            blocks,
            8,
            fine_stride,
            **kwargs,
        )
        module.bind(backbone)
        return module

    def bind(self, encoder: nn.Module) -> None:
        """Attach to the ``Backbone``: keep its HGNetV2 encoder and hook the projector's P3 output."""
        self._encoder = (encoder.encoder,)  # type: ignore[union-attr]
        encoder.projector.norms[0].register_forward_hook(self._capture_map)  # type: ignore[union-attr,index]

    def _capture_map(self, module: nn.Module, args: tuple[Any, ...], output: Tensor) -> None:
        self._hidden = output

    def forward(
        self, images: Tensor, mask: Tensor | None = None, token_targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Part-token features for the keypoint fine map, and the scorer's logits (see :meth:`PartTokens.forward`).

        Raises:
            RuntimeError: If the backbone has not run since the last call.
        """
        p3 = self._hidden
        if p3 is None or not self._encoder:
            raise RuntimeError("part tokens (CNN): no P3 map captured (bind the backbone and run it first)")
        encoder = self._encoder[0]
        batch = images.shape[0]
        grid = p3.permute(0, 2, 3, 1)  # [B, Hc, Wc, C]
        grid_h, grid_w = grid.shape[1], grid.shape[2]
        scores = self.scorer(grid.detach()).squeeze(-1)
        chosen = self._select(grid, scores, images, mask, token_targets)
        side = self.tile * self.patch_size
        pixels = chosen.pixels.reshape(batch * chosen.kept, side, side, 3).permute(0, 3, 1, 2)
        pixels = F.interpolate(pixels, scale_factor=self.zoom, mode="bilinear", align_corners=False)
        features = encoder.stem(pixels.to(dtype=encoder.stem.stem1.conv.weight.dtype))
        for stage in self.blocks:
            features = encoder.stages[stage](features)
        self._hidden = None
        output = self.proj(self.norm(features.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return self._assemble(output.to(p3.dtype), chosen, batch, grid_h, grid_w), scores
