# ------------------------------------------------------------------------
# COMET3D: fine feature map of the part branch (stride 8 or 4), built beside the frozen backbone
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""Fine feature map the part branch reads in place of the frozen model's stride-12 map.

A hand or a face covers few cells of the map the frozen model's decoder reads. The part branch (hand and face
keypoints, see ``keypoint_part_branch`` / ``keypoint_part_anchors``) therefore gets its own, finer map. It is built
after the Spatial Tuning Adapter of "Real-Time Object Detection Meets DINOv3" (https://arxiv.org/abs/2509.20787):

* detail: a few convolutions downsample the input image to the target stride (their ``SpatialPriorModulev2`` stem:
  3x3 convolution stride 2, batch norm, GELU, 3x3 max pool stride 2 gives stride 4; one more 3x3 convolution stride
  2 with batch norm gives stride 8);
* semantics: the map the frozen decoder reads, resized to the detail map's size by bilinear interpolation (no
  weights);
* fusion: both are concatenated and a 1x1 convolution maps them back to the decoder width.

Two differences from that paper. Their finest level is stride 8; stride 4 here takes the stem's output, which they
compute and do not output. Their fusion ends with a batch norm; here it does not, and the 1x1 convolution starts as
"pass the semantic channels, ignore the detail channels", so before training the fine map is the frozen map resized
and the part branch starts from what it read before.

The frozen path does not use this module: its outputs are unchanged whatever is trained here. Every weight lives
under a ``part_fine_*`` name, so it trains with the part branch and may be absent from a checkpoint.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

PART_FINE_STRIDES = (4, 8)


class PartFineMap(nn.Module):
    """Fine map of the part branch: detail convolutions on the image, fused with the resized frozen map.

    Args:
        dim: Channels of the frozen map and of the output.
        stride: Stride of the output with respect to the image, 8 or 4.
        inplanes: Channels of the stride-4 detail map (stride 8 has twice as many). 32 is the value "Real-Time Object
            Detection Meets DINOv3" uses with a ViT-S backbone (DEIMv2-L, ``conv_inplane``).
    """

    def __init__(self, dim: int, stride: int, inplanes: int = 32) -> None:
        super().__init__()
        if stride not in PART_FINE_STRIDES:
            raise ValueError(f"part fine map: stride must be one of {PART_FINE_STRIDES}, got {stride}")
        self.dim = dim
        self.stride = stride
        # Image -> stride 4.
        self.stem = nn.Sequential(
            nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SyncBatchNorm(inplanes),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        # Stride 4 -> stride 8.
        self.down: nn.Sequential | None = None
        detail_dim = inplanes
        if stride == 8:
            detail_dim = 2 * inplanes
            self.down = nn.Sequential(
                nn.Conv2d(inplanes, detail_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(detail_dim),
            )
        self.fuse = nn.Conv2d(dim + detail_dim, dim, kernel_size=1, bias=False)
        self.reset_fusion()
        self._export = False

    def export(self) -> None:
        self._export = True

    def reset_fusion(self) -> None:
        """Start state of the fusion: output = the resized frozen map (detail channels have zero weight)."""
        with torch.no_grad():
            self.fuse.weight.zero_()
            index = torch.arange(self.dim)
            self.fuse.weight[index, index, 0, 0] = 1.0

    def output_size(self, image_hw: tuple[int, int]) -> tuple[int, int]:
        """``(H, W)`` of the fine map for an image of ``image_hw``: each stride-2 step maps ``n`` to ``ceil(n / 2)``."""
        steps = 2 if self.down is None else 3
        height, width = image_hw
        for _ in range(steps):
            height, width = (height + 1) // 2, (width + 1) // 2
        return height, width

    def forward(self, image: Tensor, semantic: Tensor) -> Tensor:
        """Build the fine map.

        Args:
            image: ``[B, 3, H, W]`` normalized input images (what the backbone gets).
            semantic: ``[B, dim, h, w]`` map the frozen decoder reads.

        Returns:
            ``[B, dim, Hf, Wf]`` with ``(Hf, Wf) = output_size((H, W))``.
        """
        detail = self.stem(image)
        if self.down is not None:
            detail = self.down(detail)
        if self._export:
            # Static export: Python ints, so the resize gets a constant size and no shape arithmetic.
            size = (int(detail.shape[-2]), int(detail.shape[-1]))
        else:
            size = (detail.shape[-2], detail.shape[-1])
        resized = F.interpolate(semantic, size=size, mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([resized, detail.to(resized.dtype)], dim=1))


class PartMemory(NamedTuple):
    """What the part branch's read of the feature map needs, for the fine map (one level).

    The same six values the decoder passes for the frozen map: see ``TransformerDecoder._part_anchor_pass``.
    """

    memory: Tensor  # [B, Hf * Wf, C]
    spatial_shapes: Tensor  # [1, 2]
    spatial_shapes_hw: list[tuple[int, int]]  # [(Hf, Wf)]
    level_start_index: Tensor  # [1]
    key_padding_mask: Tensor | None  # [B, Hf * Wf], True on padding; None without padding (export)
    valid_ratios: Tensor | None  # [B, 1, 2]; None without padding (export)
