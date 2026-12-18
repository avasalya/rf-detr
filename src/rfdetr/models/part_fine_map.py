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

With ``anyup`` the semantic map is upsampled by AnyUp ("AnyUp: Universal Feature Upsampling", ICLR 2026,
https://arxiv.org/abs/2510.12764) in place of bilinear interpolation: the paper's model, vendored unchanged in
``rfdetr.models.anyup`` and called through its own ``forward(image, features, output_size)``. With
``anyup_key_dim`` AnyUp's keys come from the encoder's last block instead (the features it was trained on), and one set
of attention weights mixes two maps: those encoder features (added through a zero convolution) and the semantic map
(gated into the bilinear resize).

The frozen path does not use this module: its outputs are unchanged whatever is trained here. Every weight lives
under a ``part_fine_*`` name, so it trains with the part branch and may be absent from a checkpoint.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

PART_FINE_STRIDES = (4, 8)
# The paper's released AnyUp weights (trained on DINOv2 ViT-S/14 features), as its ``hubconf.anyup`` loads them.
ANYUP_PAPER_WEIGHTS = "https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth"


class PartFineMap(nn.Module):
    """Fine map of the part branch: detail convolutions on the image, fused with the resized frozen map.

    Args:
        dim: Channels of the frozen map and of the output.
        stride: Stride of the output with respect to the image, 8 or 4.
        inplanes: Channels of the stride-4 detail map (stride 8 has twice as many). 32 is the value "Real-Time Object
            Detection Meets DINOv3" uses with a ViT-S backbone (DEIMv2-L, ``conv_inplane``).
        guided: Upsample the semantic map with a trainable guided filter whose guide is the detail map, in place of
            bilinear interpolation alone (``_guided``). Starts off (``guide_gate`` = 0): the output is then unchanged.
        anyup: Upsample the semantic map with AnyUp in place of bilinear interpolation: the paper's model
            (``AnyUp()``, the arguments of the paper's ``hubconf.anyup``: plain windowed attention, no NATTEN). Its
            weights start at AnyUp's own initialisation; ``load_anyup`` loads the released ones. Not with ``guided``.
        anyup_frozen: AnyUp's weights do not train (the gradient still passes through it to the semantic map). The
            paper's downstream evaluation trains only a probe on the upsampled features (Sec. 5.1).
        anyup_window: AnyUp's attention window (``window_ratio``, a fraction of the image per side); None keeps the
            paper's 0.1. The weights do not depend on it.
        anyup_gated: Mix AnyUp into the bilinear resize through a per-channel gate that starts at 0 (``anyup_gate``):
            ``bilinear + gate * (AnyUp - bilinear)``. The start is then the bilinear map the decoder was trained on,
            and training sets how much of AnyUp each channel takes (the zero-initialised start of ControlNet's zero
            convolutions, "Adding Conditional Control to Text-to-Image Diffusion Models", ICCV 2023,
            https://arxiv.org/abs/2302.05543; as ``guide_gate`` here). Needs ``anyup``.
        anyup_key_dim: Channels of the encoder map ``forward`` gets as ``keys`` (384 for DINOv2-S). AnyUp's keys are
            built from that map, the features AnyUp was trained on ("AnyUp", Sec. 5: DINOv2 ViT-S), not from the
            semantic map. The same attention weights upsample A, the encoder map, and B, the semantic map (one pass,
            ``rfdetr.models.anyup_window.anyup_upsample``). B goes through the gate as with ``anyup_gated``; A is added
            through ``anyup_zero_conv``, a 1x1 convolution anyup_key_dim -> dim whose weights and bias start at 0
            (ControlNet's zero convolution, https://arxiv.org/abs/2302.05543). At the start the output is therefore
            the bilinear resize. AnyUp's query chunks are recomputed in the backward pass (memory). Needs
            ``anyup_gated``. None = keys and values are the semantic map.
    """

    def __init__(
        self,
        dim: int,
        stride: int,
        inplanes: int = 32,
        guided: bool = False,
        anyup: bool = False,
        anyup_frozen: bool = False,
        anyup_window: float | None = None,
        anyup_gated: bool = False,
        anyup_key_dim: int | None = None,
    ) -> None:
        super().__init__()
        if stride not in PART_FINE_STRIDES:
            raise ValueError(f"part fine map: stride must be one of {PART_FINE_STRIDES}, got {stride}")
        if guided and anyup:
            raise ValueError("part fine map: guided and anyup are two upsamplers of the same map; pick one")
        if anyup_frozen and not anyup:
            raise ValueError("part fine map: anyup_frozen needs anyup=True")
        if anyup_window is not None and not anyup:
            raise ValueError("part fine map: anyup_window needs anyup=True")
        if anyup_gated and not anyup:
            raise ValueError("part fine map: anyup_gated needs anyup=True")
        if anyup_key_dim is not None and not anyup_gated:
            raise ValueError("part fine map: anyup_key_dim needs anyup_gated=True")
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
        # Guided upsampling, after the ConvGuidedFilter of "Fast End-to-End Trainable Guided Filter" (CVPR 2018,
        # https://arxiv.org/abs/1803.05619, code github.com/wuhuikai/DeepGuidedFilter): the guide is the detail map
        # mapped to the semantic channels; ``guide_a`` is their ``conv_a`` (1x1 convolutions 2C -> 32 -> 32 -> C with
        # batch norm and ReLU) that turns the local covariance and variance into the slope A.
        self.guide: nn.Conv2d | None = None
        self.guide_a: nn.Sequential | None = None
        self.guide_gate: nn.Parameter | None = None
        if guided:
            self.guide = nn.Conv2d(detail_dim, dim, kernel_size=1, bias=False)
            self.guide_a = nn.Sequential(
                nn.Conv2d(2 * dim, 32, kernel_size=1, bias=False),
                nn.SyncBatchNorm(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=1, bias=False),
                nn.SyncBatchNorm(32),
                nn.ReLU(),
                nn.Conv2d(32, dim, kernel_size=1, bias=False),
            )
            self.guide_gate = nn.Parameter(torch.zeros(dim))
        self.anyup: nn.Module | None = None
        if anyup:
            from rfdetr.models.anyup.model import AnyUp
            from rfdetr.models.anyup_window import use_window_attention

            window = {} if anyup_window is None else {"window_ratio": anyup_window}
            self.anyup = AnyUp(**window)  # type: ignore[no-untyped-call]
            # Same output and weights, computed inside the windows only (the dense masked attention ran out of memory).
            use_window_attention(self.anyup)
            if anyup_frozen:
                self.anyup.requires_grad_(False)
        self.anyup_gate: nn.Parameter | None = nn.Parameter(torch.zeros(dim)) if anyup_gated else None
        self.anyup_key_dim = anyup_key_dim
        self.anyup_zero_conv: nn.Conv2d | None = None
        if anyup_key_dim is not None:
            assert self.anyup is not None
            self.anyup_zero_conv = nn.Conv2d(anyup_key_dim, dim, kernel_size=1, bias=True)
            nn.init.zeros_(self.anyup_zero_conv.weight)
            nn.init.zeros_(self.anyup_zero_conv.bias)
            self.anyup.cross_decode.checkpoint_chunks = True
        # Recompute AnyUp's feature unification in the backward pass (anyup_upsample(checkpoint_keys=True)): same
        # output and gradients, without keeping its [128, 384, h, w] softmax output per image.
        self.anyup_checkpoint_keys = anyup_key_dim is not None
        self._export = False

    def export(self) -> None:
        self._export = True

    def load_anyup(self, source: str) -> None:
        """Load AnyUp weights (a state dict, e.g. the paper's ``anyup_paper.pth``) into ``anyup``, strictly.

        ``source`` is a URL or a file. A URL is downloaded once into torch hub's cache (``~/.cache/torch/hub``) and
        read from there afterwards: the paper's ``hubconf.anyup`` does the same
        (``torch.hub.load_state_dict_from_url``, then ``AnyUp().load_state_dict(state)``).
        """
        if self.anyup is None:
            raise ValueError("part fine map: load_anyup needs anyup=True")
        if source.startswith(("https://", "http://")):
            state = torch.hub.load_state_dict_from_url(source, map_location="cpu", progress=False, weights_only=True)
        else:
            state = torch.load(source, map_location="cpu", weights_only=True)
        self.anyup.load_state_dict(state)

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

    def forward(self, image: Tensor, semantic: Tensor, keys: Tensor | None = None) -> Tensor:
        """Build the fine map.

        Args:
            image: ``[B, 3, H, W]`` normalized input images (what the backbone gets).
            semantic: ``[B, dim, h, w]`` map the frozen decoder reads.
            keys: ``[B, anyup_key_dim, h, w]`` encoder map AnyUp's keys come from; needed with ``anyup_key_dim``,
                else not allowed.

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
        if (keys is None) != (self.anyup_key_dim is None):
            raise ValueError("part fine map: keys are needed with anyup_key_dim and only with it")
        if self.anyup_zero_conv is not None:
            from rfdetr.models.anyup_window import anyup_upsample

            assert keys is not None and self.anyup is not None and self.anyup_gate is not None
            values = torch.cat([keys, semantic.to(keys.dtype)], 1)
            upsampled = anyup_upsample(self.anyup, image, keys, values, size, self.anyup_checkpoint_keys)
            encoder_up, semantic_up = upsampled.split([keys.shape[1], semantic.shape[1]], dim=1)
            bilinear = F.interpolate(semantic, size=size, mode="bilinear", align_corners=False)
            semantic_up = semantic_up.to(bilinear.dtype)
            gate = self.anyup_gate.view(1, -1, 1, 1).to(bilinear.dtype)
            resized = bilinear + gate * (semantic_up - bilinear) + self.anyup_zero_conv(encoder_up).to(bilinear.dtype)
        elif self.anyup is not None:
            resized = self.anyup(image, semantic, output_size=size)
            if self.anyup_gate is not None:
                bilinear = F.interpolate(semantic, size=size, mode="bilinear", align_corners=False)
                resized = bilinear + self.anyup_gate.view(1, -1, 1, 1).to(resized.dtype) * (resized - bilinear)
        else:
            resized = F.interpolate(semantic, size=size, mode="bilinear", align_corners=False)
        if self.guide_gate is not None:
            guided = self._guided(semantic, detail, size).to(resized.dtype)
            resized = resized + self.guide_gate.to(resized.dtype)[None, :, None, None] * (guided - resized)
        return self.fuse(torch.cat([resized, detail.to(resized.dtype)], dim=1))

    def _guided(self, semantic: Tensor, detail: Tensor, size: tuple[int, int]) -> Tensor:
        """The semantic map upsampled to ``size`` by the trainable guided filter, in float32.

        On the semantic grid, per channel and in every 3 x 3 window (radius 1, the code's default; at stride 12 a
        window spans 36 px, the median hand width at 672 px): A = ``guide_a``(covariance of guide and semantic map,
        variance of the guide), b = mean of the map - A * mean of the guide. A and b are resized to ``size`` and the
        output is A * guide + b: the map follows the edges of the full-resolution guide. Two differences from the
        code: the window mean is a fixed average (their box filter is a learnable convolution that starts as one),
        and the resize uses ``align_corners=False`` as the bilinear path here.
        """
        assert self.guide is not None and self.guide_a is not None
        guide = self.guide(detail).float()  # [B, C, Hf, Wf]
        low = semantic.float()
        height, width = int(low.shape[-2]), int(low.shape[-1])
        factor_h, factor_w = int(guide.shape[-2]) // height, int(guide.shape[-1]) // width
        if factor_h == factor_w and factor_h * height == guide.shape[-2] and factor_w * width == guide.shape[-1]:
            guide_low = F.avg_pool2d(guide, factor_h)
        else:
            guide_low = F.adaptive_avg_pool2d(guide, (height, width))

        def mean(values: Tensor) -> Tensor:
            return F.avg_pool2d(values, 3, stride=1, padding=1, count_include_pad=False)

        mean_guide, mean_low = mean(guide_low), mean(low)
        covariance = mean(guide_low * low) - mean_guide * mean_low
        variance = mean(guide_low * guide_low) - mean_guide * mean_guide
        slope = self.guide_a(torch.cat([covariance, variance], dim=1)).float()
        offset = mean_low - slope * mean_guide
        slope = F.interpolate(slope, size=size, mode="bilinear", align_corners=False)
        offset = F.interpolate(offset, size=size, mode="bilinear", align_corners=False)
        return slope * guide + offset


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
