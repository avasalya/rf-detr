# ------------------------------------------------------------------------
# COMET3D: per-part OKS for the GroupPose keypoint loss and matching cost
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""Per-part OKS of the GroupPose decoder's keypoints: the OKS loss and OKS matching cost of DETRPose ("DETRPose:
Real-time end-to-end transformer model for multi-person pose estimation", https://arxiv.org/abs/2506.13027), taken
per COCO-WholeBody part.

The official COCO-WholeBody evaluator scores every part on its own (body, foot, face, left hand, right hand: one OKS
per part, each over the person's area, external/COCO-WholeBody/evaluation/myeval_*.py), so the term here is the mean
over the parts a person has labels in of ``1 - OKS(part)``: each part counts once, whatever its keypoint count (one
whole-body OKS would be 68 / 133 face). With one part (17 keypoints) it is DETRPose's own ``1 - OKS``.

Sigmas: ``keypoint_oks_sigmas`` (the evaluator's), optionally scaled per part for training only
(``keypoint_oks_sigma_scale``); evaluation always uses the evaluator's own.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor

from rfdetr.models.heads.detrpose_v2 import keypoint_oks

WHOLEBODY_PART_NAMES = (("body", 0, 17), ("foot", 17, 23), ("face", 23, 91), ("lefthand", 91, 112),
                        ("righthand", 112, 133))
# Area of a person from its box, as DETRPose does without a segmentation area (rfdetr.models.criterion._pose_oks_terms).
BOX_AREA_FACTOR = 0.53


def oks_parts(num_keypoints: int) -> tuple[tuple[int, int], ...]:
    """The COCO-WholeBody parts for 133 keypoints, else one part of all keypoints.

    Examples:
        >>> oks_parts(133)[2], oks_parts(17)
        ((23, 91), ((0, 17),))
    """
    if num_keypoints == 133:
        return tuple((start, end) for _, start, end in WHOLEBODY_PART_NAMES)
    return ((0, num_keypoints),)


def scaled_oks_sigmas(sigmas: Sequence[float], scale: Mapping[str, float] | None) -> list[float]:
    """``sigmas`` with every keypoint of a named part (body, foot, face, lefthand, righthand) multiplied by its scale.

    Examples:
        >>> s = scaled_oks_sigmas([0.1] * 133, {"face": 0.5})
        >>> s[22], s[23], s[90], s[91]
        (0.1, 0.05, 0.05, 0.1)
        >>> scaled_oks_sigmas([0.1, 0.2], None)
        [0.1, 0.2]
    """
    out = [float(x) for x in sigmas]
    if not scale:
        return out
    names = {name: (start, end) for name, start, end in WHOLEBODY_PART_NAMES}
    unknown = set(scale) - set(names)
    if unknown:
        raise ValueError(f"keypoint_oks_sigma_scale: unknown parts {sorted(unknown)}; use {sorted(names)}")
    if len(out) != 133:
        raise ValueError(f"keypoint_oks_sigma_scale needs the 133 COCO-WholeBody sigmas, got {len(out)}")
    for name, factor in scale.items():
        if factor <= 0:
            raise ValueError(f"keypoint_oks_sigma_scale[{name}] must be > 0, got {factor}")
        start, end = names[name]
        out[start:end] = [x * factor for x in out[start:end]]
    return out


def part_oks_loss(
    pred_xy: Tensor,
    target: Tensor,
    boxes: Tensor,
    sigmas: Tensor,
    keypoint_weights: Tensor | None = None,
    pairwise: bool = False,
) -> Tensor:
    """Mean over the parts a target has labels in of ``1 - OKS(part)``; 0 for a target without labels.

    Args:
        pred_xy: ``[N, K, 2]`` normalised keypoints (``[P, K, 2]`` when ``pairwise``).
        target: ``[N, K, 3]`` (``[T, K, 3]``), visibility in channel 2.
        boxes: ``[N, 4]`` (``[T, 4]``) normalised cxcywh target boxes; area = ``BOX_AREA_FACTOR * w * h``.
        sigmas: ``[K]`` OKS sigmas.
        keypoint_weights: optional ``[K]`` weights inside each part's OKS.
        pairwise: return the ``[P, T]`` cost matrix instead of the matched ``[N]`` vector.

    Examples:
        >>> import torch
        >>> t = torch.zeros(1, 133, 3); t[0, :, :2] = 0.5; t[0, :17, 2] = 2; t[0, 91:112, 2] = 2
        >>> b = torch.tensor([[0.5, 0.5, 0.4, 0.8]])
        >>> round(float(part_oks_loss(t[..., :2], t, b, torch.full((133,), 0.05))), 6)
        0.0
        >>> p = t[..., :2].clone(); p[0, 91:112] += 0.5  # left hand far off: OKS 0 there, body exact -> (0 + 1) / 2
        >>> round(float(part_oks_loss(p, t, b, torch.full((133,), 0.05))), 3)
        0.5
    """
    num_keypoints = target.shape[1]
    areas = (boxes[:, 2] * boxes[:, 3] * BOX_AREA_FACTOR).clamp(min=1e-6).float()
    total = None
    count = None
    for start, end in oks_parts(num_keypoints):
        has = (target[:, start:end, 2] > 0).any(-1)
        weights = keypoint_weights[start:end] if keypoint_weights is not None else None
        oks = keypoint_oks(pred_xy[:, start:end].float(), target[:, start:end].float(), areas, sigmas[start:end],
                           weights, pairwise=pairwise)
        mask = (has[None, :] if pairwise else has).to(oks.dtype)
        term = (1 - oks) * mask
        total = term if total is None else total + term
        count = mask if count is None else count + mask
    assert total is not None and count is not None
    return total / count.clamp(min=1)
