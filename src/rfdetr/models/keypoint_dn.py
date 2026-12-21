# ------------------------------------------------------------------------
# COMET3D: contrastive keypoint denoising queries for the GroupPose decoder
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contrastive keypoint denoising (CDN) for the GroupPose decoder, training only.

"DETRPose: Real-Time End-to-End Multi-person Pose Estimation via Modified Transformer Decoder and Novel Denoising
Keypoints" (https://arxiv.org/abs/2506.13027) adds denoising queries built from the ground-truth poses: each person
gives a positive query whose keypoints are moved by a distance of OKS 0.5 to 1 per keypoint, and a negative query moved
by OKS 0.1 to 0.5 (``prepare_for_cdn`` of its ``dn_component.py``). The decoder reconstructs the positives and
classifies the negatives as background; no matching is needed, so the keypoint head gets a stable target from the
first step. Here the same, for the GroupPose person queries (a box and K keypoint tokens):

* keypoints: the DETRPose noise. A keypoint at OKS ``u`` lies at distance ``d`` with ``d^2 = -2 s^2 (2 sigma)^2 ln u``
  from its target (``s^2`` = 0.53 x box area, DETRPose's area when none is given), ``u`` uniform in [0.5, 1)
  (positives) or [0.1, 0.5) (negatives). The direction is uniform over the circle (DETRPose draws it from the
  positive quadrant only). Unlabelled keypoints start at the query's box centre.
* box: the box noise of "DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection"
  (https://arxiv.org/abs/2203.03605), its defaults: every side moved by up to ``box_noise_scale`` (0.4) x half the
  box size for positives, between 1 and 2 times that for negatives.
* label: flipped to a random class with probability ``label_noise_ratio`` / 2 (0.5: DINO and DETRPose); the query's
  content is the label's embedding.
* groups: ``dn_number`` (20 in DETRPose) positive / negative pairs per image at most, as ``dn_number //
  max_people`` groups; a group's queries see each other, no query sees another group (``attn_mask``). The decoder runs
  the denoising queries in their own pass, so the matching queries never see them.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

#: OKS ranges of the positive and negative queries' keypoints (DETRPose ``prepare_for_cdn``).
POSITIVE_OKS = (0.5, 1.0)
NEGATIVE_OKS = (0.1, 0.5)
#: Person area from its box when none is given (DETRPose; COCO's ratio of segment area to box area).
BOX_AREA_FACTOR = 0.53


class KeypointDNQueries(NamedTuple):
    """Denoising queries of one training batch.

    ``labels`` ``[B, P]`` (noised class of each slot, -1 on padding), ``boxes`` ``[B, P, 4]`` (cxcywh, 0..1),
    ``keypoints`` ``[B, P, K, 2]`` (x, y, 0..1), ``attn_mask`` ``[P, P]`` (True = blocked), ``indices`` per image
    ``(slots, targets)`` of the positive queries (the matcher's format), ``num_groups`` and ``pad`` (slots per half
    group).
    """

    labels: Tensor
    boxes: Tensor
    keypoints: Tensor
    attn_mask: Tensor
    indices: list[tuple[Tensor, Tensor]]
    num_groups: int
    pad: int


def oks_distance(oks: Tensor, sigmas: Tensor, area: Tensor) -> Tensor:
    """Distance (in the units of ``sqrt(area)``) at which a keypoint has the given OKS.

    ``OKS = exp(-d^2 / (2 s^2 (2 sigma)^2))`` with ``s^2 = area``, so ``d = sqrt(-2 area (2 sigma)^2 ln OKS)``.

    Args:
        oks: ``[..., K]`` target OKS values in (0, 1].
        sigmas: ``[K]`` OKS sigmas.
        area: ``[...]`` person areas.

    Returns:
        ``[..., K]`` distances.

    Examples:
        >>> d = oks_distance(torch.tensor([[1.0, math.exp(-0.5)]]), torch.tensor([0.1, 0.1]), torch.tensor([25.0]))
        >>> [round(v, 4) + 0.0 for v in d[0].tolist()]  # + 0.0 turns a -0.0 into 0.0
        [0.0, 1.0]
    """
    variance = (2 * sigmas) ** 2
    return torch.sqrt((-2.0 * area[..., None] * variance * oks.clamp(min=1e-6).log()).clamp(min=0.0))


def build_keypoint_dn(
    targets: list[dict[str, Tensor]],
    num_keypoints: int,
    sigmas: Tensor,
    dn_number: int = 20,
    label_noise_ratio: float = 0.5,
    box_noise_scale: float = 0.4,
    num_classes: int = 2,
    generator: torch.Generator | None = None,
) -> KeypointDNQueries:
    """Build the contrastive denoising queries of a batch.

    Args:
        targets: Per-image targets: ``labels`` ``[n]``, ``boxes`` ``[n, 4]`` (cxcywh, normalised), ``keypoints``
            ``[n, K, 3]`` (x, y normalised; v > 0 labelled), and ``size`` ``(h, w)`` (pixels, for the isotropic OKS
            distance; without it the image is taken as square).
        num_keypoints: Keypoints per person (K).
        sigmas: ``[K]`` OKS sigmas of the noise.
        dn_number: Positive / negative pairs per image at most (DETRPose 20).
        label_noise_ratio: Twice the probability of a flipped label.
        box_noise_scale: DINO's box noise scale.
        num_classes: Classes a flipped label is drawn from.
        generator: Random generator (tests).

    Returns:
        The queries; without any person in the batch, one padding slot per half group.

    Examples:
        >>> target = {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.4]]),
        ...           "keypoints": torch.tensor([[[0.5, 0.4, 2.0], [0.0, 0.0, 0.0]]]), "size": torch.tensor([100, 100])}
        >>> dn = build_keypoint_dn([target], 2, torch.tensor([0.05, 0.05]), dn_number=2)
        >>> dn.num_groups, dn.pad, tuple(dn.boxes.shape), dn.indices[0][0].tolist(), dn.indices[0][1].tolist()
        (2, 1, (1, 4, 4), [0, 2], [0, 0])
        >>> dn.attn_mask.int().tolist()
        [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]]
        >>> empty = {"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4),
        ...          "keypoints": torch.zeros(0, 2, 3)}
        >>> dn = build_keypoint_dn([empty], 2, torch.tensor([0.05, 0.05]), dn_number=2)
        >>> dn.labels.tolist(), [len(i) for i in dn.indices[0]]
        ([[-1, -1, -1, -1]], [0, 0])
    """
    counts = [int(target["labels"].shape[0]) for target in targets]
    # A batch without people (e.g. only canvases of part crops) still gets its queries, all padding (background):
    # every distributed rank then runs the same pass and the same loss reductions, and DDP sees every parameter used.
    pad = max(1, max(counts, default=0))
    device = targets[0]["labels"].device
    groups = max(1, dn_number // pad)
    slots = 2 * pad * groups
    batch = len(targets)
    labels = torch.full((batch, slots), -1, dtype=torch.long, device=device)
    boxes = torch.zeros(batch, slots, 4, device=device)
    boxes[..., :2] = 0.5
    boxes[..., 2:] = 1.0
    keypoints = torch.full((batch, slots, num_keypoints, 2), 0.5, device=device)
    indices: list[tuple[Tensor, Tensor]] = []
    sigmas = sigmas.to(device=device, dtype=torch.float32)

    def uniform(shape: tuple[int, ...], low: float, high: float) -> Tensor:
        return low + (high - low) * torch.rand(shape, device=device, generator=generator)

    for image, target in enumerate(targets):
        n = counts[image]
        if n == 0:
            indices.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
            continue
        size = target.get("size")
        height, width = (float(size[0]), float(size[1])) if size is not None else (1.0, 1.0)
        scale = max(height, width)
        gt_boxes = target["boxes"].float()
        gt_keypoints = target["keypoints"].float()
        positive_slots = []
        for group in range(groups):
            for negative in (False, True):
                start = group * 2 * pad + (pad if negative else 0)
                slot = torch.arange(start, start + n, device=device)
                # Label noise.
                label = target["labels"].long().clone()
                flip = torch.rand(n, device=device, generator=generator) < label_noise_ratio * 0.5
                label[flip] = torch.randint(0, num_classes, (int(flip.sum()),), device=device, generator=generator)
                labels[image, slot] = label
                # Box noise (DINO): corners moved by a fraction of half the box size.
                xyxy = torch.cat([gt_boxes[:, :2] - gt_boxes[:, 2:] / 2, gt_boxes[:, :2] + gt_boxes[:, 2:] / 2], -1)
                half = torch.cat([gt_boxes[:, 2:], gt_boxes[:, 2:]], -1) / 2
                part = uniform((n, 4), 1.0, 2.0) if negative else uniform((n, 4), 0.0, 1.0)
                sign = torch.where(torch.rand(n, 4, device=device, generator=generator) < 0.5, -1.0, 1.0)
                xyxy = (xyxy + sign * part * half * box_noise_scale).clamp(0.0, 1.0)
                wh = (xyxy[:, 2:] - xyxy[:, :2]).clamp(min=1e-4)
                noised_boxes = torch.cat([xyxy[:, :2] + wh / 2, wh], -1)
                boxes[image, slot] = noised_boxes
                # Keypoint noise (DETRPose): a distance of the drawn OKS, uniform direction.
                low, high = NEGATIVE_OKS if negative else POSITIVE_OKS
                oks = uniform((n, num_keypoints), low, high)
                area = gt_boxes[:, 2] * gt_boxes[:, 3] * width * height * BOX_AREA_FACTOR
                distance = oks_distance(oks, sigmas, area) / scale
                angle = uniform((n, num_keypoints), 0.0, 2 * math.pi)
                step = torch.stack(
                    [distance * angle.cos() * scale / width, distance * angle.sin() * scale / height], -1
                )
                labelled = gt_keypoints[..., 2] > 0
                noised = torch.where(
                    labelled[..., None], gt_keypoints[..., :2] + step, noised_boxes[:, None, :2].expand_as(step)
                )
                keypoints[image, slot] = noised.clamp(0.0, 1.0)
                if not negative:
                    positive_slots.append(slot)
        positive = torch.cat(positive_slots).cpu()
        indices.append((positive, torch.arange(n).repeat(groups)))
    group_of = torch.arange(slots, device=device) // (2 * pad)
    attn_mask = group_of[:, None] != group_of[None, :]
    return KeypointDNQueries(labels, boxes, keypoints, attn_mask, indices, groups, pad)
