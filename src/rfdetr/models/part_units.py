# ------------------------------------------------------------------------
# COMET3D: part units, training the part branch on ground-truth part boxes (people and person-free part crops)
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""Part units: ground-truth part boxes the part branch is trained on directly.

With part anchors, the part branch reads the feature map around one box per part (face, left hand, right hand) of a
detected person. A part unit is the same read without a detected person: the box is the tight box around the
ground-truth keypoints of one part, and a learned "no person" query stands in for the person query. Units come from

* people of whole-body images (their labelled faces and hands), and
* part-only instances: annotations of datasets that label one part and no person (face and hand datasets). They
  have annotated keypoints only inside the parts, are never matched to a person query, and are removed from the
  targets of the box, class and matched keypoint losses.

The box gets the box noise of "DN-DETR: Accelerate DETR Training by Introducing Query DeNoising"
(https://arxiv.org/abs/2203.01305): at inference the part box comes from predicted keypoints, and an exact
ground-truth box would give away the positions of the outermost keypoints.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

# Target entries with one row per instance.
INSTANCE_KEYS = ("boxes", "labels", "area", "iscrowd", "keypoints", "masks")


def part_slot_mask(num_keypoints: int, groups: Sequence[Sequence[int]], device: torch.device | None = None) -> Tensor:
    """Boolean ``[K]`` mask of the keypoints inside any part.

    Args:
        num_keypoints: Number of keypoints ``K``.
        groups: Parts as ``[start, end)`` keypoint ranges.
        device: Device of the mask.

    Returns:
        ``True`` for keypoints of a part.

    Examples:
        >>> part_slot_mask(5, [[1, 3]]).tolist()
        [False, True, True, False, False]
    """
    mask = torch.zeros(num_keypoints, dtype=torch.bool, device=device)
    for start, end in groups:
        mask[int(start) : int(end)] = True
    return mask


def part_only_instances(keypoints: Tensor, groups: Sequence[Sequence[int]]) -> Tensor:
    """Which instances are part-only: annotated keypoints (v >= 0) inside the parts and none outside.

    Args:
        keypoints: ``[n, K, 3]`` target keypoints (x, y, v); v < 0 marks a keypoint its dataset does not annotate.
        groups: Parts as ``[start, end)`` keypoint ranges.

    Returns:
        Boolean ``[n]``.

    Examples:
        >>> keypoints = torch.tensor([[[0.0, 0.0, -1.0], [0.5, 0.5, 2.0]], [[0.1, 0.1, 0.0], [0.5, 0.5, 2.0]]])
        >>> part_only_instances(keypoints, [[1, 2]]).tolist()
        [True, False]
    """
    annotated = keypoints[..., 2] >= 0
    inside = part_slot_mask(keypoints.shape[1], groups, keypoints.device)
    return (annotated & inside).any(-1) & ~(annotated & ~inside).any(-1)


def part_only_images(targets: list[dict[str, Tensor]], groups: Sequence[Sequence[int]]) -> Tensor:
    """Which images hold at least one part-only instance (a face or hand without a person label).

    Args:
        targets: Per-image target dictionaries.
        groups: Parts as ``[start, end)`` keypoint ranges.

    Returns:
        Boolean ``[B]`` on the CPU.

    Examples:
        >>> part = {"keypoints": torch.tensor([[[0.0, 0.0, -1.0], [0.5, 0.5, 2.0]]])}
        >>> person = {"keypoints": torch.tensor([[[0.1, 0.1, 0.0], [0.5, 0.5, 2.0]]])}
        >>> part_only_images([part, person, {"labels": torch.zeros(0)}], [[1, 2]]).tolist()
        [True, False, False]
    """
    flags = []
    for target in targets:
        keypoints = target.get("keypoints")
        flags.append(
            keypoints is not None and keypoints.shape[0] > 0 and bool(part_only_instances(keypoints, groups).any())
        )
    return torch.tensor(flags, dtype=torch.bool)


def strip_part_only(targets: list[dict[str, Tensor]], groups: Sequence[Sequence[int]]) -> list[dict[str, Tensor]]:
    """Targets without their part-only instances (the input is not modified).

    Args:
        targets: Per-image target dictionaries.
        groups: Parts as ``[start, end)`` keypoint ranges.

    Returns:
        Per-image targets; an image without part-only instances keeps its own dictionary.

    Examples:
        >>> target = {"labels": torch.tensor([0, 0]), "keypoints": torch.tensor(
        ...     [[[0.0, 0.0, -1.0], [0.5, 0.5, 2.0]], [[0.1, 0.1, 0.0], [0.5, 0.5, 2.0]]])}
        >>> stripped = strip_part_only([target], [[1, 2]])
        >>> stripped[0]["labels"].shape[0], stripped[0]["keypoints"].shape[0], target["labels"].shape[0]
        (1, 1, 2)
    """
    stripped = []
    for target in targets:
        keypoints = target.get("keypoints")
        if keypoints is None or keypoints.shape[0] == 0:
            stripped.append(target)
            continue
        drop = part_only_instances(keypoints, groups)
        if not bool(drop.any()):
            stripped.append(target)
            continue
        kept = dict(target)
        for key in INSTANCE_KEYS:
            if key in kept:
                kept[key] = kept[key][~drop.to(kept[key].device)]
        stripped.append(kept)
    return stripped


def noised_boxes(boxes: Tensor, scale: float, generator: torch.Generator | None = None) -> Tensor:
    """DN-DETR box noise on ``[..., 4]`` (cx, cy, w, h) boxes.

    The centre moves by up to ``scale * w / 2`` and ``scale * h / 2``, the width and height change by up to
    ``scale * w`` and ``scale * h`` (uniform, as ``dn_components.py`` of DN-DETR; its default ``scale`` is 0.4).
    The centre is clamped to the image and the size stays positive.

    Args:
        boxes: Normalised (cx, cy, w, h) boxes.
        scale: Noise scale (DN-DETR ``box_noise_scale``); 0 returns the boxes.
        generator: Optional random generator (tests).

    Returns:
        Noised boxes, same shape.

    Examples:
        >>> boxes = torch.tensor([[0.5, 0.5, 0.2, 0.1]])
        >>> noised = noised_boxes(boxes, 0.4, torch.Generator().manual_seed(0))
        >>> bool(((noised - boxes).abs() <= torch.tensor([0.04, 0.02, 0.08, 0.04]) + 1e-6).all())
        True
    """
    if scale <= 0 or boxes.numel() == 0:
        return boxes
    span = torch.cat([boxes[..., 2:] / 2, boxes[..., 2:]], dim=-1)
    noise = torch.rand(boxes.shape, generator=generator, device=boxes.device if generator is None else None)
    noised = boxes + (noise.to(boxes) * 2 - 1) * span * scale
    return torch.cat([noised[..., :2].clamp(0.0, 1.0), noised[..., 2:].clamp(min=1e-4)], dim=-1)


@dataclass
class PartUnits:
    """The part units of one batch.

    Attributes:
        boxes: Per part (sorted by start), ``[B, M, 4]`` noised (cx, cy, w, h) boxes padded to the batch's largest
            count ``M`` of that part, or ``None`` when no image has a unit of the part.
        valid: Per part, ``[B, M]`` boolean: ``False`` for padding. ``None`` with ``boxes``.
        keypoints: ``[U, K, 3]`` target keypoints of the valid units, parts in order and row-major over ``[B, M]``
            within a part (the order of ``prediction[valid]``). Keypoints outside the unit's part have v = -1.
        areas: ``[U]`` normalised box areas of the units' instances (the keypoint loss's scale).
        labels: ``[U]`` class labels of the units' instances.
    """

    boxes: list[Tensor | None]
    valid: list[Tensor | None]
    keypoints: Tensor
    areas: Tensor
    labels: Tensor

    @property
    def count(self) -> int:
        """Number of valid units."""
        return int(self.keypoints.shape[0])


def build_part_units(
    targets: list[dict[str, Tensor]],
    groups: Sequence[Sequence[int]],
    max_units: int,
    noise_scale: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> PartUnits | None:
    """Part units of a batch: one per labelled part with a tight box of positive width and height.

    Args:
        targets: Per-image targets with ``keypoints`` ``[n, K, 3]`` (normalised x, y; v), ``boxes`` ``[n, 4]``
            (normalised cx, cy, w, h) and ``labels`` ``[n]``.
        groups: Parts as ``[start, end)`` keypoint ranges.
        max_units: Most units per image; a random subset is kept beyond it.
        noise_scale: DN-DETR box noise scale of the unit boxes.
        device: Device of the result.
        generator: Optional random generator (tests).

    Returns:
        The units, or ``None`` when the batch has none.

    Examples:
        >>> target = {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.8]]),
        ...           "keypoints": torch.tensor([[[0.5, 0.5, 2.0], [0.4, 0.2, 2.0], [0.6, 0.3, 2.0]]])}
        >>> units = build_part_units([target], [[1, 3]], 10, 0.0, torch.device("cpu"))
        >>> [round(value, 2) for value in units.boxes[0][0, 0].tolist()], units.keypoints[0, :, 2].tolist()
        ([0.5, 0.25, 0.2, 0.1], [-1.0, 2.0, 2.0])
    """
    ordered = sorted((int(start), int(end)) for start, end in groups)
    batch_size = len(targets)
    per_part_boxes: list[list[Tensor]] = [[] for _ in ordered]  # [part][image] -> [m, 4]
    per_part_keypoints: list[list[Tensor]] = [[] for _ in ordered]
    per_part_areas: list[list[Tensor]] = [[] for _ in ordered]
    per_part_labels: list[list[Tensor]] = [[] for _ in ordered]
    for target in targets:
        keypoints = target.get("keypoints")
        candidates: list[tuple[Tensor, Tensor, Tensor]] = []  # per part: instance index, low corner, high corner
        if keypoints is not None and keypoints.shape[0] > 0:
            keypoints = keypoints.to(device)
            for start, end in ordered:
                part = keypoints[:, start:end]
                labelled = part[..., 2] > 0
                low = torch.where(labelled[..., None], part[..., :2], part.new_full((), float("inf"))).amin(dim=1)
                high = torch.where(labelled[..., None], part[..., :2], part.new_full((), float("-inf"))).amax(dim=1)
                usable = (labelled.sum(dim=1) >= 2) & (high > low).all(dim=-1)
                index = usable.nonzero(as_tuple=True)[0]
                candidates.append((index, low[index], high[index]))
            total = sum(int(index.numel()) for index, _, _ in candidates)
            if total > max_units:
                keep = torch.zeros(total, dtype=torch.bool)
                keep[torch.randperm(total, generator=generator)[:max_units]] = True
                offset = 0
                for part_index, (index, low, high) in enumerate(candidates):
                    chosen = keep[offset : offset + index.numel()].to(device)
                    offset += int(index.numel())
                    candidates[part_index] = (index[chosen], low[chosen], high[chosen])
        for part_index, (start, end) in enumerate(ordered):
            if not candidates or candidates[part_index][0].numel() == 0:
                per_part_boxes[part_index].append(torch.zeros(0, 4, device=device))
                continue
            assert keypoints is not None
            index, low, high = candidates[part_index]
            boxes = torch.cat([(low + high) / 2, high - low], dim=-1)
            per_part_boxes[part_index].append(noised_boxes(boxes, noise_scale, generator))
            unit_keypoints = keypoints[index].clone()
            outside = ~part_slot_mask(keypoints.shape[1], [(start, end)], device)
            unit_keypoints[:, outside, 2] = -1.0
            per_part_keypoints[part_index].append(unit_keypoints)
            instance_boxes = target["boxes"].to(device)[index]
            per_part_areas[part_index].append(instance_boxes[:, 2] * instance_boxes[:, 3])
            per_part_labels[part_index].append(target["labels"].to(device)[index])

    padded_boxes: list[Tensor | None] = []
    padded_valid: list[Tensor | None] = []
    for image_boxes in per_part_boxes:
        most = max(boxes.shape[0] for boxes in image_boxes) if image_boxes else 0
        if most == 0:
            padded_boxes.append(None)
            padded_valid.append(None)
            continue
        # Padding rows are ordinary boxes (centre of the image): they run through the branch and are dropped.
        boxes = torch.tensor([0.5, 0.5, 0.1, 0.1], device=device).repeat(batch_size, most, 1)
        valid = torch.zeros(batch_size, most, dtype=torch.bool, device=device)
        for image_index, image_part_boxes in enumerate(image_boxes):
            count = image_part_boxes.shape[0]
            boxes[image_index, :count] = image_part_boxes.to(boxes.dtype)
            valid[image_index, :count] = True
        padded_boxes.append(boxes)
        padded_valid.append(valid)
    all_keypoints = [item for part in per_part_keypoints for item in part]
    if not all_keypoints:
        return None
    return PartUnits(
        boxes=padded_boxes,
        valid=padded_valid,
        keypoints=torch.cat(all_keypoints),
        areas=torch.cat([item for part in per_part_areas for item in part]),
        labels=torch.cat([item for part in per_part_labels for item in part]),
    )
