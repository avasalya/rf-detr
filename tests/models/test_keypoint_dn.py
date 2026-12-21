# ------------------------------------------------------------------------
# COMET3D: contrastive keypoint denoising queries for the GroupPose decoder
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``rfdetr.models.keypoint_dn``: OKS ranges of the noise, slots, groups and attention mask."""

from __future__ import annotations

import math

import pytest
import torch

from rfdetr.models.keypoint_dn import (
    BOX_AREA_FACTOR,
    NEGATIVE_OKS,
    POSITIVE_OKS,
    KeypointDNQueries,
    build_keypoint_dn,
)

SIGMAS = torch.full((4,), 0.05)
SIZE = (200, 100)  # (h, w) pixels


def _targets() -> list[dict[str, torch.Tensor]]:
    """Two images: two people with 3 of 4 keypoints labelled, and one person with all 4 labelled.

    Examples:
        >>> [t["labels"].tolist() for t in _targets()]
        [[0, 0], [0]]
    """
    first = torch.tensor(
        [
            [[0.40, 0.40, 2.0], [0.45, 0.50, 2.0], [0.50, 0.60, 1.0], [0.0, 0.0, 0.0]],
            [[0.60, 0.40, 2.0], [0.62, 0.45, 2.0], [0.65, 0.55, 2.0], [0.0, 0.0, 0.0]],
        ]
    )
    second = torch.tensor([[[0.5, 0.3, 2.0], [0.5, 0.4, 2.0], [0.5, 0.5, 2.0], [0.5, 0.6, 2.0]]])
    return [
        {
            "labels": torch.tensor([0, 0]),
            "boxes": torch.tensor([[0.45, 0.5, 0.3, 0.5], [0.62, 0.5, 0.2, 0.4]]),
            "keypoints": first,
            "size": torch.tensor(SIZE),
        },
        {
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.5, 0.45, 0.4, 0.6]]),
            "keypoints": second,
            "size": torch.tensor(SIZE),
        },
    ]


def _build(dn_number: int = 4, label_noise_ratio: float = 0.0, seed: int = 0) -> KeypointDNQueries:
    """``build_keypoint_dn`` on :func:`_targets` with a fixed generator.

    Examples:
        >>> dn = _build()
        >>> dn.pad, dn.num_groups, tuple(dn.keypoints.shape)
        (2, 2, (2, 8, 4, 2))
    """
    generator = torch.Generator().manual_seed(seed)
    return build_keypoint_dn(
        _targets(), 4, SIGMAS, dn_number=dn_number, label_noise_ratio=label_noise_ratio, generator=generator
    )


def _oks(noised: torch.Tensor, target: dict[str, torch.Tensor], person: int) -> torch.Tensor:
    """Per-keypoint OKS (pixels, DETRPose's area of 0.53 x the box) of noised keypoints ``[K, 2]`` of one person.

    Examples:
        >>> t = _targets()[1]
        >>> _oks(t["keypoints"][0, :, :2], t, 0).tolist()
        [1.0, 1.0, 1.0, 1.0]
    """
    height, width = SIZE
    scale = torch.tensor([width, height], dtype=torch.float32)
    distance2 = (((noised - target["keypoints"][person, :, :2]) * scale) ** 2).sum(-1)
    box = target["boxes"][person]
    area = box[2] * box[3] * width * height * BOX_AREA_FACTOR
    return torch.exp(-distance2 / (2 * area * (2 * SIGMAS) ** 2))


class TestSlots:
    """Layout: per group positives then negatives, ``pad`` slots each."""

    def test_padding_slots_have_no_label(self) -> None:
        dn = _build()
        # Image 1 has one person, pad 2: the second slot of every half group is padding.
        assert dn.labels[1].tolist() == [0, -1, 0, -1, 0, -1, 0, -1]

    def test_positive_indices_point_at_their_people(self) -> None:
        dn = _build()
        assert dn.indices[0][0].tolist() == [0, 1, 4, 5] and dn.indices[0][1].tolist() == [0, 1, 0, 1]
        assert dn.indices[1][0].tolist() == [0, 4] and dn.indices[1][1].tolist() == [0, 0]

    def test_groups_do_not_see_each_other(self) -> None:
        dn = _build()
        mask = dn.attn_mask
        assert not mask[:4, :4].any() and not mask[4:, 4:].any()
        assert mask[:4, 4:].all() and mask[4:, :4].all()

    def test_dn_number_below_the_people_count_keeps_one_group(self) -> None:
        assert _build(dn_number=1).num_groups == 1

    def test_no_label_flip_at_ratio_zero(self) -> None:
        dn = _build(label_noise_ratio=0.0)
        assert set(dn.labels[dn.labels >= 0].tolist()) == {0}

    def test_labels_flip_at_ratio_one(self) -> None:
        flipped = [
            bool((_build(dn_number=20, label_noise_ratio=1.0, seed=seed).labels == 1).any()) for seed in range(3)
        ]
        assert any(flipped)


class TestKeypointNoise:
    """Positives lie at OKS 0.5 to 1 of their person, negatives at 0.1 to 0.5 (DETRPose ``prepare_for_cdn``)."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_positive_and_negative_oks_ranges(self, seed: int) -> None:
        dn = _build(dn_number=20, seed=seed)
        target = _targets()[1]
        labelled = target["keypoints"][0, :, 2] > 0
        for group in range(dn.num_groups):
            start = group * 2 * dn.pad
            positive = _oks(dn.keypoints[1, start], target, 0)[labelled]
            negative = _oks(dn.keypoints[1, start + dn.pad], target, 0)[labelled]
            assert ((positive >= POSITIVE_OKS[0] - 1e-4) & (positive <= POSITIVE_OKS[1] + 1e-4)).all()
            assert ((negative >= NEGATIVE_OKS[0] - 1e-4) & (negative < NEGATIVE_OKS[1] + 1e-4)).all()

    def test_unlabelled_keypoint_starts_at_the_noised_box_centre(self) -> None:
        dn = _build()
        assert torch.allclose(dn.keypoints[0, :2, 3], dn.boxes[0, :2, :2])

    def test_directions_cover_the_circle(self) -> None:
        dn = _build(dn_number=20)
        step = dn.keypoints[1, :, 0] - _targets()[1]["keypoints"][0, 0, :2]
        angles = torch.atan2(step[:, 1], step[:, 0])
        assert (angles < 0).any() and (angles.abs() > math.pi / 2).any()


class TestBoxNoise:
    """DINO's box noise: corners moved by up to 0.4 x half the side (positives), 1 to 2 times that (negatives)."""

    def test_positive_corners_stay_within_the_noise(self) -> None:
        dn = _build(dn_number=20)
        box = _targets()[1]["boxes"][0]
        half = torch.cat([box[2:], box[2:]]) / 2
        corners = torch.cat([box[:2] - box[2:] / 2, box[:2] + box[2:] / 2])
        for group in range(dn.num_groups):
            noised = dn.boxes[1, group * 2 * dn.pad]
            noised_corners = torch.cat([noised[:2] - noised[2:] / 2, noised[:2] + noised[2:] / 2])
            assert ((noised_corners - corners).abs() <= half * 0.4 + 1e-5).all()

    def test_negative_corners_move_at_least_the_noise(self) -> None:
        dn = _build(dn_number=20)
        box = _targets()[1]["boxes"][0]
        half = torch.cat([box[2:], box[2:]]) / 2
        corners = torch.cat([box[:2] - box[2:] / 2, box[:2] + box[2:] / 2])
        for group in range(dn.num_groups):
            noised = dn.boxes[1, group * 2 * dn.pad + dn.pad]
            noised_corners = torch.cat([noised[:2] - noised[2:] / 2, noised[:2] + noised[2:] / 2])
            moved = (noised_corners - corners).abs()
            inside = (noised_corners > 1e-4) & (noised_corners < 1 - 1e-4)
            assert (moved[inside] >= half[inside] * 0.4 - 1e-5).all()
