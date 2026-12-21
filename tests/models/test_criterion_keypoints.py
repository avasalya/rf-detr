# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for keypoint losses in SetCriterion."""

import pytest
import torch

from rfdetr.models.criterion import SetCriterion


class _MatcherStub:
    """Matcher stub used to avoid depending on Hungarian matching internals."""

    def __call__(self, outputs, targets, group_detr=1, target_side_safety=None):
        indices = []
        for target in targets:
            num_targets = int(target["labels"].shape[0])
            idx = torch.arange(num_targets, dtype=torch.int64)
            indices.append((idx, idx))
        return indices


def _make_outputs(
    batch_size: int,
    num_queries: int,
    num_keypoints: int,
) -> dict[str, torch.Tensor]:
    """Build minimal outputs dict for keypoint SetCriterion tests.

    Examples:
        >>> outputs = _make_outputs(batch_size=1, num_queries=2, num_keypoints=3)
        >>> sorted(outputs)
        ['pred_boxes', 'pred_keypoints', 'pred_logits']
    """
    return {
        "pred_logits": torch.zeros(batch_size, num_queries, 2),
        "pred_boxes": torch.rand(batch_size, num_queries, 4).clamp(0.05, 0.95),
        "pred_keypoints": torch.randn(batch_size, num_queries, num_keypoints, 8),
    }


def test_loss_keypoints_list_of_dicts_targets() -> None:
    """Keypoint loss should consume list-of-dicts targets used by public training."""
    criterion = SetCriterion(
        num_classes=2,
        matcher=_MatcherStub(),
        weight_dict={},
        focal_alpha=0.25,
        losses=["keypoints"],
        num_keypoints_per_class=[17],
    )
    outputs = _make_outputs(batch_size=1, num_queries=1, num_keypoints=17)
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]], dtype=torch.float32),
            "keypoints": torch.cat(
                [
                    torch.rand(1, 17, 2),
                    torch.full((1, 17, 1), 2.0),
                ],
                dim=-1,
            ),
        }
    ]

    losses = criterion(outputs, targets)

    assert "loss_keypoints_l1" in losses
    assert "loss_keypoints_findable" in losses
    assert "loss_keypoints_visible" in losses
    assert "loss_keypoints_nll" in losses
    assert all(torch.isfinite(value) for value in losses.values())


def test_loss_keypoints_empty_targets() -> None:
    """Empty target batches should produce finite zero-valued keypoint losses."""
    criterion = SetCriterion(
        num_classes=2,
        matcher=_MatcherStub(),
        weight_dict={},
        focal_alpha=0.25,
        losses=["keypoints"],
        num_keypoints_per_class=[17],
    )
    outputs = _make_outputs(batch_size=1, num_queries=1, num_keypoints=17)
    targets = [
        {
            "labels": torch.zeros((0,), dtype=torch.int64),
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "keypoints": torch.zeros((0, 17, 3), dtype=torch.float32),
        }
    ]

    losses = criterion(outputs, targets)

    assert losses["loss_keypoints_l1"].item() == 0.0
    assert losses["loss_keypoints_findable"].item() == 0.0
    assert losses["loss_keypoints_visible"].item() == 0.0
    assert losses["loss_keypoints_nll"].item() == 0.0


def test_loss_keypoints_person_schema_shape() -> None:
    """Person-only schema `[17]` should be consumed without shape mismatches."""
    criterion = SetCriterion(
        num_classes=2,
        matcher=_MatcherStub(),
        weight_dict={},
        focal_alpha=0.25,
        losses=["keypoints"],
        num_keypoints_per_class=[17],
    )
    outputs = _make_outputs(batch_size=2, num_queries=2, num_keypoints=17)
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]], dtype=torch.float32),
            "keypoints": torch.rand(1, 17, 3),
        },
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.4, 0.6, 0.3, 0.5]], dtype=torch.float32),
            "keypoints": torch.rand(1, 17, 3),
        },
    ]

    losses = criterion(outputs, targets)

    assert losses["loss_keypoints_l1"].ndim == 0
    assert losses["loss_keypoints_findable"].ndim == 0
    assert losses["loss_keypoints_visible"].ndim == 0
    assert losses["loss_keypoints_nll"].ndim == 0


def test_loss_keypoints_multiclass_schema_kmax_targets() -> None:
    """Heterogeneous keypoint classes should consume Kmax-padded targets."""
    criterion = SetCriterion(
        num_classes=3,
        matcher=_MatcherStub(),
        weight_dict={},
        focal_alpha=0.25,
        losses=["keypoints"],
        num_keypoints_per_class=[2, 1],
    )
    outputs = _make_outputs(batch_size=1, num_queries=2, num_keypoints=4)
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.4, 0.6, 0.3, 0.5]], dtype=torch.float32),
            "keypoints": torch.tensor(
                [
                    [[0.2, 0.3, 2.0], [0.4, 0.5, 2.0]],
                    [[0.6, 0.7, 2.0], [0.0, 0.0, 0.0]],
                ],
                dtype=torch.float32,
            ),
        }
    ]

    losses = criterion(outputs, targets)

    assert losses["loss_keypoints_l1"].ndim == 0
    assert losses["loss_keypoints_findable"].ndim == 0
    assert losses["loss_keypoints_visible"].ndim == 0
    assert losses["loss_keypoints_nll"].ndim == 0
    assert all(torch.isfinite(value) for value in losses.values())


def _score_case(visible: float) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
    """One query whose keypoints equal the target's exactly while its box is off (IoU < 1).

    The logit is not 0: at logit 0 the IA-BCE loss of a matched query is ``log 2`` whatever its target.

    Examples:
        >>> outputs, targets = _score_case(visible=2.0)
        >>> outputs["pred_keypoints"].shape, targets[0]["keypoints"].shape
        (torch.Size([1, 1, 3, 8]), torch.Size([1, 3, 3]))
    """
    keypoints = torch.tensor([[[0.4, 0.4], [0.5, 0.5], [0.6, 0.6]]])
    outputs = {
        "pred_logits": torch.full((1, 1, 2), 0.5),
        "pred_boxes": torch.tensor([[[0.55, 0.55, 0.3, 0.3]]]),
        "pred_keypoints": torch.cat([keypoints, torch.zeros(1, 3, 6)], dim=-1)[None],
    }
    targets = [
        {
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]),
            "keypoints": torch.cat([keypoints, torch.full((1, 3, 1), visible)], dim=-1),
        }
    ]
    return outputs, targets


def _score_criterion(score_oks: bool) -> SetCriterion:
    """IA-BCE criterion for 3 keypoints, with or without the OKS score target.

    Examples:
        >>> _score_criterion(True).keypoint_score_oks
        True
    """
    return SetCriterion(
        num_classes=2,
        matcher=_MatcherStub(),
        weight_dict={},
        focal_alpha=0.25,
        losses=["labels"],
        ia_bce_loss=True,
        num_keypoints_per_class=[3],
        keypoint_oks_sigmas=[0.1, 0.1, 0.1],
        keypoint_score_oks=score_oks,
    )


class TestScoreOksTarget:
    """DETRPose KSVF in the IA-BCE score loss: the target is the pose's OKS, not the box IoU."""

    def _targets(self, score_oks: bool, visible: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Score target and IoU of the one matched pair of :func:`_score_case`."""
        outputs, targets = _score_case(visible)
        criterion = _score_criterion(score_oks)
        indices = criterion.matcher(outputs, targets)
        idx = criterion._get_src_permutation_idx(indices)
        ious = torch.tensor([0.5])
        return criterion._score_targets(outputs, targets, indices, idx, torch.tensor([0]), ious), ious

    def test_exact_keypoints_score_one(self) -> None:
        """Keypoints on the target give OKS 1, whatever the box."""
        target, _ = self._targets(score_oks=True, visible=2.0)
        torch.testing.assert_close(target, torch.tensor([1.0]))

    def test_unlabelled_target_keeps_the_iou(self) -> None:
        """A box-only person has no OKS: its target stays the IoU."""
        target, ious = self._targets(score_oks=True, visible=0.0)
        torch.testing.assert_close(target, ious)

    def test_off_keeps_the_iou(self) -> None:
        """Without the option the target is the IoU."""
        target, ious = self._targets(score_oks=False, visible=2.0)
        torch.testing.assert_close(target, ious)

    def test_changes_the_label_loss(self) -> None:
        """The IA-BCE loss reads the new target."""
        outputs, targets = _score_case(visible=2.0)
        with_oks = _score_criterion(True)(outputs, targets)["loss_ce"]
        with_iou = _score_criterion(False)(outputs, targets)["loss_ce"]
        assert not torch.allclose(with_oks, with_iou)

    def test_needs_sigmas(self) -> None:
        """The OKS needs the sigmas."""
        with pytest.raises(ValueError, match="keypoint_oks_sigmas"):
            SetCriterion(2, _MatcherStub(), {}, 0.25, ["labels"], ia_bce_loss=True, keypoint_score_oks=True)
