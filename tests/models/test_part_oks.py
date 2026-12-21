# ------------------------------------------------------------------------
# COMET3D: tests of the GroupPose per-part OKS loss and matching cost
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""Per-part OKS (rfdetr.models.part_oks) in SetCriterion, HungarianMatcher and the model builder."""

import types

import pytest
import torch

from rfdetr.config import TrainConfig
from rfdetr.models.criterion import SetCriterion
from rfdetr.models.matcher import HungarianMatcher, build_matcher
from rfdetr.models.part_oks import oks_parts, part_oks_loss, scaled_oks_sigmas

SIGMAS = [0.05] * 133


def _target(hand_offset: float = 0.0) -> dict[str, torch.Tensor]:
    """One person: body and left hand labelled at (0.5, 0.5), the rest unlabelled.

    Examples:
        >>> int(_target()["keypoints"][0, :, 2].gt(0).sum())
        38
    """
    keypoints = torch.zeros(1, 133, 3)
    keypoints[0, :, :2] = 0.5
    keypoints[0, :17, 2] = 2
    keypoints[0, 91:112, 2] = 2
    keypoints[0, 91:112, :2] += hand_offset
    return {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.8]]), "keypoints": keypoints}


class _MatcherStub:
    """Identity matching."""

    def __call__(self, outputs, targets, group_detr=1, target_side_safety=None):
        return [(torch.arange(len(t["labels"])), torch.arange(len(t["labels"]))) for t in targets]


class TestPartOksLoss:
    def test_each_part_counts_once(self) -> None:
        target = _target()
        pred = target["keypoints"][..., :2].clone()
        pred[0, 91:112] += 0.5  # left hand far off, body exact
        loss = part_oks_loss(pred, target["keypoints"], target["boxes"], torch.tensor(SIGMAS))
        assert loss.item() == pytest.approx(0.5, abs=1e-4)

    def test_pairwise_matches_matched(self) -> None:
        target = _target()
        preds = torch.stack([target["keypoints"][0, :, :2], target["keypoints"][0, :, :2] + 0.05])
        pairwise = part_oks_loss(preds, target["keypoints"], target["boxes"], torch.tensor(SIGMAS), pairwise=True)
        matched = part_oks_loss(preds[1:], target["keypoints"], target["boxes"], torch.tensor(SIGMAS))
        assert pairwise.shape == (2, 1)
        assert pairwise[1, 0].item() == pytest.approx(matched.item(), rel=1e-5)

    def test_unlabelled_target_costs_nothing(self) -> None:
        target = _target()
        target["keypoints"][..., 2] = 0
        loss = part_oks_loss(torch.rand(1, 133, 2), target["keypoints"], target["boxes"], torch.tensor(SIGMAS))
        assert loss.item() == 0.0

    def test_parts_of_17_keypoints_are_one(self) -> None:
        assert oks_parts(17) == ((0, 17),)


class TestScaledSigmas:
    def test_scales_only_named_parts(self) -> None:
        out = scaled_oks_sigmas(SIGMAS, {"lefthand": 0.5})
        assert out[90] == 0.05
        assert out[91] == 0.025
        assert out[112] == 0.05

    def test_unknown_part_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown parts"):
            scaled_oks_sigmas(SIGMAS, {"hands": 0.5})

    def test_tighter_sigma_gives_larger_loss(self) -> None:
        target = _target()
        pred = target["keypoints"][..., :2].clone()
        pred[0, 91:112] += 0.01
        args = (pred, target["keypoints"], target["boxes"])
        official = part_oks_loss(*args, torch.tensor(SIGMAS))
        tight = part_oks_loss(*args, torch.tensor(scaled_oks_sigmas(SIGMAS, {"lefthand": 0.5})))
        assert tight.item() > official.item()


class TestCriterionPartOks:
    def _criterion(self, scale: dict[str, float] | None = None) -> SetCriterion:
        """Keypoint-only criterion with the per-part OKS loss on."""
        return SetCriterion(
            num_classes=2, matcher=_MatcherStub(), weight_dict={}, focal_alpha=0.25, losses=["keypoints"],
            num_keypoints_per_class=[133], keypoint_oks_sigmas=SIGMAS, keypoint_part_oks_loss=True,
            keypoint_oks_sigma_scale=scale,
        )

    def test_loss_is_reported_and_zero_when_exact(self) -> None:
        target = _target()
        outputs = {"pred_logits": torch.zeros(1, 1, 2), "pred_boxes": target["boxes"][None].clone(),
                   "pred_keypoints": torch.cat([target["keypoints"][..., :2], torch.zeros(1, 133, 6)], -1)[None]}
        losses = self._criterion()(outputs, [target])
        assert losses["loss_keypoints_oks"].item() == pytest.approx(0.0, abs=1e-5)

    def test_off_by_default(self) -> None:
        criterion = SetCriterion(num_classes=2, matcher=_MatcherStub(), weight_dict={}, focal_alpha=0.25,
                                 losses=["keypoints"], num_keypoints_per_class=[133], keypoint_oks_sigmas=SIGMAS)
        target = _target()
        outputs = {"pred_logits": torch.zeros(1, 1, 2), "pred_boxes": target["boxes"][None].clone(),
                   "pred_keypoints": torch.randn(1, 1, 133, 8)}
        assert "loss_keypoints_oks" not in criterion(outputs, [target])

    def test_needs_sigmas(self) -> None:
        with pytest.raises(ValueError, match="needs keypoint_oks_sigmas"):
            SetCriterion(num_classes=2, matcher=_MatcherStub(), weight_dict={}, focal_alpha=0.25,
                         losses=["keypoints"], num_keypoints_per_class=[133], keypoint_part_oks_loss=True)

    def test_gradient_reaches_keypoints(self) -> None:
        target = _target()
        kp = torch.cat([target["keypoints"][..., :2] + 0.01, torch.zeros(1, 133, 6)], -1)[None].requires_grad_()
        outputs = {"pred_logits": torch.zeros(1, 1, 2), "pred_boxes": target["boxes"][None].clone(),
                   "pred_keypoints": kp}
        self._criterion()(outputs, [target])["loss_keypoints_oks"].backward()
        assert kp.grad is not None and kp.grad[0, 0, 91:112, :2].abs().sum() > 0


class TestMatcherPartOks:
    def test_cost_picks_the_query_with_right_fingers(self) -> None:
        target = _target()
        good = torch.cat([target["keypoints"][0, :, :2], torch.zeros(133, 6)], -1)
        bad = good.clone()
        bad[91:112, :2] += 0.05  # same box, worse hand
        matcher = HungarianMatcher(cost_class=0.0, cost_bbox=1.0, cost_giou=0.0, num_keypoints_per_class=[133],
                                   keypoint_oks_sigmas=SIGMAS, cost_part_oks=4.0)
        outputs = {"pred_logits": torch.zeros(1, 2, 2), "pred_boxes": target["boxes"].repeat(1, 2, 1),
                   "pred_keypoints": torch.stack([bad, good])[None]}
        queries, _ = matcher(outputs, [target])[0]
        assert queries.tolist() == [1]

    def test_build_matcher_routes_grouppose_coef(self) -> None:
        args = types.SimpleNamespace(set_cost_class=2.0, set_cost_bbox=5.0, set_cost_giou=2.0, focal_alpha=0.25,
                                     segmentation_head=False, keypoint_decoder="grouppose",
                                     keypoint_part_oks_cost_coef=4.0, keypoint_oks_sigmas=SIGMAS,
                                     keypoint_oks_sigma_scale={"face": 0.5})
        matcher = build_matcher(args)
        assert matcher.cost_part_oks == 4.0
        assert matcher.cost_oks == 0.0
        assert matcher.part_oks_sigmas[23] == 0.025


def test_train_config_defaults_off() -> None:
    fields = TrainConfig.model_fields
    assert fields["keypoint_part_oks_loss_coef"].default == 0.0
    assert fields["keypoint_part_oks_cost_coef"].default == 0.0
