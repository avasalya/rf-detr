# ------------------------------------------------------------------------
# COMET3D: part units (ground-truth part boxes the part branch is trained on) for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Part units: which instances are part-only, the units built from a batch, and their loss in ``SetCriterion``."""

from __future__ import annotations

import pytest
import torch

from rfdetr.models.criterion import SetCriterion
from rfdetr.models.heads.keypoints import compute_l1_keypoint_loss
from rfdetr.models.part_units import (
    build_part_units,
    noised_boxes,
    part_only_images,
    part_only_instances,
    strip_part_only,
)

NUM_KEYPOINTS = 6
GROUPS = [[2, 4], [4, 6]]  # two parts of two keypoints each; keypoints 0, 1 belong to no part
CPU = torch.device("cpu")


def _instance(part_points: dict[int, tuple[float, float]], body: bool) -> torch.Tensor:
    """``[K, 3]`` keypoints: the given points labelled (v = 2); keypoints 0, 1 annotated only when ``body``.

    Examples:
        >>> _instance({2: (0.1, 0.2)}, body=False)[:, 2].tolist()
        [-1.0, -1.0, 2.0, -1.0, -1.0, -1.0]
        >>> _instance({2: (0.1, 0.2)}, body=True)[:, 2].tolist()
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0]
    """
    keypoints = torch.zeros(NUM_KEYPOINTS, 3)
    keypoints[:, 2] = 0.0 if body else -1.0
    for index, (x, y) in part_points.items():
        keypoints[index] = torch.tensor([x, y, 2.0])
    return keypoints


def _targets() -> list[dict[str, torch.Tensor]]:
    """Two images: a person with both parts and a part-only instance of part 0; a person with part 1 only.

    Examples:
        >>> [target["labels"].shape[0] for target in _targets()]
        [2, 1]
    """
    person = _instance({2: (0.2, 0.2), 3: (0.3, 0.4), 4: (0.6, 0.6), 5: (0.7, 0.9)}, body=True)
    crop = _instance({2: (0.5, 0.1), 3: (0.9, 0.3)}, body=False)
    other = _instance({4: (0.1, 0.5), 5: (0.2, 0.7)}, body=True)
    return [
        {
            "labels": torch.tensor([0, 0]),
            "boxes": torch.tensor([[0.5, 0.5, 0.6, 0.8], [0.7, 0.2, 0.5, 0.4]]),
            "area": torch.tensor([10.0, 20.0]),
            "iscrowd": torch.tensor([0, 0]),
            "keypoints": torch.stack([person, crop]),
            "orig_size": torch.tensor([8, 8]),
        },
        {
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.3, 0.6, 0.4, 0.5]]),
            "area": torch.tensor([30.0]),
            "iscrowd": torch.tensor([0]),
            "keypoints": other[None],
            "orig_size": torch.tensor([8, 8]),
        },
    ]


class TestPartOnlyInstances:
    """An instance is part-only when its annotated keypoints all lie inside the parts."""

    def test_instance_with_only_part_keypoints_is_part_only(self) -> None:
        """Keypoints annotated in a part and nowhere else: part-only."""
        assert part_only_instances(_instance({2: (0.1, 0.2)}, body=False)[None], GROUPS).tolist() == [True]

    def test_person_is_not_part_only(self) -> None:
        """A person has annotated keypoints outside the parts, labelled or not (v = 0)."""
        assert part_only_instances(_instance({2: (0.1, 0.2)}, body=True)[None], GROUPS).tolist() == [False]

    def test_instance_without_annotated_keypoints_is_not_part_only(self) -> None:
        """A box-only instance (every keypoint v = -1) stays an ordinary detection target."""
        assert part_only_instances(_instance({}, body=False)[None], GROUPS).tolist() == [False]

    def test_part_keypoints_that_became_unfindable_still_count(self) -> None:
        """A crop whose points were cut off by an augmentation (v = 0 inside the part) is still part-only."""
        keypoints = _instance({}, body=False)
        keypoints[2, 2] = 0.0
        assert part_only_instances(keypoints[None], GROUPS).tolist() == [True]


class TestStripPartOnly:
    """Part-only instances are removed from every per-instance target entry."""

    def test_rows_removed_from_every_instance_entry(self) -> None:
        """The person of image 0 stays; image-level entries are untouched."""
        stripped = strip_part_only(_targets(), GROUPS)[0]
        for key in ("labels", "boxes", "area", "iscrowd", "keypoints"):
            assert stripped[key].shape[0] == 1
        assert stripped["area"].tolist() == [10.0]
        assert stripped["orig_size"].tolist() == [8, 8]

    def test_input_targets_are_not_modified(self) -> None:
        """The model still needs the part-only instances after the criterion stripped them."""
        targets = _targets()
        strip_part_only(targets, GROUPS)
        assert targets[0]["labels"].shape[0] == 2 and targets[0]["keypoints"].shape[0] == 2

    def test_image_without_part_only_instances_keeps_its_dictionary(self) -> None:
        """No copy when nothing is removed."""
        targets = _targets()
        assert strip_part_only(targets, GROUPS)[1] is targets[1]


class TestPartOnlyImages:
    """An image with a part-only instance shows a person without a person label."""

    def test_image_with_a_part_only_instance_is_marked(self) -> None:
        """Image 0 of ``_targets()`` holds a part-only instance, image 1 does not."""
        assert part_only_images(_targets(), GROUPS).tolist() == [True, False]

    def test_image_without_instances_is_not_marked(self) -> None:
        """An empty image and an image without keypoints are ordinary images."""
        empty = {"labels": torch.zeros(0, dtype=torch.int64), "keypoints": torch.zeros(0, NUM_KEYPOINTS, 3)}
        assert part_only_images([empty, {"labels": torch.tensor([0])}], GROUPS).tolist() == [False, False]


class TestBuildPartUnits:
    """One unit per labelled part: its box, its instance's keypoints restricted to the part, its instance's area."""

    def test_boxes_are_the_tight_boxes_of_the_parts(self) -> None:
        """Without noise the unit box is the tight (cx, cy, w, h) box of the part's labelled keypoints."""
        units = build_part_units(_targets(), GROUPS, 10, 0.0, CPU)
        assert units is not None
        part0, part1 = units.boxes
        assert part0 is not None and part1 is not None
        assert part0.shape == (2, 2, 4) and part1.shape == (2, 1, 4)
        torch.testing.assert_close(part0[0], torch.tensor([[0.25, 0.3, 0.1, 0.2], [0.7, 0.2, 0.4, 0.2]]))
        torch.testing.assert_close(part1[:, 0], torch.tensor([[0.65, 0.75, 0.1, 0.3], [0.15, 0.6, 0.1, 0.2]]))

    def test_padding_is_marked_invalid(self) -> None:
        """Image 1 has no unit of part 0: its two rows are padding."""
        units = build_part_units(_targets(), GROUPS, 10, 0.0, CPU)
        assert units is not None and units.valid[0] is not None and units.valid[1] is not None
        assert units.valid[0].tolist() == [[True, True], [False, False]]
        assert units.valid[1].tolist() == [[True], [True]]
        assert units.count == 4

    def test_targets_follow_the_order_of_the_valid_boxes(self) -> None:
        """Targets are ordered by part, then image, then unit: the order of ``prediction[valid]``."""
        units = build_part_units(_targets(), GROUPS, 10, 0.0, CPU)
        assert units is not None
        # part 0: person and crop of image 0; part 1: person of image 0, person of image 1
        torch.testing.assert_close(units.areas, torch.tensor([0.48, 0.2, 0.48, 0.2]))
        torch.testing.assert_close(units.keypoints[1, 2:4, :2], torch.tensor([[0.5, 0.1], [0.9, 0.3]]))
        torch.testing.assert_close(units.keypoints[3, 4:6, :2], torch.tensor([[0.1, 0.5], [0.2, 0.7]]))
        boxes = torch.cat([box[valid] for box, valid in zip(units.boxes, units.valid)])
        for unit, (start, end) in enumerate([(2, 4), (2, 4), (4, 6), (4, 6)]):
            points = units.keypoints[unit, start:end, :2]
            torch.testing.assert_close(boxes[unit, :2], (points.amin(0) + points.amax(0)) / 2)

    def test_keypoints_outside_the_units_part_are_excluded(self) -> None:
        """Only the unit's own part keeps its visibility; every other keypoint is v = -1 (no loss)."""
        units = build_part_units(_targets(), GROUPS, 10, 0.0, CPU)
        assert units is not None
        assert units.keypoints[0, :, 2].tolist() == [-1.0, -1.0, 2.0, 2.0, -1.0, -1.0]
        assert units.keypoints[2, :, 2].tolist() == [-1.0, -1.0, -1.0, -1.0, 2.0, 2.0]

    def test_part_without_a_box_of_positive_size_gives_no_unit(self) -> None:
        """One labelled point, or points on one line, do not span a box."""
        single = _instance({2: (0.1, 0.2)}, body=True)
        line = _instance({4: (0.1, 0.2), 5: (0.1, 0.6)}, body=True)
        target = {"labels": torch.tensor([0, 0]), "boxes": torch.rand(2, 4), "keypoints": torch.stack([single, line])}
        assert build_part_units([target], GROUPS, 10, 0.0, CPU) is None

    def test_batch_without_keypoints_gives_no_units(self) -> None:
        """Images without instances produce nothing."""
        target = {"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4),
                  "keypoints": torch.zeros(0, NUM_KEYPOINTS, 3)}
        assert build_part_units([target], GROUPS, 10, 0.0, CPU) is None

    def test_units_per_image_are_capped(self) -> None:
        """More candidates than ``max_units``: a random subset of exactly that size is kept per image."""
        units = build_part_units(_targets(), GROUPS, 2, 0.0, CPU, torch.Generator().manual_seed(0))
        assert units is not None
        per_image = sum(valid.sum(dim=1) for valid in units.valid if valid is not None)
        assert per_image.tolist() == [2, 1]
        assert units.count == 3

    def test_noise_keeps_boxes_within_the_dn_detr_range(self) -> None:
        """Centre within scale * size / 2, size within scale * size of the tight box; targets are not noised."""
        clean = build_part_units(_targets(), GROUPS, 10, 0.0, CPU)
        noisy = build_part_units(_targets(), GROUPS, 10, 0.4, CPU, torch.Generator().manual_seed(0))
        assert clean is not None and noisy is not None
        for clean_boxes, noisy_boxes, valid in zip(clean.boxes, noisy.boxes, clean.valid):
            assert clean_boxes is not None and noisy_boxes is not None and valid is not None
            size = clean_boxes[valid][:, 2:]
            difference = (noisy_boxes[valid] - clean_boxes[valid]).abs()
            assert bool((difference[:, :2] <= 0.2 * size + 1e-6).all())
            assert bool((difference[:, 2:] <= 0.4 * size + 1e-6).all())
            assert bool((difference > 0).any())
        assert torch.equal(clean.keypoints, noisy.keypoints)

    def test_noised_boxes_stay_valid(self) -> None:
        """Centres stay inside the image and sizes positive, also for boxes at the border."""
        boxes = torch.tensor([[0.0, 1.0, 0.5, 0.5], [0.5, 0.5, 1e-4, 1e-4]]).repeat(50, 1)
        noised = noised_boxes(boxes, 0.4, torch.Generator().manual_seed(0))
        assert bool((noised[:, :2] >= 0).all()) and bool((noised[:, :2] <= 1).all())
        assert bool((noised[:, 2:] > 0).all())


class _MatcherStub:
    """Matches target ``i`` of every image to query ``i``."""

    def __call__(self, outputs, targets, group_detr=1, target_side_safety=None):
        indices = []
        for target in targets:
            index = torch.arange(int(target["labels"].shape[0]), dtype=torch.int64)
            indices.append((index, index))
        return indices


def _criterion(
    part_unit_groups: list[list[int]] | None, group_detr: int = 1, losses: tuple[str, ...] = ("keypoints",)
) -> SetCriterion:
    """Criterion with a stub matcher, in training mode (keypoint loss only unless ``losses`` says otherwise).

    Examples:
        >>> _criterion(GROUPS).part_unit_groups
        [[2, 4], [4, 6]]
        >>> _criterion(GROUPS, losses=("labels",)).losses
        ['labels']
    """
    return SetCriterion(
        num_classes=2,
        matcher=_MatcherStub(),
        weight_dict={},
        focal_alpha=0.25,
        losses=list(losses),
        group_detr=group_detr,
        num_keypoints_per_class=[NUM_KEYPOINTS],
        part_unit_groups=part_unit_groups,
    ).train()


def _outputs(with_units: bool, with_aux: bool = False) -> dict:
    """Model outputs for ``_targets()``: 3 queries per image, and the part units of the batch.

    Examples:
        >>> _outputs(with_units=True)["part_units"]["pred_keypoints"].shape
        torch.Size([2, 4, 6, 8])
    """
    torch.manual_seed(0)
    outputs: dict = {
        "pred_logits": torch.zeros(2, 3, 2),
        "pred_boxes": torch.rand(2, 3, 4).clamp(0.05, 0.95),
        "pred_keypoints": torch.randn(2, 3, NUM_KEYPOINTS, 8),
    }
    if with_aux:
        outputs["aux_outputs"] = [{
            "pred_logits": torch.zeros(2, 3, 2),
            "pred_boxes": torch.rand(2, 3, 4).clamp(0.05, 0.95),
            "pred_keypoints": torch.randn(2, 3, NUM_KEYPOINTS, 8),
        }]
    if with_units:
        units = build_part_units(_targets(), GROUPS, 10, 0.0, CPU)
        assert units is not None
        outputs["part_units"] = {
            "pred_keypoints": torch.randn(2, units.count, NUM_KEYPOINTS, 8),
            "keypoints": units.keypoints,
            "areas": units.areas,
            "labels": units.labels,
        }
    return outputs


def _unit_loss_sums(outputs: dict, layer: int) -> list[torch.Tensor]:
    """Summed (l1, findable, visible, nll) keypoint losses of the units of one layer, computed directly.

    Examples:
        >>> len(_unit_loss_sums(_outputs(with_units=True), layer=1))
        4
    """
    units = outputs["part_units"]
    losses = compute_l1_keypoint_loss(
        all_pred_keypoints=units["pred_keypoints"][layer],
        target_keypoints=units["keypoints"],
        target_classes=units["labels"],
        target_areas=units["areas"],
        num_keypoints_per_class=[NUM_KEYPOINTS],
    )
    return [loss.sum() for loss in losses]


KEYS = ("loss_keypoints_l1", "loss_keypoints_findable", "loss_keypoints_visible", "loss_keypoints_nll")


class TestCriterionPartUnits:
    """Part-only instances leave the matched losses; the units' keypoint loss joins the keypoint losses."""

    def test_part_only_instances_are_not_matched(self) -> None:
        """Without units in the outputs the loss equals the loss on targets without the part-only instance."""
        outputs = _outputs(with_units=False)
        stripped = strip_part_only(_targets(), GROUPS)
        expected = _criterion(None)(outputs, stripped)
        actual = _criterion(GROUPS)(outputs, _targets())
        for key in KEYS:
            torch.testing.assert_close(actual[key], expected[key])

    def test_normalizer_counts_people_and_units(self) -> None:
        """2 people (the part-only instance is not a person) + 4 units, times the query groups."""
        criterion = _criterion(GROUPS, group_detr=3)
        assert criterion.num_boxes_for_targets(_outputs(with_units=True), _targets()).item() == (2 + 4) * 3
        assert criterion.num_boxes_for_targets(_outputs(with_units=False), _targets()).item() == 2 * 3

    def test_normalizer_without_part_units_is_unchanged(self) -> None:
        """A criterion without part units counts every instance, as before."""
        assert _criterion(None).num_boxes_for_targets(_outputs(with_units=True), _targets()).item() == 3

    def test_unit_loss_is_added_to_the_final_layer(self) -> None:
        """Final-layer keys = matched people + units, both over the common normalizer (2 people + 4 units)."""
        outputs = _outputs(with_units=True)
        matched = _criterion(None)(
            {key: value for key, value in outputs.items() if key != "part_units"},
            strip_part_only(_targets(), GROUPS),
            num_boxes=6.0,
        )
        actual = _criterion(GROUPS)(outputs, _targets())
        for key, unit_sum in zip(KEYS, _unit_loss_sums(outputs, layer=1)):
            torch.testing.assert_close(actual[key], matched[key] + unit_sum / 6.0)

    def test_unit_loss_of_earlier_layers_uses_the_auxiliary_keys(self) -> None:
        """Layer 0 of the units goes to the ``_0`` keys when the model has auxiliary outputs."""
        outputs = _outputs(with_units=True, with_aux=True)
        without_units = {key: value for key, value in outputs.items() if key != "part_units"}
        matched = _criterion(None)(without_units, strip_part_only(_targets(), GROUPS), num_boxes=6.0)
        actual = _criterion(GROUPS)(outputs, _targets())
        for key, unit_sum in zip(KEYS, _unit_loss_sums(outputs, layer=0)):
            torch.testing.assert_close(actual[key + "_0"], matched[key + "_0"] + unit_sum / 6.0)

    def test_units_starting_at_a_later_layer_use_that_layers_keys(self) -> None:
        """``first_layer`` 1 with one layer of unit predictions (part regions, 2 decoder layers): the units' loss
        goes to the final layer's keys and none to the ``_0`` keys."""
        outputs = _outputs(with_units=True, with_aux=True)
        outputs["part_units"]["pred_keypoints"] = outputs["part_units"]["pred_keypoints"][1:]
        outputs["part_units"]["first_layer"] = 1
        without_units = {key: value for key, value in outputs.items() if key != "part_units"}
        matched = _criterion(None)(without_units, strip_part_only(_targets(), GROUPS), num_boxes=6.0)
        actual = _criterion(GROUPS)(outputs, _targets())
        for key, unit_sum in zip(KEYS, _unit_loss_sums(outputs, layer=0)):
            torch.testing.assert_close(actual[key], matched[key] + unit_sum / 6.0)
            torch.testing.assert_close(actual[key + "_0"], matched[key + "_0"])

    def test_a_unit_weighs_as_much_as_a_person(self) -> None:
        """With query groups a person is matched once per group and a unit predicted once: the units' sum is
        multiplied by the group count, so explicit ``num_boxes`` (people + units) x groups gives the same mean."""
        outputs = _outputs(with_units=True)
        one_group = _criterion(GROUPS, group_detr=1)._part_unit_losses(outputs, torch.tensor(6.0))
        three_groups = _criterion(GROUPS, group_detr=3)._part_unit_losses(outputs, torch.tensor(18.0))
        for key in KEYS:
            torch.testing.assert_close(three_groups[key], one_group[key])

    def test_unit_loss_reaches_the_unit_predictions(self) -> None:
        """The added loss has a gradient for the units' predictions, and only inside each unit's part."""
        outputs = _outputs(with_units=True)
        outputs["part_units"]["pred_keypoints"].requires_grad_(True)
        losses = _criterion(GROUPS)(outputs, _targets())
        sum(losses[key] for key in KEYS).backward()
        gradient = outputs["part_units"]["pred_keypoints"].grad[-1]
        assert bool(gradient[0, 2:4].abs().sum() > 0) and not bool(gradient[0, [0, 1, 4, 5]].any())
        assert bool(gradient[2, 4:6].abs().sum() > 0) and not bool(gradient[2, :4].any())

    def test_evaluation_without_units_matches_the_plain_criterion(self) -> None:
        """Validation targets have no part-only instances and the model outputs no units: nothing changes."""
        outputs = _outputs(with_units=False)
        targets = [_targets()[1]]
        single = {key: value[1:] for key, value in outputs.items()}
        expected = _criterion(None).eval()(single, targets)
        actual = _criterion(GROUPS).eval()(single, targets)
        for key in KEYS:
            assert torch.equal(actual[key], expected[key])


class TestCriterionPartOnlyImages:
    """The class scores of an image with part-only instances are not trained (its people have no person label)."""

    @pytest.mark.parametrize("with_aux", [False, True])
    def test_class_loss_has_no_gradient_on_part_only_images(self, with_aux: bool) -> None:
        """Image 0 holds a part-only instance: no gradient for its scores; image 1 is trained as usual."""
        outputs = _outputs(with_units=False, with_aux=with_aux)
        layers = [outputs, *outputs.get("aux_outputs", [])]
        for layer in layers:
            layer["pred_logits"].requires_grad_(True)
        losses = _criterion(GROUPS, losses=("labels",))(outputs, _targets())
        sum(value for key, value in losses.items() if key.startswith("loss_ce")).backward()
        for layer in layers:
            gradient = layer["pred_logits"].grad
            assert not bool(gradient[0].any())
            assert bool(gradient[1].abs().sum() > 0)

    def test_encoder_scores_are_covered(self) -> None:
        """The two-stage encoder's scores of the image get no gradient either."""
        outputs = _outputs(with_units=False)
        outputs["enc_outputs"] = {
            "pred_logits": torch.zeros(2, 3, 2, requires_grad=True),
            "pred_boxes": torch.rand(2, 3, 4).clamp(0.05, 0.95),
        }
        losses = _criterion(GROUPS, losses=("labels",))(outputs, _targets())
        losses["loss_ce_enc"].backward()
        gradient = outputs["enc_outputs"]["pred_logits"].grad
        assert not bool(gradient[0].any()) and bool(gradient[1].abs().sum() > 0)

    def test_class_loss_without_part_units_is_unchanged(self) -> None:
        """A criterion without part units trains every image's scores."""
        outputs = _outputs(with_units=False)
        outputs["pred_logits"].requires_grad_(True)
        _criterion(None, losses=("labels",))(outputs, _targets())["loss_ce"].backward()
        assert bool((outputs["pred_logits"].grad.abs().sum(dim=(1, 2)) > 0).all())

    def test_outputs_are_not_modified(self) -> None:
        """The caller's output dictionary keeps its own score tensor."""
        outputs = _outputs(with_units=False)
        logits = outputs["pred_logits"].requires_grad_(True)
        _criterion(GROUPS, losses=("labels",))(outputs, _targets())
        assert outputs["pred_logits"] is logits


class TestCriterionBaseKeypoints:
    """``pred_keypoints_base`` (part branch, whole model trained): the original keypoints' loss joins the keys."""

    @staticmethod
    def _with_base(with_aux: bool) -> dict:
        """Outputs with base keypoints for every layer.

        Examples:
            >>> TestCriterionBaseKeypoints._with_base(with_aux=True)["aux_outputs"][0]["pred_keypoints_base"].shape
            torch.Size([2, 3, 6, 8])
        """
        outputs = _outputs(with_units=False, with_aux=with_aux)
        torch.manual_seed(5)
        for layer in [outputs, *outputs.get("aux_outputs", [])]:
            layer["pred_keypoints_base"] = torch.randn(2, 3, NUM_KEYPOINTS, 8, requires_grad=True)
        return outputs

    def test_base_loss_is_added_under_the_same_keys(self) -> None:
        """Every key = loss of the output's keypoints + loss of the base keypoints, in every layer."""
        outputs = self._with_base(with_aux=True)
        targets = strip_part_only(_targets(), GROUPS)
        plain = {key: value for key, value in outputs.items() if key != "pred_keypoints_base"}
        plain["aux_outputs"] = [{k: v for k, v in outputs["aux_outputs"][0].items() if k != "pred_keypoints_base"}]
        swapped = dict(plain, pred_keypoints=outputs["pred_keypoints_base"])
        swapped["aux_outputs"] = [
            dict(plain["aux_outputs"][0], pred_keypoints=outputs["aux_outputs"][0]["pred_keypoints_base"])
        ]
        first = _criterion(None)(plain, targets)
        second = _criterion(None)(swapped, targets)
        actual = _criterion(None)(outputs, targets)
        for key in (*KEYS, *(key + "_0" for key in KEYS)):
            torch.testing.assert_close(actual[key], first[key] + second[key])

    def test_base_loss_reaches_the_base_keypoints(self) -> None:
        """The added loss has a gradient for the matched queries' base keypoints."""
        outputs = self._with_base(with_aux=False)
        losses = _criterion(GROUPS)(outputs, _targets())
        sum(losses[key] for key in KEYS).backward()
        gradient = outputs["pred_keypoints_base"].grad
        assert bool(gradient[0, 0].abs().sum() > 0) and bool(gradient[1, 0].abs().sum() > 0)
        assert not bool(gradient[:, 1:].any())  # one person per image after the part-only instance is removed

    def test_base_equal_to_the_output_doubles_the_loss(self) -> None:
        """Base keypoints equal to the output's give twice the plain loss; without the entry it is the plain one."""
        outputs = _outputs(with_units=False)
        targets = strip_part_only(_targets(), GROUPS)
        with_base = dict(outputs, pred_keypoints_base=outputs["pred_keypoints"])
        doubled = _criterion(None)(with_base, targets)
        plain = _criterion(None)(outputs, targets)
        for key in KEYS:
            torch.testing.assert_close(doubled[key], 2 * plain[key])


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_noise_scale_zero_returns_the_boxes(scale: float) -> None:
    """No noise: the same boxes."""
    boxes = torch.rand(4, 4)
    assert noised_boxes(boxes, scale) is boxes
