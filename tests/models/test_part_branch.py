# ------------------------------------------------------------------------
# COMET3D: part branch (a separately trained copy of the GroupPose keypoint path) for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``keypoint_part_branch``: the original model's outputs never change, only the branch trains."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.math import MLP
from rfdetr.models.part_units import build_part_units
from rfdetr.models.postprocess import PostProcess
from rfdetr.models.transformer import Transformer, part_anchor_boxes
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.utilities.tensors import NestedTensor

HIDDEN = 16
NUM_QUERIES = 6
NUM_KEYPOINTS = 5
BRANCH_KEYPOINTS = [2, 3, 4]
PART_ANCHORS = [[2, 4], [4, 5]]  # two parts inside the branch's keypoints


def _transformer(
    part_branch: bool, part_anchors: list[list[int]] | None = None, part_units: bool = False
) -> Transformer:
    """Small two-stage GroupPose transformer (2 decoder layers), in eval mode.

    Examples:
        >>> _transformer(part_branch=True).keypoint_part_branch
        True
        >>> _transformer(part_branch=True, part_anchors=PART_ANCHORS).decoder.part_anchor_groups
        [(2, 4), (4, 5)]
        >>> _transformer(part_branch=True, part_anchors=PART_ANCHORS, part_units=True).part_unit_no_person.shape
        torch.Size([16])
    """
    transformer = Transformer(
        d_model=HIDDEN,
        num_queries=NUM_QUERIES,
        num_decoder_layers=2,
        sa_nhead=4,
        ca_nhead=4,
        num_feature_levels=2,
        dec_n_points=1,
        return_intermediate_dec=True,
        lite_refpoint_refine=True,
        two_stage=True,
        bbox_reparam=True,
        use_grouppose_keypoints=True,
        num_keypoints_per_class=[NUM_KEYPOINTS],
        keypoint_part_branch=part_branch,
        keypoint_part_anchors=part_anchors,
        keypoint_part_anchor_units=part_units,
    )
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(HIDDEN, 2)])
    transformer.enc_out_bbox_embed = nn.ModuleList([nn.Linear(HIDDEN, 4)])
    return transformer.eval()


def _transformer_pair(
    part_anchors: list[list[int]] | None = None, part_units: bool = False
) -> tuple[Transformer, Transformer]:
    """``(original, with part branch)`` holding the same original weights; the branch starts as their copy.

    With ``part_anchors`` the branched decoder also gets a random keypoint head (LWDETR injects its own there).

    Examples:
        >>> plain, branched = _transformer_pair()
        >>> torch.equal(plain.decoder.keypoint_pos_embed, branched.decoder.part_keypoint_pos_embed)
        True
        >>> _transformer_pair(PART_ANCHORS)[1].decoder._keypoint_head is not None
        True
    """
    torch.manual_seed(0)
    plain = _transformer(part_branch=False)
    # The write-back scale starts at 1e-6; raise it so a leak of the branch into the person query would show.
    for layer in plain.decoder.layers:
        nn.init.constant_(layer.instance_kp_layer_scale, 0.5)
    branched = _transformer(part_branch=True, part_anchors=part_anchors, part_units=part_units)
    if part_anchors:
        object.__setattr__(branched.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
    incompatible = branched.load_state_dict(plain.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys and all("part_" in key for key in incompatible.missing_keys)
    branched.sync_part_branch()
    return plain, branched


def _inputs() -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Synthetic two-level features, masks, position embeddings, reference points and query features.

    Examples:
        >>> len(_inputs()[0])
        2
    """
    torch.manual_seed(1)
    shapes = [(4, 4), (2, 2)]
    srcs = [torch.randn(2, HIDDEN, h, w) for h, w in shapes]
    masks = [torch.zeros(2, h, w, dtype=torch.bool) for h, w in shapes]
    pos = [torch.randn(2, HIDDEN, h, w) for h, w in shapes]
    return srcs, masks, pos, torch.rand(NUM_QUERIES, 4), torch.randn(NUM_QUERIES, HIDDEN)


def _perturb_branch(module: nn.Module) -> None:
    """Add noise to every part-branch parameter of ``module`` (as training would).

    Examples:
        >>> layer = nn.Linear(2, 2)
        >>> _perturb_branch(layer)  # no part-branch parameter: unchanged
    """
    torch.manual_seed(2)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if LWDETR.is_part_branch_parameter(name):
                parameter.add_(torch.randn_like(parameter))


class TestTransformerPartBranch:
    """The branch rides behind the original keypoint tokens and never changes anything else."""

    def test_branch_starts_as_exact_copy(self) -> None:
        """After the sync the branch tokens equal the original tokens at every layer."""
        _, branched = _transformer_pair()
        with torch.no_grad():
            keypoint_hs = branched(*_inputs(), cross_attn_srcs=None)[4]
        assert keypoint_hs.shape[3] == 2 * NUM_KEYPOINTS
        torch.testing.assert_close(keypoint_hs[:, :, :, NUM_KEYPOINTS:], keypoint_hs[:, :, :, :NUM_KEYPOINTS])

    def test_trained_branch_leaves_original_outputs_identical(self) -> None:
        """With changed branch weights every original output is bit-identical to the model without a branch."""
        plain, branched = _transformer_pair()
        _perturb_branch(branched)
        with torch.no_grad():
            expected = plain(*_inputs(), cross_attn_srcs=None)
            actual = branched(*_inputs(), cross_attn_srcs=None)
        assert len(actual) == len(expected)
        for index, (want, got) in enumerate(zip(expected, actual)):
            if want is None:
                assert got is None
                continue
            if index == 4:  # keypoint hidden states: the original half
                got = got[:, :, :, :NUM_KEYPOINTS]
            assert torch.equal(got, want), f"transformer output {index} changed"

    def test_trained_branch_changes_its_own_tokens(self) -> None:
        """Changed branch weights do change the branch tokens (the branch is really in the graph)."""
        _, branched = _transformer_pair()
        _perturb_branch(branched)
        with torch.no_grad():
            keypoint_hs = branched(*_inputs(), cross_attn_srcs=None)[4]
        assert not torch.allclose(keypoint_hs[:, :, :, NUM_KEYPOINTS:], keypoint_hs[:, :, :, :NUM_KEYPOINTS])

    def test_branch_needs_grouppose(self) -> None:
        """The branch is defined for the GroupPose keypoint block only."""
        with pytest.raises(ValueError, match="keypoint_part_branch"):
            Transformer(d_model=HIDDEN, num_queries=NUM_QUERIES, two_stage=True, keypoint_part_branch=True)


def _model(
    part_branch: list[int] | None,
    transformer: MagicMock,
    part_anchors: list[list[int]] | None = None,
    part_units: bool = False,
    box_output: bool = False,
    freeze: bool = True,
    tune_blocks: list[int] | None = None,
) -> LWDETR:
    """LWDETR around a mocked backbone / transformer with a randomised keypoint head, in eval mode.

    ``freeze=False``: the whole model trains with the branch (``keypoint_part_branch_freeze``).
    ``tune_blocks``: encoder blocks trained with the branch (``keypoint_part_branch_tune_blocks``); the mocked
    backbone has none.

    Examples:
        >>> transformer = MagicMock()
        >>> transformer.d_model = HIDDEN
        >>> _model(None, transformer).part_keypoint_embed is None
        True
        >>> _model(BRANCH_KEYPOINTS, transformer, PART_ANCHORS).keypoint_part_anchors
        [(2, 4), (4, 5)]
        >>> _model(BRANCH_KEYPOINTS, transformer, PART_ANCHORS, freeze=False).keypoint_part_branch_freeze
        False
    """
    torch.manual_seed(3)
    features = [NestedTensor(torch.zeros(2, HIDDEN, 4, 4), torch.zeros(2, 4, 4, dtype=torch.bool))]
    backbone = MagicMock()
    backbone.return_value = (features, [torch.zeros(2, HIDDEN, 4, 4)], None)
    if part_anchors:  # the mocked decoder needs a real part-box positional head (reset by the model)
        transformer.decoder.part_anchor_pos_head = MLP(2 * HIDDEN, HIDDEN, HIDDEN, 2)
    model = LWDETR(
        backbone=backbone,
        transformer=transformer,
        segmentation_head=None,
        num_classes=2,
        num_queries=NUM_QUERIES,
        aux_loss=True,
        group_detr=1,
        two_stage=False,
        lite_refpoint_refine=True,
        bbox_reparam=True,
        use_grouppose_keypoints=True,
        num_keypoints_per_class=[NUM_KEYPOINTS],
        keypoint_part_branch=part_branch,
        keypoint_part_anchors=part_anchors,
        keypoint_part_anchor_units=part_units,
        keypoint_part_anchor_noise=0.0,
        keypoint_part_anchor_box_output=box_output,
        keypoint_part_branch_freeze=freeze,
        keypoint_part_branch_tune_blocks=tune_blocks,
    ).eval()
    assert model.keypoint_embed is not None
    for layer in model.keypoint_embed.layers:
        nn.init.normal_(layer.weight)
        nn.init.normal_(layer.bias)
    model.sync_part_branch()
    return model


def _transformer_mock(keypoint_tokens: int) -> MagicMock:
    """Mocked transformer returning 2 decoder layers of random states with ``keypoint_tokens`` tokens per query.

    Examples:
        >>> _transformer_mock(NUM_KEYPOINTS).return_value[4].shape[3]
        5
    """
    torch.manual_seed(4)
    transformer = MagicMock()
    transformer.d_model = HIDDEN
    transformer.return_value = (
        torch.randn(2, 2, NUM_QUERIES, HIDDEN),
        torch.rand(2, 2, NUM_QUERIES, 4),
        torch.zeros(2, NUM_QUERIES, HIDDEN),
        torch.zeros(2, NUM_QUERIES, 4),
        torch.randn(2, 2, NUM_QUERIES, keypoint_tokens, HIDDEN),
        torch.zeros(2, NUM_QUERIES, NUM_KEYPOINTS, 8),
        torch.zeros(2, NUM_QUERIES, NUM_KEYPOINTS, HIDDEN),
        None,
    )
    return transformer


def _outputs(
    trained_branch: bool, part_anchors: list[list[int]] | None = None, box_output: bool = False
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], LWDETR]:
    """``(original model's output, part-branch model's output, part-branch model)`` on the same decoder states.

    The branch tokens differ from the original ones; ``trained_branch`` also changes the branch head.

    Examples:
        >>> plain, routed, _ = _outputs(trained_branch=False)
        >>> plain["pred_keypoints"].shape == routed["pred_keypoints"].shape
        True
        >>> plain, routed, _ = _outputs(trained_branch=False, part_anchors=PART_ANCHORS)
        >>> torch.equal(plain["pred_keypoints"], routed["pred_keypoints"])
        True
        >>> plain, routed, _ = _outputs(trained_branch=False, part_anchors=PART_ANCHORS, box_output=True)
        >>> torch.equal(plain["pred_keypoints"], routed["pred_keypoints"])
        False
    """
    plain_transformer = _transformer_mock(NUM_KEYPOINTS)
    branch_transformer = _transformer_mock(2 * NUM_KEYPOINTS)
    values = list(branch_transformer.return_value)
    values[4] = torch.cat([plain_transformer.return_value[4], values[4][:, :, :, NUM_KEYPOINTS:]], dim=3)
    branch_transformer.return_value = tuple(values)
    plain_model = _model(None, plain_transformer)
    branch_model = _model(BRANCH_KEYPOINTS, branch_transformer, part_anchors, box_output=box_output)
    assert branch_model.keypoint_embed is not None and plain_model.keypoint_embed is not None
    branch_model.keypoint_embed.load_state_dict(plain_model.keypoint_embed.state_dict())
    branch_model.class_embed.load_state_dict(plain_model.class_embed.state_dict())
    branch_model.bbox_embed.load_state_dict(plain_model.bbox_embed.state_dict())
    branch_model.sync_part_branch()
    if trained_branch:
        _perturb_branch(branch_model)
    samples = torch.ones(2, 3, 8, 8)
    with torch.no_grad():
        return plain_model(samples), branch_model(samples), branch_model


class TestModelPartBranch:
    """Routing: the listed keypoints come from the branch, everything else is the original model's."""

    def test_scores_and_boxes_identical(self) -> None:
        """Person scores and boxes are bit-identical to the model without a branch, at every decoder layer."""
        plain, routed, _ = _outputs(trained_branch=True)
        assert torch.equal(routed["pred_logits"], plain["pred_logits"])
        assert torch.equal(routed["pred_boxes"], plain["pred_boxes"])
        assert torch.equal(routed["aux_outputs"][0]["pred_logits"], plain["aux_outputs"][0]["pred_logits"])

    def test_other_keypoints_identical(self) -> None:
        """Keypoints outside the branch's list, and channel 7 of every keypoint, are bit-identical."""
        plain, routed, _ = _outputs(trained_branch=True)
        others = [index for index in range(NUM_KEYPOINTS) if index not in BRANCH_KEYPOINTS]
        assert torch.equal(routed["pred_keypoints"][:, :, others], plain["pred_keypoints"][:, :, others])
        assert torch.equal(routed["pred_keypoints"][..., 7], plain["pred_keypoints"][..., 7])

    def test_branch_keypoints_come_from_branch(self) -> None:
        """Channels 0-6 of the listed keypoints differ from the original (different tokens and head)."""
        plain, routed, _ = _outputs(trained_branch=True)
        difference = (routed["pred_keypoints"] - plain["pred_keypoints"])[:, :, BRANCH_KEYPOINTS, :7].abs()
        assert bool((difference.amax(dim=(0, 1)) > 0).all())

    def test_route_off_gives_original_output(self) -> None:
        """``part_branch_route = False`` outputs the original keypoints everywhere."""
        plain, _, model = _outputs(trained_branch=True)
        model.part_branch_route = False
        with torch.no_grad():
            unrouted = model(torch.ones(2, 3, 8, 8))
        assert torch.equal(unrouted["pred_keypoints"], plain["pred_keypoints"])

    def test_score_keypoints_are_the_original_ones(self) -> None:
        """``pred_keypoints_score`` (what the person score is fused with) is the original model's keypoint output."""
        plain, routed, model = _outputs(trained_branch=True)
        assert "pred_keypoints_score" not in plain
        assert torch.equal(routed["pred_keypoints_score"], plain["pred_keypoints"])
        model.part_branch_route = False
        with torch.no_grad():
            assert "pred_keypoints_score" not in model(torch.ones(2, 3, 8, 8))

    def test_postprocessed_scores_identical(self) -> None:
        """After postprocessing (uncertainty folded into the score) scores, labels and boxes equal the original's."""
        plain, routed, _ = _outputs(trained_branch=True)
        postprocess = PostProcess(num_select=2 * NUM_QUERIES, num_keypoints_per_class=[NUM_KEYPOINTS])
        sizes = torch.tensor([[32, 32], [32, 32]])
        plain_results, routed_results = postprocess(plain, sizes), postprocess(routed, sizes)
        for plain_result, routed_result in zip(plain_results, routed_results):
            for key in ("scores", "labels", "boxes"):
                assert torch.equal(routed_result[key], plain_result[key])
            assert not torch.equal(routed_result["keypoints"], plain_result["keypoints"])
        # Without the original keypoints the branch's uncertainty would move the scores.
        without = postprocess({k: v for k, v in routed.items() if k != "pred_keypoints_score"}, sizes)
        assert not torch.equal(without[0]["scores"], plain_results[0]["scores"])

    def test_export_matches_forward(self) -> None:
        """``forward_export`` routes the same keypoints as ``forward``."""
        _, routed, model = _outputs(trained_branch=True)
        values = model.transformer.return_value
        model.backbone.return_value = ([torch.zeros(2, HIDDEN, 4, 4)], None, [torch.zeros(2, HIDDEN, 4, 4)], None)
        model.transformer.return_value = (values[0][-1], values[1][-1], values[2], values[3], values[4][-1], values[5],
                                          values[6], None)
        with torch.no_grad():
            exported = model.forward_export(torch.ones(2, 3, 8, 8))
        assert len(exported) == 4
        torch.testing.assert_close(exported[2], routed["pred_keypoints"])
        torch.testing.assert_close(exported[3], routed["pred_keypoints_score"])

    def test_only_branch_trains(self) -> None:
        """Every parameter outside the branch is frozen; a keypoint loss reaches branch weights only."""
        _, _, model = _outputs(trained_branch=False)
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        assert trainable and all(LWDETR.is_part_branch_parameter(name) for name in trainable)
        model(torch.ones(2, 3, 8, 8))["pred_keypoints"][:, :, BRANCH_KEYPOINTS, :2].sum().backward()
        assert model.part_keypoint_embed is not None and model.keypoint_embed is not None
        assert model.part_keypoint_embed.layers[0].weight.grad is not None
        assert model.keypoint_embed.layers[0].weight.grad is None

    def test_schema_resize_rejected(self) -> None:
        """The branch is a copy of the keypoint schema, so resizing the schema is an error."""
        _, _, model = _outputs(trained_branch=False)
        with pytest.raises(ValueError, match="keypoint_part_branch"):
            model.reinitialize_keypoint_head([NUM_KEYPOINTS + 1])

    @pytest.mark.parametrize("indices", [[-1], [NUM_KEYPOINTS]])
    def test_index_out_of_range_rejected(self, indices: list[int]) -> None:
        """Branch indices must be keypoints of the schema."""
        with pytest.raises(ValueError, match="indices"):
            _model(indices, _transformer_mock(2 * NUM_KEYPOINTS))


class TestPartAnchorBoxes:
    """``part_anchor_boxes``: the tight box of each part's keypoints; the person box elsewhere."""

    def test_part_box_is_tight_box_of_its_keypoints(self) -> None:
        """Keypoints of a part share the box around them (cx, cy, w, h); the others keep the person box."""
        keypoints = torch.tensor([[0.9, 0.9], [0.1, 0.2], [0.2, 0.2], [0.4, 0.6], [0.7, 0.3]])
        person = torch.tensor([0.5, 0.5, 1.0, 1.0])
        boxes = part_anchor_boxes(keypoints, person, [(2, 4)])
        torch.testing.assert_close(boxes[2], torch.tensor([0.3, 0.4, 0.2, 0.4]))
        assert torch.equal(boxes[3], boxes[2])
        for index in (0, 1, 4):
            assert torch.equal(boxes[index], person)

    def test_collapsed_part_keeps_a_positive_size(self) -> None:
        """A part whose keypoints coincide gets the minimum size, not zero."""
        keypoints = torch.full((3, 2), 0.5)
        boxes = part_anchor_boxes(keypoints, torch.tensor([0.5, 0.5, 1.0, 1.0]), [(0, 3)])
        assert bool((boxes[:, 2:] > 0).all())

    def test_boxes_carry_no_gradient(self) -> None:
        """The boxes are anchors: no gradient flows into the keypoints they were made from."""
        keypoints = torch.rand(2, 5, 2, requires_grad=True)
        assert not part_anchor_boxes(keypoints, torch.rand(2, 4), [(1, 4)]).requires_grad


class TestTransformerPartAnchors:
    """Part anchors: the branch runs after the original decoder, anchored at its part boxes."""

    def test_original_outputs_identical(self) -> None:
        """With changed branch weights every original output is bit-identical to the model without a branch."""
        plain, branched = _transformer_pair(PART_ANCHORS)
        _perturb_branch(branched)
        with torch.no_grad():
            expected = plain(*_inputs(), cross_attn_srcs=None)
            actual = branched(*_inputs(), cross_attn_srcs=None)
        assert len(actual) == len(expected)
        for index, (want, got) in enumerate(zip(expected, actual)):
            if want is None:
                assert got is None
                continue
            if index == 4:  # keypoint hidden states: [K original + K branch] per layer
                assert got.shape[3] == 2 * NUM_KEYPOINTS
                got = got[:, :, :, :NUM_KEYPOINTS]
            assert torch.equal(got, want), f"transformer output {index} changed"

    def test_anchored_tokens_read_around_their_box(self) -> None:
        """Before training the branch weights equal the original ones, yet the tokens of the anchored parts differ
        from the original tokens: they read the feature map around their part box, not the person box."""
        _, branched = _transformer_pair(PART_ANCHORS)
        with torch.no_grad():
            keypoint_hs = branched(*_inputs(), cross_attn_srcs=None)[4]
        base, part = keypoint_hs[:, :, :, :NUM_KEYPOINTS], keypoint_hs[:, :, :, NUM_KEYPOINTS:]
        assert not torch.allclose(part[0][:, :, 2:], base[0][:, :, 2:])  # anchored parts read around their box

    def test_part_box_changes_the_branch_tokens(self) -> None:
        """A different keypoint head moves the part boxes, and with them the branch tokens (not the original ones)."""
        _, branched = _transformer_pair(PART_ANCHORS)
        with torch.no_grad():
            before = branched(*_inputs(), cross_attn_srcs=None)[4]
            torch.manual_seed(7)
            object.__setattr__(branched.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
            after = branched(*_inputs(), cross_attn_srcs=None)[4]
        assert torch.equal(after[:, :, :, :NUM_KEYPOINTS], before[:, :, :, :NUM_KEYPOINTS])
        assert not torch.allclose(after[:, :, :, NUM_KEYPOINTS:], before[:, :, :, NUM_KEYPOINTS:])

    def test_positional_head_starts_at_zero(self) -> None:
        """The part-box positional query adds nothing before training (last layer zero)."""
        decoder = _transformer(part_branch=True, part_anchors=PART_ANCHORS).decoder
        assert decoder.part_anchor_pos_head is not None
        last = decoder.part_anchor_pos_head.layers[-1]
        assert not bool(last.weight.any()) and not bool(last.bias.any())

    def test_anchors_need_branch(self) -> None:
        """Part anchors are defined on top of the part branch only."""
        with pytest.raises(ValueError, match="keypoint_part_anchors"):
            _transformer(part_branch=False, part_anchors=PART_ANCHORS)

    @pytest.mark.parametrize("anchors", [[[2, 4], [3, 5]], [[4, 6]], [[3, 3]]])
    def test_bad_ranges_rejected(self, anchors: list[list[int]]) -> None:
        """Ranges must be disjoint, non-empty and inside the keypoint schema."""
        with pytest.raises(ValueError, match="ranges"):
            _transformer(part_branch=True, part_anchors=anchors)


class TestModelPartAnchors:
    """Part anchors at the head: the branch outputs a correction added to the original model's final keypoints."""

    def test_untrained_output_is_the_original_model(self) -> None:
        """Before training (zero correction) scores, boxes and all keypoints are bit-identical to the original."""
        plain, routed, _ = _outputs(trained_branch=False, part_anchors=PART_ANCHORS)
        for key in ("pred_logits", "pred_boxes", "pred_keypoints"):
            assert torch.equal(routed[key], plain[key]), key
        assert torch.equal(routed["pred_keypoints_score"], plain["pred_keypoints"])

    @pytest.mark.parametrize("part_units", [False, True])
    def test_decoder_gets_the_original_keypoint_head(self, part_units: bool) -> None:
        """The decoder computes the part boxes with the original head, with and without part units."""
        transformer = MagicMock()
        transformer.d_model = HIDDEN
        model = _model(BRANCH_KEYPOINTS, transformer, PART_ANCHORS, part_units=part_units)
        assert transformer.decoder._keypoint_head is model.keypoint_embed

    def test_untrained_aux_layers_output_the_final_original_keypoints(self) -> None:
        """Every layer's branch keypoints start from the original model's final keypoints, not that layer's."""
        plain, routed, _ = _outputs(trained_branch=False, part_anchors=PART_ANCHORS)
        aux = routed["aux_outputs"][0]["pred_keypoints"]
        assert torch.equal(aux[:, :, BRANCH_KEYPOINTS, :7], plain["pred_keypoints"][:, :, BRANCH_KEYPOINTS, :7])
        others = [index for index in range(NUM_KEYPOINTS) if index not in BRANCH_KEYPOINTS]
        assert torch.equal(aux[:, :, others], plain["aux_outputs"][0]["pred_keypoints"][:, :, others])
        assert torch.equal(aux[..., 7], plain["aux_outputs"][0]["pred_keypoints"][..., 7])

    def test_trained_branch_keeps_everything_else(self) -> None:
        """With a trained branch: scores, boxes, other keypoints, channel 7 and the score keypoints are unchanged."""
        plain, routed, _ = _outputs(trained_branch=True, part_anchors=PART_ANCHORS)
        assert torch.equal(routed["pred_logits"], plain["pred_logits"])
        assert torch.equal(routed["pred_boxes"], plain["pred_boxes"])
        others = [index for index in range(NUM_KEYPOINTS) if index not in BRANCH_KEYPOINTS]
        assert torch.equal(routed["pred_keypoints"][:, :, others], plain["pred_keypoints"][:, :, others])
        assert torch.equal(routed["pred_keypoints"][..., 7], plain["pred_keypoints"][..., 7])
        assert torch.equal(routed["pred_keypoints_score"], plain["pred_keypoints"])
        difference = (routed["pred_keypoints"] - plain["pred_keypoints"])[:, :, BRANCH_KEYPOINTS, :7].abs()
        assert bool((difference.amax(dim=(0, 1)) > 0).all())

    def test_correction_is_scaled_by_the_part_box(self) -> None:
        """A constant head output ``c``: x, y move by ``c * part box size``; the other channels move by ``c``."""
        plain, _, model = _outputs(trained_branch=False, part_anchors=PART_ANCHORS)
        assert model.part_keypoint_embed is not None
        with torch.no_grad():
            model.part_keypoint_embed.layers[-1].bias.fill_(0.25)
            routed = model(torch.ones(2, 3, 8, 8))
        original = plain["pred_keypoints"]
        person_boxes = model.transformer.return_value[1][-1]
        boxes = part_anchor_boxes(original[..., :2], person_boxes, PART_ANCHORS)
        moved = routed["pred_keypoints"] - original
        torch.testing.assert_close(
            moved[:, :, BRANCH_KEYPOINTS, :2], 0.25 * boxes[:, :, BRANCH_KEYPOINTS, 2:], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            moved[:, :, BRANCH_KEYPOINTS, 2:7], torch.full_like(moved[:, :, BRANCH_KEYPOINTS, 2:7], 0.25), atol=1e-3,
            rtol=1e-3,
        )

    def test_route_off_gives_original_output(self) -> None:
        """``part_branch_route = False`` outputs the original keypoints everywhere."""
        plain, _, model = _outputs(trained_branch=True, part_anchors=PART_ANCHORS)
        model.part_branch_route = False
        with torch.no_grad():
            unrouted = model(torch.ones(2, 3, 8, 8))
        assert torch.equal(unrouted["pred_keypoints"], plain["pred_keypoints"])
        assert "pred_keypoints_score" not in unrouted

    def test_only_branch_trains(self) -> None:
        """A keypoint loss reaches the branch head only; the anchor (original keypoints) carries no gradient."""
        _, _, model = _outputs(trained_branch=True, part_anchors=PART_ANCHORS)
        model(torch.ones(2, 3, 8, 8))["pred_keypoints"][:, :, BRANCH_KEYPOINTS, :2].sum().backward()
        assert model.part_keypoint_embed is not None and model.keypoint_embed is not None
        assert model.part_keypoint_embed.layers[0].weight.grad is not None
        assert model.keypoint_embed.layers[0].weight.grad is None

    def test_sync_resets_the_correction_to_zero(self) -> None:
        """``sync_part_branch`` copies the original head, then zeroes the branch head's last layer."""
        _, _, model = _outputs(trained_branch=True, part_anchors=PART_ANCHORS)
        model.sync_part_branch()
        assert model.part_keypoint_embed is not None and model.keypoint_embed is not None
        last = model.part_keypoint_embed.layers[-1]
        assert not bool(last.weight.any()) and not bool(last.bias.any())
        assert torch.equal(model.part_keypoint_embed.layers[0].weight, model.keypoint_embed.layers[0].weight)

    @pytest.mark.parametrize("trained_branch", [False, True])
    def test_export_matches_forward(self, trained_branch: bool) -> None:
        """``forward_export`` outputs the same corrected keypoints as ``forward``, and the original ones fourth."""
        _, routed, model = _outputs(trained_branch=trained_branch, part_anchors=PART_ANCHORS)
        values = model.transformer.return_value
        model.backbone.return_value = ([torch.zeros(2, HIDDEN, 4, 4)], None, [torch.zeros(2, HIDDEN, 4, 4)], None)
        model.transformer.return_value = (values[0][-1], values[1][-1], values[2], values[3], values[4][-1], values[5],
                                          values[6], None)
        with torch.no_grad():
            exported = model.forward_export(torch.ones(2, 3, 8, 8))
        assert len(exported) == 4
        torch.testing.assert_close(exported[0], routed["pred_boxes"])
        torch.testing.assert_close(exported[1], routed["pred_logits"])
        torch.testing.assert_close(exported[2], routed["pred_keypoints"])
        torch.testing.assert_close(exported[3], routed["pred_keypoints_score"])

    def test_part_outside_branch_rejected(self) -> None:
        """Every keypoint of a part must be one the branch outputs."""
        with pytest.raises(ValueError, match="keypoint_part_anchors"):
            _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), [[1, 4]])


class TestModelPartAnchorBoxOutput:
    """``keypoint_part_anchor_box_output``: a person's branch keypoints are decoded as a part unit's."""

    def test_untrained_branch_outputs_the_part_box_centres(self) -> None:
        """Zero head output: x, y of a part's keypoints are its box centre, channels 2-6 are zero; the rest is the
        original model's."""
        plain, routed, model = _outputs(trained_branch=False, part_anchors=PART_ANCHORS, box_output=True)
        person_boxes = model.transformer.return_value[1][-1]
        boxes = part_anchor_boxes(plain["pred_keypoints"][..., :2], person_boxes, PART_ANCHORS)
        keypoints = routed["pred_keypoints"]
        torch.testing.assert_close(keypoints[:, :, BRANCH_KEYPOINTS, :2], boxes[:, :, BRANCH_KEYPOINTS, :2])
        assert not bool(keypoints[:, :, BRANCH_KEYPOINTS, 2:7].any())
        others = [index for index in range(NUM_KEYPOINTS) if index not in BRANCH_KEYPOINTS]
        assert torch.equal(keypoints[:, :, others], plain["pred_keypoints"][:, :, others])
        assert torch.equal(keypoints[..., 7], plain["pred_keypoints"][..., 7])
        assert torch.equal(routed["pred_logits"], plain["pred_logits"])
        assert torch.equal(routed["pred_boxes"], plain["pred_boxes"])
        assert torch.equal(routed["pred_keypoints_score"], plain["pred_keypoints"])

    def test_head_output_is_decoded_as_a_part_unit(self) -> None:
        """A constant head output ``c``: x, y = part box centre + ``c * part box size``, the other channels ``c``
        (the decoding of ``LWDETR._part_unit_outputs``); the original keypoint is not added."""
        plain, _, model = _outputs(trained_branch=False, part_anchors=PART_ANCHORS, box_output=True)
        assert model.part_keypoint_embed is not None
        with torch.no_grad():
            model.part_keypoint_embed.layers[-1].bias.fill_(0.25)
            routed = model(torch.ones(2, 3, 8, 8))
        person_boxes = model.transformer.return_value[1][-1]
        boxes = part_anchor_boxes(plain["pred_keypoints"][..., :2], person_boxes, PART_ANCHORS)[:, :, BRANCH_KEYPOINTS]
        keypoints = routed["pred_keypoints"][:, :, BRANCH_KEYPOINTS]
        torch.testing.assert_close(keypoints[..., :2], boxes[..., :2] + 0.25 * boxes[..., 2:])
        torch.testing.assert_close(keypoints[..., 2:7], torch.full_like(keypoints[..., 2:7], 0.25))
        aux = routed["aux_outputs"][0]["pred_keypoints"][:, :, BRANCH_KEYPOINTS]
        torch.testing.assert_close(aux[..., :2], boxes[..., :2] + 0.25 * boxes[..., 2:])

    def test_only_branch_trains(self) -> None:
        """A keypoint loss reaches the branch head only; the part boxes carry no gradient."""
        _, _, model = _outputs(trained_branch=True, part_anchors=PART_ANCHORS, box_output=True)
        model(torch.ones(2, 3, 8, 8))["pred_keypoints"][:, :, BRANCH_KEYPOINTS, :2].sum().backward()
        assert model.part_keypoint_embed is not None and model.keypoint_embed is not None
        assert model.part_keypoint_embed.layers[0].weight.grad is not None
        assert model.keypoint_embed.layers[0].weight.grad is None

    @pytest.mark.parametrize("trained_branch", [False, True])
    def test_export_matches_forward(self, trained_branch: bool) -> None:
        """``forward_export`` decodes the branch keypoints as ``forward`` does."""
        _, routed, model = _outputs(trained_branch=trained_branch, part_anchors=PART_ANCHORS, box_output=True)
        values = model.transformer.return_value
        model.backbone.return_value = ([torch.zeros(2, HIDDEN, 4, 4)], None, [torch.zeros(2, HIDDEN, 4, 4)], None)
        model.transformer.return_value = (values[0][-1], values[1][-1], values[2], values[3], values[4][-1], values[5],
                                          values[6], None)
        with torch.no_grad():
            exported = model.forward_export(torch.ones(2, 3, 8, 8))
        torch.testing.assert_close(exported[1], routed["pred_logits"])
        torch.testing.assert_close(exported[2], routed["pred_keypoints"])
        torch.testing.assert_close(exported[3], routed["pred_keypoints_score"])

    def test_matcher_gets_the_original_keypoints(self) -> None:
        """``pred_keypoints_match`` holds the original model's keypoints of every layer; without box output it is
        absent."""
        plain, routed, _ = _outputs(trained_branch=True, part_anchors=PART_ANCHORS, box_output=True)
        assert torch.equal(routed["pred_keypoints_match"], plain["pred_keypoints"])
        assert torch.equal(
            routed["aux_outputs"][0]["pred_keypoints_match"], plain["aux_outputs"][0]["pred_keypoints"]
        )
        assert not routed["pred_keypoints_match"].requires_grad
        _, anchored, _ = _outputs(trained_branch=True, part_anchors=PART_ANCHORS)
        assert "pred_keypoints_match" not in anchored and "pred_keypoints_match" not in anchored["aux_outputs"][0]

    def test_box_output_needs_anchors(self) -> None:
        """The box output is defined on top of part anchors."""
        with pytest.raises(ValueError, match="keypoint_part_anchor_box_output"):
            _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), box_output=True)


def _whole_model(box_output: bool) -> tuple[LWDETR, torch.Tensor]:
    """``(part-anchor model with the whole model training, its decoder's keypoint tokens)``, in training mode.

    The tokens ``[2, 2, NUM_QUERIES, 2 * NUM_KEYPOINTS, HIDDEN]`` require gradient.

    Examples:
        >>> model, tokens = _whole_model(box_output=True)
        >>> model.training, tokens.requires_grad
        (True, True)
    """
    transformer = _transformer_mock(2 * NUM_KEYPOINTS)
    values = list(transformer.return_value)
    tokens = values[4].requires_grad_(True)
    transformer.return_value = tuple(values)
    model = _model(BRANCH_KEYPOINTS, transformer, PART_ANCHORS, box_output=box_output, freeze=False)
    _perturb_branch(model)
    return model.train(), tokens


class TestModelPartAnchorsWholeModel:
    """``keypoint_part_branch_freeze=False``: nothing is frozen and the original keypoints keep their own loss."""

    def test_every_weight_trains(self) -> None:
        """No parameter is frozen."""
        model, _ = _whole_model(box_output=True)
        assert all(parameter.requires_grad for parameter in model.parameters())

    def test_frozen_model_stays_the_default(self) -> None:
        """Without the option only the branch trains, as before."""
        model = _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), PART_ANCHORS)
        assert model.keypoint_part_branch_freeze
        assert all(
            parameter.requires_grad == LWDETR.is_part_branch_parameter(name)
            for name, parameter in model.named_parameters()
        )

    @pytest.mark.parametrize("box_output", [False, True])
    def test_base_keypoints_are_the_original_models(self, box_output: bool) -> None:
        """``pred_keypoints_base`` holds what the model outputs with the branch switched off, for every layer."""
        model, _ = _whole_model(box_output)
        out = model(torch.ones(2, 3, 8, 8))
        model.part_branch_route = False
        with torch.no_grad():
            original = model(torch.ones(2, 3, 8, 8))
        torch.testing.assert_close(out["pred_keypoints_base"], original["pred_keypoints"])
        assert len(out["aux_outputs"]) == 1
        torch.testing.assert_close(
            out["aux_outputs"][0]["pred_keypoints_base"], original["aux_outputs"][0]["pred_keypoints"]
        )

    def test_branch_keypoints_differ_from_the_base_ones(self) -> None:
        """The output's branch keypoints are the branch's; every other keypoint equals the base one."""
        model, _ = _whole_model(box_output=True)
        out = model(torch.ones(2, 3, 8, 8))
        other = [index for index in range(NUM_KEYPOINTS) if index not in BRANCH_KEYPOINTS]
        assert torch.equal(out["pred_keypoints"][:, :, other], out["pred_keypoints_base"][:, :, other])
        assert not torch.allclose(
            out["pred_keypoints"][:, :, BRANCH_KEYPOINTS, :7], out["pred_keypoints_base"][:, :, BRANCH_KEYPOINTS, :7]
        )

    def test_base_loss_trains_the_branch_keypoints_only(self) -> None:
        """Gradient of the base keypoints reaches the original tokens of the branch's keypoints and nothing else:
        the other keypoints are trained through ``pred_keypoints`` already, the branch tokens are not involved."""
        model, tokens = _whole_model(box_output=True)
        out = model(torch.ones(2, 3, 8, 8))
        out["pred_keypoints_base"].sum().backward()
        gradient = tokens.grad[-1]  # last layer: [B, N, 2K, C]
        other = [index for index in range(NUM_KEYPOINTS) if index not in BRANCH_KEYPOINTS]
        assert bool(gradient[:, :, BRANCH_KEYPOINTS].abs().sum() > 0)
        assert not bool(gradient[:, :, other].any())
        assert not bool(gradient[:, :, NUM_KEYPOINTS:].any())

    def test_no_base_keypoints_outside_training(self) -> None:
        """Evaluation and the frozen model output no ``pred_keypoints_base``."""
        model, _ = _whole_model(box_output=True)
        with torch.no_grad():
            assert "pred_keypoints_base" not in model.eval()(torch.ones(2, 3, 8, 8))
        frozen = _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), PART_ANCHORS).train()
        with torch.no_grad():
            assert "pred_keypoints_base" not in frozen(torch.ones(2, 3, 8, 8))

    def test_needs_part_anchors(self) -> None:
        """Without part anchors the original keypoints of the branch would have no loss: refused."""
        with pytest.raises(ValueError, match="keypoint_part_anchors"):
            _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), freeze=False)

    def test_needs_a_part_branch(self) -> None:
        """The option has no meaning without a part branch."""
        with pytest.raises(ValueError, match="keypoint_part_branch"):
            _model(None, _transformer_mock(NUM_KEYPOINTS), freeze=False)


def _unit_boxes() -> list[torch.Tensor | None]:
    """Part units for ``PART_ANCHORS``: 3 boxes of part 0 per image, none of part 1.

    Examples:
        >>> _unit_boxes()[0].shape, _unit_boxes()[1]
        (torch.Size([2, 3, 4]), None)
    """
    torch.manual_seed(5)
    return [torch.cat([torch.rand(2, 3, 2) * 0.6 + 0.2, torch.rand(2, 3, 2) * 0.2 + 0.05], dim=-1), None]


class TestTransformerPartUnits:
    """Part units: the branch on given part boxes, with the "no person" query, beside the person queries."""

    def test_units_leave_every_other_output_identical(self) -> None:
        """Running units changes nothing but the units' own entry (directly before the last)."""
        _, branched = _transformer_pair(PART_ANCHORS, part_units=True)
        _perturb_branch(branched)
        with torch.no_grad():
            without = branched(*_inputs(), cross_attn_srcs=None)
            with_units = branched(*_inputs(), cross_attn_srcs=None, part_unit_boxes=_unit_boxes())
        assert len(with_units) == len(without)
        assert without[-2] is None and with_units[-2] is not None
        for index, (want, got) in enumerate(zip(without, with_units)):
            if index == len(without) - 2:
                continue
            if want is None:
                assert got is None
                continue
            assert torch.equal(got, want), f"transformer output {index} changed"

    def test_unit_tokens_hold_the_parts_keypoints_per_layer(self) -> None:
        """Part 0 ([2, 4)): 2 layers x 2 images x 3 units x 2 keypoints; part 1 got no boxes."""
        _, branched = _transformer_pair(PART_ANCHORS, part_units=True)
        with torch.no_grad():
            tokens = branched(*_inputs(), cross_attn_srcs=None, part_unit_boxes=_unit_boxes())[-2]
        assert tokens[0].shape == (2, 2, 3, 2, HIDDEN)
        assert tokens[1] is None

    def test_units_do_not_see_each_other(self) -> None:
        """Moving one unit's box changes that unit's tokens and no other unit's."""
        _, branched = _transformer_pair(PART_ANCHORS, part_units=True)
        _perturb_branch(branched)
        moved = _unit_boxes()
        assert moved[0] is not None
        moved[0][:, 1] = torch.tensor([0.3, 0.7, 0.2, 0.1])
        with torch.no_grad():
            before = branched(*_inputs(), cross_attn_srcs=None, part_unit_boxes=_unit_boxes())[-2][0]
            after = branched(*_inputs(), cross_attn_srcs=None, part_unit_boxes=moved)[-2][0]
        torch.testing.assert_close(after[:, :, [0, 2]], before[:, :, [0, 2]])
        assert not torch.allclose(after[:, :, 1], before[:, :, 1])

    def test_no_person_query_is_read_and_trained(self) -> None:
        """The units' tokens depend on the "no person" query: it receives a gradient."""
        _, branched = _transformer_pair(PART_ANCHORS, part_units=True)
        _perturb_branch(branched)
        tokens = branched(*_inputs(), cross_attn_srcs=None, part_unit_boxes=_unit_boxes())[-2][0]
        tokens.sum().backward()
        assert branched.part_unit_no_person is not None and branched.part_unit_no_person.grad is not None
        assert bool(branched.part_unit_no_person.grad.abs().sum() > 0)

    def test_no_person_query_is_a_part_unit_parameter(self) -> None:
        """Its name marks it as trained with the branch and as optional in a checkpoint."""
        names = [name for name, _ in _transformer_pair(PART_ANCHORS, part_units=True)[1].named_parameters()]
        unit_names = [name for name in names if LWDETR.is_part_unit_parameter(name)]
        assert unit_names == ["part_unit_no_person"]
        assert LWDETR.is_part_branch_parameter(unit_names[0]) and not LWDETR.is_part_anchor_parameter(unit_names[0])

    def test_units_need_anchors(self) -> None:
        """Part units are defined on top of part anchors."""
        with pytest.raises(ValueError, match="keypoint_part_anchor_units"):
            _transformer(part_branch=True, part_units=True)


def _unit_targets() -> list[dict[str, torch.Tensor]]:
    """Two images: a person with part 0 ([2, 4)) labelled, and a part-only instance of part 0.

    Examples:
        >>> [target["keypoints"].shape for target in _unit_targets()]
        [torch.Size([1, 5, 3]), torch.Size([1, 5, 3])]
    """
    person = torch.tensor([[0.5, 0.5, 2.0], [0.4, 0.6, 0.0], [0.2, 0.2, 2.0], [0.4, 0.3, 2.0], [0.0, 0.0, 0.0]])
    crop = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.6, 0.5, 2.0], [0.9, 0.7, 2.0], [0.0, 0.0, -1.0]])
    return [
        {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.6, 0.8]]), "keypoints": person[None]},
        {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.7, 0.6, 0.5, 0.4]]), "keypoints": crop[None]},
    ]


def _unit_model(trained_branch: bool) -> tuple[LWDETR, MagicMock, torch.Tensor]:
    """``(model, mocked transformer, unit tokens)``: part units on, box noise off, in training mode.

    The transformer returns ``unit tokens`` (``[2, 2, 1, 2, HIDDEN]``: one unit of part 0 per image) directly before
    its last entry, and none for part 1.

    Examples:
        >>> model, transformer, tokens = _unit_model(trained_branch=False)
        >>> model.keypoint_part_anchor_units, tokens.shape
        (True, torch.Size([2, 2, 1, 2, 16]))
    """
    transformer = _transformer_mock(2 * NUM_KEYPOINTS)
    torch.manual_seed(6)
    tokens = torch.randn(2, 2, 1, 2, HIDDEN)
    values = list(transformer.return_value)
    transformer.return_value = (*values[:-1], [tokens, None], values[-1])
    model = _model(BRANCH_KEYPOINTS, transformer, PART_ANCHORS, part_units=True)
    if trained_branch:
        _perturb_branch(model)
    return model.train(), transformer, tokens


class TestModelPartUnits:
    """Part units in the model: built from the targets in training, predicted relative to the unit box."""

    def test_no_units_outside_training(self) -> None:
        """In eval mode the transformer gets no unit boxes and the output has no units."""
        model, transformer, _ = _unit_model(trained_branch=False)
        with torch.no_grad():
            out = model.eval()(torch.ones(2, 3, 8, 8), _unit_targets())
        assert "part_units" not in out
        assert "part_unit_boxes" not in transformer.call_args.kwargs

    def test_units_in_eval_mode_when_switched_on(self) -> None:
        """``part_units_in_eval``: an eval-mode forward with targets runs the units on the exact part boxes."""
        model, transformer, _ = _unit_model(trained_branch=False)
        model.keypoint_part_anchor_noise = 0.4
        model.part_units_in_eval = True
        with torch.no_grad():
            out = model.eval()(torch.ones(2, 3, 8, 8), _unit_targets())
        boxes = transformer.call_args.kwargs["part_unit_boxes"]
        torch.testing.assert_close(boxes[0][:, 0], torch.tensor([[0.3, 0.25, 0.2, 0.1], [0.75, 0.6, 0.3, 0.2]]))
        assert out["part_units"]["pred_keypoints"].shape == (2, 2, NUM_KEYPOINTS, 8)

    def test_units_in_eval_mode_need_targets(self) -> None:
        """``part_units_in_eval`` without targets: the plain eval forward, no units."""
        model, transformer, _ = _unit_model(trained_branch=False)
        model.part_units_in_eval = True
        with torch.no_grad():
            out = model.eval()(torch.ones(2, 3, 8, 8))
        assert "part_units" not in out
        assert "part_unit_boxes" not in transformer.call_args.kwargs

    def test_unit_boxes_are_the_targets_part_boxes(self) -> None:
        """The transformer receives the tight boxes of the labelled parts (noise is off in this model)."""
        model, transformer, _ = _unit_model(trained_branch=False)
        with torch.no_grad():
            model(torch.ones(2, 3, 8, 8), _unit_targets())
        boxes = transformer.call_args.kwargs["part_unit_boxes"]
        torch.testing.assert_close(boxes[0][:, 0], torch.tensor([[0.3, 0.25, 0.2, 0.1], [0.75, 0.6, 0.3, 0.2]]))
        assert boxes[1] is None

    def test_untrained_units_predict_the_box_centre(self) -> None:
        """The branch head starts at zero: every keypoint of the part sits at the centre of the unit box."""
        model, _, _ = _unit_model(trained_branch=False)
        with torch.no_grad():
            units = model(torch.ones(2, 3, 8, 8), _unit_targets())["part_units"]
        predictions = units["pred_keypoints"]
        assert predictions.shape == (2, 2, NUM_KEYPOINTS, 8)
        centres = torch.tensor([[0.3, 0.25], [0.75, 0.6]])
        torch.testing.assert_close(predictions[:, :, 2:4, :2], centres[None, :, None, :].expand(2, 2, 2, 2))
        assert not bool(predictions[:, :, 2:4, 2:].any())

    def test_trained_units_add_the_correction_scaled_by_the_box(self) -> None:
        """x, y = box centre + head output * box size; the other channels are the head output."""
        model, _, tokens = _unit_model(trained_branch=True)
        with torch.no_grad():
            predictions = model(torch.ones(2, 3, 8, 8), _unit_targets())["part_units"]["pred_keypoints"]
            assert model.part_keypoint_embed is not None
            correction = model.part_keypoint_embed(tokens)[:, :, 0]  # [L, B (= unit), 2, 8]
        centres = torch.tensor([[0.3, 0.25], [0.75, 0.6]])[None, :, None, :]
        sizes = torch.tensor([[0.2, 0.1], [0.3, 0.2]])[None, :, None, :]
        torch.testing.assert_close(predictions[:, :, 2:4, :2], centres + correction[..., :2] * sizes)
        torch.testing.assert_close(predictions[:, :, 2:4, 2:], correction[..., 2:])
        assert bool(correction.abs().sum() > 0)

    def test_keypoints_outside_the_part_are_zero(self) -> None:
        """A unit predicts its own part only."""
        model, _, _ = _unit_model(trained_branch=True)
        with torch.no_grad():
            predictions = model(torch.ones(2, 3, 8, 8), _unit_targets())["part_units"]["pred_keypoints"]
        assert not bool(predictions[:, :, [0, 1, 4]].any())

    def test_unit_targets_come_with_the_predictions(self) -> None:
        """Keypoints, areas and labels of the units, in the order of the predictions."""
        model, _, _ = _unit_model(trained_branch=False)
        with torch.no_grad():
            units = model(torch.ones(2, 3, 8, 8), _unit_targets())["part_units"]
        expected = build_part_units(_unit_targets(), PART_ANCHORS, NUM_QUERIES, 0.0, torch.device("cpu"))
        assert expected is not None
        assert torch.equal(units["keypoints"], expected.keypoints)
        torch.testing.assert_close(units["areas"], torch.tensor([0.48, 0.2]))
        assert units["labels"].tolist() == [0, 0]
        assert units["keypoints"][:, :, 2].tolist() == [[-1.0, -1.0, 2.0, 2.0, -1.0], [-1.0, -1.0, 2.0, 2.0, -1.0]]

    def test_person_outputs_do_not_depend_on_the_units(self) -> None:
        """Boxes, scores and keypoints of the person queries are the same with and without units."""
        model, _, _ = _unit_model(trained_branch=True)
        with torch.no_grad():
            with_units = model(torch.ones(2, 3, 8, 8), _unit_targets())
            without = model(torch.ones(2, 3, 8, 8), None)
        assert "part_units" not in without
        for key in ("pred_logits", "pred_boxes", "pred_keypoints", "pred_keypoints_score"):
            assert torch.equal(with_units[key], without[key]), key

    def test_units_need_anchors(self) -> None:
        """The model rejects part units without part anchors."""
        with pytest.raises(ValueError, match="keypoint_part_anchor_units"):
            _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), None, part_units=True)


class TestPartBranchEma:
    """Weight averaging of a part-branch model: frozen weights stay bit-identical, trained ones follow the EMA."""

    def test_equal_tensor_stays_bit_identical(self) -> None:
        """A tensor equal to the model's is unchanged by any number of EMA updates."""
        torch.manual_seed(5)
        callback = RFDETREMACallback(decay=0.9998, tau=0)
        callback._exact_frozen = True
        model_value = torch.randn(1000)
        averaged = model_value.clone()
        for step in range(200):
            callback._multi_avg_fn([averaged], [model_value], step)
        assert torch.equal(averaged, model_value)

    def test_changed_tensor_follows_ema(self) -> None:
        """A tensor that differs from the model's moves by ``(1 - decay) * (model - ema)``."""
        callback = RFDETREMACallback(decay=0.9, tau=0)
        callback._exact_frozen = True
        averaged = torch.zeros(4)
        callback._multi_avg_fn([averaged], [torch.ones(4)], 0)
        torch.testing.assert_close(averaged, torch.full((4,), 0.1))


def _map_gradients(isolate: bool, output: str, second_projector: bool = False) -> list[torch.Tensor | None]:
    """Gradient of one transformer output (summed) with respect to the feature maps.

    ``output``: ``"queries"`` (person tokens), ``"original"`` / ``"branch"`` (keypoint tokens) or ``"units"`` (part
    units). ``isolate`` sets ``Transformer.part_branch_isolate_grad`` (block tuning). ``second_projector``: the
    keypoint tokens read a second projector's maps (``dual_projector_kp_only``, as the COMET2D model); the result
    then holds the gradients of the two decoder maps followed by those of the two keypoint maps.

    Examples:
        >>> [gradient is None for gradient in _map_gradients(isolate=True, output="queries")]
        [True, True]
        >>> len(_map_gradients(isolate=True, output="queries", second_projector=True))
        4
    """
    _, branched = _transformer_pair(PART_ANCHORS, part_units=True)
    _perturb_branch(branched)
    branched.part_branch_isolate_grad = isolate
    srcs, masks, pos, refpoints, queries = _inputs()
    srcs = [src.requires_grad_(True) for src in srcs]
    cross_srcs = None
    if second_projector:
        branched.dual_projector_kp_only = True
        torch.manual_seed(6)
        cross_srcs = [torch.randn_like(src).requires_grad_(True) for src in srcs]
    outputs = branched(
        srcs, masks, pos, refpoints, queries, cross_attn_srcs=cross_srcs, part_unit_boxes=_unit_boxes()
    )
    chosen = {
        "queries": outputs[0],
        "original": outputs[4][:, :, :, :NUM_KEYPOINTS],
        "branch": outputs[4][:, :, :, NUM_KEYPOINTS:],
        "units": outputs[-2][0],
    }[output]
    chosen.sum().backward()
    return [src.grad for src in srcs + (cross_srcs or [])]


class TestTransformerBlockTuning:
    """Block tuning: only the part branch's outputs send a gradient to the encoder's map."""

    def test_outputs_are_unchanged(self) -> None:
        """Detaching the map for the frozen decoder changes no value."""
        _, branched = _transformer_pair(PART_ANCHORS)
        _perturb_branch(branched)
        with torch.no_grad():
            expected = branched(*_inputs(), cross_attn_srcs=None)
            branched.part_branch_isolate_grad = True
            actual = branched(*_inputs(), cross_attn_srcs=None)
        assert len(actual) == len(expected)
        for index, (want, got) in enumerate(zip(expected, actual)):
            if want is None:
                assert got is None
                continue
            assert torch.equal(got, want), f"transformer output {index} changed"

    @pytest.mark.parametrize("second_projector", [False, True])
    @pytest.mark.parametrize("output", ["queries", "original"])
    def test_frozen_decoder_sends_no_gradient_to_the_maps(self, output: str, second_projector: bool) -> None:
        """The person tokens and the original keypoint tokens read every map detached.

        The original keypoint tokens are a slice of ``cat([original, branch])``: autograd then hands the branch an
        all-zero gradient, which reaches the maps as exact zeros instead of ``None``.
        """
        gradients = _map_gradients(isolate=True, output=output, second_projector=second_projector)
        assert all(gradient is None or not bool(gradient.any()) for gradient in gradients)

    @pytest.mark.parametrize("output", ["branch", "units"])
    def test_part_branch_sends_its_gradient_to_the_map(self, output: str) -> None:
        """The branch's tokens, of people and of part units, read the map with gradient."""
        gradients = _map_gradients(isolate=True, output=output)
        assert sum(float(gradient.abs().sum()) for gradient in gradients if gradient is not None) > 0

    @pytest.mark.parametrize("output", ["branch", "units"])
    def test_part_branch_sends_its_gradient_to_the_second_projectors_map(self, output: str) -> None:
        """With a second projector the branch reads the keypoint maps (the last two) with gradient."""
        gradients = _map_gradients(isolate=True, output=output, second_projector=True)
        assert sum(float(gradient.abs().sum()) for gradient in gradients[2:] if gradient is not None) > 0

    def test_off_by_default(self) -> None:
        """Without block tuning the person tokens send their gradient to the map as before."""
        assert not _transformer_pair(PART_ANCHORS)[1].part_branch_isolate_grad
        gradients = _map_gradients(isolate=False, output="queries")
        assert sum(float(gradient.abs().sum()) for gradient in gradients if gradient is not None) > 0


class TestModelBlockTuning:
    """``keypoint_part_branch_tune_blocks``: encoder blocks trained with the part branch."""

    def test_missing_block_is_an_error(self) -> None:
        """A block the encoder does not have (here: a mocked backbone without parameters) is refused."""
        with pytest.raises(ValueError, match=r"the encoder has no block \[3, 4\]"):
            _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), PART_ANCHORS, tune_blocks=[4, 3])

    def test_needs_part_anchors(self) -> None:
        """Block tuning is defined on top of the part-anchor branch."""
        with pytest.raises(ValueError, match="keypoint_part_branch_tune_blocks needs"):
            _model(BRANCH_KEYPOINTS, _transformer_mock(2 * NUM_KEYPOINTS), tune_blocks=[3])

    def test_off_by_default(self) -> None:
        """Without the option nothing but the branch trains and the transformer is left as it was."""
        transformer = _transformer_mock(2 * NUM_KEYPOINTS)
        transformer.part_branch_isolate_grad = False
        model = _model(BRANCH_KEYPOINTS, transformer, PART_ANCHORS)
        assert model.keypoint_part_branch_tune_blocks == []
        assert transformer.part_branch_isolate_grad is False


WHOLEBODY_PARTS = [[23, 91], [91, 112], [112, 133]]


class TestBlockTuningConfig:
    """Option sets block tuning cannot run with are refused when the config is built."""

    def test_part_anchor_branch_with_tuned_blocks_is_accepted(self) -> None:
        """Frozen model + part-anchor branch + three tuned blocks is the supported set."""
        config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            keypoint_part_branch=list(range(23, 133)),
            keypoint_part_anchors=WHOLEBODY_PARTS,
            keypoint_part_branch_tune_blocks=[3, 4, 5],
        )
        assert config.keypoint_part_branch_tune_blocks == [3, 4, 5]

    def test_off_by_default(self) -> None:
        """Existing configs tune no encoder block."""
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None).keypoint_part_branch_tune_blocks is None

    def test_needs_the_part_anchor_branch(self) -> None:
        """Without a part branch there is no loss to tune the blocks with."""
        with pytest.raises(ValueError, match="keypoint_part_branch_tune_blocks needs keypoint_part_branch"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_part_branch_tune_blocks=[3, 4, 5])

    def test_repeated_block_is_refused(self) -> None:
        """Every block is listed once."""
        with pytest.raises(ValueError, match="distinct block indices"):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None,
                keypoint_part_branch=list(range(23, 133)),
                keypoint_part_anchors=WHOLEBODY_PARTS,
                keypoint_part_branch_tune_blocks=[3, 3, 4],
            )
