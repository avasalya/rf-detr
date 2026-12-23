# ------------------------------------------------------------------------
# COMET3D: part regions, per-layer part boxes the GroupPose keypoint tokens read around
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``keypoint_part_regions``: from the second decoder layer on, the keypoint tokens of a part read
the feature map around the tight box of that part's keypoints from the layer before, and their keypoints are decoded
inside that box, for people and for part units alike. No second set of tokens."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.math import MLP
from rfdetr.models.transformer import Transformer, part_anchor_boxes
from rfdetr.models.weights import remap_part_region_mix
from rfdetr.utilities.tensors import NestedTensor

HIDDEN = 16
NUM_QUERIES = 6
NUM_KEYPOINTS = 5
IMAGE = 48  # px; the projector's map below is 3 x 3 (stride 16)
GRID = 3
KEYPOINT_TOKENS = 4  # index of the keypoint tokens in the transformer's outputs
REGION_FRAMES = 7  # index of the part-region frames in the transformer's outputs
PART_REGIONS = [[2, 4], [4, 5]]  # two parts; keypoints 0 and 1 belong to no part
WHOLEBODY_PARTS = [[23, 91], [91, 112], [112, 133]]


def _transformer(regions: list[list[int]] | None, **overrides: Any) -> Transformer:
    """Small single-level two-stage GroupPose transformer (2 decoder layers), in eval mode.

    Examples:
        >>> _transformer(PART_REGIONS).decoder.part_region_groups
        [(2, 4), (4, 5)]
        >>> _transformer(None).decoder.part_region_pos_head is None
        True
    """
    arguments: dict[str, Any] = dict(
        d_model=HIDDEN,
        num_queries=NUM_QUERIES,
        num_decoder_layers=2,
        sa_nhead=4,
        ca_nhead=4,
        num_feature_levels=1,
        dec_n_points=1,
        return_intermediate_dec=True,
        lite_refpoint_refine=True,
        two_stage=True,
        bbox_reparam=True,
        use_grouppose_keypoints=True,
        num_keypoints_per_class=[NUM_KEYPOINTS],
        keypoint_part_regions=regions,
    )
    arguments.update(overrides)
    transformer = Transformer(**arguments)
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(HIDDEN, 2)])
    transformer.enc_out_bbox_embed = nn.ModuleList([nn.Linear(HIDDEN, 4)])
    return transformer.eval()


def _transformer_pair(opened: bool = True, **overrides: Any) -> tuple[Transformer, Transformer]:
    """``(without, with part regions)`` holding the same weights everywhere else, and the same random keypoint head
    on the decoder with regions (LWDETR injects its own there). ``opened`` sets ``part_region_mix`` to 1 (the part
    tokens read around their part box); else it keeps its start value 0 (they read the person box).

    Examples:
        >>> plain, regions = _transformer_pair()
        >>> plain.decoder.part_region_groups, regions.decoder._keypoint_head is not None
        ([], True)
    """
    torch.manual_seed(0)
    plain = _transformer(None, **overrides)
    regions = _transformer(PART_REGIONS, **overrides)
    incompatible = regions.load_state_dict(plain.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys
    assert all(
        key.startswith("decoder.part_region_pos_head.") or key == "decoder.part_region_mix"
        for key in incompatible.missing_keys
    )
    if opened:
        with torch.no_grad():
            regions.decoder.part_region_mix.fill_(1.0)
    torch.manual_seed(5)
    object.__setattr__(regions.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
    return plain, regions


def _inputs(padded: bool = False) -> tuple[list[Any], dict[str, torch.Tensor]]:
    """``(transformer arguments, fine-map keyword arguments)``: one 3 x 3 level and 48 px images.

    ``padded`` marks the right third of the second image as padding, in the image mask and the level mask.

    Examples:
        >>> arguments, keywords = _inputs()
        >>> arguments[0][0].shape, keywords["part_image"].shape
        (torch.Size([2, 16, 3, 3]), torch.Size([2, 3, 48, 48]))
    """
    torch.manual_seed(1)
    srcs = [torch.randn(2, HIDDEN, GRID, GRID)]
    pos = [torch.randn(2, HIDDEN, GRID, GRID)]
    image_mask = torch.zeros(2, IMAGE, IMAGE, dtype=torch.bool)
    if padded:
        image_mask[1, :, 2 * IMAGE // 3 :] = True
    masks = [F.interpolate(image_mask[None].float(), size=(GRID, GRID)).to(torch.bool)[0]]
    arguments = [srcs, masks, pos, torch.rand(NUM_QUERIES, 4), torch.randn(NUM_QUERIES, HIDDEN)]
    return arguments, {"part_image": torch.randn(2, 3, IMAGE, IMAGE), "part_image_mask": image_mask}


class TestPartRegionReferences:
    """``TransformerDecoder._part_region_references``: the boxes and positional queries of one layer."""

    def _decoder_and_tokens(self) -> tuple[Any, torch.Tensor, torch.Tensor]:
        """The decoder with regions, keypoint tokens ``[2, 6, 5, 16]`` and person boxes ``[2, 6, 4]``."""
        decoder = _transformer_pair()[1].decoder
        torch.manual_seed(3)
        tokens = torch.randn(2, NUM_QUERIES, NUM_KEYPOINTS, HIDDEN)
        boxes = torch.rand(2, NUM_QUERIES, 4) * 0.5 + 0.25
        return decoder, tokens, boxes

    def test_part_tokens_get_the_tight_box_of_their_parts_keypoints(self) -> None:
        """The reference of a part's tokens is the tight box around that part's decoded keypoints."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            reference, _, _ = decoder._part_region_references(tokens, boxes, None)
            keypoints = decoder._keypoint_head(tokens)[..., :2] * boxes[..., None, 2:] + boxes[..., None, :2]
        reference = reference.reshape(2, NUM_QUERIES, NUM_KEYPOINTS, 1, 4)[:, :, :, 0]
        torch.testing.assert_close(reference, part_anchor_boxes(keypoints, boxes, PART_REGIONS))
        part = keypoints[:, :, 2:4]
        low, high = part.amin(dim=2), part.amax(dim=2)
        torch.testing.assert_close(reference[:, :, 2], torch.cat([(low + high) / 2, high - low], dim=-1))
        torch.testing.assert_close(reference[:, :, 3], reference[:, :, 2])

    def test_tokens_outside_every_part_keep_the_person_box(self) -> None:
        """Keypoints 0 and 1 belong to no part: their reference is the person box."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            reference, _, _ = decoder._part_region_references(tokens, boxes, None)
        reference = reference.reshape(2, NUM_QUERIES, NUM_KEYPOINTS, 1, 4)[:, :, :, 0]
        torch.testing.assert_close(reference[:, :, 0], boxes)
        torch.testing.assert_close(reference[:, :, 1], boxes)

    def test_valid_ratios_scale_the_boxes_per_level(self) -> None:
        """With padding the boxes are scaled by the map's valid ratios, one reference per level."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        ratios = torch.tensor([[[1.0, 1.0, 1.0, 1.0]], [[0.5, 1.0, 0.5, 1.0]]])
        with torch.no_grad():
            plain, _, _ = decoder._part_region_references(tokens, boxes, None)
            scaled, _, _ = decoder._part_region_references(tokens, boxes, ratios)
        assert scaled.shape == (2, NUM_QUERIES * NUM_KEYPOINTS, 1, 4)
        torch.testing.assert_close(scaled[0], plain[0])
        torch.testing.assert_close(scaled[1], plain[1] * ratios[1, 0])

    def test_boxes_carry_no_gradient_to_the_tokens(self) -> None:
        """The boxes are anchors: no gradient flows from a layer's read position into the layer before; it reaches
        ``part_region_mix`` only."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        tokens.requires_grad_()
        reference, _, _ = decoder._part_region_references(tokens, boxes, None)
        reference.sum().backward()
        assert tokens.grad is None
        assert decoder.part_region_mix.grad is not None

    def test_mix_below_zero_is_put_back_and_gets_a_gradient_in_training(self) -> None:
        """A mix an optimizer step moved below 0 returns to 0 in training and gets a gradient again."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            decoder.part_region_mix.fill_(-3e-4)
        decoder.train()
        reference, _, _ = decoder._part_region_references(tokens, boxes, None)
        reference.sum().backward()
        assert decoder.part_region_mix.tolist() == [0.0] * len(PART_REGIONS)
        assert decoder.part_region_mix.grad is not None
        assert bool((decoder.part_region_mix.grad != 0).all())

    @pytest.mark.parametrize("start", [-3e-4, 0.0, 0.5, 1.5])
    def test_several_layers_in_training_keep_the_graph_valid(self, start: float) -> None:
        """The method runs once per decoder layer: its later calls must not write the mix the first call used."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            decoder.part_region_mix.fill_(start)
        decoder.train()
        total = sum(decoder._part_region_references(tokens, boxes, None)[0].sum() for _ in range(4))
        total.backward()
        assert decoder.part_region_mix.grad is not None
        assert bool(((decoder.part_region_mix >= 0) & (decoder.part_region_mix <= 1)).all())

    def test_mix_below_zero_is_left_as_stored_in_eval(self) -> None:
        """Eval never writes the parameter: a stored negative mix is read as 0 and stays as it is."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            decoder.part_region_mix.fill_(-3e-4)
            reference, _, _ = decoder._part_region_references(tokens, boxes, None)
        reference = reference.reshape(2, NUM_QUERIES, NUM_KEYPOINTS, 4)
        torch.testing.assert_close(reference, boxes[:, :, None].expand(2, NUM_QUERIES, NUM_KEYPOINTS, 4))
        assert bool((decoder.part_region_mix < 0).all())

    def test_closed_mix_reads_the_person_box(self) -> None:
        """At its start value 0 ``part_region_mix`` keeps every token on the person box."""
        decoder = _transformer_pair(opened=False)[1].decoder
        _, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            reference, _, _ = decoder._part_region_references(tokens, boxes, None)
        reference = reference.reshape(2, NUM_QUERIES, NUM_KEYPOINTS, 4)
        torch.testing.assert_close(reference, boxes[:, :, None].expand(2, NUM_QUERIES, NUM_KEYPOINTS, 4))

    def test_positional_query_starts_at_zero(self) -> None:
        """Before training the part box adds nothing to the tokens' positional queries."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            _, position, _ = decoder._part_region_references(tokens, boxes, None)
        assert position.shape == (2, NUM_QUERIES, NUM_KEYPOINTS, HIDDEN)
        assert not bool(position.any())

    def test_trained_positional_query_reaches_the_parts_only(self) -> None:
        """With a trained positional head the tokens of a part share one added query; other tokens get none."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        torch.manual_seed(4)
        with torch.no_grad():
            for parameter in decoder.part_region_pos_head.parameters():
                parameter.add_(torch.randn_like(parameter))
            _, position, _ = decoder._part_region_references(tokens, boxes, None)
        assert not bool(position[:, :, :2].any())
        assert bool(position[:, :, 2].abs().sum() > 0)
        torch.testing.assert_close(position[:, :, 3], position[:, :, 2])
        assert not torch.allclose(position[:, :, 4], position[:, :, 2])

    def test_frames_are_the_boxes_relative_to_the_person_box(self) -> None:
        """Person box centre + frame offset * person size is the box centre; frame size * person size its size.
        Tokens outside every part get the person box itself: offset 0, size 1."""
        decoder, tokens, boxes = self._decoder_and_tokens()
        with torch.no_grad():
            reference, _, frames = decoder._part_region_references(tokens, boxes, None)
        reference = reference.reshape(2, NUM_QUERIES, NUM_KEYPOINTS, 1, 4)[:, :, :, 0]
        assert frames.shape == (2, NUM_QUERIES, NUM_KEYPOINTS, 4)
        person = boxes[:, :, None]
        centres = person[..., :2] + frames[..., :2] * person[..., 2:]
        torch.testing.assert_close(centres, reference[..., :2], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(frames[..., 2:] * person[..., 2:], reference[..., 2:], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(frames[:, :, :2], torch.tensor([0.0, 0.0, 1.0, 1.0]).expand(2, NUM_QUERIES, 2, 4))
        assert not frames.requires_grad

    def test_needs_the_keypoint_head(self) -> None:
        """Without the head LWDETR injects the part boxes cannot be built."""
        decoder = _transformer(PART_REGIONS).decoder
        with pytest.raises(ValueError, match="keypoint_part_regions"):
            decoder._part_region_references(torch.zeros(1, 1, NUM_KEYPOINTS, HIDDEN), torch.zeros(1, 1, 4), None)


class TestTransformerPartRegions:
    """Part regions in the decoder: layer 1 is unchanged, later layers read around the part boxes."""

    @pytest.mark.parametrize("padded", [False, True])
    def test_outputs_keep_their_layout(self, padded: bool) -> None:
        """Same outputs as the model without regions (K keypoint tokens per person, no second set) plus one entry:
        the box every token of a layer read, relative to its person box."""
        plain, regions = _transformer_pair()
        arguments, _ = _inputs(padded)
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None)
            actual = regions(*arguments, cross_attn_srcs=None)
        assert len(actual) == len(expected) + 1
        assert actual[KEYPOINT_TOKENS].shape == expected[KEYPOINT_TOKENS].shape
        assert actual[KEYPOINT_TOKENS].shape[3] == NUM_KEYPOINTS
        frames = actual[REGION_FRAMES]
        assert frames.shape == (2, 2, NUM_QUERIES, NUM_KEYPOINTS, 4)
        identity = torch.tensor([0.0, 0.0, 1.0, 1.0])
        torch.testing.assert_close(frames[0], identity.expand(2, NUM_QUERIES, NUM_KEYPOINTS, 4))
        torch.testing.assert_close(frames[1][:, :, :2], identity.expand(2, NUM_QUERIES, 2, 4))
        torch.testing.assert_close(frames[1][:, :, 3], frames[1][:, :, 2])
        assert not torch.allclose(frames[1][:, :, 2], identity.expand(2, NUM_QUERIES, 4))

    def test_first_layer_is_unchanged(self) -> None:
        """The first layer has no keypoints to build boxes from: its tokens equal the model without regions."""
        plain, regions = _transformer_pair()
        arguments, _ = _inputs()
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
            actual = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
        assert torch.equal(actual[0], expected[0])

    def test_start_state_is_the_model_without_regions(self) -> None:
        """``part_region_mix`` 0 and the positional head at zero: every layer's tokens equal the model without
        regions (the model starts as the one it is loaded from)."""
        plain, regions = _transformer_pair(opened=False)
        arguments, _ = _inputs(padded=True)
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
            actual = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_second_layer_reads_around_the_part_boxes(self) -> None:
        """With equal weights the second layer's part tokens differ: they read around their part box."""
        plain, regions = _transformer_pair()
        arguments, _ = _inputs()
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
            actual = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
        assert not torch.allclose(actual[1][:, :, 2:], expected[1][:, :, 2:])

    def test_keypoint_head_moves_the_part_boxes(self) -> None:
        """A different keypoint head gives different part boxes, and with them different second-layer tokens."""
        _, regions = _transformer_pair()
        arguments, _ = _inputs()
        with torch.no_grad():
            before = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
            torch.manual_seed(7)
            object.__setattr__(regions.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
            after = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
        assert torch.equal(after[0], before[0])
        assert not torch.allclose(after[1][:, :, 2:], before[1][:, :, 2:])

    @pytest.mark.parametrize("padded", [False, True])
    def test_works_with_the_keypoint_fine_map(self, padded: bool) -> None:
        """With ``keypoint_fine_stride`` the part boxes are placed on the fine map the tokens read."""
        plain, regions = _transformer_pair(keypoint_fine_stride=4)
        arguments, keywords = _inputs(padded)
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            actual = regions(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert actual.shape == expected.shape
        assert torch.equal(actual[0], expected[0])
        assert not torch.allclose(actual[1][:, :, 2:], expected[1][:, :, 2:])

    @pytest.mark.parametrize("start", [-3e-4, 0.0, 0.5])
    def test_training_backward_through_four_decoder_layers(self, start: float) -> None:
        """Forward and backward of the 4-layer decoder in training, the mix at, below and above its start value
        (job 3283278 of 2026-12-23 failed here: the mix was written in place in every layer)."""
        torch.manual_seed(0)
        regions = _transformer(PART_REGIONS, num_decoder_layers=4)
        object.__setattr__(regions.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
        with torch.no_grad():
            regions.decoder.part_region_mix.fill_(start)
        regions.train()
        arguments, _ = _inputs()
        tokens = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
        tokens.sum().backward()
        assert regions.decoder.part_region_mix.grad is not None

    def test_training_mode_with_query_groups(self) -> None:
        """Training (several query groups) runs and gives one token set per query of every group."""
        torch.manual_seed(0)
        regions = _transformer(PART_REGIONS, group_detr=2)
        regions.enc_out_class_embed = nn.ModuleList([nn.Linear(HIDDEN, 2) for _ in range(2)])
        regions.enc_out_bbox_embed = nn.ModuleList([nn.Linear(HIDDEN, 4) for _ in range(2)])
        object.__setattr__(regions.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
        regions.train()
        arguments, _ = _inputs()
        arguments[3] = torch.rand(2 * NUM_QUERIES, 4)
        arguments[4] = torch.randn(2 * NUM_QUERIES, HIDDEN)
        tokens = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS]
        assert tokens.shape == (2, 2, 2 * NUM_QUERIES, NUM_KEYPOINTS, HIDDEN)
        tokens.sum().backward()
        assert regions.decoder.part_region_pos_head.layers[0].weight.grad is not None

    def test_export_mode_gives_the_same_tokens(self) -> None:
        """Export mode (no masks) gives the last layer's keypoint tokens and frames of the eager model."""
        _, regions = _transformer_pair()
        arguments, _ = _inputs()
        with torch.no_grad():
            eager = regions(*arguments, cross_attn_srcs=None)[KEYPOINT_TOKENS][-1]
            eager_frames = regions(*arguments, cross_attn_srcs=None)[REGION_FRAMES][-1]
            for module in regions.modules():
                if hasattr(module, "export") and hasattr(module, "_export") and not module._export:
                    module.export()
            arguments[1] = None
            exported = regions(*arguments, cross_attn_srcs=None)
        torch.testing.assert_close(exported[KEYPOINT_TOKENS], eager, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(exported[REGION_FRAMES], eager_frames, atol=1e-4, rtol=1e-4)

    def test_positional_head_starts_at_zero(self) -> None:
        """The part-box positional query adds nothing before training (last layer zero)."""
        head = _transformer(PART_REGIONS).decoder.part_region_pos_head
        assert head is not None
        assert not bool(head.layers[-1].weight.any()) and not bool(head.layers[-1].bias.any())

    def test_needs_two_decoder_layers(self) -> None:
        """The first layer has no part boxes: with one layer the regions would do nothing."""
        with pytest.raises(ValueError, match="at least 2 decoder layers"):
            _transformer(PART_REGIONS, num_decoder_layers=1)

    def test_not_with_a_part_branch(self) -> None:
        """Part regions replace the part branch: both together are refused."""
        with pytest.raises(ValueError, match="keypoint_part_regions"):
            _transformer(PART_REGIONS, keypoint_part_branch=True)

    def test_needs_keypoint_cross_attention(self) -> None:
        """Without the keypoint tokens' read of the feature map there is nothing to place."""
        with pytest.raises(ValueError, match="keypoint_part_regions"):
            _transformer(PART_REGIONS, keypoint_cross_attn=False)

    @pytest.mark.parametrize("ranges", [[[2, 4], [3, 5]], [[4, 6]], [[3, 3]]])
    def test_bad_ranges_rejected(self, ranges: list[list[int]]) -> None:
        """Ranges must be disjoint, non-empty and inside the keypoint schema."""
        with pytest.raises(ValueError, match="ranges"):
            _transformer(ranges)


def _unit_boxes() -> list[torch.Tensor | None]:
    """One unit of part 0 per image (``[2, 1, 4]``) and none of part 1.

    Examples:
        >>> boxes = _unit_boxes()
        >>> boxes[0].shape, boxes[1]
        (torch.Size([2, 1, 4]), None)
    """
    return [torch.tensor([[[0.3, 0.25, 0.2, 0.1]], [[0.6, 0.6, 0.3, 0.2]]]), None]


def _unit_transformer() -> Transformer:
    """Transformer with part regions and part units and a keypoint head on its decoder, in eval mode.

    Examples:
        >>> _unit_transformer().part_unit_no_person.shape
        torch.Size([16])
    """
    torch.manual_seed(0)
    transformer = _transformer(PART_REGIONS, keypoint_part_anchor_units=True)
    torch.manual_seed(5)
    object.__setattr__(transformer.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
    return transformer


class TestTransformerPartRegionUnits:
    """Part units with part regions: the decoder's own keypoint blocks on given part boxes, without a person."""

    def test_unit_tokens_hold_the_parts_keypoints_per_layer(self) -> None:
        """Per part with boxes: tokens ``[L, B, M, K_part, C]``, directly before the last output; else ``None``."""
        transformer = _unit_transformer()
        arguments, _ = _inputs()
        with torch.no_grad():
            outputs = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=_unit_boxes())
        unit_tokens = outputs[-2]
        assert unit_tokens[0].shape == (2, 2, 1, 2, HIDDEN)
        assert unit_tokens[1] is None

    def test_units_leave_every_other_output_identical(self) -> None:
        """People do not see the units: tokens and frames equal the run without units."""
        transformer = _unit_transformer()
        arguments, _ = _inputs()
        with torch.no_grad():
            without = transformer(*arguments, cross_attn_srcs=None)
            with_units = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=_unit_boxes())
        assert torch.equal(with_units[KEYPOINT_TOKENS], without[KEYPOINT_TOKENS])
        assert torch.equal(with_units[REGION_FRAMES], without[REGION_FRAMES])
        assert torch.equal(with_units[0], without[0])

    def test_unit_box_changes_the_unit_tokens(self) -> None:
        """A unit reads the feature map around its own box."""
        transformer = _unit_transformer()
        arguments, _ = _inputs()
        moved = _unit_boxes()
        assert moved[0] is not None
        moved[0] = moved[0] + torch.tensor([0.3, 0.3, 0.0, 0.0])
        with torch.no_grad():
            before = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=_unit_boxes())[-2][0]
            after = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=moved)[-2][0]
        assert not torch.allclose(after, before)

    def test_units_train_the_decoders_keypoint_blocks_and_the_no_person_query(self) -> None:
        """The units' gradient reaches the "no person" query and the keypoint block of every decoder layer (the
        weights a person's keypoint tokens use: there is no second set)."""
        transformer = _unit_transformer()
        arguments, _ = _inputs()
        tokens = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=_unit_boxes())[-2][0]
        # A weighted sum: the plain sum of LayerNorm outputs (every layer ends in one) is constant, its gradient 0.
        weights = torch.randn(tokens.shape, generator=torch.Generator().manual_seed(1))
        (tokens * weights).sum().backward()
        assert bool(transformer.part_unit_no_person.grad.abs().sum() > 0)
        for layer in transformer.decoder.layers:
            assert bool(layer.kp_linear1.weight.grad.abs().sum() > 0)

    def test_units_need_anchors_or_regions(self) -> None:
        """Part units without part anchors and without part regions are refused."""
        with pytest.raises(ValueError, match="keypoint_part_anchor_units"):
            _transformer(None, keypoint_part_anchor_units=True)


def _region_frames() -> torch.Tensor:
    """Frames ``[2 layers, 2, NUM_QUERIES, NUM_KEYPOINTS, 4]`` as the decoder returns them: the first layer and the
    tokens outside every part read the person box (0, 0, 1, 1); the tokens of a part share one box.

    Examples:
        >>> frames = _region_frames()
        >>> frames.shape, frames[0, 0, 0, 0].tolist(), bool(torch.equal(frames[1, :, :, 2], frames[1, :, :, 3]))
        (torch.Size([2, 2, 6, 5, 4]), [0.0, 0.0, 1.0, 1.0], True)
    """
    torch.manual_seed(8)
    frames = torch.tensor([0.0, 0.0, 1.0, 1.0]).repeat(2, 2, NUM_QUERIES, NUM_KEYPOINTS, 1)
    for start, end in PART_REGIONS:
        box = torch.cat([torch.rand(2, NUM_QUERIES, 2) - 0.5, torch.rand(2, NUM_QUERIES, 2) * 0.3 + 0.1], dim=-1)
        frames[1, :, :, start:end] = box[:, :, None]
    return frames


def _region_model(regions: bool, trained: bool = False, units: bool = False) -> tuple[LWDETR, torch.Tensor]:
    """``(model, keypoint tokens)``: LWDETR around a mocked backbone / transformer with a randomised keypoint head.

    The mocked transformer returns 2 decoder layers of the same random states with and without ``regions``; with
    regions also ``_region_frames()`` (entry 7), with ``units`` also unit tokens ``[2, 2, 1, 2, HIDDEN]`` of part 0
    (one unit per image). ``trained`` randomises the region head, which starts at zero. Eval mode.

    Examples:
        >>> _region_model(regions=False)[0].part_region_embed is None
        True
        >>> model, tokens = _region_model(regions=True)
        >>> model.keypoint_part_regions, tokens.shape
        ([(2, 4), (4, 5)], torch.Size([2, 2, 6, 5, 16]))
    """
    torch.manual_seed(4)
    tokens = torch.randn(2, 2, NUM_QUERIES, NUM_KEYPOINTS, HIDDEN, requires_grad=True)
    values: list[Any] = [
        torch.randn(2, 2, NUM_QUERIES, HIDDEN),
        torch.rand(2, 2, NUM_QUERIES, 4) * 0.5 + 0.25,
        torch.zeros(2, NUM_QUERIES, HIDDEN),
        torch.zeros(2, NUM_QUERIES, 4),
        tokens,
        torch.zeros(2, NUM_QUERIES, NUM_KEYPOINTS, 8),
        torch.zeros(2, NUM_QUERIES, NUM_KEYPOINTS, HIDDEN),
    ]
    if regions:
        values.append(_region_frames())
    if units:
        torch.manual_seed(6)
        values.append([torch.randn(2, 2, 1, 2, HIDDEN), None])
    values.append(None)
    transformer = MagicMock()
    transformer.d_model = HIDDEN
    transformer.return_value = tuple(values)
    torch.manual_seed(3)
    features = [NestedTensor(torch.zeros(2, HIDDEN, 4, 4), torch.zeros(2, 4, 4, dtype=torch.bool))]
    backbone = MagicMock()
    backbone.return_value = (features, [torch.zeros(2, HIDDEN, 4, 4)], None)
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
        keypoint_part_regions=PART_REGIONS if regions else None,
        keypoint_part_anchor_units=units,
        keypoint_part_anchor_noise=0.0,
    ).eval()
    assert model.keypoint_embed is not None
    torch.manual_seed(9)
    for layer in model.keypoint_embed.layers:
        nn.init.normal_(layer.weight)
        nn.init.normal_(layer.bias)
    if trained:
        assert model.part_region_embed is not None
        for layer in model.part_region_embed.layers:
            nn.init.normal_(layer.weight)
            nn.init.normal_(layer.bias)
    return model, tokens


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


SAMPLES = torch.ones(2, 3, 8, 8)
PART_KEYPOINTS = [2, 3, 4]
OTHER_KEYPOINTS = [0, 1]


def _region_pair(trained: bool) -> tuple[dict[str, Any], dict[str, Any], LWDETR, torch.Tensor]:
    """``(output without regions, output with regions, model with regions, its keypoint tokens)`` in eval mode,
    on the same decoder states and the same keypoint head.

    Examples:
        >>> plain, routed, _, _ = _region_pair(trained=False)
        >>> plain["pred_keypoints"].shape == routed["pred_keypoints"].shape
        True
    """
    plain_model, _ = _region_model(regions=False)
    model, tokens = _region_model(regions=True, trained=trained)
    with torch.no_grad():
        return plain_model(SAMPLES), model(SAMPLES), model, tokens


class TestModelPartRegions:
    """In-box output: after the first layer a part keypoint is decoded inside the box its token read."""

    def test_region_head_starts_at_zero(self) -> None:
        """The region head is a copy of the keypoint head's shape whose last layer is zero."""
        model, _ = _region_model(regions=True)
        assert model.part_region_embed is not None
        last = model.part_region_embed.layers[-1]
        assert not bool(last.weight.any()) and not bool(last.bias.any())

    def test_reset_copies_the_keypoint_head_and_zeroes_the_last_layer(self) -> None:
        """After loading weights without part regions the region head reads the tokens through the keypoint head's
        hidden layers and outputs zero."""
        model, _ = _region_model(regions=True, trained=True)
        assert model.part_region_embed is not None and model.keypoint_embed is not None
        model.reset_part_region()
        for region_layer, keypoint_layer in zip(model.part_region_embed.layers[:-1], model.keypoint_embed.layers[:-1]):
            assert torch.equal(region_layer.weight, keypoint_layer.weight)
            assert torch.equal(region_layer.bias, keypoint_layer.bias)
        last = model.part_region_embed.layers[-1]
        assert not bool(last.weight.any()) and not bool(last.bias.any())
        assert bool(model.keypoint_embed.layers[-1].weight.any())

    @pytest.mark.parametrize("trained", [False, True])
    def test_first_layer_is_the_keypoint_heads(self, trained: bool) -> None:
        """The first layer has no part box: every keypoint is the keypoint head's person-relative output."""
        plain, routed, _, _ = _region_pair(trained)
        assert torch.equal(routed["aux_outputs"][0]["pred_keypoints"], plain["aux_outputs"][0]["pred_keypoints"])

    @pytest.mark.parametrize("trained", [False, True])
    def test_keypoints_outside_the_parts_are_the_keypoint_heads(self, trained: bool) -> None:
        """Body keypoints, boxes and channel 7 of every keypoint do not change."""
        plain, routed, _, _ = _region_pair(trained)
        other = routed["pred_keypoints"][:, :, OTHER_KEYPOINTS]
        assert torch.equal(other, plain["pred_keypoints"][:, :, OTHER_KEYPOINTS])
        assert torch.equal(routed["pred_keypoints"][..., 7], plain["pred_keypoints"][..., 7])
        assert torch.equal(routed["pred_boxes"], plain["pred_boxes"])

    def test_untrained_part_keypoints_are_the_keypoint_heads(self) -> None:
        """Region head at zero: every output equals the model without regions (the start is the loaded model)."""
        plain, routed, _, _ = _region_pair(trained=False)
        torch.testing.assert_close(routed["pred_keypoints"], plain["pred_keypoints"])

    def test_trained_part_keypoints_are_corrected_in_part_box_units(self) -> None:
        """x, y = keypoint head's keypoint + region head output * part box size; channels 2-6 = keypoint head +
        region head."""
        plain, routed, model, tokens = _region_pair(trained=True)
        assert model.part_region_embed is not None
        with torch.no_grad():
            region = model.part_region_embed(tokens[-1])  # [B, N, K, 8]
        person = model.transformer.return_value[1][-1][:, :, None]
        frames = _region_frames()[-1]
        sizes = frames[..., 2:] * person[..., 2:]
        expected_xy = plain["pred_keypoints"][..., :2] + region[..., :2] * sizes
        torch.testing.assert_close(
            routed["pred_keypoints"][:, :, PART_KEYPOINTS, :2], expected_xy[:, :, PART_KEYPOINTS], atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            routed["pred_keypoints"][:, :, PART_KEYPOINTS, 2:7],
            plain["pred_keypoints"][:, :, PART_KEYPOINTS, 2:7] + region[:, :, PART_KEYPOINTS, 2:7],
            atol=1e-5,
            rtol=1e-4,
        )
        assert bool(region.abs().sum() > 0)

    def test_matcher_gets_the_keypoint_heads_keypoints(self) -> None:
        """``pred_keypoints_match`` holds the keypoint head's person-relative keypoints of every layer."""
        plain, routed, _, _ = _region_pair(trained=True)
        assert torch.equal(routed["pred_keypoints_match"], plain["pred_keypoints"])
        assert torch.equal(
            routed["aux_outputs"][0]["pred_keypoints_match"], plain["aux_outputs"][0]["pred_keypoints"]
        )
        assert not routed["pred_keypoints_match"].requires_grad

    def test_no_score_keypoints(self) -> None:
        """The person score is computed from the output itself (channel 7 is the keypoint head's)."""
        _, routed, _, _ = _region_pair(trained=True)
        assert "pred_keypoints_score" not in routed

    def test_base_keypoints_keep_the_keypoint_head_trained(self) -> None:
        """Training: ``pred_keypoints_base`` equals the keypoint head's keypoints; its gradient reaches the part
        keypoints' tokens of the layers after the first only (everything else is trained through the output)."""
        plain_model, _ = _region_model(regions=False)
        model, tokens = _region_model(regions=True, trained=True)
        with torch.no_grad():
            plain = plain_model(SAMPLES)
        out = model.train()(SAMPLES)
        torch.testing.assert_close(out["pred_keypoints_base"], plain["pred_keypoints"])
        torch.testing.assert_close(
            out["aux_outputs"][0]["pred_keypoints_base"], plain["aux_outputs"][0]["pred_keypoints"]
        )
        (out["pred_keypoints_base"].sum() + out["aux_outputs"][0]["pred_keypoints_base"].sum()).backward()
        assert tokens.grad is not None
        assert bool(tokens.grad[1][:, :, PART_KEYPOINTS].abs().sum() > 0)
        assert not bool(tokens.grad[1][:, :, OTHER_KEYPOINTS].any())
        assert not bool(tokens.grad[0].any())

    def test_output_trains_the_region_head_not_the_keypoint_head(self) -> None:
        """Channels 0-6 of the last layer's part keypoints depend on the region head, not on the keypoint head."""
        model, _ = _region_model(regions=True, trained=True)
        assert model.part_region_embed is not None and model.keypoint_embed is not None
        out = model.train()(SAMPLES)
        out["pred_keypoints"][:, :, PART_KEYPOINTS, :7].sum().backward()
        assert bool(model.part_region_embed.layers[-1].weight.grad.abs().sum() > 0)
        gradient = model.keypoint_embed.layers[-1].weight.grad
        assert gradient is None or not bool(gradient.any())

    def test_no_base_keypoints_outside_training(self) -> None:
        """Evaluation outputs no ``pred_keypoints_base``."""
        _, routed, _, _ = _region_pair(trained=True)
        assert "pred_keypoints_base" not in routed

    @pytest.mark.parametrize("trained", [False, True])
    def test_export_matches_forward(self, trained: bool) -> None:
        """``forward_export`` decodes the same keypoints as ``forward``: three outputs, no score keypoints."""
        _, routed, model, _ = _region_pair(trained)
        values = model.transformer.return_value
        model.backbone.return_value = ([torch.zeros(2, HIDDEN, 4, 4)], None, [torch.zeros(2, HIDDEN, 4, 4)], None)
        model.transformer.return_value = (
            values[0][-1], values[1][-1], values[2], values[3], values[4][-1], values[5], values[6], values[7][-1],
            None,
        )
        with torch.no_grad():
            exported = model.forward_export(SAMPLES)
        assert len(exported) == 3
        torch.testing.assert_close(exported[2], routed["pred_keypoints"], atol=1e-5, rtol=1e-4)


class TestModelPartRegionUnits:
    """Part units with part regions: decoded inside the unit box, as a person's part keypoints after layer 1."""

    def test_unit_boxes_are_the_targets_part_boxes(self) -> None:
        """The transformer receives the tight boxes of the labelled parts (noise is off in this model)."""
        model, _ = _region_model(regions=True, units=True)
        with torch.no_grad():
            model.train()(SAMPLES, _unit_targets())
        boxes = model.transformer.call_args.kwargs["part_unit_boxes"]
        torch.testing.assert_close(boxes[0][:, 0], torch.tensor([[0.3, 0.25, 0.2, 0.1], [0.75, 0.6, 0.3, 0.2]]))
        assert boxes[1] is None

    def test_no_units_outside_training(self) -> None:
        """Evaluation builds no units."""
        model, _ = _region_model(regions=True, units=True)
        with torch.no_grad():
            out = model(SAMPLES, _unit_targets())
        assert "part_units" not in out

    def test_units_have_no_output_for_the_first_layer(self) -> None:
        """2 decoder layers give one layer of unit predictions, marked as the second decoder layer."""
        model, _ = _region_model(regions=True, units=True)
        with torch.no_grad():
            units = model.train()(SAMPLES, _unit_targets())["part_units"]
        assert units["pred_keypoints"].shape == (1, 2, NUM_KEYPOINTS, 8)
        assert units["first_layer"] == 1

    def test_untrained_units_predict_the_box_centre(self) -> None:
        """The region head starts at zero: every keypoint of the part sits at the centre of the unit box."""
        model, _ = _region_model(regions=True, units=True)
        with torch.no_grad():
            predictions = model.train()(SAMPLES, _unit_targets())["part_units"]["pred_keypoints"]
        centres = torch.tensor([[0.3, 0.25], [0.75, 0.6]])
        torch.testing.assert_close(predictions[:, :, 2:4, :2], centres[None, :, None, :].expand(1, 2, 2, 2))

    def test_trained_units_are_decoded_as_a_persons_part_keypoints(self) -> None:
        """x, y = unit box centre + region head output * unit box size; channels 2-6 = keypoint head + region head;
        channel 7 the keypoint head's."""
        model, _ = _region_model(regions=True, trained=True, units=True)
        unit_tokens = model.transformer.return_value[-2][0]  # [L, B, M, K_part, C]
        assert model.part_region_embed is not None and model.keypoint_embed is not None
        with torch.no_grad():
            predictions = model.train()(SAMPLES, _unit_targets())["part_units"]["pred_keypoints"]
            region = model.part_region_embed(unit_tokens[1:])[:, :, 0]  # [1, B (= unit), 2, 8]
            base = model.keypoint_embed(unit_tokens[1:])[:, :, 0]
        centres = torch.tensor([[0.3, 0.25], [0.75, 0.6]])[None, :, None, :]
        sizes = torch.tensor([[0.2, 0.1], [0.3, 0.2]])[None, :, None, :]
        part = predictions[:, :, 2:4]
        torch.testing.assert_close(part[..., :2], centres + region[..., :2] * sizes, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(part[..., 2:7], base[..., 2:7] + region[..., 2:7], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(part[..., 7], base[..., 7], atol=1e-5, rtol=1e-4)

    def test_template_moves_every_unit_keypoint(self) -> None:
        """``part_unit_template`` (zero at start) is the reference of a unit's keypoints in box-size units, and the
        units' loss trains it."""
        model, _ = _region_model(regions=True, units=True)
        assert model.part_unit_template is not None
        with torch.no_grad():
            model.part_unit_template[2:4] = torch.tensor([[0.25, -0.5], [-0.25, 0.5]])
        predictions = model.train()(SAMPLES, _unit_targets())["part_units"]["pred_keypoints"]
        centres = torch.tensor([[0.3, 0.25], [0.75, 0.6]])[None, :, None, :]
        sizes = torch.tensor([[0.2, 0.1], [0.3, 0.2]])[None, :, None, :]
        expected = centres + model.part_unit_template[2:4][None, None].detach() * sizes
        torch.testing.assert_close(predictions[:, :, 2:4, :2], expected)
        predictions[:, :, 2:4, :2].sum().backward()
        assert model.part_unit_template.grad is not None and bool(model.part_unit_template.grad[2:4].abs().sum() > 0)

    def test_keypoints_outside_the_part_are_zero(self) -> None:
        """A unit predicts its own part only."""
        model, _ = _region_model(regions=True, trained=True, units=True)
        with torch.no_grad():
            predictions = model.train()(SAMPLES, _unit_targets())["part_units"]["pred_keypoints"]
        assert not bool(predictions[:, :, [0, 1, 4]].any())

    def test_units_need_regions_or_anchors(self) -> None:
        """Part units without part regions and without part anchors are refused."""
        with pytest.raises(ValueError, match="keypoint_part_anchor_units"):
            _region_model(regions=False, units=True)


class TestConfig:
    """Option sets the model cannot build are refused when the config is built."""

    def test_regions_are_off_by_default(self) -> None:
        """Existing configs are unchanged."""
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None).keypoint_part_regions == []

    def test_regions_are_accepted(self) -> None:
        """Face and hands of COCO-WholeBody as part regions."""
        config = RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_part_regions=WHOLEBODY_PARTS)
        assert config.keypoint_part_regions == WHOLEBODY_PARTS

    def test_regions_with_a_part_branch_are_refused(self) -> None:
        """Part regions and the part branch are two ways to do the same job."""
        with pytest.raises(ValueError, match="keypoint_part_regions"):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None,
                keypoint_part_regions=WHOLEBODY_PARTS,
                keypoint_part_branch=list(range(23, 133)),
            )


class TestRemapPartRegionMix:
    """A checkpoint trained with fewer part regions loads into a model with more (the feet added)."""

    @staticmethod
    def _checkpoint(mix: list[float], regions: list[list[int]] | None) -> dict[str, Any]:
        """Checkpoint dict with only the region mix and its model config.

        Examples:
            >>> sorted(TestRemapPartRegionMix._checkpoint([0.5], [[2, 4]]))
            ['model', 'model_config']
        """
        config = {} if regions is None else {"keypoint_part_regions": regions}
        return {"model": {"transformer.decoder.part_region_mix": torch.tensor(mix)}, "model_config": config}

    def test_shared_regions_keep_their_value_new_ones_start_at_zero(self) -> None:
        model = SimpleNamespace(transformer=_transformer([[0, 2], [2, 4], [4, 5]]))
        checkpoint = self._checkpoint([0.25, 0.75], [[2, 4], [4, 5]])

        remap_part_region_mix(checkpoint, model)

        assert checkpoint["model"]["transformer.decoder.part_region_mix"].tolist() == [0.0, 0.25, 0.75]

    def test_matching_mix_is_left_unchanged(self) -> None:
        model = SimpleNamespace(transformer=_transformer(PART_REGIONS))
        checkpoint = self._checkpoint([0.25, 0.75], None)

        remap_part_region_mix(checkpoint, model)

        assert checkpoint["model"]["transformer.decoder.part_region_mix"].tolist() == [0.25, 0.75]

    def test_unknown_checkpoint_regions_are_refused(self) -> None:
        model = SimpleNamespace(transformer=_transformer([[0, 2], [2, 4], [4, 5]]))
        checkpoint = self._checkpoint([0.25, 0.75], None)

        with pytest.raises(ValueError, match="cannot map"):
            remap_part_region_mix(checkpoint, model)

