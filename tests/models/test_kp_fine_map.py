# ------------------------------------------------------------------------
# COMET3D: fine feature map of the keypoint stream (stride 8 or 4), trained with the whole model
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``keypoint_fine_stride``: every keypoint token reads the fine map in place of the projector's.

With a part branch (part anchors, part units) the branch reads the same map.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.math import MLP
from rfdetr.models.transformer import Transformer

HIDDEN = 16
NUM_QUERIES = 6
NUM_KEYPOINTS = 5
IMAGE = 48  # px; the projector's map below is 3 x 3 (stride 16)
GRID = 3
KEYPOINT_TOKENS = 4  # index of the keypoint tokens in the transformer's outputs
PART_ANCHORS = [[2, 4], [4, 5]]  # two parts of the part branch


def _transformer(fine_stride: int, **overrides: Any) -> Transformer:
    """Small single-level two-stage GroupPose transformer (2 decoder layers), in eval mode.

    Examples:
        >>> _transformer(4).kp_fine_map.stride
        4
        >>> _transformer(0).kp_fine_map is None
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
        keypoint_fine_stride=fine_stride,
    )
    arguments.update(overrides)
    transformer = Transformer(**arguments)
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(HIDDEN, 2)])
    transformer.enc_out_bbox_embed = nn.ModuleList([nn.Linear(HIDDEN, 4)])
    return transformer.eval()


def _transformer_pair(fine_stride: int) -> tuple[Transformer, Transformer]:
    """``(without, with the keypoint fine map)`` holding the same weights everywhere else.

    Examples:
        >>> plain, fine = _transformer_pair(8)
        >>> plain.kp_fine_map is None, fine.kp_fine_map.stride
        (True, 8)
    """
    torch.manual_seed(0)
    plain = _transformer(0)
    fine = _transformer(fine_stride)
    incompatible = fine.load_state_dict(plain.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys and all(key.startswith("kp_fine_map.") for key in incompatible.missing_keys)
    return plain, fine


def _inputs(padded: bool = False) -> tuple[list[Any], dict[str, torch.Tensor]]:
    """``(transformer arguments, fine-map keyword arguments)``: one 3 x 3 level and 48 px images.

    ``padded`` marks the right third of the second image as padding, in the image mask and the level mask.

    Examples:
        >>> arguments, keywords = _inputs()
        >>> arguments[0][0].shape, keywords["part_image"].shape
        (torch.Size([2, 16, 3, 3]), torch.Size([2, 3, 48, 48]))
        >>> bool(_inputs(padded=True)[1]["part_image_mask"].any())
        True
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


def _perturb_fine_map(transformer: Transformer) -> None:
    """Add noise to every weight of the keypoint fine map (the detail then has weight in the fusion).

    Examples:
        >>> transformer = _transformer(8)
        >>> _perturb_fine_map(transformer)
        >>> bool(transformer.kp_fine_map.fuse.weight[:, HIDDEN:].abs().sum() > 0)
        True
    """
    torch.manual_seed(2)
    assert transformer.kp_fine_map is not None
    with torch.no_grad():
        for parameter in transformer.kp_fine_map.parameters():
            parameter.add_(torch.randn_like(parameter))


class TestTransformerKeypointFineMap:
    """In the transformer: the keypoint tokens read the fine map; the model has no part branch."""

    @pytest.mark.parametrize("stride", [4, 8])
    @pytest.mark.parametrize("padded", [False, True])
    def test_outputs_keep_their_layout(self, stride: int, padded: bool) -> None:
        """Same outputs, same shapes as without a fine map, all finite."""
        plain, fine = _transformer_pair(stride)
        _perturb_fine_map(fine)
        arguments, keywords = _inputs(padded)
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None)
            actual = fine(*arguments, cross_attn_srcs=None, **keywords)
        assert len(actual) == len(expected)
        for want, got in zip(expected, actual):
            if want is None:
                assert got is None
                continue
            assert got.shape == want.shape
            assert bool(torch.isfinite(got).all())
        assert actual[KEYPOINT_TOKENS].shape == (2, 2, NUM_QUERIES, NUM_KEYPOINTS, HIDDEN)

    @pytest.mark.parametrize("stride", [4, 8])
    def test_fine_map_weights_change_the_keypoint_tokens(self, stride: int) -> None:
        """The keypoint tokens read the fine map: changing its weights changes them."""
        _, fine = _transformer_pair(stride)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            _perturb_fine_map(fine)
            after = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after, before)

    def test_start_state_ignores_the_image(self) -> None:
        """Before training the fine map is the projector's map resized: the image has no effect yet."""
        _, fine = _transformer_pair(8)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            keywords["part_image"] = keywords["part_image"] + 1.0
            after = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        torch.testing.assert_close(after, before)

    def test_image_changes_the_keypoint_tokens(self) -> None:
        """Once the detail has weight, the keypoint tokens depend on the image itself."""
        _, fine = _transformer_pair(8)
        _perturb_fine_map(fine)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            keywords["part_image"] = keywords["part_image"] + 1.0
            after = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after, before)

    def test_second_projector_map_is_the_semantic_input(self) -> None:
        """With a second projector (dual_projector_kp_only) the fine map is built from its map, not the decoder's."""
        torch.manual_seed(0)
        fine = _transformer(8, dual_projector_kp_only=True)
        arguments, keywords = _inputs()
        cross = [torch.randn(2, HIDDEN, GRID, GRID)]
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=cross, **keywords)[KEYPOINT_TOKENS]
            after = fine(*arguments, cross_attn_srcs=[cross[0] + 1.0], **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after, before)

    def test_export_mode_gives_the_same_tokens(self) -> None:
        """Export mode (no masks, constant sizes) gives the last layer's keypoint tokens of the eager model."""
        _, fine = _transformer_pair(8)
        _perturb_fine_map(fine)
        arguments, keywords = _inputs()
        with torch.no_grad():
            eager = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS][-1]
            for module in fine.modules():
                if hasattr(module, "export") and hasattr(module, "_export") and not module._export:
                    module.export()
            arguments[1] = None
            exported = fine(*arguments, cross_attn_srcs=None, part_image=keywords["part_image"])[KEYPOINT_TOKENS]
        torch.testing.assert_close(exported, eager, atol=1e-4, rtol=1e-4)

    def test_images_are_required(self) -> None:
        """Without the images the fine map cannot be built: an error, not a silent read of the projector's map."""
        _, fine = _transformer_pair(8)
        with pytest.raises(ValueError, match="part_image"), torch.no_grad():
            fine(*_inputs()[0], cross_attn_srcs=None)

    def test_weights_are_no_part_branch_weights(self) -> None:
        """The fine map's weights are ordinary model weights: no ``part_`` name, so nothing treats them as a branch."""
        names = [name for name in _transformer(8).state_dict() if name.startswith("kp_fine_map.")]
        assert names
        assert not any(LWDETR.is_part_branch_parameter(name) for name in names)

    def test_not_with_a_part_fine_map(self) -> None:
        """One fine map per model: the part branch reads the keypoint fine map."""
        with pytest.raises(ValueError, match="keypoint_part_fine_stride"):
            _transformer(
                8, keypoint_part_branch=True, keypoint_part_anchors=PART_ANCHORS, keypoint_part_fine_stride=8
            )

    def test_keypoint_tokens_read_one_map_with_several_levels(self) -> None:
        """With several feature levels (HGNetV2 P3 / P4 / P5) the keypoint tokens still read the one fine map."""
        layer = _transformer(8, num_feature_levels=2).decoder.layers[0]
        assert layer.cross_attn.n_levels == 2
        assert layer.kp_cross_attn.n_levels == 1

    def test_needs_the_grouppose_decoder(self) -> None:
        """Without the GroupPose keypoint blocks nothing would read the fine map."""
        with pytest.raises(ValueError, match="GroupPose keypoint decoder"):
            _transformer(8, use_grouppose_keypoints=False, num_keypoints_per_class=None)


def _part_transformer(fine_stride: int, part_units: bool = False) -> Transformer:
    """GroupPose transformer with the keypoint fine map and a part branch with part anchors, branch perturbed.

    The decoder gets a random keypoint head (LWDETR injects its own there); the branch starts as a copy of the
    keypoint path and then gets noise, as training would give it.

    Examples:
        >>> transformer = _part_transformer(4)
        >>> transformer.kp_fine_map.stride, transformer.part_fine_map is None, transformer.keypoint_part_branch
        (4, True, True)
    """
    torch.manual_seed(0)
    transformer = _transformer(
        fine_stride,
        keypoint_part_branch=True,
        keypoint_part_anchors=PART_ANCHORS,
        keypoint_part_anchor_units=part_units,
    )
    object.__setattr__(transformer.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
    transformer.sync_part_branch()
    torch.manual_seed(3)
    with torch.no_grad():
        for name, parameter in transformer.named_parameters():
            if LWDETR.is_part_branch_parameter(name):
                parameter.add_(torch.randn_like(parameter))
    return transformer


def _unit_boxes() -> list[torch.Tensor | None]:
    """Part-unit boxes: one unit of part 0 per image, none of part 1.

    Examples:
        >>> _unit_boxes()[0].shape, _unit_boxes()[1]
        (torch.Size([2, 1, 4]), None)
    """
    return [torch.tensor([[[0.3, 0.3, 0.2, 0.2]], [[0.6, 0.5, 0.3, 0.2]]]), None]


class TestKeypointFineMapWithPartBranch:
    """Keypoint fine map + part branch: the original tokens, the branch and the part units all read the fine map."""

    @pytest.mark.parametrize("stride", [4, 8])
    @pytest.mark.parametrize("padded", [False, True])
    def test_outputs_hold_original_and_branch_tokens(self, stride: int, padded: bool) -> None:
        """Per layer ``[K original + K branch]`` keypoint tokens, all finite."""
        transformer = _part_transformer(stride)
        _perturb_fine_map(transformer)
        arguments, keywords = _inputs(padded)
        with torch.no_grad():
            tokens = transformer(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert tokens.shape == (2, 2, NUM_QUERIES, 2 * NUM_KEYPOINTS, HIDDEN)
        assert bool(torch.isfinite(tokens).all())

    def test_branch_reads_the_fine_map(self) -> None:
        """Changing the fine map's weights changes the branch's tokens, not only the original ones."""
        transformer = _part_transformer(8)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = transformer(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            _perturb_fine_map(transformer)
            after = transformer(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after[..., :NUM_KEYPOINTS, :], before[..., :NUM_KEYPOINTS, :])
        assert not torch.allclose(after[..., NUM_KEYPOINTS:, :], before[..., NUM_KEYPOINTS:, :])

    def test_branch_tokens_depend_on_the_image(self) -> None:
        """Once the detail has weight, the branch's tokens depend on the image itself."""
        transformer = _part_transformer(8)
        _perturb_fine_map(transformer)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = transformer(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            keywords["part_image"] = keywords["part_image"] + 1.0
            after = transformer(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after[..., NUM_KEYPOINTS:, :], before[..., NUM_KEYPOINTS:, :])

    def test_part_units_read_the_fine_map(self) -> None:
        """Part units (given part boxes, no person) read the fine map: the image changes their tokens."""
        transformer = _part_transformer(8, part_units=True)
        _perturb_fine_map(transformer)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=_unit_boxes(), **keywords)[-2]
            keywords["part_image"] = keywords["part_image"] + 1.0
            after = transformer(*arguments, cross_attn_srcs=None, part_unit_boxes=_unit_boxes(), **keywords)[-2]
        assert before[1] is None and after[1] is None
        assert before[0].shape == (2, 2, 1, 2, HIDDEN)  # [layers, images, units, keypoints of part 0, C]
        assert not torch.allclose(after[0], before[0])

    def test_export_mode_gives_the_same_tokens(self) -> None:
        """Export mode gives the eager model's last-layer tokens, original and branch."""
        transformer = _part_transformer(8)
        _perturb_fine_map(transformer)
        arguments, keywords = _inputs()
        with torch.no_grad():
            eager = transformer(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS][-1]
            for module in transformer.modules():
                if hasattr(module, "export") and hasattr(module, "_export") and not module._export:
                    module.export()
            arguments[1] = None
            exported = transformer(*arguments, cross_attn_srcs=None, part_image=keywords["part_image"])[
                KEYPOINT_TOKENS
            ]
        torch.testing.assert_close(exported, eager, atol=1e-4, rtol=1e-4)

    def test_images_are_required(self) -> None:
        """Without the images neither the tokens nor the branch can read the fine map: an error."""
        transformer = _part_transformer(8)
        with pytest.raises(ValueError, match="part_image"), torch.no_grad():
            transformer(*_inputs()[0], cross_attn_srcs=None)


WHOLEBODY_PARTS = [[23, 91], [91, 112], [112, 133]]


def _config(**overrides: Any) -> RFDETRKeypointPreviewConfig:
    """Keypoint config with the keypoint fine map and a part branch over the COCO-WholeBody face and hands.

    Examples:
        >>> _config().keypoint_part_branch_freeze
        False
    """
    arguments: dict[str, Any] = dict(
        pretrain_weights=None,
        keypoint_fine_stride=4,
        keypoint_part_branch=list(range(23, 133)),
        keypoint_part_anchors=WHOLEBODY_PARTS,
        keypoint_part_branch_freeze=False,
    )
    arguments.update(overrides)
    return RFDETRKeypointPreviewConfig(**arguments)


class TestConfig:
    """Option sets the model cannot train are refused when the config is built."""

    def test_fine_map_with_whole_model_part_branch_is_accepted(self) -> None:
        """Keypoint fine map + part anchors + whole model training is the supported set."""
        config = _config()
        assert config.keypoint_fine_stride == 4 and not config.keypoint_part_branch_freeze

    def test_frozen_part_branch_is_the_default(self) -> None:
        """Existing part-branch configs keep training the branch alone."""
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None).keypoint_part_branch_freeze

    def test_fine_map_with_frozen_part_branch_is_refused(self) -> None:
        """The keypoint fine map is trained with the whole model."""
        with pytest.raises(ValueError, match="keypoint_part_branch_freeze=False"):
            _config(keypoint_part_branch_freeze=True)

    def test_two_fine_maps_are_refused(self) -> None:
        """One fine map per model."""
        with pytest.raises(ValueError, match="cannot both be set"):
            _config(keypoint_part_fine_stride=8)

    def test_whole_model_training_needs_part_anchors(self) -> None:
        """Without part anchors the original keypoints of the branch would have no loss."""
        with pytest.raises(ValueError, match="needs keypoint_part_anchors"):
            _config(keypoint_part_anchors=[], keypoint_fine_stride=0)
