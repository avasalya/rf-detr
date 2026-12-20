# ------------------------------------------------------------------------
# COMET3D: fine feature map of the part branch (stride 8 or 4), built beside the frozen backbone
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``keypoint_part_fine_stride``: the part branch reads its own finer map, nothing else changes."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.math import MLP
from rfdetr.models.part_fine_map import PartFineMap
from rfdetr.models.transformer import Transformer

HIDDEN = 16
NUM_QUERIES = 6
NUM_KEYPOINTS = 5
PART_ANCHORS = [[2, 4], [4, 5]]
IMAGE = 48  # px; the frozen map below is 4 x 4 (stride 12)


def _transformer(fine_stride: int, part_branch: bool = True, part_units: bool = False) -> Transformer:
    """Small single-level two-stage GroupPose transformer (2 decoder layers), in eval mode.

    Examples:
        >>> _transformer(8).part_fine_map.stride
        8
        >>> _transformer(0).part_fine_map is None
        True
        >>> _transformer(0, part_branch=False).keypoint_part_branch
        False
    """
    transformer = Transformer(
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
        keypoint_part_branch=part_branch,
        keypoint_part_anchors=PART_ANCHORS if part_branch else None,
        keypoint_part_anchor_units=part_units,
        keypoint_part_fine_stride=fine_stride,
    )
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(HIDDEN, 2)])
    transformer.enc_out_bbox_embed = nn.ModuleList([nn.Linear(HIDDEN, 4)])
    return transformer.eval()


def _transformer_pair(fine_stride: int, part_units: bool = False) -> tuple[Transformer, Transformer]:
    """``(original, with part branch and fine map)`` holding the same original weights.

    Examples:
        >>> plain, fine = _transformer_pair(8)
        >>> plain.keypoint_part_branch, fine.part_fine_map.stride
        (False, 8)
    """
    torch.manual_seed(0)
    plain = _transformer(0, part_branch=False)
    # The write-back scale starts at 1e-6; raise it so a leak of the branch into the person query would show.
    for layer in plain.decoder.layers:
        nn.init.constant_(layer.instance_kp_layer_scale, 0.5)
    fine = _transformer(fine_stride, part_units=part_units)
    object.__setattr__(fine.decoder, "_keypoint_head", MLP(HIDDEN, HIDDEN, 8, 3))
    incompatible = fine.load_state_dict(plain.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys and all("part_" in key for key in incompatible.missing_keys)
    fine.sync_part_branch()
    return plain, fine


def _inputs(padded: bool = False) -> tuple[list[Any], dict[str, torch.Tensor]]:
    """``(transformer arguments, fine-map keyword arguments)``: one 4 x 4 level and 48 px images.

    ``padded`` marks the right third of the second image as padding, in the image mask and the level mask.

    Examples:
        >>> arguments, keywords = _inputs()
        >>> arguments[0][0].shape, keywords["part_image"].shape
        (torch.Size([2, 16, 4, 4]), torch.Size([2, 3, 48, 48]))
        >>> bool(_inputs(padded=True)[1]["part_image_mask"].any())
        True
    """
    torch.manual_seed(1)
    srcs = [torch.randn(2, HIDDEN, 4, 4)]
    pos = [torch.randn(2, HIDDEN, 4, 4)]
    image_mask = torch.zeros(2, IMAGE, IMAGE, dtype=torch.bool)
    if padded:
        image_mask[1, :, 2 * IMAGE // 3 :] = True
    masks = [F.interpolate(image_mask[None].float(), size=(4, 4)).to(torch.bool)[0]]
    arguments = [srcs, masks, pos, torch.rand(NUM_QUERIES, 4), torch.randn(NUM_QUERIES, HIDDEN)]
    return arguments, {"part_image": torch.randn(2, 3, IMAGE, IMAGE), "part_image_mask": image_mask}


def _perturb(module: nn.Module, fine_only: bool = False) -> None:
    """Add noise to every part-branch parameter of ``module`` (``fine_only``: to the fine map's only).

    Examples:
        >>> layer = nn.Linear(2, 2)
        >>> _perturb(layer)  # no part-branch parameter: unchanged
    """
    torch.manual_seed(2)
    chosen = LWDETR.is_part_fine_parameter if fine_only else LWDETR.is_part_branch_parameter
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if chosen(name):
                parameter.add_(torch.randn_like(parameter))


class TestPartFineMap:
    """The module: detail convolutions on the image, fused with the frozen map resized."""

    @pytest.mark.parametrize(("stride", "image_hw", "expected"), [(8, (48, 48), (6, 6)), (4, (48, 48), (12, 12)),
                                                                  (8, (52, 44), (7, 6)), (4, (50, 46), (13, 12))])
    def test_output_size(self, stride: int, image_hw: tuple[int, int], expected: tuple[int, int]) -> None:
        """The map has the image size divided by the stride (rounded up at every halving)."""
        module = PartFineMap(HIDDEN, stride, inplanes=4).eval()
        with torch.no_grad():
            fine = module(torch.randn(1, 3, *image_hw), torch.randn(1, HIDDEN, 4, 4))
        assert tuple(fine.shape) == (1, HIDDEN, *expected)
        assert module.output_size(image_hw) == expected

    @pytest.mark.parametrize("stride", [4, 8])
    def test_start_state_is_the_frozen_map_resized(self, stride: int) -> None:
        """Before training the output is the bilinear resize of the frozen map: the detail has zero weight."""
        torch.manual_seed(0)
        module = PartFineMap(HIDDEN, stride, inplanes=4).eval()
        semantic = torch.randn(2, HIDDEN, 4, 4)
        with torch.no_grad():
            fine = module(torch.randn(2, 3, IMAGE, IMAGE), semantic)
        expected = F.interpolate(semantic, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        torch.testing.assert_close(fine, expected)

    def test_detail_is_trained_through_the_fusion(self) -> None:
        """A loss on the output reaches the fusion's detail weights (zero at the start), and from there the stem."""
        torch.manual_seed(0)
        module = PartFineMap(HIDDEN, 8, inplanes=4).eval()
        image = torch.randn(2, 3, IMAGE, IMAGE)
        module(image, torch.randn(2, HIDDEN, 4, 4)).square().sum().backward()
        assert module.fuse.weight.grad is not None
        assert bool(module.fuse.weight.grad[:, HIDDEN:].abs().sum() > 0)
        with torch.no_grad():
            module.fuse.weight.add_(torch.randn_like(module.fuse.weight))
        module.zero_grad()
        module(image, torch.randn(2, HIDDEN, 4, 4)).square().sum().backward()
        stem_grad = module.stem[0].weight.grad
        assert stem_grad is not None and bool(stem_grad.abs().sum() > 0)

    def test_export_mode_gives_the_same_map(self) -> None:
        """``export()`` (constant resize size) does not change the values."""
        torch.manual_seed(0)
        module = PartFineMap(HIDDEN, 8, inplanes=4).eval()
        with torch.no_grad():
            module.fuse.weight.add_(torch.randn_like(module.fuse.weight))
            image, semantic = torch.randn(1, 3, IMAGE, IMAGE), torch.randn(1, HIDDEN, 4, 4)
            eager = module(image, semantic)
            module.export()
            exported = module(image, semantic)
        assert torch.equal(exported, eager)

    def test_bad_stride_rejected(self) -> None:
        """Only stride 8 and stride 4 are defined."""
        with pytest.raises(ValueError, match="stride"):
            PartFineMap(HIDDEN, 12)

    def test_weights_are_part_branch_weights(self) -> None:
        """Every weight and buffer has a ``part_fine_*`` name: trained with the branch, optional in a checkpoint."""
        transformer = _transformer(8)
        names = [name for name in transformer.state_dict() if "part_fine_map" in name]
        assert names
        assert all(LWDETR.is_part_fine_parameter(name) and LWDETR.is_part_branch_parameter(name) for name in names)
        assert not any(LWDETR.is_part_anchor_parameter(name) or LWDETR.is_part_unit_parameter(name) for name in names)


def _guided(gate: float = 0.0) -> PartFineMap:
    """Stride-4 fine map with the guided upsampling, in eval mode, its gate set to ``gate``.

    Examples:
        >>> _guided().guide_gate.abs().sum().item()
        0.0
    """
    torch.manual_seed(0)
    module = PartFineMap(HIDDEN, 4, inplanes=4, guided=True).eval()
    with torch.no_grad():
        module.guide_gate.fill_(gate)
    return module


class TestGuidedFineMap:
    """``guided=True``: the frozen map is upsampled by a trainable guided filter whose guide is the detail map."""

    def test_start_state_is_the_frozen_map_resized(self) -> None:
        """The gate starts at zero: the output is the plain fine map's."""
        module = _guided()
        semantic = torch.randn(2, HIDDEN, 4, 4)
        with torch.no_grad():
            fine = module(torch.randn(2, 3, IMAGE, IMAGE), semantic)
        expected = F.interpolate(semantic, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        torch.testing.assert_close(fine, expected)

    def test_gate_is_trained_from_the_start(self) -> None:
        """A loss reaches the gate while it is zero."""
        module = _guided()
        module(torch.randn(2, 3, IMAGE, IMAGE), torch.randn(2, HIDDEN, 4, 4)).square().sum().backward()
        assert module.guide_gate.grad is not None and bool(module.guide_gate.grad.abs().sum() > 0)

    def test_zero_slope_gives_the_window_mean_resized(self) -> None:
        """With A = 0 the filter's output is b = the 3 x 3 window mean of the frozen map, resized."""
        module = _guided(gate=1.0)
        with torch.no_grad():
            module.guide_a[-1].weight.zero_()
            semantic = torch.randn(2, HIDDEN, 4, 4)
            fine = module(torch.randn(2, 3, IMAGE, IMAGE), semantic)
        mean = F.avg_pool2d(semantic, 3, stride=1, padding=1, count_include_pad=False)
        expected = F.interpolate(mean, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        torch.testing.assert_close(fine, expected)

    def test_open_gate_trains_the_guide_and_the_slope(self) -> None:
        """Once the gate is open the image reaches the output through the guide, and both are trained."""
        module = _guided(gate=1.0)
        image, semantic = torch.randn(2, 3, IMAGE, IMAGE), torch.randn(2, HIDDEN, 4, 4)
        with torch.no_grad():
            other = module(torch.randn(2, 3, IMAGE, IMAGE), semantic)
        fine = module(image, semantic)
        assert not torch.allclose(fine, other)
        fine.square().sum().backward()
        for weight in (module.guide.weight, module.guide_a[0].weight, module.stem[0].weight):
            assert weight.grad is not None and bool(weight.grad.abs().sum() > 0)

    def test_export_mode_gives_the_same_map(self) -> None:
        """``export()`` does not change the values."""
        module = _guided(gate=1.0)
        with torch.no_grad():
            image, semantic = torch.randn(1, 3, IMAGE, IMAGE), torch.randn(1, HIDDEN, 4, 4)
            eager = module(image, semantic)
            module.export()
            exported = module(image, semantic)
        assert torch.equal(exported, eager)

    def test_off_by_default(self) -> None:
        """Without ``guided`` the module has no guided-filter weights."""
        module = PartFineMap(HIDDEN, 4, inplanes=4)
        assert module.guide is None and module.guide_gate is None

    def test_config_needs_the_fine_map(self) -> None:
        """``keypoint_fine_guided`` without ``keypoint_fine_stride`` is rejected."""
        with pytest.raises(ValueError, match="keypoint_fine_guided needs"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_fine_guided=True)


class TestTransformerPartFineMap:
    """In the transformer: the branch reads the fine map; every output of the original model is unchanged."""

    @pytest.mark.parametrize("stride", [4, 8])
    @pytest.mark.parametrize("padded", [False, True])
    def test_original_outputs_identical(self, stride: int, padded: bool) -> None:
        """With changed branch and fine-map weights every original output equals the model without a branch."""
        plain, fine = _transformer_pair(stride)
        _perturb(fine)
        arguments, keywords = _inputs(padded)
        with torch.no_grad():
            expected = plain(*arguments, cross_attn_srcs=None)
            actual = fine(*arguments, cross_attn_srcs=None, **keywords)
        assert len(actual) == len(expected)
        for index, (want, got) in enumerate(zip(expected, actual)):
            if want is None:
                assert got is None
                continue
            if index == 4:  # keypoint hidden states: [K original + K branch] per layer
                assert got.shape[3] == 2 * NUM_KEYPOINTS
                got = got[:, :, :, :NUM_KEYPOINTS]
            assert torch.equal(got, want), f"transformer output {index} changed"

    @pytest.mark.parametrize("stride", [4, 8])
    def test_fine_map_weights_change_the_branch_tokens_only(self, stride: int) -> None:
        """Changing the fine map changes the branch tokens (it is what they read) and nothing else."""
        _, fine = _transformer_pair(stride)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, **keywords)[4]
            _perturb(fine, fine_only=True)
            after = fine(*arguments, cross_attn_srcs=None, **keywords)[4]
        assert torch.equal(after[:, :, :, :NUM_KEYPOINTS], before[:, :, :, :NUM_KEYPOINTS])
        assert not torch.allclose(after[:, :, :, NUM_KEYPOINTS:], before[:, :, :, NUM_KEYPOINTS:])

    def test_image_changes_the_branch_tokens_only(self) -> None:
        """Once the detail has weight, the branch tokens depend on the image itself; the original ones do not."""
        _, fine = _transformer_pair(8)
        _perturb(fine, fine_only=True)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, **keywords)[4]
            keywords["part_image"] = keywords["part_image"] + 1.0
            after = fine(*arguments, cross_attn_srcs=None, **keywords)[4]
        assert torch.equal(after[:, :, :, :NUM_KEYPOINTS], before[:, :, :, :NUM_KEYPOINTS])
        assert not torch.allclose(after[:, :, :, NUM_KEYPOINTS:], before[:, :, :, NUM_KEYPOINTS:])

    def test_part_units_read_the_fine_map(self) -> None:
        """Part units run on the fine map too: their tokens change with the fine map's weights."""
        _, fine = _transformer_pair(8, part_units=True)
        arguments, keywords = _inputs()
        boxes = [torch.tensor([[[0.4, 0.4, 0.2, 0.2], [0.6, 0.5, 0.3, 0.2]]]).expand(2, 2, 4).clone(), None]
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, part_unit_boxes=boxes, **keywords)[-2]
            _perturb(fine, fine_only=True)
            after = fine(*arguments, cross_attn_srcs=None, part_unit_boxes=boxes, **keywords)[-2]
        assert before[1] is None and after[1] is None
        assert before[0].shape == (2, 2, 2, 2, HIDDEN)  # [layers, batch, units, keypoints of the part, C]
        assert not torch.allclose(after[0], before[0])

    def test_images_are_required(self) -> None:
        """Without the images the fine map cannot be built: an error, not a silent read of the frozen map."""
        _, fine = _transformer_pair(8)
        with pytest.raises(ValueError, match="part_image"), torch.no_grad():
            fine(*_inputs()[0], cross_attn_srcs=None)

    def test_fine_map_needs_anchors(self) -> None:
        """The fine map is defined on top of part anchors only."""
        with pytest.raises(ValueError, match="keypoint_part_fine_stride"):
            _transformer(8, part_branch=False)

    def test_fine_map_needs_one_level(self) -> None:
        """The fine map replaces a single feature level."""
        with pytest.raises(ValueError, match="single feature level"):
            Transformer(
                d_model=HIDDEN,
                num_queries=NUM_QUERIES,
                num_feature_levels=2,
                lite_refpoint_refine=True,
                two_stage=True,
                bbox_reparam=True,
                use_grouppose_keypoints=True,
                num_keypoints_per_class=[NUM_KEYPOINTS],
                keypoint_part_branch=True,
                keypoint_part_anchors=PART_ANCHORS,
                keypoint_part_fine_stride=8,
            )
