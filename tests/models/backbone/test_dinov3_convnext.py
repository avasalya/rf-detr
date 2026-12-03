# ------------------------------------------------------------------------
# COMET3D: DINOv3 ConvNeXt backbone for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the DINOv3 ConvNeXt encoder, its per-level projector, LR groups and cross-backbone warm start."""

from __future__ import annotations

import types

import pytest
import torch

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.backbone.dinov3_convnext import DinoV3ConvNeXt, StageProjector, convnext_layer_id
from rfdetr.models.weights import drop_foreign_backbone
from rfdetr.utilities.state_dict import validate_checkpoint_compatibility
from rfdetr.utilities.tensors import NestedTensor


@pytest.fixture(scope="module")
def encoder() -> DinoV3ConvNeXt:
    """Randomly initialised ConvNeXt-Tiny returning stages 1-3 (no hub download).

    Examples:
        >>> encoder()._out_feature_channels  # doctest: +SKIP (pytest fixture, not callable directly)
        [192, 384, 768]
    """
    return DinoV3ConvNeXt(size="tiny", out_stages=[1, 2, 3], load_weights=False).eval()


@pytest.fixture(scope="module")
def backbone() -> Backbone:
    """ConvNeXt-Tiny backbone as detrpose_v2 uses it: main projector P4, pose projector P3/P4/P5.

    Examples:
        >>> backbone().cross_attn_projector is not None  # doctest: +SKIP (pytest fixture, not callable directly)
        True
    """
    return Backbone(
        "dinov3_convnext_tiny",
        load_dinov2_weights=False,
        out_feature_indexes=[1, 2, 3],
        projector_scale=["P4"],
        dual_projector=True,
        cross_attn_projector_scale=["P3", "P4", "P5"],
        layer_norm=True,
    ).eval()


class TestConvnextLayerId:
    """Layer ids follow the official ConvNeXt "layer_wise" mapping (Tiny: num_max_layer 6)."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("stages.0.downsample_layers.0.weight", 0),
            ("stages.0.layers.2.gamma", 1),
            ("stages.1.downsample_layers.1.weight", 2),
            ("stages.1.layers.0.depthwise_conv.weight", 2),
            ("stages.2.downsample_layers.1.weight", 3),
            ("stages.2.layers.0.gamma", 3),
            ("stages.2.layers.8.gamma", 5),
            ("stages.3.downsample_layers.1.weight", 6),
            ("stages.3.layers.2.gamma", 6),
            ("something_else.weight", 7),
        ],
    )
    def test_layer_id(self, name: str, expected: int) -> None:
        """Each parameter name maps to its official layer id."""
        assert convnext_layer_id(name, num_max_layer=6) == expected


class TestDinoV3ConvNeXt:
    """The encoder returns the requested stages at strides 8 / 16 / 32."""

    def test_output_shapes(self, encoder: DinoV3ConvNeXt) -> None:
        """64x64 input gives 8x8, 4x4 and 2x2 maps with Tiny's 192 / 384 / 768 channels."""
        with torch.no_grad():
            feats = encoder(torch.randn(2, 3, 64, 64))
        assert [tuple(f.shape) for f in feats] == [(2, 192, 8, 8), (2, 384, 4, 4), (2, 768, 2, 2)]

    def test_tiny_num_max_layer(self, encoder: DinoV3ConvNeXt) -> None:
        """Tiny (stage-2 depth 9) gets num_max_layer 6, as in the official Tiny detection config."""
        assert encoder.num_max_layer == 6

    def test_unused_last_stage_is_dropped(self) -> None:
        """Without P5, stage 3 is never run, so it is not kept (no unused parameters under DDP)."""
        model = DinoV3ConvNeXt(size="tiny", out_stages=[1, 2], load_weights=False)
        assert len(model.stages) == 3

    def test_rejects_input_not_divisible_by_32(self, encoder: DinoV3ConvNeXt) -> None:
        """A side that is not a multiple of 32 raises instead of silently flooring the stride-32 map."""
        with pytest.raises(ValueError, match="divisible by 32"):
            encoder(torch.randn(1, 3, 48, 64))


class TestStageProjector:
    """Each level is projected from the stage with the same stride."""

    def test_levels_keep_stage_resolution(self) -> None:
        """P3/P4/P5 come out at the stride-8/16/32 resolutions with the decoder width."""
        projector = StageProjector([192, 384, 768], [1, 2, 3], ["P3", "P4", "P5"], 256, layer_norm=True).eval()
        feats = [torch.randn(1, 192, 8, 8), torch.randn(1, 384, 4, 4), torch.randn(1, 768, 2, 2)]
        with torch.no_grad():
            out = projector(feats)
        assert [tuple(f.shape) for f in out] == [(1, 256, 8, 8), (1, 256, 4, 4), (1, 256, 2, 2)]

    def test_missing_stage_raises(self) -> None:
        """Asking for P5 without stage 3 in the encoder outputs fails at build time."""
        with pytest.raises(ValueError, match="stage 3"):
            StageProjector([192, 384], [1, 2], ["P5"], 256)


class TestBackboneConvNeXt:
    """``Backbone`` builds the ConvNeXt path from the encoder name."""

    def test_forward_levels(self, backbone: Backbone) -> None:
        """Main projector gives one stride-16 map; the pose projector gives strides 8 / 16 / 32."""
        x = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out, cross = backbone(NestedTensor(x, torch.zeros(1, 128, 128, dtype=torch.bool)))
        assert [tuple(f.tensors.shape) for f in out] == [(1, 256, 8, 8)]
        assert cross is not None
        assert [tuple(f.tensors.shape) for f in cross] == [(1, 256, 16, 16), (1, 256, 8, 8), (1, 256, 4, 4)]

    def test_missing_out_stage_raises(self) -> None:
        """out_feature_indexes without the stage a level needs is rejected."""
        with pytest.raises(AssertionError, match="lack ConvNeXt stages"):
            Backbone("dinov3_convnext_tiny", load_dinov2_weights=False, out_feature_indexes=[2], projector_scale=["P3"])

    def test_param_groups_cover_encoder(self, backbone: Backbone) -> None:
        """Every trainable encoder parameter gets its own LR / weight-decay entry."""
        args = types.SimpleNamespace(lr_encoder=1e-4, lr_vit_layer_decay=0.7, lr_component_decay=1.0, weight_decay=0.05)
        groups = backbone.get_named_param_lr_pairs(args)
        expected = {f"backbone.0.encoder.{n}" for n, p in backbone.encoder.named_parameters() if p.requires_grad}
        assert set(groups) == expected

    def test_layer_decay_lowers_stem_lr(self, backbone: Backbone) -> None:
        """The stem gets lr_encoder * 0.7**7, stage 3 gets lr_encoder * 0.7 (official exponent)."""
        args = types.SimpleNamespace(lr_encoder=1.0, lr_vit_layer_decay=0.7, lr_component_decay=1.0, weight_decay=0.05)
        groups = backbone.get_named_param_lr_pairs(args)
        assert groups["backbone.0.encoder.stages.0.downsample_layers.0.weight"]["lr"] == pytest.approx(0.7**7)
        assert groups["backbone.0.encoder.stages.3.layers.0.pointwise_conv1.weight"]["lr"] == pytest.approx(0.7)

    def test_no_weight_decay_on_1d_params(self, backbone: Backbone) -> None:
        """LayerNorm weights, gamma and biases get no weight decay; conv / linear weights do."""
        args = types.SimpleNamespace(lr_encoder=1.0, lr_vit_layer_decay=0.7, lr_component_decay=1.0, weight_decay=0.05)
        groups = backbone.get_named_param_lr_pairs(args)
        assert groups["backbone.0.encoder.stages.1.downsample_layers.0.weight"]["weight_decay"] == 0.0
        assert groups["backbone.0.encoder.stages.1.layers.0.gamma"]["weight_decay"] == 0.0
        assert groups["backbone.0.encoder.stages.1.layers.0.pointwise_conv1.weight"]["weight_decay"] == 0.05


class TestDropForeignBackbone:
    """Warm start from a DINOv2 checkpoint keeps decoder/heads and drops the whole backbone.0.* subtree."""

    def test_same_family_is_kept(self) -> None:
        """A checkpoint whose encoder keys match the model's is left untouched."""
        ckpt = {"backbone.0.encoder.stages.0.w": 1, "backbone.0.projector.p": 2}
        assert not drop_foreign_backbone(ckpt, {"backbone.0.encoder.stages.0.w": 0})
        assert len(ckpt) == 2

    def test_checkpoint_without_backbone_is_kept(self) -> None:
        """A head-only checkpoint (no encoder keys) is not treated as foreign."""
        ckpt = {"transformer.w": 1}
        assert not drop_foreign_backbone(ckpt, {"backbone.0.encoder.stages.0.w": 0})


class TestConfig:
    """ConvNeXt configs must pad inputs to a multiple of 32."""

    def test_rejects_divisor_not_multiple_of_32(self) -> None:
        """The ViT default (patch 12 x 2 windows = 24) is refused for ConvNeXt."""
        with pytest.raises(ValueError, match="multiple of 32"):
            RFDETRKeypointPreviewConfig(encoder="dinov3_convnext_tiny", pretrain_weights=None)

    def test_accepts_patch_32_single_window(self) -> None:
        """patch_size 32 with one window gives the stride-32 divisor."""
        config = RFDETRKeypointPreviewConfig(
            encoder="dinov3_convnext_tiny", patch_size=32, num_windows=1, resolution=1280, pretrain_weights=None
        )
        assert config.patch_size * config.num_windows == 32

    def test_patch_size_check_can_be_skipped(self) -> None:
        """After a foreign backbone is dropped, a patch-12 checkpoint loads into a patch-32 model."""
        checkpoint = {"model": {}, "args": {"patch_size": 12}}
        model_args = types.SimpleNamespace(patch_size=32, segmentation_head=False)
        validate_checkpoint_compatibility(checkpoint, model_args, check_patch_size=False)
