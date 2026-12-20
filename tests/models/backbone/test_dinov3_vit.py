# ------------------------------------------------------------------------
# COMET3D: DINOv3 ViT backbone for RF-DETR
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the DINOv3 ViT encoder (small, small_plus, base), its LR groups and the warm start from DINOv2."""

from __future__ import annotations

import types

import pytest
import torch

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.backbone.dinov3_vit import ARCH, HF_MODEL_IDS, DinoV3ViT
from rfdetr.models.weights import drop_foreign_backbone
from rfdetr.utilities.tensors import NestedTensor

ENCODER_PREFIX = "backbone.0.encoder.encoder."


@pytest.fixture(scope="module")
def backbone() -> Backbone:
    """Randomly initialised ViT-S+ backbone as the GroupPose model uses it: P4 for boxes, P4 for keypoints.

    Examples:
        >>> backbone().cross_attn_projector is not None  # doctest: +SKIP (pytest fixture, not callable directly)
        True
    """
    return Backbone(
        "dinov3_vit_small_plus",
        load_dinov2_weights=False,
        out_feature_indexes=[3, 6, 9, 12],
        projector_scale=["P4"],
        dual_projector=True,
        layer_norm=True,
        patch_size=16,
        num_windows=1,
    ).eval()


def _lr_args() -> types.SimpleNamespace:
    """Optimizer arguments ``Backbone.get_named_param_lr_pairs`` reads.

    Examples:
        >>> _lr_args().lr_vit_layer_decay
        0.8
    """
    return types.SimpleNamespace(
        lr_encoder=1.0,
        lr_vit_layer_decay=0.8,
        lr_component_decay=1.0,
        weight_decay=0.05,
        out_feature_indexes=[3, 6, 9, 12],
    )


class TestSizes:
    """Every size has a Hugging Face checkpoint and an architecture."""

    def test_sizes(self) -> None:
        """small, small_plus and base are defined on both sides."""
        assert sorted(ARCH) == sorted(HF_MODEL_IDS) == ["base", "small", "small_plus"]

    def test_small_plus_has_the_gated_mlp(self) -> None:
        """ViT-S+ is ViT-S with a gated MLP: a third projection in every block's MLP."""
        plus = DinoV3ViT(size="small_plus", out_feature_indexes=[1], load_weights=False)
        small = DinoV3ViT(size="small", out_feature_indexes=[1], load_weights=False)
        assert hasattr(plus.encoder.model.layer[0].mlp, "gate_proj")
        assert not hasattr(small.encoder.model.layer[0].mlp, "gate_proj")

    def test_unknown_size_rejected(self) -> None:
        """A size without an architecture is an error."""
        with pytest.raises(ValueError, match="Unknown DINOv3 ViT size"):
            DinoV3ViT(size="tiny", load_weights=False)


class TestDinoV3ViT:
    """The encoder returns stride-16 maps after the requested blocks."""

    def test_output_shapes(self) -> None:
        """A 64 x 96 input gives 4 x 6 maps with ViT-S+'s 384 channels, one per requested block."""
        encoder = DinoV3ViT(size="small_plus", out_feature_indexes=[1, 2], load_weights=False).eval()
        with torch.no_grad():
            outs = encoder(torch.randn(2, 3, 64, 96))
        assert [tuple(out.shape) for out in outs] == [(2, 384, 4, 6), (2, 384, 4, 6)]
        assert encoder._out_feature_channels == [384, 384]

    def test_blocks_after_the_last_map_are_dropped(self) -> None:
        """Blocks that no returned map needs are removed (no unused parameters under DDP)."""
        encoder = DinoV3ViT(size="small", out_feature_indexes=[1, 2], load_weights=False)
        assert len(encoder.encoder.model.layer) == 2

    def test_mask_token_is_frozen(self) -> None:
        """The pretraining mask token never receives a gradient, so it is not trainable."""
        encoder = DinoV3ViT(size="small", out_feature_indexes=[1], load_weights=False)
        assert not encoder.encoder.embeddings.mask_token.requires_grad

    def test_last_map_equals_the_hugging_face_backbone(self) -> None:
        """With every block global, the last map is what ``DINOv3ViTBackbone`` itself returns."""
        torch.manual_seed(0)
        encoder = DinoV3ViT(size="small", out_feature_indexes=[12], load_weights=False).eval()
        image = torch.randn(1, 3, 64, 96)
        with torch.no_grad():
            ours = encoder(image)[-1]
            reference = encoder.encoder(image).feature_maps[-1]
        torch.testing.assert_close(ours, reference, atol=1e-5, rtol=1e-5)

    def test_windowed_blocks_keep_the_map_layout(self) -> None:
        """With 2 x 2 windows the maps keep their shape and stay finite."""
        encoder = DinoV3ViT(size="small", out_feature_indexes=[2, 4], load_weights=False, num_windows=2).eval()
        with torch.no_grad():
            outs = encoder(torch.randn(1, 3, 64, 96))
        assert [tuple(out.shape) for out in outs] == [(1, 384, 4, 6), (1, 384, 4, 6)]
        assert all(bool(torch.isfinite(out).all()) for out in outs)

    def test_export_keeps_the_values(self) -> None:
        """``export()`` (rotary angles precomputed for the export shape) does not change the maps."""
        torch.manual_seed(0)
        encoder = DinoV3ViT(size="small", out_feature_indexes=[2], load_weights=False, shape=(64, 96)).eval()
        image = torch.randn(1, 3, 64, 96)
        with torch.no_grad():
            eager = encoder(image)[-1]
            encoder.export()
            exported = encoder(image)[-1]
        torch.testing.assert_close(exported, eager, atol=1e-6, rtol=1e-6)

    def test_rejects_input_not_divisible_by_16(self) -> None:
        """Input sides must be multiples of the patch size."""
        encoder = DinoV3ViT(size="small", out_feature_indexes=[1], load_weights=False).eval()
        with pytest.raises(ValueError, match="divisible by 16"), torch.no_grad():
            encoder(torch.randn(1, 3, 72, 64))

    def test_rejects_other_patch_sizes(self) -> None:
        """The released models have patch size 16 only."""
        with pytest.raises(ValueError, match="patch size 16"):
            DinoV3ViT(size="small", load_weights=False, patch_size=12)


class TestBackboneDinoV3ViT:
    """``Backbone`` builds the DINOv3 ViT path from the encoder name."""

    def test_forward_levels(self, backbone: Backbone) -> None:
        """Both projectors give one stride-16 map of the decoder width."""
        image = torch.randn(1, 3, 64, 96)
        with torch.no_grad():
            out, cross = backbone(NestedTensor(image, torch.zeros(1, 64, 96, dtype=torch.bool)))
        assert [tuple(feature.tensors.shape) for feature in out] == [(1, 256, 4, 6)]
        assert cross is not None
        assert [tuple(feature.tensors.shape) for feature in cross] == [(1, 256, 4, 6)]

    def test_param_groups_cover_encoder(self, backbone: Backbone) -> None:
        """Every trainable encoder parameter gets its own LR / weight-decay entry; the mask token gets none."""
        groups = backbone.get_named_param_lr_pairs(_lr_args())
        expected = {f"backbone.0.encoder.{n}" for n, p in backbone.encoder.named_parameters() if p.requires_grad}
        assert set(groups) == expected
        assert ENCODER_PREFIX + "embeddings.mask_token" not in groups

    def test_layer_decay_lowers_early_blocks(self, backbone: Backbone) -> None:
        """LR falls by the decay per block towards the input: last block 0.8^2, patch embedding 0.8^14, norm 1."""
        groups = backbone.get_named_param_lr_pairs(_lr_args())
        assert groups[ENCODER_PREFIX + "norm.weight"]["lr"] == pytest.approx(1.0)
        assert groups[ENCODER_PREFIX + "model.layer.11.mlp.up_proj.weight"]["lr"] == pytest.approx(0.8**2)
        assert groups[ENCODER_PREFIX + "model.layer.0.mlp.up_proj.weight"]["lr"] == pytest.approx(0.8**13)
        assert groups[ENCODER_PREFIX + "embeddings.patch_embeddings.weight"]["lr"] == pytest.approx(0.8**14)

    def test_weight_decay_rules(self, backbone: Backbone) -> None:
        """Layer scale, norms, biases and the embeddings get no weight decay; linear weights do."""
        groups = backbone.get_named_param_lr_pairs(_lr_args())
        assert groups[ENCODER_PREFIX + "model.layer.0.layer_scale1.lambda1"]["weight_decay"] == 0.0
        assert groups[ENCODER_PREFIX + "model.layer.0.norm1.weight"]["weight_decay"] == 0.0
        assert groups[ENCODER_PREFIX + "model.layer.0.mlp.up_proj.bias"]["weight_decay"] == 0.0
        assert groups[ENCODER_PREFIX + "embeddings.cls_token"]["weight_decay"] == 0.0
        assert groups[ENCODER_PREFIX + "model.layer.0.mlp.up_proj.weight"]["weight_decay"] == 0.05
        assert groups[ENCODER_PREFIX + "model.layer.0.attention.q_proj.weight"]["weight_decay"] == 0.05


class TestWarmStartFromDinoV2:
    """A DINOv2 checkpoint shares only the token names with a DINOv3 ViT model: its backbone is dropped."""

    def test_dinov2_backbone_is_dropped(self, backbone: Backbone) -> None:
        """Token-name overlap does not make the DINOv2 encoder the model's family."""
        model_state = {f"backbone.0.{name}": 0 for name in backbone.state_dict()}
        checkpoint = {
            ENCODER_PREFIX + "embeddings.cls_token": 1,
            ENCODER_PREFIX + "embeddings.mask_token": 1,
            ENCODER_PREFIX + "embeddings.position_embeddings": 1,
            ENCODER_PREFIX + "embeddings.patch_embeddings.projection.weight": 1,
            ENCODER_PREFIX + "encoder.layer.0.attention.attention.query.weight": 1,
            "backbone.0.projector.stages.0.0.cv1.conv.weight": 1,
            "transformer.decoder.layers.0.linear1.weight": 1,
        }
        assert drop_foreign_backbone(checkpoint, model_state)
        assert sorted(checkpoint) == ["transformer.decoder.layers.0.linear1.weight"]

    def test_own_checkpoint_is_kept(self, backbone: Backbone) -> None:
        """A checkpoint of the same model keeps its backbone."""
        model_state = {f"backbone.0.{name}": 0 for name in backbone.state_dict()}
        checkpoint = dict(model_state)
        assert not drop_foreign_backbone(checkpoint, model_state)
        assert len(checkpoint) == len(model_state)


class TestConfig:
    """DINOv3 ViT configs need patch size 16."""

    def test_rejects_the_dinov2_patch_size(self) -> None:
        """The keypoint preview default (patch 12) is refused for DINOv3 ViT."""
        with pytest.raises(ValueError, match="patch_size=16"):
            RFDETRKeypointPreviewConfig(encoder="dinov3_vit_small_plus", pretrain_weights=None)

    def test_accepts_patch_16(self) -> None:
        """Patch 16 with one window at 672 px gives a 42 x 42 grid."""
        config = RFDETRKeypointPreviewConfig(
            encoder="dinov3_vit_small_plus", patch_size=16, num_windows=1, resolution=672, pretrain_weights=None
        )
        assert config.resolution // config.patch_size == 42
