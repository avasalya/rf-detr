# ------------------------------------------------------------------------
# COMET3D: HGNetV2 encoder and DETRPose hybrid encoder as an RF-DETR backbone
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for ``rfdetr.models.backbone.hgnetv2``: shapes, frozen norms, DETRPose weights, LR groups, config."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
import torch

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.backbone.hgnetv2 import (
    FrozenBatchNorm2d,
    HGNetV2,
    HybridEncoderProjector,
    StemBlock,
    load_detrpose_weights,
)
from rfdetr.utilities.tensors import NestedTensor

LEVELS = ["P3", "P4", "P5"]
#: Released DETRPose-L checkpoint (detrpose_hgnetv2_l.pth); the real-weights test runs only when this is set.
DETRPOSE_L_ENV = "DETRPOSE_L_WEIGHTS"


def _backbone(pretrained_encoder: str | None = None) -> Backbone:
    """HGNetV2-B4 backbone with the hybrid encoder on P3 / P4 / P5, random weights, eval mode.

    Examples:
        >>> [s for s in _backbone().encoder._out_feature_strides]
        [8, 16, 32]
    """
    torch.manual_seed(0)
    return Backbone(
        "hgnetv2_b4",
        pretrained_encoder=pretrained_encoder,
        out_feature_indexes=[1, 2, 3],
        projector_scale=LEVELS,
        patch_size=32,
        num_windows=1,
        load_dinov2_weights=False,
    ).eval()


def _randomise(module: torch.nn.Module, seed: int) -> None:
    """Fill every parameter and floating buffer of ``module`` with random values (positive running variances).

    The stem's input statistics (``mean``, ``std``) are left as they are.

    Examples:
        >>> norm = FrozenBatchNorm2d(2)
        >>> _randomise(norm, 0)
        >>> bool((norm.running_var > 0).all())
        True
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in [*module.named_parameters(), *module.named_buffers()]:
            # the stem's input statistics are constants, not weights
            if not tensor.is_floating_point() or name.split(".")[-1] in ("mean", "std"):
                continue
            values = torch.rand(tensor.shape, generator=generator)
            tensor.copy_(values + 0.5 if name.endswith("running_var") else values - 0.5)


class TestHGNetV2:
    """The encoder returns the requested stages at strides 8 / 16 / 32 with B4's channels."""

    def test_output_shapes(self) -> None:
        encoder = HGNetV2("b4", out_stages=[1, 2, 3]).eval()
        with torch.no_grad():
            feats = encoder(torch.randn(2, 3, 64, 64))
        assert [tuple(f.shape) for f in feats] == [(2, 512, 8, 8), (2, 1024, 4, 4), (2, 2048, 2, 2)]

    def test_unused_last_stage_is_not_built(self) -> None:
        assert len(HGNetV2("b4", out_stages=[0, 1, 2]).stages) == 3

    def test_rejects_input_not_divisible_by_32(self) -> None:
        with pytest.raises(ValueError, match="divisible by 32"):
            HGNetV2("b4", out_stages=[1]).eval()(torch.randn(1, 3, 48, 64))

    def test_every_norm_is_frozen(self) -> None:
        encoder = HGNetV2("b4")
        assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in encoder.modules())
        assert all("bn" not in name for name, _ in encoder.named_parameters())

    def test_frozen_norm_ignores_the_batch_counter(self) -> None:
        norm = FrozenBatchNorm2d(4)
        state = {**norm.state_dict(), "num_batches_tracked": torch.tensor(7)}
        norm.load_state_dict(state)

    def test_gradient_checkpointing_gives_the_same_output(self) -> None:
        plain = HGNetV2("b4", out_stages=[1])
        checkpointed = HGNetV2("b4", out_stages=[1], gradient_checkpointing=True)
        checkpointed.load_state_dict(plain.state_dict())
        x = torch.randn(1, 3, 32, 32)
        assert torch.allclose(plain(x)[0], checkpointed(x)[0], atol=1e-5)


class TestInputPixels:
    """DETRPose trained HGNetV2 on [0, 1] pixels; RF-DETR feeds ImageNet-normalised images."""

    def test_stem_undoes_the_imagenet_normalisation(self) -> None:
        """The stem on a normalised image equals the stem on the [0, 1] pixels it came from."""
        torch.manual_seed(0)
        stem = StemBlock(3, 8, 16).eval()
        _randomise(stem, seed=1)
        pixels = torch.rand(2, 3, 32, 32)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        torch.testing.assert_close(stem((pixels - mean) / std), stem.features(pixels), atol=1e-5, rtol=1e-5)

    def test_statistics_are_not_in_the_state_dict(self) -> None:
        """The DETRPose checkpoint loads strictly, so the stem adds no state tensors."""
        assert not any(key.split(".")[-1] in ("mean", "std") for key in StemBlock(3, 8, 16).state_dict())


class TestHybridEncoderProjector:
    """The hybrid encoder gives the three levels at the decoder width, each with its LayerNorm."""

    def test_levels_keep_their_resolution(self) -> None:
        projector = HybridEncoderProjector([512, 1024, 2048], [1, 2, 3], LEVELS, 256).eval()
        feats = [torch.randn(1, 512, 8, 8), torch.randn(1, 1024, 4, 4), torch.randn(1, 2048, 2, 2)]
        with torch.no_grad():
            out = projector(feats)
        assert [tuple(f.shape) for f in out] == [(1, 256, 8, 8), (1, 256, 4, 4), (1, 256, 2, 2)]

    def test_needs_all_three_levels(self) -> None:
        with pytest.raises(ValueError, match="P3, P4 and P5 together"):
            HybridEncoderProjector([1024], [2], ["P4"], 256)

    def test_missing_stage_raises(self) -> None:
        with pytest.raises(ValueError, match="stages \\[1\\]"):
            HybridEncoderProjector([1024, 2048], [2, 3], LEVELS, 256)


class TestBackboneHGNetV2:
    """``Backbone`` builds the HGNetV2 path from the encoder name."""

    def test_forward_levels(self) -> None:
        backbone = _backbone()
        x = torch.randn(1, 3, 128, 96)
        with torch.no_grad():
            out, cross = backbone(NestedTensor(x, torch.zeros(1, 128, 96, dtype=torch.bool)))
        assert cross is None
        assert [tuple(f.tensors.shape) for f in out] == [(1, 256, 16, 12), (1, 256, 8, 6), (1, 256, 4, 3)]
        assert [tuple(f.mask.shape) for f in out] == [(1, 16, 12), (1, 8, 6), (1, 4, 3)]

    def test_second_projector_gives_one_p3_map(self) -> None:
        backbone = Backbone(
            "hgnetv2_b4",
            projector_scale=LEVELS,
            load_dinov2_weights=False,
            dual_projector=True,
            cross_attn_projector_scale=["P3"],
        ).eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            out, cross = backbone(NestedTensor(x, torch.zeros(1, 64, 64, dtype=torch.bool)))
        assert cross is not None
        assert [tuple(f.tensors.shape) for f in cross] == [(1, 256, 8, 8)]
        # Starts as the identity: the LayerNorm of the hybrid encoder's normalised P3.
        torch.testing.assert_close(cross[0].tensors, backbone.cross_attn_projector.norms[0](out[0].tensors))

    def test_second_projector_gives_a_map_per_level(self) -> None:
        backbone = Backbone(
            "hgnetv2_b4",
            projector_scale=LEVELS,
            load_dinov2_weights=False,
            dual_projector=True,
            cross_attn_projector_scale=LEVELS,
        ).eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            out, cross = backbone(NestedTensor(x, torch.zeros(1, 64, 64, dtype=torch.bool)))
        assert cross is not None
        assert [f.tensors.shape for f in cross] == [f.tensors.shape for f in out]
        assert [f.mask.shape for f in cross] == [f.mask.shape for f in out]
        for level, (box_map, kp_map) in enumerate(zip(out, cross)):
            norm = backbone.cross_attn_projector.norms[level]
            torch.testing.assert_close(kp_map.tensors, norm(box_map.tensors))

    def test_param_groups_cover_the_encoder_at_one_lr(self) -> None:
        backbone = _backbone()
        args = types.SimpleNamespace(lr_encoder=2.0, lr_component_decay=0.5, weight_decay=0.05)
        groups = backbone.get_named_param_lr_pairs(args)
        expected = {f"backbone.0.encoder.{n}" for n, p in backbone.encoder.named_parameters() if p.requires_grad}
        assert set(groups) == expected
        assert all(g["lr"] == pytest.approx(0.5) for g in groups.values())

    def test_freeze_encoder_keeps_the_projector_trainable(self) -> None:
        backbone = Backbone("hgnetv2_b4", projector_scale=LEVELS, load_dinov2_weights=False, freeze_encoder=True)
        assert not any(p.requires_grad for p in backbone.encoder.parameters())
        assert all(p.requires_grad for p in backbone.projector.parameters())


class TestDetrPoseWeights:
    """The HGNetV2 and hybrid-encoder weights of a DETRPose checkpoint load by name."""

    @staticmethod
    def _checkpoint(tmp_path: Path, with_ema: bool) -> tuple[Path, Backbone]:
        """Save a DETRPose-layout checkpoint from a randomised backbone; return its path and that backbone.

        Examples:
            >>> # writes a file
            >>> TestDetrPoseWeights._checkpoint(Path("."), False)  # doctest: +SKIP
        """
        source = _backbone()
        _randomise(source, seed=1)
        state = {f"backbone.{k}": v for k, v in source.encoder.state_dict().items()}
        state.update({f"encoder.{k}": v for k, v in source.projector.hybrid.state_dict().items()})
        state["transformer.decoder.weight"] = torch.zeros(1)
        checkpoint: dict[str, object] = {"model": {k: torch.zeros_like(v) for k, v in state.items()}}
        if with_ema:
            checkpoint["ema"] = {"module": state}
        else:
            checkpoint["model"] = state
        path = tmp_path / "detrpose.pth"
        torch.save(checkpoint, path)
        return path, source

    @pytest.mark.parametrize("with_ema", [False, True])
    def test_round_trip(self, tmp_path: Path, with_ema: bool) -> None:
        path, source = self._checkpoint(tmp_path, with_ema)
        target = _backbone(pretrained_encoder=str(path))
        for module_name in ("encoder", "projector"):
            loaded = getattr(target, module_name).state_dict()
            expected = getattr(source, module_name).state_dict()
            for key, value in loaded.items():
                if key.startswith("norms."):
                    continue  # the projector's LayerNorms are RF-DETR's, not in DETRPose
                assert torch.equal(value, expected[key]), key

    def test_missing_tensor_is_an_error(self, tmp_path: Path) -> None:
        path, _ = self._checkpoint(tmp_path, with_ema=False)
        checkpoint = torch.load(path, weights_only=False)
        del checkpoint["model"]["encoder.input_proj.0.conv.weight"]
        torch.save(checkpoint, path)
        with pytest.raises(RuntimeError, match="input_proj.0.conv.weight"):
            _backbone(pretrained_encoder=str(path))

    @pytest.mark.skipif(not os.environ.get(DETRPOSE_L_ENV), reason=f"set {DETRPOSE_L_ENV} to the DETRPose-L checkpoint")
    def test_released_detrpose_l_checkpoint_loads_whole(self) -> None:
        backbone = _backbone()
        encoder_count, hybrid_count = load_detrpose_weights(
            backbone.encoder, backbone.projector, os.environ[DETRPOSE_L_ENV]
        )
        assert encoder_count == len(backbone.encoder.state_dict())
        assert hybrid_count == len(backbone.projector.hybrid.state_dict())
        x = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out, _ = backbone(NestedTensor(x, torch.zeros(1, 128, 128, dtype=torch.bool)))
        assert all(torch.isfinite(f.tensors).all() for f in out)


class TestConfig:
    """HGNetV2 configs must pad inputs to a multiple of 32."""

    def test_rejects_divisor_not_multiple_of_32(self) -> None:
        with pytest.raises(ValueError, match="multiple of 32"):
            RFDETRKeypointPreviewConfig(encoder="hgnetv2_b4", pretrain_weights=None)

    def test_accepts_patch_32_single_window(self) -> None:
        config = RFDETRKeypointPreviewConfig(
            encoder="hgnetv2_b4",
            patch_size=32,
            num_windows=1,
            resolution=1248,
            projector_scale=LEVELS,
            out_feature_indexes=[1, 2, 3],
            dual_projector=False,
            dual_projector_kp_only=False,
            pretrain_weights=None,
        )
        assert config.encoder == "hgnetv2_b4"
