# ------------------------------------------------------------------------
# COMET3D: HD model (HGNetV2 + hybrid encoder, GroupPose, keypoint denoising) and its warm start
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for the HD model: warm start from a single-level checkpoint (deformable attention inflation, one
proposal size), part tokens on HGNetV2, and the keypoint denoising pass end to end (model, criterion, backward)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRKeypointPreviewConfig, TrainConfig
from rfdetr.models import build_model
from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersBackbone
from rfdetr.models.backbone.hgnetv2 import HGNetV2, HybridKeypointProjector
from rfdetr.models.lwdetr import LWDETR, build_criterion_and_postprocessors
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.models.part_tokens import PartTokensCNN
from rfdetr.models.transformer import gen_encoder_output_proposals
from rfdetr.models.weights import inflate_deform_attn_levels, load_pretrain_weights
from rfdetr.training.backbone_align import backbone_align_loss, build_align_teacher, freeze_all_but_backbone
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

IMAGE = 128
NUM_KEYPOINTS = 17
NUM_QUERIES = 6
PART_REGIONS = [[5, 11], [11, 17]]
# Model settings in which the ref model's backbone (DINOv2-S windowed, one level, two projectors) differs.
TEACHER = dict(
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    positional_encoding_size=8,
    projector_scale=["P4"],
    out_feature_indexes=[3, 6, 9, 12],
    cross_attn_projector_scale=None,
    pretrained_encoder=None,
)


class TestInflateDeformAttnLevels:
    """A one-level attention spread over three levels returns the same output when every level holds its map."""

    @staticmethod
    def _pair() -> tuple[MSDeformAttn, MSDeformAttn]:
        """``(one level with random weights, three levels loaded from its inflated state)``.

        Examples:
            >>> from unittest import mock
            >>> with mock.patch("rfdetr.models.weights.logger"):  # keep the info line out of the doctest output
            ...     one, three = TestInflateDeformAttnLevels._pair()
            >>> one.n_levels, three.n_levels
            (1, 3)
        """
        torch.manual_seed(0)
        one = MSDeformAttn(16, n_levels=1, n_heads=2, n_points=2)
        for parameter in one.parameters():
            nn.init.normal_(parameter, std=0.3)
        three = MSDeformAttn(16, n_levels=3, n_heads=2, n_points=2)
        state = dict(one.state_dict())
        inflate_deform_attn_levels(state, three)
        three.load_state_dict(state)
        return one.eval(), three.eval()

    def test_output_is_preserved(self) -> None:
        one, three = self._pair()
        torch.manual_seed(1)
        query = torch.randn(1, 5, 16)
        value = torch.randn(1, 16, 16)  # one 4 x 4 map
        boxes = torch.cat([torch.rand(1, 5, 2) * 0.5 + 0.25, torch.rand(1, 5, 2) * 0.3 + 0.1], -1)
        with torch.no_grad():
            expected = one(query, boxes[:, :, None], value, torch.tensor([[4, 4]]), torch.tensor([0]), None, [(4, 4)])
            output = three(
                query,
                boxes[:, :, None].expand(-1, -1, 3, -1),
                value.repeat(1, 3, 1),
                torch.tensor([[4, 4]] * 3),
                torch.tensor([0, 16, 32]),
                None,
                [(4, 4)] * 3,
            )
        torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)

    def test_model_with_one_level_is_left_alone(self) -> None:
        one = MSDeformAttn(16, n_levels=1, n_heads=2, n_points=2)
        state = dict(one.state_dict())
        assert inflate_deform_attn_levels(state, nn.ModuleDict({"attn": one})) == []

    def test_checkpoint_already_multi_level_is_left_alone(self) -> None:
        three = MSDeformAttn(16, n_levels=3, n_heads=2, n_points=2)
        state = {f"attn.{k}": v for k, v in three.state_dict().items()}
        assert inflate_deform_attn_levels(state, nn.ModuleDict({"attn": three})) == []


class TestOneProposalSize:
    """``two_stage_one_proposal_size``: every level's proposals start 0.05 wide, as a single-level checkpoint's."""

    @pytest.mark.parametrize(("one_size", "expected"), [(False, [0.05, 0.1]), (True, [0.05, 0.05])])
    def test_level_widths(self, one_size: bool, expected: list[float]) -> None:
        memory = torch.zeros(1, 4 + 1, 8)
        _, proposals = gen_encoder_output_proposals(
            memory, spatial_shapes=[(2, 2), (1, 1)], unsigmoid=False, one_size=one_size
        )
        assert proposals[0, [0, 4], 2].tolist() == pytest.approx(expected)


def _model_config(**model: Any) -> RFDETRKeypointPreviewConfig:
    """Model config of a small HD keypoint model: HGNetV2-B4 + hybrid encoder (P3 / P4 / P5), stride-4 fine map,
    part regions, part tokens on stages 0-2, one proposal size; ``model`` overrides it.

    Examples:
        >>> _model_config().encoder, _model_config(keypoint_fine_stride=0).keypoint_fine_stride
        ('hgnetv2_b4', 0)
    """
    settings: dict[str, Any] = dict(
        encoder="hgnetv2_b4",
        patch_size=32,
        num_windows=1,
        resolution=IMAGE,
        projector_scale=["P3", "P4", "P5"],
        out_feature_indexes=[1, 2, 3],
        dual_projector=True,
        dual_projector_kp_only=True,
        cross_attn_projector_scale=["P3"],
        num_queries=NUM_QUERIES,
        num_select=NUM_QUERIES,
        group_detr=2,
        keypoint_fine_stride=4,
        keypoint_part_regions=PART_REGIONS,
        keypoint_part_tokens=[0, 1, 2],
        keypoint_part_token_tiles=2,
        keypoint_part_token_tile=2,
        two_stage_one_proposal_size=True,
        pretrain_weights=None,
    )
    settings.update(model)
    return RFDETRKeypointPreviewConfig(**settings)


def _train_config(**train: Any) -> TrainConfig:
    """Train config of the test models; ``train`` overrides it.

    Examples:
        >>> _train_config(keypoint_dn_number=4).keypoint_dn_number
        4
    """
    return TrainConfig(dataset_dir=".", output_dir=".", keypoint_oks_sigmas=[0.05] * NUM_KEYPOINTS, **train)


def _args(**train: Any) -> Any:
    """Builder namespace of the small HD keypoint model of :func:`_model_config`; ``train`` overrides the train config.

    Examples:
        >>> _args().encoder, _args(keypoint_dn_number=4).keypoint_dn_number
        ('hgnetv2_b4', 4)
    """
    return _namespace_from_configs(_model_config(), _train_config(**train))


def _samples() -> Any:
    """Two 128 x 128 images, no padding.

    Examples:
        >>> _samples().tensors.shape
        torch.Size([2, 3, 128, 128])
    """
    generator = torch.Generator().manual_seed(5)
    return nested_tensor_from_tensor_list([torch.randn(3, IMAGE, IMAGE, generator=generator) for _ in range(2)])


def _targets() -> list[dict[str, torch.Tensor]]:
    """Two people in image 0 (hand keypoints unlabelled on the second), none in image 1.

    Examples:
        >>> [len(t["labels"]) for t in _targets()]
        [2, 0]
    """
    generator = torch.Generator().manual_seed(6)
    keypoints = torch.rand(2, NUM_KEYPOINTS, 2, generator=generator) * 0.4 + 0.3
    visibility = torch.full((2, NUM_KEYPOINTS, 1), 2.0)
    visibility[1, 11:] = 0.0
    people = {
        "labels": torch.tensor([0, 0]),
        "boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.45, 0.55, 0.4, 0.45]]),
        "keypoints": torch.cat([keypoints, visibility], -1),
        "size": torch.tensor([IMAGE, IMAGE]),
        "orig_size": torch.tensor([IMAGE, IMAGE]),
        "area": torch.tensor([1000.0, 800.0]),
        "iscrowd": torch.zeros(2, dtype=torch.int64),
    }
    empty = {
        "labels": torch.zeros(0, dtype=torch.int64),
        "boxes": torch.zeros(0, 4),
        "keypoints": torch.zeros(0, NUM_KEYPOINTS, 3),
        "size": torch.tensor([IMAGE, IMAGE]),
        "orig_size": torch.tensor([IMAGE, IMAGE]),
        "area": torch.zeros(0),
        "iscrowd": torch.zeros(0, dtype=torch.int64),
    }
    return [people, empty]


@pytest.fixture(scope="module")
def hd_model_and_args() -> tuple[LWDETR, Any]:
    """The HD model with keypoint denoising (4 pairs per image), random weights.

    Examples:
        >>> # a pytest fixture, not callable directly
        >>> hd_model_and_args()  # doctest: +SKIP
    """
    args = _args(keypoint_dn_number=4)
    torch.manual_seed(0)
    return build_model(args), args


class TestHDModel:
    """The built HD model: its pieces, inference, and the denoising pass in training."""

    def test_pieces(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = hd_model_and_args
        assert isinstance(model.backbone[0].encoder, HGNetV2)
        assert isinstance(model.part_tokens, PartTokensCNN)
        layer = model.transformer.decoder.layers[0]
        assert layer.cross_attn.n_levels == 3
        assert layer.kp_cross_attn.n_levels == 1  # the keypoint tokens read the fine map
        assert model.keypoint_dn_label_embed is not None
        assert model.backbone[0].cross_attn_projector is not None

    def test_one_keypoint_map_needs_the_fine_map(self) -> None:
        args = _args()
        args.keypoint_fine_stride = 0
        args.keypoint_part_regions = []
        args.keypoint_part_tokens = []
        with pytest.raises(ValueError, match="needs the keypoint maps at the projector levels"):
            build_model(args)

    def test_inference_has_no_denoising(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = hd_model_and_args
        model.eval()
        with torch.no_grad():
            out = model(_samples())
        assert "dn_outputs" not in out
        assert out["pred_keypoints"].shape[:3] == (2, NUM_QUERIES, NUM_KEYPOINTS)

    def test_training_step_trains_the_denoising_queries(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, args = hd_model_and_args
        criterion, _ = build_criterion_and_postprocessors(args)
        model.train()
        criterion.train()
        model.zero_grad()
        out = model(_samples(), _targets())
        # Image 0 has 2 people: 4 // 2 = 2 groups of 2 positive + 2 negative slots.
        assert out["dn_outputs"]["pred_keypoints"].shape[:3] == (2, 8, NUM_KEYPOINTS)
        assert out["dn_meta"]["num_groups"] == 2
        losses = criterion(out, _targets())
        dn_keys = {key for key in losses if "_dn" in key}
        assert {"loss_ce_dn", "loss_bbox_dn", "loss_keypoints_l1_dn", "loss_ce_dn_0"} <= dn_keys
        assert dn_keys <= set(criterion.weight_dict)
        total = sum(losses[key] * criterion.weight_dict[key] for key in losses if key in criterion.weight_dict)
        assert torch.isfinite(total)
        total.backward()
        assert model.keypoint_dn_label_embed.weight.grad is not None
        assert model.keypoint_dn_label_embed.weight.grad.abs().sum() > 0

    def test_denoising_leaves_the_matching_queries_unchanged(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = hd_model_and_args
        model.train()
        with torch.no_grad():
            torch.manual_seed(3)
            with_dn = model(_samples(), _targets())
            model.keypoint_dn_number = 0
            try:
                torch.manual_seed(3)
                without_dn = model(_samples(), _targets())
            finally:
                model.keypoint_dn_number = 4
        assert "dn_outputs" not in without_dn
        for key in ("pred_logits", "pred_boxes", "pred_keypoints"):
            torch.testing.assert_close(with_dn[key], without_dn[key])

    def test_batch_without_people_still_runs_the_pass(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, args = hd_model_and_args
        criterion, _ = build_criterion_and_postprocessors(args)
        model.train()
        criterion.train()
        targets = [_targets()[1], _targets()[1]]
        with torch.no_grad():
            out = model(_samples(), targets)
            losses = criterion(out, targets)
        assert out["dn_meta"]["indices"][0][0].numel() == 0
        assert torch.isfinite(losses["loss_ce_dn"])


class TestPartTokensCNN:
    """Part tokens on HGNetV2: the tiles run the encoder's stem and stages 0-2; the output starts at zero."""

    def test_untrained_output_is_zero_at_the_fine_map_size(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = hd_model_and_args
        model.eval()
        samples = _samples()
        with torch.no_grad():
            model.backbone(samples)
            features, scores = model.part_tokens(samples.tensors, samples.mask)
        assert tuple(features.shape) == (2, 256, IMAGE // 4, IMAGE // 4)
        assert not features.any()
        assert tuple(scores.shape) == (2, IMAGE // 8, IMAGE // 8)

    def test_must_run_after_the_backbone(self, hd_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = hd_model_and_args
        samples = _samples()
        with torch.no_grad():
            model.backbone(samples)
            model.part_tokens(samples.tensors, samples.mask)
            with pytest.raises(RuntimeError, match="no P3 map"):
                model.part_tokens(samples.tensors, samples.mask)

    def test_trained_tiles_reach_the_stages_they_run(self) -> None:
        torch.manual_seed(0)
        model = build_model(_args())
        nn.init.normal_(model.part_tokens.proj.weight)
        samples = _samples()
        model.eval()
        model.backbone(samples)
        features, _ = model.part_tokens(samples.tensors, samples.mask)
        features.abs().sum().backward()
        encoder = model.backbone[0].encoder
        assert encoder.stages[2].blocks[0].aggregation[0].conv.weight.grad is not None
        assert encoder.stages[3].blocks[0].aggregation[0].conv.weight.grad is None

    def test_tiles_must_start_at_stage_zero(self) -> None:
        with pytest.raises(ValueError, match="start at 0"):
            PartTokensCNN(8, 16, 16, 4, [1, 2], 8, 4, tile=2, zoom=2)


SIMPLIFIED = dict(
    cross_attn_projector_scale=["P3", "P4", "P5"],
    keypoint_fine_stride=0,
    keypoint_part_regions=[],
    keypoint_part_tokens=[],
)
SIMPLIFIED_TRAIN = dict(keypoint_part_oks_loss_coef=4.0, keypoint_part_oks_cost_coef=4.0, keypoint_score_oks=True)


def _simplified_args(**train: Any) -> Any:
    """Builder namespace of the simplified HD model: ref 1272's layout (box maps + keypoint maps of their own) on
    HGNetV2 + hybrid encoder at P3 / P4 / P5, no fine map, no part pieces; DETRPose-L's OKS loss / cost and the OKS
    score target.

    Examples:
        >>> args = _simplified_args()
        >>> args.dual_projector, args.cross_attn_projector_scale, args.keypoint_fine_stride, args.keypoint_score_oks
        (True, ['P3', 'P4', 'P5'], 0, True)
    """
    return _namespace_from_configs(_model_config(**SIMPLIFIED), _train_config(**{**SIMPLIFIED_TRAIN, **train}))


@pytest.fixture(scope="module")
def simplified_model_and_args() -> tuple[LWDETR, Any]:
    """The simplified HD model, random weights.

    Examples:
        >>> # a pytest fixture, not callable directly
        >>> simplified_model_and_args()  # doctest: +SKIP
    """
    args = _simplified_args()
    torch.manual_seed(0)
    return build_model(args), args


class TestSimplifiedHDModel:
    """Ref 1272's layout on the DETRPose-L encoder: box tokens read the hybrid encoder's P3 / P4 / P5, keypoint
    tokens the keypoint maps of the second projector at the same levels."""

    def test_pieces(self, simplified_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = simplified_model_and_args
        projector = model.backbone[0].cross_attn_projector
        assert isinstance(projector, HybridKeypointProjector)
        assert projector.levels == [0, 1, 2]
        assert model.part_tokens is None
        assert getattr(model.transformer, "kp_fine_map", None) is None
        layer = model.transformer.decoder.layers[0]
        assert layer.cross_attn.n_levels == 3
        assert layer.kp_cross_attn.n_levels == 3

    def test_inference(self, simplified_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = simplified_model_and_args
        model.eval()
        with torch.no_grad():
            out = model(_samples())
        assert out["pred_keypoints"].shape[:3] == (2, NUM_QUERIES, NUM_KEYPOINTS)

    def test_keypoint_tokens_read_the_keypoint_maps(self, simplified_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = simplified_model_and_args
        model.eval()
        projector = model.backbone[0].cross_attn_projector
        generator = torch.Generator().manual_seed(7)
        # The keypoint head's last layer starts at zero (keypoints = reference points, whatever the tokens hold): give
        # it random weights so the keypoints show what the tokens read.
        head = model.keypoint_embed.layers[-1]
        head_saved = (head.weight.clone(), head.bias.clone())
        with torch.no_grad():
            head.weight.copy_(0.1 * torch.randn(head.weight.shape, generator=generator))
            before = model(_samples())["pred_keypoints"]
            saved = [conv.weight.clone() for conv in projector.convs]
            for conv in projector.convs:
                # Not a pure rescale: the LayerNorm after the convolution would cancel it.
                conv.weight.add_(0.1 * torch.randn(conv.weight.shape, generator=generator))
            after = model(_samples())["pred_keypoints"]
            for conv, weight in zip(projector.convs, saved):
                conv.weight.copy_(weight)
            head.weight.copy_(head_saved[0])
            head.bias.copy_(head_saved[1])
        assert not torch.allclose(after, before)

    def test_training_step(self, simplified_model_and_args: tuple[LWDETR, Any]) -> None:
        model, args = simplified_model_and_args
        criterion, _ = build_criterion_and_postprocessors(args)
        assert criterion.keypoint_score_oks
        model.train()
        criterion.train()
        model.zero_grad()
        losses = criterion(model(_samples(), _targets()), _targets())
        assert "loss_keypoints_oks" in losses
        total = sum(losses[key] * criterion.weight_dict[key] for key in losses if key in criterion.weight_dict)
        assert torch.isfinite(total)
        total.backward()
        stem = model.backbone[0].encoder.stem.stem1.conv.weight
        assert stem.grad is not None and torch.isfinite(stem.grad).all() and stem.grad.abs().sum() > 0
        for conv in model.backbone[0].cross_attn_projector.convs:
            assert conv.weight.grad is not None and conv.weight.grad.abs().sum() > 0
        kp_attn = model.transformer.decoder.layers[0].kp_cross_attn.value_proj.weight
        assert kp_attn.grad is not None and kp_attn.grad.abs().sum() > 0
        # Every trainable weight gets a gradient: multi-GPU training (DDP) stops on a weight without one.
        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == []


@pytest.fixture
def dinov2_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """A checkpoint of a small ref-1272-layout model (DINOv2-S windowed, patch 12, one level, two projectors) with the
    decoder settings of the test models, and its weights. Pretrained weights are skipped (no network).

    Examples:
        >>> # a pytest fixture, not callable directly
        >>> dinov2_checkpoint()  # doctest: +SKIP
    """
    monkeypatch.setattr(
        WindowedDinov2WithRegistersBackbone,
        "from_pretrained",
        classmethod(lambda cls, name, config: cls(config)),
    )
    config = RFDETRKeypointPreviewConfig(
        resolution=96, num_queries=NUM_QUERIES, num_select=NUM_QUERIES, group_detr=2, pretrain_weights=None
    )
    torch.manual_seed(1)
    model = build_model(_namespace_from_configs(config, _train_config()))
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    path = tmp_path / "ref.pth"
    torch.save({"model": state}, path)
    return path, state


class TestWarmStartFromRef:
    """Ref 1272 (DINOv2, one level) into the simplified HD model: everything outside the backbone loads."""

    def test_decoder_and_heads_load(self, dinov2_checkpoint: tuple[Path, dict[str, torch.Tensor]]) -> None:
        path, ref = dinov2_checkpoint
        config = _model_config(**SIMPLIFIED, pretrain_weights=str(path))
        torch.manual_seed(0)
        model = build_model(_namespace_from_configs(config, _train_config(**SIMPLIFIED_TRAIN)))
        backbone_before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("backbone.")}
        load_pretrain_weights(model, config)
        state = model.state_dict()
        not_loaded = [k for k in state if not k.startswith("backbone.") and k not in ref]
        assert not_loaded == []
        inflated = []
        for key, value in state.items():
            if key.startswith("backbone."):
                assert torch.equal(value, backbone_before[key]), key  # the new encoder keeps its own weights
            elif value.shape == ref[key].shape:
                assert torch.equal(value, ref[key]), key
            else:
                inflated.append(key.rsplit(".", 2)[-2])
        assert inflated and set(inflated) <= {"sampling_offsets", "attention_weights"}


class TestAlignToRef:
    """Stage 1: the new encoder and both projectors learn the ref model's two maps; nothing else trains."""

    def test_both_map_pyramids_learn_the_ref_maps(
        self, dinov2_checkpoint: tuple[Path, dict[str, torch.Tensor]]
    ) -> None:
        path, _ = dinov2_checkpoint
        args = _simplified_args()
        torch.manual_seed(0)
        model = build_model(args)
        teacher = build_align_teacher(args, str(path), dict(TEACHER))
        freeze_all_but_backbone(model)
        samples = nested_tensor_from_tensor_list([torch.randn(3, 96, 96) for _ in range(2)])
        loss = backbone_align_loss(model, teacher, samples)
        assert torch.isfinite(loss) and loss > 0
        loss.backward()
        hybrid = model.backbone[0].projector
        assert all(conv.weight.grad.abs().sum() > 0 for conv in model.backbone[0].cross_attn_projector.convs)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in hybrid.parameters())
        assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("backbone."))
