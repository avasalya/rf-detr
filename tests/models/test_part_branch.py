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

from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.postprocess import PostProcess
from rfdetr.models.transformer import Transformer
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.utilities.tensors import NestedTensor

HIDDEN = 16
NUM_QUERIES = 6
NUM_KEYPOINTS = 5
BRANCH_KEYPOINTS = [2, 3, 4]


def _transformer(part_branch: bool) -> Transformer:
    """Small two-stage GroupPose transformer (2 decoder layers), in eval mode.

    Examples:
        >>> _transformer(part_branch=True).keypoint_part_branch
        True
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
    )
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(HIDDEN, 2)])
    transformer.enc_out_bbox_embed = nn.ModuleList([nn.Linear(HIDDEN, 4)])
    return transformer.eval()


def _transformer_pair() -> tuple[Transformer, Transformer]:
    """``(original, with part branch)`` holding the same original weights; the branch starts as their copy.

    Examples:
        >>> plain, branched = _transformer_pair()
        >>> torch.equal(plain.decoder.keypoint_pos_embed, branched.decoder.part_keypoint_pos_embed)
        True
    """
    torch.manual_seed(0)
    plain = _transformer(part_branch=False)
    # The write-back scale starts at 1e-6; raise it so a leak of the branch into the person query would show.
    for layer in plain.decoder.layers:
        nn.init.constant_(layer.instance_kp_layer_scale, 0.5)
    branched = _transformer(part_branch=True)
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


def _model(part_branch: list[int] | None, transformer: MagicMock) -> LWDETR:
    """LWDETR around a mocked backbone / transformer with a randomised keypoint head, in eval mode.

    Examples:
        >>> transformer = MagicMock()
        >>> transformer.d_model = HIDDEN
        >>> _model(None, transformer).part_keypoint_embed is None
        True
    """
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
        keypoint_part_branch=part_branch,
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


def _outputs(trained_branch: bool) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], LWDETR]:
    """``(original model's output, part-branch model's output, part-branch model)`` on the same decoder states.

    The branch tokens differ from the original ones; ``trained_branch`` also changes the branch head.

    Examples:
        >>> plain, routed, _ = _outputs(trained_branch=False)
        >>> plain["pred_keypoints"].shape == routed["pred_keypoints"].shape
        True
    """
    plain_transformer = _transformer_mock(NUM_KEYPOINTS)
    branch_transformer = _transformer_mock(2 * NUM_KEYPOINTS)
    values = list(branch_transformer.return_value)
    values[4] = torch.cat([plain_transformer.return_value[4], values[4][:, :, :, NUM_KEYPOINTS:]], dim=3)
    branch_transformer.return_value = tuple(values)
    plain_model = _model(None, plain_transformer)
    branch_model = _model(BRANCH_KEYPOINTS, branch_transformer)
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
        torch.testing.assert_close(exported[2], routed["pred_keypoints"])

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
