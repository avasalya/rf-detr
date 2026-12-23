# ------------------------------------------------------------------------
# COMET3D: part tokens, finer backbone tokens for the image tiles with faces and hands
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``rfdetr.models.part_tokens``: which tiles get finer tokens, what they change and what trains."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.models.part_tokens import PartTokens, part_token_targets

PATCH, HIDDEN, OUT = 4, 16, 8
IMAGE = 32  # 8 x 8 tokens, 2 x 2 attention windows of 4 x 4 tokens
TILE = 2  # tiles of 2 x 2 tokens: a 4 x 4 grid of tiles, each 2 x 2 cells of the stride-4 fine map
BLOCKS = [1, 2]


def _encoder() -> WindowedDinov2WithRegistersBackbone:
    """A 4-block windowed DINOv2 encoder with one register token.

    Examples:
        >>> len(_encoder().encoder.layer)
        4
    """
    torch.manual_seed(0)
    config = WindowedDinov2WithRegistersConfig(
        image_size=IMAGE,
        patch_size=PATCH,
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_register_tokens=1,
        num_windows=2,
        out_indices=[4],
    )
    return WindowedDinov2WithRegistersBackbone(config).eval()


def _part_tokens(encoder: nn.Module, num_tiles: int = 3, trained: bool = True) -> PartTokens:
    """Part tokens bound to ``encoder``; ``trained`` randomises the output layer, which starts at zero.

    Examples:
        >>> _part_tokens(_encoder()).cells
        2
    """
    torch.manual_seed(1)
    module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, num_tiles=num_tiles, tile=TILE).eval()
    module.bind(encoder)
    if trained:
        nn.init.normal_(module.proj.weight)
    return module


def _images(batch: int = 2) -> torch.Tensor:
    """Random images of the test size.

    Examples:
        >>> _images().shape
        torch.Size([2, 3, 32, 32])
    """
    torch.manual_seed(2)
    return torch.randn(batch, 3, IMAGE, IMAGE)


def _tile_energy(features: torch.Tensor) -> torch.Tensor:
    """``[B, 4, 4]``: summed absolute feature value per tile.

    Examples:
        >>> _tile_energy(torch.ones(1, OUT, 8, 8))[0, 0, 0].item()
        32.0
    """
    batch = features.shape[0]
    return features.abs().sum(dim=1).reshape(batch, 4, 2, 4, 2).sum(dim=(2, 4))


def _centred(encoder: nn.Module, num_tiles: int = 3, trained: bool = True, dam: bool = False) -> PartTokens:
    """Part tokens with centred tiles bound to ``encoder``; ``trained`` randomises the output layer.

    Examples:
        >>> _centred(_encoder()).centred
        True
    """
    torch.manual_seed(1)
    module = PartTokens(
        HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, num_tiles=num_tiles, tile=TILE, centred=True, dam=dam
    ).eval()
    module.bind(encoder)
    if trained:
        nn.init.normal_(module.proj.weight)
    return module


def _covered(features: torch.Tensor) -> torch.Tensor:
    """``[B, H, W]``: True on the fine-map cells with part-token features.

    Examples:
        >>> _covered(torch.ones(1, OUT, 2, 2)).tolist()
        [[[True, True], [True, True]]]
    """
    return features.abs().sum(dim=1) > 0


class TestPartTokens:
    """The features added to the keypoint fine map."""

    def test_features_cover_the_whole_tiles_at_the_fine_stride(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder)
        images = _images()
        encoder(images)

        features, scores = module(images)

        assert features.shape == (2, OUT, IMAGE // 4, IMAGE // 4)
        assert scores.shape == (2, IMAGE // PATCH, IMAGE // PATCH)

    def test_untrained_output_is_zero(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder, trained=False)
        images = _images()
        encoder(images)

        features, _ = module(images)

        assert not features.any()

    def test_only_the_kept_tiles_get_features(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder, num_tiles=3)
        images = _images()
        encoder(images)

        features, _ = module(images)

        assert ((_tile_energy(features) > 0).flatten(1).sum(dim=1) == 3).all()

    def test_labelled_tile_is_kept_in_training(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder, num_tiles=1)
        images = _images()
        targets = torch.zeros(2, 8, 8)
        targets[0, 5, 6] = 1.0  # tile row 2, column 3
        targets[1, 0, 1] = 1.0  # tile row 0, column 0
        encoder(images)

        features, _ = module(images, None, targets)

        energy = _tile_energy(features)
        assert energy[0, 2, 3] > 0 and energy[1, 0, 0] > 0
        assert ((energy > 0).flatten(1).sum(dim=1) == 1).all()

    def test_padded_tiles_are_not_kept(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder, num_tiles=4)
        images = _images()
        mask = torch.zeros(2, IMAGE, IMAGE, dtype=torch.bool)
        mask[:, :, IMAGE // 2 :] = True
        encoder(images)

        features, _ = module(images, mask)

        assert not _tile_energy(features)[:, :, 2:].any()

    def test_backbone_must_run_before_every_call(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder)
        images = _images()
        encoder(images)
        module(images)

        with pytest.raises(RuntimeError, match="no encoder tokens captured"):
            module(images)

    def test_score_loss_trains_the_scorer_alone(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder)
        images = _images()
        encoder(images)

        _, scores = module(images)
        scores.sum().backward()

        assert module.scorer.weight.grad is not None
        assert all(parameter.grad is None for parameter in encoder.parameters())
        assert module.proj.weight.grad is None

    def test_features_train_the_blocks_that_run_them(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder)
        images = _images()
        encoder(images)

        features, _ = module(images)
        features.sum().backward()

        for block in BLOCKS:
            grad = encoder.encoder.layer[block].mlp.fc1.weight.grad
            assert grad is not None and bool(grad.abs().sum() > 0)
        assert encoder.encoder.layer[3].mlp.fc1.weight.grad is None
        assert encoder.embeddings.patch_embeddings.projection.weight.grad is not None
        assert module.scorer.weight.grad is None

    def test_blocks_must_be_neighbours(self) -> None:
        with pytest.raises(ValueError, match="neighbouring"):
            PartTokens(HIDDEN, OUT, [1, 3], PATCH, fine_stride=4)

    def test_block_outside_the_encoder_is_an_error(self) -> None:
        module = PartTokens(HIDDEN, OUT, [3, 4], PATCH, fine_stride=4)

        with pytest.raises(ValueError, match="the encoder has 4 blocks"):
            module.bind(_encoder())


class TestZoomAndTiles:
    """``zoom`` 3 (patch 4 at patch 12) and the number of kept tiles."""

    def test_zoom_three_gives_the_same_fine_map_cells(self) -> None:
        encoder = _encoder()
        torch.manual_seed(1)
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, num_tiles=3, tile=TILE, zoom=3).eval()
        module.bind(encoder)
        nn.init.normal_(module.proj.weight)
        images = _images()
        encoder(images)

        features, _ = module(images)

        assert features.shape == (2, OUT, IMAGE // 4, IMAGE // 4)
        assert int((_tile_energy(features) > 0).sum()) == 2 * 3

    def test_more_tiles_are_kept(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder, num_tiles=5)
        images = _images()
        encoder(images)

        features, _ = module(images)

        assert int((_tile_energy(features) > 0).sum()) == 2 * 5

    def test_zoom_below_two_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="zoom"):
            PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, tile=TILE, zoom=1)


class TestCentredTiles:
    """``centred``: tiles placed at the score peaks without overlap, in place of the fixed tile grid."""

    def test_features_have_the_fine_map_size(self) -> None:
        encoder = _encoder()
        module = _centred(encoder)
        images = _images()
        encoder(images)

        features, scores = module(images)

        assert features.shape == (2, OUT, IMAGE // 4, IMAGE // 4)
        assert scores.shape == (2, IMAGE // PATCH, IMAGE // PATCH)

    def test_untrained_output_is_zero(self) -> None:
        encoder = _encoder()
        module = _centred(encoder, trained=False)
        images = _images()
        encoder(images)

        features, _ = module(images)

        assert not features.any()

    def test_kept_tiles_do_not_overlap(self) -> None:
        encoder = _encoder()
        module = _centred(encoder, num_tiles=3)
        images = _images()
        encoder(images)

        features, _ = module(images)

        # 3 tiles of 2 x 2 tokens, one fine-map cell per token: 12 distinct cells.
        assert (_covered(features).flatten(1).sum(dim=1) == 3 * TILE * TILE).all()

    def test_labelled_token_is_covered_in_training(self) -> None:
        encoder = _encoder()
        module = _centred(encoder, num_tiles=1)
        images = _images()
        targets = torch.zeros(2, 8, 8)
        targets[0, 5, 5] = 1.0
        targets[1, 0, 7] = 1.0
        encoder(images)

        features, _ = module(images, None, targets)

        covered = _covered(features)
        assert covered[0, 5, 5] and covered[1, 0, 7]

    def test_a_part_across_the_grid_lines_fits_one_tile(self) -> None:
        encoder = _encoder()
        module = _centred(encoder, num_tiles=1)
        nn.init.zeros_(module.scorer.weight)  # equal scores: the targets alone place the tile
        images = _images()
        targets = torch.zeros(2, 8, 8)
        targets[:, 3:5, 3:5] = 1.0  # over 4 tiles of the fixed 2 x 2 grid
        encoder(images)

        features, _ = module(images, None, targets)

        expected = torch.zeros(2, 8, 8, dtype=torch.bool)
        expected[:, 3:5, 3:5] = True
        assert torch.equal(_covered(features), expected)

    def test_the_fixed_grid_covers_a_quarter_of_that_part(self) -> None:
        encoder = _encoder()
        module = _part_tokens(encoder, num_tiles=1)
        nn.init.zeros_(module.scorer.weight)  # equal scores: the targets alone place the tile
        images = _images()
        targets = torch.zeros(2, 8, 8)
        targets[:, 3:5, 3:5] = 1.0
        encoder(images)

        features, _ = module(images, None, targets)

        assert (_covered(features)[:, 3:5, 3:5].flatten(1).sum(dim=1) == 1).all()

    def test_padded_tokens_are_not_covered(self) -> None:
        encoder = _encoder()
        module = _centred(encoder, num_tiles=3)
        images = _images()
        mask = torch.zeros(2, IMAGE, IMAGE, dtype=torch.bool)
        mask[:, :, IMAGE // 2 :] = True
        encoder(images)

        features, _ = module(images, mask)

        assert not _covered(features)[:, :, 4:].any()

    def test_features_train_the_blocks_that_run_them(self) -> None:
        encoder = _encoder()
        module = _centred(encoder)
        images = _images()
        encoder(images)

        features, _ = module(images)
        features.sum().backward()

        for block in BLOCKS:
            grad = encoder.encoder.layer[block].mlp.fc1.weight.grad
            assert grad is not None and bool(grad.abs().sum() > 0)
        assert module.scorer.weight.grad is None

    def test_patch_must_hold_whole_fine_cells(self) -> None:
        with pytest.raises(ValueError, match="whole fine-map cells per token"):
            PartTokens(HIDDEN, OUT, BLOCKS, 6, fine_stride=4, tile=2, centred=True)


class TestDecoderAttentionMap:
    """``dam``: the decoder's face and hand keypoint sampling added to the scorer's targets (Sparse DETR)."""

    def test_weights_land_on_the_sampled_token(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)
        module.start_dam((2, 2), 3, torch.tensor([1, 2]), 1, 1)
        locations = torch.zeros(1, 3, 1, 1, 1, 2)
        locations[0, :, 0, 0, 0] = torch.tensor([0.75, 0.75])  # token (1, 1)
        locations[0, 0, 0, 0, 0] = torch.tensor([0.25, 0.25])  # keypoint 0: not a part keypoint

        module.record_dam(locations, torch.ones(1, 3, 1, 1))

        assert module.pop_dam().tolist() == [[[0.0, 0.0], [0.0, 2.0]]]

    def test_layers_are_summed(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)
        module.start_dam((2, 2), 1, torch.tensor([0]), 1, 1)
        locations = torch.full((1, 1, 1, 1, 1, 2), 0.25)

        module.record_dam(locations, torch.ones(1, 1, 1, 1))
        module.record_dam(locations, torch.ones(1, 1, 1, 1))

        assert module.pop_dam()[0, 0, 0].item() == 2.0

    def test_only_the_first_query_group_is_read(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)
        module.start_dam((2, 2), 1, torch.tensor([0]), 2, 1)
        locations = torch.zeros(1, 2, 1, 1, 1, 2)
        locations[0, 0] = 0.25  # group 0: token (0, 0)
        locations[0, 1] = 0.75  # group 1: token (1, 1)

        module.record_dam(locations, torch.ones(1, 2, 1, 1))

        assert module.pop_dam().tolist() == [[[1.0, 0.0], [0.0, 0.0]]]

    def test_calls_of_another_length_are_ignored(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)
        module.start_dam((2, 2), 3, torch.tensor([0]), 1, 2)

        module.record_dam(torch.full((1, 3, 1, 1, 1, 2), 0.25), torch.ones(1, 3, 1, 1))  # a part unit's pass

        assert module.pop_dam() is None

    def test_nothing_is_recorded_without_a_start(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)

        module.record_dam(torch.full((1, 1, 1, 1, 1, 2), 0.25), torch.ones(1, 1, 1, 1))

        assert module.pop_dam() is None

    def test_points_outside_the_map_are_dropped(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)
        module.start_dam((2, 2), 1, torch.tensor([0]), 1, 1)

        module.record_dam(torch.full((1, 1, 1, 1, 1, 2), 1.5), torch.ones(1, 1, 1, 1))

        assert not module.pop_dam().any()

    def test_pop_stops_recording(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, dam=True)
        module.start_dam((2, 2), 1, torch.tensor([0]), 1, 1)
        module.pop_dam()

        module.record_dam(torch.full((1, 1, 1, 1, 1, 2), 0.25), torch.ones(1, 1, 1, 1))

        assert module.pop_dam() is None

    def test_targets_gain_the_tiles_share_of_the_most_sampled_tokens(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, num_tiles=1, tile=2, dam=True)
        targets = torch.zeros(1, 4, 4)
        dam = torch.arange(16.0).reshape(1, 4, 4)

        result = module.dam_targets(targets, dam)

        # 1 tile of 2 x 2 tokens of 16: the 4 most sampled tokens.
        expected = torch.zeros(1, 4, 4)
        expected[0, 3] = 1.0
        torch.testing.assert_close(result, expected)

    def test_part_box_targets_stay(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, num_tiles=1, tile=1, dam=True)
        targets = torch.zeros(1, 2, 2)
        targets[0, 0, 0] = 1.0

        result = module.dam_targets(targets, torch.tensor([[[0.0, 0.0], [0.0, 5.0]]]))

        assert result.tolist() == [[[1.0, 0.0], [0.0, 1.0]]]

    def test_unsampled_and_padded_tokens_are_not_added(self) -> None:
        module = PartTokens(HIDDEN, OUT, BLOCKS, PATCH, fine_stride=4, num_tiles=4, tile=1, dam=True)
        targets = torch.tensor([[[0.0, 0.0], [0.0, -1.0]]])

        result = module.dam_targets(targets, torch.tensor([[[3.0, 0.0], [0.0, 9.0]]]))

        assert result.tolist() == [[[1.0, 0.0], [0.0, -1.0]]]


class TestSamplingHook:
    """``MSDeformAttn.sampling_hook``: sees the sampling points and weights, changes nothing."""

    def test_hook_sees_points_and_weights_and_output_is_unchanged(self) -> None:
        torch.manual_seed(0)
        attention = MSDeformAttn(d_model=16, n_levels=1, n_heads=2, n_points=2).eval()
        query = torch.randn(1, 3, 16)
        reference = torch.rand(1, 3, 1, 2)
        value = torch.randn(1, 16, 16)
        shapes = torch.tensor([[4, 4]])
        start = torch.tensor([0])
        seen: list[tuple[torch.Size, torch.Size]] = []
        before = attention(query, reference, value, shapes, start, None)

        attention.sampling_hook = lambda points, weights: seen.append((points.shape, weights.shape))
        after = attention(query, reference, value, shapes, start, None)

        torch.testing.assert_close(after, before)
        assert seen == [(torch.Size([1, 3, 2, 1, 2, 2]), torch.Size([1, 3, 2, 2]))]


class TestPartTokenTargets:
    """The scorer's per-token targets."""

    def test_tokens_inside_a_part_box_are_one(self) -> None:
        keypoints = torch.zeros(1, 4, 3)
        keypoints[0, 2] = torch.tensor([0.30, 0.55, 2.0])
        keypoints[0, 3] = torch.tensor([0.55, 0.70, 2.0])

        result = part_token_targets([{"keypoints": keypoints}], [(2, 4)], None, 12, (4, 4))

        expected = torch.zeros(1, 4, 4)
        expected[0, 2, 1:3] = 1.0
        torch.testing.assert_close(result, expected)

    def test_keypoints_outside_the_parts_are_ignored(self) -> None:
        keypoints = torch.zeros(1, 4, 3)
        keypoints[0, 0] = torch.tensor([0.5, 0.5, 2.0])

        result = part_token_targets([{"keypoints": keypoints}], [(2, 4)], None, 12, (4, 4))

        assert not result.any()

    def test_padding_is_minus_one_and_boxes_use_the_valid_size(self) -> None:
        keypoints = torch.zeros(1, 4, 3)
        keypoints[0, 2] = torch.tensor([0.9, 0.9, 2.0])  # of the valid 24 x 24 px: token (1, 1)
        mask = torch.ones(1, 48, 48, dtype=torch.bool)
        mask[:, :24, :24] = False

        result = part_token_targets([{"keypoints": keypoints}], [(2, 4)], mask, 12, (4, 4))

        assert result[0, 1, 1] == 1.0
        assert (result[0, 2:] == -1.0).all() and (result[0, :, 2:] == -1.0).all()
        assert result[0, 0, 0] == 0.0

    def test_image_without_instances_is_all_zero(self) -> None:
        result = part_token_targets([{"keypoints": torch.zeros(0, 4, 3)}], [(2, 4)], None, 12, (4, 4))

        assert not result.any()


class TestConfig:
    """``keypoint_part_tokens`` needs the pieces it adds to."""

    def test_part_tokens_need_part_regions_and_the_fine_map(self) -> None:
        with pytest.raises(ValueError, match="keypoint_part_tokens needs"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_part_tokens=[3, 4, 5])

    @pytest.mark.parametrize("option", ["keypoint_part_token_centred", "keypoint_part_token_dam"])
    def test_centred_and_dam_need_part_tokens(self, option: str) -> None:
        with pytest.raises(ValueError, match="need keypoint_part_tokens"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, **{option: True})

    def test_tile_size_is_set_by_the_config_and_reaches_the_model_args(self) -> None:
        from rfdetr._namespace import _MC_NAMESPACE_FIELDS  # noqa: PLC0415
        config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            keypoint_part_regions=[[23, 91], [91, 112], [112, 133]],
            keypoint_fine_stride=4,
            keypoint_part_tokens=[3, 4, 5],
            keypoint_part_token_tile=6,
        )
        assert config.keypoint_part_token_tile == 6
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None).keypoint_part_token_tile == 4
        assert "keypoint_part_token_tile" in _MC_NAMESPACE_FIELDS

    def test_token_regions_need_part_tokens(self) -> None:
        with pytest.raises(ValueError, match="keypoint_part_token_regions needs keypoint_part_tokens"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_part_token_regions=[[23, 91]])

    def test_token_regions_must_be_part_regions(self) -> None:
        with pytest.raises(ValueError, match="must be part regions"):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None,
                keypoint_part_regions=[[23, 91], [91, 112], [112, 133]],
                keypoint_fine_stride=4,
                keypoint_part_tokens=[3, 4, 5],
                keypoint_part_token_regions=[[17, 20]],
            )

    def test_token_regions_subset_is_accepted(self) -> None:
        """Feet as part regions, the scorer on face and hands only."""
        config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            keypoint_part_regions=[[17, 20], [20, 23], [23, 91], [91, 112], [112, 133]],
            keypoint_fine_stride=4,
            keypoint_part_tokens=[3, 4, 5],
            keypoint_part_token_regions=[[23, 91], [91, 112], [112, 133]],
        )

        assert config.keypoint_part_token_regions == [[23, 91], [91, 112], [112, 133]]
