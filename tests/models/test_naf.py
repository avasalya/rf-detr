# ------------------------------------------------------------------------
# COMET3D: NAF feature upsampling for RF-DETR keypoints
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``ModelConfig.keypoint_naf``: the NAF re-implementation, and the keypoint read that uses its finer map."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.heads.naf import NAF, neighborhood_attention, neighborhood_index
from rfdetr.models.transformer import Transformer


def _window_start(index: int, length: int, kernel_size: int, dilation: int) -> int:
    """First position of a dilated neighborhood window, as the ``natten`` extension places it.

    Examples:
        >>> _window_start(0, 12, 3, 1), _window_start(11, 12, 3, 1), _window_start(5, 12, 3, 1)
        (0, 9, 4)
        >>> _window_start(1, 12, 3, 2), _window_start(11, 12, 3, 2)
        (1, 7)
    """
    half = kernel_size // 2
    if dilation <= 1:
        start = max(index - half, 0)
        if index + half >= length:
            start += length - index - half - 1
        return start
    first = index - half * dilation
    if first < 0:
        return index % dilation
    if index + half * dilation >= length:
        remainder = index % dilation
        whole = (length // dilation) * dilation
        rest = length - whole
        if remainder < rest:
            return length - rest + remainder - 2 * half * dilation
        return whole + remainder - kernel_size * dilation
    return first


def _reference_attention(queries: Tensor, keys: Tensor, values: Tensor, num_heads: int, kernel_size: int) -> Tensor:
    """Loop form of NAF's attention: keys / values nearest-upsampled, then dilated neighborhood attention per pixel.

    Examples:
        >>> q, k, v = torch.zeros(1, 2, 6, 6), torch.zeros(1, 2, 3, 3), torch.ones(1, 2, 3, 3)
        >>> bool(torch.allclose(_reference_attention(q, k, v, num_heads=1, kernel_size=3), torch.ones(1, 2, 6, 6)))
        True
    """
    batch, channels, out_h, out_w = queries.shape
    height, width = keys.shape[-2:]
    dil_h, dil_w = out_h // height, out_w // width
    up_keys = keys.repeat_interleave(dil_h, dim=2).repeat_interleave(dil_w, dim=3)
    up_values = values.repeat_interleave(dil_h, dim=2).repeat_interleave(dil_w, dim=3)
    head_dim, value_dim = channels // num_heads, values.shape[1] // num_heads
    out = torch.zeros(batch, values.shape[1], out_h, out_w, dtype=values.dtype)
    for y in range(out_h):
        rows = [_window_start(y, out_h, kernel_size, dil_h) + step * dil_h for step in range(kernel_size)]
        for x in range(out_w):
            cols = [_window_start(x, out_w, kernel_size, dil_w) + step * dil_w for step in range(kernel_size)]
            for head in range(num_heads):
                query = queries[:, head * head_dim : (head + 1) * head_dim, y, x]  # [B, d]
                key = up_keys[:, head * head_dim : (head + 1) * head_dim][:, :, rows][:, :, :, cols].flatten(2)
                value = up_values[:, head * value_dim : (head + 1) * value_dim][:, :, rows][:, :, :, cols].flatten(2)
                weights = (torch.einsum("bd,bdk->bk", query, key) * head_dim**-0.5).softmax(dim=-1)
                out[:, head * value_dim : (head + 1) * value_dim, y, x] = torch.einsum("bk,bvk->bv", weights, value)
    return out


def _keypoint_transformer(num_layers: int = 1) -> Transformer:
    """Small GroupPose transformer whose keypoint tokens read their own single-level map.

    Examples:
        >>> _keypoint_transformer().dual_projector_kp_only
        True
    """
    torch.manual_seed(0)
    transformer = Transformer(
        d_model=16,
        num_queries=6,
        num_decoder_layers=num_layers,
        sa_nhead=4,
        ca_nhead=4,
        num_feature_levels=1,
        dec_n_points=2,
        return_intermediate_dec=True,
        lite_refpoint_refine=True,
        two_stage=True,
        use_grouppose_keypoints=True,
        num_keypoints_per_class=[17],
        dual_projector_kp_only=True,
    )
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(16, 2)])
    transformer.enc_out_bbox_embed = nn.ModuleList([nn.Linear(16, 4)])
    return transformer.eval()


def _keypoint_states(transformer: Transformer, fine: Tensor | None, start: int = 0, padded: bool = False) -> Tensor:
    """Decoder keypoint states ``[L, B, N, K, C]`` of a fixed random input, with or without the finer map.

    Examples:
        >>> _keypoint_states(_keypoint_transformer(), None).shape
        torch.Size([1, 2, 6, 17, 16])
    """
    generator = torch.Generator().manual_seed(1)
    srcs = [torch.randn(2, 16, 4, 4, generator=generator)]
    masks = [torch.zeros(2, 4, 4, dtype=torch.bool)]
    if padded:
        masks[0][1, :, 3:] = True
    pos = [torch.randn(2, 16, 4, 4, generator=generator)]
    refpoints = torch.rand(6, 4, generator=generator)
    query_feat = torch.randn(6, 16, generator=generator)
    cross = [torch.randn(2, 16, 4, 4, generator=generator)]
    outputs = transformer(
        srcs, masks, pos, refpoints, query_feat, cross_attn_srcs=cross, kp_fine_src=fine, kp_fine_start=start
    )
    return outputs[4]


def _fine_map(scale: int = 3) -> Tensor:
    """Random finer keypoint map for :func:`_keypoint_states` (4 x 4 cells times ``scale``).

    Examples:
        >>> _fine_map().shape
        torch.Size([2, 16, 12, 12])
    """
    return torch.randn(2, 16, 4 * scale, 4 * scale, generator=torch.Generator().manual_seed(2))


class TestNeighborhood:
    """The gather-based attention equals the per-pixel dilated neighborhood attention."""

    @pytest.mark.parametrize(("size", "kernel_size", "dilation"), [(9, 9, 3), (12, 9, 2), (10, 3, 3), (11, 5, 1)])
    def test_index_matches_the_dilated_window_rule(self, size: int, kernel_size: int, dilation: int) -> None:
        index = neighborhood_index(size, size, kernel_size).view(size, size, kernel_size, kernel_size)
        for pixel in range(size * dilation):
            start = _window_start(pixel, size * dilation, kernel_size, dilation)
            cells = [(start + step * dilation) // dilation for step in range(kernel_size)]
            assert (index[pixel // dilation, 0, :, 0] // size).tolist() == cells
            assert (index[0, pixel // dilation, 0, :] % size).tolist() == cells

    @pytest.mark.parametrize(("height", "width", "scale", "kernel_size"), [(9, 10, 3, 9), (10, 9, 2, 9), (5, 6, 3, 3)])
    def test_attention_matches_the_loop_reference(self, height: int, width: int, scale: int, kernel_size: int) -> None:
        generator = torch.Generator().manual_seed(0)
        queries = torch.randn(2, 8, height * scale, width * scale, generator=generator, dtype=torch.float64)
        keys = torch.randn(2, 8, height, width, generator=generator, dtype=torch.float64)
        values = torch.randn(2, 12, height, width, generator=generator, dtype=torch.float64)
        out = neighborhood_attention(queries, keys, values, num_heads=4, kernel_size=kernel_size)
        reference = _reference_attention(queries, keys, values, num_heads=4, kernel_size=kernel_size)
        assert torch.allclose(out, reference, atol=1e-10)

    def test_output_is_an_average_of_the_features(self) -> None:
        generator = torch.Generator().manual_seed(0)
        queries, keys = torch.randn(1, 8, 27, 27, generator=generator), torch.randn(1, 8, 9, 9, generator=generator)
        values = torch.rand(1, 4, 9, 9, generator=generator)
        out = neighborhood_attention(queries, keys, values, num_heads=4, kernel_size=9)
        assert out.min() >= values.min() - 1e-6
        assert out.max() <= values.max() + 1e-6

    def test_rejects_a_non_integer_scale(self) -> None:
        with pytest.raises(ValueError, match="multiple of the feature size"):
            neighborhood_attention(torch.zeros(1, 4, 20, 20), torch.zeros(1, 4, 9, 9), torch.zeros(1, 4, 9, 9), 4, 9)

    def test_matches_natten(self) -> None:
        functional = pytest.importorskip("natten.functional")
        if not torch.cuda.is_available():
            pytest.skip("natten needs CUDA")
        generator = torch.Generator().manual_seed(0)
        queries = torch.randn(2, 64, 36, 30, generator=generator).cuda()
        keys = torch.randn(2, 64, 12, 10, generator=generator).cuda()
        values = torch.randn(2, 32, 12, 10, generator=generator).cuda()
        up_keys = keys.repeat_interleave(3, dim=2).repeat_interleave(3, dim=3)
        up_values = values.repeat_interleave(3, dim=2).repeat_interleave(3, dim=3)
        q = queries.view(2, 4, 16, 36, 30).permute(0, 1, 3, 4, 2)
        k = up_keys.view(2, 4, 16, 36, 30).permute(0, 1, 3, 4, 2)
        v = up_values.view(2, 4, 8, 36, 30).permute(0, 1, 3, 4, 2)
        weights = (functional.na2d_qk(q, k, kernel_size=9, dilation=3) * 16**-0.5).softmax(dim=-1)
        expected = (
            functional.na2d_av(weights, v, kernel_size=9, dilation=3).permute(0, 1, 4, 2, 3).reshape(2, 32, 36, 30)
        )
        out = neighborhood_attention(queries, keys, values, num_heads=4, kernel_size=9)
        assert torch.allclose(out, expected, atol=1e-4)


class TestNAF:
    """The module is frozen, matches the released weight layout, and passes gradients to the features."""

    def test_weight_names_match_the_release(self) -> None:
        names = set(NAF().state_dict())
        assert len(names) == 37
        assert {
            "image_encoder.encoder.0.weight",
            "image_encoder.encoder.2.conv2.bias",
            "image_encoder.sem_encoder.1.norm1.weight",
            "image_encoder.sem_encoder.2.conv1.weight",
            "image_encoder.rope.periods",
        } <= names

    def test_weight_shapes_match_the_release(self) -> None:
        state = NAF().state_dict()
        assert state["image_encoder.encoder.0.weight"].shape == (128, 3, 1, 1)
        assert state["image_encoder.sem_encoder.0.weight"].shape == (128, 3, 3, 3)
        assert state["image_encoder.sem_encoder.2.conv2.weight"].shape == (128, 128, 3, 3)
        assert state["image_encoder.rope.periods"].shape == (16,)

    def test_rope_periods_match_the_release_formula(self) -> None:
        periods = NAF().image_encoder.rope.periods
        assert torch.allclose(periods, 100.0 ** (2 * torch.arange(16) / 32))

    def test_frozen_and_stays_in_eval_mode(self) -> None:
        naf = NAF()
        naf.train()
        assert not naf.training
        assert not any(parameter.requires_grad for parameter in naf.parameters())

    def test_gradient_reaches_the_features_only(self) -> None:
        naf = NAF(scale=2)
        features = torch.randn(1, 8, 9, 9, requires_grad=True)
        image = torch.randn(1, 3, 72, 72, requires_grad=True)
        naf(image, features).sum().backward()
        assert features.grad is not None and features.grad.abs().sum() > 0
        assert image.grad is None

    @pytest.mark.parametrize("guide_factor", [1, 2, 4])
    def test_output_size_is_scale_times_the_features(self, guide_factor: int) -> None:
        naf = NAF(scale=3, guide_factor=guide_factor)
        assert naf(torch.randn(2, 3, 120, 108), torch.randn(2, 8, 10, 9)).shape == (2, 8, 30, 27)

    def test_missing_weights_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="NAF weights not found"):
            NAF(weights=tmp_path / "naf_release.pth")

    def test_loads_a_saved_state(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        source = NAF()
        torch.save(source.state_dict(), tmp_path / "naf.pth")
        loaded = NAF(weights=tmp_path / "naf.pth")
        image, features = torch.randn(1, 3, 72, 72), torch.randn(1, 8, 9, 9)
        assert torch.equal(loaded(image, features), source(image, features))


class TestKeypointRead:
    """Tokens from ``start_index`` on read the finer map; the others keep their read."""

    def test_tokens_below_start_keep_their_read(self) -> None:
        transformer = _keypoint_transformer()
        base = _keypoint_states(transformer, None)
        fine = _keypoint_states(transformer, _fine_map(), start=5)
        assert torch.allclose(fine[:, :, :, :5], base[:, :, :, :5], atol=1e-6)

    def test_tokens_from_start_read_the_fine_map(self) -> None:
        transformer = _keypoint_transformer()
        base = _keypoint_states(transformer, None)
        fine = _keypoint_states(transformer, _fine_map(), start=5)
        assert not torch.allclose(fine[:, :, :, 5:], base[:, :, :, 5:], atol=1e-4)

    def test_start_zero_moves_every_token(self) -> None:
        transformer = _keypoint_transformer()
        base = _keypoint_states(transformer, None)
        fine = _keypoint_states(transformer, _fine_map(), start=0)
        assert not torch.allclose(fine[:, :, :, :5], base[:, :, :, :5], atol=1e-4)

    def test_fine_map_changes_the_result(self) -> None:
        transformer = _keypoint_transformer()
        first = _keypoint_states(transformer, _fine_map(), start=5)
        second = _keypoint_states(transformer, _fine_map() + 1.0, start=5)
        assert not torch.allclose(first, second, atol=1e-4)

    def test_later_layers_and_padding_run(self) -> None:
        states = _keypoint_states(_keypoint_transformer(num_layers=2), _fine_map(scale=2), start=5, padded=True)
        assert states.shape == (2, 2, 6, 17, 16)
        assert torch.isfinite(states).all()

    def test_gradient_reaches_the_fine_map(self) -> None:
        fine = _fine_map().requires_grad_(True)
        _keypoint_states(_keypoint_transformer(), fine, start=5).sum().backward()
        assert fine.grad is not None and fine.grad.abs().sum() > 0

    def test_start_outside_the_tokens_raises(self) -> None:
        with pytest.raises(ValueError, match="start_index 17 is outside"):
            _keypoint_states(_keypoint_transformer(), _fine_map(), start=17)

    def test_needs_the_second_projector(self) -> None:
        transformer = _keypoint_transformer()
        transformer.dual_projector_kp_only = False
        with pytest.raises(ValueError, match="dual_projector_kp_only"):
            _keypoint_states(transformer, _fine_map(), start=5)


class TestConfig:
    """``keypoint_naf`` is validated when the config is built."""

    def test_off_by_default(self) -> None:
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None).keypoint_naf == {}

    def test_accepts_the_grouppose_layout(self) -> None:
        options = {"weights": "naf_release.pth", "scale": 3, "start_index": 23, "guide_factor": 2}
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_naf=options).keypoint_naf == options

    def test_requires_weights(self) -> None:
        with pytest.raises(ValueError, match="requires 'weights'"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_naf={"scale": 3})

    def test_rejects_unknown_keys(self) -> None:
        with pytest.raises(ValueError, match="unknown keys"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_naf={"weights": "w.pth", "factor": 3})

    def test_rejects_other_decoders(self) -> None:
        with pytest.raises(ValueError, match="keypoint_decoder='grouppose'"):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None, keypoint_decoder="detrpose", keypoint_naf={"weights": "w.pth"}
            )

    def test_rejects_a_scale_below_one(self) -> None:
        with pytest.raises(ValueError, match="scale must be >= 1"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_naf={"weights": "w.pth", "scale": 0})
