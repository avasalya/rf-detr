# ------------------------------------------------------------------------
# COMET3D: AnyUp keys from the encoder's last map in the keypoint fine map
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``keypoint_fine_anyup_keys="encoder"`` (the comet2d_anyup_dino_r1272 run).

AnyUp ("AnyUp: Universal Feature Upsampling", ICLR 2026, https://arxiv.org/abs/2510.12764) builds its keys from the
encoder's last map, the features it was trained on; one set of attention weights upsamples A (that map, added
through a zero convolution) and B (the keypoint map, gated into the bilinear resize).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from rfdetr._namespace import _MC_NAMESPACE_FIELDS, _namespace_from_configs
from rfdetr.config import RFDETRKeypointPreviewConfig, TrainConfig
from rfdetr.models import build_model
from rfdetr.models.anyup.model import AnyUp
from rfdetr.models.anyup_window import WindowCrossAttentionBlock, anyup_upsample, use_window_attention
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersBackbone
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.part_fine_map import PartFineMap
from rfdetr.training.param_groups import get_param_dict
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
from tests.models.test_kp_fine_map import KEYPOINT_TOKENS, _inputs, _transformer

HIDDEN = 16
KEY_DIM = 24  # channels of the encoder map in these tests (DINOv2-S: 384)
IMAGE = 48
GRID = 4


def _anyup(seed: int = 0) -> AnyUp:
    """AnyUp with the window block, random weights, eval mode.

    Examples:
        >>> isinstance(_anyup().cross_decode, WindowCrossAttentionBlock)
        True
    """
    torch.manual_seed(seed)
    anyup = AnyUp()  # type: ignore[no-untyped-call]
    use_window_attention(anyup)
    return anyup.eval()


def _module(seed: int = 0, **overrides: Any) -> PartFineMap:
    """Stride-4 fine map with frozen AnyUp, the gate and encoder keys, in eval mode.

    Examples:
        >>> _module().anyup_key_dim
        24
    """
    torch.manual_seed(seed)
    arguments: dict[str, Any] = dict(anyup=True, anyup_frozen=True, anyup_gated=True, anyup_key_dim=KEY_DIM)
    arguments.update(overrides)
    return PartFineMap(HIDDEN, 4, inplanes=4, **arguments).eval()


def _maps() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(image, semantic, keys)``: two 48 px images, their 4 x 4 keypoint maps and 4 x 4 encoder maps.

    Examples:
        >>> [tuple(t.shape) for t in _maps()]
        [(2, 3, 48, 48), (2, 16, 4, 4), (2, 24, 4, 4)]
    """
    torch.manual_seed(1)
    return (
        torch.randn(2, 3, IMAGE, IMAGE),
        torch.randn(2, HIDDEN, GRID, GRID),
        torch.randn(2, KEY_DIM, GRID, GRID),
    )


class TestAnyUpUpsample:
    """``anyup_upsample``: keys from one map, the same weights applied to other maps."""

    def test_values_equal_to_the_keys_is_the_paper_forward(self) -> None:
        anyup = _anyup()
        image, _, keys = _maps()
        with torch.no_grad():
            ours = anyup_upsample(anyup, image, keys, keys, (12, 12))
            paper = anyup(image, keys, output_size=(12, 12))
        torch.testing.assert_close(ours, paper, atol=1e-5, rtol=1e-4)

    def test_concatenated_values_are_upsampled_one_by_one(self) -> None:
        """One pass over [A, B] gives the passes over A and over B (the same weights mix every channel)."""
        anyup = _anyup()
        image, semantic, keys = _maps()
        with torch.no_grad():
            both = anyup_upsample(anyup, image, keys, torch.cat([keys, semantic], 1), (12, 12))
            only_a = anyup_upsample(anyup, image, keys, keys, (12, 12))
            only_b = anyup_upsample(anyup, image, keys, semantic, (12, 12))
        torch.testing.assert_close(both, torch.cat([only_a, only_b], 1), atol=1e-5, rtol=1e-4)

    def test_values_follow_the_keys_not_the_values(self) -> None:
        """Changing the key map changes how B is mixed; B alone does not set the weights."""
        anyup = _anyup()
        image, semantic, keys = _maps()
        with torch.no_grad():
            before = anyup_upsample(anyup, image, keys, semantic, (12, 12))
            after = anyup_upsample(anyup, image, keys * 3.0 + 1.0, semantic, (12, 12))
        assert not torch.allclose(before, after)

    def test_feature_unification_runs_one_image_at_a_time(self) -> None:
        """The [B, 128 * C, h, w] tensor of the feature unification stays below 2**31 elements per call."""
        anyup = _anyup()
        image, _, keys = _maps()
        batches: list[int] = []
        hook = anyup.key_features_encoder[0].register_forward_hook(
            lambda module, args, output: batches.append(args[0].shape[0])
        )
        with torch.no_grad():
            anyup_upsample(anyup, image, keys, keys, (12, 12))
        hook.remove()
        assert batches == [1] * keys.shape[0]

    @staticmethod
    def _key_grads(checkpoint_keys: bool) -> list[torch.Tensor]:
        """Output and the gradient of the key map, with or without recomputing the feature unification.

        Examples:
            >>> len(TestAnyUpUpsample._key_grads(False))
            2
        """
        anyup = _anyup()
        image, semantic, keys = _maps()
        keys = keys.clone().requires_grad_(True)
        out = anyup_upsample(anyup, image, keys, torch.cat([keys, semantic], 1), (12, 12), checkpoint_keys)
        out.square().sum().backward()
        assert keys.grad is not None
        return [out.detach(), keys.grad]

    def test_recomputed_keys_give_the_same_output_and_gradients(self) -> None:
        for plain, recomputed in zip(self._key_grads(False), self._key_grads(True)):
            torch.testing.assert_close(plain, recomputed, atol=1e-6, rtol=1e-5)

    def test_values_on_another_grid_are_refused(self) -> None:
        anyup = _anyup()
        image, _, keys = _maps()
        with pytest.raises(ValueError, match="values"):
            anyup_upsample(anyup, image, keys, torch.randn(2, 4, 3, 3), (12, 12))


class TestCheckpointedChunks:
    """``checkpoint_chunks``: same output and gradients, chunks recomputed in the backward pass."""

    @staticmethod
    def _run(checkpoint: bool) -> list[torch.Tensor]:
        """Output and the gradients of q, k, v of one window block, with or without recomputation.

        Examples:
            >>> len(TestCheckpointedChunks._run(False))
            4
        """
        torch.manual_seed(3)
        block = WindowCrossAttentionBlock(128, 4, window_ratio=0.2)
        block.checkpoint_chunks = checkpoint
        torch.manual_seed(4)
        q = torch.randn(2, 128, 24, 24, requires_grad=True)
        k = torch.randn(2, 128, 8, 8, requires_grad=True)
        v = torch.randn(2, 16, 8, 8, requires_grad=True)
        out = block(q, k, v, q_chunk_size=100)
        out.square().sum().backward()
        assert q.grad is not None and k.grad is not None and v.grad is not None
        return [out.detach(), q.grad, k.grad, v.grad]

    def test_same_output_and_gradients(self) -> None:
        for ours, plain in zip(self._run(True), self._run(False)):
            torch.testing.assert_close(ours, plain, atol=1e-5, rtol=1e-4)

    def test_off_by_default(self) -> None:
        assert not WindowCrossAttentionBlock(128, 4, window_ratio=0.1).checkpoint_chunks

    def test_runs_without_gradients(self) -> None:
        torch.manual_seed(3)
        block = WindowCrossAttentionBlock(128, 4, window_ratio=0.2)
        block.checkpoint_chunks = True
        with torch.no_grad():
            out = block(torch.randn(1, 128, 12, 12), torch.randn(1, 128, 4, 4), torch.randn(1, 8, 4, 4))
        assert tuple(out.shape) == (1, 8, 12, 12)


class TestFineMapEncoderKeys:
    """The fine map with encoder keys: zero start, both value maps, gradients."""

    def test_zero_conv_starts_at_zero(self) -> None:
        conv = _module().anyup_zero_conv
        assert conv is not None and conv.weight.shape == (HIDDEN, KEY_DIM, 1, 1)
        assert not conv.weight.any() and conv.bias is not None and not conv.bias.any()

    def test_feature_unification_is_recomputed(self) -> None:
        assert _module().anyup_checkpoint_keys

    def test_window_block_recomputes_chunks(self) -> None:
        anyup = _module().anyup
        assert anyup is not None and isinstance(anyup.cross_decode, WindowCrossAttentionBlock)
        assert anyup.cross_decode.checkpoint_chunks

    def test_start_state_is_the_bilinear_fine_map(self) -> None:
        """Gate 0 and zero conv 0: the output is the plain fine map (bilinear) with the same stem and fuse."""
        module = _module()
        plain = PartFineMap(HIDDEN, 4, inplanes=4).eval()
        plain.load_state_dict({k: v for k, v in module.state_dict().items() if k in plain.state_dict()})
        image, semantic, keys = _maps()
        with torch.no_grad():
            torch.testing.assert_close(module(image, semantic, keys), plain(image, semantic))

    def test_gate_one_gives_b(self) -> None:
        """Gate 1, zero conv 0: the semantic channels are B, the keypoint map mixed by the encoder-key weights."""
        module = _module()
        assert module.anyup is not None and module.anyup_gate is not None
        with torch.no_grad():
            module.anyup_gate.fill_(1.0)
        image, semantic, keys = _maps()
        size = module.output_size((IMAGE, IMAGE))
        with torch.no_grad():
            b = anyup_upsample(module.anyup, image, keys, semantic, size)
            expected = module.fuse(torch.cat([b, module.stem(image)], 1))
            torch.testing.assert_close(module(image, semantic, keys), expected, atol=1e-5, rtol=1e-4)

    def test_zero_conv_adds_a(self) -> None:
        """Gate 0, zero conv W: the semantic channels are bilinear + W A, A the encoder map mixed by the weights."""
        module = _module()
        assert module.anyup is not None and module.anyup_zero_conv is not None
        torch.manual_seed(7)
        with torch.no_grad():
            module.anyup_zero_conv.weight.normal_()
            module.anyup_zero_conv.bias.normal_()
        image, semantic, keys = _maps()
        size = module.output_size((IMAGE, IMAGE))
        with torch.no_grad():
            a = anyup_upsample(module.anyup, image, keys, keys, size)
            bilinear = F.interpolate(semantic, size=size, mode="bilinear", align_corners=False)
            resized = bilinear + module.anyup_zero_conv(a)
            expected = module.fuse(torch.cat([resized, module.stem(image)], 1))
            torch.testing.assert_close(module(image, semantic, keys), expected, atol=1e-5, rtol=1e-4)

    def test_start_gradients_reach_the_gate_and_the_zero_conv_only(self) -> None:
        """At the start the gate and the zero conv get a gradient; the keys get none (both paths start at 0)."""
        module = _module().train()
        image, semantic, keys = _maps()
        keys.requires_grad_(True)
        module(image, semantic, keys).square().sum().backward()
        assert module.anyup_gate is not None and module.anyup_gate.grad is not None
        assert module.anyup_zero_conv is not None and module.anyup_zero_conv.weight.grad is not None
        assert bool(module.anyup_gate.grad.abs().sum() > 0)
        assert bool(module.anyup_zero_conv.weight.grad.abs().sum() > 0)
        assert keys.grad is None or not keys.grad.any()

    def test_open_gate_passes_the_gradient_to_the_keys(self) -> None:
        """Once the gate is open the encoder map gets a gradient through AnyUp's keys; frozen AnyUp gets none."""
        module = _module().train()
        assert module.anyup_gate is not None and module.anyup is not None
        with torch.no_grad():
            module.anyup_gate.fill_(0.5)
        image, semantic, keys = _maps()
        keys.requires_grad_(True)
        module(image, semantic, keys).square().sum().backward()
        assert keys.grad is not None and bool(keys.grad.abs().sum() > 0)
        assert all(p.grad is None for p in module.anyup.parameters())

    def test_export_mode_gives_the_same_map(self) -> None:
        module = _module()
        assert module.anyup_gate is not None
        with torch.no_grad():
            module.anyup_gate.fill_(0.5)
        image, semantic, keys = _maps()
        with torch.no_grad():
            eager = module(image, semantic, keys)
            module.export()
            torch.testing.assert_close(module(image, semantic, keys), eager)

    def test_keys_are_needed(self) -> None:
        image, semantic, _ = _maps()
        with pytest.raises(ValueError, match="keys are needed"):
            _module()(image, semantic)

    def test_keys_only_with_encoder_keys(self) -> None:
        image, semantic, keys = _maps()
        with pytest.raises(ValueError, match="keys are needed"):
            _module(anyup_key_dim=None)(image, semantic, keys)

    def test_needs_the_gate(self) -> None:
        with pytest.raises(ValueError, match="anyup_key_dim needs anyup_gated"):
            _module(anyup_gated=False)

    def test_off_by_default(self) -> None:
        module = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_gated=True)
        assert module.anyup_key_dim is None and module.anyup_zero_conv is None


class TestBackboneEncoderMap:
    """The backbone hands its last encoder map to one reader."""

    def test_pop_returns_and_clears(self) -> None:
        holder = SimpleNamespace(last_encoder_map=torch.ones(1))
        assert torch.equal(Backbone.pop_last_encoder_map(holder), torch.ones(1))  # type: ignore[arg-type]
        assert holder.last_encoder_map is None

    def test_pop_without_a_map_is_an_error(self) -> None:
        with pytest.raises(RuntimeError, match="no encoder map kept"):
            Backbone.pop_last_encoder_map(SimpleNamespace(last_encoder_map=None))  # type: ignore[arg-type]

    def test_off_by_default(self) -> None:
        assert not Backbone.keep_last_encoder_map


class TestTransformerEncoderKeys:
    """In the transformer: the keys reach the fine map."""

    def test_key_dim_reaches_the_fine_map(self) -> None:
        fine = _transformer(4, keypoint_fine_anyup=True, keypoint_fine_anyup_gated=True,
                            keypoint_fine_anyup_key_dim=KEY_DIM)
        assert fine.kp_fine_map is not None and fine.kp_fine_map.anyup_key_dim == KEY_DIM

    def test_keys_change_the_keypoint_tokens_once_the_gate_is_open(self) -> None:
        torch.manual_seed(0)
        fine = _transformer(4, keypoint_fine_anyup=True, keypoint_fine_anyup_gated=True,
                            keypoint_fine_anyup_key_dim=KEY_DIM)
        assert fine.kp_fine_map is not None and fine.kp_fine_map.anyup_gate is not None
        with torch.no_grad():
            fine.kp_fine_map.anyup_gate.fill_(1.0)
        arguments, keywords = _inputs()
        grid = arguments[0][0].shape[-2:]
        torch.manual_seed(2)
        keys = torch.randn(2, KEY_DIM, *grid)
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, kp_fine_keys=keys, **keywords)[KEYPOINT_TOKENS]
            after = fine(*arguments, cross_attn_srcs=None, kp_fine_keys=keys * 3.0 + 1.0, **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after, before)


@pytest.fixture
def keypoint_model_and_args(monkeypatch: pytest.MonkeyPatch) -> tuple[LWDETR, Any]:
    """A keypoint LWDETR with the stride-4 fine map and AnyUp keys from the encoder, no pretrained weights.

    Examples:
        >>> keypoint_model_and_args(pytest.MonkeyPatch())  # doctest: +SKIP
    """
    monkeypatch.setattr(
        WindowedDinov2WithRegistersBackbone,
        "from_pretrained",
        classmethod(lambda cls, name, config: cls(config)),
    )
    args = _namespace_from_configs(
        RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            resolution=96,
            positional_encoding_size=8,
            keypoint_fine_stride=4,
            keypoint_fine_anyup=True,
            keypoint_fine_anyup_frozen=True,
            keypoint_fine_anyup_window=0.2,
            keypoint_fine_anyup_gated=True,
            keypoint_fine_anyup_keys="encoder",
        ),
        TrainConfig(dataset_dir=".", output_dir=".", lr_anyup_gate=3.2e-4),
    )
    return build_model(args), args


class TestModelEncoderKeys:
    """The built model: backbone keeps its last map, the fine map reads it, the gate gets its own LR."""

    def test_builder_sets_the_encoder_width(self, keypoint_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = keypoint_model_and_args
        assert model.backbone[0].keep_last_encoder_map
        assert model.transformer.kp_fine_map.anyup_key_dim == 384  # DINOv2-S

    def test_forward_reads_and_clears_the_map(self, keypoint_model_and_args: tuple[LWDETR, Any]) -> None:
        model, _ = keypoint_model_and_args
        model.eval()
        torch.manual_seed(0)
        samples = nested_tensor_from_tensor_list([torch.randn(3, 96, 96), torch.randn(3, 96, 96)])
        with torch.no_grad():
            out = model(samples)
        assert "pred_keypoints" in out
        assert model.backbone[0].last_encoder_map is None

    def test_gate_gets_its_own_lr(self, keypoint_model_and_args: tuple[LWDETR, Any]) -> None:
        model, args = keypoint_model_and_args
        gate = model.transformer.kp_fine_map.anyup_gate
        groups = get_param_dict(args, model)
        gate_groups = [g for g in groups if any(p is gate for p in g["params"])]
        assert len(gate_groups) == 1 and gate_groups[0]["lr"] == pytest.approx(3.2e-4)
        assert len(gate_groups[0]["params"]) == 1

    def test_zero_conv_keeps_the_fine_map_lr(self, keypoint_model_and_args: tuple[LWDETR, Any]) -> None:
        model, args = keypoint_model_and_args
        conv = model.transformer.kp_fine_map.anyup_zero_conv.weight
        groups = get_param_dict(args, model)
        assert [g["lr"] for g in groups if any(p is conv for p in g["params"])] == [pytest.approx(args.lr)]

    def test_gate_lr_without_a_gate_is_refused(self, keypoint_model_and_args: tuple[LWDETR, Any]) -> None:
        model, args = keypoint_model_and_args
        model.transformer.kp_fine_map.anyup_gate = None
        with pytest.raises(ValueError, match="lr_anyup_gate is set"):
            get_param_dict(args, model)


class TestConfigEncoderKeys:
    """Config: the switch, its requirement and the gate LR."""

    def test_map_by_default(self) -> None:
        assert RFDETRKeypointPreviewConfig(pretrain_weights=None).keypoint_fine_anyup_keys == "map"

    def test_encoder_needs_the_gate(self) -> None:
        with pytest.raises(ValueError, match='keypoint_fine_anyup_keys="encoder" needs keypoint_fine_anyup_gated'):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None, keypoint_fine_stride=4, keypoint_fine_anyup=True, keypoint_fine_anyup_keys="encoder"
            )

    def test_reaches_the_model_builder(self) -> None:
        assert "keypoint_fine_anyup_keys" in set(_MC_NAMESPACE_FIELDS)

    def test_gate_lr_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            TrainConfig(dataset_dir=".", output_dir=".", lr_anyup_gate=0.0)

    def test_gate_lr_off_by_default(self) -> None:
        assert TrainConfig(dataset_dir=".", output_dir=".").lr_anyup_gate is None
