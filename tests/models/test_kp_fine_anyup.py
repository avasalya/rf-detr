# ------------------------------------------------------------------------
# COMET3D: AnyUp as the upsampler of the keypoint fine map
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``keypoint_fine_anyup``: the paper's AnyUp, vendored unchanged, upsamples the fine map.

"AnyUp: Universal Feature Upsampling" (ICLR 2026, https://arxiv.org/abs/2510.12764,
https://github.com/wimmerth/anyup at commit 351807a9c4287368732cc247f26c7c81c9139af4).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import rfdetr.models.anyup as anyup_package
from rfdetr._namespace import _MC_NAMESPACE_FIELDS
from rfdetr.config import RFDETRKeypointPreviewConfig
from rfdetr.models.anyup.layers.attention import CrossAttentionBlock
from rfdetr.models.anyup.layers.attention.attention_masking import compute_attention_mask
from rfdetr.models.anyup.model import AnyUp
from rfdetr.models.anyup_window import WindowCrossAttentionBlock, use_window_attention, window_index
from rfdetr.models.part_fine_map import ANYUP_PAPER_WEIGHTS, PartFineMap
from rfdetr.models.weights import load_anyup_start_weights
from tests.models.test_kp_fine_map import KEYPOINT_TOKENS, _inputs, _transformer

HIDDEN = 16
IMAGE = 48  # px; the semantic map below is 4 x 4 (stride 12)
GRID = 4
ANYUP_DIR = Path(anyup_package.__file__).parent
HEADER_LINES = 8  # the attribution header added on top of every vendored file
# sha256 of each upstream file at commit 351807a9c4287368732cc247f26c7c81c9139af4 (path under anyup/).
UPSTREAM_SHA256 = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "model.py": "103b12b65c6603a841f31314f1c0b7a4e0460efec51130cfc8fc83b4a1d3baec",
    "layers/__init__.py": "9b4730aa11fdfb4bb07d2e95f62e70d2190830b88d53c87f5a91d3766dafdcb7",
    "layers/convolutions.py": "ca28a13ab04c8528b7dc121b864fe92c9a11fa52976f76e29e8404347492fcd4",
    "layers/feature_unification.py": "149e80b2c7e03abbc840ed25f6899ed896c4ba86547644363e8090207a0c4536",
    "layers/positional_encoding.py": "1620fa1bb62499555a7e9574482069ca300a905b728d373390965f24ec72e388",
    "layers/attention/__init__.py": "bd6c2656cb229551bc20de31dbfc5331e5d362ce1eed436640ff334b2e63e218",
    "layers/attention/chunked_attention.py": "3aaaf194c7c9b90c3a68510d4f99903912415e2a7ea3ceaf32c8ef98fea96465",
    "layers/attention/attention_masking.py": "8cab50713617adfc637e19337ec8b55b961ba5bbacf0733435bc2c7a3f095b1d",
    "utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "utils/img.py": "5cccd5d2cadd0a447ffec0a5ea5f80382fa28db2c2ad36fb6b59d10e9e599625",
    "utils/gaussian_derivative_initialization.py": "9ad78ea8aac17e4144dd6fc37cbc887cca2a068972b2944629cd161cd7ffc3b0",
}


def _module(stride: int = 4, seed: int = 0) -> PartFineMap:
    """Fine map with AnyUp, in eval mode.

    Examples:
        >>> _module().anyup is not None
        True
    """
    torch.manual_seed(seed)
    return PartFineMap(HIDDEN, stride, inplanes=4, anyup=True).eval()


def _maps() -> tuple[torch.Tensor, torch.Tensor]:
    """``(image, semantic)``: two 48 px images and their 4 x 4 semantic maps.

    Examples:
        >>> [tuple(t.shape) for t in _maps()]
        [(2, 3, 48, 48), (2, 16, 4, 4)]
    """
    torch.manual_seed(1)
    return torch.randn(2, 3, IMAGE, IMAGE), torch.randn(2, HIDDEN, GRID, GRID)


def _saved_anyup(path: Path, seed: int = 5) -> dict[str, torch.Tensor]:
    """Save the state of a fresh ``AnyUp()`` to ``path`` (as the paper's checkpoint file) and return it.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     state = _saved_anyup(Path(folder) / "anyup.pth")
        >>> "rope.freqs" in state
        True
    """
    torch.manual_seed(seed)
    state = AnyUp().state_dict()
    torch.save(state, path)
    return state


class TestVendoredCode:
    """The vendored code is the paper's code: same files, same bytes, same model arguments."""

    def test_files_are_upstream_byte_for_byte(self) -> None:
        """Every vendored file, without its attribution header, has the upstream file's sha256."""
        for name, digest in UPSTREAM_SHA256.items():
            body = (ANYUP_DIR / name).read_bytes().split(b"\n", HEADER_LINES)[HEADER_LINES]
            assert hashlib.sha256(body).hexdigest() == digest, f"{name} differs from upstream AnyUp"

    def test_no_other_python_file(self) -> None:
        """Nothing was added to the vendored package."""
        found = sorted(path.relative_to(ANYUP_DIR).as_posix() for path in ANYUP_DIR.rglob("*.py"))
        assert found == sorted(UPSTREAM_SHA256)

    def test_paper_model(self) -> None:
        """The fine map holds ``AnyUp()`` as the paper's ``hubconf.anyup`` builds it: plain windowed attention."""
        anyup = _module().anyup
        assert isinstance(anyup, AnyUp)
        assert isinstance(anyup.cross_decode, CrossAttentionBlock)
        assert anyup.qk_dim == 128 and anyup.window_ratio == 0.1
        assert anyup.cross_decode.cross_attn.attention.num_heads == 4


def _blocks(ratio: float) -> tuple[CrossAttentionBlock, WindowCrossAttentionBlock]:
    """``(the paper's dense block, the window block)`` with the same random weights (AnyUp's sizes: 128, 4 heads).

    Examples:
        >>> dense, window = _blocks(0.1)
        >>> window.window_ratio
        0.1
    """
    torch.manual_seed(3)
    dense = CrossAttentionBlock(128, 4, window_ratio=ratio)
    for parameter in dense.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    window = WindowCrossAttentionBlock(128, 4, window_ratio=ratio)
    window.load_state_dict(dense.state_dict())
    return dense, window


def _qkv(size: int, key_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q, k, v)``: batch 2, 128-channel queries on ``size`` x ``size``, keys and 16-channel values on ``key_size``.

    Examples:
        >>> [tuple(t.shape) for t in _qkv(6, 3)]
        [(2, 128, 6, 6), (2, 128, 3, 3), (2, 16, 3, 3)]
    """
    torch.manual_seed(4)
    q = torch.randn(2, 128, size, size)
    return q, torch.randn(2, 128, key_size, key_size), torch.randn(2, 16, key_size, key_size)


WINDOW_CASES = [(12, 4, 0.1), (24, 8, 0.1), (24, 8, 0.3), (30, 10, 0.025)]


class TestWindowAttention:
    """The window block gives the paper's dense masked attention output and gradients."""

    @pytest.mark.parametrize(("size", "key_size", "ratio"), WINDOW_CASES)
    def test_window_index_is_the_paper_mask(self, size: int, key_size: int, ratio: float) -> None:
        index, valid = window_index(size, size, key_size, key_size, ratio, "cpu")
        allowed = torch.zeros(size * size, key_size * key_size, dtype=torch.bool)
        query = torch.arange(size * size)[:, None].expand_as(index)
        allowed[query[valid], index[valid]] = True
        assert torch.equal(allowed, ~compute_attention_mask(size, size, key_size, key_size, ratio))
        assert int(valid.sum()) == int(allowed.sum())

    @pytest.mark.parametrize(("size", "key_size", "ratio"), WINDOW_CASES)
    def test_same_output_as_the_paper(self, size: int, key_size: int, ratio: float) -> None:
        dense, window = _blocks(ratio)
        q, k, v = _qkv(size, key_size)
        with torch.no_grad():
            torch.testing.assert_close(window(q, k, v), dense(q, k, v), atol=1e-5, rtol=1e-4)

    def test_chunks_do_not_change_the_output(self) -> None:
        _, window = _blocks(0.1)
        q, k, v = _qkv(24, 8)
        with torch.no_grad():
            torch.testing.assert_close(window(q, k, v, q_chunk_size=7), window(q, k, v), atol=1e-6, rtol=1e-5)

    def test_same_gradients_as_the_paper(self) -> None:
        dense, window = _blocks(0.1)
        grads = []
        for block in (dense, window):
            q, k, v = (t.requires_grad_(True) for t in _qkv(24, 8))
            block(q, k, v).square().sum().backward()
            grads.append([q.grad, k.grad, v.grad] + [p.grad for p in block.parameters()])
        for ours, paper in zip(grads[1], grads[0]):
            if paper is None:  # the output projection: unused by the paper's block (only the weights are applied)
                assert ours is None
                continue
            assert ours is not None
            torch.testing.assert_close(ours, paper, atol=1e-4, rtol=1e-3)

    def test_attention_map_request_runs_the_paper_code(self) -> None:
        dense, window = _blocks(0.1)
        q, k, v = _qkv(12, 4)
        with torch.no_grad():
            torch.testing.assert_close(window(q, k, v, store_attn=True), dense(q, k, v), atol=1e-5, rtol=1e-4)

    def test_swap_keeps_the_weights(self) -> None:
        torch.manual_seed(0)
        anyup = AnyUp()  # type: ignore[no-untyped-call]
        before = {key: value.clone() for key, value in anyup.state_dict().items()}
        use_window_attention(anyup)
        assert isinstance(anyup.cross_decode, WindowCrossAttentionBlock)
        assert anyup.cross_decode.window_ratio == anyup.window_ratio
        after = anyup.state_dict()
        assert set(after) == set(before)
        for key, value in before.items():
            assert torch.equal(after[key], value), key

    def test_fine_map_uses_the_window_block(self) -> None:
        anyup = _module().anyup
        assert anyup is not None and isinstance(anyup.cross_decode, WindowCrossAttentionBlock)

    def test_fine_map_output_is_the_paper_anyup(self) -> None:
        """The fine map's AnyUp gives the output of the paper's AnyUp (dense block) with the same weights."""
        module = _module()
        assert module.anyup is not None
        paper = AnyUp()  # type: ignore[no-untyped-call]
        paper.load_state_dict(module.anyup.state_dict())
        image, semantic = _maps()
        size = module.output_size((IMAGE, IMAGE))
        with torch.no_grad():
            ours = module.anyup(image, semantic, output_size=size)
            expected = paper(image, semantic, output_size=size)
        torch.testing.assert_close(ours, expected, atol=1e-5, rtol=1e-4)


class TestPartFineMapAnyUp:
    """In the fine map, AnyUp replaces the bilinear resize; nothing else changes."""

    @pytest.mark.parametrize("stride", [4, 8])
    def test_start_state_is_the_anyup_output(self, stride: int) -> None:
        """Before training (fusion = pass the semantic channels) the fine map is AnyUp's output at its size."""
        module = _module(stride)
        image, semantic = _maps()
        with torch.no_grad():
            fine = module(image, semantic)
            expected = module.anyup(image, semantic, output_size=module.output_size((IMAGE, IMAGE)))
        assert fine.shape == (2, HIDDEN, *module.output_size((IMAGE, IMAGE)))
        torch.testing.assert_close(fine, expected)

    def test_not_the_bilinear_resize(self) -> None:
        """AnyUp's output is not the bilinear resize the fine map uses without it."""
        module = _module()
        image, semantic = _maps()
        with torch.no_grad():
            fine = module(image, semantic)
        assert not torch.allclose(fine, F.interpolate(semantic, size=fine.shape[-2:], mode="bilinear"))

    def test_image_guides_the_map(self) -> None:
        """AnyUp reads the image: a changed image changes the map already at the start state."""
        module = _module()
        image, semantic = _maps()
        with torch.no_grad():
            before = module(image, semantic)
            after = module(image + 1.0, semantic)
        assert not torch.allclose(after, before)

    def test_export_mode_gives_the_same_map(self) -> None:
        """``export()`` does not change the values."""
        module = _module()
        image, semantic = _maps()
        with torch.no_grad():
            eager = module(image, semantic)
            module.export()
            exported = module(image, semantic)
        assert torch.equal(exported, eager)

    def test_gradient_reaches_anyup(self) -> None:
        """AnyUp's image encoder, feature unification and query convolution get a gradient from the map."""
        module = _module().train()
        image, semantic = _maps()
        module(image, semantic).square().sum().backward()
        anyup = module.anyup
        assert isinstance(anyup, AnyUp)
        weights = (anyup.image_encoder[0].weight, anyup.key_features_encoder[0].basis, anyup.cross_decode.conv2d.weight)
        for weight in weights:
            assert weight.grad is not None and bool(weight.grad.abs().sum() > 0)

    def test_frozen_anyup_passes_the_gradient_on(self) -> None:
        """Frozen: no AnyUp weight requires a gradient, the semantic map still gets one through AnyUp."""
        torch.manual_seed(0)
        module = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_frozen=True).train()
        assert module.anyup is not None
        assert not any(parameter.requires_grad for parameter in module.anyup.parameters())
        assert module.fuse.weight.requires_grad and module.stem[0].weight.requires_grad
        image, semantic = _maps()
        semantic.requires_grad_(True)
        module(image, semantic).square().sum().backward()
        assert all(parameter.grad is None for parameter in module.anyup.parameters())
        assert semantic.grad is not None and bool(semantic.grad.abs().sum() > 0)

    def test_frozen_needs_anyup(self) -> None:
        with pytest.raises(ValueError, match="anyup_frozen needs anyup"):
            PartFineMap(HIDDEN, 4, inplanes=4, anyup_frozen=True)

    def test_window_defaults_to_the_paper(self) -> None:
        module = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True)
        assert module.anyup is not None and module.anyup.cross_decode.window_ratio == 0.1

    def test_window_reaches_the_attention(self) -> None:
        """The window ratio is the one AnyUp's attention uses; the weights are the same set of tensors."""
        module = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_window=0.025)
        assert module.anyup is not None and module.anyup.cross_decode.window_ratio == 0.025
        assert set(module.anyup.state_dict()) == set(AnyUp().state_dict())  # type: ignore[no-untyped-call]

    def test_window_changes_the_output(self) -> None:
        """Same weights, smaller window: a different fine map."""
        torch.manual_seed(0)
        wide = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True).eval()
        narrow = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_window=0.025).eval()
        narrow.load_state_dict(wide.state_dict())
        image, semantic = _maps()
        with torch.no_grad():
            assert not torch.allclose(wide(image, semantic), narrow(image, semantic))

    def test_window_needs_anyup(self) -> None:
        with pytest.raises(ValueError, match="anyup_window needs anyup"):
            PartFineMap(HIDDEN, 4, inplanes=4, anyup_window=0.025)

    def test_gated_starts_as_the_bilinear_map(self) -> None:
        """Gate 0: the output is the bilinear fine map with the same stem and fuse weights."""
        torch.manual_seed(0)
        gated = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_gated=True).eval()
        plain = PartFineMap(HIDDEN, 4, inplanes=4).eval()
        plain.load_state_dict({k: v for k, v in gated.state_dict().items() if k in plain.state_dict()})
        image, semantic = _maps()
        with torch.no_grad():
            torch.testing.assert_close(gated(image, semantic), plain(image, semantic))

    def test_gate_one_gives_the_anyup_map(self) -> None:
        """Gate 1 in every channel: the output of the ungated AnyUp fine map with the same weights."""
        torch.manual_seed(0)
        gated = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_gated=True).eval()
        ungated = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True).eval()
        ungated.load_state_dict({k: v for k, v in gated.state_dict().items() if k != "anyup_gate"})
        assert gated.anyup_gate is not None
        with torch.no_grad():
            gated.anyup_gate.fill_(1.0)
        image, semantic = _maps()
        with torch.no_grad():
            torch.testing.assert_close(gated(image, semantic), ungated(image, semantic))

    def test_gate_trains_with_frozen_anyup(self) -> None:
        """At the start (gate 0) the gate gets a gradient; frozen AnyUp gets none."""
        torch.manual_seed(0)
        module = PartFineMap(HIDDEN, 4, inplanes=4, anyup=True, anyup_frozen=True, anyup_gated=True).train()
        image, semantic = _maps()
        module(image, semantic).square().sum().backward()
        assert module.anyup_gate is not None and module.anyup_gate.grad is not None
        assert bool(module.anyup_gate.grad.abs().sum() > 0)
        assert module.anyup is not None and all(p.grad is None for p in module.anyup.parameters())

    def test_gated_needs_anyup(self) -> None:
        with pytest.raises(ValueError, match="anyup_gated needs anyup"):
            PartFineMap(HIDDEN, 4, inplanes=4, anyup_gated=True)

    def test_load_anyup_is_strict_and_exact(self, tmp_path: Path) -> None:
        """``load_anyup`` puts every tensor of the file into AnyUp."""
        state = _saved_anyup(tmp_path / "anyup.pth")
        module = _module()
        module.load_anyup(str(tmp_path / "anyup.pth"))
        assert module.anyup is not None
        for key, value in module.anyup.state_dict().items():
            assert torch.equal(value, state[key]), key

    def test_load_anyup_downloads_a_url(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A URL goes through torch hub's download and cache (as the paper's ``hubconf.anyup``), not ``torch.load``."""
        state = _saved_anyup(tmp_path / "anyup.pth")
        calls: list[str] = []

        def fake_download(url: str, **kwargs: object) -> dict[str, torch.Tensor]:
            calls.append(url)
            return state

        monkeypatch.setattr(torch.hub, "load_state_dict_from_url", fake_download)
        module = _module()
        module.load_anyup(ANYUP_PAPER_WEIGHTS)
        assert calls == [ANYUP_PAPER_WEIGHTS]
        assert module.anyup is not None
        for key, value in module.anyup.state_dict().items():
            assert torch.equal(value, state[key]), key

    def test_load_anyup_needs_anyup(self, tmp_path: Path) -> None:
        """Without AnyUp there is nothing to load into: an error."""
        _saved_anyup(tmp_path / "anyup.pth")
        with pytest.raises(ValueError, match="anyup=True"):
            PartFineMap(HIDDEN, 4, inplanes=4).load_anyup(str(tmp_path / "anyup.pth"))

    def test_off_by_default(self) -> None:
        """Without ``anyup`` the module has no AnyUp weights."""
        assert PartFineMap(HIDDEN, 4, inplanes=4).anyup is None

    def test_not_with_the_guided_filter(self) -> None:
        """Two upsamplers of the same map are refused."""
        with pytest.raises(ValueError, match="pick one"):
            PartFineMap(HIDDEN, 4, inplanes=4, guided=True, anyup=True)


class TestStartWeights:
    """``load_anyup_start_weights``: the released weights for a checkpoint without AnyUp weights, only then."""

    def test_loaded_when_the_checkpoint_has_none(self, tmp_path: Path) -> None:
        state = _saved_anyup(tmp_path / "anyup_paper.pth")
        module = _module()
        model = SimpleNamespace(transformer=SimpleNamespace(kp_fine_map=module))
        config = SimpleNamespace(keypoint_fine_anyup_weights=str(tmp_path / "anyup_paper.pth"))
        missing = ["transformer.kp_fine_map.anyup.image_encoder.0.weight", "transformer.kp_fine_map.fuse.weight"]
        assert load_anyup_start_weights(model, config, missing)
        assert module.anyup is not None
        for key, value in module.anyup.state_dict().items():
            assert torch.equal(value, state[key]), key

    def test_checkpoint_weights_win(self, tmp_path: Path) -> None:
        """A checkpoint with AnyUp weights (none missing) keeps them."""
        _saved_anyup(tmp_path / "anyup_paper.pth")
        module = _module()
        before = {key: value.clone() for key, value in module.state_dict().items()}
        model = SimpleNamespace(transformer=SimpleNamespace(kp_fine_map=module))
        config = SimpleNamespace(keypoint_fine_anyup_weights=str(tmp_path / "anyup_paper.pth"))
        assert not load_anyup_start_weights(model, config, ["transformer.kp_fine_map.fuse.weight"])
        for key, value in module.state_dict().items():
            assert torch.equal(value, before[key]), key

    def test_no_path_no_load(self) -> None:
        """Without ``keypoint_fine_anyup_weights`` AnyUp keeps its own initialisation."""
        model = SimpleNamespace(transformer=SimpleNamespace(kp_fine_map=_module()))
        config = SimpleNamespace(keypoint_fine_anyup_weights=None)
        missing = ["transformer.kp_fine_map.anyup.image_encoder.0.weight"]
        assert not load_anyup_start_weights(model, config, missing)


class TestTransformerAnyUp:
    """In the transformer: the keypoint tokens read the AnyUp fine map."""

    def test_builds_anyup_in_the_keypoint_fine_map(self) -> None:
        fine = _transformer(4, keypoint_fine_anyup=True)
        assert fine.kp_fine_map is not None and isinstance(fine.kp_fine_map.anyup, AnyUp)
        assert _transformer(4).kp_fine_map.anyup is None

    def test_gated_reaches_the_fine_map(self) -> None:
        fine = _transformer(4, keypoint_fine_anyup=True, keypoint_fine_anyup_gated=True)
        assert fine.kp_fine_map is not None and fine.kp_fine_map.anyup_gate is not None
        assert _transformer(4, keypoint_fine_anyup=True).kp_fine_map.anyup_gate is None

    def test_window_reaches_the_fine_map(self) -> None:
        fine = _transformer(4, keypoint_fine_anyup=True, keypoint_fine_anyup_window=0.025)
        assert fine.kp_fine_map is not None and fine.kp_fine_map.anyup is not None
        assert fine.kp_fine_map.anyup.cross_decode.window_ratio == 0.025

    def test_frozen_reaches_the_fine_map(self) -> None:
        fine = _transformer(4, keypoint_fine_anyup=True, keypoint_fine_anyup_frozen=True)
        assert fine.kp_fine_map is not None and fine.kp_fine_map.anyup is not None
        assert not any(parameter.requires_grad for parameter in fine.kp_fine_map.anyup.parameters())

    def test_image_changes_the_keypoint_tokens_at_the_start(self) -> None:
        """With AnyUp the image guides the fine map from the start (bilinear: no effect before training)."""
        torch.manual_seed(0)
        fine = _transformer(4, keypoint_fine_anyup=True)
        arguments, keywords = _inputs()
        with torch.no_grad():
            before = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
            keywords["part_image"] = keywords["part_image"] + 1.0
            after = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS]
        assert not torch.allclose(after, before)

    def test_export_mode_gives_the_same_tokens(self) -> None:
        """Export mode (no masks, constant sizes) gives the last layer's keypoint tokens of the eager model."""
        torch.manual_seed(0)
        fine = _transformer(4, keypoint_fine_anyup=True)
        arguments, keywords = _inputs()
        with torch.no_grad():
            eager = fine(*arguments, cross_attn_srcs=None, **keywords)[KEYPOINT_TOKENS][-1]
            for module in fine.modules():
                if hasattr(module, "export") and hasattr(module, "_export") and not module._export:
                    module.export()
            arguments[1] = None
            exported = fine(*arguments, cross_attn_srcs=None, part_image=keywords["part_image"])[KEYPOINT_TOKENS]
        torch.testing.assert_close(exported, eager, atol=1e-4, rtol=1e-4)


class TestConfig:
    """Config: the switch, its weights path, and the option sets refused."""

    def test_accepted_with_the_fine_map(self) -> None:
        config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            keypoint_fine_stride=4,
            keypoint_fine_anyup=True,
            keypoint_fine_anyup_weights="/weights/anyup_paper.pth",
        )
        assert config.keypoint_fine_anyup and config.keypoint_fine_anyup_weights == "/weights/anyup_paper.pth"

    def test_reaches_the_model_builder(self) -> None:
        """The fields go into the namespace the model is built from."""
        fields = {"keypoint_fine_anyup", "keypoint_fine_anyup_weights", "keypoint_fine_anyup_frozen",
                  "keypoint_fine_anyup_window", "keypoint_fine_anyup_gated"}
        assert fields <= set(_MC_NAMESPACE_FIELDS)

    def test_frozen_needs_anyup(self) -> None:
        with pytest.raises(ValueError, match="keypoint_fine_anyup_frozen needs keypoint_fine_anyup"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_fine_stride=4, keypoint_fine_anyup_frozen=True)

    def test_gated_needs_anyup(self) -> None:
        with pytest.raises(ValueError, match="keypoint_fine_anyup_gated needs keypoint_fine_anyup"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_fine_stride=4, keypoint_fine_anyup_gated=True)

    def test_window_needs_anyup(self) -> None:
        with pytest.raises(ValueError, match="keypoint_fine_anyup_window needs keypoint_fine_anyup"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_fine_stride=4, keypoint_fine_anyup_window=0.025)

    @pytest.mark.parametrize("window", [0.0, -0.1, 1.5])
    def test_window_out_of_range(self, window: float) -> None:
        with pytest.raises(ValueError, match="keypoint_fine_anyup_window must be in"):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None,
                keypoint_fine_stride=4,
                keypoint_fine_anyup=True,
                keypoint_fine_anyup_window=window,
            )

    def test_needs_the_fine_map(self) -> None:
        with pytest.raises(ValueError, match="keypoint_fine_anyup needs keypoint_fine_stride"):
            RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_fine_anyup=True)

    def test_not_with_the_guided_filter(self) -> None:
        with pytest.raises(ValueError, match="cannot both be set"):
            RFDETRKeypointPreviewConfig(
                pretrain_weights=None, keypoint_fine_stride=4, keypoint_fine_anyup=True, keypoint_fine_guided=True
            )

    def test_default_weights_are_the_paper_release(self) -> None:
        """Without a weights setting AnyUp starts from the paper's released weights (downloaded on first use)."""
        config = RFDETRKeypointPreviewConfig(pretrain_weights=None, keypoint_fine_stride=4, keypoint_fine_anyup=True)
        assert config.keypoint_fine_anyup_weights == ANYUP_PAPER_WEIGHTS
