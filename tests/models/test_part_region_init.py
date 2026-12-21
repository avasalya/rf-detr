# ------------------------------------------------------------------------
# COMET3D: start of the part-region pieces from a part-anchor checkpoint
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Contract tests for ``transplant_part_region_weights`` / ``load_part_region_init``: the in-box head, the part-box
positional query, the "no person" token and the fine map's image convolutions come from a part-anchor checkpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from rfdetr.models.math import MLP
from rfdetr.models.weights import load_part_region_init, transplant_part_region_weights

HIDDEN = 4


class _Decoder(nn.Module):
    def __init__(self, prefix: str) -> None:
        super().__init__()
        setattr(self, f"{prefix}_pos_head", MLP(2 * HIDDEN, HIDDEN, HIDDEN, 2))
        self.layers = nn.Linear(HIDDEN, HIDDEN)


class _FineMap(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 2, 3, bias=False), nn.BatchNorm2d(2))
        self.fuse = nn.Conv2d(HIDDEN + 2, HIDDEN, 1, bias=False)


class _Transformer(nn.Module):
    def __init__(self, prefix: str, units: bool, fine: bool) -> None:
        super().__init__()
        self.decoder = _Decoder(prefix)
        if units:
            self.part_unit_no_person = nn.Parameter(torch.randn(HIDDEN))
        if fine:
            self.kp_fine_map = _FineMap()


class _Model(nn.Module):
    def __init__(self, head: str, prefix: str, units: bool = True, fine: bool = True) -> None:
        super().__init__()
        self.keypoint_embed = MLP(HIDDEN, HIDDEN, 8, 3)
        setattr(self, head, MLP(HIDDEN, HIDDEN, 8, 3))
        self.transformer = _Transformer(prefix, units, fine)


def _target(units: bool = True, fine: bool = True) -> nn.Module:
    """A stand-in for a part-regions model.

    Examples:
        >>> sum(key.startswith("part_region_embed.") for key in _target().state_dict())
        6
    """
    torch.manual_seed(1)
    return _Model("part_region_embed", "part_region", units, fine)


def _source() -> dict[str, torch.Tensor]:
    """State of a stand-in for a part-anchor model with box output, fine map and part units.

    Examples:
        >>> "part_keypoint_embed.layers.2.bias" in _source()
        True
    """
    torch.manual_seed(2)
    return _Model("part_keypoint_embed", "part_anchor").state_dict()


class TestTransplantPartRegionWeights:
    """Which tensors are copied, and what stays."""

    def test_hidden_layers_of_the_in_box_head_are_copied(self) -> None:
        model, source = _target(), _source()

        transplant_part_region_weights(model, source)

        for layer in (0, 1):
            torch.testing.assert_close(
                model.part_region_embed.layers[layer].weight, source[f"part_keypoint_embed.layers.{layer}.weight"]
            )

    def test_part_region_model_as_source_is_read_by_the_same_names(self) -> None:
        """A part-region checkpoint (e.g. comet2d_part_regions_from_distill) holds the pieces under their own names."""
        model = _target()
        torch.manual_seed(3)
        source = _Model("part_region_embed", "part_region").state_dict()

        written = transplant_part_region_weights(model, source)

        state = model.state_dict()
        for key in (
            "part_region_embed.layers.1.weight",
            "transformer.decoder.part_region_pos_head.layers.0.weight",
            "transformer.part_unit_no_person",
            "transformer.kp_fine_map.stem.0.weight",
        ):
            assert key in written
            torch.testing.assert_close(state[key], source[key])
        assert not model.part_region_embed.layers[2].weight.any()

    def test_last_layers_start_at_zero(self) -> None:
        """The in-box head and the positional query add nothing at the start: the model is the loaded one."""
        model, source = _target(), _source()

        transplant_part_region_weights(model, source)

        last = model.part_region_embed.layers[2]
        assert not last.weight.any() and not last.bias.any()
        position = model.transformer.decoder.part_region_pos_head.layers[1]
        assert not position.weight.any() and not position.bias.any()

    def test_positional_query_no_person_token_and_stem_are_copied(self) -> None:
        model, source = _target(), _source()

        transplant_part_region_weights(model, source)

        state = model.state_dict()
        torch.testing.assert_close(
            state["transformer.decoder.part_region_pos_head.layers.0.weight"],
            source["transformer.decoder.part_anchor_pos_head.layers.0.weight"],
        )
        torch.testing.assert_close(state["transformer.part_unit_no_person"], source["transformer.part_unit_no_person"])
        torch.testing.assert_close(
            state["transformer.kp_fine_map.stem.0.weight"], source["transformer.kp_fine_map.stem.0.weight"]
        )
        torch.testing.assert_close(
            state["transformer.kp_fine_map.stem.1.running_var"], source["transformer.kp_fine_map.stem.1.running_var"]
        )

    def test_every_other_weight_is_unchanged(self) -> None:
        model, source = _target(), _source()
        before = {key: value.clone() for key, value in model.state_dict().items()}

        written = transplant_part_region_weights(model, source)

        for key, value in model.state_dict().items():
            if key not in written:
                torch.testing.assert_close(value, before[key])
        assert "transformer.kp_fine_map.fuse.weight" not in written
        assert not any(key.startswith(("keypoint_embed.", "transformer.decoder.layers.")) for key in written)

    def test_pieces_the_model_does_not_have_are_skipped(self) -> None:
        model = _target(units=False, fine=False)

        written = transplant_part_region_weights(model, _source())

        assert not any("part_unit" in key or "kp_fine_map" in key for key in written)

    def test_tensor_missing_from_the_checkpoint_is_an_error(self) -> None:
        source = _source()
        del source["transformer.part_unit_no_person"]

        with pytest.raises(ValueError, match="has no 'transformer.part_unit_no_person'"):
            transplant_part_region_weights(_target(), source)

    def test_other_shape_is_an_error(self) -> None:
        source = _source()
        source["part_keypoint_embed.layers.0.weight"] = torch.zeros(HIDDEN, HIDDEN + 1)

        with pytest.raises(ValueError, match="part_keypoint_embed.layers.0.weight"):
            transplant_part_region_weights(_target(), source)

    def test_model_without_part_regions_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="keypoint_part_regions"):
            transplant_part_region_weights(nn.Linear(2, 2), _source())


class TestLoadPartRegionInit:
    """Reading the checkpoint file."""

    def test_weights_under_model_are_used(self, tmp_path: Path) -> None:
        source = _source()
        path = tmp_path / "part_anchor.pth"
        torch.save({"model": source}, path)
        model = _target()

        load_part_region_init(model, str(path))

        torch.testing.assert_close(
            model.part_region_embed.layers[0].weight, source["part_keypoint_embed.layers.0.weight"]
        )

    def test_checkpoint_without_model_entry_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "other.pth"
        torch.save({"state_dict": {}}, path)

        with pytest.raises(ValueError, match="has no 'model' entry"):
            load_part_region_init(_target(), str(path))
