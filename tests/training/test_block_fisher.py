# ------------------------------------------------------------------------
# COMET3D: sensitivity of every encoder block to the part branch's loss (which blocks to tune with the branch)
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the block sensitivity probe (``rfdetr.training.block_fisher``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from rfdetr.models.lwdetr import encoder_block_index
from rfdetr.training.block_fisher import BlockFisher, best_window, load_scores, main, restrict_loss_to_keypoints


def _encoder(blocks: int = 3) -> nn.Module:
    """Model whose parameters are named ``backbone.0.encoder.layer.<i>.weight`` plus one head parameter.

    Examples:
        >>> [name for name, _ in _encoder(2).named_parameters()]
        ['backbone.0.encoder.layer.0.weight', 'backbone.0.encoder.layer.1.weight', 'head.weight']
    """
    layers = nn.ModuleList([nn.Linear(2, 1, bias=False) for _ in range(blocks)])
    encoder = nn.ModuleDict({"encoder": nn.ModuleDict({"layer": layers})})
    return nn.ModuleDict({"backbone": nn.Sequential(encoder), "head": nn.Linear(2, 1, bias=False)})


def _weights(model: nn.Module) -> list[torch.Tensor]:
    """The block weights of :func:`_encoder`, in block order.

    Examples:
        >>> len(_weights(_encoder(3)))
        3
    """
    return [parameter for name, parameter in model.named_parameters() if name.startswith("backbone.")]


class TestEncoderBlockIndex:
    """A parameter name gives its encoder block, or ``None`` outside the encoder's blocks."""

    @pytest.mark.parametrize(
        ("name", "block"),
        [
            ("backbone.0.encoder.encoder.encoder.layer.0.attention.attention.query.weight", 0),
            ("backbone.0.encoder.encoder.encoder.layer.11.mlp.fc1.bias", 11),
            ("backbone.0.encoder.encoder.embeddings.position_embeddings", None),
            ("backbone.0.projector.stages.0.0.cv1.conv.weight", None),
            ("transformer.decoder.layers.1.part_keypoint_layer.weight", None),
        ],
    )
    def test_block_of_a_parameter(self, name: str, block: int | None) -> None:
        """Only names under ``backbone.0.encoder`` with ``.layer.<i>.`` belong to a block."""
        assert encoder_block_index(name) == block


class TestBlockFisher:
    """Per block, the squared gradients of each backward pass are summed."""

    def test_trace_is_the_sum_of_squared_gradients(self) -> None:
        """Loss = 1*w0 + 2*w1 + 3*w2 summed over 2 weights each: traces 2*1, 2*4, 2*9."""
        model = _encoder()
        probe = BlockFisher(model)
        torch.stack([(index + 1) * weight.sum() for index, weight in enumerate(_weights(model))]).sum().backward()
        probe.add()
        assert probe.traces == {0: [2.0], 1: [8.0], 2: [18.0]}
        assert probe.batches == 1

    def test_every_batch_is_kept(self) -> None:
        """Two backward passes give two traces per block."""
        model = _encoder(1)
        probe = BlockFisher(model)
        for scale in (1.0, 2.0):
            model.zero_grad()
            (scale * _weights(model)[0].sum()).backward()
            probe.add()
        assert probe.traces == {0: [2.0, 8.0]}

    def test_frozen_blocks_are_not_scored(self) -> None:
        """Only the trainable blocks are scored."""
        model = _encoder()
        _weights(model)[1].requires_grad_(False)
        assert sorted(BlockFisher(model).traces) == [0, 2]

    def test_no_trainable_block_is_an_error(self) -> None:
        """A model whose encoder is frozen cannot be probed."""
        model = _encoder()
        for weight in _weights(model):
            weight.requires_grad_(False)
        with pytest.raises(ValueError, match="no encoder block is trainable"):
            BlockFisher(model)

    def test_block_without_gradient_is_an_error(self) -> None:
        """A loss that does not reach a block must not be scored as zero."""
        model = _encoder(2)
        probe = BlockFisher(model)
        _weights(model)[0].sum().backward()
        with pytest.raises(RuntimeError, match="block 1 has no gradient"):
            probe.add()

    def test_rank_file_holds_the_traces(self, tmp_path: Path) -> None:
        """Every rank writes its own file with the per-batch traces."""
        model = _encoder(2)
        probe = BlockFisher(model)
        torch.stack([weight.sum() for weight in _weights(model)]).sum().backward()
        probe.add()
        path = probe.write(tmp_path / "probe", rank=3)
        assert path.name == "block_fisher_rank3.json"
        assert json.loads(path.read_text()) == {"rank": 3, "traces": {"0": [2.0], "1": [2.0]}}


def _criterion(famo: bool = False) -> nn.Module:
    """A criterion stand-in: 6 unit keypoint weights and a box, a class and two keypoint loss weights.

    Examples:
        >>> sorted(_criterion().weight_dict)
        ['loss_bbox', 'loss_ce', 'loss_keypoints_l1', 'loss_keypoints_nll_0']
    """
    criterion = nn.Module()
    criterion.register_buffer("keypoint_loss_weights", torch.ones(6))
    criterion.weight_dict = {"loss_ce": 2.0, "loss_bbox": 5.0, "loss_keypoints_l1": 3.0, "loss_keypoints_nll_0": 1.5}
    criterion.famo = object() if famo else None
    return criterion


class TestRestrictLossToKeypoints:
    """``restrict_loss_to_keypoints`` leaves the keypoint loss of the given keypoints and nothing else."""

    def test_keypoints_outside_the_ranges_get_zero_weight(self) -> None:
        criterion = _criterion()

        kept = restrict_loss_to_keypoints(criterion, [[1, 3], [5, 6]])

        assert kept == 3
        assert criterion.keypoint_loss_weights.tolist() == [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]

    def test_only_keypoint_losses_keep_their_weight(self) -> None:
        criterion = _criterion()

        restrict_loss_to_keypoints(criterion, [[1, 3]])

        assert criterion.weight_dict == {
            "loss_ce": 0.0, "loss_bbox": 0.0, "loss_keypoints_l1": 3.0, "loss_keypoints_nll_0": 1.5,
        }

    def test_famo_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="keypoint_famo"):
            restrict_loss_to_keypoints(_criterion(famo=True), [[1, 3]])

    def test_no_keypoint_weights_is_an_error(self) -> None:
        criterion = nn.Module()
        criterion.weight_dict = {"loss_ce": 2.0}

        with pytest.raises(ValueError, match="keypoint_loss_weights"):
            restrict_loss_to_keypoints(criterion, [[1, 3]])

    def test_empty_ranges_are_an_error(self) -> None:
        with pytest.raises(ValueError, match="keeps no keypoint"):
            restrict_loss_to_keypoints(_criterion(), [[2, 2]])


def _write(directory: Path, rank: int, traces: dict[str, list[float]]) -> None:
    """Write one rank file of a probe run.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     _write(Path(folder), 0, {"0": [1.0]})
        ...     sorted(path.name for path in Path(folder).iterdir())
        ['block_fisher_rank0.json']
    """
    (directory / f"block_fisher_rank{rank}.json").write_text(json.dumps({"rank": rank, "traces": traces}))


class TestLoadScores:
    """The score of a block is its mean trace over every batch of every rank."""

    def test_mean_over_ranks_and_batches(self, tmp_path: Path) -> None:
        """Two ranks with two batches each: the mean of four traces."""
        _write(tmp_path, 0, {"0": [1.0, 3.0], "1": [4.0, 4.0]})
        _write(tmp_path, 1, {"0": [2.0, 2.0], "1": [0.0, 0.0]})
        assert load_scores(tmp_path) == ({0: 2.0, 1: 2.0}, 4)

    def test_no_file_is_an_error(self, tmp_path: Path) -> None:
        """An empty folder is not a probe run."""
        with pytest.raises(ValueError, match="no block_fisher_rank"):
            load_scores(tmp_path)

    def test_ranks_with_other_blocks_are_an_error(self, tmp_path: Path) -> None:
        """Rank files of different models must not be mixed."""
        _write(tmp_path, 0, {"0": [1.0], "1": [1.0]})
        _write(tmp_path, 1, {"0": [1.0]})
        with pytest.raises(ValueError, match="other blocks"):
            load_scores(tmp_path)


class TestBestWindow:
    """The neighbouring blocks with the largest summed score are tuned."""

    def test_largest_summed_window_wins(self) -> None:
        """Blocks 1..3 sum to 11, more than 0..2 (8) and 2..4 (9), although block 2 alone is weak."""
        assert best_window({0: 1.0, 1: 5.0, 2: 2.0, 3: 4.0, 4: 3.0}) == [1, 2, 3]

    def test_window_differs_from_the_top_three_single_blocks(self) -> None:
        """The top three single blocks (0, 2, 6) are not neighbours; the best window of three is 4..6 (sum 19)."""
        assert best_window({0: 9.0, 1: 0.0, 2: 8.0, 3: 0.0, 4: 6.0, 5: 6.0, 6: 7.0}) == [4, 5, 6]

    def test_window_size(self) -> None:
        """``size`` sets the number of blocks."""
        assert best_window({0: 1.0, 1: 5.0, 2: 2.0, 3: 4.0}, size=2) == [1, 2]

    def test_too_few_blocks_is_an_error(self) -> None:
        """Fewer consecutive blocks than the window is an error."""
        with pytest.raises(ValueError, match="no 3 consecutive blocks"):
            best_window({0: 1.0, 1: 2.0, 3: 3.0})


class TestMain:
    """The command prints the blocks to tune in the form the job script reads."""

    def test_prints_and_writes_the_blocks(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Last line ``TUNE_BLOCKS=[a,b,c]``; ``--output`` holds the scores and the blocks."""
        _write(tmp_path, 0, {"0": [1.0], "1": [3.0], "2": [2.0], "3": [2.5]})
        output = tmp_path / "tune_blocks.json"
        main([str(tmp_path), "--output", str(output)])
        assert capsys.readouterr().out.splitlines()[-1] == "TUNE_BLOCKS=[1,2,3]"
        written = json.loads(output.read_text())
        assert written["tune_blocks"] == [1, 2, 3]
        assert written["batches"] == 1
        assert written["mean_trace"] == {"0": 1.0, "1": 3.0, "2": 2.0, "3": 2.5}
