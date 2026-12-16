# ------------------------------------------------------------------------
# COMET3D: sensitivity of every encoder block to the part branch's loss (which blocks to tune with the branch)
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Block sensitivity probe: which encoder blocks to tune with the part branch.

After "S2HAND: Accuracy-Preservation Trade-Offs for Hand Specialization in Whole-Body Pose Models"
(https://arxiv.org/abs/2611.10416; code https://github.com/ronggong000/S2HAND, ``tools/probe_fisher.py``): a block's
score is the trace of the empirical diagonal Fisher, i.e. the sum over the block's parameters of the squared gradient of
the loss, averaged over fixed training batches at the start weights, with no optimizer step. The three neighbouring
blocks with the largest summed score are tuned ("top contiguous triplet" in that paper).

Here the loss is the training loss with ``ModelConfig.keypoint_part_branch_tune_blocks`` = every block: only the part
branch's loss reaches the encoder then (the frozen decoder reads the map detached). The training step calls
:meth:`BlockFisher.add` after every backward pass (``TrainConfig.block_fisher_batches``) and every rank writes its own
file; ``python -m rfdetr.training.block_fisher <dir>`` averages them and prints the blocks to tune.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from rfdetr.models.lwdetr import encoder_block_index

FILE_PATTERN = "block_fisher_rank*.json"


def restrict_loss_to_keypoints(criterion: nn.Module, ranges: list[list[int]]) -> int:
    """Make ``criterion``'s loss the keypoint loss of the keypoints in ``ranges`` and nothing else (in place).

    The per-keypoint loss weights outside ``ranges`` and the weight of every loss that is no keypoint loss
    (``weight_dict`` keys not starting with ``loss_keypoints``) are set to 0. For the block sensitivity probe: the
    gradient that reaches the encoder is then the one of, e.g., the face and hand keypoints alone.

    Args:
        criterion: The training criterion, with ``keypoint_loss_weights`` (one weight per keypoint) and
            ``weight_dict``.
        ranges: ``[start, end)`` keypoint index ranges to keep.

    Returns:
        Number of keypoints kept.

    Raises:
        ValueError: Without per-keypoint weights, with FAMO (its weights change every step), or when ``ranges``
            keeps no keypoint.

    Examples:
        >>> criterion = nn.Module()
        >>> criterion.register_buffer("keypoint_loss_weights", torch.ones(5))
        >>> criterion.weight_dict = {"loss_ce": 2.0, "loss_keypoints_l1": 3.0, "loss_keypoints_l1_0": 3.0}
        >>> restrict_loss_to_keypoints(criterion, [[1, 3]])
        2
        >>> criterion.keypoint_loss_weights.tolist(), criterion.weight_dict
        ([0.0, 1.0, 1.0, 0.0, 0.0], {'loss_ce': 0.0, 'loss_keypoints_l1': 3.0, 'loss_keypoints_l1_0': 3.0})
    """
    weights = getattr(criterion, "keypoint_loss_weights", None)
    if weights is None:
        raise ValueError("block_fisher_keypoints needs per-keypoint loss weights (keypoint_loss_weights)")
    if getattr(criterion, "famo", None) is not None:
        raise ValueError("block_fisher_keypoints cannot be combined with keypoint_famo")
    keep = torch.zeros(weights.shape[0], dtype=torch.bool, device=weights.device)
    for start, end in ranges:
        keep[int(start) : int(end)] = True
    if not bool(keep.any()):
        raise ValueError(f"block_fisher_keypoints keeps no keypoint: {ranges}")
    with torch.no_grad():
        weights[~keep] = 0.0
    weight_dict = criterion.weight_dict
    for key in weight_dict:
        if not key.startswith("loss_keypoints"):
            weight_dict[key] = 0.0
    return int(keep.sum())


class BlockFisher:
    """Sums, per encoder block, the squared gradients left by each backward pass.

    Args:
        model: The model being trained (``LWDETR``); its trainable encoder blocks are the ones scored.

    Raises:
        ValueError: If no encoder block of ``model`` is trainable.

    Examples:
        >>> import torch
        >>> block = nn.Linear(1, 1, bias=False)
        >>> model = nn.ModuleDict({"backbone": nn.Sequential(nn.ModuleDict({"encoder": nn.ModuleDict(
        ...     {"layer": nn.ModuleList([block])})}))})
        >>> probe = BlockFisher(model)
        >>> (3 * block.weight.sum()).backward()
        >>> probe.add()
        >>> probe.traces
        {0: [9.0]}
    """

    def __init__(self, model: nn.Module) -> None:
        self._parameters: dict[int, list[nn.Parameter]] = {}
        for name, parameter in model.named_parameters():
            block = encoder_block_index(name)
            if block is not None and parameter.requires_grad:
                self._parameters.setdefault(block, []).append(parameter)
        if not self._parameters:
            raise ValueError(
                "block sensitivity probe: no encoder block is trainable; set keypoint_part_branch_tune_blocks to "
                "every block"
            )
        self.traces: dict[int, list[float]] = {block: [] for block in sorted(self._parameters)}

    @property
    def batches(self) -> int:
        """Number of backward passes added so far."""
        return len(next(iter(self.traces.values())))

    def add(self) -> None:
        """Add the gradients of the backward pass just done (call before they are zeroed).

        Raises:
            RuntimeError: If a block's parameter has no gradient (the loss did not reach it).
        """
        for block, parameters in self._parameters.items():
            trace = 0.0
            for parameter in parameters:
                if parameter.grad is None:
                    raise RuntimeError(f"block sensitivity probe: a parameter of block {block} has no gradient")
                trace += float(parameter.grad.detach().float().square().sum().double())
            self.traces[block].append(trace)

    def write(self, directory: Path, rank: int) -> Path:
        """Write this rank's per-batch traces to ``<directory>/block_fisher_rank<rank>.json``."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"block_fisher_rank{rank}.json"
        payload = {"rank": rank, "traces": {str(block): values for block, values in self.traces.items()}}
        path.write_text(json.dumps(payload))
        return path


def load_scores(directory: Path) -> tuple[dict[int, float], int]:
    """Mean trace per block over every batch of every rank file in ``directory``, and the number of batches.

    Raises:
        ValueError: If there is no rank file, or the files disagree on the blocks.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     rank_traces = ['{"0": [1.0, 3.0], "1": [4.0, 4.0]}', '{"0": [2.0, 2.0], "1": [0.0, 0.0]}']
        ...     for rank, traces in enumerate(rank_traces):
        ...         _ = (Path(folder) / f"block_fisher_rank{rank}.json").write_text('{"traces": ' + traces + "}")
        ...     load_scores(Path(folder))
        ({0: 2.0, 1: 2.0}, 4)
    """
    files = sorted(directory.glob(FILE_PATTERN))
    if not files:
        raise ValueError(f"block sensitivity probe: no {FILE_PATTERN} in {directory}")
    traces: dict[int, list[float]] = {}
    blocks: set[int] | None = None
    for file in files:
        rank_traces = {int(block): values for block, values in json.loads(file.read_text())["traces"].items()}
        if blocks is not None and set(rank_traces) != blocks:
            raise ValueError(f"block sensitivity probe: {file} has other blocks than {files[0]}")
        blocks = set(rank_traces)
        for block, values in rank_traces.items():
            traces.setdefault(block, []).extend(float(value) for value in values)
    counts = {len(values) for values in traces.values()}
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f"block sensitivity probe: blocks differ in batch count in {directory}: {sorted(counts)}")
    return {block: sum(values) / len(values) for block, values in sorted(traces.items())}, counts.pop()


def best_window(scores: dict[int, float], size: int = 3) -> list[int]:
    """The ``size`` neighbouring blocks with the largest summed score (the first such window on a tie).

    Raises:
        ValueError: If ``scores`` has no run of ``size`` consecutive blocks.

    Examples:
        >>> best_window({0: 1.0, 1: 5.0, 2: 2.0, 3: 4.0, 4: 3.0})
        [1, 2, 3]
        >>> best_window({0: 9.0, 1: 1.0, 2: 1.0, 3: 4.0, 4: 4.0}, size=2)
        [0, 1]
    """
    windows = [
        list(range(start, start + size))
        for start in sorted(scores)
        if all(block in scores for block in range(start, start + size))
    ]
    if size < 1 or not windows:
        raise ValueError(f"block sensitivity probe: no {size} consecutive blocks in {sorted(scores)}")
    return max(windows, key=lambda window: sum(scores[block] for block in window))


def main(argv: list[str] | None = None) -> None:
    """Print every block's score and the blocks to tune; ``--output`` also writes them as JSON.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     _ = (Path(folder) / "block_fisher_rank0.json").write_text(
        ...         '{"traces": {"0": [1.0], "1": [3.0], "2": [2.0], "3": [2.5]}}')
        ...     main([folder])
        BLOCK_FISHER: batches=1
        BLOCK_FISHER: block=0 mean_trace=1.000000e+00
        BLOCK_FISHER: block=1 mean_trace=3.000000e+00
        BLOCK_FISHER: block=2 mean_trace=2.000000e+00
        BLOCK_FISHER: block=3 mean_trace=2.500000e+00
        TUNE_BLOCKS=[1,2,3]
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help=f"folder with the {FILE_PATTERN} files of a probe run")
    parser.add_argument("--size", type=int, default=3, help="number of neighbouring blocks to tune (S2HAND: 3)")
    parser.add_argument("--output", type=Path, help="JSON file for the scores and the chosen blocks")
    args = parser.parse_args(argv)
    scores, batches = load_scores(args.directory)
    window = best_window(scores, args.size)
    print(f"BLOCK_FISHER: batches={batches}")
    for block, score in scores.items():
        print(f"BLOCK_FISHER: block={block} mean_trace={score:.6e}")
    print("TUNE_BLOCKS=[" + ",".join(str(block) for block in window) + "]")
    if args.output is not None:
        payload = {"batches": batches, "mean_trace": {str(b): s for b, s in scores.items()}, "tune_blocks": window}
        args.output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
