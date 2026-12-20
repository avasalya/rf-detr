# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for optimizer parameter grouping and its pre-merge checkpoint migration."""

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models import build_model
from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersBackbone
from rfdetr.models.lwdetr import LWDETR, encoder_block_index
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.training.param_groups import (
    NEW_PART_PREFIXES,
    PART_PIECE_PREFIXES,
    _build_param_dicts,
    freeze_all_but_part_pieces,
    freeze_all_but_part_region_heads,
    get_param_dict,
    regroup_unmerged_optimizer_state,
    regroup_unmerged_scheduler_kwargs,
)


@pytest.fixture
def nano_model_and_args(monkeypatch: pytest.MonkeyPatch) -> tuple[LWDETR, Any]:
    """Build an RF-DETR Nano LWDETR and the argument namespace the grouping helpers read.

    Pretrained weights are skipped so the fixture needs no network.

    Examples:
        >>> nano_model_and_args(pytest.MonkeyPatch())  # doctest: +SKIP
    """
    monkeypatch.setattr(
        WindowedDinov2WithRegistersBackbone,
        "from_pretrained",
        classmethod(lambda cls, name, config: cls(config)),
    )
    args = _namespace_from_configs(
        RFDETRNanoConfig(num_classes=3, pretrain_weights=None),
        TrainConfig(dataset_dir=".", output_dir="."),
    )
    return build_model(args), args


def build_adamw(param_groups: list[dict[str, Any]], args: Any) -> torch.optim.AdamW:
    """Build AdamW over `param_groups` with the run's base learning rate and weight decay.

    Examples:
        >>> from types import SimpleNamespace
        >>> parameter = torch.nn.Parameter(torch.zeros(2))
        >>> optimizer = build_adamw([{"params": parameter}], SimpleNamespace(lr=0.1, weight_decay=0.0))
        >>> len(optimizer.param_groups)
        1
    """
    return torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)


def step_once(optimizer: torch.optim.Optimizer, model: nn.Module, seed: int) -> None:
    """Take one optimizer step on reproducible pseudo-gradients, so state tensors exist to regroup.

    Examples:
        >>> model = nn.Linear(2, 2)
        >>> optimizer = torch.optim.AdamW(model.parameters())
        >>> step_once(optimizer, model, seed=0)
        >>> "exp_avg" in optimizer.state[model.weight]
        True
    """
    generator = torch.Generator().manual_seed(seed)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.randn(parameter.shape, generator=generator)
    optimizer.step()


def hyperparameters(param_group: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Return a parameter group's overrides, without its parameters, as a comparable key.

    Examples:
        >>> hyperparameters({"params": [], "lr": 0.1, "weight_decay": 0.0})
        (('lr', 0.1), ('weight_decay', 0.0))
    """
    return tuple(sorted((key, value) for key, value in param_group.items() if key != "params"))


def constant_lr_lambda(step: int) -> float:
    """Return a constant schedule factor for explicit scheduler migration tests.

    Examples:
        >>> constant_lr_lambda(3)
        1.0
    """
    return 1.0


@pytest.fixture
def nano_module(nano_model_and_args: tuple[LWDETR, Any], tmp_path: Path) -> RFDETRModelModule:
    """Build the training module around the already-built Nano model, ready for `configure_optimizers`.

    Examples:
        >>> nano_module((None, None), Path("."))  # doctest: +SKIP
    """
    model, _ = nano_model_and_args
    model_config = RFDETRNanoConfig(num_classes=3, pretrain_weights=None)
    train_config = TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path))
    with (
        patch("rfdetr.training.module_model.build_model_from_config", return_value=model),
        patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(MagicMock(), MagicMock()),
        ),
    ):
        module = RFDETRModelModule(model_config, train_config)
    trainer = MagicMock()
    trainer.estimated_stepping_batches = 1000
    module._trainer = trainer
    type(module).trainer = property(lambda self: self._trainer)
    return module


class TestGetParamDict:
    """`get_param_dict` groups parameters by hyperparameters without changing any parameter's own."""

    def test_every_trainable_parameter_appears_exactly_once(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """No parameter is dropped or duplicated by the merge."""
        model, args = nano_model_and_args

        grouped = [id(p) for group in get_param_dict(args, model) for p in group["params"]]

        assert sorted(grouped) == sorted(id(p) for p in model.parameters() if p.requires_grad)

    def test_lr_new_parts_changes_only_the_new_parts(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`lr_new_parts` gives the projector its own LR; every other parameter keeps LR and weight decay."""
        model, args = nano_model_and_args
        before = {id(p): hyperparameters(g) for g in get_param_dict(args, model) for p in g["params"]}
        args.lr_new_parts = 10 * args.lr

        after = {id(p): dict(hyperparameters(g)) for g in get_param_dict(args, model) for p in g["params"]}

        new_ids = {id(p) for n, p in model.named_parameters() if n.startswith(NEW_PART_PREFIXES) and p.requires_grad}
        assert new_ids
        assert after.keys() == before.keys()
        for parameter_id, group in after.items():
            if parameter_id in new_ids:
                assert group["lr"] == 10 * args.lr
                assert {**group, "lr": args.lr} == dict(before[parameter_id])
            else:
                assert group == dict(before[parameter_id])

    def test_part_region_heads_only_gives_the_optimizer_only_those(
        self, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """After `freeze_all_but_part_region_heads` the optimizer groups hold the part-region tensors and no other."""
        model, args = nano_model_and_args
        model.part_region_embed = nn.Linear(4, 4)

        trainable = freeze_all_but_part_region_heads(model)

        grouped = [id(p) for group in get_param_dict(args, model) for p in group["params"]]
        assert trainable == 2
        assert sorted(grouped) == sorted(id(p) for p in model.part_region_embed.parameters())

    def test_part_region_heads_only_needs_part_regions(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """A model without part-region tensors is refused."""
        model, _ = nano_model_and_args

        with pytest.raises(ValueError, match="part_region_heads_only needs a model with keypoint_part_regions"):
            freeze_all_but_part_region_heads(model)

    def test_tune_blocks_train_only_those_encoder_blocks(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`keypoint_part_branch_tune_blocks` leaves exactly those encoder blocks trainable (no part branch here)."""
        model, _ = nano_model_and_args
        model.keypoint_part_branch_tune_blocks = [1, 2]

        model.freeze_all_but_part_branch()

        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        assert trainable
        assert {encoder_block_index(name) for name in trainable} == {1, 2}

    def test_tune_block_outside_the_encoder_is_refused(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """A block index the encoder does not have is an error, not a silent no-op."""
        model, _ = nano_model_and_args
        model.keypoint_part_branch_tune_blocks = [1, 99]

        with pytest.raises(ValueError, match=r"the encoder has no block \[99\]"):
            model.freeze_all_but_part_branch()

    def test_lr_tune_blocks_is_the_lr_of_the_tuned_blocks(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`lr_tune_blocks` replaces the layer-decayed encoder LR of the tuned blocks."""
        model, args = nano_model_and_args
        model.keypoint_part_branch_tune_blocks = [1, 2]
        model.freeze_all_but_part_branch()
        args.keypoint_part_branch_tune_blocks = [1, 2]
        decayed = {group["lr"] for group in get_param_dict(args, model)}
        args.lr_tune_blocks = 2e-6

        groups = get_param_dict(args, model)

        assert decayed != {2e-6}
        assert {group["lr"] for group in groups} == {2e-6}
        grouped = [id(parameter) for group in groups for parameter in group["params"]]
        assert sorted(grouped) == sorted(id(p) for p in model.parameters() if p.requires_grad)

    def test_lr_tune_blocks_without_tuned_blocks_is_refused(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`lr_tune_blocks` on a model that tunes no block is an error."""
        model, args = nano_model_and_args
        args.lr_tune_blocks = 2e-6

        with pytest.raises(ValueError, match="keypoint_part_branch_tune_blocks trains no encoder block"):
            get_param_dict(args, model)

    def test_lr_new_parts_off_by_default(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """The default (`None`) builds the same groups as a namespace without the option."""
        model, args = nano_model_and_args
        assert args.lr_new_parts is None
        with_option = [hyperparameters(g) for g in get_param_dict(args, model)]
        del args.lr_new_parts

        assert [hyperparameters(g) for g in get_param_dict(args, model)] == with_option

    def test_lr_part_pieces_changes_only_the_part_pieces(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`lr_part_pieces` sets the LR of the part pieces, in the decoder too; every other parameter is unchanged."""
        model, args = nano_model_and_args
        model.part_region_embed = nn.Linear(4, 4)
        model.transformer.decoder.part_region_mix = nn.Parameter(torch.zeros(3))
        before = {id(p): hyperparameters(g) for g in get_param_dict(args, model) for p in g["params"]}
        args.lr_part_pieces = 2e-5

        after = {id(p): dict(hyperparameters(g)) for g in get_param_dict(args, model) for p in g["params"]}

        piece_ids = {id(p) for n, p in model.named_parameters() if n.startswith(PART_PIECE_PREFIXES)}
        assert len(piece_ids) == 3
        assert after.keys() == before.keys()
        for parameter_id, group in after.items():
            if parameter_id in piece_ids:
                assert group["lr"] == 2e-5
            else:
                assert group == dict(before[parameter_id])

    def test_lr_part_pieces_without_part_pieces_is_refused(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`lr_part_pieces` on a model without part pieces is an error."""
        model, args = nano_model_and_args
        args.lr_part_pieces = 2e-5

        with pytest.raises(ValueError, match="lr_part_pieces is set, but the model has no parameter"):
            get_param_dict(args, model)

    def test_lr_part_pieces_and_lr_new_parts_together_are_refused(
        self, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """Both options set the keypoint fine map's LR: one of them only."""
        model, args = nano_model_and_args
        model.part_region_embed = nn.Linear(4, 4)
        args.lr_part_pieces = 2e-5
        args.lr_new_parts = 2e-5

        with pytest.raises(ValueError, match="lr_part_pieces and lr_new_parts"):
            get_param_dict(args, model)

    def test_lr_part_token_blocks_is_the_lr_of_those_blocks(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`lr_part_token_blocks` replaces the layer-decayed encoder LR of the part-token blocks alone."""
        model, args = nano_model_and_args
        model.part_tokens = SimpleNamespace(blocks=[1, 2])
        before = {id(p): hyperparameters(g) for g in get_param_dict(args, model) for p in g["params"]}
        args.lr_part_token_blocks = 2e-6

        after = {id(p): dict(hyperparameters(g)) for g in get_param_dict(args, model) for p in g["params"]}

        block_ids = {id(p) for n, p in model.named_parameters() if encoder_block_index(n) in {1, 2}}
        assert block_ids
        for parameter_id, group in after.items():
            if parameter_id in block_ids:
                assert group["lr"] == 2e-6
            else:
                assert group == dict(before[parameter_id])

    def test_lr_part_token_blocks_without_part_tokens_is_refused(
        self, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """`lr_part_token_blocks` on a model without part tokens is an error."""
        model, args = nano_model_and_args
        args.lr_part_token_blocks = 2e-6

        with pytest.raises(ValueError, match="lr_part_token_blocks is set, but the model has no part tokens"):
            get_param_dict(args, model)

    def test_train_only_part_pieces_gives_the_optimizer_only_those(
        self, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """After `freeze_all_but_part_pieces` the optimizer holds the part pieces and the part-token blocks alone."""
        model, args = nano_model_and_args
        model.part_region_embed = nn.Linear(4, 4)
        model.part_tokens = SimpleNamespace(blocks=[1])

        freeze_all_but_part_pieces(model)

        grouped = {id(p) for group in get_param_dict(args, model) for p in group["params"]}
        expected = {
            id(p)
            for n, p in model.named_parameters()
            if n.startswith(PART_PIECE_PREFIXES) or encoder_block_index(n) == 1
        }
        assert len(expected) > 2
        assert grouped == expected

    def test_train_only_part_pieces_needs_part_pieces(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """A model without part pieces is refused."""
        model, _ = nano_model_and_args

        with pytest.raises(ValueError, match="train_only_part_pieces needs a model with keypoint_part_regions"):
            freeze_all_but_part_pieces(model)

    def test_one_group_per_distinct_hyperparameter_combination(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """Groups correspond to distinct hyperparameter combinations, not to parameters."""
        model, args = nano_model_and_args

        groups = get_param_dict(args, model)

        assert len(groups) == len({hyperparameters(g) for g in _build_param_dicts(args, model)})

    def test_merge_collapses_groups(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """Fewer groups is the point: it is what keeps `torch.optim`'s multi-tensor kernels batched."""
        model, args = nano_model_and_args

        assert len(get_param_dict(args, model)) < len(_build_param_dicts(args, model))

    def test_each_parameter_keeps_its_own_hyperparameters(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """Layer-wise LR decay and backbone weight decay survive the merge, parameter by parameter."""
        model, args = nano_model_and_args

        merged = {id(p): hyperparameters(group) for group in get_param_dict(args, model) for p in group["params"]}

        assert merged == {id(g["params"]): hyperparameters(g) for g in _build_param_dicts(args, model)}

    def test_norms_and_biases_outside_the_encoder_lose_weight_decay(
        self, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """``weight_decay_norm_bias=False``: decoder biases and norms get 0, decoder linear weights keep the default."""
        model, args = nano_model_and_args
        off = copy.copy(args)
        off.weight_decay_norm_bias = False
        names = {id(p): n for n, p in model.named_parameters()}
        decay = {names[id(g["params"])]: g.get("weight_decay") for g in _build_param_dicts(off, model)}
        decoder = {n: v for n, v in decay.items() if "transformer.decoder" in n}

        assert all(v == 0.0 for n, v in decoder.items() if n.endswith(".bias") or ".norm" in n)
        assert any(v is None for n, v in decoder.items() if n.endswith(".weight") and ".norm" not in n)
        default = _build_param_dicts(args, model)
        assert all("weight_decay" not in g for g in default if "transformer.decoder" in names[id(g["params"])])

    def test_frozen_parameters_are_excluded(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`configure_optimizers` no longer filters the groups, so the grouping itself must drop frozen tensors."""
        model, args = nano_model_and_args
        frozen = model.transformer.decoder
        for parameter in frozen.parameters():
            parameter.requires_grad_(False)

        grouped = {id(p) for group in get_param_dict(args, model) for p in group["params"]}

        assert grouped.isdisjoint({id(p) for p in frozen.parameters()})

    def test_no_group_is_empty(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """An empty group would reach the optimizer as a no-op group; buckets are built from real parameters."""
        model, args = nano_model_and_args

        assert all(group["params"] for group in get_param_dict(args, model))


class TestLegacySchedulerKwargMigration:
    """Migrate scheduler constructor kwargs that followed the pre-merge group topology."""

    def test_lambda_callbacks_collapse_from_two_legacy_groups_to_one(self) -> None:
        """An explicit LambdaLR builds after two equivalent legacy callbacks collapse to one group."""
        callback = constant_lr_lambda
        parameters = [nn.Parameter(torch.zeros(1)), nn.Parameter(torch.ones(1))]
        legacy_groups = [{"params": parameter, "lr": 0.1} for parameter in parameters]
        scheduler_kwargs = {"lr_lambda": [callback, callback]}

        migrated_kwargs = regroup_unmerged_scheduler_kwargs(scheduler_kwargs, legacy_groups)
        optimizer = torch.optim.AdamW([{"params": parameters, "lr": 0.1}])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, **migrated_kwargs)

        assert scheduler.lr_lambdas == [callback]
        assert scheduler_kwargs == {"lr_lambda": [callback, callback]}


class TestConfigureOptimizersUsesMergedGroups:
    """The production optimizer is built from the merged groups, not from a mocked stand-in."""

    def test_optimizer_group_count_matches_the_merged_grouping(
        self, nano_module: RFDETRModelModule, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """`configure_optimizers` passes the merged groups straight through to AdamW."""
        model, args = nano_model_and_args

        optimizer = nano_module.configure_optimizers()["optimizer"]

        assert len(optimizer.param_groups) == len(get_param_dict(args, model))

    def test_optimizer_covers_every_trainable_parameter_once(
        self, nano_module: RFDETRModelModule, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """Dropping `configure_optimizers`' own requires_grad filter must not change what reaches the optimizer."""
        model, _ = nano_model_and_args

        optimizer = nano_module.configure_optimizers()["optimizer"]

        owned = [id(p) for group in optimizer.param_groups for p in group["params"]]
        assert sorted(owned) == sorted(id(p) for p in model.parameters() if p.requires_grad)

    def test_each_parameter_keeps_its_layerwise_learning_rate(
        self, nano_module: RFDETRModelModule, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """Backbone layer-wise LR decay must survive the merge through the real optimizer."""
        model, args = nano_model_and_args

        optimizer = nano_module.configure_optimizers()["optimizer"]

        assigned = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
        assert assigned == {id(group["params"]): group["lr"] for group in _build_param_dicts(args, model)}

    def test_explicit_lambda_scheduler_migrates_legacy_callback_list(
        self, nano_module: RFDETRModelModule, nano_model_and_args: tuple[LWDETR, Any]
    ) -> None:
        """The scheduler constructor receives callbacks regrouped for the merged optimizer topology."""
        model, args = nano_model_and_args
        callback = constant_lr_lambda
        nano_module.train_config = nano_module.train_config.model_copy(
            update={
                "lr_scheduler": "torch.optim.lr_scheduler.LambdaLR",
                "lr_scheduler_kwargs": {"lr_lambda": [callback] * len(_build_param_dicts(args, model))},
            }
        )

        scheduler = nano_module.configure_optimizers()["lr_scheduler"]["scheduler"]

        assert scheduler.lr_lambdas == [callback] * len(get_param_dict(args, model))


class TestUnmergedOptimizerStateMigration:
    """A checkpoint written with one parameter group per parameter still resumes."""

    def test_saved_state_loads_into_the_merged_optimizer(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`Optimizer.load_state_dict` rejects a differing group count, so the migration must run first."""
        model, args = nano_model_and_args
        unmerged = build_adamw([dict(group) for group in _build_param_dicts(args, model)], args)
        step_once(unmerged, model, seed=0)
        checkpoint = {"optimizer_states": [copy.deepcopy(unmerged.state_dict())]}

        regroup_unmerged_optimizer_state(checkpoint)

        merged = build_adamw(get_param_dict(args, model), args)
        merged.load_state_dict(checkpoint["optimizer_states"][0])

        assert len(merged.param_groups) == len(get_param_dict(args, model))

    def test_migrated_state_stays_with_its_own_parameter(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """Reindexing must not hand one parameter's momentum to another."""
        model, args = nano_model_and_args
        unmerged = build_adamw([dict(group) for group in _build_param_dicts(args, model)], args)
        step_once(unmerged, model, seed=0)
        saved = {id(p): unmerged.state[p]["exp_avg"].clone() for g in unmerged.param_groups for p in g["params"]}
        checkpoint = {"optimizer_states": [copy.deepcopy(unmerged.state_dict())]}

        regroup_unmerged_optimizer_state(checkpoint)

        merged = build_adamw(get_param_dict(args, model), args)
        merged.load_state_dict(checkpoint["optimizer_states"][0])

        assert all(
            torch.equal(merged.state[p]["exp_avg"], saved[id(p)]) for g in merged.param_groups for p in g["params"]
        )

    def test_scheduler_lists_collapse_with_the_groups(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """Per-group scheduler lists are positional too, so they must shrink to the merged group count."""
        model, args = nano_model_and_args
        unmerged = build_adamw([dict(group) for group in _build_param_dicts(args, model)], args)
        scheduler = torch.optim.lr_scheduler.LambdaLR(unmerged, lr_lambda=lambda step: 0.5)
        checkpoint = {
            "optimizer_states": [copy.deepcopy(unmerged.state_dict())],
            "lr_schedulers": [copy.deepcopy(scheduler.state_dict())],
        }

        regroup_unmerged_optimizer_state(checkpoint)

        assert len(checkpoint["lr_schedulers"][0]["base_lrs"]) == len(get_param_dict(args, model))

    def test_scheduler_keeps_each_merged_group_base_lr(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """The collapsed `base_lrs` must be the learning rates the merged groups were built with."""
        model, args = nano_model_and_args
        unmerged = build_adamw([dict(group) for group in _build_param_dicts(args, model)], args)
        scheduler = torch.optim.lr_scheduler.LambdaLR(unmerged, lr_lambda=lambda step: 0.5)
        checkpoint = {
            "optimizer_states": [copy.deepcopy(unmerged.state_dict())],
            "lr_schedulers": [copy.deepcopy(scheduler.state_dict())],
        }

        regroup_unmerged_optimizer_state(checkpoint)

        assert checkpoint["lr_schedulers"][0]["base_lrs"] == [g["lr"] for g in get_param_dict(args, model)]

    def test_wrapped_scheduler_lists_collapse_too(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """`_wrap_with_warmup`'s `SequentialLR` nests its wrapped scheduler's own per-group lists one level deeper
        (`_schedulers`), so the collapse must recurse into that nesting instead of only handling the `SequentialLR`
        object's own top-level lists."""
        model, args = nano_model_and_args
        unmerged = build_adamw([dict(group) for group in _build_param_dicts(args, model)], args)
        warmup = torch.optim.lr_scheduler.LinearLR(unmerged, start_factor=0.1, end_factor=1.0, total_iters=2)
        main = torch.optim.lr_scheduler.LambdaLR(unmerged, lr_lambda=lambda step: 0.5)
        scheduler = torch.optim.lr_scheduler.SequentialLR(unmerged, schedulers=[warmup, main], milestones=[2])
        checkpoint = {
            "optimizer_states": [copy.deepcopy(unmerged.state_dict())],
            "lr_schedulers": [copy.deepcopy(scheduler.state_dict())],
        }

        regroup_unmerged_optimizer_state(checkpoint)

        merged_group_count = len(get_param_dict(args, model))
        for wrapped_state in checkpoint["lr_schedulers"][0]["_schedulers"]:
            assert len(wrapped_state["base_lrs"]) == merged_group_count

    def test_wrapped_scheduler_keeps_all_children_when_child_count_matches_legacy_groups(self) -> None:
        """SequentialLR recurses into its children instead of treating them as per-group values."""
        parameters = [nn.Parameter(torch.zeros(1)), nn.Parameter(torch.ones(1))]
        unmerged = torch.optim.AdamW([{"params": parameter, "lr": 0.1} for parameter in parameters])
        warmup = torch.optim.lr_scheduler.LinearLR(unmerged, start_factor=0.1, end_factor=1.0, total_iters=2)
        main = torch.optim.lr_scheduler.LambdaLR(unmerged, lr_lambda=constant_lr_lambda)
        scheduler = torch.optim.lr_scheduler.SequentialLR(unmerged, schedulers=[warmup, main], milestones=[2])
        checkpoint = {
            "optimizer_states": [copy.deepcopy(unmerged.state_dict())],
            "lr_schedulers": [copy.deepcopy(scheduler.state_dict())],
        }

        regroup_unmerged_optimizer_state(checkpoint)

        wrapped_states = checkpoint["lr_schedulers"][0]["_schedulers"]
        assert len(wrapped_states) == 2
        assert all(len(wrapped_state["base_lrs"]) == 1 for wrapped_state in wrapped_states)

    def test_wrapped_scheduler_activates_after_migration(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """The migrated state must let the wrapped scheduler take over at its milestone, not just load."""
        model, args = nano_model_and_args
        unmerged = build_adamw([dict(group) for group in _build_param_dicts(args, model)], args)
        warmup = torch.optim.lr_scheduler.LinearLR(unmerged, start_factor=0.1, end_factor=1.0, total_iters=2)
        main = torch.optim.lr_scheduler.LambdaLR(unmerged, lr_lambda=lambda step: 0.5)
        scheduler = torch.optim.lr_scheduler.SequentialLR(unmerged, schedulers=[warmup, main], milestones=[2])
        checkpoint = {
            "optimizer_states": [copy.deepcopy(unmerged.state_dict())],
            "lr_schedulers": [copy.deepcopy(scheduler.state_dict())],
        }

        regroup_unmerged_optimizer_state(checkpoint)

        merged = build_adamw(get_param_dict(args, model), args)
        merged.load_state_dict(checkpoint["optimizer_states"][0])
        merged_warmup = torch.optim.lr_scheduler.LinearLR(merged, start_factor=0.1, end_factor=1.0, total_iters=2)
        merged_main = torch.optim.lr_scheduler.LambdaLR(merged, lr_lambda=lambda step: 0.5)
        merged_scheduler = torch.optim.lr_scheduler.SequentialLR(
            merged, schedulers=[merged_warmup, merged_main], milestones=[2]
        )
        merged_scheduler.load_state_dict(checkpoint["lr_schedulers"][0])

        merged_scheduler.step()
        merged_scheduler.step()  # crosses the milestone into `main`; raised before the recursive collapse.

    def test_already_merged_state_is_left_alone(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """A checkpoint written after the merge must pass through untouched."""
        model, args = nano_model_and_args
        merged = build_adamw(get_param_dict(args, model), args)
        step_once(merged, model, seed=0)
        checkpoint = {"optimizer_states": [copy.deepcopy(merged.state_dict())]}
        before = copy.deepcopy(checkpoint)

        regroup_unmerged_optimizer_state(checkpoint)

        assert checkpoint["optimizer_states"][0]["param_groups"] == before["optimizer_states"][0]["param_groups"]

    def test_unrecognised_optimizer_state_is_left_alone(self, nano_model_and_args: tuple[LWDETR, Any]) -> None:
        """State that is neither layout (e.g. a custom optimizer's) must pass through untouched."""
        model, args = nano_model_and_args
        checkpoint: dict[str, Any] = {"optimizer_states": [{"state": {}, "param_groups": []}]}
        before = copy.deepcopy(checkpoint)

        regroup_unmerged_optimizer_state(checkpoint)

        assert checkpoint == before
