# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
"""Functions to get params dict."""

from typing import Any, cast

from torch import nn

from rfdetr.models.backbone import Joiner
from rfdetr.models.lwdetr import encoder_block_index
from rfdetr.utilities.logger import get_logger

logger = get_logger()


# Parameter-name prefixes of the parts with their own LR when ``lr_new_parts`` is set: the projectors (also the
# cross-attention one) and the keypoint fine map. They start from random weights when a checkpoint's encoder is
# replaced (``rfdetr.models.weights.drop_foreign_backbone``).
NEW_PART_PREFIXES = ("backbone.0.projector.", "backbone.0.cross_attn_projector.", "transformer.kp_fine_map.")

# Parameter-name prefixes of the part-region pieces (``ModelConfig.keypoint_part_regions``) that no earlier checkpoint
# has: the in-box head, the part-box positional query and the part units' "no person" token. With
# ``TrainConfig.part_region_heads_only`` only these train.
PART_REGION_PREFIXES = ("part_region_embed.", "transformer.decoder.part_region_pos_head.", "transformer.part_unit_")

# Parameter-name prefixes of every piece the part-region model adds to a checkpoint trained without it (each is
# reported new by ``rfdetr.models.weights.load_pretrain_weights``): the part-region pieces, the part units' template,
# the read mix of the part boxes, the part tokens and the keypoint fine map. ``TrainConfig.lr_part_pieces`` and
# ``TrainConfig.train_only_part_pieces`` act on these.
PART_PIECE_PREFIXES = PART_REGION_PREFIXES + (
    "part_unit_template",
    "transformer.decoder.part_region_mix",
    "part_tokens.",
    "transformer.kp_fine_map.",
)


def part_token_blocks(model: nn.Module) -> list[int]:
    """The encoder blocks (0-based) that run the model's part tokens; empty without part tokens.

    Examples:
        >>> part_token_blocks(nn.Linear(2, 2))
        []
    """
    part_tokens = getattr(model, "part_tokens", None)
    return [] if part_tokens is None else [int(block) for block in part_tokens.blocks]


def freeze_all_but_part_pieces(model: nn.Module) -> int:
    """Freeze every parameter outside :data:`PART_PIECE_PREFIXES` and the part-token encoder blocks.

    The split of "S2HAND: Accuracy-Preservation Trade-Offs for Hand Specialization in Whole-Body Pose Models"
    (https://arxiv.org/abs/2611.10416): the new hand pieces and a few encoder blocks train, the rest of the trained
    model stays as it is.

    Args:
        model: A model built with ``keypoint_part_regions``.

    Returns:
        Number of trainable parameter tensors.

    Raises:
        ValueError: If the model has no trainable part piece.

    Examples:
        >>> model = nn.ModuleDict({"part_tokens": nn.Linear(2, 2), "keypoint_embed": nn.Linear(2, 2)})
        >>> model.part_tokens.blocks = []
        >>> freeze_all_but_part_pieces(model)
        2
        >>> [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        ['part_tokens.weight', 'part_tokens.bias']
    """
    blocks = set(part_token_blocks(model))
    pieces = 0
    trainable = 0
    for name, parameter in model.named_parameters():
        if name.startswith(PART_PIECE_PREFIXES):
            pieces += int(parameter.requires_grad)
            trainable += int(parameter.requires_grad)
        elif encoder_block_index(name) in blocks:
            trainable += int(parameter.requires_grad)
        else:
            parameter.requires_grad_(False)
    if pieces == 0:
        raise ValueError("train_only_part_pieces needs a model with keypoint_part_regions")
    return trainable


def freeze_all_but_part_region_heads(model: nn.Module) -> int:
    """Freeze every parameter outside :data:`PART_REGION_PREFIXES` and return the number left trainable.

    Args:
        model: A model built with ``keypoint_part_regions``.

    Returns:
        Number of trainable parameter tensors (all of them under :data:`PART_REGION_PREFIXES`).

    Raises:
        ValueError: If the model has no trainable part-region parameter.

    Examples:
        >>> model = nn.ModuleDict({"part_region_embed": nn.Linear(2, 2), "keypoint_embed": nn.Linear(2, 2)})
        >>> freeze_all_but_part_region_heads(model)
        2
        >>> [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        ['part_region_embed.weight', 'part_region_embed.bias']
    """
    trainable = 0
    for name, parameter in model.named_parameters():
        if name.startswith(PART_REGION_PREFIXES):
            trainable += int(parameter.requires_grad)
        else:
            parameter.requires_grad_(False)
    if trainable == 0:
        raise ValueError("part_region_heads_only needs a model with keypoint_part_regions")
    return trainable


def get_vit_lr_decay_rate(name: str, lr_decay_rate: float = 1.0, num_layers: int = 12) -> float:
    """Calculate lr decay rate for different ViT blocks.

    Args:
        name: parameter name.
        lr_decay_rate: base lr decay rate.
        num_layers: number of ViT blocks.

    Returns:
        lr decay rate for the given parameter.
    """
    # NOTE: near-duplicate of get_dinov2_lr_decay_rate in models/backbone/backbone.py (same formula,
    # different layer-key pattern: this matches ".blocks.", that matches ".layer.").
    # If updating this formula, update the sibling too.
    layer_id = num_layers + 1
    if name.startswith("backbone"):
        if ".pos_embed" in name or ".patch_embed" in name:
            layer_id = 0
        elif ".blocks." in name and ".residual." not in name:
            layer_id = int(name[name.find(".blocks.") :].split(".")[2]) + 1
    logger.debug(f"name: {name}, lr_decay: {lr_decay_rate ** (num_layers + 1 - layer_id)}")
    return lr_decay_rate ** (num_layers + 1 - layer_id)


def get_vit_weight_decay_rate(name: str, weight_decay_rate: float = 1.0) -> float:
    """Calculate weight decay rate for different ViT parameters.

    Args:
        name: parameter name.
        weight_decay_rate: base weight decay rate.

    Returns:
        weight decay rate for the given parameter.
    """
    if ("gamma" in name) or ("pos_embed" in name) or ("rel_pos" in name) or ("bias" in name) or ("norm" in name):
        weight_decay_rate = 0.0
    logger.debug(f"name: {name}, weight_decay rate: {weight_decay_rate}")
    return weight_decay_rate


def norm_and_bias_ids(model: nn.Module) -> set[int]:
    """``id`` of every bias and of every parameter of a normalisation layer (class name contains ``Norm``).

    Examples:
        >>> model = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2), nn.Conv2d(2, 2, 1, bias=False), nn.BatchNorm2d(2))
        >>> ids = norm_and_bias_ids(model)
        >>> [id(p) in ids for p in model.parameters()]
        [False, True, True, True, False, True, True]
    """
    ids = {id(p) for n, p in model.named_parameters() if n.rsplit(".", 1)[-1] == "bias"}
    for module in model.modules():
        if "norm" in type(module).__name__.lower():
            ids.update(id(p) for p in module.parameters(recurse=False))
    return ids


def _hyperparameter_key(param_group: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Return the hyperparameter overrides of ``param_group``, without its parameters.

    Values are compared by ``repr`` so a group carrying an unhashable setting (a third-party
    optimizer's list-valued option, say) still yields a key. Distinct floats keep distinct ``repr``,
    and anything without a value-based ``repr`` lands in its own bucket, which under-merges rather
    than merging two differently configured parameters.

    Args:
        param_group: A single optimizer parameter group.

    Returns:
        The group's non-``params`` items, sorted by key so groups configured identically compare equal.
    """
    return tuple(sorted((key, repr(value)) for key, value in param_group.items() if key != "params"))


def _merge_buckets(param_dicts: list[dict[str, Any]]) -> list[list[int]]:
    """Bucket ``param_dicts`` indices by hyperparameter overrides, in first-appearance order.

    Args:
        param_dicts: Single-parameter groups as built by :func:`_build_param_dicts`.

    Returns:
        One list of ``param_dicts`` indices per distinct hyperparameter combination.
    """
    buckets: dict[tuple[tuple[str, str], ...], list[int]] = {}
    ordered: list[list[int]] = []
    for index, param_group in enumerate(param_dicts):
        key = _hyperparameter_key(param_group)
        bucket = buckets.get(key)
        if bucket is None:
            bucket = buckets[key] = []
            ordered.append(bucket)
        bucket.append(index)
    return ordered


def _build_param_dicts(args: Any, model_without_ddp: nn.Module) -> list[dict[str, Any]]:
    """Build one single-parameter group per trainable parameter, with its LR/weight-decay overrides.

    Args:
        args: Namespace supplying the learning-rate and weight-decay knobs.
        model_without_ddp: The model whose parameters the optimizer will own.

    Returns:
        One group per trainable parameter, ordered head/neck parameters first, then backbone, then
        decoder. :func:`get_param_dict` merges these; the order is also the parameter order of
        checkpoints written before that merge.
    """
    assert isinstance(model_without_ddp.backbone, Joiner)
    backbone = cast("Any", model_without_ddp.backbone[0])
    backbone_named_param_lr_pairs = backbone.get_named_param_lr_pairs(args, prefix="backbone.0")
    backbone_param_lr_pairs = [param_dict for _, param_dict in backbone_named_param_lr_pairs.items()]
    lr_tune_blocks = getattr(args, "lr_tune_blocks", None)
    if lr_tune_blocks is not None:
        # Block tuning (``keypoint_part_branch_tune_blocks``): the tuned encoder blocks get this LR in place of the
        # layer-decayed encoder LR. ``None`` (the default) leaves every group as it was.
        tuned = [name for name in backbone_named_param_lr_pairs if encoder_block_index(name) is not None]
        if not tuned or not getattr(args, "keypoint_part_branch_tune_blocks", None):
            raise ValueError("lr_tune_blocks is set, but keypoint_part_branch_tune_blocks trains no encoder block")
        for name in tuned:
            backbone_named_param_lr_pairs[name]["lr"] = lr_tune_blocks
    lr_part_token_blocks = getattr(args, "lr_part_token_blocks", None)
    if lr_part_token_blocks is not None:
        # The encoder blocks that run the part tokens get this LR in place of the layer-decayed encoder LR.
        blocks = set(part_token_blocks(model_without_ddp))
        if not blocks:
            raise ValueError("lr_part_token_blocks is set, but the model has no part tokens")
        for name in backbone_named_param_lr_pairs:
            if encoder_block_index(name) in blocks:
                backbone_named_param_lr_pairs[name]["lr"] = lr_part_token_blocks

    decoder_key = "transformer.decoder"
    decoder_params = [p for n, p in model_without_ddp.named_parameters() if decoder_key in n and p.requires_grad]

    decoder_param_lr_pairs = [{"params": param, "lr": args.lr * args.lr_component_decay} for param in decoder_params]

    other_params = [
        p
        for n, p in model_without_ddp.named_parameters()
        if (n not in backbone_named_param_lr_pairs and decoder_key not in n and p.requires_grad)
    ]
    other_param_dicts = [{"params": param, "lr": args.lr} for param in other_params]
    lr_new_parts = getattr(args, "lr_new_parts", None)
    if lr_new_parts is not None:
        # Own LR for the parts that started from random weights next to trained ones: the projectors and the
        # keypoint fine map. ``None`` (the default) leaves every group as it was.
        new_part_ids = {
            id(p)
            for n, p in model_without_ddp.named_parameters()
            if n.startswith(NEW_PART_PREFIXES) and p.requires_grad
        }
        if not new_part_ids:
            raise ValueError(f"lr_new_parts is set, but the model has no parameter under {NEW_PART_PREFIXES}")
        for group in other_param_dicts:
            if id(group["params"]) in new_part_ids:
                group["lr"] = lr_new_parts

    lr_part_pieces = getattr(args, "lr_part_pieces", None)
    if lr_part_pieces is not None:
        # Own LR for the pieces the part-region model adds (in the decoder too, without the component decay).
        if lr_new_parts is not None:
            raise ValueError("lr_part_pieces and lr_new_parts both set an LR for the keypoint fine map: set one")
        piece_ids = {
            id(p)
            for n, p in model_without_ddp.named_parameters()
            if n.startswith(PART_PIECE_PREFIXES) and p.requires_grad
        }
        if not piece_ids:
            raise ValueError(f"lr_part_pieces is set, but the model has no parameter under {PART_PIECE_PREFIXES}")
        for group in other_param_dicts + decoder_param_lr_pairs:
            if id(group["params"]) in piece_ids:
                group["lr"] = lr_part_pieces

    lr_anyup_gate = getattr(args, "lr_anyup_gate", None)
    if lr_anyup_gate is not None:
        # Own LR for the keypoint fine map's AnyUp gate (it starts at 0 and has to travel to about 1).
        gate = getattr(getattr(model_without_ddp.transformer, "kp_fine_map", None), "anyup_gate", None)
        if gate is None:
            raise ValueError("lr_anyup_gate is set, but the model has no AnyUp gate (keypoint_fine_anyup_gated)")
        for group in other_param_dicts:
            if group["params"] is gate:
                group["lr"] = lr_anyup_gate

    if not getattr(args, "weight_decay_norm_bias", True):
        # No weight decay on the norms and biases outside the encoder (the encoder's groups already have none).
        no_decay = norm_and_bias_ids(model_without_ddp)
        for group in decoder_param_lr_pairs + other_param_dicts:
            if id(group["params"]) in no_decay:
                group["weight_decay"] = 0.0

    final_param_dicts = other_param_dicts + backbone_param_lr_pairs + decoder_param_lr_pairs

    return final_param_dicts


def get_param_dict(args: Any, model_without_ddp: nn.Module) -> list[dict[str, Any]]:
    """Build optimizer parameter groups with layer-wise LR (and backbone weight-decay) overrides.

    Parameters that end up configured identically share one group: ``torch.optim``'s foreach and
    fused kernels batch a group's parameters into a single multi-tensor launch, so one group per
    parameter would run ~500 single-tensor launches (and ~500 Python iterations of the optimizer's
    per-group loop) per step instead of one launch per distinct configuration.

    Args:
        args: Namespace supplying ``lr``, ``lr_encoder``, ``lr_component_decay``,
            ``lr_vit_layer_decay``, ``weight_decay``, and ``out_feature_indexes``.
        model_without_ddp: The model whose parameters the optimizer will own.

    Returns:
        Optimizer parameter groups, each holding every trainable parameter that shares its
        hyperparameter overrides.
    """
    param_dicts = _build_param_dicts(args, model_without_ddp)
    return [
        {
            **{key: value for key, value in param_dicts[bucket[0]].items() if key != "params"},
            "params": [param_dicts[index]["params"] for index in bucket],
        }
        for bucket in _merge_buckets(param_dicts)
    ]


def regroup_unmerged_scheduler_kwargs(
    scheduler_kwargs: dict[str, Any], unmerged_param_groups: list[dict[str, Any]]
) -> dict[str, Any]:
    """Collapse legacy ``LambdaLR`` callbacks onto the merged optimizer groups.

    Legacy RF-DETR versions created one optimizer group per parameter. A dotted
    ``LambdaLR`` configuration could therefore provide one ``lr_lambda`` callback
    per parameter, while the current optimizer merges parameters with identical
    hyperparameters before the scheduler constructor validates that list. This
    helper returns a copy with one callback per merged group when every callback
    in that group is the same object.

    Args:
        scheduler_kwargs: Explicit scheduler constructor keyword arguments.
        unmerged_param_groups: Legacy single-parameter groups in their original order.

    Returns:
        Scheduler keyword arguments compatible with the merged group layout.

    Raises:
        ValueError: If one merged group would need distinct ``lr_lambda`` callbacks.
    """
    lr_lambdas = scheduler_kwargs.get("lr_lambda")
    if not isinstance(lr_lambdas, list) or len(lr_lambdas) != len(unmerged_param_groups):
        return scheduler_kwargs

    buckets = _merge_buckets(unmerged_param_groups)
    regrouped_lambdas: list[Any] = []
    for bucket in buckets:
        callbacks = [lr_lambdas[index] for index in bucket]
        if any(callback is not callbacks[0] for callback in callbacks[1:]):
            raise ValueError(
                "Cannot merge optimizer groups with distinct LambdaLR callbacks. "
                "Use one shared callback for parameters that share optimizer hyperparameters, "
                "or keep those parameters in separate optimizer groups."
            )
        regrouped_lambdas.append(callbacks[0])

    regrouped_kwargs = dict(scheduler_kwargs)
    regrouped_kwargs["lr_lambda"] = regrouped_lambdas
    return regrouped_kwargs


def regroup_unmerged_optimizer_state(checkpoint: dict[str, Any]) -> None:
    """Rewrite one-group-per-parameter optimizer/scheduler state onto the merged parameter groups.

    :func:`get_param_dict` used to emit one parameter group per parameter, so ``torch.optim`` numbered
    the saved optimizer state by each parameter's position in that layout, and every per-group
    scheduler list (``base_lrs``, ``_last_lr``, ``lr_lambdas``, ``min_lrs``) had one entry per
    parameter. Groups now hold every parameter sharing their hyperparameters — a group count
    ``Optimizer.load_state_dict`` rejects outright — so reindex the saved state rather than fail the
    resume.

    Each optimizer's scheduler state is collapsed alongside it, matched by position the way
    PyTorch Lightning stores the two lists.

    The merged layout is derived from the saved groups themselves: bucketing them by the
    hyperparameters they recorded, in the order they were saved, reproduces the buckets
    :func:`get_param_dict` builds for the same run, since those are the same parameters in the same
    order. State already saved in the merged layout has groups holding several parameters and is left
    untouched.

    Args:
        checkpoint: Checkpoint dict carrying ``optimizer_states`` (and optionally ``lr_schedulers``),
            mutated in-place.
    """
    scheduler_states = checkpoint.get("lr_schedulers") or []
    for index, optimizer_state in enumerate(checkpoint.get("optimizer_states") or []):
        saved_groups = optimizer_state.get("param_groups") or []
        if not saved_groups or any(len(saved_group["params"]) != 1 for saved_group in saved_groups):
            continue
        buckets = _merge_buckets(saved_groups)
        saved_state = optimizer_state.get("state", {})
        merged_state: dict[int, Any] = {}
        merged_groups: list[dict[str, Any]] = []
        slot = 0
        for bucket in buckets:
            merged_group = {key: value for key, value in saved_groups[bucket[0]].items() if key != "params"}
            slots = []
            for unmerged_index in bucket:
                saved_id = saved_groups[unmerged_index]["params"][0]
                if saved_id in saved_state:
                    merged_state[slot] = saved_state[saved_id]
                slots.append(slot)
                slot += 1
            merged_group["params"] = slots
            merged_groups.append(merged_group)
        optimizer_state["state"] = merged_state
        optimizer_state["param_groups"] = merged_groups
        if index < len(scheduler_states):
            _regroup_scheduler_lists(scheduler_states[index], len(saved_groups), buckets)
        if len(merged_groups) < len(saved_groups):
            logger.info(
                "Regrouped resumed optimizer state from %d single-parameter groups onto %d merged groups.",
                len(saved_groups),
                len(merged_groups),
            )


def _regroup_scheduler_lists(scheduler_state: dict[str, Any], unmerged_count: int, buckets: list[list[int]]) -> None:
    """Collapse a scheduler's per-parameter-group lists the way its optimizer's groups were collapsed.

    A composite scheduler (``SequentialLR``, ``ChainedScheduler``) nests its wrapped schedulers' own
    state dicts under a ``_schedulers`` list rather than holding per-group lists at the top level, so
    those nested dicts need the same collapse applied recursively.

    Args:
        scheduler_state: Saved scheduler state, mutated in-place.
        unmerged_count: Number of parameter groups the scheduler state was saved with.
        buckets: Saved-group indices per merged group, as produced by :func:`_merge_buckets`.
    """
    # A bucket's parameters all shared one group's hyperparameters before the merge, so its first
    # entry is the value the merged group inherits.
    for key, value in scheduler_state.items():
        if key == "_schedulers" and isinstance(value, list):
            for nested_state in value:
                if isinstance(nested_state, dict):
                    _regroup_scheduler_lists(nested_state, unmerged_count, buckets)
        elif isinstance(value, list) and len(value) == unmerged_count:
            scheduler_state[key] = [value[bucket[0]] for bucket in buckets]
