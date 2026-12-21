# ------------------------------------------------------------------------
# COMET3D: modified for the DINOv3 ConvNeXt and ViT backbones (warm start across backbones)
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Adapted from RF-DETR (original notice below). Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Shared weight-loading and LoRA application utilities.

Provides the canonical implementations of pretrained checkpoint loading and LoRA adapter injection, used by both the L1
inference facade (``rfdetr.detr``) and the L2 LightningModule (``rfdetr.training.module_model``).

The weight-loading logic is taken from ``RFDETRModelModule._load_pretrain_weights`` in ``module_model.py`` (more
complete: Pydantic-aware user-override detection, auto-alignment for fine-tuned checkpoints) and augmented with class-
name extraction from ``detr.py:_load_pretrain_weights_into``.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.assets.model_weights import download_pretrain_weights, validate_pretrain_weights
from rfdetr.config import ModelConfig
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.backbone.dinov2 import DinoV2
from rfdetr.models.lwdetr import LWDETR
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.state_dict import _ckpt_args_get, remap_projector_to_cross_attn, validate_checkpoint_compatibility

logger = get_logger()

__all__ = ["load_pretrain_weights", "apply_lora", "interpolate_position_embeddings"]

_PE_KEY_SUFFIX = "embeddings.position_embeddings"

# Query-related parameters that LWDETR packs as nn.Embedding(num_queries * group_detr, ...).
# Any new query parameter packed the same way must be added here.
_QUERY_PARAM_SUFFIXES: tuple[str, ...] = ("refpoint_embed.weight", "query_feat.weight")


def _is_query_param(name: str) -> bool:
    """Return whether *name* is a state-dict key for a packed query parameter.

    Single source of truth for the ``_QUERY_PARAM_SUFFIXES`` suffix match, so every call site agrees on which keys are
    reshaped per group.

    Args:
        name: A checkpoint / model ``state_dict`` key.

    Returns:
        ``True`` when the key ends with one of ``_QUERY_PARAM_SUFFIXES``.

    Examples:
        >>> _is_query_param("transformer.refpoint_embed.weight")
        True
        >>> _is_query_param("class_embed.weight")
        False
    """
    return name.endswith(_QUERY_PARAM_SUFFIXES)


def _slice_query_param_per_group(
    tensor: Tensor,
    ckpt_num_queries: int,
    ckpt_group_detr: int,
    target_num_queries: int,
    target_group_detr: int,
) -> Tensor:
    """Slice a ``refpoint_embed`` / ``query_feat`` weight preserving per-group structure.

    ``LWDETR`` packs query embeddings as ``nn.Embedding(num_queries * group_detr, ...)`` where group ``g`` occupies the
    contiguous slot range ``[g * num_queries, (g + 1) * num_queries)`` (see ``LWDETR.__init__`` and ``LWDETR.forward``
    in ``models/lwdetr.py``).  When ``num_queries`` decreases and ``group_detr > 1``, a flat ``tensor[:
    target_num_queries * target_group_detr]`` slice silently scrambles groups: the tail of group 0 winds up in what
    should be group 1's slots, and so on.  At inference only group 0 is read so the bug is invisible, but for
    training-resume it corrupts groups 1+.

    This helper does the right thing per group:

    * ``num_queries`` decrease (``target_num_queries < ckpt_num_queries``) →
      keep the first ``target_num_queries`` slots of each retained group.
    * ``group_detr`` decrease (``target_group_detr < ckpt_group_detr``) →
      drop tail groups; retained groups stay pretrained.
    * Either dimension expands, or one shrinks while the other expands →
      return whatever per-group sub-tensor can be built (``min(target, ckpt)`` along each axis). The result has fewer
      rows than the model expects, so ``load_state_dict`` will raise a shape mismatch immediately.

    When the tensor's flat length disagrees with ``ckpt_num_queries * ckpt_group_detr`` (corrupt or unexpected
    checkpoint shape), fall back to the legacy flat slice so loading continues with the same behavior the codebase had
    before this fix.

    Args:
        tensor: The checkpoint tensor for ``refpoint_embed.weight`` or
            ``query_feat.weight``.
        ckpt_num_queries: ``num_queries`` recorded in the checkpoint's training args.
        ckpt_group_detr: ``group_detr`` recorded in the checkpoint's training args.
        target_num_queries: ``num_queries`` configured for the model.
        target_group_detr: ``group_detr`` configured for the model.

    Returns:
        A tensor whose layout matches the model's configured packing for the decrease-or-equal cases, or a per-group
        sub-tensor built from ``min(target, ckpt)`` along each axis for the expansion case (which ``load_state_dict``
        will then reject on shape mismatch).

    Raises:
        ValueError: If any of ``ckpt_num_queries``, ``ckpt_group_detr``,
            ``target_num_queries``, or ``target_group_detr`` is ≤ 0.
    """
    if ckpt_num_queries <= 0 or ckpt_group_detr <= 0 or target_num_queries <= 0 or target_group_detr <= 0:
        raise ValueError(
            f"_slice_query_param_per_group: all dimension args must be positive; "
            f"got ckpt_num_queries={ckpt_num_queries}, ckpt_group_detr={ckpt_group_detr}, "
            f"target_num_queries={target_num_queries}, target_group_detr={target_group_detr}."
        )

    expected_total = ckpt_num_queries * ckpt_group_detr
    if tensor.shape[0] != expected_total:
        # Args inconsistent with tensor shape — fall back to legacy flat slice.
        logger.warning(
            "_slice_query_param_per_group: checkpoint args claim %d × %d = %d rows "
            "but tensor has %d rows; falling back to flat slice. Per-group structure "
            "may be scrambled if group_detr > 1.",
            ckpt_num_queries,
            ckpt_group_detr,
            expected_total,
            tensor.shape[0],
        )
        return tensor[: target_num_queries * target_group_detr]

    if target_num_queries == ckpt_num_queries and target_group_detr == ckpt_group_detr:
        return tensor

    keep_groups = min(target_group_detr, ckpt_group_detr)
    keep_per_group = min(target_num_queries, ckpt_num_queries)
    pieces = [tensor[g * ckpt_num_queries : g * ckpt_num_queries + keep_per_group] for g in range(keep_groups)]
    return torch.cat(pieces, dim=0)


def _filter_intentional_keys(keys: list[str]) -> list[str]:
    """Return *keys* with intentional-reinit/trim entries removed.

    Matching is boundary-aware: a pattern matches a key when the pattern appears at the start of the key or immediately
    after a module separator (``.``).  This prevents substring collisions where a pattern like ``"class_embed."`` would
    inadvertently match a key belonging to an unrelated module (e.g. ``"class_embed_projection.weight"`` is safe because
    ``class_embed_projection.`` ≠ ``class_embed.``, but using a plain ``in`` check against longer ambiguous strings is
    fragile by design).
    """
    # Substrings identifying state-dict keys that ``load_pretrain_weights`` is
    # *expected* to have to reconcile (head reinitialisation and per-group query
    # trimming).  Keys matching any of these are filtered from the partial-load
    # warning so it only fires on *unexpected* mismatches that indicate a real
    # config / checkpoint incompatibility.
    intentional_patterns: tuple[str, ...] = (
        "class_embed.",
        "bbox_embed.",
        *_QUERY_PARAM_SUFFIXES,
        "enc_out_class_embed.",
        "enc_out_bbox_embed.",
        # The preview keypoint checkpoint still stores the old standalone
        # MLP projection head, but the current GroupPose inference path no
        # longer consumes it.
        "keypoint_head.keypoint_proj.",
    )

    def _is_intentional(key: str) -> bool:
        return any(key.startswith(pat) or f".{pat}" in key for pat in intentional_patterns)

    return [k for k in keys if not _is_intentional(k)]


def drop_foreign_backbone(checkpoint_state: dict[str, Any], model_state: dict[str, Any]) -> bool:
    """Drop the backbone weights of a checkpoint whose encoder is a different family from the model's.

    A checkpoint trained with the DINOv2 ViT shares no encoder parameter name with a DINOv3 ConvNeXt model, and only
    the token names (``embeddings.cls_token``, ``embeddings.mask_token``) with a DINOv3 ViT model. The encoder is
    foreign when the checkpoint has fewer than half of the model's encoder parameter names (the same family has all
    of them). Its projector was also built for the other encoder's features, so every ``backbone.0.*`` weight is
    dropped; the decoder and heads still load. The model's encoder then keeps its own (hub) weights and the projector
    starts fresh.

    Args:
        checkpoint_state: The checkpoint's ``"model"`` dict (mutated in place).
        model_state: The model's ``state_dict()``.

    Returns:
        True when backbone weights were dropped.

    Examples:
        >>> ckpt = {"backbone.0.encoder.a": 1, "backbone.0.projector.p": 2, "transformer.w": 3}
        >>> drop_foreign_backbone(ckpt, {"backbone.0.encoder.b": 0, "transformer.w": 0})
        True
        >>> sorted(ckpt)
        ['transformer.w']
        >>> same = {"backbone.0.encoder.a": 1, "backbone.0.encoder.b": 2}
        >>> drop_foreign_backbone(same, {"backbone.0.encoder.a": 0, "backbone.0.encoder.b": 0})
        False
        >>> tokens_only = {"backbone.0.encoder.cls": 1, "backbone.0.encoder.x": 2}
        >>> model = {"backbone.0.encoder.cls": 0, "backbone.0.encoder.y": 0, "backbone.0.encoder.z": 0}
        >>> drop_foreign_backbone(tokens_only, model)
        True
    """
    encoder_prefix = "backbone.0.encoder."
    ckpt_encoder = {k for k in checkpoint_state if k.startswith(encoder_prefix)}
    model_encoder = {k for k in model_state if k.startswith(encoder_prefix)}
    if not ckpt_encoder or not model_encoder or 2 * len(ckpt_encoder & model_encoder) >= len(model_encoder):
        return False
    dropped = [k for k in checkpoint_state if k.startswith("backbone.0.")]
    for key in dropped:
        del checkpoint_state[key]
    logger.warning(
        "Checkpoint backbone differs from the model's encoder: dropped %d backbone.0.* weights (encoder and "
        "projector); decoder and heads still load, the projector starts from scratch.",
        len(dropped),
    )
    return True


def inflate_deform_attn_levels(checkpoint_state: dict[str, Any], nn_model: torch.nn.Module) -> list[str]:
    """Spread the per-level tensors of single-level deformable attentions over the model's levels (in place).

    A checkpoint whose decoder read one feature level (the DINOv2 P4 map) has ``sampling_offsets`` and
    ``attention_weights`` rows for one level; a model reading P3 / P4 / P5 needs rows for three. Each level gets a copy
    of the trained rows, the inflation of "Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset"
    (https://arxiv.org/abs/1705.07750, 2-D weights repeated along the new axis). Equal attention logits split each
    trained weight evenly over the levels (softmax over levels x points), so when every level holds the map the
    checkpoint read (the aim of backbone alignment), the attention returns what it returned before. Sampling offsets
    need no per-level scaling where the reference is a box (``lite_refpoint_refine`` with ``bbox_reparam``): the offset
    is then relative to the box, not to the level's grid.

    Args:
        checkpoint_state: The checkpoint's ``"model"`` dict (mutated in place).
        nn_model: The model; its ``MSDeformAttn`` modules give heads, levels and points.

    Returns:
        The checkpoint keys that were inflated.

    Examples:
        >>> attn = MSDeformAttn(8, n_levels=3, n_heads=2, n_points=2)
        >>> model = torch.nn.ModuleDict({"attn": attn})
        >>> one = MSDeformAttn(8, n_levels=1, n_heads=2, n_points=2)
        >>> state = {f"attn.{k}": v for k, v in one.state_dict().items()}
        >>> from unittest import mock
        >>> with mock.patch("rfdetr.models.weights.logger"):  # keep the info line out of the doctest output
        ...     len(inflate_deform_attn_levels(state, model))
        4
        >>> state["attn.sampling_offsets.weight"].shape, state["attn.attention_weights.bias"].shape
        (torch.Size([24, 8]), torch.Size([12]))
    """
    inflated: list[str] = []
    for name, module in nn_model.named_modules():
        if not isinstance(module, MSDeformAttn) or module.n_levels == 1:
            continue
        for param, per_level in (("sampling_offsets", 2 * module.n_points), ("attention_weights", module.n_points)):
            for kind in ("weight", "bias"):
                key = f"{name}.{param}.{kind}" if name else f"{param}.{kind}"
                tensor = checkpoint_state.get(key)
                if tensor is None or tensor.shape[0] != module.n_heads * per_level:
                    continue
                trailing = tuple(tensor.shape[1:])
                levels = tensor.reshape(module.n_heads, 1, per_level, *trailing)
                checkpoint_state[key] = (
                    levels.expand(module.n_heads, module.n_levels, per_level, *trailing)
                    .reshape(module.n_heads * module.n_levels * per_level, *trailing)
                    .clone()
                )
                inflated.append(key)
    if inflated:
        logger.info("Deformable attention: %d single-level tensors spread over the model's levels", len(inflated))
    return inflated


def init_keypoint_dn_label_embed(nn_model: torch.nn.Module) -> bool:
    """Start every row of the keypoint denoising label embedding at the mean of the model's trained query features.

    The denoising queries (``rfdetr.models.keypoint_dn``) take their content from this embedding; the matching
    queries take theirs from ``query_feat``. Started at that mean, a denoising query is an average matching query
    placed at its noised person: the trained decoder reads it as it reads its own queries, with no random start.

    Args:
        nn_model: The model, after its checkpoint weights were loaded.

    Returns:
        True when the embedding was set (the model has one and has ``query_feat``).

    Examples:
        >>> model = torch.nn.Module()
        >>> model.query_feat = torch.nn.Embedding(4, 2)
        >>> _ = torch.nn.init.constant_(model.query_feat.weight, 3.0)
        >>> model.keypoint_dn_label_embed = torch.nn.Embedding(2, 2)
        >>> from unittest import mock
        >>> with mock.patch("rfdetr.models.weights.logger"):  # keep the info line out of the doctest output
        ...     init_keypoint_dn_label_embed(model), model.keypoint_dn_label_embed.weight.tolist()
        (True, [[3.0, 3.0], [3.0, 3.0]])
    """
    embed = getattr(nn_model, "keypoint_dn_label_embed", None)
    query_feat = getattr(nn_model, "query_feat", None)
    if embed is None or query_feat is None:
        return False
    with torch.no_grad():
        embed.weight.copy_(query_feat.weight.mean(dim=0, keepdim=True).expand_as(embed.weight))
    logger.info("Keypoint denoising: label embedding set to the mean of the trained query features")
    return True


# Part-region start from a part-anchor model with box output: (prefix in that checkpoint, prefix in this model).
PART_REGION_INIT_MAP = (
    ("part_keypoint_embed.", "part_region_embed."),
    ("transformer.decoder.part_anchor_pos_head.", "transformer.decoder.part_region_pos_head."),
    ("transformer.part_unit_no_person", "transformer.part_unit_no_person"),
    ("transformer.kp_fine_map.stem.", "transformer.kp_fine_map.stem."),
)


def transplant_part_region_weights(nn_model: torch.nn.Module, source_state: dict[str, Tensor]) -> list[str]:
    """Copy the part-region pieces of ``nn_model`` from the state of a part-anchor or part-region model (in place).

    Copied (``PART_REGION_INIT_MAP``): the in-box head, the part-box positional query, the "no person" token and the
    keypoint fine map's image convolutions, each only where ``nn_model`` has it. The fine map's fusion is not copied:
    it was trained on the other model's keypoint map. The last layers of the in-box head and of the positional
    query are set to zero: here the in-box head is a correction of the keypoint head's output and the positional
    query an addition to the tokens, so the model starts as the one it was loaded from. (Copied whole, they were
    trained on the other model's tokens and broke the face and hand start: job 273404, epoch 0 face 30.0, hands
    24.2 / 21.6 against 79.8 / 56.0 / 53.7.)

    Args:
        nn_model: A model with ``keypoint_part_regions``.
        source_state: State dict of the part-anchor model, or of a part-region model (same names as ``nn_model``).

    Returns:
        The keys of ``nn_model`` that were written.

    Raises:
        ValueError: If ``nn_model`` has no part-region head, or a tensor is missing from ``source_state`` or has
            another shape there.

    Examples:
        >>> model = torch.nn.ModuleDict({"part_region_embed": torch.nn.ModuleDict({"layers": torch.nn.ModuleList(
        ...     [torch.nn.Linear(2, 2), torch.nn.Linear(2, 8)])})})
        >>> source = {f"part_keypoint_embed.layers.{i}.{name}": torch.ones_like(value)
        ...           for i, layer in enumerate(model["part_region_embed"]["layers"])
        ...           for name, value in layer.named_parameters()}
        >>> len(transplant_part_region_weights(model, source))
        4
        >>> layers = model["part_region_embed"]["layers"]
        >>> layers[0].bias.tolist(), layers[1].bias.tolist()
        ([1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    """
    state = nn_model.state_dict()
    written: dict[str, Tensor] = {}
    for source_prefix, prefix in PART_REGION_INIT_MAP:
        # A part-region model as source (e.g. comet2d_part_regions_from_distill) holds the pieces under their own names.
        if not any(key.startswith(source_prefix) for key in source_state):
            source_prefix = prefix
        for key, value in state.items():
            if not key.startswith(prefix):
                continue
            source_key = source_prefix + key[len(prefix) :]
            if source_key not in source_state:
                raise ValueError(f"part-region start: the checkpoint has no {source_key!r}")
            tensor = source_state[source_key]
            if tensor.shape != value.shape:
                raise ValueError(
                    f"part-region start: {source_key!r} is {tuple(tensor.shape)}, {key!r} is {tuple(value.shape)}"
                )
            written[key] = tensor.detach().clone().to(dtype=value.dtype)
    head_keys = sorted(key for key in written if key.startswith("part_region_embed."))
    if not head_keys:
        raise ValueError("part-region start needs a model with keypoint_part_regions")
    last_layer = max(int(key.split(".")[2]) for key in head_keys)
    for name in ("weight", "bias"):
        written[f"part_region_embed.layers.{last_layer}.{name}"].zero_()
    position_keys = [key for key in written if key.startswith("transformer.decoder.part_region_pos_head.")]
    if position_keys:
        last_position = max(int(key.split(".")[-2]) for key in position_keys)
        for name in ("weight", "bias"):
            key = f"transformer.decoder.part_region_pos_head.layers.{last_position}.{name}"
            if key in written:
                written[key].zero_()
    nn_model.load_state_dict(written, strict=False)
    return list(written)


def load_part_region_init(nn_model: torch.nn.Module, weights_path: str, *, trust: bool = False) -> list[str]:
    """Start the part-region pieces of ``nn_model`` from the checkpoint at ``weights_path``.

    See :func:`transplant_part_region_weights`. The checkpoint holds its weights under ``"model"`` (the best-model
    files of a training run).

    Args:
        nn_model: A model with ``keypoint_part_regions``.
        weights_path: Path of a checkpoint of a part-anchor model with box output.
        trust: Forwarded to :func:`rfdetr.utilities.io._safe_torch_load`.

    Returns:
        The keys of ``nn_model`` that were written.

    Raises:
        ValueError: If the checkpoint has no ``"model"`` entry.
    """
    from rfdetr.utilities.io import _safe_torch_load

    checkpoint = _safe_torch_load(weights_path, trust=trust)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"part-region start: {weights_path!r} has no 'model' entry")
    written = transplant_part_region_weights(nn_model, checkpoint["model"])
    logger.info("PART_REGION_INIT: %d tensors copied from %s", len(written), weights_path)
    return written


def _warn_on_partial_load(incompatible: Any, pretrain_weights_path: str) -> None:
    """Emit a ``logger.warning`` when ``load_state_dict`` left non-trivial gaps.

    ``load_state_dict(strict=False)`` silently ignores keys that the model has but the checkpoint does not
    (``missing_keys``) and keys present in the checkpoint but absent from the model (``unexpected_keys``).  When this
    happens for parameters outside the head / query embeddings — which the loader intentionally reinitialises or trims —
    the corresponding model weights were left at their random initial values and the user is silently getting a much
    weaker model. This helper surfaces that condition with a single, actionable warning. Same-key shape mismatches do
    not reach this function — they raise :class:`RuntimeError` directly from ``load_state_dict`` and are therefore
    impossible to miss.

    Two separate exclusions are applied before deciding whether to warn, for two different reasons:

    * :func:`_filter_intentional_keys` drops head / query-embedding keys in *both* directions, because the loader
      itself reinitialises or trims them.  Matching there is module-prefix based.
    * ``_kp_active_mask`` is dropped from ``missing_keys`` only, because it is a deterministic schema buffer rather
      than a learned parameter — the model always rebuilds it from the configured keypoint schema, so a checkpoint
      predating keypoint support is not actually missing anything.  Matching is on the exact terminal key so a
      similarly-named real parameter still warns, and the ``unexpected_keys`` direction is deliberately left alone.

    Args:
        incompatible: The ``_IncompatibleKeys`` namedtuple returned by
            :meth:`torch.nn.Module.load_state_dict`.
        pretrain_weights_path: Path to the checkpoint that was loaded; included
            in the warning so the user can identify which load partially succeeded.
    """
    missing_keys_raw = getattr(incompatible, "missing_keys", None)
    unexpected_keys_raw = getattr(incompatible, "unexpected_keys", None)
    try:
        missing_keys = [str(k) for k in missing_keys_raw] if missing_keys_raw else []
        unexpected_keys = [str(k) for k in unexpected_keys_raw] if unexpected_keys_raw else []
    except TypeError:
        # Result wasn't iterable (e.g. a MagicMock in unit tests) — quietly skip.
        return
    # `_kp_active_mask` is a deterministic schema buffer, not a learned
    # parameter. Detection checkpoints published before keypoint support do not
    # contain it; the current model correctly reconstructs it from the configured
    # keypoint schema (an empty mask for detection-only variants).
    missing: list[str] = []
    for key in _filter_intentional_keys(missing_keys):
        if key == "_kp_active_mask" or key.endswith("._kp_active_mask"):
            # Keep the breadcrumb at debug level: harmless for detection-only variants, but a keypoint model
            # loading a mask-less checkpoint keeps its config-derived schema, and this is the only remaining trace.
            logger.debug(
                "Checkpoint %r has no %r — rebuilding it from the configured keypoint schema.",
                pretrain_weights_path,
                key,
            )
            continue
        missing.append(key)
    unexpected = _filter_intentional_keys(unexpected_keys)
    if not missing and not unexpected:
        return

    parts: list[str] = []
    if missing:
        sample = ", ".join(missing[:5])
        if len(missing) > 5:
            sample += ", ..."
        parts.append(f"{len(missing)} model parameter(s) not in checkpoint (left at random init): [{sample}]")
    if unexpected:
        sample = ", ".join(unexpected[:5])
        if len(unexpected) > 5:
            sample += ", ..."
        parts.append(f"{len(unexpected)} checkpoint key(s) not consumed by model: [{sample}]")

    logger.warning(
        "Pretrained weights at %r loaded only partially — this typically produces "
        "lower accuracy. %s. Check that the model configuration (encoder, hidden_dim, "
        "out_feature_indexes, projector_scale, ...) matches the architecture the "
        "checkpoint was trained with.",
        pretrain_weights_path,
        " ".join(parts),
    )


_PART_REGION_MIX_KEY = "transformer.decoder.part_region_mix"


def remap_part_region_mix(checkpoint: dict[str, Any], nn_model: Any) -> None:
    """Fit the checkpoint's per-part region mix to a model with a different set of part regions.

    ``transformer.decoder.part_region_mix`` holds one value per part region (``keypoint_part_regions``, sorted). A
    model with more or other part regions than the checkpoint (e.g. the feet added to face and hands) takes the
    checkpoint's value for each region both have and keeps its own start value (0: the person box) for a new region.
    The checkpoint's regions come from its ``model_config``. Modifies ``checkpoint["model"]`` in place; a checkpoint
    whose mix already fits, or a model without part regions, is left unchanged.

    Args:
        checkpoint: Loaded checkpoint with ``"model"`` and, for a mismatch, ``"model_config"``.
        nn_model: The model the checkpoint is loaded into.

    Raises:
        ValueError: If the mix does not fit and the checkpoint's part regions are unknown or do not match its mix.
    """
    state = checkpoint["model"]
    decoder = getattr(getattr(nn_model, "transformer", None), "decoder", None)
    mix = getattr(decoder, "part_region_mix", None)
    if _PART_REGION_MIX_KEY not in state or not isinstance(mix, Tensor):
        return
    if state[_PART_REGION_MIX_KEY].shape == mix.shape:
        return
    model_config = checkpoint.get("model_config") or {}
    if not isinstance(model_config, dict):
        model_config = getattr(model_config, "__dict__", {})
    old_regions = sorted((int(start), int(end)) for start, end in model_config.get("keypoint_part_regions") or [])
    old_mix = state[_PART_REGION_MIX_KEY]
    if len(old_regions) != old_mix.numel():
        raise ValueError(
            f"load_pretrain_weights: {_PART_REGION_MIX_KEY} has {old_mix.numel()} values but the checkpoint's "
            f"keypoint_part_regions are {old_regions}; cannot map them to the model's part regions"
        )
    new_regions = [tuple(region) for region in getattr(decoder, "part_region_groups", [])]
    new_mix = mix.detach().clone().to(old_mix.dtype)
    for index, region in enumerate(new_regions):
        if region in old_regions:
            new_mix[index] = old_mix[old_regions.index(region)]
    logger.info(
        "load_pretrain_weights: part-region mix mapped from regions %s to %s (new regions start at %s).",
        old_regions,
        new_regions,
        [float(value) for value in mix.detach().flatten()],
    )
    state[_PART_REGION_MIX_KEY] = new_mix


def interpolate_position_embeddings(
    checkpoint_state: dict[str, Any],
    pe_size: int,
) -> None:
    """Interpolate DINOv2 positional embeddings in *checkpoint_state* to match *pe_size*.

    When the model is configured with a custom ``resolution`` that differs from the checkpoint's training resolution,
    the DINOv2 backbone's ``position_embeddings`` parameter has an incompatible shape.
    ``load_state_dict(strict=False)`` does **not** skip shape mismatches on matching keys — it raises ``RuntimeError``.

    This function bicubic-interpolates every PE tensor in the checkpoint whose shape differs from the target grid,
    modifying *checkpoint_state* in-place before ``load_state_dict`` is called.

    Args:
        checkpoint_state: The ``"model"`` sub-dict from a loaded checkpoint.
        pe_size: Target grid side length in patches (number of patches per spatial
            dimension, assuming a square grid).  Typically ``model_config.positional_encoding_size``.
    """
    n_target = pe_size * pe_size  # target number of patch tokens

    pe_keys = [k for k in checkpoint_state if k.endswith(_PE_KEY_SUFFIX)]
    for key in pe_keys:
        ckpt_pe = checkpoint_state[key]  # [1, N_src+1, dim]
        n_source = ckpt_pe.shape[1] - 1  # exclude class token
        if n_source == n_target:
            continue  # no mismatch — skip

        h_src = int(math.isqrt(n_source))
        h_tgt = int(math.isqrt(n_target))
        if h_src * h_src != n_source or h_tgt * h_tgt != n_target:
            logger.warning(
                f"Skipping PE interpolation for {key}:"
                f" grid size is not a perfect square (source {n_source}, target {n_target}).",
            )
            continue

        dim = ckpt_pe.shape[-1]
        class_token = ckpt_pe[:, :1]  # [1, 1, dim] — keeps the sequence dimension
        patch_pe = ckpt_pe[:, 1:]  # [1, N_src, dim]

        patch_pe = patch_pe.reshape(1, h_src, h_src, dim).permute(0, 3, 1, 2)  # [1, dim, H, W]
        patch_pe = F.interpolate(
            patch_pe.float(),
            size=(h_tgt, h_tgt),
            mode="bicubic",
            align_corners=False,
            antialias=patch_pe.device.type != "mps",
        ).to(ckpt_pe.dtype)
        patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, n_target, dim)  # [1, N_tgt, dim]

        checkpoint_state[key] = torch.cat([class_token, patch_pe], dim=1)
        logger.debug(
            "Interpolated positional embeddings %s: %s → %s.",
            key,
            tuple(ckpt_pe.shape),
            tuple(checkpoint_state[key].shape),
        )


def load_anyup_start_weights(nn_model: torch.nn.Module, model_config: Any, missing_keys: list[str]) -> bool:
    """Load the released AnyUp weights into the keypoint fine map when the checkpoint has no AnyUp weights.

    AnyUp in the fine map (``keypoint_fine_anyup``): a checkpoint trained without it starts from
    ``keypoint_fine_anyup_weights`` (the paper's ``anyup_paper.pth``); a checkpoint with AnyUp weights keeps its own.

    Args:
        nn_model: The model, after the checkpoint was loaded into it.
        model_config: Its config (``keypoint_fine_anyup_weights``).
        missing_keys: The keys the checkpoint did not have.

    Returns:
        Whether the AnyUp weights were loaded.
    """
    path = getattr(model_config, "keypoint_fine_anyup_weights", None)
    kp_fine_map = getattr(getattr(nn_model, "transformer", None), "kp_fine_map", None)
    if not path or kp_fine_map is None or getattr(kp_fine_map, "anyup", None) is None:
        return False
    if not any(key.startswith("transformer.kp_fine_map.anyup.") for key in missing_keys):
        return False
    kp_fine_map.load_anyup(str(path))
    logger.info("load_pretrain_weights: AnyUp weights loaded from %s.", path)
    return True


def load_pretrain_weights(
    nn_model: LWDETR,
    model_config: ModelConfig,
    *,
    trust: bool = False,
) -> list[str]:
    """Load pretrained checkpoint weights into *nn_model* in-place.

    Canonical implementation shared by the L1 facade (``_build_model_context`` in ``rfdetr.detr``) and the L2
    LightningModule (``RFDETRModelModule.__init__`` in ``rfdetr.training.module_model``).

    Uses the Pydantic-aware logic from ``module_model.py``:

    - When the user did **not** explicitly set ``num_classes`` (it is left unset),
      the checkpoint class count is treated as authoritative and the model head is auto-aligned to it.
    - When the user **did** explicitly set ``num_classes`` (to any value, including the
      class default) larger than the checkpoint provides, the head is temporarily aligned to the checkpoint for
      loading, then expanded back to the configured size.
    - When the checkpoint has more classes than configured (backbone-pretrain
      scenario), both reinitializations are applied: expand to checkpoint size for loading, then trim to configured
      size.

    Class names stored in the checkpoint ``args`` are extracted and returned.

    Args:
        nn_model: The model whose weights will be updated in-place.
        model_config: Pydantic ``ModelConfig`` instance. Must have
            ``pretrain_weights``, ``num_classes``, ``num_queries``, and ``group_detr`` attributes.
        trust: Forwarded to :func:`rfdetr.utilities.io._safe_torch_load` as its ``trust``
            argument. Set ``True`` only when ``model_config.pretrain_weights`` points to a
            checkpoint the caller explicitly trusts (mirrors ``RFDETR.from_checkpoint(...,
            trust_checkpoint=True)``); the safe-load default otherwise applies here too.

    Returns:
        List of class name strings from the checkpoint, or an empty list if none are present or if
        ``model_config.pretrain_weights`` is ``None``.

    Raises:
        Exception: If the checkpoint file cannot be loaded even after a re-download.
    """
    mc = model_config
    if mc.pretrain_weights is None:
        return []
    # `expand_path`/`_coerce_resume_path` pydantic validators on ModelConfig already normalize
    # this field to a `str` at runtime; the `str()` here just satisfies the static `PathLikeStr` type.
    pretrain_weights = str(mc.pretrain_weights)
    class_names: list[str] = []

    from rfdetr.utilities.io import _safe_torch_load

    # Download first (no-op if already present and hash is valid).
    download_pretrain_weights(pretrain_weights)
    # If the first download attempt didn't produce the file (e.g. stale MD5
    # caused an earlier ValueError that was silently swallowed), retry once.
    # MD5 validation is kept on the retry — if it fails again the error is real.
    if not os.path.isfile(pretrain_weights):
        logger.warning("Pretrain weights not found after initial download; retrying.")
        download_pretrain_weights(pretrain_weights, redownload=True)
    validate_pretrain_weights(pretrain_weights, strict=False)

    try:
        checkpoint = _safe_torch_load(pretrain_weights, trust=trust)
    except Exception:
        logger.info("Failed to load pretrain weights, re-downloading")
        download_pretrain_weights(pretrain_weights, redownload=True)
        checkpoint = _safe_torch_load(pretrain_weights, trust=trust)

    # Normalize PyTorch Lightning native .ckpt format to the expected {"model": {...}}
    # structure.  PTL stores model weights in "state_dict" with keys prefixed by
    # "model." (matching the attribute path inside RFDETRModelModule).  Legacy and
    # BestModelCallback checkpoints already have a top-level "model" key.
    if "model" not in checkpoint and "state_dict" in checkpoint:
        logger.debug("Normalizing PTL .ckpt checkpoint format (state_dict -> model)")
        prefix = "model."
        # When the model was wrapped with torch.compile, PTL stores weights with keys
        # like "model._orig_mod.<param>".  Strip the extra "_orig_mod." segment so the
        # resulting keys match the expected bare parameter names.
        compile_prefix = "_orig_mod."
        model_state = {}
        for k, v in checkpoint["state_dict"].items():
            if k.startswith(prefix):
                stripped = k[len(prefix) :]
                if stripped.startswith(compile_prefix):
                    stripped = stripped[len(compile_prefix) :]
                model_state[stripped] = v
        if not model_state:
            raise ValueError(
                f"The checkpoint at {pretrain_weights!r} appears to be in PyTorch Lightning "
                "format ('state_dict' key present, 'model' key absent), but 'state_dict' "
                "contains no keys with the expected 'model.' prefix. "
                "The checkpoint may be corrupt or in an unsupported format."
            )
        checkpoint["model"] = model_state
        # PTL stores training hyper-parameters under "hyper_parameters".  Map them
        # to the "args" key expected by class-name extraction and compatibility checks
        # (only when "args" is not already present).
        if "args" not in checkpoint and "hyper_parameters" in checkpoint:
            checkpoint["args"] = checkpoint["hyper_parameters"]

    # Extract class_names from the checkpoint if available (ported from detr.py).
    if "args" in checkpoint:
        raw_class_names = _ckpt_args_get(checkpoint["args"], "class_names")
        if raw_class_names:
            # Normalize to a new List[str] to avoid leaking mutable references and
            # to respect the annotated return type.
            if isinstance(raw_class_names, str):
                class_names = [raw_class_names]
            else:
                try:
                    iterator = iter(raw_class_names)
                except TypeError:
                    # Non-iterable, ignore and keep the default empty list.
                    class_names = []
                else:
                    class_names = [name for name in iterator if isinstance(name, str)]

    # Another backbone family (e.g. DINOv2 checkpoint -> DINOv3 ConvNeXt model): its patch size does not apply.
    foreign_backbone = drop_foreign_backbone(checkpoint["model"], nn_model.state_dict())
    # Single-level checkpoint, multi-level model (HGNetV2 P3 / P4 / P5): spread the deformable attention's levels.
    inflate_deform_attn_levels(checkpoint["model"], nn_model)
    validate_checkpoint_compatibility(checkpoint, mc, check_patch_size=not foreign_backbone)

    # Determine whether the user explicitly set num_classes on the ModelConfig.
    # "num_classes" in model_fields_set is True only when the field was explicitly provided
    # (or assigned afterwards, e.g. by dataset alignment); an explicit value is honored
    # regardless of whether it equals the class default, so an intentional num_classes always
    # wins over the checkpoint's class count.
    # Capture BEFORE any mc.num_classes assignment below — those re-add "num_classes" to
    # model_fields_set, which would falsely appear as user-set to the second guard (~line 524).
    user_overrode = "num_classes" in getattr(mc, "model_fields_set", set())
    num_classes = mc.num_classes

    checkpoint_num_classes = checkpoint["model"]["class_embed.bias"].shape[0]
    configured_num_classes_plus_bg = num_classes + 1
    if checkpoint_num_classes != configured_num_classes_plus_bg:
        # Align model head size before loading checkpoint weights.
        if checkpoint_num_classes < configured_num_classes_plus_bg:
            # Checkpoint has FEWER classes than configured.
            if not user_overrode:
                # Auto-align to the checkpoint when the user did NOT explicitly set
                # num_classes (i.e., left it unset): treat the checkpoint as authoritative.
                num_classes = checkpoint_num_classes - 1
                configured_num_classes_plus_bg = checkpoint_num_classes
                mc.num_classes = num_classes
        # In all mismatch cases we need the head to match the checkpoint's
        # class count so load_state_dict succeeds without size mismatches.
        nn_model.reinitialize_detection_head(checkpoint_num_classes)

    # Reshape query embeddings to the configured query count, preserving per-group
    # structure when the checkpoint records its training-time num_queries / group_detr.
    # See _slice_query_param_per_group for why a flat slice is wrong with group_detr > 1.
    ckpt_args = checkpoint.get("args")
    ckpt_num_queries_raw = _ckpt_args_get(ckpt_args, "num_queries") if ckpt_args is not None else None
    ckpt_group_detr_raw = _ckpt_args_get(ckpt_args, "group_detr") if ckpt_args is not None else None
    try:
        ckpt_num_queries = int(ckpt_num_queries_raw) if ckpt_num_queries_raw is not None else None
        ckpt_group_detr = int(ckpt_group_detr_raw) if ckpt_group_detr_raw is not None else None
    except (TypeError, ValueError):
        logger.warning(
            "load_pretrain_weights: checkpoint args.num_queries / args.group_detr not coercible "
            "to int; falling back to legacy flat slice."
        )
        ckpt_num_queries = None
        ckpt_group_detr = None
    # When exactly one of the pair is present, infer the missing value from the
    # first matching tensor's shape.  This handles PTL checkpoints where
    # BestModelCallback writes TrainConfig.model_dump() into checkpoint["args"]
    # but TrainConfig does not include num_queries (it lives on ModelConfig).
    if (ckpt_num_queries is None) != (ckpt_group_detr is None):
        _first_query_key = next(
            (k for k in checkpoint["model"] if _is_query_param(k)),
            None,
        )
        if _first_query_key is not None:
            _n = checkpoint["model"][_first_query_key].shape[0]
            _absent: str | None = None
            if ckpt_num_queries is not None and ckpt_num_queries > 0 and _n % ckpt_num_queries == 0:
                ckpt_group_detr = _n // ckpt_num_queries
                _absent, _inferred, _known, _known_val = "group_detr", ckpt_group_detr, "num_queries", ckpt_num_queries
            elif ckpt_group_detr is not None and ckpt_group_detr > 0 and _n % ckpt_group_detr == 0:
                ckpt_num_queries = _n // ckpt_group_detr
                _absent, _inferred, _known, _known_val = "num_queries", ckpt_num_queries, "group_detr", ckpt_group_detr
            if _absent is not None:
                logger.warning(
                    "load_pretrain_weights: args.%s absent; inferred ckpt_%s=%d from tensor rows %d ÷ ckpt_%s=%d.",
                    _absent,
                    _absent,
                    _inferred,
                    _n,
                    _known,
                    _known_val,
                )
    target_query_rows = mc.num_queries * mc.group_detr
    # Warn once (not once per suffix key) only when the fallback truncates a
    # query tensor. Checkpoints without args.num_queries/args.group_detr
    # (published legacy files and BestModelCallback output, whose args value is a
    # TrainConfig dump lacking both fields) already have exactly the configured
    # number of rows, so their flat slice is a data identity: it cannot reorder
    # or drop rows, but it does not guarantee that the checkpoint's (num_queries,
    # group_detr) factorization matches the target.
    # The truncation scan is the last conjunct so the cheap scalar guards short-circuit
    # it away on every load that cannot warn.
    if (
        mc.group_detr > 1
        and (ckpt_num_queries is None or ckpt_group_detr is None)
        and any(
            tensor.shape[0] > target_query_rows for name, tensor in checkpoint["model"].items() if _is_query_param(name)
        )
    ):
        logger.warning(
            "load_pretrain_weights: checkpoint lacks args.num_queries / "
            "args.group_detr; falling back to flat slice. With "
            "group_detr=%d this may scramble per-group query structure if "
            "the checkpoint was trained with group_detr > 1.",
            mc.group_detr,
        )
    for name in list(checkpoint["model"].keys()):
        if _is_query_param(name):
            tensor = checkpoint["model"][name]
            if ckpt_num_queries is not None and ckpt_group_detr is not None:
                checkpoint["model"][name] = _slice_query_param_per_group(
                    tensor,
                    ckpt_num_queries=ckpt_num_queries,
                    ckpt_group_detr=ckpt_group_detr,
                    target_num_queries=mc.num_queries,
                    target_group_detr=mc.group_detr,
                )
            else:
                # Checkpoint without args.num_queries/args.group_detr (published legacy files
                # and BestModelCallback output, whose args value is a TrainConfig dump lacking
                # both fields):
                # preserve the original flat slice for backward compatibility.
                # This is only a data identity when the row total already matches;
                # without metadata, a different (num_queries, group_detr) split
                # is still reinterpreted under the target partition undetectably.
                checkpoint["model"][name] = tensor[:target_query_rows]

    checkpoint["model"] = remap_projector_to_cross_attn(checkpoint["model"], nn_model)

    # Auto-align num_keypoints_per_class from checkpoint when the user did not explicitly set it.
    # Without this, loading a bg-first checkpoint ([0, 17]) into a model configured with the
    # active-first default ([17]) causes a semantic mismatch: the detection head is trimmed to 2
    # rows but keeps background weights at row 0 — the slot active-first inference expects to be
    # person — producing AP ≈ 0.0 on pretrained keypoint models.
    # Mirrors the existing num_classes auto-align pattern (lines ~385-392).
    _user_overrode_kp_schema = "num_keypoints_per_class" in getattr(mc, "model_fields_set", set())
    if (
        not _user_overrode_kp_schema
        and getattr(mc, "use_grouppose_keypoints", False)
        and hasattr(mc, "num_keypoints_per_class")
    ):
        _early_kp_mask = checkpoint["model"].get("_kp_active_mask")
        if isinstance(_early_kp_mask, Tensor) and _early_kp_mask.ndim == 2:
            _ckpt_kp_schema = [int(n) for n in _early_kp_mask.sum(dim=1).tolist()]
            _cfg_kp_schema = list(getattr(mc, "num_keypoints_per_class", []) or [])
            if not any(n > 0 for n in _ckpt_kp_schema):
                logger.warning(
                    "load_pretrain_weights: _kp_active_mask in checkpoint has no active slots "
                    "(schema=%s) — skipping auto-align to avoid overwriting config with empty schema.",
                    _ckpt_kp_schema,
                )
            elif _ckpt_kp_schema != _cfg_kp_schema:
                logger.debug(
                    "load_pretrain_weights: auto-aligning num_keypoints_per_class %s → %s "
                    "(inferred from checkpoint _kp_active_mask; user did not set explicitly).",
                    _cfg_kp_schema,
                    _ckpt_kp_schema,
                )
                mc.num_keypoints_per_class = _ckpt_kp_schema
        elif isinstance(_early_kp_mask, Tensor):
            logger.warning(
                "load_pretrain_weights: _kp_active_mask has unexpected shape %s (expected 2-D) "
                "— skipping auto-align; schema mismatch may cause AP≈0 on keypoint models.",
                tuple(_early_kp_mask.shape),
            )

    # Detection checkpoints/configs may omit keypoint schema fields; absence means no keypoint reconciliation.
    configured_keypoint_schema = list(getattr(mc, "num_keypoints_per_class", []) or [])
    checkpoint_keypoint_schema = None
    should_restore_config_keypoint_schema = False
    if getattr(mc, "use_grouppose_keypoints", False) and hasattr(
        nn_model, "get_num_keypoints_per_class_from_checkpoint"
    ):
        checkpoint_keypoint_schema = nn_model.get_num_keypoints_per_class_from_checkpoint(checkpoint["model"])
        if checkpoint_keypoint_schema:
            get_model_schema = getattr(nn_model, "get_num_keypoints_per_class", None)
            model_keypoint_schema = get_model_schema() if callable(get_model_schema) else configured_keypoint_schema
            if checkpoint_keypoint_schema != model_keypoint_schema and hasattr(nn_model, "reinitialize_keypoint_head"):
                logger.warning(
                    "load_pretrain_weights: temporarily resizing keypoint schema from %s to checkpoint schema %s.",
                    model_keypoint_schema,
                    checkpoint_keypoint_schema,
                )
                nn_model.reinitialize_keypoint_head(checkpoint_keypoint_schema)
                should_restore_config_keypoint_schema = checkpoint_keypoint_schema != configured_keypoint_schema

    # `_kp_active_mask` is a deterministic buffer derived from
    # `num_keypoints_per_class` in the current config. Some checkpoints store a
    # shape that reflects an earlier schema (for example [2, 17] vs [1, 17]).
    # Dropping only this key avoids hard load failures while preserving all
    # learned weights.
    ckpt_kp_active_mask = checkpoint["model"].get("_kp_active_mask")
    model_state_dict = nn_model.state_dict() if hasattr(nn_model, "state_dict") else {}
    model_kp_active_mask = model_state_dict.get("_kp_active_mask") if isinstance(model_state_dict, dict) else None
    if (
        isinstance(ckpt_kp_active_mask, Tensor)
        and isinstance(model_kp_active_mask, Tensor)
        and ckpt_kp_active_mask.shape != model_kp_active_mask.shape
        and not should_restore_config_keypoint_schema
    ):
        logger.warning(
            "load_pretrain_weights: dropping checkpoint _kp_active_mask with shape %s "
            "because current model expects %s (derived from current keypoint schema).",
            tuple(ckpt_kp_active_mask.shape),
            tuple(model_kp_active_mask.shape),
        )
        checkpoint["model"].pop("_kp_active_mask", None)
    interpolate_position_embeddings(checkpoint["model"], mc.positional_encoding_size)
    remap_part_region_mix(checkpoint, nn_model)
    incompatible = nn_model.load_state_dict(checkpoint["model"], strict=False)
    if "keypoint_dn_label_embed.weight" in incompatible.missing_keys:
        init_keypoint_dn_label_embed(nn_model)
    # Part branch (keypoint_part_branch): a checkpoint of the original model has no branch weights, so the branch
    # starts as a copy of the keypoint path just loaded. A checkpoint that has only some of them is broken.
    # Part anchors (keypoint_part_anchors) add ``part_anchor_*`` weights: a checkpoint of a branch trained without
    # anchors has none of them, and its head's last layer (absolute outputs) is reset to the zero correction.
    part_branch = getattr(nn_model, "keypoint_part_branch", None)
    if isinstance(part_branch, list) and part_branch:
        is_anchor = nn_model.is_part_anchor_parameter
        # Part units (keypoint_part_anchor_units) add ``part_unit_*`` weights: new to every checkpoint trained
        # without part units, where they keep their initial values.
        is_unit = nn_model.is_part_unit_parameter
        unit_missing = [k for k in incompatible.missing_keys if is_unit(k)]
        if unit_missing:
            logger.info(
                "load_pretrain_weights: part-unit weights are new to this checkpoint and keep their initial values: %s",
                unit_missing,
            )
        # Part fine map (keypoint_part_fine_stride) adds ``part_fine_*`` weights: new to every checkpoint trained
        # without it, where they keep their start state (the fine map is then the frozen map resized).
        is_fine = nn_model.is_part_fine_parameter
        fine_missing = [k for k in incompatible.missing_keys if is_fine(k)]
        if fine_missing:
            logger.info(
                "load_pretrain_weights: part-fine-map weights are new to this checkpoint and keep their start "
                "state (%d tensors).",
                len(fine_missing),
            )
        branch_keys = [
            k
            for k in nn_model.state_dict()
            if nn_model.is_part_branch_parameter(k) and not is_unit(k) and not is_fine(k)
        ]
        anchor_keys = [k for k in branch_keys if is_anchor(k)]
        copy_keys = [k for k in branch_keys if not is_anchor(k)]
        branch_missing = [
            k
            for k in incompatible.missing_keys
            if nn_model.is_part_branch_parameter(k) and not is_unit(k) and not is_fine(k)
        ]
        anchor_missing = [k for k in branch_missing if is_anchor(k)]
        copy_missing = [k for k in branch_missing if not is_anchor(k)]
        if (copy_missing and len(copy_missing) != len(copy_keys)) or (
            anchor_missing and len(anchor_missing) != len(anchor_keys)
        ):
            raise RuntimeError(
                f"load_pretrain_weights: {pretrain_weights} has {len(branch_keys) - len(branch_missing)} of "
                f"{len(branch_keys)} part-branch weights; missing e.g. {branch_missing[:3]}"
            )
        if copy_missing and anchor_keys and not anchor_missing:
            raise RuntimeError(
                f"load_pretrain_weights: {pretrain_weights} has part-anchor weights but no part-branch weights"
            )
        if copy_missing:
            nn_model.sync_part_branch()
            logger.info(
                "load_pretrain_weights: part branch (%d tensors) initialised as a copy of the loaded keypoint path.",
                len(copy_keys),
            )
        elif anchor_missing:
            nn_model.reset_part_anchor()
            logger.info(
                "load_pretrain_weights: part anchors are new to this checkpoint; the branch head's last layer and "
                "the part-box positional query (%d tensors) start at zero.",
                len(anchor_missing),
            )
        if branch_missing or unit_missing or fine_missing:
            incompatible = SimpleNamespace(
                missing_keys=[k for k in incompatible.missing_keys if not nn_model.is_part_branch_parameter(k)],
                unexpected_keys=list(incompatible.unexpected_keys),
            )
    # Keypoint fine map (keypoint_fine_stride) adds ``transformer.kp_fine_map.*`` weights: new to every checkpoint
    # trained without it, where they keep their start state (the fine map is then the projector's map resized).
    kp_fine_missing = [k for k in incompatible.missing_keys if k.startswith("transformer.kp_fine_map.")]
    if kp_fine_missing:
        logger.info(
            "load_pretrain_weights: keypoint-fine-map weights are new to this checkpoint and keep their start "
            "state (%d tensors).",
            len(kp_fine_missing),
        )
        load_anyup_start_weights(nn_model, mc, kp_fine_missing)
        incompatible = SimpleNamespace(
            missing_keys=[k for k in incompatible.missing_keys if k not in kp_fine_missing],
            unexpected_keys=list(incompatible.unexpected_keys),
        )
    # Part regions (keypoint_part_regions) add ``part_region_embed.*`` (the in-box head), the part-box positional
    # query ``transformer.decoder.part_region_pos_head.*`` and, with part units, ``transformer.part_unit_no_person``:
    # new to every checkpoint trained without them. The region head restarts as a copy of the loaded keypoint head
    # with a zero last layer; the positional query keeps its zero last layer.
    if getattr(nn_model, "keypoint_part_regions", None):
        region_new = ("part_region_embed.", "transformer.decoder.part_region_pos_head.", "transformer.part_unit_")
        region_missing = [k for k in incompatible.missing_keys if k.startswith(region_new)]
        if any(k.startswith("part_region_embed.") for k in region_missing):
            nn_model.reset_part_region()
        if region_missing:
            logger.info(
                "load_pretrain_weights: part-region weights are new to this checkpoint (%d tensors); the region "
                "head starts as the keypoint head with a zero last layer.",
                len(region_missing),
            )
            incompatible = SimpleNamespace(
                missing_keys=[k for k in incompatible.missing_keys if k not in region_missing],
                unexpected_keys=list(incompatible.unexpected_keys),
            )
    # Part tokens (keypoint_part_tokens) add ``part_tokens.*`` (scorer, normalisation, zero-start output layer): new
    # to every checkpoint trained without them.
    part_token_missing = [k for k in incompatible.missing_keys if k.startswith("part_tokens.")]
    if part_token_missing:
        logger.info(
            "load_pretrain_weights: part-token weights are new to this checkpoint and keep their start state "
            "(%d tensors).",
            len(part_token_missing),
        )
        incompatible = SimpleNamespace(
            missing_keys=[k for k in incompatible.missing_keys if k not in part_token_missing],
            unexpected_keys=list(incompatible.unexpected_keys),
        )
    _warn_on_partial_load(incompatible, pretrain_weights)

    if should_restore_config_keypoint_schema and hasattr(nn_model, "reinitialize_keypoint_head"):
        logger.warning(
            "load_pretrain_weights: restoring configured keypoint schema %s after checkpoint load.",
            configured_keypoint_schema,
        )
        nn_model.reinitialize_keypoint_head(configured_keypoint_schema)

    # If the user explicitly set a class count larger than the checkpoint,
    # expand/reinitialize the head back to the configured size after load.
    if checkpoint_num_classes < configured_num_classes_plus_bg and user_overrode:
        nn_model.reinitialize_detection_head(configured_num_classes_plus_bg)

    # Only trim back down when loading a larger pretrain checkpoint into a
    # smaller configured task-specific class count.
    if num_classes + 1 < checkpoint_num_classes:
        nn_model.reinitialize_detection_head(num_classes + 1)

    return class_names


def apply_lora(nn_model: LWDETR) -> None:
    """Apply LoRA adapters to the backbone encoder of *nn_model*.

    Replaces ``nn_model.backbone[0].encoder`` in-place with a PEFT-wrapped encoder using DoRA with rank 16 and alpha 16.

    Args:
        nn_model: LWDETR model whose backbone encoder will receive LoRA adapters.

    Raises:
        ImportError: If ``peft`` is not installed.
            Install via the RF-DETR extras, for example::

                pip install "rfdetr[lora]"
                # or
                pip install "rfdetr[train]"
    """
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import PreTrainedModel
    except ImportError as exc:
        raise ImportError(
            "LoRA requires the 'peft' dependency. "
            "Install it via RF-DETR extras, e.g.: "
            'pip install "rfdetr[lora]" or pip install "rfdetr[train]".'
        ) from exc

    lora_config = LoraConfig(
        r=16,
        lora_alpha=16,
        use_dora=True,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "qkv",
            "query",
            "key",
            "value",
            "cls_token",
            "register_tokens",
        ],
    )
    backbone = cast(Backbone, nn_model.backbone[0])
    # PEFT's type signature requires a PreTrainedModel, but DinoV2 is a compatible nn.Module
    # wrapper at runtime. Cast both sides of this dynamic wrapper boundary instead of relying
    # on an environment-sensitive ignore for PEFT's evolving type annotations.
    peft_encoder = get_peft_model(cast(PreTrainedModel, backbone.encoder), lora_config)
    backbone.encoder = cast(DinoV2, peft_encoder)
