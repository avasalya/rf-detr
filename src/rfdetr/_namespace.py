# ------------------------------------------------------------------------
# COMET3D: modified for detrpose_v2 (pose stream, part metrics, adaptive LR, FAMO, auto resources)
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Adapted from RF-DETR (original notice below). Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Package-private helper: build a self-contained namespace from Pydantic configs.

Replaces the previous shim in ``_args.py`` that called the deprecated ``populate_args()`` function from ``main.py``.
This module has zero dependency on ``main.py`` and can survive its deletion.
"""

import dataclasses
import types

from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.models._defaults import MODEL_DEFAULTS, ModelDefaults

# Fields forwarded from ModelConfig into the namespace.
# Excludes cls_loss_coef (set explicitly below from TrainConfig, its sole owner).
_MC_NAMESPACE_FIELDS = {
    "backbone_lora",
    "bbox_reparam",
    "ca_nheads",
    "dec_layers",
    "dec_n_points",
    "device",
    "encoder",
    "freeze_encoder",
    "gradient_checkpointing",
    "group_detr",
    "hidden_dim",
    "ia_bce_loss",
    "layer_norm",
    "lite_refpoint_refine",
    "load_encoder_weights",
    "mask_downsample_ratio",
    "num_channels",
    "num_classes",
    "num_queries",
    "num_select",
    "num_windows",
    "out_feature_indexes",
    "patch_size",
    "positional_encoding_size",
    "pretrain_weights",
    "pretrained_encoder",
    "projector_scale",
    "resolution",
    "sa_nheads",
    "segmentation_head",
    "use_grouppose_keypoints",
    "keypoint_cross_attn",
    "inter_instance_kp_attn",
    "keypoint_decoder",
    "detrpose_across_topk",
    "detrpose_v2",
    "cross_attn_projector_scale",
    "grouppose_keypoint_dim_downscale",
    "keypoint_part_branch",
    "keypoint_part_anchors",
    "keypoint_part_anchor_units",
    "keypoint_part_anchor_noise",
    "keypoint_part_anchor_box_output",
    "keypoint_part_fine_stride",
    "keypoint_fine_stride",
    "keypoint_part_branch_freeze",
    "keypoint_part_regions",
    "keypoint_part_tokens",
    "keypoint_part_token_tiles",
    "keypoint_part_token_zoom",
    "keypoint_part_token_tile",
    "two_stage_one_proposal_size",
    "keypoint_part_token_centred",
    "keypoint_part_token_dam",
    "keypoint_part_token_regions",
    "keypoint_fine_guided",
    "keypoint_fine_anyup",
    "keypoint_fine_anyup_weights",
    "keypoint_fine_anyup_frozen",
    "keypoint_fine_anyup_window",
    "keypoint_fine_anyup_gated",
    "keypoint_fine_anyup_keys",
    "keypoint_part_branch_tune_blocks",
    "dual_projector",
    "dual_projector_kp_only",
    "num_keypoints_per_class",
    "num_decoder_registers",
    "postprocess_trace_alpha",
    "two_stage",
}

# TrainConfig fields NOT forwarded to the legacy namespace.
# _TC_NAMESPACE_FIELDS is derived as: all TrainConfig fields minus this set.
#
# Excluded categories:
#   - Explicit transformations: handled with custom logic in _namespace_from_configs.
#   - PTL Trainer / DDP, logger flags, auto-batch probe, DataModule knobs:
#     not consumed by legacy builders.
_TC_NON_NAMESPACE_FIELDS = {
    # Explicit transformations.
    "resume",
    "seed",
    "cls_loss_coef",
    # PTL Trainer / DDP.
    "accelerator",
    "strategy",
    "devices",
    "num_nodes",
    # Logger flags.
    "tensorboard",
    "wandb",
    "mlflow",
    "clearml",
    "project",
    "run",
    # Auto-batch probe.
    "auto_batch_target_effective",
    "auto_batch_max_targets_per_image",
    "auto_batch_ema_headroom",
    # PTL-only Trainer / DataModule / LR-scheduler knobs.
    "progress_bar",
    "compute_train_metrics",
    "run_test",
    "dont_save_weights",
    "pin_memory",
    "persistent_workers",
    "lr_scheduler",
    "lr_scheduler_kwargs",
    "lr_scheduler_interval",
    "lr_scheduler_monitor",
    "optimizer",
    "optimizer_kwargs",
    "optimizer_param_group_overrides",
    # Dataset class labels.
    "class_names",
}

# Derived: all TrainConfig fields not in _TC_NON_NAMESPACE_FIELDS.
_TC_NAMESPACE_FIELDS = set(TrainConfig.model_fields) - _TC_NON_NAMESPACE_FIELDS


def _namespace_from_configs(
    model_config: ModelConfig,
    train_config: TrainConfig,
    defaults: ModelDefaults = MODEL_DEFAULTS,
) -> types.SimpleNamespace:
    """Build a ``types.SimpleNamespace`` from configs and architectural defaults.

    This function is used by multiple modules as the transitional namespace
    bridge: :func:`rfdetr.models.build_model_from_config`, :func:`rfdetr.models.build_criterion_from_config`, and
    :func:`rfdetr.detr._build_model_context` all call it directly to build a legacy namespace from configs.

    Args:
        model_config: Architecture configuration.
        train_config: Training hyperparameter configuration.
        defaults: Hardcoded architectural constants.  Defaults to :data:`MODEL_DEFAULTS`.

    Returns:
        ``types.SimpleNamespace`` compatible with ``build_model``, ``build_criterion_and_postprocessors``, and
        ``build_dataset``.
    """
    mc = model_config
    tc = train_config
    d = defaults
    cls_loss_coef = tc.cls_loss_coef

    return types.SimpleNamespace(
        **{
            # Architectural defaults — 35 constants not exposed in ModelConfig/TrainConfig.
            **dataclasses.asdict(d),
            # TrainConfig: fields consumed by legacy builders (PTL, logger, auto-batch
            # fields excluded; see _TC_NAMESPACE_FIELDS).
            **tc.model_dump(include=set(_TC_NAMESPACE_FIELDS)),
            # ModelConfig: sole source of architecture params
            # (group_detr, ia_bce_loss, segmentation_head, num_select).
            **mc.model_dump(include=set(_MC_NAMESPACE_FIELDS)),
            # Segmentation extras (SegmentationTrainConfig only — absent from base TrainConfig).
            "mask_ce_loss_coef": getattr(tc, "mask_ce_loss_coef", 5.0),
            "mask_dice_loss_coef": getattr(tc, "mask_dice_loss_coef", 5.0),
            "mask_point_sample_ratio": getattr(tc, "mask_point_sample_ratio", 16),
            # Transformations: fields requiring a default sentinel or transitional priority.
            "cls_loss_coef": cls_loss_coef,
            "resume": tc.resume or "",
            "seed": tc.seed if tc.seed is not None else 42,
        }
    )
