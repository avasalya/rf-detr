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
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
"""LW-DETR model and criterion classes."""

from __future__ import annotations

import copy
import math
import re
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from rfdetr.config import ModelConfig, TrainConfig

from rfdetr.models._defaults import MODEL_DEFAULTS, ModelDefaults
from rfdetr.models._types import BuilderArgs
from rfdetr.models.backbone import Joiner, build_backbone
from rfdetr.models.backbone.hgnetv2 import HGNetV2

# Backward-compat re-exports: loss functions that used to live in this module
from rfdetr.models.criterion import (  # noqa: F401 — backward compat
    SetCriterion,
    dice_loss,
    dice_loss_jit,
    position_supervised_loss,
    sigmoid_ce_loss,
    sigmoid_ce_loss_jit,
    sigmoid_focal_loss,
    sigmoid_varifocal_loss,
)
from rfdetr.models.heads.segmentation import SegmentationHead
from rfdetr.models.keypoint_dn import KeypointDNQueries, build_keypoint_dn
from rfdetr.models.matcher import build_matcher
from rfdetr.models.math import MLP
from rfdetr.models.part_oks import scaled_oks_sigmas
from rfdetr.models.part_tokens import PartTokens, PartTokensCNN, part_token_targets
from rfdetr.models.part_units import PartUnits, build_part_units, strip_part_only
from rfdetr.models.postprocess import PostProcess
from rfdetr.models.transformer import Transformer, build_transformer, part_anchor_boxes
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import NestedTensor, nested_tensor_from_tensor_list

logger = get_logger()


def _resize_linear(linear: nn.Linear, num_classes: int) -> nn.Linear:
    """Return a new :class:`~torch.nn.Linear` resized to *num_classes* outputs.

    Tiles the existing weight rows when *num_classes* is larger than the current output size, or truncates them when
    smaller.  The returned module has ``out_features == num_classes`` so that ``nn.Linear`` metadata stays consistent
    with the actual weight shape — a requirement for correct ONNX export and ``torch.jit.trace`` serialisation.

    Args:
        linear: Source linear layer whose weights are used as the starting point.
        num_classes: Target number of output features.

    Returns:
        A new :class:`~torch.nn.Linear` with ``in_features`` unchanged and ``out_features == num_classes``.
    """
    base = linear.weight.shape[0]
    num_repeats = int(math.ceil(num_classes / base))
    new_weight = linear.weight.detach().repeat(num_repeats, 1)[:num_classes]
    new_bias = linear.bias.detach().repeat(num_repeats)[:num_classes] if linear.bias is not None else None
    new_linear = nn.Linear(linear.in_features, num_classes, bias=new_bias is not None)
    # Copy resized weights/bias into the new layer while preserving requires_grad flags.
    with torch.no_grad():
        new_linear.weight.copy_(new_weight)
        if new_bias is not None and new_linear.bias is not None:
            new_linear.bias.copy_(new_bias)
    new_linear.weight.requires_grad = linear.weight.requires_grad
    if linear.bias is not None and new_linear.bias is not None:
        new_linear.bias.requires_grad = linear.bias.requires_grad
    return new_linear


def _resize_parameter_rows(parameter: nn.Parameter, num_rows: int) -> nn.Parameter:
    """Return a parameter with the first dimension resized by tiling or truncating rows."""
    current_rows = parameter.shape[0]
    if current_rows == num_rows:
        return parameter

    if current_rows == 0:
        new_data = parameter.detach().new_zeros((num_rows, *parameter.shape[1:]))
    else:
        repeats = [int(math.ceil(num_rows / current_rows)), *([1] * (parameter.dim() - 1))]
        new_data = parameter.detach().repeat(*repeats)[:num_rows]
    return nn.Parameter(new_data.clone(), requires_grad=parameter.requires_grad)


def _reset_keypoint_gaussian_output_rows(module: nn.Module) -> None:
    """Reset keypoint precision-Cholesky output rows to unit Gaussian values."""
    layers = getattr(module, "layers", None)
    if layers is None or len(layers) == 0:
        return

    final_layer = layers[-1]
    if not isinstance(final_layer, nn.Linear) or final_layer.out_features <= 6:
        return

    with torch.no_grad():
        final_layer.weight[4:7].zero_()
        if final_layer.bias is not None:
            final_layer.bias[4:7].zero_()


_ENCODER_BLOCK = re.compile(r"\.layer\.(\d+)\.")


def encoder_block_index(name: str) -> int | None:
    """Zero-based encoder (ViT) block a model parameter belongs to, ``None`` for every other parameter.

    Args:
        name: Parameter name from ``LWDETR.named_parameters()``.

    Examples:
        >>> encoder_block_index("backbone.0.encoder.encoder.encoder.layer.7.attention.attention.query.weight")
        7
        >>> encoder_block_index("backbone.0.encoder.encoder.embeddings.cls_token") is None
        True
        >>> encoder_block_index("transformer.decoder.layers.2.linear1.weight") is None
        True
    """
    if not name.startswith("backbone.0.encoder."):
        return None
    match = _ENCODER_BLOCK.search(name)
    return int(match.group(1)) if match else None


class LWDETR(nn.Module):
    """This is the Group DETR v3 module that performs object detection."""

    def __init__(
        self,
        backbone: Joiner,
        transformer: Transformer,
        segmentation_head: SegmentationHead | None,
        num_classes: int,
        num_queries: int,
        aux_loss: bool = False,
        group_detr: int = 1,
        two_stage: bool = False,
        lite_refpoint_refine: bool = False,
        bbox_reparam: bool = False,
        use_grouppose_keypoints: bool = False,
        num_keypoints_per_class: list[int] | None = None,
        grouppose_keypoint_dim_downscale: int = 1,
        keypoint_part_branch: list[int] | None = None,
        keypoint_part_anchors: list[list[int]] | None = None,
        keypoint_part_regions: list[list[int]] | None = None,
        keypoint_part_anchor_units: bool = False,
        keypoint_part_anchor_noise: float = 0.4,
        keypoint_part_anchor_box_output: bool = False,
        keypoint_part_fine_stride: int = 0,
        keypoint_fine_stride: int = 0,
        keypoint_part_branch_freeze: bool = True,
        keypoint_part_branch_tune_blocks: list[int] | None = None,
        keypoint_part_tokens: list[int] | None = None,
        keypoint_part_token_tiles: int = 8,
        keypoint_part_token_zoom: int = 2,
        keypoint_part_token_tile: int = 4,
        keypoint_part_token_centred: bool = False,
        keypoint_part_token_dam: bool = False,
        keypoint_part_token_regions: list[list[int]] | None = None,
        keypoint_dn_number: int = 0,
        keypoint_dn_label_noise_ratio: float = 0.5,
        keypoint_dn_box_noise_scale: float = 0.4,
        keypoint_dn_sigmas: list[float] | None = None,
    ) -> None:
        """Initializes the model.

        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            group_detr: Number of groups to speed detr training. Default is 1.
            lite_refpoint_refine: TODO
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.segmentation_head = segmentation_head
        query_dim = 4
        self.refpoint_embed = nn.Embedding(num_queries * group_detr, query_dim)
        self.query_feat = nn.Embedding(num_queries * group_detr, hidden_dim)
        nn.init.constant_(self.refpoint_embed.weight.data, 0)

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.group_detr = group_detr

        # iter update
        self.lite_refpoint_refine = lite_refpoint_refine
        if not self.lite_refpoint_refine:
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            self.transformer.decoder.bbox_embed = None

        self.bbox_reparam = bbox_reparam

        # GroupPose keypoint heads (group_detr style) — only if GroupPose keypoint mode is active.
        self.use_grouppose_keypoints = use_grouppose_keypoints
        self.num_keypoints_per_class = num_keypoints_per_class or []
        self.grouppose_keypoint_dim_downscale = grouppose_keypoint_dim_downscale
        if self.use_grouppose_keypoints and len(self.num_keypoints_per_class) > num_classes:
            raise ValueError(
                f"num_keypoints_per_class has {len(self.num_keypoints_per_class)} entries but the detection head "
                f"only has {num_classes} classes. Class-logit boosts for keypoint classes with id >= {num_classes} "
                "would be silently truncated. Increase num_classes or shorten num_keypoints_per_class."
            )
        # Flag to ensure the zero-pad warning in ``_aggregate_keypoint_class_logits`` is emitted at most once.
        self._kp_zero_pad_warned = False
        self.keypoint_decoder = getattr(self.transformer, "keypoint_decoder", "grouppose")
        # detrpose_v2: keypoints come from the transformer's DETRPose pose stream, not from a head on the box stream.
        self.pose_stream_enabled = getattr(self.transformer, "pose_stream_enabled", False) is True
        self.pose_score_weight: nn.Parameter | None = None
        if self.pose_stream_enabled:
            # Person logit = box-stream logit + w * (pose-stream logit + LQE). w starts at 0, so the score starts as
            # the box stream's and the pose score is blended in as it learns.
            self.pose_score_weight = nn.Parameter(torch.zeros(1))
        self.keypoint_embed: MLP | None
        if self.use_grouppose_keypoints and not self.pose_stream_enabled:
            self.keypoint_embed = MLP(
                hidden_dim // self.grouppose_keypoint_dim_downscale,
                hidden_dim // self.grouppose_keypoint_dim_downscale,
                8,
                3,
            )
            # Initialize keypoint head to near-identity behavior around zero delta.
            keypoint_out_layer = cast(nn.Linear, self.keypoint_embed.layers[-1])
            nn.init.constant_(keypoint_out_layer.weight.data, 0)
            nn.init.constant_(keypoint_out_layer.bias.data, 0)
        else:
            self.keypoint_embed = None
        # Part branch (keypoint_part_branch = the keypoint indices it owns, e.g. the 110 hand and face points): a copy
        # of the keypoint path that trains alone while every other weight is frozen. Boxes, scores and all other
        # keypoints stay the original model's; only x, y, findable, visible and the Gaussian terms of the listed
        # keypoints are taken from the branch.
        self.keypoint_part_branch = sorted(set(keypoint_part_branch or []))
        self.part_keypoint_embed: MLP | None = None
        self.part_branch_route = True  # False: output the original keypoints everywhere (baseline check)
        if self.keypoint_part_branch:
            total_keypoints = sum(self.num_keypoints_per_class)
            if self.keypoint_embed is None or not getattr(self.transformer, "keypoint_part_branch", False):
                raise ValueError("keypoint_part_branch needs the GroupPose keypoint head and a transformer part branch")
            if self.keypoint_part_branch[0] < 0 or self.keypoint_part_branch[-1] >= total_keypoints:
                raise ValueError(f"keypoint_part_branch indices must lie in [0, {total_keypoints})")
            self.part_keypoint_embed = copy.deepcopy(self.keypoint_embed)
            route = torch.zeros(total_keypoints, 8, dtype=torch.bool)
            route[self.keypoint_part_branch, :7] = True  # channel 7 feeds the person score: always the original
            self._part_route_mask: Tensor
            self.register_buffer("_part_route_mask", route, persistent=False)
        # Part anchors (keypoint_part_anchors = the parts as [start, end) keypoint ranges, e.g. face, left hand,
        # right hand): the branch runs after the original decoder, anchored at the tight box around each part's
        # original keypoints, and its head outputs a correction that is added to the original model's final
        # keypoints (x, y scaled by the part box; the other channels added directly). The head's last layer starts
        # at zero, so an untrained branch outputs the original model's keypoints exactly.
        self.keypoint_part_anchors = [(int(start), int(end)) for start, end in (keypoint_part_anchors or [])]
        if self.keypoint_part_anchors:
            if not self.keypoint_part_branch or not getattr(self.transformer, "keypoint_part_anchors", None):
                raise ValueError("keypoint_part_anchors needs keypoint_part_branch and a transformer with part anchors")
            routed = set(self.keypoint_part_branch)
            if any(index not in routed for start, end in self.keypoint_part_anchors for index in range(start, end)):
                raise ValueError("keypoint_part_anchors: every keypoint of a part must be in keypoint_part_branch")
            # The decoder computes the part boxes from the original keypoints. ``object.__setattr__`` keeps the head
            # out of the decoder's ``_modules`` so no duplicate state-dict keys are created.
            object.__setattr__(self.transformer.decoder, "_keypoint_head", self.keypoint_embed)
        # Part regions (keypoint_part_regions = the parts as [start, end) keypoint ranges; no part branch): from the
        # second decoder layer on, the keypoint tokens of a part read the feature map around the tight box of that
        # part's keypoints from the layer before. The decoder decodes those keypoints with this model's head.
        self.keypoint_part_regions = [(int(start), int(end)) for start, end in (keypoint_part_regions or [])]
        if self.keypoint_part_regions:
            if self.keypoint_embed is None or not getattr(self.transformer, "keypoint_part_regions", None):
                raise ValueError(
                    "keypoint_part_regions needs the GroupPose keypoint head and a transformer with part regions"
                )
            if self.keypoint_part_branch:
                raise ValueError("keypoint_part_regions cannot be combined with keypoint_part_branch")
            # ``object.__setattr__`` keeps the head out of the decoder's ``_modules`` (no duplicate state-dict keys).
            object.__setattr__(self.transformer.decoder, "_keypoint_head", self.keypoint_embed)
        # Part regions, in-box output: in the layers after the first, a part keypoint is ``part box centre + region
        # head output * part box size`` (the box its token read), for a person and for a part unit alike; channels
        # 2-6 are the keypoint head's (detached) plus the region head's. The region head's last layer starts at zero:
        # untrained, it puts a part's keypoints at the centre of the part box. The keypoint head keeps its own
        # person-relative output in every layer: the part boxes are computed from it, so it keeps its loss
        # (``pred_keypoints_base``) and the matcher reads it (``pred_keypoints_match``).
        self.part_region_embed: MLP | None = None
        self.part_unit_template: nn.Parameter | None = None
        if self.keypoint_part_regions:
            assert self.keypoint_embed is not None
            self.part_region_embed = copy.deepcopy(self.keypoint_embed)
            region_out_layer = cast(nn.Linear, self.part_region_embed.layers[-1])
            nn.init.constant_(region_out_layer.weight.data, 0)
            nn.init.constant_(region_out_layer.bias.data, 0)
            region_route = torch.zeros(sum(self.num_keypoints_per_class), 8, dtype=torch.bool)
            for start, end in self.keypoint_part_regions:
                region_route[start:end, :7] = True  # channel 7 feeds the person score: always the keypoint head's
            self._part_region_route: Tensor
            self.register_buffer("_part_region_route", region_route, persistent=False)
        # Part units (keypoint_part_anchor_units, training only): the branch is also trained on ground-truth part
        # boxes, of people and of part-only instances (face / hand datasets), see ``rfdetr.models.part_units``.
        # A unit's keypoints are ``box centre + correction * box size``; the box carries DN-DETR box noise.
        self.keypoint_part_anchor_units = bool(keypoint_part_anchor_units)
        self.keypoint_part_anchor_noise = float(keypoint_part_anchor_noise)
        # Evaluation of the part units (COMET3D scripts/evaluate_zoom_gain.py): when set on the built model, an
        # eval-mode forward with targets also runs the units, on the exact ground-truth part boxes (no box noise).
        self.part_units_in_eval = False
        if self.keypoint_part_anchor_units and not (
            (self.keypoint_part_anchors or self.keypoint_part_regions)
            and getattr(self.transformer, "keypoint_part_anchor_units", False)
        ):
            raise ValueError(
                "keypoint_part_anchor_units needs keypoint_part_anchors or keypoint_part_regions and a transformer "
                "with part units"
            )
        if self.keypoint_part_anchor_units and self.keypoint_part_regions:
            # Part regions: the mean position of every keypoint in its part box, the reference of a unit's keypoints
            # (``_part_region_unit_outputs``); in box-size units from the box centre, zero at start.
            self.part_unit_template = nn.Parameter(torch.zeros(sum(self.num_keypoints_per_class), 2))
        # Box output (keypoint_part_anchor_box_output): a person's branch keypoints are decoded as a part unit's,
        # ``part box centre + head output * part box size`` with the other channels the head output itself. The head
        # then computes one function for people and for part units. The untrained branch (last layer zero) outputs
        # the part box centres, not the original keypoints.
        self.keypoint_part_anchor_box_output = bool(keypoint_part_anchor_box_output)
        if self.keypoint_part_anchor_box_output and not self.keypoint_part_anchors:
            raise ValueError("keypoint_part_anchor_box_output needs keypoint_part_anchors")
        # Part fine map (keypoint_part_fine_stride = 8 or 4, 0 = off): the part branch reads a finer map built from
        # the input image and the frozen model's map (``rfdetr.models.part_fine_map``); the transformer owns it and
        # gets the images from ``forward``.
        self.keypoint_part_fine_stride = int(keypoint_part_fine_stride)
        if self.keypoint_part_fine_stride and getattr(self.transformer, "part_fine_map", None) is None:
            raise ValueError("keypoint_part_fine_stride needs keypoint_part_anchors and a transformer with a fine map")
        # Keypoint fine map (keypoint_fine_stride = 8 or 4, 0 = off): every keypoint token reads a finer map built
        # from the input image and the projector's map; the transformer owns it (``kp_fine_map``) and needs the
        # images. Trained with the whole model; a part branch reads the same map.
        self.keypoint_fine_stride = int(keypoint_fine_stride)
        if self.keypoint_fine_stride and getattr(self.transformer, "kp_fine_map", None) is None:
            raise ValueError("keypoint_fine_stride needs a transformer with a keypoint fine map")
        # Part tokens (keypoint_part_tokens = the encoder blocks that run them; empty = off): finer tokens of the
        # best-scored face / hand tiles, added to the keypoint fine map (rfdetr.models.part_tokens).
        self.part_tokens: PartTokens | None = None
        self.part_token_regions: list[tuple[int, int]] = []
        if keypoint_part_tokens:
            if not (self.keypoint_part_regions and self.keypoint_fine_stride):
                raise ValueError("keypoint_part_tokens needs keypoint_part_regions and keypoint_fine_stride")
            backbone_module = self.backbone[0]
            if isinstance(getattr(backbone_module, "encoder", None), HGNetV2):
                # HGNetV2: zoomed tiles run the encoder's own stem and first stages (PartTokensCNN).
                self.part_tokens = PartTokensCNN.for_backbone(
                    backbone_module,
                    int(self.transformer.d_model),
                    list(keypoint_part_tokens),
                    self.keypoint_fine_stride,
                    num_tiles=int(keypoint_part_token_tiles),
                    tile=int(keypoint_part_token_tile),
                    zoom=int(keypoint_part_token_zoom),
                    centred=bool(keypoint_part_token_centred),
                    dam=bool(keypoint_part_token_dam),
                )
            else:
                encoder = getattr(getattr(backbone_module, "encoder", None), "encoder", None)
                if not hasattr(encoder, "embeddings") or not hasattr(getattr(encoder, "config", None), "num_windows"):
                    raise ValueError("keypoint_part_tokens needs a windowed DINOv2 or an HGNetV2 encoder")
                self.part_tokens = PartTokens(
                    int(encoder.config.hidden_size),
                    int(self.transformer.d_model),
                    list(keypoint_part_tokens),
                    int(encoder.config.patch_size),
                    self.keypoint_fine_stride,
                    num_tiles=int(keypoint_part_token_tiles),
                    tile=int(keypoint_part_token_tile),
                    zoom=int(keypoint_part_token_zoom),
                    centred=bool(keypoint_part_token_centred),
                    dam=bool(keypoint_part_token_dam),
                )
                self.part_tokens.bind(encoder)
            # The part regions the scorer is trained on (keypoint_part_token_regions; empty = every part region).
            self.part_token_regions = [(int(start), int(end)) for start, end in (keypoint_part_token_regions or [])]
            if not set(self.part_token_regions) <= set(self.keypoint_part_regions):
                raise ValueError("keypoint_part_token_regions must be part regions (keypoint_part_regions)")
            self.part_token_regions = self.part_token_regions or list(self.keypoint_part_regions)
            if self.part_tokens.dam:
                # Decoder attention map: every decoder layer's keypoint cross-attention reports its sampling points.
                layers = [getattr(layer, "kp_cross_attn", None) for layer in self.transformer.decoder.layers]
                if any(attention is None for attention in layers):
                    raise ValueError("keypoint_part_token_dam needs keypoint cross-attention in every decoder layer")
                for attention in layers:
                    attention.sampling_hook = self.part_tokens.record_dam
        # keypoint_part_branch_freeze (default): only the part branch trains. False: the whole model trains with the
        # branch (new backbone, keypoint fine map). The original keypoints of the branch's parts are then no output
        # any more, yet the part boxes are computed from them, so they keep their own loss
        # (``pred_keypoints_base``, see ``_part_anchor_keypoints``).
        self.keypoint_part_branch_freeze = bool(keypoint_part_branch_freeze)
        if not self.keypoint_part_branch_freeze:
            if not self.keypoint_part_branch:
                raise ValueError("keypoint_part_branch_freeze=False needs keypoint_part_branch")
            if not self.keypoint_part_anchors:
                raise ValueError("keypoint_part_branch_freeze=False needs keypoint_part_anchors")
        elif self.keypoint_fine_stride and self.keypoint_part_branch:
            raise ValueError(
                "keypoint_fine_stride with keypoint_part_branch needs keypoint_part_branch_freeze=False: the keypoint "
                "fine map is trained with the whole model"
            )
        # Block tuning (S2HAND, https://arxiv.org/abs/2611.10416): these encoder blocks train in place with the part
        # branch. Only the branch's loss reaches them: the transformer hands the map to the frozen decoder detached.
        self.keypoint_part_branch_tune_blocks = sorted(int(index) for index in keypoint_part_branch_tune_blocks or [])
        if self.keypoint_part_branch_tune_blocks:
            if not (self.keypoint_part_branch and self.keypoint_part_anchors and self.keypoint_part_branch_freeze):
                raise ValueError(
                    "keypoint_part_branch_tune_blocks needs keypoint_part_branch, keypoint_part_anchors and "
                    "keypoint_part_branch_freeze=True"
                )
            self.transformer.part_branch_isolate_grad = True
        if self.keypoint_decoder == "detrpose" and self.keypoint_embed is not None:
            # Share the keypoint head with the decoder for per-layer reference refinement. ``object.__setattr__``
            # keeps it out of the decoder's ``_modules`` so no duplicate state-dict keys are created.
            object.__setattr__(self.transformer.decoder, "_keypoint_head", self.keypoint_embed)

        # Contrastive keypoint denoising (training only, rfdetr.models.keypoint_dn): the denoising queries' content
        # is the embedding of their (noised) label. It starts at zero; a loaded checkpoint without it sets every row
        # to the mean of the trained query features (rfdetr.models.weights.init_keypoint_dn_label_embed).
        self.keypoint_dn_number = int(keypoint_dn_number)
        self.keypoint_dn_label_noise_ratio = float(keypoint_dn_label_noise_ratio)
        self.keypoint_dn_box_noise_scale = float(keypoint_dn_box_noise_scale)
        self.keypoint_dn_label_embed: nn.Embedding | None = None
        self.keypoint_dn_sigmas: Tensor | None
        self.register_buffer(
            "keypoint_dn_sigmas",
            torch.tensor(keypoint_dn_sigmas, dtype=torch.float32)
            if keypoint_dn_number > 0 and keypoint_dn_sigmas
            else None,
            persistent=False,
        )
        if self.keypoint_dn_number > 0:
            if not (
                self.use_grouppose_keypoints
                and self.keypoint_decoder == "grouppose"
                and two_stage
                and bbox_reparam
                and hasattr(self.transformer, "keypoint_query_initializer")
            ):
                raise ValueError("keypoint_dn_number needs GroupPose keypoints with two_stage and bbox_reparam")
            if self.keypoint_part_anchors or self.keypoint_part_branch:
                raise ValueError("keypoint_dn_number does not support keypoint_part_anchors / keypoint_part_branch")
            if any(getattr(layer, "inter_instance_kp_attn", False) for layer in self.transformer.decoder.layers):
                raise ValueError("keypoint_dn_number does not support inter_instance_kp_attn")
            if self.keypoint_dn_sigmas is None:
                raise ValueError("keypoint_dn_number needs keypoint_oks_sigmas")
            self.keypoint_dn_label_embed = nn.Embedding(num_classes, int(self.transformer.d_model))
            nn.init.zeros_(self.keypoint_dn_label_embed.weight)

        self._kp_active_mask: Tensor
        self.register_buffer("_kp_active_mask", self._create_kp_active_mask(self.num_keypoints_per_class))

        # init prior_prob setting for focal loss
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        # init bbox_mebed
        bbox_out_layer = cast(nn.Linear, self.bbox_embed.layers[-1])
        nn.init.constant_(bbox_out_layer.weight.data, 0)
        nn.init.constant_(bbox_out_layer.bias.data, 0)

        # two_stage
        self.two_stage = two_stage
        if self.two_stage:
            self.transformer.enc_out_bbox_embed = nn.ModuleList(
                [copy.deepcopy(self.bbox_embed) for _ in range(group_detr)]
            )
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [copy.deepcopy(self.class_embed) for _ in range(group_detr)]
            )
            if self.use_grouppose_keypoints and self.keypoint_embed is not None:
                self.transformer.enc_out_keypoint_embed = nn.ModuleList(
                    [copy.deepcopy(self.keypoint_embed) for _ in range(group_detr)]
                )

        self._export = False
        if self.keypoint_part_branch:
            self.sync_part_branch()
            if self.keypoint_part_branch_freeze:
                self.freeze_all_but_part_branch()

    def _fine_map_reads_encoder(self) -> bool:
        """True when the keypoint fine map builds AnyUp's keys from the encoder's last map."""
        kp_fine_map = getattr(self.transformer, "kp_fine_map", None)
        return kp_fine_map is not None and getattr(kp_fine_map, "anyup_key_dim", None) is not None

    @staticmethod
    def is_part_branch_parameter(name: str) -> bool:
        """True for a parameter / state-dict key of the part branch (a path component starting with ``part_``)."""
        return any(component.startswith("part_") for component in name.split("."))

    def sync_part_branch(self) -> None:
        """Start the part branch as an exact copy of the original keypoint path (tokens, blocks, head)."""
        if self.part_keypoint_embed is None or self.keypoint_embed is None:
            return
        self.part_keypoint_embed.load_state_dict(self.keypoint_embed.state_dict())
        self.transformer.sync_part_branch()
        self.reset_part_anchor()

    def reset_part_anchor(self) -> None:
        """Part anchors: zero the last layer of the branch head and of the part-box positional query.

        The branch head's output is relative to the part box (a correction to the original keypoints, or with
        ``keypoint_part_anchor_box_output`` an offset from the box centre), so its start is zero; weights trained
        without part anchors (outputs relative to the person box) cannot be kept in that layer.
        """
        if not self.keypoint_part_anchors or self.part_keypoint_embed is None:
            return
        pos_head = self.transformer.decoder.part_anchor_pos_head
        assert pos_head is not None
        for head in (self.part_keypoint_embed, pos_head):
            last = cast(nn.Linear, head.layers[-1])
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def is_part_anchor_parameter(name: str) -> bool:
        """True for a parameter / state-dict key that exists only with part anchors (``part_anchor_*``)."""
        return any(component.startswith("part_anchor") for component in name.split("."))

    def reset_part_region(self) -> None:
        """Part regions: the region head restarts as a copy of the keypoint head with a zero last layer.

        Called after loading weights trained without part regions: the region head then reads the tokens through
        the keypoint head's trained hidden layers, and an in-box output starts at the part box centre.
        """
        if self.part_region_embed is None or self.keypoint_embed is None:
            return
        self.part_region_embed.load_state_dict(self.keypoint_embed.state_dict())
        last = cast(nn.Linear, self.part_region_embed.layers[-1])
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    @staticmethod
    def is_part_unit_parameter(name: str) -> bool:
        """True for a parameter / state-dict key that exists only with part units (``part_unit_*``)."""
        return any(component.startswith("part_unit") for component in name.split("."))

    @staticmethod
    def is_part_fine_parameter(name: str) -> bool:
        """True for a parameter / state-dict key that exists only with the part fine map (``part_fine_*``)."""
        return any(component.startswith("part_fine") for component in name.split("."))

    def _part_unit_outputs(self, unit_tokens: list[Tensor | None], units: PartUnits) -> dict[str, Tensor] | None:
        """Part units: per-layer keypoints of the valid units, with their targets.

        ``unit_tokens`` holds, per part, the branch tokens ``[L, B, M, K_part, C]``. The branch head's output is a
        correction: x, y = unit box centre + correction * unit box size, the other channels are the correction itself.
        Keypoints outside the unit's part are zero (their targets are v = -1, excluded from the loss).

        Returns:
            ``pred_keypoints`` ``[L, U, K, 8]`` in the class-padded layout, and the units' ``keypoints`` ``[U, K, 3]``,
            ``areas`` ``[U]`` and ``labels`` ``[U]``; ``None`` when no part produced tokens.
        """
        assert self.part_keypoint_embed is not None
        total_keypoints = sum(self.num_keypoints_per_class)
        predictions = []
        for (start, end), tokens, boxes, valid in zip(
            sorted(self.keypoint_part_anchors), unit_tokens, units.boxes, units.valid
        ):
            if tokens is None or boxes is None or valid is None:
                continue
            correction = cast(Tensor, self.part_keypoint_embed(tokens))  # [L, B, M, K_part, 8]
            correction = torch.nan_to_num(correction, nan=0.0, posinf=0.0, neginf=0.0)
            boxes = boxes.to(correction.dtype)
            centre = boxes[None, :, :, None, :2]
            size = boxes[None, :, :, None, 2:]
            part = torch.cat([centre + correction[..., :2] * size, correction[..., 2:]], dim=-1)
            part = part[:, valid]  # [L, U_part, K_part, 8]
            before = part.new_zeros(part.shape[0], part.shape[1], start, part.shape[-1])
            after = part.new_zeros(part.shape[0], part.shape[1], total_keypoints - end, part.shape[-1])
            predictions.append(torch.cat([before, part, after], dim=2))
        if not predictions:
            return None
        compact = torch.cat(predictions, dim=1)  # [L, U, K, 8]
        if compact.shape[1] != units.count:
            raise ValueError(f"part units: {compact.shape[1]} predictions for {units.count} targets")
        return {
            "pred_keypoints": self._format_keypoint_output(compact, compact.shape[0], compact.shape[1]),
            "keypoints": units.keypoints,
            "areas": units.areas,
            "labels": units.labels,
        }

    def _part_region_delta(self, keypoint_hs: Tensor, frames: Tensor) -> tuple[Tensor, Tensor]:
        """Part regions: the keypoint head's output with the part keypoints' in-box correction added.

        ``keypoint_hs`` is ``[L, B, N, K, C]`` (every layer) or ``[B, N, K, C]`` (export: the last layer); ``frames``
        has the same leading shape with 4 channels: the part box relative to its person box
        (``TransformerDecoder._part_region_references``). For a part keypoint of a layer after the first, x, y become
        ``keypoint head x, y (detached) + region head output * frame size`` (decoded against the person box by the
        caller: the keypoint head's keypoint + output * part box size), and channels 2-6 the keypoint head's
        (detached) plus the region head's. Every other value is the keypoint head's own. The region head starts at
        zero, so the output starts as the keypoint head's: a correction of the previous estimate, as the iterative
        box refinement of "Deformable DETR" (https://arxiv.org/abs/2010.04159).

        Returns:
            ``(delta, base)``: ``[..., K, 8]`` person-relative head outputs with the parts routed in, and the keypoint
            head's own.
        """
        assert self.keypoint_embed is not None and self.part_region_embed is not None
        base = torch.nan_to_num(cast(Tensor, self.keypoint_embed(keypoint_hs)), nan=0.0, posinf=0.0, neginf=0.0)
        region = torch.nan_to_num(cast(Tensor, self.part_region_embed(keypoint_hs)), nan=0.0, posinf=0.0, neginf=0.0)
        frames = frames.to(base.dtype)
        routed = torch.cat(
            [base[..., :2].detach() + region[..., :2] * frames[..., 2:], base[..., 2:].detach() + region[..., 2:]],
            dim=-1,
        )
        return torch.where(self._part_region_layer_route(keypoint_hs), routed, base), base

    def _part_region_layer_route(self, keypoint_hs: Tensor) -> Tensor:
        """Which head outputs the region head replaces: the parts' channels 0-6, in every layer but the first.

        Returns:
            Boolean ``[L, 1, 1, K, 8]`` for per-layer tokens ``[L, B, N, K, C]``, else ``[K, 8]`` (one layer after the
            first: export returns the last one).
        """
        route = self._part_region_route
        if keypoint_hs.dim() != 5:
            return route
        after_first = torch.arange(keypoint_hs.shape[0], device=route.device) > 0
        return route[None, None, None] & after_first[:, None, None, None, None]

    def _part_region_keypoints(
        self, keypoint_hs: Tensor, ref_unsigmoid: Tensor, frames: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Part regions: per-layer keypoints with the in-box part keypoints, and the keypoint head's own.

        Returns:
            ``(keypoints, match_keypoints, base_keypoints)``, each ``[L, B, N, ...]`` in the class-padded layout: the
            output; the keypoint head's own person-relative keypoints, detached, for the matcher (an untrained region
            head puts the part keypoints at the part box centres); and the same with gradient only where the region
            head replaced them in ``keypoints`` (their loss: the part boxes are computed from them).
        """
        delta, base = self._part_region_delta(keypoint_hs, frames)
        keypoints = self._decode_keypoint_delta(delta, ref_unsigmoid, None)
        match_keypoints = self._decode_keypoint_delta(base.detach(), ref_unsigmoid, None)
        # Every other value already has its loss through ``keypoints`` (it is the same tensor there).
        base = torch.where(self._part_region_layer_route(keypoint_hs), base, base.detach())
        return keypoints, match_keypoints, self._decode_keypoint_delta(base, ref_unsigmoid, None)

    def _part_region_unit_outputs(self, unit_tokens: list[Tensor | None], units: PartUnits) -> dict[str, Any] | None:
        """Part units with part regions: per-layer keypoints of the valid units, with their targets.

        ``unit_tokens`` holds, per part, the decoder's keypoint tokens ``[L, B, M, K_part, C]``. The layers after the
        first are decoded as a person's part keypoints there (``_part_region_delta``): x, y = unit box centre + region
        head output * unit box size, channels 2-6 the keypoint head's (detached) plus the region head's. The first
        layer has no output: a person's first layer decodes against the person box, which a unit does not have.

        Returns:
            ``pred_keypoints`` ``[L - 1, U, K, 8]`` in the class-padded layout, the units' ``keypoints``
            ``[U, K, 3]``, ``areas`` ``[U]`` and ``labels`` ``[U]``, and ``first_layer`` = 1; ``None`` when no part
            produced tokens.
        """
        assert self.keypoint_embed is not None and self.part_region_embed is not None
        total_keypoints = sum(self.num_keypoints_per_class)
        predictions = []
        for (start, end), tokens, boxes, valid in zip(
            sorted(self.keypoint_part_regions), unit_tokens, units.boxes, units.valid
        ):
            if tokens is None or boxes is None or valid is None:
                continue
            tokens = tokens[1:]
            base = torch.nan_to_num(cast(Tensor, self.keypoint_embed(tokens)), nan=0.0, posinf=0.0, neginf=0.0)
            region = torch.nan_to_num(cast(Tensor, self.part_region_embed(tokens)), nan=0.0, posinf=0.0, neginf=0.0)
            boxes = boxes.to(region.dtype)
            centre = boxes[None, :, :, None, :2]
            size = boxes[None, :, :, None, 2:]
            # A unit has no person and so no keypoint-head estimate to correct: its reference is the unit box centre
            # plus a learned mean position of each keypoint in its part box (``part_unit_template``, zero at start).
            template = self.part_unit_template[start:end].to(region.dtype)  # type: ignore[index]
            routed = torch.cat(
                [centre + (template + region[..., :2]) * size, base[..., 2:].detach() + region[..., 2:]], dim=-1
            )
            part = torch.where(self._part_region_route[start:end], routed, base)  # [L - 1, B, M, K_part, 8]
            part = part[:, valid]  # [L - 1, U_part, K_part, 8]
            before = part.new_zeros(part.shape[0], part.shape[1], start, part.shape[-1])
            after = part.new_zeros(part.shape[0], part.shape[1], total_keypoints - end, part.shape[-1])
            predictions.append(torch.cat([before, part, after], dim=2))
        if not predictions:
            return None
        compact = torch.cat(predictions, dim=1)  # [L - 1, U, K, 8]
        if compact.shape[1] != units.count:
            raise ValueError(f"part units: {compact.shape[1]} predictions for {units.count} targets")
        return {
            "pred_keypoints": self._format_keypoint_output(compact, compact.shape[0], compact.shape[1]),
            "keypoints": units.keypoints,
            "areas": units.areas,
            "labels": units.labels,
            "first_layer": 1,  # ``pred_keypoints[0]`` is the second decoder layer (criterion: its loss keys)
        }

    def freeze_all_but_part_branch(self) -> None:
        """Only the part branch trains: every other parameter stops requiring gradient.

        With ``keypoint_part_branch_tune_blocks`` the parameters of those encoder blocks train too.

        Raises:
            ValueError: If a block of ``keypoint_part_branch_tune_blocks`` has no parameter in the encoder.
        """
        tuned = set(self.keypoint_part_branch_tune_blocks)
        found: set[int] = set()
        for name, parameter in self.named_parameters():
            block = encoder_block_index(name)
            if block is not None and block in tuned:
                found.add(block)
                parameter.requires_grad_(True)
            else:
                parameter.requires_grad_(self.is_part_branch_parameter(name))
        if found != tuned:
            raise ValueError(
                f"keypoint_part_branch_tune_blocks: the encoder has no block {sorted(tuned - found)} "
                "(parameters named backbone.0.encoder.<...>.layer.<index>.<...>)"
            )

    def _keypoint_head_delta(self, keypoint_hs: Tensor) -> tuple[Tensor, Tensor | None]:
        """Raw keypoint head output ``[..., K, 8]``; with a part branch, its keypoints routed in.

        ``keypoint_hs`` is ``[..., K, C]``, or ``[..., 2K, C]`` with a part branch (original tokens, then the
        branch's). The branch replaces channels 0-6 of its keypoints; channel 7 (the keypoint's term in the person
        score) and every other keypoint stay the original head's.

        Returns:
            ``(delta, original)``: ``original`` is the original head's own output when the branch replaced part of
            ``delta`` (the person score is computed from it, see ``pred_keypoints_score``), else ``None``.
        """
        assert self.keypoint_embed is not None
        if self.part_keypoint_embed is None:
            return cast(Tensor, self.keypoint_embed(keypoint_hs)), None
        num_keypoints = keypoint_hs.shape[-2] // 2
        base = cast(Tensor, self.keypoint_embed(keypoint_hs[..., :num_keypoints, :]))
        if not self.part_branch_route:
            return base, None
        part = self.part_keypoint_embed(keypoint_hs[..., num_keypoints:, :])
        return torch.where(self._part_route_mask, part, base), base

    def _part_anchor_decode(self, anchor: Tensor, correction: Tensor, boxes: Tensor) -> Tensor:
        """Part anchors: a person's branch keypoints from the branch head's output.

        Args:
            anchor: ``[..., K, 8]`` original keypoints (x, y image-normalised).
            correction: ``[..., K, 8]`` branch head output.
            boxes: ``[..., K, 4]`` (cx, cy, w, h) part box of every keypoint (``part_anchor_boxes``).

        Returns:
            ``[..., K, 8]``: x, y = ``anchor + correction * box size`` and the other channels ``anchor + correction``;
            with ``keypoint_part_anchor_box_output`` x, y = ``box centre + correction * box size`` and the other
            channels the correction itself, as a part unit (``_part_unit_outputs``).
        """
        offset = correction[..., :2] * boxes[..., 2:]
        if self.keypoint_part_anchor_box_output:
            return torch.cat([boxes[..., :2] + offset, correction[..., 2:]], dim=-1)
        return torch.cat([anchor[..., :2] + offset, anchor[..., 2:] + correction[..., 2:]], dim=-1)

    def _part_anchor_keypoints(
        self, keypoint_hs: Tensor, ref_unsigmoid: Tensor
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Part anchors: per-layer keypoints with the branch's corrections routed in, and the original ones.

        ``keypoint_hs`` is ``[L, B, N, 2K, C]`` (original tokens, then the branch's). The anchor is the original
        model's final (last-layer) keypoint output, detached. For the branch's keypoints, every layer outputs
        ``anchor_xy + correction_xy * part_box_wh`` and ``anchor_other + correction_other`` (channels 2-6), or with
        ``keypoint_part_anchor_box_output`` the part unit's decoding (see ``_part_anchor_decode``); channel 7 and
        every other keypoint stay the original head's own per-layer output.

        Returns:
            ``(keypoints, score_keypoints, match_keypoints, base_keypoints)``: ``[L, B, N, ...]`` per-layer keypoints
            in the class-padded layout; the original model's last-layer keypoints in the same layout (see
            ``pred_keypoints_score``); with ``keypoint_part_anchor_box_output``, the original model's per-layer
            keypoints ``[L, B, N, ...]`` (detached) the matcher uses (``pred_keypoints_match``), else ``None``; and,
            when the whole model trains (``keypoint_part_branch_freeze=False``), the original model's per-layer
            keypoints ``[L, B, N, ...]`` with gradient in the branch's channels only (``pred_keypoints_base``: the
            loss of the original keypoints the branch replaced in ``keypoints``), else ``None``.
        """
        assert self.keypoint_embed is not None and self.part_keypoint_embed is not None
        num_keypoints = keypoint_hs.shape[-2] // 2
        base = cast(Tensor, self.keypoint_embed(keypoint_hs[..., :num_keypoints, :]))
        base = torch.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)
        correction = cast(Tensor, self.part_keypoint_embed(keypoint_hs[..., num_keypoints:, :]))
        correction = torch.nan_to_num(correction, nan=0.0, posinf=0.0, neginf=0.0)
        ref_wh = ref_unsigmoid[..., 2:].unsqueeze(-2)
        ref_xy = ref_unsigmoid[..., :2].unsqueeze(-2)
        original = torch.cat([base[..., :2] * ref_wh + ref_xy, base[..., 2:]], dim=-1)  # [L, B, N, K, 8]
        anchor = original[-1].detach()  # [B, N, K, 8]
        boxes = part_anchor_boxes(anchor[..., :2], ref_unsigmoid[-1], self.keypoint_part_anchors)  # [B, N, K, 4]
        corrected = self._part_anchor_decode(anchor, correction, boxes)
        routed = torch.where(self._part_route_mask, corrected.to(original.dtype), original)
        keypoints = torch.stack(
            [self._format_keypoint_output(layer, layer.shape[0], layer.shape[1]) for layer in routed], dim=0
        )
        score_keypoints = self._format_keypoint_output(anchor, anchor.shape[0], anchor.shape[1])
        match_keypoints = None
        if self.keypoint_part_anchor_box_output:
            # An untrained branch puts its keypoints at the part box centres; matching by them would differ from the
            # original model's. The matcher gets the original keypoints of every layer.
            match_keypoints = torch.stack(
                [self._format_keypoint_output(layer, layer.shape[0], layer.shape[1]) for layer in original.detach()],
                dim=0,
            )
        base_keypoints = None
        if not self.keypoint_part_branch_freeze:
            # Every other channel already has its loss through ``keypoints`` (it is the same tensor there): detached
            # here, so no channel is trained twice.
            base = torch.where(self._part_route_mask, original, original.detach())
            base_keypoints = torch.stack(
                [self._format_keypoint_output(layer, layer.shape[0], layer.shape[1]) for layer in base], dim=0
            )
        return keypoints, score_keypoints, match_keypoints, base_keypoints

    def _decode_keypoint_delta(self, delta: Tensor, ref_unsigmoid: Tensor, kp_ref_offsets: Tensor | None) -> Tensor:
        """Keypoint head output ``[L, B, N, K, 8]`` -> per-layer keypoints in the class-padded layout.

        x, y become image-normalised coordinates (box-relative offset * box size + box centre); the other channels
        pass through.
        """
        # ``compute_l1_keypoint_loss`` guards its own non-finite inputs with ``torch.where``,
        # but that can only zero the gradient flowing *into* this multiply, not the multiply's
        # own local backward (``d(a*b)/d(b) == a``): a non-finite ``a`` here still poisons
        # ``ref_wh``'s gradient via ``0.0 * nan == nan``, and ``ref_wh`` is shared with the
        # box head. Sanitize at the source instead, before it ever reaches that multiply.
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        ref_wh = ref_unsigmoid[..., 2:].unsqueeze(-2)
        ref_xy = ref_unsigmoid[..., :2].unsqueeze(-2)
        keypoints_delta_xy = delta[..., :2]
        if kp_ref_offsets is not None:
            keypoints_delta_xy = keypoints_delta_xy + kp_ref_offsets
        keypoints_xy = keypoints_delta_xy * ref_wh + ref_xy
        compact = torch.cat([keypoints_xy, delta[..., 2:]], dim=-1)
        return torch.stack(
            [self._format_keypoint_output(layer, layer.shape[0], layer.shape[1]) for layer in compact], dim=0
        )

    def reinitialize_detection_head(self, num_classes: int) -> None:
        """Resize the detection classification head to *num_classes* outputs.

        Replaces ``self.class_embed`` (and each ``enc_out_class_embed`` when the model uses two-stage detection) with a
        new :class:`torch.nn.Linear` whose ``out_features`` equals *num_classes*.  When *num_classes* is larger than the
        current head the existing weights are tiled; when smaller they are truncated.  Replacing the module (rather than
        mutating ``.data``) keeps ``nn.Linear.out_features`` consistent with the actual weight shape, which is required
        for correct ONNX export.

        Args:
            num_classes: Target number of output classes (including background).
        """
        self.class_embed = _resize_linear(self.class_embed, num_classes)

        if self.two_stage:
            assert self.transformer.enc_out_class_embed is not None
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [_resize_linear(cast(nn.Linear, m), num_classes) for m in self.transformer.enc_out_class_embed]
            )

    @staticmethod
    def _create_kp_active_mask(num_keypoints_per_class: list[int]) -> Tensor:
        """Create a compact class-by-keypoint active mask for a keypoint schema."""
        if not num_keypoints_per_class:
            return torch.zeros(0, 0, dtype=torch.bool)

        max_kp = max(num_keypoints_per_class)
        kp_active = torch.zeros(len(num_keypoints_per_class), max_kp, dtype=torch.bool)
        for class_idx, num_keypoints in enumerate(num_keypoints_per_class):
            kp_active[class_idx, :num_keypoints] = True
        return kp_active

    @staticmethod
    def _create_keypoint_class_mask(num_keypoints_per_class: list[int]) -> Tensor:
        """Create an attention mask that blocks cross-class keypoint interactions."""
        # NOTE: near-duplicate of TransformerDecoder._create_keypoint_class_mask in transformer.py
        # (same mask logic; that one reads self.num_keypoints_per_class and registers a buffer,
        # this pure static returns the mask). Keep in sync. Not extracted: lwdetr imports
        # transformer, so a shared helper in transformer would invert the dependency safely but
        # the differing signatures make a shared function awkward.
        if not num_keypoints_per_class:
            return torch.zeros(1, 1, dtype=torch.bool)

        total_keypoints = sum(num_keypoints_per_class)
        mask = torch.zeros(1 + total_keypoints, 1 + total_keypoints, dtype=torch.bool)
        for class_idx_i, num_keypoints_i in enumerate(num_keypoints_per_class):
            if num_keypoints_i == 0:
                continue
            start_i = 1 + sum(num_keypoints_per_class[:class_idx_i])
            end_i = start_i + num_keypoints_i
            for class_idx_j, num_keypoints_j in enumerate(num_keypoints_per_class):
                if num_keypoints_j == 0 or class_idx_i == class_idx_j:
                    continue
                start_j = 1 + sum(num_keypoints_per_class[:class_idx_j])
                end_j = start_j + num_keypoints_j
                mask[start_i:end_i, start_j:end_j] = True
        return mask

    def get_num_keypoints_per_class(self) -> list[int]:
        """Return the current keypoint schema inferred from the active-keypoint mask."""
        return [int(num_keypoints) for num_keypoints in self._kp_active_mask.sum(dim=1).tolist()]

    @staticmethod
    def get_num_keypoints_per_class_from_checkpoint(state_dict: dict[str, Tensor]) -> list[int] | None:
        """Infer the keypoint schema stored in a checkpoint state dict."""
        active_mask = state_dict.get("_kp_active_mask")
        if not isinstance(active_mask, Tensor) or active_mask.ndim != 2:
            return None
        return [int(num_keypoints) for num_keypoints in active_mask.sum(dim=1).tolist()]

    def reinitialize_keypoint_head(self, num_keypoints_per_class: list[int] | None) -> None:
        """Resize schema-dependent GroupPose state to match ``num_keypoints_per_class``."""
        if not self.use_grouppose_keypoints or not num_keypoints_per_class:
            return

        schema = list(num_keypoints_per_class)
        total_keypoints = sum(schema)
        if self.keypoint_part_branch and total_keypoints != sum(self.num_keypoints_per_class):
            raise ValueError("keypoint_part_branch: the keypoint schema cannot be resized (the branch is a copy of it)")
        self.num_keypoints_per_class = schema
        self._kp_active_mask = self._create_kp_active_mask(schema).to(self._kp_active_mask.device)

        if hasattr(self.transformer, "num_keypoints_per_class"):
            self.transformer.num_keypoints_per_class = schema

        decoder = getattr(self.transformer, "decoder", None)
        if decoder is not None:
            if hasattr(decoder, "num_keypoints_per_class"):
                decoder.num_keypoints_per_class = schema
            keypoint_pos_embed = getattr(decoder, "keypoint_pos_embed", None)
            if isinstance(keypoint_pos_embed, nn.Parameter):
                decoder.keypoint_pos_embed = _resize_parameter_rows(keypoint_pos_embed, total_keypoints)
            if hasattr(decoder, "_create_keypoint_class_mask"):
                decoder._create_keypoint_class_mask()
            elif hasattr(decoder, "keypoint_class_mask"):
                current_mask = decoder.keypoint_class_mask
                decoder.keypoint_class_mask = self._create_keypoint_class_mask(schema).to(current_mask.device)

        for initializer_name in ("keypoint_query_initializer", "keypoint_query_initializer_enc"):
            initializer = getattr(self.transformer, initializer_name, None)
            queries = getattr(initializer, "queries", None)
            if initializer is not None and isinstance(queries, nn.Parameter):
                initializer.queries = _resize_parameter_rows(queries, total_keypoints)

    def reset_keypoint_gaussian_parameters(self) -> None:
        """Reset keypoint Gaussian precision outputs to unit values.

        Keypoint channels 4, 5, and 6 encode the lower-triangular precision
        Cholesky parameters ``log_l11``, ``l21``, and ``log_l22``. Zeroing the
        final prediction rows gives ``L = identity`` at the start of finetuning
        while preserving learned keypoint location, visibility, findability, and
        class-logit channels loaded from the checkpoint.
        """
        if not self.use_grouppose_keypoints or self.keypoint_embed is None:
            return

        _reset_keypoint_gaussian_output_rows(self.keypoint_embed)
        enc_keypoint_embed = getattr(self.transformer, "enc_out_keypoint_embed", None)
        if isinstance(enc_keypoint_embed, nn.ModuleList):
            for keypoint_embed in enc_keypoint_embed:
                _reset_keypoint_gaussian_output_rows(keypoint_embed)

    def export(self) -> None:
        self._export = True
        self._forward_origin = self.forward
        self.forward = self.forward_export  # type: ignore[method-assign,assignment]
        for name, m in self.named_modules():
            if hasattr(m, "export") and callable(m.export) and hasattr(m, "_export") and not m._export:
                m.export()

    def _format_keypoint_output(
        self,
        keypoints_compact: Tensor,
        batch_size_expected: int,
        num_queries_expected: int,
    ) -> Tensor:
        """Convert compact GroupPose keypoints to class-padded keypoint layout."""
        if not self.use_grouppose_keypoints or not self.num_keypoints_per_class:
            return keypoints_compact

        if keypoints_compact.dim() != 4:
            return keypoints_compact

        batch_size, num_queries, total_compact_keypoints, keypoint_dim = keypoints_compact.shape
        if batch_size != batch_size_expected or num_queries != num_queries_expected:
            raise ValueError(
                f"_format_keypoint_output received tensor with batch_size={batch_size}, num_queries={num_queries} "
                f"but expected batch_size={batch_size_expected}, num_queries={num_queries_expected}. "
                "Shape mismatch silently bypassed in earlier versions; raise to surface upstream bugs."
            )

        max_num_keypoints = max(self.num_keypoints_per_class)
        total_padded_keypoints = len(self.num_keypoints_per_class) * max_num_keypoints
        total_actual_keypoints = sum(self.num_keypoints_per_class)

        if total_compact_keypoints == total_padded_keypoints:
            # Already in the per-class padded layout — pass through.
            return keypoints_compact
        if total_compact_keypoints != total_actual_keypoints:
            raise ValueError(
                f"_format_keypoint_output received tensor with total_compact_keypoints={total_compact_keypoints} "
                f"but schema expects either compact total={total_actual_keypoints} "
                f"or padded total={total_padded_keypoints} for num_keypoints_per_class={self.num_keypoints_per_class}."
            )

        padded = torch.zeros(
            batch_size,
            num_queries,
            total_padded_keypoints,
            keypoint_dim,
            dtype=keypoints_compact.dtype,
            device=keypoints_compact.device,
        )
        compact_idx = 0
        for class_idx, keypoint_count in enumerate(self.num_keypoints_per_class):
            class_offset = class_idx * max_num_keypoints
            for keypoint_idx in range(keypoint_count):
                padded[:, :, class_offset + keypoint_idx, :] = keypoints_compact[:, :, compact_idx, :]
                compact_idx += 1
        return padded

    def _aggregate_keypoint_class_logits(self, keypoint_predictions: Tensor) -> Tensor:
        """Aggregate keypoint class-logit contributions into detection-class logits."""
        if not self.num_keypoints_per_class:
            return torch.zeros(
                (*keypoint_predictions.shape[:-2], self.class_embed.out_features),
                dtype=keypoint_predictions.dtype,
                device=keypoint_predictions.device,
            )

        num_keypoint_classes = len(self.num_keypoints_per_class)
        max_num_keypoints = max(self.num_keypoints_per_class)
        class_contrib = keypoint_predictions[..., 7].view(
            *keypoint_predictions.shape[:-2], num_keypoint_classes, max_num_keypoints
        )
        class_contrib = class_contrib * self._kp_active_mask.to(class_contrib.dtype)
        class_boost = class_contrib.sum(dim=-1)

        detection_num_classes = self.class_embed.out_features
        foreground_num_classes = detection_num_classes - 1
        if class_boost.shape[-1] < detection_num_classes:
            if class_boost.shape[-1] < foreground_num_classes:
                # Only warn when the schema doesn't cover all foreground detection classes.
                # The background slot (index detection_num_classes-1) always receives zero boost,
                # so a schema that covers exactly num_classes foreground classes is correct and
                # does not warrant a warning.
                if not self._kp_zero_pad_warned:
                    logger.warning(
                        "Keypoint class-logit boost has %d classes but detection head has %d foreground classes; "
                        "zero-padding boost for classes %d..%d. Detection classes with no keypoint schema "
                        "will receive zero boost. This warning is emitted once per model instance.",
                        class_boost.shape[-1],
                        foreground_num_classes,
                        class_boost.shape[-1],
                        foreground_num_classes - 1,
                    )
                    self._kp_zero_pad_warned = True
            class_boost = torch.cat(
                [
                    class_boost,
                    class_boost.new_zeros(*class_boost.shape[:-1], detection_num_classes - class_boost.shape[-1]),
                ],
                dim=-1,
            )
        elif class_boost.shape[-1] > detection_num_classes:
            # Unreachable under normal use: ``__init__`` raises ``ValueError`` when
            # ``len(num_keypoints_per_class) > num_classes``. Kept defensively in case
            # ``class_embed`` is resized post-init.
            class_boost = class_boost[..., :detection_num_classes]
        return class_boost

    def forward(self, samples: NestedTensor, targets: list[dict[str, Tensor]] | None = None) -> dict[str, Any]:
        """The forward expects a NestedTensor, which consists of:

           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1], relative to the
                           size of each individual image (disregarding possible padding). See PostProcess for
                           information on how to retrieve the unnormalized bounding box.
           - "aux_outputs": Optional, only returned when auxiliary losses are activated. It is a list of
                            dictionaries containing the two above keys for each decoder layer.
        """
        if isinstance(samples, (list, Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, poss, cross_attn_features = self.backbone(samples)

        srcs = []
        masks = []
        for feat in features:
            src, mask = feat.decompose()
            srcs.append(src)
            masks.append(mask)
            assert mask is not None

        if self.training:
            refpoint_embed_weight = self.refpoint_embed.weight
            query_feat_weight = self.query_feat.weight
        else:
            # only use one group in inference
            refpoint_embed_weight = self.refpoint_embed.weight[: self.num_queries]
            query_feat_weight = self.query_feat.weight[: self.num_queries]

        if self.segmentation_head is not None:
            seg_head_fwd = self.segmentation_head.sparse_forward if self.training else self.segmentation_head.forward

        cross_attn_srcs = None
        if cross_attn_features is not None:
            cross_attn_srcs = []
            for feature in cross_attn_features:
                cross_src, _ = feature.decompose()
                cross_attn_srcs.append(cross_src)

        part_units: PartUnits | None = None
        run_units = self.training or self.part_units_in_eval
        if self.keypoint_part_anchor_units and run_units and targets is not None:
            part_units = build_part_units(
                targets,
                self.keypoint_part_anchors or self.keypoint_part_regions,
                self.num_queries,
                self.keypoint_part_anchor_noise if self.training else 0.0,
                samples.tensors.device,
            )
        transformer_kwargs: dict[str, Any] = {}
        if part_units is not None:
            transformer_kwargs["part_unit_boxes"] = part_units.boxes
        if self.keypoint_part_fine_stride or self.keypoint_fine_stride:
            transformer_kwargs["part_image"] = samples.tensors
            transformer_kwargs["part_image_mask"] = samples.mask
        if self._fine_map_reads_encoder():
            transformer_kwargs["kp_fine_keys"] = self.backbone[0].pop_last_encoder_map()
        part_scores: Tensor | None = None
        part_score_targets: Tensor | None = None
        if self.part_tokens is not None:
            if self.training and targets is not None:
                patch_size = self.part_tokens.patch_size
                part_score_targets = part_token_targets(
                    targets,
                    self.part_token_regions,
                    samples.mask,
                    patch_size,
                    (samples.tensors.shape[-2] // patch_size, samples.tensors.shape[-1] // patch_size),
                ).to(samples.tensors.device)
            transformer_kwargs["kp_fine_extra"], part_scores = self.part_tokens(
                samples.tensors, samples.mask, part_score_targets
            )
            if self.part_tokens.dam and part_score_targets is not None:
                # Training: the decoder's face / hand keypoint tokens report where they sample (pop_dam below).
                part_keypoints = torch.cat([torch.arange(start, end) for start, end in self.part_token_regions]).to(
                    samples.tensors.device
                )
                self.part_tokens.start_dam(
                    tuple(part_score_targets.shape[-2:]),
                    max(self.num_keypoints_per_class),
                    part_keypoints,
                    self.group_detr,
                    self.num_queries + int(getattr(self.transformer, "num_registers", 0)),
                )

        keypoint_dn = self._keypoint_dn_queries(targets) if self.training else None
        if keypoint_dn is not None:
            assert self.keypoint_dn_label_embed is not None
            content = self.keypoint_dn_label_embed(keypoint_dn.labels.clamp(min=0))
            content = content * (keypoint_dn.labels >= 0)[..., None].to(content.dtype)
            transformer_kwargs["keypoint_dn"] = (
                content,
                keypoint_dn.boxes,
                keypoint_dn.keypoints,
                keypoint_dn.attn_mask,
            )
        transformer_outputs = self.transformer(
            srcs,
            masks,
            poss,
            refpoint_embed_weight,
            query_feat_weight,
            cross_attn_srcs=cross_attn_srcs,
            targets=targets if self.pose_stream_enabled else None,
            image_size=cast(tuple[int, int], tuple(samples.tensors.shape[-2:])),
            **transformer_kwargs,
        )
        if self.part_tokens is not None and self.part_tokens.dam:
            dam = self.part_tokens.pop_dam()
            if part_score_targets is not None:
                if dam is None:
                    raise RuntimeError(
                        "keypoint_part_token_dam: no keypoint cross-attention call of the person queries was recorded"
                    )
                part_score_targets = self.part_tokens.dam_targets(part_score_targets, dam.to(part_score_targets.device))
        pose_out: dict[str, Any] | None = None
        if self.pose_stream_enabled:
            hs, ref_unsigmoid, hs_enc, ref_enc, pose_out = transformer_outputs[:5]
            keypoint_hs = None
            enc_kp_predictions = None
            kp_ref_offsets = None
        elif self.use_grouppose_keypoints:
            hs, ref_unsigmoid, hs_enc, ref_enc, keypoint_hs, enc_kp_predictions = transformer_outputs[:6]
            # detrpose: per-layer box-relative keypoint reference offsets, appended just before ``cls_ts``.
            kp_ref_offsets = transformer_outputs[-2] if self.keypoint_decoder == "detrpose" else None
        else:
            hs, ref_unsigmoid, hs_enc, ref_enc = transformer_outputs[:4]
            keypoint_hs = None
            enc_kp_predictions = None
            kp_ref_offsets = None
        # Last element: enc_out_class_embed's output at the two-stage selected positions, already
        # gathered by Transformer._two_stage_group_selection -- None on the rare fallback path
        # (custom/heterogeneous group modules), where the loop below still recomputes it.
        cls_ts = transformer_outputs[-1]

        out: dict[str, Any] = {}
        if hs is not None:
            if self.bbox_reparam:
                outputs_coord_delta = self.bbox_embed(hs)
                outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
                outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
                outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
            else:
                outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()

            outputs_class = self.class_embed(hs)
            outputs_keypoints = None
            score_keypoints = None  # part branch: the original model's keypoints, for the person score
            match_keypoints = None  # part anchors with box output: the original model's keypoints, for the matcher
            base_keypoints = None  # part anchors, whole model trained: the original model's keypoints, for their loss
            pose_logits = pose_valid = None
            if pose_out is not None:
                outputs_class, outputs_keypoints, pose_logits, pose_valid = self._detrpose_v2_layer_outputs(
                    outputs_class, pose_out
                )

            if self.use_grouppose_keypoints and self.keypoint_embed is not None:
                if keypoint_hs is None:
                    raise ValueError("use_grouppose_keypoints=True requires keypoint_hs from transformer outputs.")

                original_delta = None
                if self.keypoint_part_anchors and self.part_branch_route:
                    outputs_keypoints, score_keypoints, match_keypoints, base_keypoints = self._part_anchor_keypoints(
                        keypoint_hs, ref_unsigmoid
                    )
                elif self.keypoint_part_regions:
                    # Part regions: the transformer's entry 7 holds the box every keypoint token read.
                    outputs_keypoints, match_keypoints, base_keypoints = self._part_region_keypoints(
                        keypoint_hs, ref_unsigmoid, transformer_outputs[7]
                    )
                else:
                    outputs_keypoints_delta, original_delta = self._keypoint_head_delta(keypoint_hs)
                    outputs_keypoints = self._decode_keypoint_delta(
                        outputs_keypoints_delta, ref_unsigmoid, kp_ref_offsets
                    )
                if original_delta is not None:
                    # Part branch: postprocessing folds the keypoints' uncertainty into the person score. That term
                    # is computed from the original model's keypoints, so the ranking of detections stays its own.
                    with torch.no_grad():
                        score_keypoints = self._decode_keypoint_delta(original_delta, ref_unsigmoid, kp_ref_offsets)[-1]
                outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)

            if self.segmentation_head is not None:
                outputs_masks = seg_head_fwd(features[0].tensors, hs, cast(tuple[int, int], samples.tensors.shape[-2:]))

            out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
            if self.segmentation_head is not None:
                out["pred_masks"] = outputs_masks[-1]
            if outputs_keypoints is not None:
                out["pred_keypoints"] = outputs_keypoints[-1]
            if score_keypoints is not None:
                out["pred_keypoints_score"] = score_keypoints
            if part_units is not None:
                # Part units' tokens: the transformer's entry directly before ``cls_ts``.
                unit_outputs = (
                    self._part_region_unit_outputs(transformer_outputs[-2], part_units)
                    if self.keypoint_part_regions
                    else self._part_unit_outputs(transformer_outputs[-2], part_units)
                )
                if unit_outputs is not None:
                    out["part_units"] = unit_outputs
            if self.aux_loss:
                out["aux_outputs"] = self._set_aux_loss(
                    outputs_class,
                    outputs_coord,
                    outputs_masks if self.segmentation_head is not None else None,
                    outputs_keypoints,
                )
            if match_keypoints is not None:
                out["pred_keypoints_match"] = match_keypoints[-1]
                for aux, layer_keypoints in zip(out.get("aux_outputs", []), match_keypoints[:-1]):
                    aux["pred_keypoints_match"] = layer_keypoints
            if base_keypoints is not None and self.training:
                out["pred_keypoints_base"] = base_keypoints[-1]
                for aux, layer_keypoints in zip(out.get("aux_outputs", []), base_keypoints[:-1]):
                    aux["pred_keypoints_base"] = layer_keypoints
            if part_scores is not None and part_score_targets is not None:
                # Part tokens: the scorer's logits and their targets (criterion ``loss_part_score``).
                out["pred_part_scores"] = part_scores
                out["part_score_targets"] = part_score_targets
            if pose_out is not None and pose_logits is not None and pose_valid is not None:
                out["pose_logits"] = pose_logits[-1]
                out["pose_valid"] = pose_valid
                out["pose_match_mask"] = pose_valid
                for layer_idx, aux in enumerate(out.get("aux_outputs", [])):
                    aux["pose_logits"] = pose_logits[layer_idx]
                    aux["pose_valid"] = pose_valid
                    aux["pose_match_mask"] = pose_valid
                if self.training:
                    out.update(self._detrpose_v2_training_outputs(pose_out, pose_valid))

        if keypoint_dn is not None:
            dn_raw = self.transformer.pop_dn_outputs()
            if dn_raw is None:
                raise RuntimeError("keypoint denoising: the transformer returned no denoising pass")
            out["dn_outputs"] = self._keypoint_dn_outputs(*dn_raw)
            out["dn_meta"] = {"indices": keypoint_dn.indices, "num_groups": keypoint_dn.num_groups}

        if self.two_stage:
            assert self.transformer.enc_out_class_embed is not None
            if cls_ts is not None:
                # Already computed by Transformer._two_stage_group_selection: enc_out_class_embed is a
                # plain per-position Linear, so its output gathered at the selected positions there is
                # exactly what re-running it here on the same gathered hidden state would produce.
                cls_enc = cls_ts
            else:
                group_detr = self.group_detr if self.training else 1
                hs_enc_list = hs_enc.chunk(group_detr, dim=1)
                cls_enc_list = []
                for g_idx in range(group_detr):
                    cls_enc_gidx = self.transformer.enc_out_class_embed[g_idx](hs_enc_list[g_idx])
                    cls_enc_list.append(cls_enc_gidx)

                cls_enc = torch.cat(cls_enc_list, dim=1)
            keypoints_enc = None
            enc_pose_valid = None
            if pose_out is not None:
                keypoints_enc = self._scatter_pose_queries(
                    self._with_extra_channels(pose_out["enc_poses"], None), pose_out, cls_enc.shape[1]
                )
                enc_pose_valid = self._pose_valid_mask(pose_out, cls_enc.shape[1])
            if self.use_grouppose_keypoints and enc_kp_predictions is not None:
                keypoints_enc = self._format_keypoint_output(
                    enc_kp_predictions,
                    enc_kp_predictions.shape[0],
                    enc_kp_predictions.shape[1],
                )
                cls_enc = cls_enc + self._aggregate_keypoint_class_logits(keypoints_enc)

            if self.segmentation_head is not None:
                masks_enc = seg_head_fwd(
                    features[0].tensors,
                    [
                        hs_enc,
                    ],
                    cast(tuple[int, int], samples.tensors.shape[-2:]),
                    skip_blocks=True,
                )[0]

            if hs is not None:
                out["enc_outputs"] = {"pred_logits": cls_enc, "pred_boxes": ref_enc}
                if self.segmentation_head is not None:
                    out["enc_outputs"]["pred_masks"] = masks_enc
                if keypoints_enc is not None:
                    out["enc_outputs"]["pred_keypoints"] = keypoints_enc
                if enc_pose_valid is not None:
                    out["enc_outputs"]["pose_valid"] = enc_pose_valid
            else:
                out = {"pred_logits": cls_enc, "pred_boxes": ref_enc}
                if self.segmentation_head is not None:
                    out["pred_masks"] = masks_enc
                if keypoints_enc is not None:
                    out["pred_keypoints"] = keypoints_enc

        return out

    def _keypoint_dn_queries(self, targets: list[dict[str, Tensor]] | None) -> KeypointDNQueries | None:
        """The batch's contrastive keypoint denoising queries (training with ``keypoint_dn_number``), else ``None``.

        Part-only instances (face / hand crops without a person label) are no people: they get no denoising query,
        as they take no part in matching.
        """
        if self.keypoint_dn_number <= 0 or targets is None or self.keypoint_dn_sigmas is None:
            return None
        parts = self.keypoint_part_anchors or self.keypoint_part_regions
        people = strip_part_only(targets, parts) if self.keypoint_part_anchor_units and parts else targets
        return build_keypoint_dn(
            people,
            int(max(self.num_keypoints_per_class)),
            self.keypoint_dn_sigmas,
            dn_number=self.keypoint_dn_number,
            label_noise_ratio=self.keypoint_dn_label_noise_ratio,
            box_noise_scale=self.keypoint_dn_box_noise_scale,
            num_classes=int(self.class_embed.out_features),
        )

    def _keypoint_dn_outputs(
        self, hs: Tensor, ref_unsigmoid: Tensor, keypoint_hs: Tensor, frames: Tensor | None
    ) -> dict[str, Any]:
        """Head outputs of the denoising pass, per decoder layer, in the layout of the matching queries' outputs.

        The same heads as the matching queries (box, class with the keypoints' class term, keypoints; part regions:
        the region-corrected keypoints and the base keypoints with their own loss).
        """
        outputs_coord_delta = self.bbox_embed(hs)
        outputs_coord = torch.cat(
            [
                outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2],
                outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:],
            ],
            dim=-1,
        )
        outputs_class = self.class_embed(hs)
        base_keypoints = None
        if self.keypoint_part_regions:
            if frames is None:
                raise ValueError("keypoint denoising with part regions needs the region frames")
            outputs_keypoints, _, base_keypoints = self._part_region_keypoints(keypoint_hs, ref_unsigmoid, frames)
        else:
            delta, _ = self._keypoint_head_delta(keypoint_hs)
            outputs_keypoints = self._decode_keypoint_delta(delta, ref_unsigmoid, None)
        outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)
        out: dict[str, Any] = {
            "pred_logits": outputs_class[-1],
            "pred_boxes": outputs_coord[-1],
            "pred_keypoints": outputs_keypoints[-1],
            "aux_outputs": self._set_aux_loss(outputs_class, outputs_coord, None, outputs_keypoints),
        }
        if base_keypoints is not None:
            out["pred_keypoints_base"] = base_keypoints[-1]
            for aux, layer_keypoints in zip(out["aux_outputs"], base_keypoints[:-1]):
                aux["pred_keypoints_base"] = layer_keypoints
        return out

    @staticmethod
    def _with_extra_channels(poses: Tensor, extra: Tensor | None) -> Tensor:
        """Append RF-DETR's 6 non-xy keypoint channels (zeros when the extra heads are off) to ``poses [..., 2]``.

        Args:
            poses: Keypoint xy in normalised image coordinates.
            extra: ``[..., 6]`` findable, visible, Cholesky ×3 and class-contribution channels, or ``None``.

        Returns:
            ``[..., 8]`` float32 keypoints in the layout ``compute_l1_keypoint_loss`` and ``PostProcess`` expect
            (float32 like the box stream: under bf16 autocast the pose stream returns bf16, which is too coarse for
            coordinates and breaks ``PostProcess``'s float32 index writes).
        """
        poses = poses.float()
        if extra is None:
            extra = poses.new_zeros(*poses.shape[:-1], 6)
        return torch.cat([poses, extra.float()], dim=-1)

    @staticmethod
    def _scatter_pose_queries(
        values: Tensor, pose_out: dict[str, Any], num_queries_total: int, layered: bool = False
    ) -> Tensor:
        """Scatter per-candidate pose-stream values back into the box stream's query layout.

        Args:
            values: ``[(L,) B * G, M, ...]`` values for the spawned candidates (batch-major groups).
            pose_out: Pose-stream outputs (``candidates [B, G, M]``, ``groups``).
            num_queries_total: Box-stream queries per image (``G * nq``).
            layered: ``values`` has a leading decoder-layer dimension.

        Returns:
            ``[(L,) B, G * nq, ...]`` with zeros at queries that spawned no pose.
        """
        candidates: Tensor = pose_out["candidates"]
        bs, groups, m = candidates.shape
        nq = num_queries_total // groups
        offsets = torch.arange(groups, device=candidates.device)[None, :, None] * nq
        index = (candidates + offsets).reshape(bs, groups * m)
        if not layered:
            values = values.unsqueeze(0)
        num_layers = values.shape[0]
        trailing = values.shape[3:]
        values = values.reshape(num_layers, bs, groups * m, *trailing)
        full = values.new_zeros(num_layers, bs, num_queries_total, *trailing)
        expanded = index.view(1, bs, groups * m, *([1] * len(trailing))).expand(num_layers, -1, -1, *trailing)
        full = full.scatter(2, expanded, values)
        return full if layered else full[0]

    def _pose_valid_mask(self, pose_out: dict[str, Any], num_queries_total: int) -> Tensor:
        """Return ``[B, G * nq]``: True at queries that spawned a pose-stream query."""
        candidates: Tensor = pose_out["candidates"]
        ones = torch.ones(
            candidates.shape[0] * candidates.shape[1], candidates.shape[2], dtype=torch.bool, device=candidates.device
        )
        return self._scatter_pose_queries(ones, pose_out, num_queries_total)

    def _detrpose_v2_layer_outputs(
        self, outputs_class: Tensor, pose_out: dict[str, Any]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Merge the pose stream into the box stream's per-layer outputs.

        Box-stream layer ``l`` is paired with pose-stream layer ``l`` (both have ``dec_layers`` layers). Queries that
        spawned no pose keep their class logits for other classes; at inference their person logit is pushed down by
        100 so a person is always reported by a query that carries keypoints.

        Args:
            outputs_class: Box-stream logits ``[L, B, G * nq, n_cls]``.
            pose_out: Pose-stream outputs.

        Returns:
            ``(logits [L, B, G * nq, n_cls], keypoints [L, B, G * nq, K, 8], pose_logits [L, B, G * nq],
            pose_valid [B, G * nq])``.
        """
        assert self.pose_score_weight is not None
        outputs_class = outputs_class.float()  # float32 like the keypoints (PostProcess writes float32 fused scores)
        num_layers, bs, total, _ = outputs_class.shape
        if pose_out["poses"].shape[0] != num_layers:
            raise ValueError(
                f"detrpose_v2 needs as many pose-stream layers as box-stream layers "
                f"({pose_out['poses'].shape[0]} vs {num_layers})"
            )
        keypoints = self._scatter_pose_queries(
            self._with_extra_channels(pose_out["poses"], pose_out.get("extra")), pose_out, total, layered=True
        )
        pose_logits = self._scatter_pose_queries(pose_out["logits"][..., 0].float(), pose_out, total, layered=True)
        pose_valid = self._pose_valid_mask(pose_out, total)
        person = self.transformer.pose_class_index
        person_logit = outputs_class[..., person]
        # Inference: only pose-carrying queries may report a person (-100 on the others). Training keeps the logits
        # unmasked and steers person matches to pose-carrying queries with a matching cost instead
        # (``pose_match_mask``), so an image with more people than candidates does not produce huge class losses.
        fallback = person_logit if self.training else person_logit - 100.0
        fused = torch.where(
            pose_valid.unsqueeze(0),
            person_logit + self.pose_score_weight.float() * pose_logits,
            fallback,
        )
        outputs_class = torch.cat(
            [outputs_class[..., :person], fused.unsqueeze(-1), outputs_class[..., person + 1 :]], dim=-1
        )
        return outputs_class, keypoints, pose_logits, pose_valid

    def _detrpose_v2_training_outputs(self, pose_out: dict[str, Any], pose_valid: Tensor) -> dict[str, Any]:
        """Training-only pose-stream outputs: the layer-0 ``pre_pose_embed`` head and the CDN reconstruction.

        Args:
            pose_out: Pose-stream outputs.
            pose_valid: ``[B, G * nq]`` queries with a pose.

        Returns:
            ``pose_pre_outputs`` (scattered to the query layout) and, when CDN ran, ``pose_dn``.
        """
        total = pose_valid.shape[1]
        result: dict[str, Any] = {
            "pose_pre_outputs": {
                "pred_keypoints": self._scatter_pose_queries(
                    self._with_extra_channels(pose_out["pre_poses"], None), pose_out, total
                ),
                "pose_logits": self._scatter_pose_queries(pose_out["pre_logits"][..., 0].float(), pose_out, total),
                "pose_valid": pose_valid,
            }
        }
        dn = pose_out.get("dn")
        if dn is not None:
            result["pose_dn"] = {
                "pred_keypoints": self._with_extra_channels(dn["poses"], dn.get("extra")),  # [L, B, pad, K, 8]
                "pose_logits": dn["logits"][..., 0].float(),  # [L, B, pad]
                "pre_keypoints": self._with_extra_channels(dn["pre_poses"], None),
                "pre_logits": dn["pre_logits"][..., 0].float(),
                "dn_meta": dn["dn_meta"],
            }
        return result

    def _forward_export_detrpose_v2(self, transformer_outputs: tuple[Any, ...]) -> tuple[Tensor, Tensor, Tensor]:
        """Export head of ``keypoint_decoder='detrpose_v2'``: the eval-mode merge of ``forward``, final layer only.

        The pose stream runs unchanged inside the transformer (eval: one group, ``spawn_topk_eval`` candidates). Only
        its last layer is merged, since that is all ``forward`` hands to ``PostProcess`` at inference, and the
        exported box decoder already returns only its last layer (``[B, N, C]``, no layer axis).

        Args:
            transformer_outputs: ``Transformer.forward`` outputs ``(hs, ref, memory_ts, boxes_ts, pose_out, cls_ts)``.

        Returns:
            ``(boxes [B, N, 4], logits [B, N, n_cls], keypoints [B, N, K, 8])``, the same layout as GroupPose export.
        """
        hs, ref_unsigmoid, _, _, pose_out = transformer_outputs[:5]
        if hs is None:
            raise NotImplementedError("keypoint_decoder='detrpose_v2' export needs dec_layers > 0")
        if self.bbox_reparam:
            outputs_coord_delta = self.bbox_embed(hs)
            outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
            outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
            outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
        else:
            outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()
        last_layer = {key: pose_out[key][-1:] for key in ("poses", "logits") if key in pose_out}
        if pose_out.get("extra") is not None:
            last_layer["extra"] = pose_out["extra"][-1:]
        last_layer["candidates"] = pose_out["candidates"]
        last_layer["groups"] = pose_out["groups"]
        outputs_class, outputs_keypoints, _, _ = self._detrpose_v2_layer_outputs(
            self.class_embed(hs).unsqueeze(0), last_layer
        )
        return outputs_coord, outputs_class[0], outputs_keypoints[0]

    def forward_export(self, tensors: Tensor) -> tuple[Tensor, ...]:
        """Run the export graph on a plain image batch.

        Args:
            tensors: Normalized images of shape ``(B, 3, H, W)``.

        Returns:
            ``(boxes, logits)`` for detection, ``(boxes, logits, masks)`` for segmentation, or
            ``(boxes, logits, keypoints)`` for keypoint models; with a part branch a fourth output follows, the
            original model's keypoints that postprocessing computes the person score from.
        """
        srcs, _, poss, cross_attn_srcs = self.backbone(tensors)
        # only use one group in inference
        refpoint_embed_weight = self.refpoint_embed.weight[: self.num_queries]
        query_feat_weight = self.query_feat.weight[: self.num_queries]

        transformer_outputs = self.transformer(
            srcs,
            None,
            poss,
            refpoint_embed_weight,
            query_feat_weight,
            cross_attn_srcs=cross_attn_srcs,
            part_image=tensors if self.keypoint_part_fine_stride or self.keypoint_fine_stride else None,
            kp_fine_extra=self.part_tokens(tensors)[0] if self.part_tokens is not None else None,
            kp_fine_keys=self.backbone[0].pop_last_encoder_map() if self._fine_map_reads_encoder() else None,
        )
        if self.pose_stream_enabled:
            return self._forward_export_detrpose_v2(transformer_outputs)
        if self.use_grouppose_keypoints:
            hs, ref_unsigmoid, hs_enc, ref_enc, keypoint_hs, enc_kp_predictions, _ = transformer_outputs[:7]
        else:
            hs, ref_unsigmoid, hs_enc, ref_enc = transformer_outputs[:4]
            keypoint_hs = None
            enc_kp_predictions = None

        outputs_masks = None
        outputs_keypoints = None
        outputs_score_keypoints = None

        if hs is not None:
            if self.bbox_reparam:
                outputs_coord_delta = self.bbox_embed(hs)
                outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
                outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
                outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
            else:
                outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()
            outputs_class = self.class_embed(hs)
            if self.use_grouppose_keypoints and self.keypoint_embed is not None:
                if keypoint_hs is None:
                    raise ValueError("use_grouppose_keypoints=True requires keypoint_hs from transformer outputs.")
                if self.keypoint_part_anchors and self.part_branch_route:
                    # Part anchors: the original head's output first; the branch's correction is added below.
                    outputs_keypoints_delta = self.keypoint_embed(keypoint_hs[..., : keypoint_hs.shape[-2] // 2, :])
                    original_delta = outputs_keypoints_delta
                elif self.keypoint_part_regions:
                    # Part regions: the part keypoints of the layers after the first, in their part boxes (the
                    # transformer's entry 7), as ``_part_region_keypoints`` in ``forward``.
                    outputs_keypoints_delta, _ = self._part_region_delta(keypoint_hs, transformer_outputs[7])
                    original_delta = None
                else:
                    outputs_keypoints_delta, original_delta = self._keypoint_head_delta(keypoint_hs)
                # Same math as ``forward``'s ``delta_xy * ref_wh.unsqueeze(-2) + ref_xy.unsqueeze(-2)``, but on the
                # flattened ``(..., K * 2)`` layout: onnx2tf mis-transposes the rank-4 broadcast over the keypoint
                # axis and the TFLite conversion fails (#1514). ``repeat`` with a full-rank argument, not ``tile``: the
                # ONNX lowering of ``tile`` adds ``If`` nodes that onnxsim cannot simplify.
                delta_xy = outputs_keypoints_delta[..., :2]
                repeats = (*([1] * (ref_unsigmoid.dim() - 1)), delta_xy.shape[-2])
                ref_wh = ref_unsigmoid[..., 2:].repeat(repeats)
                ref_xy = ref_unsigmoid[..., :2].repeat(repeats)
                keypoints_xy = (delta_xy.flatten(-2) * ref_wh + ref_xy).view(delta_xy.shape)
                keypoints_other = outputs_keypoints_delta[..., 2:]
                outputs_keypoints = torch.cat([keypoints_xy, keypoints_other], dim=-1)
                if original_delta is not None:
                    # Part branch: the original model's own keypoints, the fourth output (``keypoints_score``).
                    # Postprocessing folds the keypoints' uncertainty into the person score from these, as
                    # ``pred_keypoints_score`` in ``forward``.
                    if original_delta is outputs_keypoints_delta:
                        outputs_score_keypoints = outputs_keypoints
                    else:
                        original_xy = (original_delta[..., :2].flatten(-2) * ref_wh + ref_xy).view(delta_xy.shape)
                        outputs_score_keypoints = torch.cat([original_xy, original_delta[..., 2:]], dim=-1)
                    if self.keypoint_part_anchors:
                        # Part anchors: the branch output is decoded against the original keypoints' part boxes
                        # (as ``_part_anchor_keypoints``; one layer, so the anchor is this layer's original output).
                        anchor_boxes = outputs_score_keypoints
                        box_reference = ref_unsigmoid
                        if anchor_boxes.dim() == 5:
                            anchor_boxes, box_reference = anchor_boxes[-1], ref_unsigmoid[-1]
                        boxes = part_anchor_boxes(anchor_boxes[..., :2], box_reference, self.keypoint_part_anchors)
                        assert self.part_keypoint_embed is not None
                        num_keypoints = keypoint_hs.shape[-2] // 2
                        correction = self.part_keypoint_embed(keypoint_hs[..., num_keypoints:, :])
                        corrected = self._part_anchor_decode(outputs_score_keypoints, correction, boxes)
                        outputs_keypoints = torch.where(self._part_route_mask, corrected, outputs_score_keypoints)
                    if outputs_score_keypoints.dim() == 5:
                        outputs_score_keypoints = outputs_score_keypoints[-1]
                    outputs_score_keypoints = self._format_keypoint_output(
                        outputs_score_keypoints,
                        outputs_score_keypoints.shape[0],
                        outputs_score_keypoints.shape[1],
                    )
                if outputs_keypoints.dim() == 5:
                    outputs_keypoints = outputs_keypoints[-1]
                outputs_keypoints = self._format_keypoint_output(
                    outputs_keypoints,
                    outputs_keypoints.shape[0],
                    outputs_keypoints.shape[1],
                )
                outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)
            if self.segmentation_head is not None:
                outputs_masks = self.segmentation_head(
                    srcs[0],
                    [
                        hs,
                    ],
                    tensors.shape[-2:],
                )[0]
        else:
            assert self.two_stage, "if not using decoder, two_stage must be True"
            assert self.transformer.enc_out_class_embed is not None
            outputs_class = self.transformer.enc_out_class_embed[0](hs_enc)
            outputs_coord = ref_enc
            if self.use_grouppose_keypoints and enc_kp_predictions is not None:
                outputs_keypoints = self._format_keypoint_output(
                    enc_kp_predictions,
                    enc_kp_predictions.shape[0],
                    enc_kp_predictions.shape[1],
                )
                outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)
            if self.segmentation_head is not None:
                outputs_masks = self.segmentation_head(
                    srcs[0],
                    [
                        hs_enc,
                    ],
                    tensors.shape[-2:],
                    skip_blocks=True,
                )[0]

        if outputs_masks is not None:
            return outputs_coord, outputs_class, outputs_masks
        if outputs_keypoints is not None and outputs_score_keypoints is not None:
            return outputs_coord, outputs_class, outputs_keypoints, outputs_score_keypoints
        if outputs_keypoints is not None:
            return outputs_coord, outputs_class, outputs_keypoints
        else:
            return outputs_coord, outputs_class

    @torch.jit.unused
    def _set_aux_loss(
        self,
        outputs_class: Tensor,
        outputs_coord: Tensor,
        outputs_masks: list[Tensor] | list[dict[str, Tensor]] | None,
        outputs_keypoints: Tensor | None = None,
    ) -> list[dict[str, Any]]:
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        names = ["pred_logits", "pred_boxes"]
        values: list[Any] = [outputs_class[:-1], outputs_coord[:-1]]
        if outputs_masks is not None:
            names.append("pred_masks")
            values.append(outputs_masks[:-1])
        if outputs_keypoints is not None:
            names.append("pred_keypoints")
            values.append(outputs_keypoints[:-1])
        return [{name: value for name, value in zip(names, layer_values)} for layer_values in zip(*values)]

    def _get_backbone_encoder_layers(self) -> nn.ModuleList | None:
        """Resolve the list of transformer blocks/layers from backbone[0].encoder.

        Supports multiple backbone architectures:
        - encoder.blocks (standard ViT)
        - encoder.trunk.blocks (aimv2)
        - encoder.encoder.encoder.layer (HuggingFace DinoV2)
        - encoder.encoder.model.layer (HuggingFace DINOv3 ViT)

        Returns:
            List of transformer layers, or None if not found.
        """
        enc = self.backbone[0].encoder
        if hasattr(enc, "blocks"):
            return cast(nn.ModuleList, enc.blocks)
        if hasattr(enc, "trunk") and hasattr(enc.trunk, "blocks"):
            return cast(nn.ModuleList, enc.trunk.blocks)
        if hasattr(enc, "encoder") and hasattr(enc.encoder, "encoder") and hasattr(enc.encoder.encoder, "layer"):
            return cast(nn.ModuleList, enc.encoder.encoder.layer)
        if hasattr(enc, "encoder") and hasattr(enc.encoder, "model") and hasattr(enc.encoder.model, "layer"):
            return cast(nn.ModuleList, enc.encoder.model.layer)  # DINOv3 ViT (transformers DINOv3ViTBackbone)
        return None

    def update_drop_path(self, drop_path_rate: float, vit_encoder_num_layers: int) -> None:
        """Update drop_path rates for backbone encoder layers with linear schedule.

        Applies a linear schedule where the first layer has drop_path_rate=0 and the last layer has
        drop_path_rate=drop_path_rate. Intermediate layers are interpolated linearly.

        Args:
            drop_path_rate: Maximum drop path rate (applied to last layer).
            vit_encoder_num_layers: Number of encoder layers to update.
        """
        layers = self._get_backbone_encoder_layers()
        if layers is None:
            return
        n = min(vit_encoder_num_layers, len(layers))
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, n)]
        for i in range(n):
            if hasattr(layers[i], "drop_path") and hasattr(layers[i].drop_path, "drop_prob"):
                layers[i].drop_path.drop_prob = dp_rates[i]  # type: ignore[union-attr]

    def update_dropout(self, drop_rate: float) -> None:
        for module in self.transformer.modules():
            if isinstance(module, nn.Dropout):
                module.p = drop_rate


def build_backbone_from_args(args: "BuilderArgs") -> Joiner:
    """Build the backbone (encoder, projectors and position encoding) a namespace describes.

    Args:
        args: Builder namespace (see :func:`build_model`).

    Returns:
        The backbone :class:`~rfdetr.models.backbone.Joiner`.
    """
    return build_backbone(
        encoder=args.encoder,
        vit_encoder_num_layers=args.vit_encoder_num_layers,
        pretrained_encoder=args.pretrained_encoder,
        window_block_indexes=args.window_block_indexes,
        drop_path=args.drop_path,
        out_channels=args.hidden_dim,
        out_feature_indexes=args.out_feature_indexes,
        projector_scale=args.projector_scale,
        use_cls_token=args.use_cls_token,
        hidden_dim=args.hidden_dim,
        position_embedding=args.position_embedding,
        freeze_encoder=args.freeze_encoder,
        layer_norm=args.layer_norm,
        target_shape=(
            args.shape
            if hasattr(args, "shape")
            else ((args.resolution, args.resolution) if hasattr(args, "resolution") else (640, 640))
        ),
        rms_norm=args.rms_norm,
        backbone_lora=args.backbone_lora,
        force_no_pretrain=args.force_no_pretrain,
        gradient_checkpointing=args.gradient_checkpointing,
        load_dinov2_weights=args.pretrain_weights is None,
        patch_size=args.patch_size,
        num_windows=args.num_windows,
        positional_encoding_size=args.positional_encoding_size,
        dual_projector=args.dual_projector,
        cross_attn_projector_scale=getattr(args, "cross_attn_projector_scale", None),
        load_encoder_weights=getattr(args, "load_encoder_weights", False),
    )


def build_model(args: "BuilderArgs") -> LWDETR | tuple[Any, None, None]:
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/detr/issues/108#issuecomment-650269223
    num_classes = args.num_classes + 1
    torch.device(args.device)

    backbone = build_backbone_from_args(args)
    if args.encoder_only:
        return backbone[0].encoder, None, None
    if args.backbone_only:
        return backbone, None, None

    args.num_feature_levels = len(args.projector_scale)  # type: ignore[attr-defined]
    if isinstance(getattr(backbone[0], "encoder", None), HGNetV2) and args.dual_projector:
        # Read directly, the keypoint attention samples the keypoint maps with the box maps' level geometry
        # (Transformer.forward): one keypoint map per projector level. Through the keypoint fine map, one is enough.
        kp_levels = list(getattr(args, "cross_attn_projector_scale", None) or args.projector_scale)
        if not getattr(args, "keypoint_fine_stride", 0) and kp_levels != list(args.projector_scale):
            raise ValueError(
                f"HGNetV2 with dual_projector and no keypoint_fine_stride needs the keypoint maps at the projector "
                f"levels {list(args.projector_scale)}, got {kp_levels}"
            )
    if getattr(args, "keypoint_fine_anyup_keys", "map") == "encoder":
        # AnyUp's keys from the encoder's last map: the backbone keeps it, the fine map gets its width.
        backbone[0].keep_last_encoder_map = True
        args.keypoint_fine_anyup_key_dim = int(backbone[0].encoder._out_feature_channels[-1])  # type: ignore[attr-defined]
    transformer = build_transformer(args)

    segmentation_head = (
        SegmentationHead(
            args.hidden_dim,
            args.dec_layers,
            downsample_ratio=args.mask_downsample_ratio,
        )
        if args.segmentation_head
        else None
    )

    model = LWDETR(
        backbone,
        transformer,
        segmentation_head,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
        group_detr=args.group_detr,
        two_stage=args.two_stage,
        lite_refpoint_refine=args.lite_refpoint_refine,
        bbox_reparam=args.bbox_reparam,
        # Detection-only builder args may omit keypoint-only fields; default to the non-keypoint path.
        use_grouppose_keypoints=getattr(args, "use_grouppose_keypoints", False),
        num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
        grouppose_keypoint_dim_downscale=getattr(args, "grouppose_keypoint_dim_downscale", 1),
        keypoint_part_branch=getattr(args, "keypoint_part_branch", None),
        keypoint_part_anchors=getattr(args, "keypoint_part_anchors", None),
        keypoint_part_regions=getattr(args, "keypoint_part_regions", None),
        keypoint_part_tokens=getattr(args, "keypoint_part_tokens", None),
        keypoint_part_token_tiles=getattr(args, "keypoint_part_token_tiles", 8),
        keypoint_part_token_zoom=getattr(args, "keypoint_part_token_zoom", 2),
        keypoint_part_token_tile=getattr(args, "keypoint_part_token_tile", 4),
        keypoint_part_token_centred=getattr(args, "keypoint_part_token_centred", False),
        keypoint_part_token_dam=getattr(args, "keypoint_part_token_dam", False),
        keypoint_part_token_regions=getattr(args, "keypoint_part_token_regions", None),
        keypoint_dn_number=getattr(args, "keypoint_dn_number", 0),
        keypoint_dn_label_noise_ratio=getattr(args, "keypoint_dn_label_noise_ratio", 0.5),
        keypoint_dn_box_noise_scale=getattr(args, "keypoint_dn_box_noise_scale", 0.4),
        keypoint_dn_sigmas=(
            scaled_oks_sigmas(getattr(args, "keypoint_oks_sigmas"), getattr(args, "keypoint_oks_sigma_scale", None))
            if getattr(args, "keypoint_dn_number", 0) > 0 and getattr(args, "keypoint_oks_sigmas", None)
            else None
        ),
        keypoint_part_anchor_units=getattr(args, "keypoint_part_anchor_units", False),
        keypoint_part_anchor_noise=getattr(args, "keypoint_part_anchor_noise", 0.4),
        keypoint_part_anchor_box_output=getattr(args, "keypoint_part_anchor_box_output", False),
        keypoint_part_fine_stride=getattr(args, "keypoint_part_fine_stride", 0),
        keypoint_fine_stride=getattr(args, "keypoint_fine_stride", 0),
        keypoint_part_branch_freeze=getattr(args, "keypoint_part_branch_freeze", True),
        keypoint_part_branch_tune_blocks=getattr(args, "keypoint_part_branch_tune_blocks", None),
    )
    return model


def build_criterion_and_postprocessors(args: "BuilderArgs") -> tuple[SetCriterion, PostProcess]:
    device = torch.device(args.device)
    matcher = build_matcher(args)
    weight_dict = {"loss_ce": args.cls_loss_coef, "loss_bbox": args.bbox_loss_coef}
    weight_dict["loss_giou"] = args.giou_loss_coef
    if args.segmentation_head:
        weight_dict["loss_mask_ce"] = args.mask_ce_loss_coef
        weight_dict["loss_mask_dice"] = args.mask_dice_loss_coef
    # Detection-only training args may omit keypoint loss knobs; read them only for keypoint mode.
    has_keypoints = getattr(args, "use_grouppose_keypoints", False)
    # GroupPose per-part OKS loss (rfdetr.models.part_oks); detrpose_v2 has its own OKS loss on the pose stream.
    part_oks_loss = (
        has_keypoints
        and getattr(args, "keypoint_decoder", "grouppose") != "detrpose_v2"
        and getattr(args, "keypoint_part_oks_loss_coef", 0.0) > 0
    )
    if has_keypoints:
        weight_dict["loss_keypoints_l1"] = getattr(args, "keypoint_l1_loss_coef", 0.0)
        weight_dict["loss_keypoints_findable"] = getattr(args, "keypoint_findable_loss_coef", 0.0)
        weight_dict["loss_keypoints_visible"] = getattr(args, "keypoint_visible_loss_coef", 0.0)
        weight_dict["loss_keypoints_nll"] = getattr(args, "keypoint_nll_loss_coef", 0.0)
        if part_oks_loss:
            weight_dict["loss_keypoints_oks"] = getattr(args, "keypoint_part_oks_loss_coef")
    if getattr(args, "keypoint_part_tokens", None):
        # Part scorer (rfdetr.models.part_tokens): its input is detached, so this loss trains the scorer alone and
        # its weight only scales that one layer's gradient.
        weight_dict["loss_part_score"] = 1.0
    pose_stream = has_keypoints and getattr(args, "keypoint_decoder", "grouppose") == "detrpose_v2"
    if pose_stream:
        # Original DETRPose weights: loss_vfl 2, loss_keypoints (L1) 10, loss_oks 4. L1 stays RF-DETR's part-weighted
        # keypoint loss (keypoint_l1_loss_coef); OKS and VFL are added on the pose stream.
        weight_dict["loss_pose_oks"] = getattr(args, "keypoint_oks_loss_coef", 4.0)
        weight_dict["loss_pose_vfl"] = getattr(args, "keypoint_vfl_loss_coef", 2.0)
    # Keypoint denoising (rfdetr.models.keypoint_dn): the class, box and keypoint losses of the denoising queries,
    # last layer and every auxiliary layer, at the matching losses' weights (DINO).
    dn_weight_dict: dict[str, float] = {}
    if getattr(args, "keypoint_dn_number", 0) > 0:
        dn_base = {
            k: v
            for k, v in weight_dict.items()
            if k.startswith(("loss_ce", "loss_bbox", "loss_giou", "loss_keypoints"))
        }
        dn_weight_dict.update({k + "_dn": v for k, v in dn_base.items()})
        if args.aux_loss:
            for i in range(args.dec_layers - 1):
                dn_weight_dict.update({k + f"_dn_{i}": v for k, v in dn_base.items()})
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
        if args.two_stage:
            aux_weight_dict.update({k + "_enc": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    weight_dict.update(dn_weight_dict)
    if pose_stream:
        # Pre head (layer 0) and CDN terms are added once, not per layer.
        weight_dict["loss_pose_oks_pre"] = weight_dict["loss_pose_oks"]
        weight_dict["loss_pose_vfl_pre"] = weight_dict["loss_pose_vfl"]
        weight_dict["loss_keypoints_l1_pre"] = weight_dict["loss_keypoints_l1"]
        weight_dict["loss_pose_dn_oks"] = weight_dict["loss_pose_oks"]
        weight_dict["loss_pose_dn_vfl"] = weight_dict["loss_pose_vfl"]
        weight_dict["loss_pose_dn_l1"] = weight_dict["loss_keypoints_l1"]

    losses = ["labels", "boxes", "cardinality"]
    if args.segmentation_head:
        losses.append("masks")
    if has_keypoints:
        losses.append("keypoints")
    if pose_stream:
        losses.append("pose")

    sum_group_losses = getattr(args, "sum_group_losses", False)
    # Part units (keypoint_part_anchor_units): the criterion needs the parts to recognise part-only instances.
    part_unit_groups = (
        (getattr(args, "keypoint_part_anchors", None) or getattr(args, "keypoint_part_regions", None))
        if getattr(args, "keypoint_part_anchor_units", False)
        else None
    )
    if args.segmentation_head:
        criterion = SetCriterion(
            args.num_classes + 1,
            matcher=matcher,
            weight_dict=weight_dict,
            focal_alpha=args.focal_alpha,
            losses=losses,
            group_detr=args.group_detr,
            sum_group_losses=sum_group_losses,
            use_varifocal_loss=args.use_varifocal_loss,
            use_position_supervised_loss=args.use_position_supervised_loss,
            ia_bce_loss=args.ia_bce_loss,
            mask_point_sample_ratio=args.mask_point_sample_ratio,
            num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
            keypoint_loss_weights=getattr(args, "keypoint_loss_weights", None),
            keypoint_oks_sigmas=getattr(args, "keypoint_oks_sigmas", None),
            keypoint_famo=getattr(args, "keypoint_famo", False),
            keypoint_famo_lr=getattr(args, "keypoint_famo_lr", 0.025),
            keypoint_famo_gamma=getattr(args, "keypoint_famo_gamma", 0.01),
            part_unit_groups=part_unit_groups,
            keypoint_part_oks_loss=part_oks_loss,
            keypoint_oks_sigma_scale=getattr(args, "keypoint_oks_sigma_scale", None),
            keypoint_score_oks=getattr(args, "keypoint_score_oks", False),
        )
    else:
        criterion = SetCriterion(
            args.num_classes + 1,
            matcher=matcher,
            weight_dict=weight_dict,
            focal_alpha=args.focal_alpha,
            losses=losses,
            group_detr=args.group_detr,
            sum_group_losses=sum_group_losses,
            use_varifocal_loss=args.use_varifocal_loss,
            use_position_supervised_loss=args.use_position_supervised_loss,
            ia_bce_loss=args.ia_bce_loss,
            num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
            keypoint_loss_weights=getattr(args, "keypoint_loss_weights", None),
            keypoint_oks_sigmas=getattr(args, "keypoint_oks_sigmas", None),
            keypoint_famo=getattr(args, "keypoint_famo", False),
            keypoint_famo_lr=getattr(args, "keypoint_famo_lr", 0.025),
            keypoint_famo_gamma=getattr(args, "keypoint_famo_gamma", 0.01),
            part_unit_groups=part_unit_groups,
            keypoint_part_oks_loss=part_oks_loss,
            keypoint_oks_sigma_scale=getattr(args, "keypoint_oks_sigma_scale", None),
            keypoint_score_oks=getattr(args, "keypoint_score_oks", False),
        )
    criterion.to(device)
    postprocess = PostProcess(
        num_select=args.num_select,
        num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
        # Older detection-only namespaces may omit keypoint postprocess knobs; keep the ModelConfig default.
        trace_alpha=getattr(args, "postprocess_trace_alpha", 0.2),
        # Older namespaces may omit this TrainConfig-only knob; default preserves full upsample.
        upsample_masks_to_image_size=not getattr(args, "eval_masks_head_resolution", False),
    )

    return criterion, postprocess


def build_model_from_config(
    model_config: "ModelConfig",
    train_config: "TrainConfig" | None = None,
    defaults: ModelDefaults = MODEL_DEFAULTS,
) -> LWDETR:
    """Build an LWDETR model directly from a ModelConfig.

    A config-native alternative to ``build_model(build_namespace(mc, tc))``. Constructs the namespace internally from
    ``model_config``, an optional ``train_config``, and ``defaults``, then delegates to :func:`build_model`.

    Note:
        The internal ``SimpleNamespace`` bridge is transitional — it will be eliminated once all builder functions
        accept config objects directly. Callers should not rely on the namespace shape or pass it externally.

    Args:
        model_config: Architecture configuration.
        train_config: Training hyperparameter configuration. If ``None``,
            a minimal dummy ``TrainConfig(dataset_dir=".", output_dir=".")`` is constructed, matching the previous
            default behavior.
        defaults: Hardcoded architectural constants. Defaults to ``MODEL_DEFAULTS``.

    Returns:
        Fully initialised LWDETR model.

    Raises:
        ValueError: If ``defaults`` request ``encoder_only`` or ``backbone_only``,
            which would make the return type differ from ``LWDETR``.
    """
    from rfdetr._namespace import _namespace_from_configs

    if defaults.encoder_only or defaults.backbone_only:
        raise ValueError(
            "build_model_from_config() requires defaults.encoder_only=False and defaults.backbone_only=False."
        )

    if train_config is None:
        from rfdetr.config import TrainConfig

        train_config = TrainConfig(dataset_dir=".", output_dir=".")

    ns = _namespace_from_configs(model_config, train_config, defaults)
    model = build_model(ns)
    assert isinstance(model, LWDETR), (
        "build_model() returned a non-LWDETR result even though encoder_only/backbone_only were False."
    )
    return model


def build_criterion_from_config(
    model_config: "ModelConfig",
    train_config: "TrainConfig",
    defaults: ModelDefaults = MODEL_DEFAULTS,
) -> tuple[SetCriterion, PostProcess]:
    """Build criterion and postprocessor directly from config objects.

    A config-native alternative to ``build_criterion_and_postprocessors(build_namespace(mc, tc))``.

    Args:
        model_config: Architecture configuration.
        train_config: Training hyperparameter configuration.
        defaults: Hardcoded architectural constants. Defaults to ``MODEL_DEFAULTS``.

    Returns:
        A 2-tuple of ``(SetCriterion, PostProcess)``.
    """
    from rfdetr._namespace import _namespace_from_configs

    ns = _namespace_from_configs(model_config, train_config, defaults)
    return build_criterion_and_postprocessors(ns)
