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
"""Transformer class."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from rfdetr.models._types import BuilderArgs
from rfdetr.models.heads.detrpose_v2 import DETRPoseV2Stream
from rfdetr.models.heads.keypoints import ConditionalQueryInitializer, KeypointGate
from rfdetr.models.math import MLP
from rfdetr.models.ops.modules import MSDeformAttn
from rfdetr.models.part_fine_map import PartFineMap, PartMemory
from rfdetr.utilities.compiler import is_compiling
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def _tracer_absent() -> bool:
    """Fallback for ``torch.compiler.is_exporting`` on torch versions that lack it.

    ``is_exporting`` was added in torch 2.7. Hoisting this fallback avoids allocating a fresh
    ``lambda`` in the hot decoder ``forward`` path.

    Returns:
        Always ``False``.
    """
    return False


def _safe_multinormalize(dim: int) -> int:
    """Clamp a MultiheadAttention head count to at least one."""
    return max(1, dim)


def _additive_attn_mask(mask: Tensor | None, dtype: torch.dtype) -> Tensor | None:
    """Return the float form of a boolean attention mask: ``-inf`` where blocked, ``0`` elsewhere.

    ``nn.MultiheadAttention`` builds this itself from a boolean mask with ``zeros_like(mask, dtype=...)``.
    coremltools (9.0, 9.1) drops that ``dtype`` keyword when it converts a ``torch.export`` program, so the mask
    stays boolean and ``scaled_dot_product_attention`` reads it with the opposite meaning. Passing the float mask
    keeps eager results identical and gives the converters nothing to reinterpret.

    Args:
        mask: Boolean mask, ``True`` where attention is blocked, or ``None``.
        dtype: Floating dtype of the attention inputs.

    Returns:
        The additive mask in *dtype*, or *mask* unchanged when it is ``None`` or already floating.

    Examples:
        >>> _additive_attn_mask(torch.tensor([[False, True]]), torch.float32)
        tensor([[0., -inf]])
        >>> _additive_attn_mask(None, torch.float32) is None
        True
    """
    if mask is None or mask.dtype != torch.bool:
        return mask
    return mask.to(dtype).masked_fill(mask, float("-inf"))


def gen_sineembed_for_position(pos_tensor: Tensor, dim: int = 128) -> Tensor:
    # n_query, bs, _ = pos_tensor.size()
    # sineembed_tensor = torch.zeros(n_query, bs, 256)
    scale = 2 * math.pi
    dim_t = torch.arange(dim, dtype=pos_tensor.dtype, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / dim)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError(f"Unknown pos_tensor shape(-1):{pos_tensor.size(-1)}")
    return pos


def part_anchor_boxes(keypoints_xy: Tensor, person_boxes: Tensor, groups: Sequence[Sequence[int]]) -> Tensor:
    """One reference box (cx, cy, w, h) per keypoint token: its part's box, or the person box.

    The box of a part (``[start, end)`` keypoint range, e.g. the face or one hand) is the tight box around that
    part's own keypoints; keypoints outside every part keep the person box. Detached: the boxes are anchors.

    Args:
        keypoints_xy: ``[..., K, 2]`` keypoints (image-normalised).
        person_boxes: ``[..., 4]`` person boxes (cx, cy, w, h).
        groups: the parts as ``[start, end)`` keypoint ranges.

    Returns:
        ``[..., K, 4]``.
    """
    # Built by concatenation along the keypoint axis (no in-place slice writes), so the export graph stays simple.
    num_keypoints = keypoints_xy.shape[-2]
    repeats = [1] * (person_boxes.dim() - 1)
    person = person_boxes.unsqueeze(-2)
    pieces = []
    position = 0
    for start, end in sorted((int(start), int(end)) for start, end in groups):
        if start > position:
            pieces.append(person.repeat(*repeats, start - position, 1))
        points = keypoints_xy[..., start:end, :]
        low, high = points.amin(dim=-2), points.amax(dim=-2)
        box = torch.cat([(low + high) / 2, (high - low).clamp(min=1e-4)], dim=-1).to(person_boxes.dtype)
        pieces.append(box.unsqueeze(-2).repeat(*repeats, end - start, 1))
        position = end
    if position < num_keypoints:
        pieces.append(person.repeat(*repeats, num_keypoints - position, 1))
    return torch.cat(pieces, dim=-2).detach()


def gen_encoder_output_proposals(
    memory: Tensor,
    memory_padding_mask: Tensor | None = None,
    spatial_shapes: Sequence[tuple[int, int]] | Tensor | None = None,
    unsigmoid: bool = True,
    one_size: bool = False,
) -> tuple[Tensor, Tensor]:
    r"""
    Input:
        - memory: bs, \sum{hw}, d_model
        - memory_padding_mask: bs, \sum{hw}
        - spatial_shapes: nlevel, 2
        - one_size: every level's proposals 0.05 wide (else 0.05 * 2**level)
    Output:
        - output_memory: bs, \sum{hw}, d_model
        - output_proposals: bs, \sum{hw}, 4
    """
    proposals = []
    _cur = 0
    batch_size, _, _ = memory.shape
    assert spatial_shapes is not None
    for lvl, (height, width) in enumerate(spatial_shapes):
        if memory_padding_mask is not None:
            # reshape(-1, ...) infers batch dynamically in ONNX instead of baking it in as constants.
            mask_flatten_ = memory_padding_mask[:, _cur : (_cur + height * width)].reshape(batch_size, height, width, 1)

            valid_height = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
            valid_width = torch.sum(~mask_flatten_[:, 0, :, 0], 1)
        else:
            # Avoid baking constants in ONNX.
            valid_height = torch.zeros_like(memory[:, 0, 0], dtype=torch.long) + height
            valid_width = torch.zeros_like(memory[:, 0, 0], dtype=torch.long) + width

        # arange(n) equals linspace(0, n - 1, n) bit for bit, but linspace's integer step count
        # specialises symbolic sizes under torch.compile(dynamic=True) and recompiles per resolution.
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, dtype=torch.float32, device=memory.device),
            torch.arange(width, dtype=torch.float32, device=memory.device),
            indexing="ij",
        )
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)  # height, width, 2

        # Keep symbolic batch in ONNX.
        scale = torch.cat([valid_width.unsqueeze(-1), valid_height.unsqueeze(-1)], 1).reshape(-1, 1, 1, 2)
        proposals_grid = (grid.unsqueeze(0) + 0.5) / scale.float()

        wh = torch.ones_like(proposals_grid) * (0.05 if one_size else 0.05 * (2.0**lvl))
        proposal = torch.cat((proposals_grid, wh), -1).reshape(batch_size, -1, 4)
        proposals.append(proposal)
        _cur += height * width

    output_proposals = torch.cat(proposals, 1)
    output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)

    if unsigmoid:
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        if memory_padding_mask is not None:
            output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float("inf"))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float("inf"))
    else:
        if memory_padding_mask is not None:
            output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float(0))

    output_memory = memory
    if memory_padding_mask is not None:
        output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
    output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))

    return output_memory.to(memory.dtype), output_proposals.to(memory.dtype)


def _stack_linear_params(modules: Sequence[nn.Linear]) -> tuple[Tensor, Tensor]:
    """Stack same-shaped ``nn.Linear`` modules' live parameters for a batched matmul.

    Reads ``.weight``/``.bias`` fresh on every call (never cached) so the stacked tensors always
    reflect the current, possibly just-updated, parameter values.

    Args:
        modules: Per-group ``nn.Linear`` layers sharing identical ``in_features``/``out_features``.

    Returns:
        Stacked ``(weight, bias)``, shaped ``(group, out_features, in_features)`` and
        ``(group, out_features)``.
    """
    return torch.stack([m.weight for m in modules]), torch.stack([m.bias for m in modules])


def _batched_group_linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Apply ``group`` independent affine transforms via one batched matmul.

    Mathematically equivalent to calling a separate ``nn.Linear`` per group. The batched GEMM may
    use a different floating-point accumulation order, so callers compare within dtype-appropriate
    tolerance rather than requiring bit equality.

    Args:
        x: Input of shape ``(group, ..., in_features)``.
        weight: Stacked per-group weights of shape ``(group, out_features, in_features)``.
        bias: Stacked per-group biases of shape ``(group, out_features)``.

    Returns:
        Output of shape ``(group, ..., out_features)``.
    """
    leading_shape = x.shape[1:-1]
    x_flat = x.reshape(x.shape[0], -1, x.shape[-1])
    out = torch.baddbmm(bias.unsqueeze(1), x_flat, weight.transpose(1, 2))
    return out.reshape(*x.shape[:1], *leading_shape, weight.shape[-2])


def _batched_group_layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    """Apply ``group`` independent ``nn.LayerNorm`` affines after one shared normalization pass.

    ``LayerNorm``'s mean/variance reduction is computed per position regardless of which group's
    affine follows it, so normalizing once (without affine) and then applying each group's own
    ``weight``/``bias`` is exactly what ``group`` separate ``nn.LayerNorm`` calls compute, just
    without ``group`` separate reduction kernels.

    Args:
        x: Input of shape ``(group, ..., channels)``.
        weight: Stacked per-group scale of shape ``(group, channels)``.
        bias: Stacked per-group shift of shape ``(group, channels)``.
        eps: Shared normalization epsilon; the eligibility guard requires equality across groups.

    Returns:
        Output of shape ``(group, ..., channels)``.
    """
    normalized = F.layer_norm(x, (x.shape[-1],), eps=eps)
    view_shape = (weight.shape[0], *([1] * (x.dim() - 2)), weight.shape[-1])
    return normalized * weight.view(view_shape) + bias.view(view_shape)


class Transformer(nn.Module):
    """Transformer with optional GroupPose keypoint decoder stream support."""

    def __init__(
        self,
        d_model: int = 512,
        sa_nhead: int = 8,
        ca_nhead: int = 8,
        num_queries: int = 300,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.0,
        activation: str = "relu",
        normalize_before: bool = False,
        return_intermediate_dec: bool = False,
        group_detr: int = 1,
        two_stage: bool = False,
        num_feature_levels: int = 4,
        dec_n_points: int = 4,
        lite_refpoint_refine: bool = False,
        decoder_norm_type: str = "LN",
        bbox_reparam: bool = False,
        use_grouppose_keypoints: bool = False,
        num_keypoints_per_class: list[int] | None = None,
        grouppose_keypoint_dim_downscale: int = 1,
        keypoint_cross_attn: bool = True,
        inter_instance_kp_attn: bool = False,
        keypoint_decoder: str = "grouppose",
        detrpose_across_topk: int = 100,
        num_registers: int = 0,
        dual_projector_kp_only: bool = False,
        detrpose_v2: dict[str, Any] | None = None,
        keypoint_part_branch: bool = False,
        keypoint_part_anchors: Sequence[Sequence[int]] | None = None,
        keypoint_part_anchor_units: bool = False,
        keypoint_part_fine_stride: int = 0,
        keypoint_fine_stride: int = 0,
        two_stage_one_proposal_size: bool = False,
        keypoint_fine_guided: bool = False,
        keypoint_fine_anyup: bool = False,
        keypoint_fine_anyup_frozen: bool = False,
        keypoint_fine_anyup_window: float | None = None,
        keypoint_fine_anyup_gated: bool = False,
        keypoint_part_regions: Sequence[Sequence[int]] | None = None,
        keypoint_fine_anyup_key_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.encoder = None
        self.enc_out_class_embed: nn.ModuleList | None = None
        self.enc_out_bbox_embed: nn.ModuleList | None = None
        self.enc_out_keypoint_embed: nn.ModuleList | None = None

        self.use_grouppose_keypoints = use_grouppose_keypoints
        self.dual_projector_kp_only = dual_projector_kp_only
        self.num_keypoints_per_class = num_keypoints_per_class or []
        self.num_registers = num_registers
        if keypoint_decoder not in ("grouppose", "detrpose", "detrpose_v2"):
            raise ValueError(
                f"keypoint_decoder must be 'grouppose', 'detrpose' or 'detrpose_v2', got {keypoint_decoder!r}"
            )
        if (
            keypoint_decoder in ("detrpose", "detrpose_v2")
            and use_grouppose_keypoints
            and not (two_stage and bbox_reparam)
        ):
            raise ValueError(f"keypoint_decoder={keypoint_decoder!r} requires two_stage=True and bbox_reparam=True")
        self.keypoint_decoder = keypoint_decoder
        # detrpose_v2: the box stream is plain RF-DETR (no keypoint block in its layers); poses come from the separate
        # original-DETRPose stream built below.
        self.pose_stream_enabled = use_grouppose_keypoints and keypoint_decoder == "detrpose_v2"
        instance_keypoints = use_grouppose_keypoints and not self.pose_stream_enabled
        # Part branch: a second copy of the GroupPose keypoint path (tokens, per-layer keypoint block) that reads the
        # same person queries and feature map but never writes back into them. Its tokens travel behind the original
        # ones on the keypoint axis: [B, N, K (original) + K (branch), C].
        if keypoint_part_branch and not (instance_keypoints and keypoint_decoder == "grouppose" and two_stage):
            raise ValueError("keypoint_part_branch needs keypoint_decoder='grouppose' with two_stage=True")
        self.keypoint_part_branch = keypoint_part_branch
        # Part anchors (needs the part branch): the branch runs after the original decoder, anchored at one box per
        # part (see ``TransformerDecoder._part_anchor_pass``).
        part_anchors = [(int(start), int(end)) for start, end in (keypoint_part_anchors or [])]
        if part_anchors and not (keypoint_part_branch and lite_refpoint_refine and bbox_reparam):
            raise ValueError(
                "keypoint_part_anchors needs keypoint_part_branch with lite_refpoint_refine=True and bbox_reparam=True"
            )
        self.keypoint_part_anchors = part_anchors
        # Part units (needs part anchors): the branch also runs on ground-truth part boxes in training, with a learned
        # "no person" query in place of the person query (see ``rfdetr.models.part_units``).
        if keypoint_part_anchor_units and not (part_anchors or keypoint_part_regions):
            raise ValueError("keypoint_part_anchor_units needs keypoint_part_anchors or keypoint_part_regions")
        if keypoint_part_anchor_units and inter_instance_kp_attn:
            raise ValueError("keypoint_part_anchor_units does not support inter_instance_kp_attn")
        self.keypoint_part_anchor_units = keypoint_part_anchor_units
        # Part regions (GroupPose keypoints, no part branch): from the second decoder layer on, the keypoint tokens of
        # each part read the feature map around the tight box of that part's keypoints from the layer before (see
        # ``TransformerDecoder._part_region_references``). No second decoder and no extra tokens.
        part_regions = [(int(start), int(end)) for start, end in (keypoint_part_regions or [])]
        if part_regions and not (
            instance_keypoints
            and keypoint_decoder == "grouppose"
            and keypoint_cross_attn
            and lite_refpoint_refine
            and bbox_reparam
        ):
            raise ValueError(
                "keypoint_part_regions needs keypoint_decoder='grouppose' with keypoint_cross_attn=True, "
                "lite_refpoint_refine=True and bbox_reparam=True"
            )
        if part_regions and keypoint_part_branch:
            raise ValueError("keypoint_part_regions cannot be combined with keypoint_part_branch")
        if part_regions and num_decoder_layers < 2:
            raise ValueError("keypoint_part_regions needs at least 2 decoder layers")
        self.keypoint_part_regions = part_regions

        decoder_layer = TransformerDecoderLayer(
            d_model,
            sa_nhead,
            ca_nhead,
            dim_feedforward,
            dropout,
            activation,
            normalize_before,
            group_detr=group_detr,
            num_feature_levels=num_feature_levels,
            dec_n_points=dec_n_points,
            skip_self_attn=False,
            enable_keypoint_processing=instance_keypoints,
            # Keypoint fine map: the keypoint tokens read that single map, whatever the decoder's levels (HGNetV2:
            # P3 / P4 / P5 for the person queries, the stride-4 fine map built from P3 for the keypoint tokens).
            kp_num_feature_levels=1 if keypoint_fine_stride else num_feature_levels,
            grouppose_keypoint_dim_downscale=grouppose_keypoint_dim_downscale,
            keypoint_cross_attn=keypoint_cross_attn,
            inter_instance_kp_attn=inter_instance_kp_attn,
            keypoint_decoder=keypoint_decoder,
            detrpose_across_topk=detrpose_across_topk,
            keypoint_part_branch=keypoint_part_branch,
            keypoint_part_anchor=bool(part_anchors),
        )
        assert decoder_norm_type in ["LN", "Identity"]
        norm_ctors: dict[str, Callable[[int], nn.Module]] = {
            "LN": lambda channels: nn.LayerNorm(channels),
            "Identity": lambda channels: nn.Identity(),
        }
        decoder_norm = norm_ctors[decoder_norm_type](d_model)

        self.decoder = TransformerDecoder(
            decoder_layer,
            num_decoder_layers,
            decoder_norm,
            return_intermediate=return_intermediate_dec,
            d_model=d_model,
            lite_refpoint_refine=lite_refpoint_refine,
            bbox_reparam=bbox_reparam,
            enable_keypoint_processing=instance_keypoints,
            num_keypoints_per_class=self.num_keypoints_per_class,
            grouppose_keypoint_dim_downscale=grouppose_keypoint_dim_downscale,
            keypoint_decoder=keypoint_decoder,
            keypoint_part_branch=keypoint_part_branch,
            keypoint_part_anchors=part_anchors,
            keypoint_part_regions=part_regions,
        )

        self.two_stage = two_stage
        if two_stage:
            self.enc_output = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(group_detr)])
            self.enc_output_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(group_detr)])

            if instance_keypoints and self.num_keypoints_per_class:
                total_keypoints = sum(self.num_keypoints_per_class)
                if total_keypoints > 0:
                    keypoint_dim = d_model // grouppose_keypoint_dim_downscale
                    self.keypoint_query_initializer = ConditionalQueryInitializer(
                        d_model, total_keypoints, out_dim=keypoint_dim
                    )
                    self.keypoint_query_initializer_enc = ConditionalQueryInitializer(
                        d_model, total_keypoints, out_dim=keypoint_dim
                    )
                    self.enc_out_keypoint_embed = nn.ModuleList(
                        [MLP(keypoint_dim, d_model, keypoint_dim, 2) for _ in range(group_detr)]
                    )
                    if keypoint_part_branch:
                        self.part_keypoint_query_initializer = ConditionalQueryInitializer(
                            d_model, total_keypoints, out_dim=keypoint_dim
                        )

        self._reset_parameters()
        # The xavier pass above also re-drew the part-box positional head's last layer; its start is zero.
        for head_name in ("part_anchor_pos_head", "part_region_pos_head"):
            pos_head = getattr(self.decoder, head_name, None)
            if pos_head is not None:
                nn.init.zeros_(cast(nn.Linear, pos_head.layers[-1]).weight)
                nn.init.zeros_(cast(nn.Linear, pos_head.layers[-1]).bias)

        # Built after ``_reset_parameters`` so the original DETRPose initialisation (zero-init heads, Gate, LQE,
        # deformable offsets) is not overwritten by the generic xavier pass.
        self.pose_stream: DETRPoseV2Stream | None = None
        v2 = dict(detrpose_v2 or {})
        # Unified decoder: every box query carries a pose, so the former top-M spawn options have no effect.
        for removed in ("spawn_topk", "spawn_topk_eval"):
            if removed in v2:
                v2.pop(removed)
                logger.warning("detrpose_v2.%s is ignored: every box query carries a pose (unified decoder)", removed)
        self.pose_class_index = int(v2.pop("class_index", 0))
        self.ddq = bool(v2.pop("ddq", False))
        self.ddq_dense_topk = int(v2.pop("ddq_dense_topk", 900))
        self.ddq_iou_threshold = float(v2.pop("ddq_iou_threshold", 0.8))
        self.ddq_mode = str(v2.pop("ddq_mode", "box"))
        if self.ddq_mode not in ("box", "pose"):
            raise ValueError(f"ddq_mode must be 'box' or 'pose', got {self.ddq_mode!r}")
        if self.pose_stream_enabled:
            keypoint_classes = [i for i, n in enumerate(self.num_keypoints_per_class) if n > 0]
            if len(keypoint_classes) != 1:
                raise ValueError(
                    "keypoint_decoder='detrpose_v2' supports exactly one keypoint class (person); "
                    f"num_keypoints_per_class={self.num_keypoints_per_class}"
                )
            if num_registers > 0:
                raise ValueError("keypoint_decoder='detrpose_v2' does not support decoder register tokens")
            self.pose_class_index = keypoint_classes[0]
            self.pose_stream = DETRPoseV2Stream(
                hidden_dim=d_model,
                num_body_points=self.num_keypoints_per_class[self.pose_class_index],
                num_queries=num_queries,
                **v2,
            )

        # Register tokens used by GroupPose path.
        if num_registers > 0:
            self.register_tokens = nn.Parameter(torch.empty(num_registers, d_model).normal_())
            self.register_ref_points = nn.Parameter(torch.zeros(num_registers, 4))

        self.num_queries = num_queries
        self.d_model = d_model
        self.dec_layers = num_decoder_layers
        self.group_detr = group_detr
        self.num_feature_levels = num_feature_levels
        self.bbox_reparam = bbox_reparam
        # Two-stage proposals of every level start 0.05 wide, the size a single-level checkpoint was trained with.
        self.two_stage_one_proposal_size = two_stage_one_proposal_size
        # Part units: the query a unit's tokens read in place of a person query. Its name starts with ``part_unit``:
        # trained with the part branch, and allowed to be absent from a checkpoint (``load_pretrain_weights``).
        self.part_unit_no_person: nn.Parameter | None = None
        # Block tuning (LWDETR ``keypoint_part_branch_tune_blocks``): True = the frozen decoder and the first stage
        # read the projectors' maps detached and only the part branch reads them with gradient, so the part branch's
        # loss is the only one that reaches the encoder. Values are unchanged.
        self.part_branch_isolate_grad = False
        if keypoint_part_anchor_units:
            self.part_unit_no_person = nn.Parameter(torch.empty(d_model).normal_(std=0.02))
        # Part fine map (needs part anchors): the part branch reads a stride-8 or stride-4 map built beside the
        # frozen backbone, in place of the frozen model's map (see ``rfdetr.models.part_fine_map``). Built after
        # ``_reset_parameters``, which would overwrite its start state. 0 = off.
        self.part_fine_map: PartFineMap | None = None
        if keypoint_part_fine_stride:
            if not part_anchors:
                raise ValueError("keypoint_part_fine_stride needs keypoint_part_anchors")
            if num_feature_levels != 1:
                raise ValueError("keypoint_part_fine_stride needs a single feature level (num_feature_levels=1)")
            self.part_fine_map = PartFineMap(d_model, int(keypoint_part_fine_stride))
        # Keypoint fine map (``keypoint_fine_stride``, 8 or 4; 0 = off): every keypoint token of the GroupPose keypoint
        # blocks reads this map in place of the projector's, and so does the part branch when there is one (people
        # and part units). Same module as the part fine map, here trained with the whole model; its name does not
        # start with ``part_``, so it is no part-branch weight.
        self.kp_fine_map: PartFineMap | None = None
        if keypoint_fine_stride:
            if not (use_grouppose_keypoints and keypoint_decoder == "grouppose" and keypoint_cross_attn):
                raise ValueError("keypoint_fine_stride needs the GroupPose keypoint decoder with keypoint_cross_attn")
            if keypoint_part_fine_stride:
                raise ValueError(
                    "keypoint_fine_stride cannot be combined with keypoint_part_fine_stride: with keypoint_fine_stride "
                    "the part branch reads the keypoint fine map"
                )
            if not lite_refpoint_refine:
                raise ValueError("keypoint_fine_stride needs lite_refpoint_refine=True")
            self.kp_fine_map = PartFineMap(
                d_model,
                int(keypoint_fine_stride),
                guided=bool(keypoint_fine_guided),
                anyup=bool(keypoint_fine_anyup),
                anyup_frozen=bool(keypoint_fine_anyup_frozen),
                anyup_window=keypoint_fine_anyup_window,
                anyup_gated=bool(keypoint_fine_anyup_gated),
                anyup_key_dim=keypoint_fine_anyup_key_dim,
            )

        self._export = False
        self._cuda_graph_spatial_shapes: dict[tuple[torch.device, tuple[tuple[int, int], ...]], Tensor] | None = None
        # Keypoint denoising: the decoder's outputs on the denoising queries of the latest forward (pop_dn_outputs).
        self._dn_outputs: tuple[Tensor, Tensor, Tensor, Tensor | None] | None = None

    def export(self) -> None:
        self._export = True

    def enable_cuda_graph_capture(self) -> None:
        """Cache immutable spatial-shape tensors before their captured reuse.

        The cache is opt-in so eager, compile, and export tensor construction remain unchanged. Device is part of the
        key to keep a later model move safe. ``RFDETRModelModule._configure_cuda_graph_runner`` only builds the eager
        graph runner that calls this when the module was not compiled, so the cached branch in ``forward`` and its
        ``is_compiling()`` branch are mutually exclusive.
        """
        self._cuda_graph_spatial_shapes = {}

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()

    def _selection_topk(self) -> int:
        """Return how many two-stage tokens each group selects (dense when DDQ distinct selection is on).

        Returns:
            ``ddq_dense_topk`` (at least ``num_queries``) with DDQ, else ``num_queries``.
        """
        return max(self.num_queries, self.ddq_dense_topk) if self.ddq else self.num_queries

    def _ddq_subselect(
        self, refpoint_embed_ts: Tensor, memory_ts: Tensor, boxes_ts: Tensor, cls_ts: Tensor, group_count: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """DDQ-style distinct query selection: dense top-k, class-agnostic NMS, keep ``num_queries`` per group.

        Uses matrix "Fast NMS" (YOLACT): a token is suppressed when any higher-scored token of its group overlaps it
        by more than ``ddq_iou_threshold`` -- box IoU (``ddq_mode='box'``, DDQ DETR) or OKS between the pose stream's
        initial body poses (``ddq_mode='pose'``). Kept tokens come first in score order, then the suppressed ones,
        so every group still yields ``num_queries`` queries.

        Args:
            refpoint_embed_ts: Selected references ``[B, G * dense, 4]`` (score-sorted per group).
            memory_ts: Selected tokens ``[B, G * dense, C]``.
            boxes_ts: Undetached two-stage boxes ``[B, G * dense, 4]`` (cxcywh).
            cls_ts: Two-stage class logits ``[B, G * dense, n_cls]``.
            group_count: Groups ``G`` in this forward.

        Returns:
            The four inputs reduced to ``[B, G * num_queries, ...]``.
        """
        bs, total, _ = memory_ts.shape
        dense = total // group_count
        keep_n = min(self.num_queries, dense)
        scores = cls_ts.detach().max(-1)[0].view(bs * group_count, dense)
        with torch.no_grad():
            if self.ddq_mode == "pose" and self.pose_stream is not None:
                anchors = boxes_ts.detach().view(bs * group_count, dense, 4)[..., :2].clamp(0, 1)
                poses = self.pose_stream.initial_poses(memory_ts.detach().view(bs * group_count, dense, -1), anchors)
                num_body = min(17, poses.shape[2])
                sigmas = self.pose_stream.oks_sigmas[:num_body]
                box_wh = boxes_ts.detach().view(bs * group_count, dense, 4)[..., 2:]
                area = (box_wh[..., 0] * box_wh[..., 1] * 0.53).clamp(min=1e-6)
                overlaps = []
                for i in range(bs * group_count):  # [dense, dense, 17] per group keeps memory bounded
                    body = poses[i, :, :num_body]
                    d2 = (body[:, None] - body[None]).pow(2).sum(-1)
                    scale = (area[i][:, None] + area[i][None]) / 2
                    oks = torch.exp(-d2 / (2 * scale[..., None] * (2 * sigmas) ** 2)).mean(-1)
                    overlaps.append(oks)
                overlap = torch.stack(overlaps)
            else:
                boxes = boxes_ts.detach().view(bs * group_count, dense, 4)
                xyxy = torch.cat([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], dim=-1)
                lt = torch.maximum(xyxy[:, :, None, :2], xyxy[:, None, :, :2])
                rb = torch.minimum(xyxy[:, :, None, 2:], xyxy[:, None, :, 2:])
                inter = (rb - lt).clamp(min=0).prod(-1)
                area = (xyxy[..., 2:] - xyxy[..., :2]).clamp(min=0).prod(-1)
                overlap = inter / (area[:, :, None] + area[:, None, :] - inter).clamp(min=1e-9)
            order = scores.argsort(dim=1, descending=True)
            overlap = overlap.gather(1, order[..., None].expand(-1, -1, dense)).gather(
                2, order[:, None, :].expand(-1, dense, -1)
            )
            suppressed = overlap.triu(diagonal=1).amax(dim=1) > self.ddq_iou_threshold  # by a higher-scored token
            rank = torch.arange(dense, device=scores.device).expand_as(order)
            priority = rank + suppressed.long() * dense
            chosen = order.gather(1, priority.argsort(dim=1)[:, :keep_n])  # [B * G, keep_n] local indices
        offsets = (torch.arange(group_count, device=chosen.device) * dense).repeat(bs)[:, None]
        index = (chosen + offsets).view(bs, group_count * keep_n)

        def take(t: Tensor) -> Tensor:
            return t.gather(1, index[..., None].expand(-1, -1, t.shape[-1]))

        return take(refpoint_embed_ts), take(memory_ts), take(boxes_ts), take(cls_ts)

    def _begin_pose_stream(
        self, memory_ts: Tensor, boxes_ts: Tensor, levels: list[Tensor], group_count: int
    ) -> dict[str, Any]:
        """Build the pose tokens of every box query (unified decoder) and start the pose decode.

        Args:
            memory_ts: Two-stage selected tokens ``[B, G * nq, C]`` (group-major); one per box query.
            boxes_ts: Two-stage boxes ``[B, G * nq, 4]`` (cxcywh); their centres are the pose anchors.
            levels: Pose-stream feature maps (projector #2 levels).
            group_count: Groups ``G`` in this forward.

        Returns:
            Pose decode state (see :meth:`DETRPoseV2Stream.begin`).
        """
        assert self.pose_stream is not None
        bs, total, dim = memory_ts.shape
        nq = total // group_count
        query_memory = memory_ts.view(bs, group_count, nq, dim).flatten(0, 1)
        query_anchor = boxes_ts.detach().view(bs, group_count, nq, 4)[..., :2].clamp(0, 1).flatten(0, 1)
        return self.pose_stream.begin(levels, query_memory, query_anchor, groups=group_count)

    def _pose_step(self, state: dict[str, Any], layer_id: int, output: Tensor) -> Tensor:
        """Pose layer ``layer_id`` on the box decoder's tokens ``[B, G * nq, C]``; returns the updated tokens."""
        assert self.pose_stream is not None
        bs, total, dim = output.shape
        groups = state["groups"]
        box_tgt = output.reshape(bs * groups, total // groups, dim)  # batch-major groups, as the pose tokens
        return self.pose_stream.step(state, layer_id, box_tgt).reshape(bs, total, dim)

    def _spatial_shapes(self, srcs: Sequence[Tensor], spatial_shapes_hw: list[tuple[int, int]]) -> Tensor:
        """Per-level ``(H, W)`` of ``srcs`` as a ``[L, 2]`` long tensor, in the form the execution mode needs.

        See the comment at the call in ``forward`` for why each mode has its own form.
        """
        if self._cuda_graph_spatial_shapes is not None:
            spatial_key = (srcs[0].device, tuple(spatial_shapes_hw))
            spatial_shapes = self._cuda_graph_spatial_shapes.get(spatial_key)
            if spatial_shapes is None:
                spatial_shapes = torch.as_tensor(spatial_shapes_hw, device=srcs[0].device, dtype=torch.long)
                self._cuda_graph_spatial_shapes[spatial_key] = spatial_shapes
            return spatial_shapes
        # Export must precede compile: non-strict export sets both flags; compile alone does not set is_exporting().
        if getattr(torch.compiler, "is_exporting", _tracer_absent)():
            return torch.as_tensor(spatial_shapes_hw, device=srcs[0].device, dtype=torch.long)
        if is_compiling():
            return torch.stack(
                [
                    torch.stack([torch.scalar_tensor(size, dtype=torch.long, device=srcs[0].device) for size in hw])
                    for hw in spatial_shapes_hw
                ]
            )
        return torch.stack([torch._shape_as_tensor(src)[2:4] for src in srcs]).to(
            device=srcs[0].device, dtype=torch.long
        )

    def _fine_memory(
        self,
        fine_map: PartFineMap | None,
        srcs: Sequence[Tensor],
        cross_attn_srcs: Sequence[Tensor] | None,
        part_image: Tensor | None,
        part_image_mask: Tensor | None,
        padded: bool,
        extra: Tensor | None = None,
        keys: Tensor | None = None,
    ) -> PartMemory | None:
        """What is read in place of the projector's map with ``fine_map``; ``None`` without a fine map.

        ``fine_map`` is the part fine map (read by the part branch) or the keypoint fine map (read by every keypoint
        token). The semantic input is the map the keypoint blocks read: the second projector's when there is one,
        else the decoder's. ``padded`` says whether the batch has padding masks (False in export).
        """
        if fine_map is None:
            return None
        if part_image is None:
            raise ValueError("fine map: the transformer needs the input images (part_image)")
        semantic = cross_attn_srcs[0] if cross_attn_srcs is not None else srcs[0]
        fine = fine_map(part_image, getattr(semantic, "tensors", semantic), keys)
        _, _, height, width = fine.shape
        if extra is not None:
            # Part tokens (LWDETR ``keypoint_part_tokens``): features of whole tiles from the top left corner, so at
            # most the fine map's size; zero outside the kept tiles.
            fine = fine + F.pad(extra.to(fine.dtype), (0, width - extra.shape[-1], 0, height - extra.shape[-2]))
        spatial_shapes_hw = [(height, width)]
        spatial_shapes = self._spatial_shapes([fine], spatial_shapes_hw)
        key_padding_mask: Tensor | None = None
        valid_ratios: Tensor | None = None
        if padded:
            if part_image_mask is None:
                raise ValueError("fine map: padded batches need the images' mask (part_image_mask)")
            # The backbone's rule for a feature map's mask: nearest resize of the image mask.
            mask = F.interpolate(part_image_mask[None].float(), size=(height, width)).to(torch.bool)[0]
            key_padding_mask = mask.flatten(1)
            valid_ratios = self.get_valid_ratio(mask)[:, None].to(fine.dtype)
        return PartMemory(
            memory=fine.flatten(2).transpose(1, 2).contiguous(),
            spatial_shapes=spatial_shapes,
            spatial_shapes_hw=spatial_shapes_hw,
            level_start_index=spatial_shapes.new_zeros((1,)),
            key_padding_mask=key_padding_mask,
            valid_ratios=valid_ratios,
        )

    def _denoising_pass(
        self,
        keypoint_dn: tuple[Tensor, Tensor, Tensor, Tensor],
        memory: Tensor,
        mask_flatten: Tensor | None,
        pos: Tensor,
        level_start_index: Tensor,
        spatial_shapes: Tensor,
        spatial_shapes_hw: list[tuple[int, int]],
        valid_ratios: Tensor | None,
        kp_cross_attn_memory: Tensor | None,
        part_memory: PartMemory | None,
        kp_memory: PartMemory | None,
        part_grad_memory: tuple[Tensor, Tensor | None] | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Run the decoder on the keypoint denoising queries: one sequence, groups kept apart by ``attn_mask``.

        The layers' Group DETR split is off for this pass (the denoising queries are no query groups); the matching
        queries are decoded in their own pass, so they never see these.

        Returns:
            ``(hs [L, B, P, C], references [L, B, P, 4], keypoint_hs [L, B, P, K, C], region frames or None)``.
        """
        tgt, boxes, keypoints, attn_mask = keypoint_dn
        layers = list(self.decoder.layers)
        groups = [layer.group_detr for layer in layers]
        for layer in layers:
            layer.group_detr = 1
        try:
            outputs = self.decoder(
                tgt,
                memory,
                tgt_mask=attn_mask,
                memory_key_padding_mask=mask_flatten,
                pos=pos,
                refpoints_unsigmoid=boxes.to(tgt.dtype),
                level_start_index=level_start_index,
                spatial_shapes=spatial_shapes,
                spatial_shapes_hw=spatial_shapes_hw,
                valid_ratios=valid_ratios,
                tgt_keypoints=self.keypoint_query_initializer(tgt),
                init_kp_ref_xy=keypoints.to(tgt.dtype),
                kp_cross_attn_memory=kp_cross_attn_memory,
                part_memory=part_memory,
                kp_memory=kp_memory,
                part_grad_memory=part_grad_memory,
            )
        finally:
            for layer, group in zip(layers, groups):
                layer.group_detr = group
        frames = outputs[3] if self.keypoint_part_regions else None
        return outputs[0], outputs[1], outputs[2], frames

    def pop_dn_outputs(self) -> tuple[Tensor, Tensor, Tensor, Tensor | None] | None:
        """The denoising pass of the latest forward (``None`` without one), cleared so it is read once."""
        outputs, self._dn_outputs = self._dn_outputs, None
        return outputs

    def get_valid_ratio(self, mask: Tensor) -> Tensor:
        _, height, width = mask.shape
        valid_height = torch.sum(~mask[:, :, 0], 1)
        valid_width = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_height.float() / height
        valid_ratio_w = valid_width.float() / width
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def _two_stage_batching_eligible(self) -> bool:
        """Return whether the per-group modules can safely share stacked operations.

        :meth:`_two_stage_group_selection` stacks each group's own ``.weight``/``.bias`` directly instead
        of calling the module generically, so it only gives correct results for the exact
        ``nn.Linear``/``nn.LayerNorm``/:class:`~rfdetr.models.math.MLP` types ``LWDETR.__init__`` always
        deepcopies per group, each with its affine parameters present. Exact ``type(...) is ...`` checks
        (not ``isinstance``) are required: a subclass of one of these types would otherwise pass an
        ``isinstance`` check while its own overridden ``forward`` is silently bypassed, since the batched
        path never calls the module -- it only reads ``.weight``/``.bias``. The ``is not None`` checks
        reject a ``bias=False`` ``nn.Linear`` or an ``elementwise_affine=False`` ``nn.LayerNorm``, which
        would otherwise reach ``torch.stack`` over a ``None`` and crash instead of falling back. Modules
        must also agree on parameter shapes, dtypes, devices, LayerNorm epsilon, and MLP depth because one
        stacked operation cannot preserve heterogeneous group contracts. Hooks, instance-level ``forward``
        overrides, and individually compiled children also require the generic call path. A test double, a
        future custom head, or any of these edge configurations all fall back to the per-group loop in
        :meth:`forward`, preserving each module's normal call semantics.
        """
        assert self.enc_out_class_embed is not None
        assert self.enc_out_bbox_embed is not None
        enc_output = cast(Sequence[nn.Linear], self.enc_output)
        enc_output_norm = cast(Sequence[nn.LayerNorm], self.enc_output_norm)
        class_embeds = cast(Sequence[nn.Linear], self.enc_out_class_embed)
        bbox_mlps = cast(Sequence[MLP], self.enc_out_bbox_embed)
        module_groups = (enc_output, enc_output_norm, class_embeds, bbox_mlps)
        if any(len(modules) != self.group_detr for modules in module_groups):
            return False
        if not (
            all(type(m) is nn.Linear and m.bias is not None for m in enc_output)
            and all(type(m) is nn.LayerNorm and m.weight is not None and m.bias is not None for m in enc_output_norm)
            and all(type(m) is nn.Linear and m.bias is not None for m in class_embeds)
            and all(
                type(m) is MLP and all(type(layer) is nn.Linear and layer.bias is not None for layer in m.layers)
                for m in bbox_mlps
            )
        ):
            return False

        bbox_layers = [layer for mlp in bbox_mlps for layer in mlp.layers]
        call_modules = [*enc_output, *enc_output_norm, *class_embeds, *bbox_mlps, *bbox_layers]
        hook_names = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
        if any(getattr(nn.modules.module, f"_global{name}", {}) for name in hook_names):
            return False
        if any(
            "forward" in module.__dict__
            or getattr(module, "_compiled_call_impl", None) is not None
            or any(getattr(module, name, {}) for name in hook_names)
            for module in call_modules
        ):
            return False

        for modules in (enc_output, class_embeds):
            first_weight = modules[0].weight
            first_bias = cast(Tensor, modules[0].bias)
            if any(
                (m.weight.shape, m.weight.dtype, m.weight.device)
                != (first_weight.shape, first_weight.dtype, first_weight.device)
                or (cast(Tensor, m.bias).shape, cast(Tensor, m.bias).dtype, cast(Tensor, m.bias).device)
                != (first_bias.shape, first_bias.dtype, first_bias.device)
                for m in modules[1:]
            ):
                return False

        first_norm = enc_output_norm[0]
        if first_norm.normalized_shape != (self.d_model,) or any(
            m.normalized_shape != first_norm.normalized_shape
            or m.eps != first_norm.eps
            or cast(Tensor, m.weight).dtype != cast(Tensor, first_norm.weight).dtype
            or cast(Tensor, m.weight).device != cast(Tensor, first_norm.weight).device
            or cast(Tensor, m.bias).dtype != cast(Tensor, first_norm.bias).dtype
            or cast(Tensor, m.bias).device != cast(Tensor, first_norm.bias).device
            for m in enc_output_norm[1:]
        ):
            return False

        num_layers = bbox_mlps[0].num_layers
        if any(m.num_layers != num_layers or len(m.layers) != num_layers for m in bbox_mlps):
            return False
        for layer_idx in range(num_layers):
            first_layer = cast(nn.Linear, bbox_mlps[0].layers[layer_idx])
            first_weight = first_layer.weight
            first_bias = cast(Tensor, first_layer.bias)
            if any(
                (
                    cast(nn.Linear, m.layers[layer_idx]).weight.shape,
                    cast(nn.Linear, m.layers[layer_idx]).weight.dtype,
                    cast(nn.Linear, m.layers[layer_idx]).weight.device,
                )
                != (first_weight.shape, first_weight.dtype, first_weight.device)
                or (
                    cast(Tensor, cast(nn.Linear, m.layers[layer_idx]).bias).shape,
                    cast(Tensor, cast(nn.Linear, m.layers[layer_idx]).bias).dtype,
                    cast(Tensor, cast(nn.Linear, m.layers[layer_idx]).bias).device,
                )
                != (first_bias.shape, first_bias.dtype, first_bias.device)
                for m in bbox_mlps[1:]
            ):
                return False
        return True

    def _two_stage_group_selection(
        self, output_memory: Tensor, output_proposals: Tensor, group_detr: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run every ``group_detr`` group's two-stage top-k proposal selection in one batched pass.

        Replaces a Python loop that calls each group's own ``enc_output``/``enc_output_norm``/
        ``enc_out_class_embed``/``enc_out_bbox_embed`` on the SAME ``output_memory`` -- the loop issues
        one kernel per op per group, and on a host-dispatch-bound GPU that launch count dominates the
        block's wall time far more than its (small) GEMMs do. Stacking the ``group_detr`` copies of
        each op's weights and running one batched matmul keeps every group's own weights and drops the
        per-group launch count to a constant.

        Only called for ``group_detr > 1``, which the caller (:meth:`forward`) only reaches while
        training -- the ``assert self.training`` below enforces that mechanically. Eval/export always
        pass ``group_detr=1`` and use the original single-group code path, so this method never touches
        ONNX/TorchScript tracing (#1155) or ``torch.compile`` export graphs recorded in eval mode.

        The batched GEMMs can use a different accumulation order than separate calls. The paths match
        within float32 tolerance at real model scale, but under bf16/fp16 a near-tied class score can
        cross the discrete ``topk`` boundary. Tests therefore cover float32 output/gradient parity and
        finite mixed-precision gradients, while the accompanying benchmark checks short-run training
        quality through the public API.

        Args:
            output_memory: Encoder memory of shape ``(bs, S, d_model)``, shared by every group.
            output_proposals: Encoder anchor proposals of shape ``(bs, S, 4)``, shared by every group.
            group_detr: Number of independent groups (``self.group_detr`` while training, and always
                greater than 1 for every call site).

        Returns:
            ``(refpoint_embed_ts, memory_ts, boxes_ts, cls_ts)``, matching the per-group loop's own
            ``torch.cat(parts, dim=1)`` outputs and query order (group 0's queries first, then group
            1's, ...). ``cls_ts`` is ``enc_out_class_embed``'s output at the same selected positions,
            gathered from the ranking pass rather than recomputed by the caller.
        """
        # Training-only by contract, and the contract is load-bearing: the eval/export loop in forward
        # gathers the pre-norm rows so an fp16 CoreML program keeps its Neural Engine placement, while
        # this path norms the full length and gathers post-norm. An eval or exported graph routed here
        # would still produce correct numbers, so nothing would fail -- the model would just silently
        # lose the ANE and fall back to CPU. Assert instead of trusting the caller's guard.
        assert self.training
        assert self.enc_out_class_embed is not None
        assert self.enc_out_bbox_embed is not None
        bs = output_memory.shape[0]
        class_embeds = cast(Sequence[nn.Linear], self.enc_out_class_embed)
        bbox_mlps = cast(Sequence[MLP], self.enc_out_bbox_embed)
        topk = min(self._selection_topk(), output_memory.shape[-2])

        enc_output_weight, enc_output_bias = _stack_linear_params(cast(Sequence[nn.Linear], self.enc_output))
        norm_weight = torch.stack([cast(nn.LayerNorm, m).weight for m in self.enc_output_norm])
        norm_bias = torch.stack([cast(nn.LayerNorm, m).bias for m in self.enc_output_norm])
        norm_eps = cast(nn.LayerNorm, self.enc_output_norm[0]).eps

        memory_expanded = output_memory.unsqueeze(0).expand(group_detr, -1, -1, -1)
        output_memory_all = _batched_group_linear(memory_expanded, enc_output_weight, enc_output_bias)
        output_memory_all = _batched_group_layer_norm(output_memory_all, norm_weight, norm_bias, norm_eps)

        class_weight, class_bias = _stack_linear_params(class_embeds)
        class_logits_all = _batched_group_linear(output_memory_all, class_weight, class_bias)
        # (group, bs, S) -> (group, bs, nq); torch.topk batches over every leading dim natively.
        topk_proposals_all = torch.topk(class_logits_all.max(-1)[0], topk, dim=-1)[1]

        # enc_out_class_embed is a plain per-position Linear, so gathering its already-computed
        # output at the same indices used below is exactly what re-running it on the gathered
        # hidden state would produce (Linear(x)[idx] == Linear(x[idx])) -- reuse instead of the
        # caller re-running enc_out_class_embed a second time on the gathered subset.
        cls_logits_selected = torch.gather(
            class_logits_all, 2, topk_proposals_all.unsqueeze(-1).expand(-1, -1, -1, class_logits_all.shape[-1])
        )

        tgt_undetach_all = torch.gather(
            output_memory_all, 2, topk_proposals_all.unsqueeze(-1).expand(-1, -1, -1, self.d_model)
        )
        proposals_expanded = output_proposals.unsqueeze(0).expand(group_detr, -1, -1, -1)
        # See the loop's own comment: gather before the pointwise box MLP, not after.
        output_proposals_all = torch.gather(
            proposals_expanded, 2, topk_proposals_all.unsqueeze(-1).expand(-1, -1, -1, 4)
        )

        hidden = tgt_undetach_all
        num_layers = bbox_mlps[0].num_layers
        for layer_idx in range(num_layers):
            layer_weight, layer_bias = _stack_linear_params(
                cast(Sequence[nn.Linear], [mlp.layers[layer_idx] for mlp in bbox_mlps])
            )
            hidden = _batched_group_linear(hidden, layer_weight, layer_bias)
            if layer_idx < num_layers - 1:
                hidden = F.relu(hidden)
        enc_outputs_coord_delta_all = hidden

        if self.bbox_reparam:
            coord_cxcy_all = (
                enc_outputs_coord_delta_all[..., :2] * output_proposals_all[..., 2:] + output_proposals_all[..., :2]
            )
            coord_wh_all = enc_outputs_coord_delta_all[..., 2:].exp() * output_proposals_all[..., 2:]
            refpoint_embed_all_undetach = torch.concat([coord_cxcy_all, coord_wh_all], dim=-1)
        else:
            refpoint_embed_all_undetach = enc_outputs_coord_delta_all + output_proposals_all
        refpoint_embed_all = refpoint_embed_all_undetach.detach()

        def _merge_groups(t: Tensor) -> Tensor:
            """Flatten the leading group dimension into the query dimension, group 0 first.

            Args:
                t: Tensor of shape ``(group, bs, nq, C)``.

            Returns:
                Tensor of shape ``(bs, group * nq, C)``, matching the per-group loop's own
                ``torch.cat(parts, dim=1)`` order (group 0's queries first, then group 1's, ...).
            """
            return t.permute(1, 0, 2, 3).reshape(bs, group_detr * topk, t.shape[-1])

        return (
            _merge_groups(refpoint_embed_all),
            _merge_groups(tgt_undetach_all),
            _merge_groups(refpoint_embed_all_undetach),
            _merge_groups(cls_logits_selected),
        )

    def forward(
        self,
        srcs: list[Tensor],
        masks: list[Tensor] | None,
        pos_embeds: list[Tensor],
        refpoint_embed: Tensor,
        query_feat: Tensor,
        cross_attn_srcs: Sequence[Tensor] | None = None,
        targets: list[dict[str, Tensor]] | None = None,
        image_size: tuple[int, int] | None = None,
        part_unit_boxes: Sequence[Tensor | None] | None = None,
        part_image: Tensor | None = None,
        part_image_mask: Tensor | None = None,
        kp_fine_extra: Tensor | None = None,
        kp_fine_keys: Tensor | None = None,
        keypoint_dn: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Any, ...]:
        """Flatten the multi-scale features, run the two-stage query selection, then the decoder.

        Args:
            srcs: Per-level feature maps, each ``(bs, d_model, h, w)``.
            masks: Per-level padding masks, each ``(bs, h, w)``, or ``None`` for unpadded input.
            pos_embeds: Per-level positional embeddings matching ``srcs``.
            refpoint_embed: Learned reference points, ``(num_queries * group_detr, 4)``.
            query_feat: Learned query features, ``(num_queries * group_detr, d_model)``.
            cross_attn_srcs: Optional separate feature maps for decoder cross-attention.
            targets: Training targets; ``detrpose_v2`` uses them for pose denoising (CDN).
            image_size: Input ``(H, W)`` in pixels (``detrpose_v2`` CDN noise scale).
            part_unit_boxes: Part units (training, ``keypoint_part_anchor_units``): per part, ``[B, M, 4]`` boxes or
                ``None`` (see ``rfdetr.models.part_units.PartUnits.boxes``).
            part_image: Fine map (``keypoint_part_fine_stride`` or ``keypoint_fine_stride``): the input images
                ``(bs, 3, H, W)``.
            part_image_mask: Fine map: the images' padding mask ``(bs, H, W)``; ``None`` when ``masks`` is.
            kp_fine_extra: Part tokens: ``(bs, C, h, w)`` features added to the keypoint fine map, or ``None``.
            kp_fine_keys: Keypoint fine map with AnyUp keys from the encoder (``keypoint_fine_anyup_key_dim``): the
                encoder's last map ``(bs, C_enc, h, w)``; ``None`` otherwise.
            keypoint_dn: Keypoint denoising (training, ``rfdetr.models.keypoint_dn``): ``(tgt [B, P, C], boxes
                [B, P, 4], keypoints [B, P, K, 2], attn_mask [P, P])``. Run by the decoder in a pass of their own after
                the matching queries; the result is kept for one :meth:`pop_dn_outputs`.

        Returns:
            ``(hs, references, memory_ts, boxes_ts)``, followed by ``(keypoint_hs, enc_kp_predictions,
            keypoint_memory_ts)`` when grouped-pose keypoints are enabled, and always ending with ``cls_ts``.
            With ``keypoint_part_anchor_units`` the entry before ``cls_ts`` is the part units' tokens: per part,
            ``[L, B, M, K_part, C]`` or ``None``; ``None`` instead of the list when no boxes were given.
            The two-stage entries are ``None`` when ``two_stage`` is off; ``hs``/``references`` are ``None``
            without a decoder.
        """
        src_flatten = []
        mask_flatten_parts: list[Tensor] | None = [] if masks is not None else None
        lvl_pos_embed_flatten_parts = []
        spatial_shapes_hw: list[tuple[int, int]] = []
        for lvl, (src, pos_embed) in enumerate(zip(srcs, pos_embeds)):
            _, c, h, w = src.shape
            spatial_shapes_hw.append((h, w))

            src = src.flatten(2).transpose(1, 2)  # bs, hw, c
            pos_embed = pos_embed.flatten(2).transpose(1, 2)  # bs, hw, c
            lvl_pos_embed_flatten_parts.append(pos_embed)
            src_flatten.append(src)
            if masks is not None:
                mask = masks[lvl].flatten(1)  # bs, hw
                assert mask_flatten_parts is not None
                mask_flatten_parts.append(mask)

        # MultiScaleProjector ends each stage with its channel LayerNorm, which returns channels-last storage viewed
        # as NCHW. Its real flattened/transposed output is already contiguous; contiguous() preserves the old layout
        # contract for custom strided inputs.
        memory = src_flatten[0].contiguous() if len(src_flatten) == 1 else torch.cat(src_flatten, 1)  # bs, \sum{hxw}, c
        mask_flatten: Tensor | None = None
        valid_ratios: Tensor | None = None
        if masks is not None:
            assert mask_flatten_parts is not None
            # Real padding masks are contiguous after flatten(1), so the single-level contiguous() is a no-op.
            # It preserves cat's contiguous-layout contract for custom strided masks.
            mask_flatten = (
                mask_flatten_parts[0].contiguous() if len(mask_flatten_parts) == 1 else torch.cat(mask_flatten_parts, 1)
            )  # bs, \sum{hxw}
            valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)
        # PositionEmbeddingSine produces channels-last storage viewed as NCHW, so flatten+transpose above is already
        # contiguous. Current nondeprecated models use one projector level; contiguous() is then a no-op, while
        # preserving cat's contiguous-layout contract for custom strided position tensors.
        lvl_pos_embed_flatten = (
            lvl_pos_embed_flatten_parts[0].contiguous()
            if len(lvl_pos_embed_flatten_parts) == 1
            else torch.cat(lvl_pos_embed_flatten_parts, 1)
        )  # bs, \sum{hxw}, c
        # spatial_shapes: one form per execution mode, each forced by a constraint the others break. Never
        # torch.empty(...) + in-place index assignment — the ScatterND it emits feeds a shape tensor
        # (level_start_index), and TensorRT rejects "IScatterLayer cannot be used to compute a shape tensor".
        #   cuda-graph capture -> as_tensor cached per (device, resolution): replay needs one immutable tensor
        #                         per signature (see enable_cuda_graph_capture).
        #   torch.export       -> as_tensor, ScatterND-free and constant-baking: _shape_as_tensor is untraceable
        #                         there ("the tensor has a non-zero number of elements, but its data is not
        #                         allocated yet"), and static export shapes make the baked Constant exact.
        #   torch.compile      -> one 0-d tensor per size, the only symbolic form: Dynamo polyfills
        #                         _shape_as_tensor to a torch.Size ("expected Tensor as element 0 in argument
        #                         0, but got torch.Size" aborts the compile), while as_tensor (torch.tensor on
        #                         older torch) specialises every size under dynamic=True, recompiling the whole
        #                         transformer per resolution until multi-scale training exhausts Dynamo's
        #                         recompile limit.
        #   eager / jit.trace  -> _shape_as_tensor(src)[2:4], a private ATen op returning src's 1-D int64 dim
        #                         sizes ([2:4] = (H, W) of NCHW): the Constant it bakes into a TorchScript ONNX
        #                         graph is one TensorRT accepts as a shape-tensor source, unlike ScatterND (#1155).
        # Predicates: is_compiling() is public from torch 2.3 (the compat helper uses the legacy Dynamo predicate
        # on 2.2); is_exporting() is absent below 2.7, so its probe is always False there and a strict
        # torch.export reports is_compiling() instead, taking the stacked-0-d branch for the same values —
        # is_exporting() implies is_compiling(), not the reverse.
        spatial_shapes = self._spatial_shapes(srcs, spatial_shapes_hw)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        # Flatten optional dual-projector features for keypoint-specific cross-attention.
        # NOTE: cross-attention reuses ``spatial_shapes_hw`` derived from ``srcs`` above — this assumes
        # ``cross_attn_srcs`` share the per-level (H, W) geometry of ``srcs`` (they differ only in channel
        # features from the dual projector). If a future variant produces cross-attn features with a different
        # level count or spatial geometry, the deformable sampling would mis-index; build a separate
        # ``cross_attn_spatial_shapes_hw`` at that point.
        cross_attn_memory = None
        if cross_attn_srcs is not None:
            ca_flatten = []
            for cross_src in cross_attn_srcs:
                tensor = getattr(cross_src, "tensors", cross_src)
                ca_flatten.append(tensor.flatten(2).transpose(1, 2))
            # The dual-projector path uses the same MultiScaleProjector layout as memory above.
            cross_attn_memory = ca_flatten[0].contiguous() if len(ca_flatten) == 1 else torch.cat(ca_flatten, 1)

        # Block tuning: the first stage and the frozen decoder read the maps detached; the part branch gets the same
        # maps with gradient (``part_grad_memory``), so its loss is the only one that reaches the encoder.
        grad_maps: tuple[Tensor, Tensor | None] | None = None
        if self.part_branch_isolate_grad:
            if self.part_fine_map is not None or self.kp_fine_map is not None:
                raise ValueError("block tuning needs the part branch to read the projectors' maps, not a fine map")
            grad_maps = (memory, cross_attn_memory)
            memory = memory.detach()
            cross_attn_memory = cross_attn_memory.detach() if cross_attn_memory is not None else None

        cls_ts = None
        if self.two_stage:
            assert self.enc_out_class_embed is not None
            assert self.enc_out_bbox_embed is not None
            output_memory, output_proposals = gen_encoder_output_proposals(
                memory,
                mask_flatten,
                spatial_shapes_hw,
                unsigmoid=not self.bbox_reparam,
                one_size=self.two_stage_one_proposal_size,
            )
            # group detr for first stage
            group_detr = self.group_detr if self.training else 1
            if group_detr > 1 and self._two_stage_batching_eligible():
                # Stack each group's own weights to replace the per-group launches with one batched
                # call per operation. The eligibility guard keeps custom or heterogeneous modules on
                # the loop below. Eval/export use group_detr=1, so tracing never sees the batched path.
                refpoint_embed_ts, memory_ts, boxes_ts, cls_ts = self._two_stage_group_selection(
                    output_memory, output_proposals, group_detr
                )
            else:
                refpoint_embed_ts_parts, memory_ts_parts, boxes_ts_parts = [], [], []
                for g_idx in range(group_detr):
                    output_memory_prenorm_gidx = self.enc_output[g_idx](output_memory)
                    output_memory_gidx = self.enc_output_norm[g_idx](output_memory_prenorm_gidx)

                    enc_outputs_class_unselected_gidx = self.enc_out_class_embed[g_idx](output_memory_gidx)
                    topk = min(self._selection_topk(), enc_outputs_class_unselected_gidx.shape[-2])
                    topk_proposals_gidx = torch.topk(enc_outputs_class_unselected_gidx.max(-1)[0], topk, dim=1)[
                        1
                    ]  # bs, nq

                    # get memory tgt. LayerNorm acts per token, so gathering the pre-norm rows and normalizing
                    # only the selected ones is mathematically the same as gathering the normalized rows. It
                    # also keeps the full-length norm output from crossing into the CPU-resident topk/gather.
                    # That crossing makes Apple's Neural Engine compiler reject a whole fp16 CoreML program
                    # ("Invalid layer") when enc_output_norm still has its identity affine (weight all ones,
                    # bias all zeros) and the token count is a multiple of 32. This reordering relies on
                    # enc_output_norm being token-pointwise, like the box-MLP reordering below; a cross-token
                    # norm must gather after.
                    # _two_stage_group_selection still gathers post-norm: it runs only while training, and export
                    # always takes this loop, so no exported graph reaches the ANE through that path.
                    tgt_undetach_gidx = self.enc_output_norm[g_idx](
                        torch.gather(
                            output_memory_prenorm_gidx,
                            1,
                            topk_proposals_gidx.unsqueeze(-1).expand(-1, -1, self.d_model),
                        )
                    )
                    # Ranking needs every position's class score, but the box MLP is a pointwise (no
                    # cross-token mixing) transform of a single token's features -- gather the selected
                    # tokens first and run the MLP only on those, instead of on every encoder position and
                    # discarding all but ``topk`` of the results. This is equivalent only while
                    # ``enc_out_bbox_embed`` remains token-pointwise; a future stateful or cross-token head
                    # must move the MLP back before this gather.
                    output_proposals_gidx = torch.gather(
                        output_proposals, 1, topk_proposals_gidx.unsqueeze(-1).expand(-1, -1, 4)
                    )
                    if self.bbox_reparam:
                        enc_outputs_coord_delta_gidx = self.enc_out_bbox_embed[g_idx](tgt_undetach_gidx)
                        enc_outputs_coord_cxcy_gidx = (
                            enc_outputs_coord_delta_gidx[..., :2] * output_proposals_gidx[..., 2:]
                            + output_proposals_gidx[..., :2]
                        )
                        enc_outputs_coord_wh_gidx = (
                            enc_outputs_coord_delta_gidx[..., 2:].exp() * output_proposals_gidx[..., 2:]
                        )
                        refpoint_embed_gidx_undetach = torch.concat(
                            [enc_outputs_coord_cxcy_gidx, enc_outputs_coord_wh_gidx], dim=-1
                        )
                    else:
                        refpoint_embed_gidx_undetach = (
                            self.enc_out_bbox_embed[g_idx](tgt_undetach_gidx) + output_proposals_gidx
                        )  # unsigmoid
                    # for decoder layer, detached as initial ones, (bs, nq, 4)
                    refpoint_embed_gidx = refpoint_embed_gidx_undetach.detach()

                    refpoint_embed_ts_parts.append(refpoint_embed_gidx)
                    memory_ts_parts.append(tgt_undetach_gidx)
                    boxes_ts_parts.append(refpoint_embed_gidx_undetach)
                # concat on dim=1, the nq dimension, (bs, nq, d) --> (bs, nq, d)
                refpoint_embed_ts = torch.cat(refpoint_embed_ts_parts, dim=1)
                # (bs, nq, d)
                memory_ts = torch.cat(memory_ts_parts, dim=1)
                boxes_ts = torch.cat(boxes_ts_parts, dim=1)
                # This loop discards its own per-group class ranking scores after topk (same as the
                # batched path above) instead of gathering them -- unlike the batched path, this rare
                # fallback (custom/heterogeneous group modules, or group_detr==1) is left as is; the
                # caller re-runs enc_out_class_embed for this case, same as before this change.
                cls_ts = None

            if (self.pose_stream_enabled or self.ddq) and cls_ts is None:
                cls_ts = torch.cat(
                    [
                        self.enc_out_class_embed[g_idx](chunk)
                        for g_idx, chunk in enumerate(memory_ts.chunk(group_detr, dim=1))
                    ],
                    dim=1,
                )
            if self.ddq:
                assert cls_ts is not None
                refpoint_embed_ts, memory_ts, boxes_ts, cls_ts = self._ddq_subselect(
                    refpoint_embed_ts, memory_ts, boxes_ts, cls_ts, group_detr
                )

        pose_outputs: dict[str, Any] | None = None
        pose_state: dict[str, Any] | None = None
        pose_levels = list(cross_attn_srcs) if cross_attn_srcs is not None else list(srcs)
        if self.pose_stream_enabled:
            # Unified decoder: every box query gets pose tokens here; the box decoder below steps one DETRPose layer
            # after each of its own layers (``pose_step``), and the decode is finished after it.
            assert self.two_stage and self.dec_layers > 0
            pose_state = self._begin_pose_stream(memory_ts, boxes_ts, pose_levels, group_detr)

        enc_kp_predictions = None
        init_kp_ref_xy = None
        keypoint_memory_ts = None
        if self.two_stage and self.use_grouppose_keypoints and hasattr(self, "keypoint_query_initializer"):
            assert self.enc_out_keypoint_embed is not None
            batch_size, _, _ = memory_ts.shape
            keypoint_memory_ts = self.keypoint_query_initializer_enc(memory_ts)
            boxes_ref = boxes_ts if self.bbox_reparam else boxes_ts.sigmoid()
            group_detr = len(self.enc_out_keypoint_embed) if self.training else 1

            kp_mem_chunks = keypoint_memory_ts.chunk(group_detr, dim=1)
            boxes_chunks = boxes_ref.chunk(group_detr, dim=1)
            kp_pred_chunks = []
            for g_idx in range(group_detr):
                kp_delta = self.enc_out_keypoint_embed[g_idx](kp_mem_chunks[g_idx])
                # Sanitize the full encoder prediction at this model boundary: its channels feed both the
                # shared box-reference multiply and outer classification/matching consumers.
                kp_delta = torch.nan_to_num(kp_delta, nan=0.0, posinf=0.0, neginf=0.0)
                ref_wh = boxes_chunks[g_idx][..., 2:].unsqueeze(-2)
                ref_xy = boxes_chunks[g_idx][..., :2].unsqueeze(-2)
                kp_xy = kp_delta[..., :2] * ref_wh + ref_xy
                kp_pred_chunks.append(torch.cat([kp_xy, kp_delta[..., 2:]], dim=-1))

            enc_kp_predictions = torch.cat(kp_pred_chunks, dim=1)
            init_kp_ref_xy = enc_kp_predictions[..., :2].detach()

        if self.dec_layers > 0:
            # Use memory.shape[0] (symbolic) instead of a Python-int `bs` constant.
            bs = memory.shape[0]
            tgt = query_feat.unsqueeze(0).expand(bs, -1, -1).contiguous()
            refpoint_embed = refpoint_embed.unsqueeze(0).expand(bs, -1, -1).contiguous()
            if self.two_stage:
                ts_len = refpoint_embed_ts.shape[-2]
                refpoint_embed_ts_subset = refpoint_embed[..., :ts_len, :]
                refpoint_embed_subset = refpoint_embed[..., ts_len:, :]

                if self.bbox_reparam:
                    refpoint_embed_cxcy = refpoint_embed_ts_subset[..., :2] * refpoint_embed_ts[..., 2:]
                    refpoint_embed_cxcy = refpoint_embed_cxcy + refpoint_embed_ts[..., :2]
                    refpoint_embed_wh = refpoint_embed_ts_subset[..., 2:].exp() * refpoint_embed_ts[..., 2:]
                    refpoint_embed_ts_subset = torch.concat([refpoint_embed_cxcy, refpoint_embed_wh], dim=-1)
                else:
                    refpoint_embed_ts_subset = refpoint_embed_ts_subset + refpoint_embed_ts

                refpoint_embed = torch.concat([refpoint_embed_ts_subset, refpoint_embed_subset], dim=-2)

            # Insert register tokens per group
            original_num_queries_per_group = None
            if self.num_registers > 0:
                group_count = self.group_detr if self.training else 1
                original_num_queries_per_group = tgt.shape[1] // group_count
                reg_tgt = self.register_tokens.unsqueeze(0).expand(bs, -1, -1)
                reg_ref = self.register_ref_points.unsqueeze(0).expand(bs, -1, -1)
                tgt_chunks = list(tgt.split(original_num_queries_per_group, dim=1))  # type: ignore[no-untyped-call]
                ref_chunks = list(
                    refpoint_embed.split(original_num_queries_per_group, dim=1)  # type: ignore[no-untyped-call]
                )
                tgt = torch.cat([torch.cat([chunk, reg_tgt], dim=1) for chunk in tgt_chunks], dim=1)
                refpoint_embed = torch.cat([torch.cat([chunk, reg_ref], dim=1) for chunk in ref_chunks], dim=1)
                if init_kp_ref_xy is not None:
                    num_keypoints = init_kp_ref_xy.shape[2]
                    reg_kp_xy = self.register_ref_points[:, :2].sigmoid()
                    reg_kp_xy = reg_kp_xy.unsqueeze(0).unsqueeze(2).expand(bs, -1, num_keypoints, -1)
                    kp_ref_chunks = list(
                        init_kp_ref_xy.split(original_num_queries_per_group, dim=1)  # type: ignore[no-untyped-call]
                    )
                    init_kp_ref_xy = torch.cat([torch.cat([chunk, reg_kp_xy], dim=1) for chunk in kp_ref_chunks], dim=1)

            tgt_keypoints = None
            if self.use_grouppose_keypoints and not self.pose_stream_enabled:
                if not hasattr(self, "keypoint_query_initializer"):
                    raise ValueError("use_grouppose_keypoints=True requires keypoint initializers")
                tgt_keypoints = self.keypoint_query_initializer(tgt)
                if self.keypoint_part_branch:
                    tgt_keypoints = torch.cat([tgt_keypoints, self.part_keypoint_query_initializer(tgt)], dim=2)

            # Route memories: kp_only mode keeps main features for detection and
            # second projector memory for keypoint cross-attention.
            if self.dual_projector_kp_only and cross_attn_memory is not None:
                decoder_memory = memory
                kp_cross_attn_memory = cross_attn_memory
            else:
                decoder_memory = cross_attn_memory if cross_attn_memory is not None else memory
                kp_cross_attn_memory = None
            # The same routing for the maps with gradient (block tuning).
            part_grad_memory: tuple[Tensor, Tensor | None] | None = None
            if grad_maps is not None:
                if self.dual_projector_kp_only and grad_maps[1] is not None:
                    part_grad_memory = grad_maps
                else:
                    part_grad_memory = (grad_maps[1] if grad_maps[1] is not None else grad_maps[0], None)

            # Part units: the "no person" query and the branch's initial tokens for it ([K, C]).
            run_part_units = part_unit_boxes is not None and self.part_unit_no_person is not None
            part_unit_queries = None
            if run_part_units:
                assert self.part_unit_no_person is not None
                # Part regions have no branch: a unit's tokens start as a person's keypoint tokens do.
                unit_initializer = (
                    self.keypoint_query_initializer
                    if self.keypoint_part_regions
                    else self.part_keypoint_query_initializer
                )
                part_unit_queries = (self.part_unit_no_person, unit_initializer(self.part_unit_no_person))
            part_memory = self._fine_memory(
                self.part_fine_map, srcs, cross_attn_srcs, part_image, part_image_mask, masks is not None
            )
            kp_memory = self._fine_memory(
                self.kp_fine_map,
                srcs,
                cross_attn_srcs,
                part_image,
                part_image_mask,
                masks is not None,
                kp_fine_extra,
                kp_fine_keys,
            )
            if kp_memory is not None and self.keypoint_part_branch:
                # Keypoint fine map with a part branch: the branch (people and part units) reads the same map.
                part_memory = kp_memory
            if keypoint_dn is not None:
                self._dn_outputs = self._denoising_pass(
                    keypoint_dn,
                    decoder_memory,
                    mask_flatten,
                    lvl_pos_embed_flatten,
                    level_start_index,
                    spatial_shapes,
                    spatial_shapes_hw,
                    valid_ratios.to(decoder_memory.dtype) if valid_ratios is not None else valid_ratios,
                    kp_cross_attn_memory,
                    part_memory,
                    kp_memory,
                    part_grad_memory,
                )
            decoder_outputs = self.decoder(
                tgt,
                decoder_memory,
                memory_key_padding_mask=mask_flatten,
                pos=lvl_pos_embed_flatten,
                refpoints_unsigmoid=refpoint_embed,
                level_start_index=level_start_index,
                spatial_shapes=spatial_shapes,
                spatial_shapes_hw=spatial_shapes_hw,
                valid_ratios=valid_ratios.to(decoder_memory.dtype) if valid_ratios is not None else valid_ratios,
                tgt_keypoints=tgt_keypoints,
                init_kp_ref_xy=init_kp_ref_xy,
                kp_cross_attn_memory=kp_cross_attn_memory,
                part_unit_boxes=part_unit_boxes if run_part_units else None,
                part_unit_queries=part_unit_queries,
                part_memory=part_memory,
                kp_memory=kp_memory,
                part_grad_memory=part_grad_memory,
                pose_step=(
                    (lambda layer_id, output: self._pose_step(pose_state, layer_id, output))
                    if pose_state is not None
                    else None
                ),
            )
            if pose_state is not None:
                assert self.pose_stream is not None
                bs_pose, total_queries = memory_ts.shape[:2]
                pose_outputs = self.pose_stream.end(
                    pose_state,
                    pose_levels,
                    targets=targets if self.training else None,
                    image_size=image_size,
                    person_label=self.pose_class_index,
                )
                # Every query carries a pose: candidates are the identity layout ``[B, G, nq]`` of the box queries.
                nq = total_queries // group_detr
                pose_outputs["candidates"] = (
                    torch.arange(nq, device=memory_ts.device).view(1, 1, nq).expand(bs_pose, group_detr, nq)
                )
                pose_outputs["groups"] = group_detr

            part_unit_tokens = decoder_outputs[-1] if run_part_units else None
            kp_ref_offsets = None
            kp_region_frames = None
            if self.use_grouppose_keypoints and len(decoder_outputs) > 2:
                hs, references, keypoint_hs = decoder_outputs[:3]
                if self.keypoint_decoder == "detrpose":
                    kp_ref_offsets = decoder_outputs[3]
                elif self.keypoint_part_regions:
                    # Part regions: the box every keypoint token of a layer read, relative to its person box.
                    kp_region_frames = decoder_outputs[3]
            else:
                hs, references = decoder_outputs[:2]
                keypoint_hs = None

            # Remove register tokens from decoder outputs.
            if self.num_registers > 0 and original_num_queries_per_group is not None:
                group_count = self.group_detr if self.training else 1
                n_with_reg = hs.shape[2] // group_count
                hs = torch.cat(
                    [c[:, :, :original_num_queries_per_group, :] for c in hs.split(n_with_reg, dim=2)],
                    dim=2,
                )
                references = torch.cat(
                    [c[:, :, :original_num_queries_per_group, :] for c in references.split(n_with_reg, dim=2)],
                    dim=2,
                )
                if keypoint_hs is not None:
                    keypoint_hs = torch.cat(
                        [c[:, :, :original_num_queries_per_group] for c in keypoint_hs.split(n_with_reg, dim=2)],
                        dim=2,
                    )
                if kp_ref_offsets is not None:
                    kp_ref_offsets = torch.cat(
                        [c[:, :, :original_num_queries_per_group] for c in kp_ref_offsets.split(n_with_reg, dim=2)],
                        dim=2,
                    )
                if kp_region_frames is not None:
                    kp_region_frames = torch.cat(
                        [c[:, :, :original_num_queries_per_group] for c in kp_region_frames.split(n_with_reg, dim=2)],
                        dim=2,
                    )
        else:
            assert self.two_stage, "if not using decoder, two_stage must be True"
            hs = None
            references = None
            keypoint_hs = None
            kp_ref_offsets = None
            kp_region_frames = None
            part_unit_tokens = None

        return_values = [hs, references]
        if self.two_stage:
            return_values.append(memory_ts)
            if self.bbox_reparam:
                return_values.append(boxes_ts)
            else:
                return_values.append(boxes_ts.sigmoid())
        else:
            return_values.extend([None, None])

        if self.pose_stream_enabled:
            # detrpose_v2: one dict with the pose stream's per-layer outputs, spawn indices and CDN outputs.
            return_values.append(pose_outputs)
        elif self.use_grouppose_keypoints:
            return_values.append(keypoint_hs)
            return_values.append(enc_kp_predictions)
            return_values.append(keypoint_memory_ts if self.two_stage else None)
            if self.keypoint_decoder == "detrpose":
                # Per-layer box-relative keypoint reference offsets ``[L, B, N, K, 2]`` (detached); LWDETR adds them to
                # the keypoint head's xy delta. Kept directly before ``cls_ts`` so existing slices stay valid.
                return_values.append(kp_ref_offsets)
            if self.keypoint_part_regions:
                # Part regions: per layer, the box every keypoint token read, relative to its person box
                # (``[L, B, N, K, 4]``, export: the last layer's ``[B, N, K, 4]``). Index 7; LWDETR decodes the part
                # keypoints of the layers after the first inside these boxes.
                return_values.append(kp_region_frames)
            if self.keypoint_part_anchor_units:
                # Part units' tokens (None outside training). Directly before ``cls_ts``: LWDETR reads ``[-2]``.
                return_values.append(part_unit_tokens)

        # Always last: callers that need it grab it by position ([-1] or an explicit slice), so this
        # append must never move without updating every unpacking site (LWDETR.forward, forward_export).
        return_values.append(cls_ts)

        return tuple(return_values)

    def sync_part_branch(self) -> None:
        """Copy the original keypoint path's weights into the part branch (its starting point)."""
        if not self.keypoint_part_branch:
            return
        self.part_keypoint_query_initializer.load_state_dict(self.keypoint_query_initializer.state_dict())
        decoder = self.decoder
        assert decoder.keypoint_pos_embed is not None and decoder.part_keypoint_pos_embed is not None
        with torch.no_grad():
            decoder.part_keypoint_pos_embed.copy_(decoder.keypoint_pos_embed)
        for layer in decoder.layers:
            cast(TransformerDecoderLayer, layer).sync_part_branch()


class TransformerDecoder(nn.Module):
    """Decoder stack used by DETR transformer."""

    def __init__(
        self,
        decoder_layer: "TransformerDecoderLayer",
        num_layers: int,
        norm: nn.Module | None = None,
        return_intermediate: bool = False,
        d_model: int = 256,
        lite_refpoint_refine: bool = False,
        bbox_reparam: bool = False,
        enable_keypoint_processing: bool = False,
        num_keypoints_per_class: list[int] | None = None,
        grouppose_keypoint_dim_downscale: int = 1,
        keypoint_decoder: str = "grouppose",
        keypoint_part_branch: bool = False,
        keypoint_part_anchors: Sequence[Sequence[int]] | None = None,
        keypoint_part_regions: Sequence[Sequence[int]] | None = None,
    ) -> None:
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.keypoint_decoder = keypoint_decoder
        self.num_layers = num_layers
        self.d_model = d_model
        self.norm = norm
        self.return_intermediate = return_intermediate
        self.lite_refpoint_refine = lite_refpoint_refine
        self.bbox_reparam = bbox_reparam
        self.enable_keypoint_processing = enable_keypoint_processing
        self.num_keypoints_per_class = num_keypoints_per_class
        self.grouppose_keypoint_dim_downscale = grouppose_keypoint_dim_downscale
        # Populated externally (e.g. by LWDETR) when iterative bbox refinement is active.
        # Declared here so that ``hasattr(self, "bbox_embed")`` short-circuits even without an
        # external injection, and so that mypy sees a stable attribute type.
        self.bbox_embed: nn.Module | None = None

        self.ref_point_head = MLP(2 * d_model, d_model, d_model, 2)
        self.keypoint_pos_embed = None
        if enable_keypoint_processing and num_keypoints_per_class:
            kp_dim = d_model // grouppose_keypoint_dim_downscale
            self.keypoint_pos_embed = nn.Parameter(torch.randn(sum(num_keypoints_per_class), kp_dim))
            self._create_keypoint_class_mask()
        self.part_keypoint_pos_embed: nn.Parameter | None = None
        if keypoint_part_branch and self.keypoint_pos_embed is not None:
            self.part_keypoint_pos_embed = nn.Parameter(self.keypoint_pos_embed.detach().clone())
        # Part anchors: the parts as [start, end) keypoint ranges, and the positional query of a part box (sine of the
        # box -> MLP, as ``ref_point_head`` does for the person box; DAB-DETR). Its last layer starts at zero, so an
        # untrained anchor adds nothing to the branch's positional queries.
        self.part_anchor_groups: list[tuple[int, int]] = []
        self.part_anchor_pos_head: MLP | None = None
        if keypoint_part_anchors:
            if self.part_keypoint_pos_embed is None or not num_keypoints_per_class:
                raise ValueError("keypoint_part_anchors needs keypoint_part_branch")
            total_keypoints = sum(num_keypoints_per_class)
            groups = sorted((int(start), int(end)) for start, end in keypoint_part_anchors)
            previous_end = 0
            for start, end in groups:
                if not previous_end <= start < end <= total_keypoints:
                    raise ValueError(
                        f"keypoint_part_anchors: ranges must be disjoint [start, end) in [0, {total_keypoints}]"
                    )
                previous_end = end
            self.part_anchor_groups = groups
            self.part_anchor_pos_head = MLP(2 * d_model, d_model, d_model // grouppose_keypoint_dim_downscale, 2)
            nn.init.zeros_(cast(nn.Linear, self.part_anchor_pos_head.layers[-1]).weight)
            nn.init.zeros_(cast(nn.Linear, self.part_anchor_pos_head.layers[-1]).bias)
            # Keypoint -> index of its part; keypoints outside every part point at an extra all-zero slot.
            group_index = torch.full((total_keypoints,), len(groups), dtype=torch.long)
            for index, (start, end) in enumerate(groups):
                group_index[start:end] = index
            self._part_anchor_group_index: Tensor
            self.register_buffer("_part_anchor_group_index", group_index, persistent=False)
        # Part regions: the parts as [start, end) keypoint ranges and the positional query of a part box, built as
        # for part anchors (sine of the box -> MLP, last layer zero: an untrained region adds nothing to the tokens'
        # positional queries).
        self.part_region_groups: list[tuple[int, int]] = []
        self.part_region_pos_head: MLP | None = None
        if keypoint_part_regions:
            if self.keypoint_pos_embed is None or not num_keypoints_per_class or keypoint_part_branch:
                raise ValueError("keypoint_part_regions needs the GroupPose keypoint tokens and no part branch")
            total_keypoints = sum(num_keypoints_per_class)
            groups = sorted((int(start), int(end)) for start, end in keypoint_part_regions)
            previous_end = 0
            for start, end in groups:
                if not previous_end <= start < end <= total_keypoints:
                    raise ValueError(
                        f"keypoint_part_regions: ranges must be disjoint [start, end) in [0, {total_keypoints}]"
                    )
                previous_end = end
            self.part_region_groups = groups
            self.part_region_pos_head = MLP(2 * d_model, d_model, d_model // grouppose_keypoint_dim_downscale, 2)
            nn.init.zeros_(cast(nn.Linear, self.part_region_pos_head.layers[-1]).weight)
            nn.init.zeros_(cast(nn.Linear, self.part_region_pos_head.layers[-1]).bias)
            # Keypoint -> index of its part; keypoints outside every part point at an extra all-zero slot.
            region_index = torch.full((total_keypoints,), len(groups), dtype=torch.long)
            for index, (start, end) in enumerate(groups):
                region_index[start:end] = index
            self._part_region_group_index: Tensor
            self.register_buffer("_part_region_group_index", region_index, persistent=False)
            # Per part, how far a token's read moves from the person box to its part box (0 = the person box, the
            # model without part regions; 1 = the part box), clamped to [0, 1]. Starts at 0: the model starts as the
            # one it is loaded from; the read moves to the part box as training finds it helps (its gradient comes
            # through the read positions of the deformable attention).
            self.part_region_mix = nn.Parameter(torch.zeros(len(groups)))
        self.kp_ref_point_head: MLP | None = None
        if enable_keypoint_processing and keypoint_decoder == "detrpose":
            # Sine(xy) of each keypoint / pose-centre reference -> positional query, as in DETRPose.
            self.kp_ref_point_head = MLP(d_model, d_model, d_model // grouppose_keypoint_dim_downscale, 2)
        # detrpose: LWDETR injects its shared ``keypoint_embed`` here (plain attribute, not a registered submodule, so
        # the state-dict layout is unchanged) to refine per-layer keypoint reference points.
        self._keypoint_head: nn.Module | None = None
        self._export = False

    def export(self) -> None:
        self._export = True

    def _create_keypoint_class_mask(self) -> Tensor:
        """Create attention mask that blocks cross-class keypoint interactions."""
        # NOTE: near-duplicate of LWDETR._create_keypoint_class_mask in models/lwdetr.py (same
        # mask logic; that one is a pure static taking num_keypoints_per_class, this reads
        # self.num_keypoints_per_class and registers the keypoint_class_mask buffer). Keep in sync.
        if not self.num_keypoints_per_class:
            mask = torch.zeros(1, 1, dtype=torch.bool)
        else:
            total_kp = sum(self.num_keypoints_per_class)
            mask = torch.zeros(1 + total_kp, 1 + total_kp, dtype=torch.bool)
            offset = 1
            for class_idx_i, num_kp_i in enumerate(self.num_keypoints_per_class):
                if num_kp_i == 0:
                    continue
                start_i = offset + sum(self.num_keypoints_per_class[:class_idx_i])
                end_i = start_i + num_kp_i
                for class_idx_j, num_kp_j in enumerate(self.num_keypoints_per_class):
                    if num_kp_j == 0 or class_idx_i == class_idx_j:
                        continue
                    start_j = offset + sum(self.num_keypoints_per_class[:class_idx_j])
                    end_j = start_j + num_kp_j
                    mask[start_i:end_i, start_j:end_j] = True

        if "keypoint_class_mask" in self._buffers:
            self._buffers["keypoint_class_mask"] = mask
        else:
            self.register_buffer("keypoint_class_mask", mask, persistent=True)
        return cast(Tensor, self.keypoint_class_mask)

    def _detrpose_keypoint_references(
        self, kp_ref_offset: Tensor, obj_center: Tensor, valid_ratios: Tensor, kp_identity_pos: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Build DETRPose-style positional queries and deformable reference points for ``[inst + K kp]`` tokens.

        Keypoint tokens are referenced at their own current location, the instance slot at the pose centre; all
        tokens reuse the box ``wh`` so the deformable sampling spread scales with the instance.

        Args:
            kp_ref_offset: Box-relative keypoint offsets ``[B, N, K, 2]``.
            obj_center: Box references ``(cx, cy, w, h)`` ``[B, N, 4]``.
            valid_ratios: Per-level valid ratios ``[B, L, 2]``.
            kp_identity_pos: Learned per-keypoint embedding ``[B, N, K, C]``.

        Returns:
            ``(pos, reference_points)``: ``pos`` ``[B, N, 1 + K, C]`` (slot 0 = instance / pose centre) and
            ``reference_points`` ``[B, N * (1 + K), L, 4]`` for ``MSDeformAttn``.
        """
        assert self.kp_ref_point_head is not None
        bs, num_queries, _num_kp, _ = kp_ref_offset.shape
        box_xy = obj_center[..., None, :2]
        box_wh = obj_center[..., None, 2:]
        kp_xy = kp_ref_offset * box_wh + box_xy
        points = torch.cat([kp_xy.mean(dim=2, keepdim=True), kp_xy], dim=2)  # [B, N, 1 + K, 2]
        num_tokens = points.shape[2]
        ref = torch.cat([points, box_wh.expand(-1, -1, num_tokens, -1)], dim=-1)  # [B, N, 1 + K, 4]
        ref = ref[:, :, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[:, None, None]  # [B, N, 1+K, L, 4]
        sine = gen_sineembed_for_position(ref[:, :, :, 0, :2].flatten(1, 2), self.d_model // 2)
        pos = self.kp_ref_point_head(sine).view(bs, num_queries, num_tokens, -1)
        pos = torch.cat([pos[:, :, :1], pos[:, :, 1:] + kp_identity_pos], dim=2)
        return pos, ref.flatten(1, 2)

    def refpoints_refine(self, refpoints_unsigmoid: Tensor, new_refpoints_delta: Tensor) -> Tensor:
        if self.bbox_reparam:
            new_refpoints_cxcy = (
                new_refpoints_delta[..., :2] * refpoints_unsigmoid[..., 2:] + refpoints_unsigmoid[..., :2]
            )
            new_refpoints_wh = new_refpoints_delta[..., 2:].exp() * refpoints_unsigmoid[..., 2:]
            new_refpoints_unsigmoid = torch.concat([new_refpoints_cxcy, new_refpoints_wh], dim=-1)
        else:
            new_refpoints_unsigmoid = refpoints_unsigmoid + new_refpoints_delta
        return new_refpoints_unsigmoid

    def _part_region_references(
        self, keypoint_tgt: Tensor, person_boxes: Tensor, ratios: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Part regions: where the keypoint tokens of the next layer read, from this layer's keypoints.

        The keypoint head decodes ``keypoint_tgt`` (as ``LWDETR._decode_keypoint_delta``); every part gets the tight
        box around its own keypoints (``part_anchor_boxes``, detached). A token of a part reads the feature map
        around that box and gets it as an added positional query; every other token keeps the person box and gets
        no added query.

        Args:
            keypoint_tgt: ``[B, N, K, C]`` keypoint tokens after a decoder layer.
            person_boxes: ``[B, N, 4]`` person reference boxes (cx, cy, w, h).
            ratios: ``[B, L, 4]`` valid ratios of the map the keypoint tokens read (x, y, x, y per level), or
                ``None`` without padding (export).

        Returns:
            ``(token_reference, region_pos, frames)``: ``[B, N * K, L, 4]`` reference boxes (``L = 1`` without
            ``ratios``), ``[B, N, K, C]`` positional queries to add (zero outside the parts), and ``[B, N, K, 4]``
            the same boxes relative to the person box (centre offset / person size, size / person size; 0, 0, 1, 1
            outside the parts): the frame LWDETR decodes the next layer's part keypoints in.
        """
        if self._keypoint_head is None or self.part_region_pos_head is None:
            raise ValueError("keypoint_part_regions requires LWDETR to inject the keypoint head")
        bs, num_queries, num_kp, kp_dim = keypoint_tgt.shape
        delta_xy = self._keypoint_head(keypoint_tgt)[..., :2]
        if self._export:
            # Flattened ``(..., K * 2)`` layout, as ``_part_anchor_pass``.
            keypoints_xy = (
                delta_xy.flatten(-2) * person_boxes[..., 2:].repeat(1, 1, num_kp)
                + person_boxes[..., :2].repeat(1, 1, num_kp)
            ).view(delta_xy.shape)
        else:
            delta_xy = torch.nan_to_num(delta_xy, nan=0.0, posinf=0.0, neginf=0.0)
            keypoints_xy = delta_xy * person_boxes[..., None, 2:] + person_boxes[..., None, :2]
        token_boxes = part_anchor_boxes(keypoints_xy, person_boxes, self.part_region_groups)  # [B, N, K, 4]
        # Full-rank ``repeat`` (as ``part_anchor_boxes``): every operand below has the tokens' shape.
        person = person_boxes.unsqueeze(-2).repeat(1, 1, num_kp, 1).to(token_boxes.dtype)
        person_wh = person[..., 2:].clamp(min=1e-6)
        frames = torch.cat(
            [(token_boxes[..., :2] - person[..., :2]) / person_wh, token_boxes[..., 2:] / person_wh], dim=-1
        ).detach()
        # Outside the parts the frame is the person box itself (0, 0, 1, 1), also for a zero-size person box (a
        # two-stage proposal from the padding is all zeros with bbox_reparam), where size / size would give 0.
        in_part = self._part_region_group_index < len(self.part_region_groups)  # [K]
        frames = torch.where(
            in_part[:, None].expand_as(frames), frames, frames.new_tensor([0.0, 0.0, 1.0, 1.0]).expand_as(frames)
        )
        # Where the tokens read: from the person box towards the part box by the part's ``part_region_mix``.
        mix = self.part_region_mix.clamp(0.0, 1.0).to(token_boxes.dtype)
        mix = torch.cat([mix, mix.new_zeros(1)])[self._part_region_group_index]  # [K]
        token_boxes = person + mix[:, None] * (token_boxes - person)
        group_boxes = token_boxes[:, :, [start for start, _ in self.part_region_groups]]  # [B, N, G, 4]
        if ratios is None:
            token_reference = token_boxes[:, :, :, None, :]
        else:
            token_reference = token_boxes[:, :, :, None, :] * ratios[:, None, None]
            group_boxes = group_boxes * ratios[:, None, None, 0]
        token_reference = token_reference.reshape(bs, num_queries * num_kp, -1, 4)
        num_groups = group_boxes.shape[2]
        group_pos = self.part_region_pos_head(
            gen_sineembed_for_position(group_boxes.reshape(bs, num_queries * num_groups, 4), self.d_model // 2)
        ).reshape(bs, num_queries, num_groups, kp_dim)
        group_pos = torch.cat([group_pos, group_pos.new_zeros(bs, num_queries, 1, kp_dim)], dim=2)
        return token_reference, group_pos[:, :, self._part_region_group_index], frames

    def _part_region_unit_pass(
        self,
        unit_boxes: Sequence[Tensor | None],
        no_person: Tensor,
        unit_tokens: Tensor,
        valid_ratios: Tensor | None,
        memory: Tensor,
        kp_cross_attn_memory: Tensor | None,
        spatial_shapes: Tensor | None,
        spatial_shapes_hw: list[tuple[int, int]] | None,
        level_start_index: Tensor | None,
        memory_key_padding_mask: Tensor | None,
    ) -> list[Tensor | None]:
        """Part regions on part units: the decoder's own keypoint blocks on given part boxes, without a person.

        A unit of a part holds that part's keypoint tokens only. In every layer they read the feature map around
        the unit's box with this layer's keypoint block (the weights a person's tokens use) and read ``no_person``
        where a person's tokens read the person query. From the second layer on they get the box as positional
        query, as a person's part tokens do. Units do not interact with each other or with the person queries.

        Args:
            unit_boxes: Per part (``part_region_groups`` order), ``[B, M, 4]`` (cx, cy, w, h) boxes or ``None``.
            no_person: ``[D]`` learned query in place of the person query.
            unit_tokens: ``[K, C]`` initial keypoint tokens of a unit (all keypoints; a unit uses its part's).

        Returns:
            Per part, the tokens of every layer ``[L, B, M, K_part, C]``, or ``None`` where no boxes were given.
        """
        if self.part_region_pos_head is None or self.keypoint_pos_embed is None or valid_ratios is None:
            raise ValueError("part units need keypoint_part_regions and valid_ratios (not available in export)")
        if len(unit_boxes) != len(self.part_region_groups):
            raise ValueError(f"part units: {len(unit_boxes)} box sets for {len(self.part_region_groups)} parts")
        ratios = torch.cat([valid_ratios, valid_ratios], -1)  # [B, L, 4]
        num_levels = ratios.shape[1]
        outputs: list[Tensor | None] = []
        for (start, end), boxes in zip(self.part_region_groups, unit_boxes):
            if boxes is None:
                outputs.append(None)
                continue
            bs, num_units, _ = boxes.shape
            num_kp = end - start
            reference = boxes.to(ratios.dtype)[:, :, None, :] * ratios[:, None]  # [B, M, L, 4]
            sine = gen_sineembed_for_position(reference[:, :, 0, :], self.d_model // 2)
            query_pos = self.ref_point_head(sine)  # [B, M, D]
            base_pos = self.keypoint_pos_embed[start:end].expand(bs, num_units, num_kp, -1)
            region_pos = base_pos + self.part_region_pos_head(sine)[:, :, None, :].to(base_pos.dtype)
            token_reference = (
                reference[:, :, None].expand(bs, num_units, num_kp, num_levels, 4).reshape(bs, -1, num_levels, 4)
            )
            tokens = unit_tokens[start:end].expand(bs, num_units, num_kp, -1)
            person = no_person.expand(bs, num_units, -1)
            class_mask = self.keypoint_class_mask
            if class_mask is not None:
                index = torch.cat(
                    [
                        class_mask.new_zeros(1, dtype=torch.long),
                        torch.arange(1 + start, 1 + end, device=class_mask.device),
                    ]
                )
                class_mask = class_mask[index][:, index]
            layer_tokens = []
            for layer_id, module in enumerate(self.layers):
                layer = cast(TransformerDecoderLayer, module)
                tokens = layer._grouppose_keypoint_block(
                    layer,
                    person,
                    query_pos,
                    tokens,
                    region_pos if layer_id > 0 else base_pos,
                    class_mask,
                    token_reference,  # unused by the block once ``kp_token_reference`` is given
                    memory,
                    kp_cross_attn_memory,
                    spatial_shapes,
                    spatial_shapes_hw,
                    level_start_index,
                    memory_key_padding_mask,
                    False,
                    kp_token_reference=token_reference,
                )[1]
                layer_tokens.append(tokens)
            outputs.append(torch.stack(layer_tokens))
        return outputs

    def _part_anchor_pass(
        self,
        part_keypoint_tgt: Tensor,
        base_keypoint_tgt: Tensor,
        person_queries: list[Tensor],
        query_pos: Tensor,
        person_boxes: Tensor,
        valid_ratios: Tensor | None,
        memory: Tensor,
        kp_cross_attn_memory: Tensor | None,
        spatial_shapes: Tensor | None,
        spatial_shapes_hw: list[tuple[int, int]] | None,
        level_start_index: Tensor | None,
        memory_key_padding_mask: Tensor | None,
    ) -> list[Tensor]:
        """Run the part branch of every layer, anchored at the part boxes of the original model's keypoints.

        The original decoder has finished: ``base_keypoint_tgt`` are its last-layer keypoint tokens. Its keypoints
        give one box per part (``part_anchor_boxes``). Each branch token then reads the feature map around its part's
        box instead of the person box, and gets that box as an added positional query. Layer ``i`` of the branch reads
        the same person queries as layer ``i`` of the original keypoint block did (``person_queries[i]``).

        Args:
            part_keypoint_tgt: ``[B, N, K, C]`` initial branch tokens.
            base_keypoint_tgt: ``[B, N, K, C]`` last-layer original tokens.
            person_queries: per layer, ``[B, N, D]`` person queries before the keypoint block's write-back.
            query_pos: ``[B, N, D]`` positional queries of the person boxes.
            person_boxes: ``[B, N, 4]`` person reference boxes (cx, cy, w, h).

        Returns:
            Per layer, the branch tokens ``[B, N, K, C]``.
        """
        if self._keypoint_head is None or self.part_anchor_pos_head is None or self.part_keypoint_pos_embed is None:
            raise ValueError("keypoint_part_anchors requires LWDETR to inject the keypoint head")
        bs, num_queries, num_kp, kp_dim = part_keypoint_tgt.shape
        # The original model's final keypoints: same decoding as ``LWDETR._decode_keypoint_delta``.
        delta_xy = self._keypoint_head(base_keypoint_tgt)[..., :2]
        if self._export:
            # Flattened ``(..., K * 2)`` layout, as ``LWDETR.forward_export`` (onnx2tf mis-transposes the rank-4
            # broadcast over the keypoint axis).
            keypoints_xy = (
                delta_xy.flatten(-2) * person_boxes[..., 2:].repeat(1, 1, num_kp)
                + person_boxes[..., :2].repeat(1, 1, num_kp)
            ).view(delta_xy.shape)
        else:
            delta_xy = torch.nan_to_num(delta_xy, nan=0.0, posinf=0.0, neginf=0.0)
            keypoints_xy = delta_xy * person_boxes[..., None, 2:] + person_boxes[..., None, :2]
        token_boxes = part_anchor_boxes(keypoints_xy, person_boxes, self.part_anchor_groups)  # [B, N, K, 4]

        # Per-token reference boxes of the feature-map read, and the part boxes for the positional query.
        group_boxes = token_boxes[:, :, [start for start, _ in self.part_anchor_groups]]  # [B, N, G, 4]
        if self._export:
            token_reference = token_boxes[:, :, :, None, :]
        else:
            assert valid_ratios is not None
            ratios = torch.cat([valid_ratios, valid_ratios], -1)  # [B, L, 4]
            token_reference = token_boxes[:, :, :, None, :] * ratios[:, None, None]
            group_boxes = group_boxes * ratios[:, None, None, 0]
        token_reference = token_reference.reshape(bs, num_queries * num_kp, -1, 4)
        num_groups = group_boxes.shape[2]
        group_pos = self.part_anchor_pos_head(
            gen_sineembed_for_position(group_boxes.reshape(bs, num_queries * num_groups, 4), self.d_model // 2)
        ).reshape(bs, num_queries, num_groups, kp_dim)
        group_pos = torch.cat([group_pos, group_pos.new_zeros(bs, num_queries, 1, kp_dim)], dim=2)
        part_pos = self.part_keypoint_pos_embed + group_pos[:, :, self._part_anchor_group_index]  # [B, N, K, C]

        outputs = []
        for layer, queries in zip(self.layers, person_queries):
            part_keypoint_tgt = cast(TransformerDecoderLayer, layer).forward_part(
                queries,
                query_pos,
                part_keypoint_tgt,
                part_pos,
                self.keypoint_class_mask,
                token_reference,
                memory,
                kp_cross_attn_memory,
                spatial_shapes,
                spatial_shapes_hw,
                level_start_index,
                memory_key_padding_mask,
            )
            outputs.append(part_keypoint_tgt)
        return outputs

    def _part_unit_pass(
        self,
        unit_boxes: Sequence[Tensor | None],
        no_person: Tensor,
        unit_tokens: Tensor,
        valid_ratios: Tensor | None,
        memory: Tensor,
        kp_cross_attn_memory: Tensor | None,
        spatial_shapes: Tensor | None,
        spatial_shapes_hw: list[tuple[int, int]] | None,
        level_start_index: Tensor | None,
        memory_key_padding_mask: Tensor | None,
    ) -> list[Tensor | None]:
        """Run the part branch on part units: given part boxes, without a person.

        A unit of a part holds that part's branch tokens only. They read the feature map around the unit's box, get
        the box as positional query (as the tokens of a detected person's part box do in ``_part_anchor_pass``), and
        read ``no_person`` where a person's tokens read the person query. Units do not interact with each other or
        with the person queries.

        Args:
            unit_boxes: Per part (``part_anchor_groups`` order), ``[B, M, 4]`` (cx, cy, w, h) boxes or ``None``.
            no_person: ``[D]`` learned query in place of the person query.
            unit_tokens: ``[K, C]`` initial branch tokens of a unit (all keypoints; a unit uses its part's).

        Returns:
            Per part, the branch tokens of every layer ``[L, B, M, K_part, C]``, or ``None`` where no boxes were given.
        """
        if self.part_anchor_pos_head is None or self.part_keypoint_pos_embed is None or valid_ratios is None:
            raise ValueError("part units need keypoint_part_anchors and valid_ratios (not available in export)")
        if len(unit_boxes) != len(self.part_anchor_groups):
            raise ValueError(f"part units: {len(unit_boxes)} box sets for {len(self.part_anchor_groups)} parts")
        ratios = torch.cat([valid_ratios, valid_ratios], -1)  # [B, L, 4]
        num_levels = ratios.shape[1]
        outputs: list[Tensor | None] = []
        for (start, end), boxes in zip(self.part_anchor_groups, unit_boxes):
            if boxes is None:
                outputs.append(None)
                continue
            bs, num_units, _ = boxes.shape
            num_kp = end - start
            reference = boxes.to(ratios.dtype)[:, :, None, :] * ratios[:, None]  # [B, M, L, 4]
            sine = gen_sineembed_for_position(reference[:, :, 0, :], self.d_model // 2)
            query_pos = self.ref_point_head(sine)  # [B, M, D]
            keypoint_pos = self.part_keypoint_pos_embed[start:end] + self.part_anchor_pos_head(sine)[:, :, None, :]
            token_reference = (
                reference[:, :, None].expand(bs, num_units, num_kp, num_levels, 4).reshape(bs, -1, num_levels, 4)
            )
            tokens = unit_tokens[start:end].expand(bs, num_units, num_kp, -1)
            person = no_person.expand(bs, num_units, -1)
            class_mask = self.keypoint_class_mask
            if class_mask is not None:
                index = torch.cat(
                    [
                        class_mask.new_zeros(1, dtype=torch.long),
                        torch.arange(1 + start, 1 + end, device=class_mask.device),
                    ]
                )
                class_mask = class_mask[index][:, index]
            layer_tokens = []
            for layer in self.layers:
                tokens = cast(TransformerDecoderLayer, layer).forward_part(
                    person,
                    query_pos,
                    tokens,
                    keypoint_pos,
                    class_mask,
                    token_reference,
                    memory,
                    kp_cross_attn_memory,
                    spatial_shapes,
                    spatial_shapes_hw,
                    level_start_index,
                    memory_key_padding_mask,
                )
                layer_tokens.append(tokens)
            outputs.append(torch.stack(layer_tokens))
        return outputs

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        pos: Tensor | None = None,
        refpoints_unsigmoid: Tensor | None = None,
        # for memory
        level_start_index: Tensor | None = None,  # num_levels
        spatial_shapes: Tensor | None = None,  # num_levels, 2
        spatial_shapes_hw: list[tuple[int, int]] | None = None,  # num_levels (H, W) Python ints
        valid_ratios: Tensor | None = None,
        # keypoints
        tgt_keypoints: Tensor | None = None,
        init_kp_ref_xy: Tensor | None = None,
        kp_cross_attn_memory: Tensor | None = None,
        pose_step: Callable[[int, Tensor], Tensor] | None = None,
        part_unit_boxes: Sequence[Tensor | None] | None = None,
        part_unit_queries: tuple[Tensor, Tensor] | None = None,
        part_memory: PartMemory | None = None,
        kp_memory: PartMemory | None = None,
        part_grad_memory: tuple[Tensor, Tensor | None] | None = None,
    ) -> Tensor | tuple[Any, ...]:
        assert refpoints_unsigmoid is not None
        if pose_step is not None and self.enable_keypoint_processing:
            raise ValueError("pose_step (detrpose_v2) cannot be combined with in-layer keypoint processing")
        output = tgt

        intermediate = []
        hs_refpoints_unsigmoid = [refpoints_unsigmoid]

        keypoint_tgt = None
        kp_query_pos = None
        intermediate_keypoints = []
        intermediate_region_frames: list[Tensor] = []  # part regions: per layer, the box every token read
        part_keypoint_tgt: Tensor | None = None  # part anchors: the branch's tokens
        part_person_queries: list[Tensor] = []  # part anchors: per layer, the person queries the branch reads

        if self.enable_keypoint_processing:
            assert self.lite_refpoint_refine, "Keypoint processing requires lite_refpoint_refine"
            if tgt_keypoints is None:
                raise ValueError("Keypoint processing is enabled but tgt_keypoints was not provided")
            if init_kp_ref_xy is None:
                raise ValueError("Keypoint processing is enabled but init_kp_ref_xy was not provided")
            keypoint_tgt = tgt_keypoints
            assert self.keypoint_pos_embed is not None, "keypoint_pos_embed must be initialized for keypoint processing"
            kp_pos_embed = self.keypoint_pos_embed
            if self.part_anchor_groups:
                # Part anchors: the layers below run the original tokens only; the branch runs afterwards
                # (``_part_anchor_pass``), once the original keypoints it is anchored at exist.
                num_base_kp = keypoint_tgt.shape[2] // 2
                part_keypoint_tgt = keypoint_tgt[:, :, num_base_kp:]
                keypoint_tgt = keypoint_tgt[:, :, :num_base_kp]
            elif self.part_keypoint_pos_embed is not None:  # part branch: [K original + K branch]
                kp_pos_embed = torch.cat([kp_pos_embed, self.part_keypoint_pos_embed], dim=0)
            kp_query_pos = (
                kp_pos_embed.unsqueeze(0).unsqueeze(0).expand(keypoint_tgt.shape[0], keypoint_tgt.shape[1], -1, -1)
            )

        def get_reference(refpoints: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
            # [num_queries, batch_size, 4]
            obj_center = refpoints[..., :4]

            if self._export:
                query_sine_embed = gen_sineembed_for_position(obj_center, self.d_model // 2)  # bs, nq, 256*2
                # "Materialize one shared box to per-level references" happens at different layers per mode:
                # eager (below) multiplies by valid_ratios to produce per-level refs, while export keeps the
                # singleton level dim here and defers expansion to MSDeformAttn's internal .expand(). Export's
                # expand omits eager's valid_ratios scaling — sound only under the no-padding export assumption.
                refpoints_input = obj_center[:, :, None]  # bs, nq, 1, 4
            else:
                assert valid_ratios is not None
                refpoints_input = obj_center[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
                query_sine_embed = gen_sineembed_for_position(refpoints_input[:, :, 0, :], self.d_model // 2)

            query_pos = self.ref_point_head(query_sine_embed)
            return obj_center, refpoints_input, query_pos, query_sine_embed

        # always use init refpoints
        if self.lite_refpoint_refine:
            if self.bbox_reparam:
                obj_center, refpoints_input, query_pos, _query_sine_embed = get_reference(refpoints_unsigmoid)
            else:
                obj_center, refpoints_input, query_pos, _query_sine_embed = get_reference(refpoints_unsigmoid.sigmoid())

        detrpose = self.enable_keypoint_processing and self.keypoint_decoder == "detrpose"
        # Keypoint fine map: the keypoint blocks read ``kp_memory`` with the person boxes as reference, scaled by
        # the fine map's own valid ratios (as ``get_reference`` does for the projector's map).
        kp_fine_reference: Tensor | None = None
        if kp_memory is not None:
            if not self.enable_keypoint_processing or detrpose:
                raise ValueError("kp_memory needs the GroupPose keypoint blocks")
            if not self.lite_refpoint_refine:
                raise ValueError("kp_memory needs lite_refpoint_refine")
            if self._export or kp_memory.valid_ratios is None:
                kp_fine_reference = obj_center[:, :, None]
            else:
                kp_valid_ratios = kp_memory.valid_ratios
                kp_fine_reference = obj_center[:, :, None] * torch.cat([kp_valid_ratios, kp_valid_ratios], -1)[:, None]
        kp_ref_offset = None
        intermediate_kp_ref_offsets = []
        if detrpose:
            if self._export:
                raise NotImplementedError("keypoint_decoder='detrpose' does not support export yet")
            if self._keypoint_head is None or self.kp_ref_point_head is None:
                raise ValueError("keypoint_decoder='detrpose' requires LWDETR to inject the keypoint head")
            assert init_kp_ref_xy is not None and valid_ratios is not None
            # Box-relative keypoint offsets: keypoint_xy = offset * box_wh + box_cxcy (same parametrisation as the head).
            box_xy = obj_center[..., None, :2]
            box_wh = obj_center[..., None, 2:].clamp(min=1e-4)
            kp_ref_offset = ((init_kp_ref_xy - box_xy) / box_wh).detach()

        for layer_id, layer in enumerate(self.layers):
            kp_reference_points = None
            if detrpose:
                assert kp_ref_offset is not None and keypoint_tgt is not None and kp_query_pos is not None
                kp_query_pos_layer, kp_reference_points = self._detrpose_keypoint_references(
                    kp_ref_offset, obj_center, cast(Tensor, valid_ratios), kp_query_pos
                )
            if not self.lite_refpoint_refine:
                if self.bbox_reparam:
                    obj_center, refpoints_input, query_pos, _query_sine_embed = get_reference(refpoints_unsigmoid)
                else:
                    obj_center, refpoints_input, query_pos, _query_sine_embed = get_reference(
                        refpoints_unsigmoid.sigmoid()
                    )

            kp_token_reference: Tensor | None = None
            kp_pos_layer = kp_query_pos
            if self.part_region_groups and layer_id == 0 and keypoint_tgt is not None:
                # First layer: every token reads around its person box (offset 0, size 1 relative to it).
                unit_frame = keypoint_tgt.new_tensor([0.0, 0.0, 1.0, 1.0])
                intermediate_region_frames.append(
                    unit_frame.repeat(keypoint_tgt.shape[0], keypoint_tgt.shape[1], keypoint_tgt.shape[2], 1)
                )
            if self.part_region_groups and layer_id > 0 and keypoint_tgt is not None and kp_query_pos is not None:
                # Part regions: the keypoints of the layer before give this layer's part boxes.
                region_ratios: Tensor | None = None
                read_ratios = kp_memory.valid_ratios if kp_memory is not None else valid_ratios
                if not self._export and read_ratios is not None:
                    region_ratios = torch.cat([read_ratios, read_ratios], -1)
                kp_token_reference, region_pos, region_frames = self._part_region_references(
                    keypoint_tgt, obj_center, region_ratios
                )
                kp_pos_layer = kp_query_pos + region_pos.to(kp_query_pos.dtype)
                intermediate_region_frames.append(region_frames.to(keypoint_tgt.dtype))

            if self.enable_keypoint_processing and keypoint_tgt is not None:
                layer_outputs = layer(
                    output,
                    memory,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                    query_pos=query_pos,
                    reference_points=refpoints_input,
                    spatial_shapes=spatial_shapes,
                    spatial_shapes_hw=spatial_shapes_hw,
                    level_start_index=level_start_index,
                    keypoint_tgt=keypoint_tgt,
                    keypoint_pos=kp_query_pos_layer if detrpose else kp_pos_layer,
                    keypoint_class_mask=self.keypoint_class_mask,
                    kp_cross_attn_memory=kp_cross_attn_memory,
                    kp_reference_points=kp_reference_points,
                    kp_fine=kp_memory,
                    kp_fine_reference=kp_fine_reference,
                    kp_token_reference=kp_token_reference,
                )
                if self.part_anchor_groups:
                    output, keypoint_tgt, person_queries = layer_outputs
                    part_person_queries.append(person_queries)
                else:
                    output, keypoint_tgt = layer_outputs
                intermediate_keypoints.append(keypoint_tgt)
                if detrpose:
                    assert kp_ref_offset is not None and self._keypoint_head is not None
                    intermediate_kp_ref_offsets.append(kp_ref_offset)
                    if layer_id < self.num_layers - 1:
                        # Iterative refinement (DETRPose / DINO style): next layer's reference = this layer's
                        # prediction, detached so each layer's loss only trains its own delta.
                        kp_delta = torch.nan_to_num(
                            self._keypoint_head(keypoint_tgt)[..., :2], nan=0.0, posinf=0.0, neginf=0.0
                        )
                        kp_ref_offset = (kp_ref_offset + kp_delta).detach()
            else:
                output = layer(
                    output,
                    memory,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                    query_pos=query_pos,
                    reference_points=refpoints_input,
                    spatial_shapes=spatial_shapes,
                    spatial_shapes_hw=spatial_shapes_hw,
                    level_start_index=level_start_index,
                )
                if pose_step is not None:
                    # detrpose_v2 unified decoder: DETRPose layer ``layer_id`` on [box, instance, K kps] per query,
                    # inside this decoder layer (as GroupPose's keypoint block), before the intermediate norm.
                    output = pose_step(layer_id, output)

            if not self.lite_refpoint_refine:
                assert self.bbox_embed is not None
                new_refpoints_delta = self.bbox_embed(output)
                new_refpoints_unsigmoid = self.refpoints_refine(refpoints_unsigmoid, new_refpoints_delta)
                if layer_id != self.num_layers - 1:
                    hs_refpoints_unsigmoid.append(new_refpoints_unsigmoid)
                refpoints_unsigmoid = new_refpoints_unsigmoid.detach()

            if self.return_intermediate:
                assert self.norm is not None
                intermediate.append(self.norm(output))

        # What the part branch reads: the frozen model's map, or its own fine map (``keypoint_part_fine_stride``).
        # Block tuning: ``memory`` and ``kp_cross_attn_memory`` came detached; ``part_grad_memory`` holds the same two
        # maps with gradient.
        part_maps = (memory, kp_cross_attn_memory) if part_grad_memory is None else part_grad_memory
        part_read: tuple[Any, ...] = (
            valid_ratios,
            part_maps[0],
            part_maps[1],
            spatial_shapes,
            spatial_shapes_hw,
            level_start_index,
            memory_key_padding_mask,
        )
        if part_memory is not None:
            part_read = (
                part_memory.valid_ratios,
                part_memory.memory,
                None,
                part_memory.spatial_shapes,
                part_memory.spatial_shapes_hw,
                part_memory.level_start_index,
                part_memory.key_padding_mask,
            )

        if self.part_anchor_groups and self.enable_keypoint_processing:
            assert part_keypoint_tgt is not None and keypoint_tgt is not None and query_pos is not None
            part_keypoints = self._part_anchor_pass(
                part_keypoint_tgt,
                keypoint_tgt,
                part_person_queries,
                query_pos,
                obj_center,
                *part_read,
            )
            # Same layout as the plain part branch: [K original + K branch] on the keypoint axis, per layer.
            intermediate_keypoints = [
                torch.cat([base, part], dim=2) for base, part in zip(intermediate_keypoints, part_keypoints)
            ]

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            if self._export:
                hs = intermediate[-1]
                if self.bbox_embed is not None:
                    ref = hs_refpoints_unsigmoid[-1]
                else:
                    ref = refpoints_unsigmoid

                if self.enable_keypoint_processing:
                    if self.part_region_groups:
                        return hs, ref, intermediate_keypoints[-1], intermediate_region_frames[-1]
                    return hs, ref, intermediate_keypoints[-1]
                return hs, ref

            results = []
            if self.bbox_embed is not None:
                results.append(torch.stack(intermediate))
                results.append(torch.stack(hs_refpoints_unsigmoid))
            else:
                results.append(torch.stack(intermediate))
                results.append(refpoints_unsigmoid.unsqueeze(0))

            if self.enable_keypoint_processing:
                results.append(torch.stack(intermediate_keypoints))
                if detrpose:
                    results.append(torch.stack(intermediate_kp_ref_offsets))
                elif self.part_region_groups:
                    results.append(torch.stack(intermediate_region_frames))
            if part_unit_boxes is not None:
                # Part units (training): always the last result when boxes were given.
                if part_unit_queries is None or not self.enable_keypoint_processing:
                    raise ValueError("part_unit_boxes needs part_unit_queries and the keypoint tokens")
                if self.part_region_groups:
                    # What a person's keypoint tokens read: the keypoint fine map, or the projector's map.
                    unit_read: tuple[Any, ...] = (
                        valid_ratios,
                        memory,
                        kp_cross_attn_memory,
                        spatial_shapes,
                        spatial_shapes_hw,
                        level_start_index,
                        memory_key_padding_mask,
                    )
                    if kp_memory is not None:
                        unit_read = (
                            kp_memory.valid_ratios,
                            kp_memory.memory,
                            None,
                            kp_memory.spatial_shapes,
                            kp_memory.spatial_shapes_hw,
                            kp_memory.level_start_index,
                            kp_memory.key_padding_mask,
                        )
                    results.append(
                        self._part_region_unit_pass(
                            part_unit_boxes, part_unit_queries[0], part_unit_queries[1], *unit_read
                        )
                    )
                elif not self.part_anchor_groups:
                    raise ValueError("part_unit_boxes needs keypoint_part_anchors or keypoint_part_regions")
                else:
                    results.append(
                        self._part_unit_pass(
                            part_unit_boxes,
                            part_unit_queries[0],
                            part_unit_queries[1],
                            *part_read,
                        )
                    )

            return tuple(results)

        return output.unsqueeze(0)


class TransformerDecoderLayer(nn.Module):
    """A single decoder layer with optional keypoint subnetwork."""

    def __init__(
        self,
        d_model: int,
        sa_nhead: int,
        ca_nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
        group_detr: int = 1,
        num_feature_levels: int = 4,
        dec_n_points: int = 4,
        skip_self_attn: bool = False,
        enable_keypoint_processing: bool = False,
        grouppose_keypoint_dim_downscale: int = 1,
        keypoint_cross_attn: bool = True,
        inter_instance_kp_attn: bool = False,
        keypoint_decoder: str = "grouppose",
        detrpose_across_topk: int = 100,
        keypoint_part_branch: bool = False,
        keypoint_part_anchor: bool = False,
        kp_num_feature_levels: int | None = None,
    ) -> None:
        super().__init__()
        self.keypoint_decoder = keypoint_decoder
        self.detrpose_across_topk = detrpose_across_topk
        if enable_keypoint_processing and keypoint_decoder == "detrpose":
            # DETRPose always runs keypoint deformable cross-attention; across-instance attention follows the flag.
            keypoint_cross_attn = True
        # Decoder Self-Attention
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=sa_nhead, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Decoder Cross-Attention
        self.cross_attn = MSDeformAttn(
            d_model,
            n_levels=num_feature_levels,
            n_heads=ca_nhead,
            n_points=dec_n_points,
        )

        self.nhead = ca_nhead

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self.group_detr = group_detr

        self.enable_keypoint_processing = enable_keypoint_processing
        self.inter_instance_kp_attn = inter_instance_kp_attn and enable_keypoint_processing
        self.keypoint_cross_attn = keypoint_cross_attn and enable_keypoint_processing

        if enable_keypoint_processing:
            kp_dim = d_model // grouppose_keypoint_dim_downscale
            self.inst_in_proj = nn.Linear(d_model, kp_dim) if grouppose_keypoint_dim_downscale > 1 else nn.Identity()
            self.inst_pos_in_proj = (
                nn.Linear(d_model, kp_dim) if grouppose_keypoint_dim_downscale > 1 else nn.Identity()
            )
            self.inst_out_proj = nn.Linear(kp_dim, d_model) if grouppose_keypoint_dim_downscale > 1 else nn.Identity()
            self.memory_in_proj = nn.Linear(d_model, kp_dim) if grouppose_keypoint_dim_downscale > 1 else nn.Identity()
            self.kp_inst_self_attn = nn.MultiheadAttention(
                embed_dim=kp_dim,
                num_heads=_safe_multinormalize(sa_nhead // grouppose_keypoint_dim_downscale),
                dropout=dropout,
                batch_first=True,
            )
            self.kp_inst_dropout = nn.Dropout(dropout)
            self.kp_inst_norm = nn.LayerNorm(d_model)
            self.kp_norm = nn.LayerNorm(kp_dim)
            self.kp_dropout = nn.Dropout(dropout)

            if self.inter_instance_kp_attn:
                self.inter_inst_kp_attn = nn.MultiheadAttention(
                    embed_dim=kp_dim,
                    num_heads=_safe_multinormalize(ca_nhead // grouppose_keypoint_dim_downscale),
                    dropout=dropout,
                    batch_first=True,
                )
                self.inter_inst_kp_dropout = nn.Dropout(dropout)
                self.inter_inst_kp_norm = nn.LayerNorm(kp_dim)

            if self.keypoint_cross_attn:
                self.kp_cross_attn = MSDeformAttn(
                    kp_dim,
                    n_levels=kp_num_feature_levels or num_feature_levels,
                    n_heads=_safe_multinormalize(ca_nhead // grouppose_keypoint_dim_downscale),
                    n_points=dec_n_points,
                )
                self.kp_cross_attn_dropout = nn.Dropout(dropout)
                if keypoint_decoder != "detrpose":  # detrpose fuses through ``kp_gate`` (which has its own norm)
                    self.kp_cross_attn_norm = nn.LayerNorm(kp_dim)

            self.kp_linear1 = nn.Linear(kp_dim, d_model * 4 // grouppose_keypoint_dim_downscale)
            self.kp_dropout2 = nn.Dropout(dropout)
            self.kp_linear3 = nn.Linear(d_model * 4 // grouppose_keypoint_dim_downscale, kp_dim)
            self.kp_dropout4 = nn.Dropout(dropout)
            self.kp_norm5 = nn.LayerNorm(kp_dim)

            self.instance_kp_layer_scale = nn.Parameter(torch.ones(1) * 1e-6)
            if keypoint_decoder == "detrpose":
                self.kp_gate = KeypointGate(kp_dim)
        # Part branch: its own copy of this layer's keypoint block (see ``_grouppose_keypoint_block``).
        self.part_branch: nn.Module | None = None
        if keypoint_part_branch:
            if not enable_keypoint_processing or keypoint_decoder != "grouppose":
                raise ValueError("keypoint_part_branch needs the GroupPose keypoint block")
            self.part_branch = nn.Module()
            for name in _PART_BRANCH_BLOCK_MODULES:
                if hasattr(self, name):
                    setattr(self.part_branch, name, copy.deepcopy(getattr(self, name)))
        # Part anchors: this layer runs the original keypoint block only and hands back the person queries it read;
        # the decoder runs the part branch afterwards (``forward_part``).
        if keypoint_part_anchor and self.part_branch is None:
            raise ValueError("keypoint_part_anchor needs keypoint_part_branch")
        self.part_anchor = keypoint_part_anchor
        self._export = False

    def sync_part_branch(self) -> None:
        """Copy this layer's original keypoint-block weights into its part branch."""
        if self.part_branch is None:
            return
        for name, module in self.part_branch.named_children():
            module.load_state_dict(cast(nn.Module, getattr(self, name)).state_dict())

    def with_pos_embed(self, tensor: Tensor, pos: Tensor | None) -> Tensor:
        return tensor if pos is None else tensor + pos

    def _detrpose_keypoint_block(
        self,
        tgt: Tensor,
        query_pos: Tensor | None,
        keypoint_tgt: Tensor,
        keypoint_pos: Tensor,
        keypoint_class_mask: Tensor | None,
        kp_reference_points: Tensor,
        kp_memory: Tensor,
        spatial_shapes: Tensor | None,
        spatial_shapes_hw: list[tuple[int, int]] | None,
        level_start_index: Tensor | None,
        memory_key_padding_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """DETRPose-style keypoint block run after the (unchanged) RF-DETR instance/box path.

        Tokens are ``[inst + K kp]`` per query; slot 0 is the projected instance query. Order: within-instance
        self-attention -> across-instance attention (same keypoint index, per query group) -> per-token deformable
        cross-attention (keypoints at their own location, instance at the pose centre, box ``wh`` as spread) ->
        gated fusion -> FFN. The instance slot is fed back into the box stream through ``instance_kp_layer_scale``.

        Args:
            tgt: Instance queries after self/cross-attn/FFN ``[B, N, D]``.
            query_pos: Instance positional query ``[B, N, D]``.
            keypoint_tgt: Keypoint queries ``[B, N, K, C]``.
            keypoint_pos: Positional queries for ``[inst + K kp]`` ``[B, N, 1 + K, C]``.
            keypoint_class_mask: Boolean mask blocking cross-class keypoint attention ``[1 + K, 1 + K]``.
            kp_reference_points: Deformable reference points ``[B, N * (1 + K), L, 4]``.
            kp_memory: Memory used for keypoint cross-attention ``[B, S, D]``.
            spatial_shapes: Per-level spatial shapes.
            spatial_shapes_hw: Per-level ``(H, W)`` Python ints.
            level_start_index: Per-level start offsets in ``kp_memory``.
            memory_key_padding_mask: Padding mask for ``kp_memory``.

        Returns:
            Updated ``(tgt, keypoint_tgt)``.
        """
        bs, num_queries, num_kp, kp_dim = keypoint_tgt.shape
        num_tokens = 1 + num_kp
        inst_pos = (
            self.inst_pos_in_proj(query_pos) if query_pos is not None else torch.zeros_like(keypoint_tgt[:, :, 0])
        )
        # Instance-path positional features are shared by every token of the instance.
        pos = keypoint_pos + inst_pos.unsqueeze(2)
        tokens = torch.cat([self.inst_in_proj(tgt).unsqueeze(2), keypoint_tgt], dim=2)  # [B, N, 1 + K, C]

        # Within-instance self-attention.
        q = (tokens + pos).flatten(0, 1)
        out = self.kp_inst_self_attn(
            q, q, tokens.flatten(0, 1), attn_mask=_additive_attn_mask(keypoint_class_mask, q.dtype), need_weights=False
        )[0]
        tokens = self.kp_norm(tokens + self.kp_dropout(out.view(bs, num_queries, num_tokens, kp_dim)))

        # Across-instance attention: each token index attends to the same index of the other queries in its own
        # group, restricted to the first ``detrpose_across_topk`` queries of the group. Two-stage proposals are
        # ``torch.topk``-sorted by encoder score, so these are the highest-scoring candidates; the rest (and the
        # register tokens appended at each group's end) skip this sub-block unchanged.
        if self.inter_instance_kp_attn:
            groups = self.group_detr if self.training else 1
            per_group = num_queries // groups
            k = per_group if self.detrpose_across_topk <= 0 else min(self.detrpose_across_topk, per_group)
            tokens_g = tokens.view(bs, groups, per_group, num_tokens, kp_dim)
            sel = tokens_g[:, :, :k].permute(0, 1, 3, 2, 4).reshape(bs * groups * num_tokens, k, kp_dim)
            sel_pos = pos.view(bs, groups, per_group, num_tokens, kp_dim)[:, :, :k]
            sel_pos = sel_pos.permute(0, 1, 3, 2, 4).reshape(bs * groups * num_tokens, k, kp_dim)
            q = sel + sel_pos
            out = self.inter_inst_kp_attn(q, q, sel, need_weights=False)[0]
            sel = self.inter_inst_kp_norm(sel + self.inter_inst_kp_dropout(out))
            sel = sel.view(bs, groups, num_tokens, k, kp_dim).permute(0, 1, 3, 2, 4)
            tokens = torch.cat([sel, tokens_g[:, :, k:]], dim=2).reshape(bs, num_queries, num_tokens, kp_dim)

        # Per-token deformable cross-attention + gated fusion.
        out = self.kp_cross_attn(
            (tokens + pos).reshape(bs, num_queries * num_tokens, kp_dim),
            kp_reference_points,
            self.memory_in_proj(kp_memory),
            spatial_shapes,
            level_start_index,
            memory_key_padding_mask,
            input_spatial_shapes_hw=spatial_shapes_hw,
        ).reshape(bs, num_queries, num_tokens, kp_dim)
        tokens = self.kp_gate(tokens, self.kp_cross_attn_dropout(out))

        # FFN.
        tokens = tokens + self.kp_dropout4(self.kp_linear3(self.kp_dropout2(self.activation(self.kp_linear1(tokens)))))
        tokens = self.kp_norm5(tokens)

        tgt = self.kp_inst_norm(
            tgt + self.kp_inst_dropout(self.inst_out_proj(tokens[:, :, 0])) * self.instance_kp_layer_scale
        )
        return tgt, tokens[:, :, 1:]

    def _grouppose_keypoint_block(
        self,
        m: nn.Module,
        tgt: Tensor,
        query_pos: Tensor | None,
        keypoint_tgt: Tensor,
        keypoint_pos: Tensor,
        keypoint_class_mask: Tensor | None,
        reference_points: Tensor,
        memory: Tensor,
        kp_cross_attn_memory: Tensor | None,
        spatial_shapes: Tensor | None,
        spatial_shapes_hw: list[tuple[int, int]] | None,
        level_start_index: Tensor | None,
        memory_key_padding_mask: Tensor | None,
        write_back: bool,
        kp_token_reference: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """GroupPose keypoint block with the weights of ``m``: this layer itself, or its part branch.

        Token self-attention within each person ([instance, K keypoints]), optional attention across people, the
        read of the feature map, FFN. ``write_back=False`` (part branch) leaves ``tgt`` untouched.
        ``kp_token_reference`` (``[B, N * K, L, 4]``, part anchors) gives every keypoint token its own reference box
        for the read of the feature map, instead of the person box ``reference_points``.

        Returns:
            ``(tgt, keypoint_tgt)``.
        """
        bs, num_queries, _ = tgt.shape
        tgt_for_kp = m.inst_in_proj(tgt)
        tgt_for_kp_pos = m.inst_pos_in_proj(query_pos)

        # ========== Begin of Keypoint-Instance Self-Attention =============
        _, n_queries, num_kp, kp_dim = keypoint_tgt.shape

        tgt_expanded = tgt_for_kp.unsqueeze(2)  # [B, N, 1, C]
        query_expanded = torch.zeros_like(tgt_for_kp).unsqueeze(2)  # [B, N, 1, C]

        combined_feat = torch.cat([tgt_expanded, keypoint_tgt], dim=2)  # [B, N, 1 + K, C]
        combined_pos = torch.cat([query_expanded, keypoint_pos], dim=2)  # [B, N, 1 + K, C]

        combined_feat = combined_feat.reshape(bs * num_queries, 1 + num_kp, kp_dim)
        combined_pos = combined_pos.reshape(bs * num_queries, 1 + num_kp, kp_dim)
        q = k = combined_feat + combined_pos
        v = combined_feat

        combined_out = m.kp_inst_self_attn(
            q, k, v, attn_mask=_additive_attn_mask(keypoint_class_mask, q.dtype), need_weights=False
        )[0]
        combined_out = combined_out.reshape(bs, num_queries, 1 + num_kp, kp_dim)
        tgt2 = combined_out[:, :, 0, :]
        keypoint_tgt2 = combined_out[:, :, 1:, :]

        if write_back:  # the instance slot is fed back into the box stream (never by the part branch)
            tgt = tgt + m.kp_inst_dropout(m.inst_out_proj(tgt2)) * m.instance_kp_layer_scale
            tgt = m.kp_inst_norm(tgt)
        keypoint_tgt = keypoint_tgt + m.kp_dropout(keypoint_tgt2)
        keypoint_tgt = m.kp_norm(keypoint_tgt)

        # ========== End of Keypoint-Instance Self-Attention =============

        # ========== Begin of Cross-Keypoint Attention =============
        if self.inter_instance_kp_attn:
            swapped_keypoint_tgt = keypoint_tgt.transpose(1, 2).reshape(bs * num_kp, num_queries, kp_dim)
            swapped_keypoint_pos = (
                tgt_for_kp_pos.unsqueeze(1)
                .expand(bs, num_kp, num_queries, kp_dim)
                .reshape(
                    bs * num_kp,
                    num_queries,
                    kp_dim,
                )
            )
            q = swapped_keypoint_tgt + swapped_keypoint_pos
            v = swapped_keypoint_tgt
            swapped_out = m.inter_inst_kp_attn(q, key=q, value=v, need_weights=False)[0]
            swapped_out = swapped_out.view(bs, num_kp, num_queries, kp_dim).transpose(1, 2)
            keypoint_tgt = keypoint_tgt + m.inter_inst_kp_dropout(swapped_out)
            keypoint_tgt = m.inter_inst_kp_norm(keypoint_tgt)

        # ========== End of Cross-Keypoint Attention =============

        # ========== Begin of Keypoint-Specific Cross-Attention =============
        if self.keypoint_cross_attn:
            keypoint_query = self.with_pos_embed(
                keypoint_tgt, tgt_for_kp_pos.unsqueeze(2).expand(bs, num_queries, num_kp, kp_dim)
            )
            keypoint_query = keypoint_query.reshape(bs, num_queries * num_kp, kp_dim)
            bbox_ref_for_kp = (
                kp_token_reference
                if kp_token_reference is not None
                else (
                    reference_points.unsqueeze(2)
                    .expand(
                        bs,
                        num_queries,
                        num_kp,
                        reference_points.shape[2],
                        reference_points.shape[3],
                    )
                    .reshape(bs, num_queries * num_kp, reference_points.shape[2], reference_points.shape[3])
                )
            )
            kp_memory = kp_cross_attn_memory if kp_cross_attn_memory is not None else memory
            keypoint_tgt = keypoint_tgt + m.kp_cross_attn_dropout(
                m.kp_cross_attn(
                    keypoint_query,
                    bbox_ref_for_kp,
                    m.memory_in_proj(kp_memory),
                    spatial_shapes,
                    level_start_index,
                    memory_key_padding_mask,
                    input_spatial_shapes_hw=spatial_shapes_hw,
                ).reshape(bs, num_queries, num_kp, kp_dim)
            )
            keypoint_tgt = m.kp_cross_attn_norm(keypoint_tgt)

        # ========== End of Keypoint-Specific Cross-Attention =============

        # ========== Begin of Keypoint-Specific FFN =============
        keypoint_tgt = keypoint_tgt + m.kp_dropout4(
            m.kp_linear3(m.kp_dropout2(self.activation(m.kp_linear1(keypoint_tgt))))
        )
        keypoint_tgt = m.kp_norm5(keypoint_tgt)
        # ========== End of Keypoint-Specific FFN =============

        return tgt, keypoint_tgt

    def forward_part(
        self,
        tgt: Tensor,
        query_pos: Tensor,
        keypoint_tgt: Tensor,
        keypoint_pos: Tensor,
        keypoint_class_mask: Tensor | None,
        kp_token_reference: Tensor,
        memory: Tensor,
        kp_cross_attn_memory: Tensor | None,
        spatial_shapes: Tensor | None,
        spatial_shapes_hw: list[tuple[int, int]] | None,
        level_start_index: Tensor | None,
        memory_key_padding_mask: Tensor | None,
    ) -> Tensor:
        """Part branch of this layer with per-token reference boxes (part anchors); returns its tokens.

        ``tgt`` are the person queries the original keypoint block of this layer read (before its write-back).
        """
        if self.part_branch is None:
            raise ValueError("forward_part needs keypoint_part_branch")
        return self._grouppose_keypoint_block(
            self.part_branch,
            tgt,
            query_pos,
            keypoint_tgt,
            keypoint_pos,
            keypoint_class_mask,
            kp_token_reference,  # unused by the block once ``kp_token_reference`` is given; keeps the signature
            memory,
            kp_cross_attn_memory,
            spatial_shapes,
            spatial_shapes_hw,
            level_start_index,
            memory_key_padding_mask,
            False,
            kp_token_reference=kp_token_reference,
        )[1]

    def forward_post(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        reference_points: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
        spatial_shapes_hw: list[tuple[int, int]] | None = None,
        level_start_index: Tensor | None = None,
        # Keypoint processing parameters
        keypoint_tgt: Tensor | None = None,  # [B, N, total_kp_per_instance, C]
        keypoint_pos: Tensor | None = None,  # [B, N, total_kp_per_instance, C]
        keypoint_class_mask: Tensor | None = None,  # [1 + K, 1 + K]
        kp_cross_attn_memory: Tensor | None = None,
        kp_reference_points: Tensor | None = None,  # detrpose: [B, N * (1 + K), L, 4]
        kp_fine: PartMemory | None = None,  # keypoint fine map: what the keypoint block reads
        kp_fine_reference: Tensor | None = None,  # keypoint fine map: [B, N, 1, 4] person boxes on that map
        kp_token_reference: Tensor | None = None,  # part regions: [B, N * K, L, 4] per-token reference boxes
    ) -> Tensor | tuple[Tensor, ...]:
        bs, num_queries, _ = tgt.shape

        # ========== Begin of Self-Attention =============
        # Apply projections here
        # shape: batch_size x num_queries x 256
        q = k = self.with_pos_embed(tgt, query_pos)
        v = tgt
        if self.training:
            q = torch.cat(q.split(num_queries // self.group_detr, dim=1), dim=0)  # type: ignore[no-untyped-call]
            k = q
            v = torch.cat(v.split(num_queries // self.group_detr, dim=1), dim=0)  # type: ignore[no-untyped-call]

        tgt2 = self.self_attn(q, k, v, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False)[0]

        if self.training:
            tgt2 = torch.cat(tgt2.split(bs, dim=0), dim=1)

        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        # ========== End of Self-Attention =============

        # ========== Begin of Cross-Attention =============
        tgt2 = self.cross_attn(
            self.with_pos_embed(tgt, query_pos),
            reference_points,
            memory,
            spatial_shapes,
            level_start_index,
            memory_key_padding_mask,
            input_spatial_shapes_hw=spatial_shapes_hw,
        )
        # ========== End of Cross-Attention =============

        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        if self.enable_keypoint_processing:
            if keypoint_tgt is None or keypoint_pos is None:
                raise ValueError("Keypoint processing is enabled but keypoint_tgt/keypoint_pos missing")
            if reference_points is None:
                raise ValueError("Keypoint processing is enabled but reference_points missing")

            if self.keypoint_decoder == "detrpose":
                if kp_reference_points is None:
                    raise ValueError("keypoint_decoder='detrpose' requires kp_reference_points")
                return self._detrpose_keypoint_block(
                    tgt,
                    query_pos,
                    keypoint_tgt,
                    keypoint_pos,
                    keypoint_class_mask,
                    kp_reference_points,
                    kp_cross_attn_memory if kp_cross_attn_memory is not None else memory,
                    spatial_shapes,
                    spatial_shapes_hw,
                    level_start_index,
                    memory_key_padding_mask,
                )

            shared = (
                keypoint_class_mask,
                reference_points,
                memory,
                kp_cross_attn_memory,
                spatial_shapes,
                spatial_shapes_hw,
                level_start_index,
                memory_key_padding_mask,
            )
            if kp_fine is not None:
                # Keypoint fine map: the keypoint tokens (and a part branch run in this layer) read it in place of
                # the projector's map.
                if kp_fine_reference is None:
                    raise ValueError("kp_fine needs kp_fine_reference")
                shared = (
                    keypoint_class_mask,
                    kp_fine_reference,
                    kp_fine.memory,
                    None,
                    kp_fine.spatial_shapes,
                    kp_fine.spatial_shapes_hw,
                    kp_fine.level_start_index,
                    kp_fine.key_padding_mask,
                )
            if self.part_branch is None:
                return self._grouppose_keypoint_block(
                    self,
                    tgt,
                    query_pos,
                    keypoint_tgt,
                    keypoint_pos,
                    *shared,
                    True,
                    kp_token_reference=kp_token_reference,
                )
            if self.part_anchor:
                # Part anchors: original tokens only. ``tgt`` (the person queries before the write-back) is returned
                # for the part branch, which the decoder runs after its last layer.
                new_tgt, base_keypoint_tgt = self._grouppose_keypoint_block(
                    self, tgt, query_pos, keypoint_tgt, keypoint_pos, *shared, True
                )
                return new_tgt, base_keypoint_tgt, tgt
            # Part branch: the tokens are [K original, K branch]. The branch block gets the same inputs as the original
            # one (the person queries before its write-back) with its own weights and tokens; its instance-slot output
            # is dropped, so the box stream and the original tokens are untouched.
            half = keypoint_tgt.shape[2] // 2
            new_tgt, base_keypoint_tgt = self._grouppose_keypoint_block(
                self, tgt, query_pos, keypoint_tgt[:, :, :half], keypoint_pos[:, :, :half], *shared, True
            )
            _, part_keypoint_tgt = self._grouppose_keypoint_block(
                self.part_branch, tgt, query_pos, keypoint_tgt[:, :, half:], keypoint_pos[:, :, half:], *shared, False
            )
            return new_tgt, torch.cat([base_keypoint_tgt, part_keypoint_tgt], dim=2)

        return tgt

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        reference_points: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
        spatial_shapes_hw: list[tuple[int, int]] | None = None,
        level_start_index: Tensor | None = None,
        keypoint_tgt: Tensor | None = None,
        keypoint_pos: Tensor | None = None,
        keypoint_class_mask: Tensor | None = None,
        kp_cross_attn_memory: Tensor | None = None,
        kp_reference_points: Tensor | None = None,
        kp_fine: PartMemory | None = None,
        kp_fine_reference: Tensor | None = None,
        kp_token_reference: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, ...]:
        return self.forward_post(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            query_pos=query_pos,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            spatial_shapes_hw=spatial_shapes_hw,
            level_start_index=level_start_index,
            keypoint_tgt=keypoint_tgt,
            keypoint_pos=keypoint_pos,
            keypoint_class_mask=keypoint_class_mask,
            kp_cross_attn_memory=kp_cross_attn_memory,
            kp_reference_points=kp_reference_points,
            kp_fine=kp_fine,
            kp_fine_reference=kp_fine_reference,
            kp_token_reference=kp_token_reference,
        )


# Submodules of the GroupPose keypoint block that the part branch owns a copy of (everything the block uses except
# the write-back into the person query: inst_out_proj, kp_inst_dropout, kp_inst_norm, instance_kp_layer_scale).
_PART_BRANCH_BLOCK_MODULES = (
    "inst_in_proj",
    "inst_pos_in_proj",
    "memory_in_proj",
    "kp_inst_self_attn",
    "kp_norm",
    "kp_dropout",
    "inter_inst_kp_attn",
    "inter_inst_kp_dropout",
    "inter_inst_kp_norm",
    "kp_cross_attn",
    "kp_cross_attn_dropout",
    "kp_cross_attn_norm",
    "kp_linear1",
    "kp_dropout2",
    "kp_linear3",
    "kp_dropout4",
    "kp_norm5",
)


def _get_clones(module: nn.Module, num_clones: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for i in range(num_clones)])


def build_transformer(args: BuilderArgs) -> Transformer:
    two_stage = getattr(args, "two_stage", False)

    return Transformer(
        d_model=args.hidden_dim,
        sa_nhead=args.sa_nheads,
        ca_nhead=args.ca_nheads,
        num_queries=args.num_queries,
        dropout=args.dropout,  # type: ignore[attr-defined]
        dim_feedforward=args.dim_feedforward,
        num_decoder_layers=args.dec_layers,
        return_intermediate_dec=True,
        group_detr=args.group_detr,
        two_stage=two_stage,
        num_feature_levels=args.num_feature_levels,  # type: ignore[attr-defined]
        dec_n_points=args.dec_n_points,
        lite_refpoint_refine=args.lite_refpoint_refine,
        decoder_norm_type=args.decoder_norm,  # type: ignore[attr-defined]
        bbox_reparam=args.bbox_reparam,
        # Detection-only builder args may omit keypoint-only fields; default to the non-keypoint path.
        use_grouppose_keypoints=getattr(args, "use_grouppose_keypoints", False),
        num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
        grouppose_keypoint_dim_downscale=getattr(args, "grouppose_keypoint_dim_downscale", 1),
        keypoint_cross_attn=getattr(args, "keypoint_cross_attn", True),
        inter_instance_kp_attn=getattr(args, "inter_instance_kp_attn", False),
        keypoint_decoder=getattr(args, "keypoint_decoder", "grouppose"),
        detrpose_across_topk=getattr(args, "detrpose_across_topk", 100),
        num_registers=getattr(args, "num_decoder_registers", 0),
        dual_projector_kp_only=getattr(args, "dual_projector_kp_only", False),
        detrpose_v2=_detrpose_v2_kwargs(args)
        if getattr(args, "keypoint_decoder", "grouppose") == "detrpose_v2"
        else None,
        keypoint_part_branch=bool(getattr(args, "keypoint_part_branch", None)),
        keypoint_part_anchors=getattr(args, "keypoint_part_anchors", None),
        keypoint_part_regions=getattr(args, "keypoint_part_regions", None),
        keypoint_part_anchor_units=getattr(args, "keypoint_part_anchor_units", False),
        keypoint_part_fine_stride=getattr(args, "keypoint_part_fine_stride", 0),
        keypoint_fine_stride=getattr(args, "keypoint_fine_stride", 0),
        two_stage_one_proposal_size=getattr(args, "two_stage_one_proposal_size", False),
        keypoint_fine_guided=getattr(args, "keypoint_fine_guided", False),
        keypoint_fine_anyup=getattr(args, "keypoint_fine_anyup", False),
        keypoint_fine_anyup_frozen=getattr(args, "keypoint_fine_anyup_frozen", False),
        keypoint_fine_anyup_window=getattr(args, "keypoint_fine_anyup_window", None),
        keypoint_fine_anyup_gated=getattr(args, "keypoint_fine_anyup_gated", False),
        keypoint_fine_anyup_key_dim=getattr(args, "keypoint_fine_anyup_key_dim", None),
    )


def _detrpose_v2_kwargs(args: BuilderArgs) -> dict[str, Any]:
    """Build ``Transformer(detrpose_v2=...)`` from ``ModelConfig.detrpose_v2`` plus the shared model fields.

    The pose stream gets as many layers as the box stream (``dec_layers``; layer ``l`` of both streams forms
    ``aux_outputs[l]``), one level per projector-#2 scale, and the training OKS sigmas for CDN noise.

    Args:
        args: Builder namespace.

    Returns:
        Keyword arguments for :class:`~rfdetr.models.heads.detrpose_v2.DETRPoseV2Stream` plus the spawn/DDQ options
        consumed by :class:`Transformer`.
    """
    options = dict(getattr(args, "detrpose_v2", None) or {})
    levels = getattr(args, "cross_attn_projector_scale", None) or args.projector_scale
    if not getattr(args, "dual_projector", False):
        raise ValueError("keypoint_decoder='detrpose_v2' needs dual_projector=True (its memory is projector #2)")
    kwargs: dict[str, Any] = {
        "num_decoder_layers": args.dec_layers,
        "num_feature_levels": len(levels),
        "nhead": int(options.pop("heads", 8)),
        "dec_n_points": int(options.pop("points", 4)),
        "dim_feedforward": int(options.pop("dim_feedforward", 1024)),
        "reg_max": int(options.pop("reg_max", 32)),
        "reg_scale": float(options.pop("reg_scale", 4.0)),
        "dn_number": int(options.pop("dn_number", 20)),
        "dn_label_noise_ratio": float(options.pop("dn_label_noise_ratio", 0.5)),
        "extra_heads": bool(options.pop("extra_heads", True)),
        "learnable_tgt_init": bool(options.pop("learnable_tgt_init", True)),
        "activation_checkpointing": bool(options.pop("activation_checkpointing", False)),
        "oks_sigmas": getattr(args, "keypoint_oks_sigmas", None),
    }
    for key in ("spawn_topk", "spawn_topk_eval", "ddq", "ddq_dense_topk", "ddq_iou_threshold", "ddq_mode"):
        if key in options:
            kwargs[key] = options.pop(key)
    if options:
        raise ValueError(f"unknown detrpose_v2 options: {sorted(options)}")
    return kwargs


#: Functional activation per name accepted by the transformer layers.
_ACTIVATION_FNS: dict[str, Callable[[Tensor], Tensor]] = {"relu": F.relu, "gelu": F.gelu, "glu": F.glu}


def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    """Return an activation function given a string."""
    try:
        return _ACTIVATION_FNS[activation]
    except KeyError:
        raise RuntimeError(f"activation should be one of {tuple(_ACTIVATION_FNS)}, not {activation}.") from None
