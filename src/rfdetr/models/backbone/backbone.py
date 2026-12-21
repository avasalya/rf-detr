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
# Copied from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
"""Backbone modules."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.models.backbone.base import BackboneBase
from rfdetr.models.backbone.dinov2 import DinoV2
from rfdetr.models.backbone.dinov3_convnext import (
    CONVNEXT_ENCODER_PREFIX,
    DinoV3ConvNeXt,
    StageProjector,
    convnext_param_groups,
    is_convnext_encoder,
    level_to_stage,
)
from rfdetr.models.backbone.dinov3_vit import VIT_ENCODER_PREFIX, DinoV3ViT, is_dinov3_vit_encoder
from rfdetr.models.backbone.hgnetv2 import (
    HGNETV2_ENCODER_PREFIX,
    HGNetV2,
    HybridEncoderProjector,
    HybridKeypointProjector,
    hgnetv2_level_to_stage,
    hgnetv2_param_groups,
    is_hgnetv2_encoder,
    load_detrpose_weights,
)
from rfdetr.models.backbone.projector import MultiScaleProjector
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import NestedTensor

logger = get_logger()

__all__ = ["Backbone"]


class Backbone(BackboneBase):
    """backbone.

    With ``keep_last_encoder_map`` set, every forward also keeps the encoder's last output map (``[B, C, h, w]``, the
    last of ``out_feature_indexes``) for one read through ``pop_last_encoder_map``: the keypoint fine map builds
    AnyUp's keys from it (``keypoint_fine_anyup_keys="encoder"``).
    """

    keep_last_encoder_map: bool = False
    last_encoder_map: Tensor | None = None

    def __init__(
        self,
        name: str,
        pretrained_encoder: str | None = None,
        window_block_indexes: list[int] | None = None,
        drop_path: float = 0.0,
        out_channels: int = 256,
        out_feature_indexes: list[int] | None = None,
        projector_scale: list[str] | None = None,
        use_cls_token: bool = False,
        freeze_encoder: bool = False,
        layer_norm: bool = False,
        target_shape: tuple[int, int] = (640, 640),
        rms_norm: bool = False,
        backbone_lora: bool = False,
        gradient_checkpointing: bool = False,
        load_dinov2_weights: bool = True,
        patch_size: int = 14,
        num_windows: int = 4,
        positional_encoding_size: int = 0,
        dual_projector: bool = False,
        cross_attn_projector_scale: list[str] | None = None,
        load_encoder_weights: bool = False,
    ) -> None:
        super().__init__()
        self.projector_scale = projector_scale
        assert self.projector_scale is not None and len(self.projector_scale) > 0
        assert sorted(self.projector_scale) == self.projector_scale, (
            "only support projector scale P3/P4/P5 in ascending order."
        )
        # The second projector may use its own levels (detrpose_v2: P3/P4/P5 for the pose stream only).
        cross_attn_scale = cross_attn_projector_scale or self.projector_scale
        assert sorted(cross_attn_scale) == list(cross_attn_scale), "cross_attn_projector_scale must be ascending."
        self.encoder: DinoV2 | DinoV3ConvNeXt | DinoV3ViT | HGNetV2
        self.projector: MultiScaleProjector | StageProjector | HybridEncoderProjector
        self.cross_attn_projector: MultiScaleProjector | StageProjector | HybridKeypointProjector | None

        if is_hgnetv2_encoder(name):
            # HGNetV2 + the DETRPose hybrid encoder as projector (P3/P4/P5 <- stages 1/2/3), see hgnetv2.py.
            # out_feature_indexes are HGNetV2 stage indices here. pretrained_encoder: a DETRPose checkpoint whose
            # backbone and hybrid encoder are loaded (the released DETRPose-L one); None = the weights come from an
            # RF-DETR checkpoint. dual_projector: keypoint maps of their own (HybridKeypointProjector, on the hybrid
            # encoder's outputs at the cross_attn_projector_scale levels), the counterpart of the DINOv2 models'
            # second projector.
            unknown = sorted(set(cross_attn_scale) - set(self.projector_scale))
            if dual_projector and unknown:
                raise ValueError(f"HGNetV2 backbone: keypoint map levels {unknown} are not hybrid encoder outputs")
            needed = sorted({hgnetv2_level_to_stage(level) for level in self.projector_scale})
            out_stages = sorted(out_feature_indexes) if out_feature_indexes else needed
            missing = set(needed) - set(out_stages)
            assert not missing, f"out_feature_indexes {out_stages} lack HGNetV2 stages {sorted(missing)}."
            self.encoder = HGNetV2(
                size=name[len(HGNETV2_ENCODER_PREFIX) :],
                out_stages=out_stages,
                gradient_checkpointing=gradient_checkpointing,
            )
            self.projector = HybridEncoderProjector(
                self.encoder._out_feature_channels, out_stages, list(self.projector_scale), out_channels
            )
            self.cross_attn_projector = (
                HybridKeypointProjector(out_channels, [list(self.projector_scale).index(lv) for lv in cross_attn_scale])
                if dual_projector
                else None
            )
            if pretrained_encoder:
                load_detrpose_weights(self.encoder, self.projector, pretrained_encoder)
            if freeze_encoder:
                for param in self.encoder.parameters():
                    param.requires_grad = False
            self._export = False
            return

        if is_convnext_encoder(name):
            # DINOv3 ConvNeXt: one stage per pyramid level (P3/P4/P5 <- stages 1/2/3), see dinov3_convnext.py.
            # out_feature_indexes are ConvNeXt stage indices here. The hub weights load when no RF-DETR checkpoint
            # will fill the encoder, or when load_encoder_weights asks for them (warm start from another backbone).
            levels = list(self.projector_scale) + (list(cross_attn_scale) if dual_projector else [])
            needed = sorted({level_to_stage(level) for level in levels})
            out_stages = sorted(out_feature_indexes) if out_feature_indexes else needed
            missing = set(needed) - set(out_stages)
            assert not missing, f"out_feature_indexes {out_stages} lack ConvNeXt stages {sorted(missing)}."
            self.encoder = DinoV3ConvNeXt(
                size=name[len(CONVNEXT_ENCODER_PREFIX) :],
                out_stages=out_stages,
                load_weights=load_dinov2_weights or load_encoder_weights,
                drop_path_rate=drop_path,
                gradient_checkpointing=gradient_checkpointing,
            )
            if freeze_encoder:
                for param in self.encoder.parameters():
                    param.requires_grad = False
            channels = self.encoder._out_feature_channels
            self.projector = StageProjector(
                channels, out_stages, list(self.projector_scale), out_channels, layer_norm, rms_norm
            )
            self.cross_attn_projector = (
                StageProjector(channels, out_stages, list(cross_attn_scale), out_channels, layer_norm, rms_norm)
                if dual_projector
                else None
            )
            self._export = False
            return

        if is_dinov3_vit_encoder(name):
            # DINOv3 ViT: one stride-16 map per out_feature_indexes entry, read by the same projector as DINOv2. The
            # hub weights load when no RF-DETR checkpoint will fill the encoder, or when load_encoder_weights asks
            # for them (warm start from a checkpoint with another backbone).
            self.encoder = DinoV3ViT(
                size=name[len(VIT_ENCODER_PREFIX) :],
                out_feature_indexes=out_feature_indexes,
                load_weights=load_dinov2_weights or load_encoder_weights,
                patch_size=patch_size,
                num_windows=num_windows,
                window_block_indexes=window_block_indexes,
                drop_path_rate=drop_path,
                gradient_checkpointing=gradient_checkpointing,
                shape=target_shape,
            )
        else:
            # an example name here would be "dinov2_base" or "dinov2_registers_windowed_base"
            # if "registers" is in the name, then use_registers is set to True, otherwise it is set to False
            # similarly, if "windowed" is in the name, then use_windowed_attn is set to True, otherwise it is set to
            # False
            # the last part of the name should be the size
            # and the start should be dinov2
            name_parts = name.split("_")
            assert name_parts[0] == "dinov2"
            # name_parts[-1]
            use_registers = False
            if "registers" in name_parts:
                use_registers = True
                name_parts.remove("registers")
            use_windowed_attn = False
            if "windowed" in name_parts:
                use_windowed_attn = True
                name_parts.remove("windowed")
            assert len(name_parts) == 2, (
                "name should be dinov2, then either registers, windowed, both, or none, then the size"
            )
            self.encoder = DinoV2(
                size=name_parts[-1],
                out_feature_indexes=out_feature_indexes,
                shape=target_shape,
                use_registers=use_registers,
                use_windowed_attn=use_windowed_attn,
                gradient_checkpointing=gradient_checkpointing,
                load_dinov2_weights=load_dinov2_weights,
                patch_size=patch_size,
                num_windows=num_windows,
                positional_encoding_size=positional_encoding_size,
                drop_path_rate=drop_path,
                window_block_indexes=window_block_indexes,
            )
        # build encoder + projector as backbone module
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        level2scalefactor = dict(P3=2.0, P4=1.0, P5=0.5)
        scale_factors = [level2scalefactor[lvl] for lvl in self.projector_scale]

        self.projector = MultiScaleProjector(
            in_channels=self.encoder._out_feature_channels,
            out_channels=out_channels,
            scale_factors=scale_factors,
            layer_norm=layer_norm,
            rms_norm=rms_norm,
        )
        self.cross_attn_projector = (
            MultiScaleProjector(
                in_channels=self.encoder._out_feature_channels,
                out_channels=out_channels,
                scale_factors=[level2scalefactor[lvl] for lvl in cross_attn_scale],
                layer_norm=layer_norm,
                rms_norm=rms_norm,
            )
            if dual_projector
            else None
        )

        self._export = False

    def export(self) -> None:
        self._export = True
        self._forward_origin = self.forward
        self.forward = self.forward_export  # type: ignore[method-assign,assignment]

        if not hasattr(self.encoder, "merge_and_unload"):
            return

        try:
            from peft import PeftModel
        except ModuleNotFoundError:
            logger.warning("peft is not installed; skipping LoRA weight merging during export.")
            return
        except ImportError as exc:
            logger.warning("Failed to import PeftModel from peft during export: %s", exc)
            raise

        if isinstance(self.encoder, PeftModel):
            logger.info("Merging and unloading LoRA weights")
            self.encoder = self.encoder.merge_and_unload()

    def pop_last_encoder_map(self) -> Tensor:
        """The encoder's last map of the latest forward, cleared so no later step reads it (or keeps it alive)."""
        if self.last_encoder_map is None:
            raise RuntimeError("backbone: no encoder map kept; set keep_last_encoder_map and run forward first")
        last, self.last_encoder_map = self.last_encoder_map, None
        return last

    @staticmethod
    def _level_mask(tensor_list: NestedTensor, feat: Tensor) -> Tensor:
        """Downsample the batch padding mask onto *feat*'s spatial grid.

        Args:
            tensor_list: Batch whose ``mask`` marks padded input pixels.
            feat: Feature map (B, C, H, W) whose grid the mask is resampled onto.

        Returns:
            Boolean mask of shape (B, H, W), True on padded positions.
        """
        if tensor_list.no_padding:
            # Nearest-neighbour resampling of an all-False mask is all-False at every output
            # size, so the interpolation below is a constant of ``feat``'s shape here. Same
            # substitution ``forward_export`` already makes under its no-padding assumption.
            batch, _, height, width = feat.shape
            return torch.zeros((batch, height, width), dtype=torch.bool, device=feat.device)
        m = tensor_list.mask
        assert m is not None
        return F.interpolate(m[None].float(), size=feat.shape[-2:]).to(torch.bool)[0]

    def forward(self, tensor_list: NestedTensor) -> tuple[list[NestedTensor], list[NestedTensor] | None]:
        """"""
        # (H, W, B, C)
        raw_feats = self.encoder(tensor_list.tensors)
        self.last_encoder_map = raw_feats[-1] if self.keep_last_encoder_map else None
        feats = self.projector(raw_feats)
        # x: [(B, C, H, W)]
        no_padding = tensor_list.no_padding
        out = []
        for feat in feats:
            out.append(NestedTensor(feat, self._level_mask(tensor_list, feat), no_padding))

        cross_attn_out = None
        if self.cross_attn_projector is not None:
            cross_attn_out = []
            cross_attn_feats = self.cross_attn_projector(self._cross_attn_inputs(raw_feats, feats))
            for feat in cross_attn_feats:
                cross_attn_out.append(NestedTensor(feat, self._level_mask(tensor_list, feat), no_padding))

        return out, cross_attn_out

    def _cross_attn_inputs(self, raw_feats: list[Tensor], feats: list[Tensor]) -> list[Tensor]:
        """Input of the second projector: the encoder's maps, or the first projector's (HGNetV2 keypoint map)."""
        return feats if isinstance(self.cross_attn_projector, HybridKeypointProjector) else raw_feats

    def forward_export(self, tensors: Tensor) -> tuple[list[Tensor], list[Tensor], list[Tensor] | None]:
        raw_feats = self.encoder(tensors)
        self.last_encoder_map = raw_feats[-1] if self.keep_last_encoder_map else None
        feats = self.projector(raw_feats)
        out_feats = []
        out_masks = []
        for feat in feats:
            # x: [(B, C, H, W)]
            b, _, h, w = feat.shape
            out_masks.append(torch.zeros((b, h, w), dtype=torch.bool, device=feat.device))
            out_feats.append(feat)

        cross_attn_feats = None
        if self.cross_attn_projector is not None:
            cross_attn_feats = list(self.cross_attn_projector(self._cross_attn_inputs(raw_feats, feats)))

        return out_feats, out_masks, cross_attn_feats

    def get_named_param_lr_pairs(self, args: Any, prefix: str = "backbone.0") -> dict[str, dict[str, Any]]:
        if isinstance(self.encoder, DinoV3ConvNeXt):
            return convnext_param_groups(self.encoder, args, prefix=f"{prefix}.encoder")
        if isinstance(self.encoder, HGNetV2):
            return hgnetv2_param_groups(self.encoder, args, prefix=f"{prefix}.encoder")
        num_layers = args.out_feature_indexes[-1] + 1
        backbone_key = "backbone.0.encoder"
        named_param_lr_pairs = {}
        for n, p in self.named_parameters():
            n = prefix + "." + n
            if backbone_key in n and p.requires_grad:
                lr = (
                    args.lr_encoder
                    * get_dinov2_lr_decay_rate(
                        n,
                        lr_decay_rate=args.lr_vit_layer_decay,
                        num_layers=num_layers,
                    )
                    * args.lr_component_decay**2
                )
                wd = args.weight_decay * get_dinov2_weight_decay_rate(n)
                if isinstance(self.encoder, DinoV3ViT) and "layer_scale" in n:
                    wd = 0.0  # DINOv3 ViT names its layer scale ``layer_scale<i>.lambda1`` (DINOv2: ``gamma``)
                named_param_lr_pairs[n] = {
                    "params": p,
                    "lr": lr,
                    "weight_decay": wd,
                }
        return named_param_lr_pairs


def get_dinov2_lr_decay_rate(name: str, lr_decay_rate: float = 1.0, num_layers: int = 12) -> float:
    """Calculate lr decay rate for different ViT blocks.

    Args:
        name: Parameter name.
        lr_decay_rate: Base lr decay rate.
        num_layers: Number of ViT blocks.

    Returns:
        Lr decay rate for the given parameter.
    """
    # NOTE: near-duplicate of get_vit_lr_decay_rate in training/param_groups.py (same formula,
    # different layer-key pattern: this matches ".layer.", that matches ".blocks.").
    # If updating this formula, update the sibling too.
    layer_id = num_layers + 1
    if name.startswith("backbone"):
        if "embeddings" in name:
            layer_id = 0
        elif ".layer." in name and ".residual." not in name:
            layer_id = int(name[name.find(".layer.") :].split(".")[2]) + 1
    return lr_decay_rate ** (num_layers + 1 - layer_id)


def get_dinov2_weight_decay_rate(name: str, weight_decay_rate: float = 1.0) -> float:
    if (
        ("gamma" in name)
        or ("pos_embed" in name)
        or ("rel_pos" in name)
        or ("bias" in name)
        or ("norm" in name)
        or ("embeddings" in name)
    ):
        weight_decay_rate = 0.0
    return weight_decay_rate
