# ------------------------------------------------------------------------
# COMET3D: DINOv3 feature distillation into the DINOv2 backbone, weighted by GAM
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""DINOv3 feature distillation: the model trains as usual and its backbone blocks also follow a frozen DINOv3 ViT.

After "RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models"
(https://arxiv.org/abs/2510.25257, code https://github.com/AIMIA-PKU/RT-DETRv4):

* Teacher: a frozen DINOv3 ViT (``TrainConfig.dinov3_distill_teacher``, a Hugging Face id). It reads the model's own
  input image resized so its patch grid equals the model's (patch 16 against the model's patch 12: 672 px -> 896 px,
  56 x 56 tokens both). RT-DETRv4 matches the grids the same way (its teacher reads the image average-pooled 2 x 2 so
  its grid equals the student's top map). The images are already normalised with the ImageNet mean and std, the
  normalisation DINOv3 expects.
* Maps: the model's DINOv2 block outputs at ``ModelConfig.out_feature_indexes`` (e.g. blocks 3, 6, 9, 12) against
  the teacher's outputs after the same block numbers, each passed through the teacher's final LayerNorm (as
  ``DINOv3ViTBackbone`` returns them; the last one is RT-DETRv4's ``x_norm_patchtokens``).
* Projectors: one linear layer per map from the model's width to the teacher's (384 -> 768), used in training only;
  they live on the Lightning module, so the exported model (``.model``) does not hold them.
* Loss: per map, the mean over positions of ``1 - cosine`` between projected model tokens and teacher tokens
  (RT-DETRv4 ``loss_distillation``); averaged over the maps.
* Weight: GAM, the gradient-guided adaptive modulation of RT-DETRv4 (``engine/solver/det_engine.py`` and
  ``det_solver.py``): every optimizer step, the share (in percent) of the L1 norm of all gradients that falls on the
  distilled module (RT-DETRv4: the AIFI encoder whose output is distilled; here: the DINOv2 encoder) is recorded;
  at the epoch end the weight moves so the mean share returns into ``[rho - delta, rho + delta]``
  (:func:`gam_update`).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, cast

import torch
import torch.nn.functional as F  # noqa: N812 -- project-conventional alias (see AGENTS.md)
from torch import Tensor, nn

#: Patch size of the released DINOv3 ViT models.
TEACHER_PATCH_SIZE = 16


def build_dinov3_teacher(model_id: str, block_indexes: list[int]) -> nn.Module:
    """Load a frozen DINOv3 ViT that returns the normalised maps after ``block_indexes``.

    Args:
        model_id: Hugging Face id (e.g. ``facebook/dinov3-vitb16-pretrain-lvd1689m``) or local directory.
        block_indexes: Block numbers (1-based) whose outputs are returned, ascending.

    Returns:
        ``DINOv3ViTBackbone`` in eval mode with ``requires_grad`` off; called on ``(B, 3, H, W)`` it returns
        ``feature_maps``, one ``(B, C, H / 16, W / 16)`` map per block.
    """
    from transformers import DINOv3ViTBackbone

    teacher = DINOv3ViTBackbone.from_pretrained(model_id, out_indices=list(block_indexes))
    teacher.eval()
    teacher.requires_grad_(False)
    return cast(nn.Module, teacher)


def teacher_input(images: Tensor, student_patch_size: int, teacher_patch_size: int = TEACHER_PATCH_SIZE) -> Tensor:
    """The model's input images resized so the teacher's patch grid equals the model's.

    Args:
        images: ``(B, 3, H, W)`` model input; ``H`` and ``W`` divisible by ``student_patch_size``.
        student_patch_size: The model's patch size.
        teacher_patch_size: The teacher's patch size.

    Returns:
        ``(B, 3, H / student_patch_size * teacher_patch_size, W / ...)`` images (bilinear).

    Raises:
        ValueError: If a side is not a multiple of ``student_patch_size``.

    Examples:
        >>> teacher_input(torch.zeros(2, 3, 672, 600), 12).shape
        torch.Size([2, 3, 896, 800])
    """
    height, width = images.shape[-2:]
    if height % student_patch_size or width % student_patch_size:
        raise ValueError(f"input {height}x{width} is not a multiple of the patch size {student_patch_size}")
    size = (height // student_patch_size * teacher_patch_size, width // student_patch_size * teacher_patch_size)
    with torch.no_grad():
        return F.interpolate(images, size=size, mode="bilinear", align_corners=False)


def build_projectors(student_dim: int, teacher_dim: int, count: int) -> nn.ModuleList:
    """One ``nn.Linear(student_dim, teacher_dim)`` per distilled map (PyTorch's default initialisation)."""
    return nn.ModuleList(nn.Linear(student_dim, teacher_dim) for _ in range(count))


def cosine_distill_loss(student_maps: list[Tensor], teacher_maps: list[Tensor], projectors: nn.ModuleList) -> Tensor:
    """Mean over the maps of the mean over positions of ``1 - cos(projector(student token), teacher token)``.

    Args:
        student_maps: ``(B, C_s, h, w)`` model maps (with gradient).
        teacher_maps: ``(B, C_t, h_t, w_t)`` teacher maps, one per model map; resized to ``(h, w)`` (bilinear) when
            the grids differ, as in RT-DETRv4.
        projectors: One ``C_s -> C_t`` linear layer per map.

    Returns:
        Scalar loss in ``[0, 2]``.

    Raises:
        ValueError: If the three lists differ in length.

    Examples:
        >>> proj = nn.ModuleList([nn.Identity()])
        >>> x = torch.rand(1, 4, 2, 2) + 0.1
        >>> abs(float(cosine_distill_loss([x], [3 * x], proj))) < 1e-6
        True
        >>> round(float(cosine_distill_loss([x], [-x], proj)), 6)
        2.0
    """
    if not (len(student_maps) == len(teacher_maps) == len(projectors)):
        raise ValueError(
            f"DINOv3 distillation: {len(student_maps)} model maps, {len(teacher_maps)} teacher maps, "
            f"{len(projectors)} projectors"
        )
    losses = []
    for student_map, teacher_map, projector in zip(student_maps, teacher_maps, projectors):
        target = teacher_map.float()
        if target.shape[-2:] != student_map.shape[-2:]:
            target = F.interpolate(target, size=student_map.shape[-2:], mode="bilinear", align_corners=False)
        projected = projector(student_map.permute(0, 2, 3, 1)).float()  # (B, h, w, C_t)
        cosine = F.cosine_similarity(projected, target.permute(0, 2, 3, 1), dim=-1)
        losses.append((1.0 - cosine).mean())
    return torch.stack(losses).mean()


class BlockMapCapture:
    """Keeps the block maps the model's DINOv2 encoder returned in its last forward pass while enabled.

    A forward hook on ``model.backbone[0].encoder``, which returns the maps after ``out_feature_indexes``.

    Examples:
        >>> class Encoder(nn.Module):
        ...     def forward(self, x):
        ...         return [x, 2 * x]
        >>> model = nn.ModuleDict({"backbone": nn.ModuleList([nn.Module()])})
        >>> model["backbone"][0].encoder = Encoder()
        >>> capture = BlockMapCapture(model)
        >>> _ = model["backbone"][0].encoder(torch.ones(1))
        >>> capture.take() is None
        True
        >>> capture.enabled = True
        >>> _ = model["backbone"][0].encoder(torch.ones(1))
        >>> [float(m) for m in capture.take()]
        [1.0, 2.0]
    """

    def __init__(self, model: nn.Module) -> None:
        self.enabled = False
        self._maps: list[Tensor] | None = None
        cast(Any, model).backbone[0].encoder.register_forward_hook(self._hook)

    def _hook(self, _module: nn.Module, _args: Any, output: Any) -> None:
        if self.enabled:
            self._maps = list(output)

    def take(self) -> list[Tensor] | None:
        """Return the maps of the last enabled forward pass (``None`` if none) and forget them."""
        maps, self._maps = self._maps, None
        return maps


def grad_l1(params: Iterable[Tensor]) -> Tensor:
    """Sum of the L1 norms of the gradients of ``params`` (those without a gradient count 0), as a float32 tensor."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.zeros((), dtype=torch.float32)
    norms = torch._foreach_norm(grads, 1)
    return torch.stack([n.float() for n in norms]).sum()


def gradient_share_percent(target_l1: Tensor, total_l1: Tensor) -> Tensor:
    """``100 * target / total``; 0 when the total is not positive or not finite (RT-DETRv4's rule).

    Examples:
        >>> float(gradient_share_percent(torch.tensor(1.0), torch.tensor(50.0)))
        2.0
        >>> float(gradient_share_percent(torch.tensor(1.0), torch.tensor(0.0)))
        0.0
    """
    valid = torch.isfinite(total_l1) & (total_l1 > 0)
    return torch.where(valid, 100.0 * target_l1 / torch.where(valid, total_l1, torch.ones_like(total_l1)), 0.0)


def gam_update(weight: float, share: float, rho: float, delta: float, default_weight: float) -> tuple[float, str]:
    """The epoch-end weight update of GAM, as in RT-DETRv4 ``det_solver.py``.

    A mean share inside ``[rho - delta, rho + delta]`` keeps the weight. Outside, the target is the nearer bound
    ``p_t`` (percent / 100) and the weight is multiplied by ``p_t (1 - p) / (p (1 - p_t))`` (at least 0.1), then held
    within ``[weight / 10, 10 weight]``. A share of 0 (no gradient seen) resets the weight to ``default_weight``.

    Args:
        weight: Current weight.
        share: Mean share of the epoch, percent.
        rho: Target share, percent.
        delta: Half width of the target band, percent.
        default_weight: The starting weight.

    Returns:
        ``(new weight, reason)``.

    Examples:
        >>> gam_update(15.0, 2.05, 2.0, 0.1, 15.0)
        (15.0, 'unchanged')
        >>> w, why = gam_update(15.0, 1.0, 2.0, 0.1, 15.0)
        >>> round(w, 4), why
        (31.8539, 'adjusted_to_2.10%')
        >>> gam_update(15.0, 0.0, 2.0, 0.1, 15.0)
        (15.0, 'reset_to_default_zero_grad')
    """
    if share < 1e-6:
        return default_weight, "reset_to_default_zero_grad"
    lower, upper = rho - delta, rho + delta
    if lower <= share <= upper or weight <= 1e-6:
        return weight, "unchanged"
    target = upper if share < lower else lower
    p_current, p_target = share / 100.0, target / 100.0
    denominator = p_current * (1.0 - p_target)
    if abs(denominator) < 1e-9:
        return weight, "unchanged"
    ratio = max(p_target * (1.0 - p_current) / denominator, 0.1)
    new_weight = min(max(weight * ratio, weight / 10.0), weight * 10.0)
    return new_weight, f"adjusted_to_{target:.2f}%"


class GradientAdaptiveWeight:
    """Holds the distillation weight and the epoch's per-step gradient shares (GAM).

    Args:
        weight: Starting weight (RT-DETRv4 ``default_weight``).
        rho: Target share of the distilled module's gradient, percent.
        delta: Half width of the target band, percent.
        enabled: False keeps the weight fixed (the shares are still recorded and logged).

    Examples:
        >>> gam = GradientAdaptiveWeight(15.0, 2.0, 0.1)
        >>> gam.record(torch.tensor(1.0), torch.tensor(100.0)); gam.record(torch.tensor(1.0), torch.tensor(100.0))
        >>> gam.epoch_share()
        1.0
        >>> share, before, reason = gam.end_epoch(update=True)
        >>> share, before, round(gam.weight, 4), reason
        (1.0, 15.0, 31.8539, 'adjusted_to_2.10%')
        >>> gam.epoch_share()
        0.0
    """

    def __init__(self, weight: float, rho: float, delta: float, enabled: bool = True) -> None:
        self.default_weight = float(weight)
        self.weight = float(weight)
        self.rho = float(rho)
        self.delta = float(delta)
        self.enabled = bool(enabled)
        self._share_sum: Tensor | None = None
        self._steps = 0

    def record(self, target_l1: Tensor, total_l1: Tensor) -> None:
        """Add one optimizer step's share (kept on the gradients' device; no host sync)."""
        share = gradient_share_percent(target_l1.float(), total_l1.float()).detach()
        self._share_sum = share if self._share_sum is None else self._share_sum + share
        self._steps += 1

    def epoch_share(self) -> float:
        """Mean share of the recorded steps, percent (0 if none)."""
        if self._share_sum is None or self._steps == 0:
            return 0.0
        return float(self._share_sum) / self._steps

    def end_epoch(self, update: bool) -> tuple[float, float, str]:
        """Close the epoch: update the weight when ``update`` and GAM is enabled, then clear the shares.

        Returns:
            ``(mean share, weight before, reason)``.
        """
        share = self.epoch_share()
        before = self.weight
        reason = "not_updated"
        if update and self.enabled:
            self.weight, reason = gam_update(self.weight, share, self.rho, self.delta, self.default_weight)
        self._share_sum, self._steps = None, 0
        return share, before, reason

    def state_dict(self) -> dict[str, float]:
        """The weight, for the Lightning checkpoint."""
        return {"weight": self.weight}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the weight of a resumed run."""
        weight = float(state.get("weight", self.weight))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"DINOv3 distillation: invalid stored weight {weight}")
        self.weight = weight
