# ------------------------------------------------------------------------
# COMET3D: DINOv3 feature distillation into the DINOv2 backbone, weighted by GAM
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""DINOv3 distillation: teacher input size, cosine loss, GAM weight rule, and the Lightning module wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from rfdetr.training.callbacks.lr_plateau import PlateauLRScaleCallback
from rfdetr.training.dinov3_distill import (
    BlockMapCapture,
    GradientAdaptiveWeight,
    build_projectors,
    cosine_distill_loss,
    gam_update,
    grad_l1,
    teacher_input,
)
from rfdetr.training.plateau_swa import PlateauSWALambda, PlateauSWALR
from rfdetr.utilities.tensors import NestedTensor
from tests.training.test_module_model import (
    _base_model_config,
    _base_train_config,
    _fake_criterion,
    _fake_postprocess,
)

STUDENT_DIM = 6
TEACHER_DIM = 10
BLOCKS = [2, 5, 8, 11]  # RFDETRBaseConfig default out_feature_indexes


class StandInEncoder(nn.Module):
    """Stand-in for the DINOv2 encoder: one map per block, a 1x1 convolution of the image pooled by the patch size.

    Examples:
        >>> [m.shape for m in StandInEncoder(patch=4, blocks=2)(torch.zeros(1, 3, 8, 8))]
        [torch.Size([1, 6, 2, 2]), torch.Size([1, 6, 2, 2])]
    """

    def __init__(self, patch: int, blocks: int) -> None:
        super().__init__()
        self.patch = patch
        self.convs = nn.ModuleList(nn.Conv2d(3, STUDENT_DIM, 1) for _ in range(blocks))
        self._out_feature_channels = [STUDENT_DIM] * blocks

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return the block maps."""
        pooled = nn.functional.avg_pool2d(x, self.patch)
        return [conv(pooled) for conv in self.convs]


class StandInBackbone(nn.Module):
    """``backbone[0]``: holds the encoder.

    Examples:
        >>> StandInBackbone(4, 2).encoder.patch
        4
    """

    def __init__(self, patch: int, blocks: int) -> None:
        super().__init__()
        self.encoder = StandInEncoder(patch, blocks)


def stand_in_model(patch: int) -> nn.Module:
    """A model with ``backbone[0].encoder`` and one parameter outside the backbone.

    Examples:
        >>> sorted({n.split(".")[0] for n, _ in stand_in_model(4).named_parameters()})
        ['backbone', 'transformer']
    """
    torch.manual_seed(0)
    model = nn.Module()
    model.backbone = nn.ModuleList([StandInBackbone(patch, len(BLOCKS))])
    model.transformer = nn.Linear(2, 2)
    return model


class StandInTeacher(nn.Module):
    """Stand-in for ``DINOv3ViTBackbone``: patch 16, one map per block, ``config.hidden_size``.

    Examples:
        >>> [tuple(m.shape) for m in StandInTeacher()(torch.zeros(1, 3, 32, 32)).feature_maps]
        [(1, 10, 2, 2), (1, 10, 2, 2), (1, 10, 2, 2), (1, 10, 2, 2)]
    """

    def __init__(self, blocks: int = len(BLOCKS)) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=TEACHER_DIM)
        self.convs = nn.ModuleList(nn.Conv2d(3, TEACHER_DIM, 1) for _ in range(blocks))
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        """Return ``feature_maps``."""
        pooled = nn.functional.avg_pool2d(x, 16)
        return SimpleNamespace(feature_maps=tuple(conv(pooled) for conv in self.convs))


def build_module(tmp_path, **train_overrides):
    """An ``RFDETRModelModule`` with the stand-in model and teacher, DINOv3 distillation on.

    Examples:
        Needs the pytest ``tmp_path`` fixture; exercised by the tests below.
        >>> build_module(tmp_path).dinov3_distill_projectors[0].out_features  # doctest: +SKIP
        10
    """
    mc = _base_model_config(use_grouppose_keypoints=True, num_keypoints_per_class=[17])
    overrides = dict(dinov3_distill_teacher="stand-in", dinov3_distill_start_epoch=2)
    overrides.update(train_overrides)
    tc = _base_train_config(tmp_path, **overrides)
    model = stand_in_model(mc.patch_size)
    blocks = tc.dinov3_distill_blocks or BLOCKS
    with (
        patch("rfdetr.training.module_model.build_model_from_config", return_value=model),
        patch(
            "rfdetr.training.module_model.build_dinov3_teacher", return_value=StandInTeacher(len(blocks))
        ) as build_teacher,
        patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(_fake_criterion(), _fake_postprocess()),
        ),
    ):
        from rfdetr.training.module_model import RFDETRModelModule

        module = RFDETRModelModule(mc, tc)
    build_teacher.assert_called_once_with("stand-in", blocks)
    return module


def attach_trainer(module, epoch: int, callbacks=(), schedulers=()) -> None:
    """Attach a stand-in trainer (epoch, callbacks, LR schedulers, fp32 precision) to ``module``.

    Examples:
        >>> holder = SimpleNamespace()
        >>> attach_trainer(holder, 3)
        >>> holder._trainer.current_epoch, holder._trainer.world_size
        (3, 1)
    """
    module._trainer = SimpleNamespace(
        current_epoch=epoch,
        callbacks=list(callbacks),
        lr_scheduler_configs=[SimpleNamespace(scheduler=s) for s in schedulers],
        world_size=1,
        strategy=None,
        precision="32-true",
    )


class TestTeacherInput:
    """The teacher's grid equals the model's: sides scaled by 16 / patch size."""

    @pytest.mark.parametrize(("side", "expected"), [(672, 896), (576, 768), (792, 1056)])
    def test_side_for_patch_12(self, side: int, expected: int) -> None:
        assert teacher_input(torch.zeros(1, 3, side, side), 12).shape[-2:] == (expected, expected)

    def test_side_not_multiple_of_patch_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="multiple of the patch size"):
            teacher_input(torch.zeros(1, 3, 670, 672), 12)


class TestCosineDistillLoss:
    """Mean over maps and positions of 1 - cosine(projected model token, teacher token)."""

    def test_zero_for_same_direction(self) -> None:
        x = torch.rand(2, 4, 3, 3) + 0.1
        loss = cosine_distill_loss([x, x], [5 * x, x], nn.ModuleList([nn.Identity(), nn.Identity()]))
        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_two_for_opposite_direction(self) -> None:
        x = torch.rand(2, 4, 3, 3) + 0.1
        assert float(cosine_distill_loss([x], [-x], nn.ModuleList([nn.Identity()]))) == pytest.approx(2.0)

    def test_maps_are_averaged(self) -> None:
        x = torch.rand(1, 4, 2, 2) + 0.1
        identity = nn.ModuleList([nn.Identity(), nn.Identity()])
        assert float(cosine_distill_loss([x, x], [x, -x], identity)) == pytest.approx(1.0)

    def test_teacher_is_resized_to_the_model_grid(self) -> None:
        x = torch.ones(1, 4, 2, 2)
        loss = cosine_distill_loss([x], [torch.ones(1, 4, 5, 5)], nn.ModuleList([nn.Identity()]))
        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_gradient_reaches_model_and_projector(self) -> None:
        student = torch.rand(1, STUDENT_DIM, 2, 2, requires_grad=True)
        projectors = build_projectors(STUDENT_DIM, TEACHER_DIM, 1)
        cosine_distill_loss([student], [torch.rand(1, TEACHER_DIM, 2, 2)], projectors).backward()
        assert student.grad is not None and projectors[0].weight.grad is not None

    def test_different_counts_are_an_error(self) -> None:
        x = torch.rand(1, 4, 2, 2)
        with pytest.raises(ValueError, match="2 model maps, 1 teacher maps"):
            cosine_distill_loss([x, x], [x], nn.ModuleList([nn.Identity(), nn.Identity()]))


class TestGamUpdate:
    """RT-DETRv4's epoch-end rule (det_solver.py)."""

    def test_inside_band_keeps_weight(self) -> None:
        assert gam_update(15.0, 1.95, 2.0, 0.1, 15.0) == (15.0, "unchanged")

    def test_below_band_raises_weight_to_upper_bound_odds(self) -> None:
        weight, reason = gam_update(15.0, 1.0, 2.0, 0.1, 15.0)
        assert (weight, reason) == (pytest.approx(15.0 * 0.021 * 0.99 / (0.01 * 0.979)), "adjusted_to_2.10%")

    def test_above_band_lowers_weight_to_lower_bound_odds(self) -> None:
        weight, reason = gam_update(15.0, 4.0, 2.0, 0.1, 15.0)
        assert (weight, reason) == (pytest.approx(15.0 * 0.019 * 0.96 / (0.04 * 0.981)), "adjusted_to_1.90%")

    def test_rise_is_held_at_ten_times(self) -> None:
        assert gam_update(15.0, 0.01, 2.0, 0.1, 15.0)[0] == pytest.approx(150.0)

    def test_fall_is_held_at_a_tenth(self) -> None:
        assert gam_update(15.0, 90.0, 2.0, 0.1, 15.0)[0] == pytest.approx(1.5)

    def test_zero_share_resets_to_default(self) -> None:
        assert gam_update(40.0, 0.0, 2.0, 0.1, 15.0) == (15.0, "reset_to_default_zero_grad")


class TestGradientAdaptiveWeight:
    """Per-step shares averaged over the epoch; the weight moves only when asked and enabled."""

    def test_epoch_share_is_mean_of_step_shares(self) -> None:
        gam = GradientAdaptiveWeight(15.0, 2.0, 0.1)
        gam.record(torch.tensor(1.0), torch.tensor(100.0))
        gam.record(torch.tensor(3.0), torch.tensor(100.0))
        assert gam.epoch_share() == pytest.approx(2.0)

    def test_no_update_keeps_weight_and_clears(self) -> None:
        gam = GradientAdaptiveWeight(15.0, 2.0, 0.1)
        gam.record(torch.tensor(1.0), torch.tensor(100.0))
        assert gam.end_epoch(update=False) == (1.0, 15.0, "not_updated")
        assert (gam.weight, gam.epoch_share()) == (15.0, 0.0)

    def test_disabled_keeps_weight(self) -> None:
        gam = GradientAdaptiveWeight(15.0, 2.0, 0.1, enabled=False)
        gam.record(torch.tensor(1.0), torch.tensor(100.0))
        gam.end_epoch(update=True)
        assert gam.weight == 15.0

    def test_state_round_trip(self) -> None:
        gam = GradientAdaptiveWeight(15.0, 2.0, 0.1)
        gam.load_state_dict({"weight": 7.5})
        assert gam.state_dict() == {"weight": 7.5}

    def test_invalid_stored_weight_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="invalid stored weight"):
            GradientAdaptiveWeight(15.0, 2.0, 0.1).load_state_dict({"weight": float("nan")})


class TestGradL1:
    """Sum of absolute gradients; parameters without a gradient count 0."""

    def test_sum_of_absolute_gradients(self) -> None:
        a, b, c = (nn.Parameter(torch.zeros(2)) for _ in range(3))
        a.grad, b.grad = torch.tensor([1.0, -2.0]), torch.tensor([-3.0, 0.5])
        assert float(grad_l1([a, b, c])) == pytest.approx(6.5)

    def test_no_gradient_is_zero(self) -> None:
        assert float(grad_l1([nn.Parameter(torch.zeros(2))])) == 0.0


class TestBlockMapCapture:
    """The encoder maps are kept only while enabled, and handed out once."""

    def test_disabled_keeps_nothing(self) -> None:
        model = stand_in_model(4)
        capture = BlockMapCapture(model)
        model.backbone[0].encoder(torch.zeros(1, 3, 8, 8))
        assert capture.take() is None

    def test_enabled_keeps_the_maps_once(self) -> None:
        model = stand_in_model(4)
        capture = BlockMapCapture(model)
        capture.enabled = True
        model.backbone[0].encoder(torch.zeros(1, 3, 8, 8))
        assert len(capture.take()) == len(BLOCKS) and capture.take() is None


class TestModuleWiring:
    """RFDETRModelModule with dinov3_distill_teacher set."""

    def test_projectors_are_trained_but_not_part_of_the_model(self, tmp_path) -> None:
        module = build_module(tmp_path)
        projector_ids = {id(p) for p in module.dinov3_distill_projectors.parameters()}
        assert projector_ids <= {id(p) for p in module.parameters()}
        assert not projector_ids & {id(p) for p in module.model.parameters()}

    def test_projector_shapes(self, tmp_path) -> None:
        module = build_module(tmp_path)
        shapes = [tuple(p.weight.shape) for p in module.dinov3_distill_projectors]
        assert shapes == [(TEACHER_DIM, STUDENT_DIM)] * len(BLOCKS)

    def test_teacher_is_not_a_submodule(self, tmp_path) -> None:
        module = build_module(tmp_path)
        teacher_ids = {id(p) for p in module._dinov3_teacher[0].parameters()}
        assert not teacher_ids & {id(p) for p in module.parameters()}

    def test_starting_weight(self, tmp_path) -> None:
        assert build_module(tmp_path, dinov3_distill_weight=15.0)._dinov3_gam.weight == 15.0

    @pytest.mark.parametrize(("epoch", "active"), [(1, False), (2, True), (5, True)])
    def test_active_from_start_epoch(self, tmp_path, epoch: int, active: bool) -> None:
        module = build_module(tmp_path)
        attach_trainer(module, epoch)
        assert module._dinov3_distill_active() is active

    def test_loss_of_one_step_has_gradient_to_encoder_and_projectors(self, tmp_path) -> None:
        module = build_module(tmp_path)
        patch_size = module.model_config.patch_size
        samples = NestedTensor(torch.rand(2, 3, 4 * patch_size, 4 * patch_size), None)
        module._dinov3_capture.enabled = True
        module.model.backbone[0].encoder(samples.tensors)
        with patch.object(module, "log"):
            loss = module._dinov3_distill_loss(samples, 0, 2)
        loss.backward()
        assert module.model.backbone[0].encoder.convs[0].weight.grad is not None
        assert module.dinov3_distill_projectors[0].weight.grad is not None
        assert module._dinov3_capture.enabled is False

    def test_last_block_only_has_one_projector(self, tmp_path) -> None:
        module = build_module(tmp_path, dinov3_distill_blocks=[BLOCKS[-1]])
        assert len(module.dinov3_distill_projectors) == 1

    def test_last_block_only_trains_through_the_last_map(self, tmp_path) -> None:
        module = build_module(tmp_path, dinov3_distill_blocks=[BLOCKS[-1]])
        patch_size = module.model_config.patch_size
        samples = NestedTensor(torch.rand(2, 3, 4 * patch_size, 4 * patch_size), None)
        module._dinov3_capture.enabled = True
        module.model.backbone[0].encoder(samples.tensors)
        with patch.object(module, "log"):
            module._dinov3_distill_loss(samples, 0, 2).backward()
        convs = module.model.backbone[0].encoder.convs
        assert convs[-1].weight.grad is not None and convs[0].weight.grad is None

    def test_block_outside_out_feature_indexes_is_an_error(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="not in out_feature_indexes"):
            build_module(tmp_path, dinov3_distill_blocks=[BLOCKS[-1] + 1])

    def test_loss_without_captured_maps_is_an_error(self, tmp_path) -> None:
        module = build_module(tmp_path)
        samples = NestedTensor(torch.rand(1, 3, 32, 32), None)
        with pytest.raises(RuntimeError, match="produced no maps"):
            module._dinov3_distill_loss(samples, 0, 1)

    def test_grad_share_counts_encoder_against_all(self, tmp_path) -> None:
        module = build_module(tmp_path)
        for p in module.model.parameters():
            p.grad = torch.zeros_like(p)
        for p in module.dinov3_distill_projectors.parameters():
            p.grad = torch.zeros_like(p)
        encoder_weight = module.model.backbone[0].encoder.convs[0].weight
        encoder_weight.grad.view(-1)[0] = 1.0
        module.model.transformer.weight.grad.view(-1)[0] = 2.0
        module.dinov3_distill_projectors[0].weight.grad.view(-1)[0] = 1.0
        module._record_dinov3_grad_share()
        assert module._dinov3_gam.epoch_share() == pytest.approx(25.0)

    def test_epoch_end_updates_weight_in_distillation_epoch(self, tmp_path) -> None:
        module = build_module(tmp_path)
        attach_trainer(module, 2)
        module._dinov3_gam.record(torch.tensor(1.0), torch.tensor(100.0))
        with patch.object(module, "log"):
            module._end_dinov3_gam_epoch()
        assert module._dinov3_gam.weight == pytest.approx(15.0 * 0.021 * 0.99 / (0.01 * 0.979))

    def test_epoch_end_keeps_weight_before_distillation(self, tmp_path) -> None:
        module = build_module(tmp_path)
        attach_trainer(module, 1)
        module._dinov3_gam.record(torch.tensor(1.0), torch.tensor(100.0))
        with patch.object(module, "log"):
            module._end_dinov3_gam_epoch()
        assert module._dinov3_gam.weight == 15.0

    def test_checkpoint_round_trip_of_weight(self, tmp_path) -> None:
        module = build_module(tmp_path)
        module._dinov3_gam.weight = 7.25
        checkpoint: dict = {}
        module.on_save_checkpoint(checkpoint)
        resumed = build_module(tmp_path)
        attach_trainer(resumed, 2)
        resumed.on_load_checkpoint(checkpoint)
        assert resumed._dinov3_gam.weight == 7.25

    def test_plateau_swa_restarts_at_start_epoch(self, tmp_path) -> None:
        module = build_module(tmp_path)
        callback = PlateauLRScaleCallback("val/x", patience=2)
        callback.best, callback.wait = 0.6, 1
        optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
        swa_lambda = PlateauSWALambda(warmup_steps=0, cycle_steps=10, min_factor=0.01, swa_at_switch=False)
        scheduler = PlateauSWALR(optimizer, lr_lambda=swa_lambda)
        swa_lambda.cut(0.1)
        scheduler.refresh()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
        attach_trainer(module, 2, callbacks=[callback], schedulers=[scheduler])
        module.on_train_epoch_start()
        assert (callback.best, callback.wait, swa_lambda.factor, swa_lambda.cuts) == (-math.inf, 0, 1.0, 0)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0)

    def test_plateau_swa_untouched_after_start_epoch(self, tmp_path) -> None:
        module = build_module(tmp_path)
        callback = PlateauLRScaleCallback("val/x", patience=2)
        callback.best, callback.wait = 0.6, 1
        attach_trainer(module, 3, callbacks=[callback])
        module.on_train_epoch_start()
        assert (callback.best, callback.wait) == (0.6, 1)


def test_keep_keypoint_precision_skips_the_reset_after_pretrained_load(tmp_path) -> None:
    """With keep_keypoint_precision the loaded Gaussian precision rows stay as trained."""
    from unittest.mock import MagicMock

    from tests.training.test_module_model import _fake_model

    mc = _base_model_config(
        pretrain_weights="/fake/keypoint.pth", use_grouppose_keypoints=True, num_keypoints_per_class=[17]
    )
    tc = _base_train_config(tmp_path, keep_keypoint_precision=True)
    fake_model = _fake_model()
    fake_model.reset_keypoint_gaussian_parameters = MagicMock()
    with (
        patch("rfdetr.training.module_model.build_model_from_config", return_value=fake_model),
        patch("rfdetr.training.module_model.load_pretrain_weights"),
        patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(_fake_criterion(), _fake_postprocess()),
        ),
    ):
        from rfdetr.training.module_model import RFDETRModelModule

        RFDETRModelModule(mc, tc)
    fake_model.reset_keypoint_gaussian_parameters.assert_not_called()
