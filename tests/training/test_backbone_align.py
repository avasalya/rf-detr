# ------------------------------------------------------------------------
# COMET3D: align a new backbone to the feature maps of the backbone a trained decoder was trained on
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Backbone alignment: frozen teacher from a checkpoint, L2 loss between backbone maps, the rest of the model frozen."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models import build_model
from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersBackbone
from rfdetr.models.backbone.projector import LayerNorm
from rfdetr.training.backbone_align import (
    _map_losses,
    _worst_token_losses,
    backbone_align_loss,
    backbone_align_terms,
    build_align_teacher,
    calibrate_output_norms,
    freeze_all_but_backbone,
    teacher_backbone_state,
)
from rfdetr.utilities.tensors import NestedTensor


class MapBackbone(nn.Module):
    """Stand-in for ``Backbone``: one 1x1 convolution per projector, maps pooled to ``grid`` x ``grid``.

    Examples:
        >>> maps, cross = MapBackbone(grid=4, second=True)(NestedTensor(torch.zeros(2, 3, 8, 8), None, True))
        >>> maps[0].tensors.shape, cross[0].tensors.shape
        (torch.Size([2, 5, 4, 4]), torch.Size([2, 5, 4, 4]))
    """

    def __init__(self, grid: int, second: bool) -> None:
        super().__init__()
        self.grid = grid
        self.projector = nn.Conv2d(3, 5, 1)
        self.cross_attn_projector = nn.Conv2d(3, 5, 1) if second else None

    def forward(self, samples: NestedTensor) -> tuple[list[NestedTensor], list[NestedTensor] | None]:
        """Return the projector maps and, with a second projector, its maps."""
        pooled = nn.functional.adaptive_avg_pool2d(samples.tensors, self.grid)
        maps = [NestedTensor(self.projector(pooled), None, True)]
        if self.cross_attn_projector is None:
            return maps, None
        return maps, [NestedTensor(self.cross_attn_projector(pooled), None, True)]


def stand_in_model(grid: int, second: bool = True) -> nn.Module:
    """A model with ``backbone[0]`` (a :class:`MapBackbone`) and one parameter outside the backbone.

    Examples:
        >>> sorted({name.split(".")[0] for name, _ in stand_in_model(4).named_parameters()})
        ['backbone', 'transformer']
    """
    return nn.ModuleDict({"backbone": nn.Sequential(MapBackbone(grid, second)), "transformer": nn.Linear(2, 2)})


def images() -> NestedTensor:
    """A fixed batch of two 24x24 images without padding.

    Examples:
        >>> images().tensors.shape
        torch.Size([2, 3, 24, 24])
    """
    generator = torch.Generator().manual_seed(0)
    return NestedTensor(torch.rand(2, 3, 24, 24, generator=generator), None, True)


class TestTeacherBackboneState:
    """The teacher's weights are the checkpoint's ``backbone.*`` entries."""

    def test_reads_rfdetr_checkpoint(self) -> None:
        state = teacher_backbone_state({"model": {"backbone.0.encoder.w": 1, "transformer.w": 2}})

        assert state == {"0.encoder.w": 1}

    def test_reads_lightning_checkpoint(self) -> None:
        state = teacher_backbone_state({"state_dict": {"model.backbone.0.projector.w": 1, "model.class_embed.w": 2}})

        assert state == {"0.projector.w": 1}

    def test_checkpoint_without_backbone_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="no backbone"):
            teacher_backbone_state({"model": {"transformer.w": 2}})


class TestFreezeAllButBackbone:
    """Only backbone parameters stay trainable."""

    def test_freezes_everything_outside_the_backbone(self) -> None:
        model = stand_in_model(4)

        trainable = freeze_all_but_backbone(model)

        names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        assert trainable == len(names) == 4
        assert all(name.startswith("backbone.") for name in names)

    def test_frozen_backbone_is_an_error(self) -> None:
        model = stand_in_model(4)
        model.requires_grad_(False)

        with pytest.raises(ValueError, match="trainable backbone"):
            freeze_all_but_backbone(model)


class TestBackboneAlignLoss:
    """L2 between the student's maps and the teacher's, resized to the student's grid."""

    def test_zero_for_identical_backbones(self) -> None:
        model = stand_in_model(4)
        teacher = stand_in_model(4)["backbone"]
        teacher.load_state_dict(model["backbone"].state_dict())

        loss = backbone_align_loss(model, teacher, images())

        assert float(loss) == pytest.approx(0.0, abs=1e-12)

    def test_teacher_on_a_finer_grid_is_resized(self) -> None:
        model = stand_in_model(3)
        teacher = stand_in_model(4)["backbone"]

        loss = backbone_align_loss(model, teacher, images())

        assert loss.ndim == 0 and torch.isfinite(loss) and float(loss) > 0

    def test_gradient_reaches_only_the_student_backbone(self) -> None:
        model = stand_in_model(3)
        teacher = stand_in_model(4)["backbone"]

        backbone_align_loss(model, teacher, images()).backward()

        assert all(parameter.grad is not None for parameter in model["backbone"].parameters())
        assert all(parameter.grad is None for parameter in model["transformer"].parameters())
        assert all(parameter.grad is None for parameter in teacher.parameters())

    def test_both_projector_maps_are_matched(self) -> None:
        model = stand_in_model(4)
        teacher = stand_in_model(4)["backbone"]
        teacher.load_state_dict(model["backbone"].state_dict())
        with torch.no_grad():
            teacher[0].cross_attn_projector.bias.add_(1.0)

        loss = backbone_align_loss(model, teacher, images())

        assert float(loss) == pytest.approx(2.0, rel=1e-5)  # keypoint map: mean 1 + worst token 1

    def test_each_map_has_its_own_term(self) -> None:
        model = stand_in_model(4)
        teacher = stand_in_model(4)["backbone"]
        teacher.load_state_dict(model["backbone"].state_dict())
        with torch.no_grad():
            teacher[0].cross_attn_projector.bias.add_(1.0)

        terms = backbone_align_terms(model, teacher, images())

        assert sorted(terms) == ["box_0", "box_0_worst", "keypoint_0", "keypoint_0_worst"]
        assert float(terms["box_0"]) == pytest.approx(0.0, abs=1e-6)
        assert float(terms["keypoint_0"]) == pytest.approx(1.0, rel=1e-5)
        assert float(terms["keypoint_0_worst"]) == pytest.approx(1.0, rel=1e-5)

    def test_second_projector_on_one_side_only_is_an_error(self) -> None:
        model = stand_in_model(4, second=True)
        teacher = stand_in_model(4, second=False)["backbone"]

        with pytest.raises(ValueError, match="second projector"):
            backbone_align_loss(model, teacher, images())


class NormedProjector(nn.Module):
    """Stand-in projector: a 1x1 convolution and a channel LayerNorm per output level (as the HD projectors).

    Examples:
        >>> NormedProjector(2)(torch.zeros(1, 3, 4, 4))[1].shape
        torch.Size([1, 5, 4, 4])
    """

    def __init__(self, levels: int) -> None:
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(3, 5, 1) for _ in range(levels)])
        self.norms = nn.ModuleList([LayerNorm(5) for _ in range(levels)])

    def forward(self, x: Tensor) -> list[Tensor]:
        """Return one normalised map per level."""
        return [norm(conv(x)) for conv, norm in zip(self.convs, self.norms)]


class NormedBackbone(nn.Module):
    """Stand-in for the HD ``Backbone``: two projectors of ``levels`` maps each, every map ending with a LayerNorm.

    Examples:
        >>> maps, cross = NormedBackbone(2)(images())
        >>> len(maps), len(cross), maps[0].tensors.shape
        (2, 2, torch.Size([2, 5, 24, 24]))
    """

    def __init__(self, levels: int) -> None:
        super().__init__()
        self.projector = NormedProjector(levels)
        self.cross_attn_projector = NormedProjector(levels)

    def forward(self, samples: NestedTensor) -> tuple[list[NestedTensor], list[NestedTensor]]:
        """Return both projectors' maps."""
        x = samples.tensors
        return (
            [NestedTensor(m, None, True) for m in self.projector(x)],
            [NestedTensor(m, None, True) for m in self.cross_attn_projector(x)],
        )


class TestCalibrateOutputNorms:
    """Before the first step the output norms take the teacher maps' per-channel mean and spread."""

    @staticmethod
    def _teacher() -> nn.Module:
        """Teacher whose single maps have per-channel means 0.1 * c and spreads 0.05 * (c + 1).

        Examples:
            >>> maps, cross = TestCalibrateOutputNorms._teacher()[0](images())
            >>> len(maps), maps[0].tensors.shape
            (1, torch.Size([2, 5, 24, 24]))
        """
        torch.manual_seed(1)
        teacher = NormedBackbone(1)
        with torch.no_grad():
            for projector in (teacher.projector, teacher.cross_attn_projector):
                projector.norms[0].weight.copy_(0.05 * torch.arange(1, 6, dtype=torch.float32))
                projector.norms[0].bias.copy_(0.1 * torch.arange(5, dtype=torch.float32))
        return nn.Sequential(teacher)

    def test_student_maps_take_the_teacher_channel_statistics(self) -> None:
        torch.manual_seed(0)
        model = nn.ModuleDict({"backbone": nn.Sequential(NormedBackbone(3))})
        teacher = self._teacher()
        samples = images()

        calibrate_output_norms(model, teacher, samples)

        with torch.no_grad():
            student_maps, _ = model["backbone"][0](samples)
            target = teacher[0](samples)[0][0].tensors
        for level in student_maps:
            mean, std = level.tensors.mean(dim=(0, 2, 3)), level.tensors.std(dim=(0, 2, 3))
            assert mean.tolist() == pytest.approx(target.mean(dim=(0, 2, 3)).tolist(), abs=1e-4)
            assert std.tolist() == pytest.approx(target.std(dim=(0, 2, 3)).tolist(), rel=1e-3)

    def test_map_error_falls(self) -> None:
        torch.manual_seed(0)
        model = nn.ModuleDict({"backbone": nn.Sequential(NormedBackbone(3))})
        teacher = self._teacher()
        before = backbone_align_terms(model, teacher, images())

        calibrate_output_norms(model, teacher, images())

        after = backbone_align_terms(model, teacher, images())
        assert all(float(after[name]) < float(before[name]) for name in before if not name.endswith("_worst"))

    def test_names_every_set_tensor(self) -> None:
        model = nn.ModuleDict({"backbone": nn.Sequential(NormedBackbone(2))})

        names = calibrate_output_norms(model, self._teacher(), images())

        assert names == [
            f"backbone.0.{projector}.norms.{level}.{kind}"
            for projector in ("projector", "cross_attn_projector")
            for level in range(2)
            for kind in ("weight", "bias")
        ]

    def test_projector_without_output_norms_is_an_error(self) -> None:
        model = stand_in_model(4)

        with pytest.raises(ValueError, match="one output norm per level"):
            calibrate_output_norms(model, stand_in_model(4)["backbone"], images())


class TestSingleLevelTeacher:
    """One teacher map (DINOv2 P4) against three student levels (HGNetV2 P3 / P4 / P5)."""

    @staticmethod
    def _maps(sizes: list[int], value: float) -> list[NestedTensor]:
        """Constant maps of 5 channels on ``size`` x ``size`` grids.

        Examples:
            >>> [m.tensors.shape[-1] for m in TestSingleLevelTeacher._maps([8, 4], 1.0)]
            [8, 4]
        """
        return [NestedTensor(torch.full((1, 5, size, size), value), None, True) for size in sizes]

    def test_every_student_level_learns_the_teacher_map(self) -> None:
        losses = _map_losses(self._maps([8, 4, 2], 1.0), self._maps([6], 3.0), "maps")

        assert [float(loss) for loss in losses] == pytest.approx([4.0, 4.0, 4.0])

    def test_zero_when_every_level_holds_the_teacher_map(self) -> None:
        losses = _map_losses(self._maps([8, 4, 2], 3.0), self._maps([6], 3.0), "maps")

        assert [float(loss) for loss in losses] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)

    def test_worst_token_term_sees_one_wrong_token(self) -> None:
        # Job 276993: 9 wrong tokens of 24,336 left the mean near 0 and broke every proposal.
        student = self._maps([16], 3.0)
        student[0].tensors[0, :, 0, 15] += 2.0  # one corner token off by 2 in every channel

        mean = _map_losses(student, self._maps([16], 3.0), "maps")
        worst = _worst_token_losses(student, self._maps([16], 3.0), "maps")

        assert float(mean[0]) == pytest.approx(4.0 / 256, rel=1e-5)
        assert float(worst[0]) == pytest.approx(4.0, rel=1e-5)

    def test_worst_token_term_skips_padding(self) -> None:
        student = self._maps([4], 1.0)
        student[0].tensors[0, :, 3, 3] = 9.0
        student[0].mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        student[0].mask[0, 3, 3] = True

        worst = _worst_token_losses(student, self._maps([4], 1.0), "maps")

        assert float(worst[0]) == pytest.approx(0.0, abs=1e-6)

    def test_two_teacher_levels_against_three_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="3 levels, the teacher's 2"):
            _map_losses(self._maps([8, 4, 2], 1.0), self._maps([6, 3], 1.0), "maps")


@pytest.fixture
def nano_args_and_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Any, Path, dict[str, Tensor]]:
    """Builder namespace of an RF-DETR Nano, a checkpoint of such a model, and that model's weights.

    Pretrained weights are skipped so the fixture needs no network.

    Examples:
        >>> nano_args_and_checkpoint(pytest.MonkeyPatch(), Path("."))  # doctest: +SKIP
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
    model = build_model(args)
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    path = tmp_path / "teacher.pth"
    torch.save({"model": state}, path)
    return args, path, state


class TestBuildAlignTeacher:
    """The teacher is the checkpoint's backbone, frozen and in eval mode."""

    def test_teacher_holds_the_checkpoint_backbone(
        self, nano_args_and_checkpoint: tuple[Any, Path, dict[str, Tensor]]
    ) -> None:
        args, path, state = nano_args_and_checkpoint

        teacher = build_align_teacher(args, str(path), {})

        teacher_state = teacher.state_dict()
        expected = {name[len("backbone.") :]: tensor for name, tensor in state.items() if name.startswith("backbone.")}
        assert teacher_state.keys() == expected.keys()
        assert all(torch.equal(teacher_state[name], expected[name]) for name in expected)

    def test_teacher_is_frozen_and_in_eval_mode(
        self, nano_args_and_checkpoint: tuple[Any, Path, dict[str, Tensor]]
    ) -> None:
        args, path, _ = nano_args_and_checkpoint

        teacher = build_align_teacher(args, str(path), {})

        assert not teacher.training
        assert not any(parameter.requires_grad for parameter in teacher.parameters())

    def test_student_namespace_is_left_unchanged(
        self, nano_args_and_checkpoint: tuple[Any, Path, dict[str, Tensor]]
    ) -> None:
        args, path, _ = nano_args_and_checkpoint
        before = dict(vars(args))

        build_align_teacher(args, str(path), {"drop_path": 0.0})

        assert vars(args) == before

    def test_unknown_override_is_an_error(self, nano_args_and_checkpoint: tuple[Any, Path, dict[str, Tensor]]) -> None:
        args, path, _ = nano_args_and_checkpoint

        with pytest.raises(ValueError, match="unknown model settings"):
            build_align_teacher(args, str(path), {"no_such_setting": 1})

    def test_checkpoint_of_another_backbone_is_an_error(
        self, nano_args_and_checkpoint: tuple[Any, Path, dict[str, Tensor]]
    ) -> None:
        args, path, _ = nano_args_and_checkpoint

        with pytest.raises(RuntimeError):
            build_align_teacher(args, str(path), {"hidden_dim": 128})
