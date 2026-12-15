# ------------------------------------------------------------------------
# COMET3D: feature distillation from a higher-resolution teacher during the normal training
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Feature distillation: PKD loss, the teacher's input size, the batch split and the loss of one step."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from rfdetr.training.feature_distill import (
    BackboneMapCapture,
    feature_distill_loss,
    pkd_loss,
    split_batch,
    teacher_side,
)
from rfdetr.utilities.tensors import NestedTensor


class MapBackbone(nn.Module):
    """Stand-in for ``Backbone``: a 1x1 convolution per projector on the image pooled by ``stride``.

    Examples:
        >>> maps, cross = MapBackbone(stride=4)(NestedTensor(torch.zeros(2, 3, 8, 8), None))
        >>> maps[0].tensors.shape, cross[0].tensors.shape
        (torch.Size([2, 5, 2, 2]), torch.Size([2, 5, 2, 2]))
    """

    def __init__(self, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.projector = nn.Conv2d(3, 5, 1)
        self.cross_attn_projector = nn.Conv2d(3, 5, 1)

    def forward(self, samples: NestedTensor) -> tuple[list[NestedTensor], list[NestedTensor]]:
        """Return the projector maps and the second projector's maps."""
        pooled = nn.functional.avg_pool2d(samples.tensors, self.stride)
        return [NestedTensor(self.projector(pooled), None)], [NestedTensor(self.cross_attn_projector(pooled), None)]


def stand_in_model() -> nn.ModuleDict:
    """A model with ``backbone[0]`` (a :class:`MapBackbone` of stride 4) and one parameter outside the backbone.

    Examples:
        >>> sorted({name.split(".")[0] for name, _ in stand_in_model().named_parameters()})
        ['backbone', 'transformer']
    """
    torch.manual_seed(0)
    return nn.ModuleDict({"backbone": nn.Sequential(MapBackbone(4)), "transformer": nn.Linear(2, 2)})


class TestPkdLoss:
    """Half the mean squared difference of the per-channel normalised maps, student resized to the teacher."""

    def test_zero_for_the_same_map_at_another_scale_and_offset(self) -> None:
        feature = torch.rand(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))

        loss = pkd_loss([feature], [2.5 * feature - 1.0])

        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_one_for_uncorrelated_maps(self) -> None:
        # Normalised maps a and b: mean((a - b)^2) / 2 = 1 - correlation; opposite maps give 2.
        feature = torch.rand(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))

        loss = pkd_loss([feature], [-feature])

        assert float(loss) == pytest.approx(2.0, rel=0.05)

    def test_student_is_resized_to_the_teacher_grid(self) -> None:
        student = torch.rand(1, 2, 4, 4, generator=torch.Generator().manual_seed(0), requires_grad=True)
        teacher = nn.functional.interpolate(student.detach(), size=(8, 8), mode="bilinear", align_corners=False)

        loss = pkd_loss([student], [teacher])

        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_maps_are_summed(self) -> None:
        feature = torch.rand(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))

        one = pkd_loss([feature], [-feature])
        two = pkd_loss([feature, feature], [-feature, -feature])

        assert float(two) == pytest.approx(2 * float(one), rel=1e-5)

    def test_gradient_reaches_the_student_only(self) -> None:
        generator = torch.Generator().manual_seed(0)
        student = torch.rand(2, 3, 4, 4, generator=generator, requires_grad=True)
        teacher = torch.rand(2, 3, 8, 8, generator=generator, requires_grad=True)

        pkd_loss([student], [teacher.detach()]).backward()

        assert student.grad is not None and float(student.grad.abs().sum()) > 0
        assert teacher.grad is None

    def test_different_map_counts_are_an_error(self) -> None:
        feature = torch.zeros(1, 2, 4, 4)

        with pytest.raises(ValueError, match="student maps"):
            pkd_loss([feature], [feature, feature])

    def test_different_channel_counts_are_an_error(self) -> None:
        with pytest.raises(ValueError, match="channels"):
            pkd_loss([torch.zeros(1, 2, 4, 4)], [torch.zeros(1, 3, 4, 4)])


class TestTeacherSide:
    """The teacher's input side follows the student's by the resolution ratio, in whole backbone blocks."""

    @pytest.mark.parametrize(("student", "expected"), [(672, 1272), (600, 1128), (768, 1464), (576, 1080)])
    def test_672_model_with_1272_teacher(self, student: int, expected: int) -> None:
        side = teacher_side(student, 672, 1272, 24)

        assert side == expected
        assert side % 24 == 0

    def test_same_resolution_keeps_the_side(self) -> None:
        assert teacher_side(672, 672, 672, 24) == 672


class TestSplitBatch:
    """The batch goes to the model resized down and to the teacher at the teacher's size."""

    def test_sizes_of_both_batches(self) -> None:
        batch = NestedTensor(torch.rand(2, 3, 96, 96), torch.zeros(2, 96, 96, dtype=torch.bool))

        teacher_batch = split_batch(batch, 48, 96)

        assert batch.tensors.shape == (2, 3, 48, 48)
        assert batch.mask is not None and batch.mask.shape == (2, 48, 48)
        assert teacher_batch.tensors.shape == (2, 3, 96, 96)
        assert teacher_batch.mask is not None and teacher_batch.mask.shape == (2, 96, 96)

    def test_teacher_keeps_the_pixels_when_its_size_is_the_batch_size(self) -> None:
        images = torch.rand(2, 3, 96, 96, generator=torch.Generator().manual_seed(0))
        batch = NestedTensor(images.clone(), None)

        teacher_batch = split_batch(batch, 48, 96)

        assert torch.equal(teacher_batch.tensors, images)

    def test_model_batch_is_the_area_average(self) -> None:
        # Halving with antialiased bilinear: every output pixel of a constant image keeps the constant.
        batch = NestedTensor(torch.full((1, 3, 96, 96), 0.25), None)

        split_batch(batch, 48, 96)

        assert torch.allclose(batch.tensors, torch.full((1, 3, 48, 48), 0.25), atol=1e-6)

    def test_batch_without_mask(self) -> None:
        batch = NestedTensor(torch.rand(1, 3, 96, 96), None)

        teacher_batch = split_batch(batch, 48, 72)

        assert batch.mask is None and teacher_batch.mask is None
        assert teacher_batch.tensors.shape == (1, 3, 72, 72)


class TestFeatureDistillLoss:
    """One step: the model's captured maps against the teacher's on the larger copy of the batch."""

    def test_capture_returns_the_maps_of_the_last_forward_once(self) -> None:
        model = stand_in_model()
        capture = BackboneMapCapture(model)
        model["backbone"][0](NestedTensor(torch.zeros(2, 3, 16, 16), None))

        maps = capture.take()

        assert [tuple(m.shape) for m in maps] == [(2, 5, 4, 4), (2, 5, 4, 4)]
        with pytest.raises(RuntimeError, match="no maps"):
            capture.take()

    def test_zero_when_teacher_equals_model_on_the_same_images(self) -> None:
        model = stand_in_model()
        teacher = stand_in_model()["backbone"]
        teacher.load_state_dict(model["backbone"].state_dict())
        capture = BackboneMapCapture(model)
        images = NestedTensor(torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(1)), None)
        model["backbone"][0](images)

        loss = feature_distill_loss(capture.take(), teacher, images)

        assert float(loss) == pytest.approx(0.0, abs=1e-6)

    def test_gradient_reaches_only_the_model_backbone(self) -> None:
        model = stand_in_model()
        teacher = stand_in_model()["backbone"]
        with torch.no_grad():
            for parameter in teacher.parameters():
                parameter.add_(torch.rand(parameter.shape, generator=torch.Generator().manual_seed(2)))
        capture = BackboneMapCapture(model)
        batch = NestedTensor(torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(1)), None)
        teacher_batch = split_batch(batch, 16, 32)
        model["backbone"][0](batch)

        loss = feature_distill_loss(capture.take(), teacher, teacher_batch)
        loss.backward()

        assert float(loss) > 0
        assert all(parameter.grad is not None for parameter in model["backbone"].parameters())
        assert all(parameter.grad is None for parameter in model["transformer"].parameters())
        assert all(parameter.grad is None for parameter in teacher.parameters())
