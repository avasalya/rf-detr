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


import functools
import importlib
import json
import math
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Dict, Literal, Optional, TypeAlias

import torch
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator
from pydantic_core import PydanticUndefined
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

EncoderName: TypeAlias = Literal[
    "dinov2_windowed_small",
    "dinov2_windowed_base",
    "dinov2_registers_windowed_small",
    # DINOv3 ConvNeXt (COMET3D): out_feature_indexes are stage indices; patch_size * num_windows must be a multiple of 32.
    "dinov3_convnext_tiny",
    "dinov3_convnext_small",
    "dinov3_convnext_base",
    "dinov3_convnext_large",
    # DINOv3 ViT (COMET3D): patch_size must be 16; num_windows 1 keeps the released global attention.
    "dinov3_vit_small",
    "dinov3_vit_small_plus",
    "dinov3_vit_base",
    # HGNetV2 + DETRPose hybrid encoder (COMET3D): out_feature_indexes are stage indices [1, 2, 3], projector_scale
    # P3/P4/P5; patch_size * num_windows must be a multiple of 32; pretrained_encoder = a DETRPose checkpoint.
    "hgnetv2_b4",
]
#: Dataset layout selectable via ``TrainConfig.dataset_file``. The builder registry that resolves each name lives
#: in ``rfdetr.datasets``; this alias is the single typed source of the accepted names.
DatasetFile: TypeAlias = Literal["coco", "o365", "roboflow", "yolo", "webdataset"]
PathLikeStr: TypeAlias = str | Path
#: Mixed-precision autocast dtype; ``None`` disables autocast (full fp32).
AmpDtype: TypeAlias = Literal["auto", "bf16", "fp16", "fp8"] | None
#: COCO evaluation backend selectable via ``TrainConfig.eval_backend``. The runtime registry that resolves each
#: name lives in ``rfdetr.training.coco_map``; this alias is the single typed source of the accepted names.
CocoEvalBackend: TypeAlias = Literal["hotcoco", "faster_coco_eval", "ufcoco", "vernier"]
#: Default ``TrainConfig.amp_dtype``. Any other value counts as an explicit opt-in that outranks the
#: deprecated ``ModelConfig.amp`` toggle (see ``_resolve_amp_dtype``).
_AMP_DTYPE_DEFAULT: AmpDtype = "auto"

__all__ = [
    "AmpDtype",
    "AugmentationBackend",
    "CocoEvalBackend",
    "DatasetFile",
    "ModelConfig",
    "MultiScale",
    "RFDETRBaseConfig",
    "RFDETRLargeDeprecatedConfig",
    "RFDETRNanoConfig",
    "RFDETRSmallConfig",
    "RFDETRMediumConfig",
    "RFDETRLargeConfig",
    "RFDETRSegPreviewConfig",
    "RFDETRSegNanoConfig",
    "RFDETRSegSmallConfig",
    "RFDETRSegMediumConfig",
    "RFDETRSegLargeConfig",
    "RFDETRSegXLargeConfig",
    "RFDETRSeg2XLargeConfig",
    "RFDETRKeypointPreviewConfig",
    "TrainConfig",
    "SegmentationTrainConfig",
    "KeypointTrainConfig",
]

#: Legacy augmentation-backend string aliases, mapped to their current form.
_LEGACY_AUGMENTATION_BACKEND_ALIASES: Dict[str, str] = {
    "gpu": "kornia",
    "tv": "torchvision",
    "albu": "albumentations",
}


#: Import probe per augmentation backend value — the module whose importability decides that backend's availability.
_AUGMENTATION_BACKEND_PROBE_MODULES: Dict[str, str] = {
    "albumentations": "albumentations",
    "kornia": "kornia.augmentation",
    "torchvision": "torchvision.transforms.v2",
}


@functools.lru_cache(maxsize=None)
def _package_importable(module_name: str) -> bool:
    """Return ``True`` when *module_name* can be imported.

    Cached for the process lifetime — package installation state does not change at runtime.

    Args:
        module_name: Dotted module path to probe (e.g. ``"kornia.augmentation"``).

    Returns:
        ``True`` if the import succeeds, ``False`` on ``ImportError``.
    """
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


class MultiScale(str, Enum):
    """Multi-scale training mode for ``TrainConfig.multi_scale``.

    ``PER_BATCH`` draws one random scale per batch and applies it in ``RFDETRLightningModule.on_train_batch_start`` by
    interpolating the already collated batch (the dataset resizes every sample to the largest scale). ``PER_SAMPLE``
    draws a scale per sample inside the dataset transforms and collate pads to the batch maximum. ``OFF`` trains at the
    fixed ``ModelConfig.resolution``. Booleans are accepted as input (``True`` is ``PER_BATCH``, the behaviour the old
    ``multi_scale=True`` default had; ``False`` is ``OFF``) but are never stored as such.
    """

    OFF = "off"
    PER_BATCH = "per-batch"
    PER_SAMPLE = "per-sample"

    @classmethod
    def from_value(cls, value: "MultiScale | str | bool") -> "MultiScale":
        """Normalize a member, its string value, or a legacy boolean to a member.

        Examples:
            >>> MultiScale.from_value(True)
            <MultiScale.PER_BATCH: 'per-batch'>
            >>> MultiScale.from_value(False)
            <MultiScale.OFF: 'off'>
            >>> MultiScale.from_value("per-sample")
            <MultiScale.PER_SAMPLE: 'per-sample'>
        """
        if value is True:
            return cls.PER_BATCH
        if value is False:
            return cls.OFF
        return cls(value)


class AugmentationBackend(str, Enum):
    """Concrete augmentation backend selector for ``TrainConfig.augmentation_backend``.

    Only holds directly-usable, concrete backends — ``TV`` (torchvision), ``ALBU`` (Albumentations), and ``KORNIA``.
    ``GPU`` is a Python enum alias for ``KORNIA`` (same value ``"kornia"``): Kornia augmentation always runs on-device
    (GPU), so the two names refer to the same backend; ``GPU`` exists only so legacy ``augmentation_backend="gpu"``
    strings keep resolving correctly.

    ``"cpu"`` and ``"auto"`` are accepted as *input* strings (on ``TrainConfig.augmentation_backend`` and by
    :meth:`from_str`) but are never stored or returned as a member of this enum — they are auto-pick sentinels resolved
    to a concrete member at :meth:`from_str` call time. Resolution stays late (re-checked at dataset-build time against
    whatever is installed in the current environment) rather than baked into ``TrainConfig`` at construction time, so a
    saved config using ``"cpu"``/``"auto"`` remains portable across environments with different optional packages
    installed. Pass a concrete value (``"torchvision"``, ``"albumentations"``, or ``"kornia"``) explicitly to pin the
    backend regardless of environment.
    """

    TV = "torchvision"
    ALBU = "albumentations"
    KORNIA = "kornia"
    GPU = "kornia"  # alias for KORNIA — backward compat name; kornia is always the GPU-side path

    @classmethod
    def from_str(cls, value: str, *, has_cuda: bool = False) -> "AugmentationBackend":
        """Resolve a string to a concrete backend, auto-picking the best installed one.

        Legacy string aliases (``"gpu"``, ``"tv"``, ``"albu"``) are mapped to their current form
        first. ``"cpu"`` auto-picks the best *installed* CPU backend: Albumentations > Kornia
        (CPU) > torchvision. ``"auto"`` additionally prefers Kornia first when ``has_cuda=True``
        and Kornia is installed, then falls back to the same CPU priority. The concrete backend
        ``"cpu"``/``"auto"`` resolve to can therefore vary across environments — pass
        ``"torchvision"`` explicitly to force torchvision regardless of what's installed.

        Args:
            value: Backend name string.
            has_cuda: Whether a CUDA device is available. Only consulted for ``"auto"`` — callers
                that care about CUDA-gated GPU selection (e.g. dataset builders) compute this via
                their own fork-safe CUDA check and pass it in; this function does not probe CUDA
                itself to avoid importing device-detection code from other modules.

        Returns:
            Concrete ``AugmentationBackend`` member.

        Raises:
            ValueError: When *value* is not a recognised backend name.

        Examples:
            >>> AugmentationBackend.from_str("torchvision")
            <AugmentationBackend.TV: 'torchvision'>
            >>> AugmentationBackend.from_str("gpu")
            <AugmentationBackend.KORNIA: 'kornia'>
        """
        value = _LEGACY_AUGMENTATION_BACKEND_ALIASES.get(value, value)
        if value in ("cpu", "auto"):
            if value == "auto" and has_cuda and cls.KORNIA._is_available():
                return cls.KORNIA
            if cls.ALBU._is_available():
                return cls.ALBU
            if cls.KORNIA._is_available():
                return cls.KORNIA
            return cls.TV
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"Unknown augmentation_backend {value!r}; expected one of 'cpu', 'auto', 'torchvision', "
                "'albumentations', 'kornia'."
            ) from None

    def _is_available(self) -> bool:
        """Return ``True`` when this backend's package is importable.

        Every backend is probed lazily, on first call rather than at ``import rfdetr`` time. ``ALBU`` and ``KORNIA``
        are optional extras (``pip install 'rfdetr[augment]'``); ``TV`` is a required RF-DETR dependency. Probing all
        three keeps the availability contract consistent and verifies the ``torchvision.transforms.v2`` API RF-DETR
        uses is importable.

        The underlying probe is cached for the process lifetime (see :func:`_package_importable`). Tests that
        need to simulate "not installed" must patch **this method**, never ``_package_importable`` or the import
        machinery beneath it — a real probe result is cached process-wide and would leak into later tests. Patch
        with a plain function so it still binds and receives the member, which is what makes per-backend
        simulation possible::

            patch.object(AugmentationBackend, "_is_available", lambda self: self is not AugmentationBackend.KORNIA)

        Returns:
            ``True`` if this backend can be used in the current environment.
        """
        return _package_importable(_AUGMENTATION_BACKEND_PROBE_MODULES[self.value])


class PretrainWeightsCompatibilityWarning(UserWarning):
    """Warning emitted when ``ModelConfig`` overrides are likely to prevent the variant's published pretrained weights
    from loading into the model — leaving large portions of the model randomly initialized and typically producing much
    lower accuracy."""


def _detect_device() -> str:
    """Detect the best available device **without** initialising the CUDA runtime.

    ``torch.cuda.is_available()`` creates a CUDA driver context that makes ``_is_in_bad_fork()`` return ``True`` in
    child processes.  This breaks fork-based DDP strategies (e.g. ``ddp_notebook``) in notebook environments.

    We defer to :func:`torch.accelerator.current_accelerator` (PyTorch ≥ 2.4) when available — it queries the driver
    through NVML without creating a primary context.  On older builds we fall back to ``torch.cuda.is_available()``.

    ``check_available=True`` is required: without it ``current_accelerator()`` only reports the *compile-time*
    accelerator, so the default CUDA wheel on a machine without an NVIDIA driver yields ``"cuda"`` and every model build
    crashes with "Found no NVIDIA driver".  The runtime check is NVML-backed and still avoids creating a CUDA context.
    Builds whose ``current_accelerator`` predates the ``check_available`` kwarg get the same runtime verification via
    ``torch.accelerator.is_available``.
    """
    accelerator = getattr(torch, "accelerator", None)
    current_accelerator = getattr(accelerator, "current_accelerator", None)
    if current_accelerator is not None:
        try:
            try:
                accel = current_accelerator(check_available=True)
            except TypeError:
                accel = current_accelerator()
                if accel is not None and accelerator is not None and not accelerator.is_available():
                    accel = None
            if accel is not None:
                return str(accel)
            return "cpu"
        except RuntimeError:
            return "cpu"
    # Fallback for PyTorch < 2.4 — this DOES create a CUDA driver context.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE: str = _detect_device()


def _cuda_supports_native_bf16(device: torch.device | int | None = None) -> bool:
    """Return whether a CUDA device runs bfloat16 natively rather than through emulation.

    This is the test ``torch.cuda.is_bf16_supported(including_emulation=False)`` applies in PyTorch 2.4+ (compute
    capability 8.0 or newer, and every ROCm device), but for any device instead of only the current one, and on every
    supported PyTorch version. ``torch.cuda.is_bf16_supported()`` itself also counts emulated bfloat16, so it returns
    ``True`` on pre-Ampere GPUs such as the T4 and V100, which have no bfloat16 tensor cores; emulated bfloat16 there
    runs slower than float16 and even float32.

    Args:
        device: CUDA device to check. ``None`` checks the current device.

    Returns:
        ``True`` when CUDA is available and the device supports bfloat16 natively.

    Examples:
        >>> from unittest.mock import patch
        >>> with patch("torch.cuda.is_available", return_value=False):
        ...     _cuda_supports_native_bf16()
        False
    """
    if not torch.cuda.is_available():
        return False
    if torch.version.hip:
        return True
    return torch.cuda.get_device_capability(device)[0] >= 8


def _cuda_training_device_indices(devices: int | str | Sequence[int]) -> list[int]:
    """Return the CUDA device indices a Lightning ``devices`` value trains on.

    Lightning reads ``devices`` as a count (``2``, ``"2"``), explicit indices (``[1]``, ``"0,2"``), or every visible
    device (``"auto"``, ``-1``). ``RFDETR.train(device="cuda:1")`` forwards ``devices=[1]``.

    ``"auto"`` and ``-1`` therefore mean *every* visible device, never some idle subset of them, and the callers read
    that set conservatively — every selected GPU has to qualify. That is deliberate: Lightning gives the whole set to
    the run and precision must be identical across DDP ranks, which one rank cannot decide for another. The cost is
    that a single pre-Ampere GPU anywhere in a mixed host keeps an ``amp_dtype="auto"`` run (and the bf16-only paths
    that follow from it) in fp16; naming the fast GPUs explicitly (``devices=[1]``) is how a caller opts out.

    Indices this host cannot see are dropped, so every returned index is safe to hand to a per-device probe such as
    ``torch.cuda.get_device_capability``: an over-count (``devices=4`` on a two-GPU host) or an out-of-range explicit
    index otherwise reaches that probe and trips a bare internal ``assert`` there, replacing Lightning's own named
    misconfiguration error with an opaque ``AssertionError``.

    The two ways of selecting nothing are left as they fall out — ``devices=0`` reads as the every-visible-device case
    and ``devices=[]`` returns an empty list — because neither reaches here in practice: Lightning rejects both while
    validating its own ``devices`` value, before any precision is resolved. Nothing downstream depends on which way
    they lean, so neither is special-cased.

    Args:
        devices: The ``devices`` value passed to the Lightning ``Trainer``.

    Returns:
        The visible device indices, in the order given. Empty when no requested index is visible, which on a host
        without CUDA is every form.

    Examples:
        >>> from unittest.mock import patch
        >>> with patch("torch.cuda.device_count", return_value=4):
        ...     _cuda_training_device_indices([1]), _cuda_training_device_indices("0,2")
        ([1], [0, 2])
        >>> with patch("torch.cuda.device_count", return_value=2):
        ...     _cuda_training_device_indices(2), _cuda_training_device_indices(4)
        ([0, 1], [0, 1])
    """
    visible = range(torch.cuda.device_count())
    if not isinstance(devices, (int, str)):
        return [int(index) for index in devices if int(index) in visible]
    if isinstance(devices, str):
        devices_name = devices.strip().lower()
        if "," in devices_name:
            return [int(entry) for entry in devices_name.split(",") if entry.strip() and int(entry) in visible]
        devices = int(devices_name) if devices_name.isdigit() else -1
    if devices > 0:
        return [index for index in range(devices) if index in visible]
    return list(visible)


def _cuda_native_bf16_on_devices(devices: int | str | Sequence[int]) -> bool:
    """Return whether every CUDA device a Lightning ``devices`` value trains on runs bfloat16 natively.

    ``amp_dtype="auto"`` trains in bf16 only when this is ``True``. The trainer's precision and the
    ``batch_size="auto"`` probe both take their answer from here, so the probe measures the dtype the run uses.

    Args:
        devices: The ``devices`` value passed to the Lightning ``Trainer``.

    Returns:
        ``True`` when every selected device supports bfloat16 natively. When ``devices`` selects no visible device,
        the current device is checked.

    Examples:
        >>> from unittest.mock import patch
        >>> capability = {0: (8, 0), 1: (7, 5)}
        >>> with (
        ...     patch("torch.cuda.is_available", return_value=True),
        ...     patch("torch.version.hip", None),
        ...     patch("torch.cuda.device_count", return_value=2),
        ...     patch("torch.cuda.get_device_capability", side_effect=lambda index=None: capability[index or 0]),
        ... ):
        ...     _cuda_native_bf16_on_devices([0]), _cuda_native_bf16_on_devices(2)
        (True, False)
    """
    indices: list[int | None] = list(_cuda_training_device_indices(devices)) or [None]
    return all(_cuda_supports_native_bf16(index) for index in indices)


def _cuda_bf16_supported_on_devices(devices: int | str | Sequence[int]) -> bool:
    """Return whether the CUDA devices a Lightning ``devices`` value trains on can run bfloat16 at all.

    This is the wider question ``torch.cuda.is_bf16_supported()`` answers — native bfloat16 *or* emulation — asked for
    the devices a run trains on instead of only the current one. An explicit ``amp_dtype="bf16"`` is honoured on
    emulated bfloat16 (with a warning), so its gate needs this test rather than the stricter
    :func:`_cuda_native_bf16_on_devices`; reading the same device set is what keeps the gate and that warning from
    disagreeing on a mixed-GPU host.

    Only the native half of the question is answered per device. Whether *emulated* bfloat16 is available is left to
    PyTorch's own probe of the current device, because answering it per index means materialising a bfloat16 tensor on
    every selected GPU, creating a CUDA context on each of them in the parent process.

    Args:
        devices: The ``devices`` value passed to the Lightning ``Trainer``.

    Returns:
        ``True`` when bfloat16 is usable on the selected devices, natively or through emulation.

    Examples:
        >>> from unittest.mock import patch
        >>> with (
        ...     patch("torch.cuda.is_available", return_value=True),
        ...     patch("torch.version.hip", None),
        ...     patch("torch.cuda.device_count", return_value=2),
        ...     patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        ...     patch("torch.cuda.is_bf16_supported", return_value=True),
        ... ):
        ...     _cuda_bf16_supported_on_devices([1])
        True
    """
    if not torch.cuda.is_available():
        # Checked here rather than left to the probe below: torch.cuda.is_bf16_supported() reads torch.version.hip
        # before torch.cuda.is_available(), so on a ROCm build with no visible GPU the bare call answers True.
        return False
    return _cuda_native_bf16_on_devices(devices) or torch.cuda.is_bf16_supported()


_OPTIMIZER_MANAGED_KWARGS = {"params", "lr", "weight_decay", "fused"}


def _resolve_native_optimizer(name: str) -> type[Optimizer]:
    """Resolve a bare optimizer short name to a ``torch.optim`` optimizer class.

    Only native ``torch.optim`` optimizers may be selected by short name; the match
    is case-insensitive (``"adamw"`` → ``torch.optim.AdamW``, ``"sgd"`` → ``torch.optim.SGD``).
    Any other optimizer must be given as a full dotted import path or a callable.

    Args:
        name: A bare optimizer name (no dotted import path).

    Returns:
        The matching ``torch.optim`` optimizer class.

    Raises:
        ValueError: If ``name`` is not a native ``torch.optim`` optimizer.

    Examples:
        >>> _resolve_native_optimizer("adamw") is torch.optim.AdamW
        True
    """
    target = name.strip().lower()
    for attribute in dir(torch.optim):
        candidate = getattr(torch.optim, attribute)
        if isinstance(candidate, type) and issubclass(candidate, Optimizer) and attribute.lower() == target:
            return candidate
    raise ValueError(
        f"Unknown native optimizer {name!r}. Short names must name a torch.optim optimizer "
        "(e.g. 'adamw', 'sgd', 'adam'); use a full dotted import path or a callable for anything else."
    )


def _is_managed_optimizer_name(optimizer: object) -> bool:
    """Return whether an optimizer config selects RF-DETR's managed construction.

    Managed mode covers bare ``torch.optim`` short names (e.g. ``"adamw"``, ``"sgd"``);
    RF-DETR injects ``lr`` and a signature-aware ``weight_decay`` there. A dotted import
    path or a callable selects explicit mode, where the optimizer is built only from
    ``optimizer_kwargs`` (or the callable's own bound arguments).

    Args:
        optimizer: The ``TrainConfig.optimizer`` value.

    Returns:
        ``True`` for managed short-name strings, ``False`` for dotted paths and callables.

    Examples:
        >>> _is_managed_optimizer_name("sgd")
        True
        >>> _is_managed_optimizer_name("torch.optim.AdamW")
        False
    """
    return isinstance(optimizer, str) and "." not in optimizer


def _desugar_optimizer_callable(
    optimizer: Callable[..., Optimizer],
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Decompose a callable optimizer into a serializable ``(dotted_path, kwargs)`` form.

    Reconstructable callables — an importable top-level class or function, optionally
    wrapped in ``functools.partial`` with JSON-serializable keyword arguments and no
    positional arguments — desugar to a dotted import path plus keyword arguments that
    round-trip through ``training_config.json``.

    Args:
        optimizer: A callable or ``functools.partial`` given as ``TrainConfig.optimizer``.

    Returns:
        ``(dotted_path, kwargs, None)`` when reconstructable, otherwise
        ``(None, None, reason)`` where ``reason`` explains how to make it compatible.
    """
    func: Any = optimizer
    extracted_kwargs: dict[str, Any] = {}
    if isinstance(optimizer, functools.partial):
        if optimizer.args:
            return None, None, "pass every functools.partial argument as a keyword, not positionally"
        func = optimizer.func
        extracted_kwargs = dict(optimizer.keywords or {})

    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None)
    if module is None or qualname is None or "<" in qualname:
        return (
            None,
            None,
            "define the optimizer as an importable top-level class or function (no lambda or nested definition)",
        )

    try:
        json.dumps(extracted_kwargs)
    except (TypeError, ValueError):
        return (
            None,
            None,
            "use only JSON-serializable functools.partial keyword arguments (no tensors, modules, or callables)",
        )

    return f"{module}.{qualname}", extracted_kwargs, None


_MANAGED_SCHEDULER_PRESETS = {"step", "cosine", "flat_cosine", "adaptive", "plateau_swa"}
#: Default values used when managed step/cosine/flat_cosine scheduler kwargs are omitted.
#: ``flat_cosine`` (DEIM/RTMO style): warmup, flat LR for ``flat_ratio`` of the run, cosine to ``min_factor``, reached
#: at ``decay_end_ratio`` of the run (1.0 = the end; below 1 the LR stays at ``min_factor`` after it); with
#: ``plateau_patience > 0`` the whole curve is also scaled by ``plateau_factor`` each time the best-model metric has
#: not improved by ``plateau_min_delta`` for that many validations (floor ``plateau_min_scale``).
_MANAGED_SCHEDULER_DEFAULTS: dict[str, int | float] = {
    "lr_drop": 100,
    "min_factor": 0.0,
    "flat_ratio": 0.6,
    "decay_end_ratio": 1.0,
    "plateau_patience": 0,
    "plateau_factor": 0.3,
    "plateau_min_scale": 0.01,
    "plateau_min_delta": 0.001,
    "decay_half_life_epochs": 60.0,
    "plateau_transition_epochs": 3.0,
    "swa_min_cycles": 12,
    "swa_at_switch": False,
}
#: ``plateau_swa`` (no fixed run length; see ``rfdetr.training.plateau_swa``): the LR stays constant while the
#: best-model metric improves; after ``plateau_patience`` validations without a new best above ``plateau_min_delta``
#: it is multiplied by ``plateau_factor`` (0.1 in He et al. 2016) down to ``min_factor``; stalled at that floor,
#: training switches to SWA (Zhang et al. 2020, "SWA Object Detection"): one cosine LR cycle per epoch from the peak
#: to ``min_factor``, the weights at each cycle end averaged and validated in place of the EMA. The run stops after
#: at least ``swa_min_cycles`` cycles once the metric has not improved for ``plateau_patience`` validations.
#: ``swa_at_switch`` starts SWA at once when resuming from a checkpoint trained with another schedule.
#: ``adaptive`` (no fixed run length): smooth half-cosine warmup, then a slow continuous exponential decay
#: (LR halves every ``decay_half_life_epochs``), and each stall of the best-model metric (``plateau_patience``
#: validations without ``plateau_min_delta`` improvement) starts a smooth cosine transition of the LR scale by
#: ``plateau_factor`` over ``plateau_transition_epochs`` -- no flat phase and no step drops. ``min_factor`` is the
#: floor; with early stopping the run ends when the metric stops improving at the floor.
#: Keyword arguments consumed by the managed step/cosine scheduler presets.
_MANAGED_SCHEDULER_KWARGS = frozenset(_MANAGED_SCHEDULER_DEFAULTS)

# ReduceLROnPlateau does not subclass LRScheduler but is a supported explicit scheduler.
SchedulerType: TypeAlias = LRScheduler | ReduceLROnPlateau


def _is_managed_scheduler_name(lr_scheduler: object) -> bool:
    """Return whether an lr_scheduler config selects an RF-DETR managed preset.

    Managed presets are the built-in ``"step"`` and ``"cosine"`` schedules, which own warmup
    and total-step sizing. A dotted import path or a callable instead selects an explicit
    scheduler built from ``lr_scheduler_kwargs`` (or the callable's own bound arguments).

    Args:
        lr_scheduler: The ``TrainConfig.lr_scheduler`` value.

    Returns:
        ``True`` for managed preset short names, ``False`` for dotted paths and callables.

    Examples:
        >>> _is_managed_scheduler_name("cosine")
        True
        >>> _is_managed_scheduler_name("torch.optim.lr_scheduler.StepLR")
        False
    """
    return isinstance(lr_scheduler, str) and lr_scheduler.strip().lower() in _MANAGED_SCHEDULER_PRESETS


def _desugar_scheduler_callable(
    lr_scheduler: Callable[..., SchedulerType],
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Decompose a callable lr_scheduler into a serializable ``(dotted_path, kwargs)`` form.

    Reconstructable callables — an importable top-level class or function, optionally wrapped in
    ``functools.partial`` with JSON-serializable keyword arguments and no positional arguments —
    desugar to a dotted import path plus keyword arguments that round-trip through
    ``training_config.json``. The optimizer is supplied at build time, never baked into the callable.

    Args:
        lr_scheduler: A callable or ``functools.partial`` given as ``TrainConfig.lr_scheduler``.

    Returns:
        ``(dotted_path, kwargs, None)`` when reconstructable, otherwise
        ``(None, None, reason)`` where ``reason`` explains how to make it compatible.
    """
    func: Any = lr_scheduler
    extracted_kwargs: dict[str, Any] = {}
    if isinstance(lr_scheduler, functools.partial):
        if lr_scheduler.args:
            return None, None, "pass every functools.partial argument as a keyword, not positionally"
        func = lr_scheduler.func
        extracted_kwargs = dict(lr_scheduler.keywords or {})

    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None)
    if module is None or qualname is None or "<" in qualname:
        return (
            None,
            None,
            "define the lr_scheduler as an importable top-level class or function (no lambda or nested definition)",
        )

    try:
        json.dumps(extracted_kwargs)
    except (TypeError, ValueError):
        return (
            None,
            None,
            "use only JSON-serializable functools.partial keyword arguments (no tensors, modules, or callables)",
        )

    return f"{module}.{qualname}", extracted_kwargs, None


class BaseConfig(BaseModel):
    """Base configuration class that validates input parameters against the defined model schema.

    If any unknown fields are provided, a ValueError is raised listing the unknown and available parameters.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def catch_typo_kwargs(cls, values: Any) -> Any:
        if not isinstance(values, Mapping):
            return values
        if cls.model_config.get("extra") != "forbid":
            return values
        allowed_params = set(cls.model_fields.keys())
        provided_params = set(values)
        unknown_params = provided_params - allowed_params
        if unknown_params:
            unknown_params_list = ", ".join(f"'{param}'" for param in sorted(unknown_params))
            allowed_params_list = ", ".join(sorted(allowed_params))
            raise ValueError(
                f"Unknown parameter(s): {unknown_params_list}. Available parameter(s): {allowed_params_list}."
            )
        return values

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_") or name in type(self).model_fields:
            super().__setattr__(name, value)
            return
        raise ValueError(f"Unknown attribute: '{name}'.")


class ModelConfig(BaseConfig):
    """Core architecture configuration for RF-DETR models.

    Concrete subclasses (e.g. ``RFDETRBaseConfig``, ``RFDETRLargeConfig``) must supply every field
    that has no default; direct instantiation of ``ModelConfig`` is unsupported.

    Attributes:
        encoder: Vision-transformer backbone identifier. Must be provided by concrete subclass.
        out_feature_indexes: Encoder layer indices whose feature maps are forwarded to the decoder.
            Must be provided by concrete subclass.
        dec_layers: Number of transformer decoder layers. Must be provided by concrete subclass.
        projector_scale: Feature-pyramid levels fed to the decoder cross-attention (subset of
            ``["P3", "P4", "P5"]``). Must be provided by concrete subclass.
        hidden_dim: Width of the decoder hidden state. Must be provided by concrete subclass.
        patch_size: ViT patch size used by the backbone. Must be provided by concrete subclass.
        num_windows: Number of windowed-attention windows in the backbone. Must be provided by
            concrete subclass.
        sa_nheads: Number of heads in decoder self-attention. Must be provided by concrete
            subclass.
        ca_nheads: Number of heads in decoder cross-attention. Must be provided by concrete
            subclass.
        dec_n_points: Deformable attention points per head per level in the decoder. Must be
            provided by concrete subclass.
        resolution: Square input resolution (pixels). Must be provided by concrete subclass.
        positional_encoding_size: Side length (in patches) of the sinusoidal positional grid.
            Must be provided by concrete subclass.
        num_queries: Number of object queries used during inference (and per group during
            training). Defaults to ``300``.
        num_classes: Number of output classes (background-free). Defaults to ``90`` (COCO).
        group_detr: Number of duplicate query groups used during training for GroupPose-style
            convergence acceleration. ``num_queries * group_detr`` predictions are produced in
            training mode; ``num_queries`` in eval mode. ``num_queries`` must be divisible by
            ``group_detr``. Defaults to ``13``.
        amp: Deprecated, removal in v1.14: use ``TrainConfig.amp_dtype=None`` instead. Enable
            automatic mixed precision (bfloat16/float16). Defaults to ``True``. An explicit
            ``TrainConfig.amp_dtype`` always overrides this field; it is only consulted when
            ``amp_dtype`` is left at its default and this field is set to ``False``.
        compile: Compile the model and matcher L1 box cost with ``torch.compile`` on CUDA.
            Under BF16/FP16 AMP the compiled cost serves the decoder (and auxiliary) layers;
            encoder-stage matching stays on the eager ``torch.cdist`` path because its predicted
            boxes are emitted in the reduced precision while targets stay float32. For detection
            models with ``TrainConfig.multi_scale=False`` (and the defaults
            ``TrainConfig.square_resize_div_64=True`` and ``cuda_graphs=False``) the model is compiled
            for the fixed training batch shape (a validation batch of another shape, such as a partial
            final batch or a different ``TrainConfig.eval_batch_size``, recompiles once) and the default
            IA-BCE detection losses run layer-batched in one compiled function. Target packing and
            assignment stay eager, and every other configuration, including segmentation and keypoint
            models, keeps its dynamic model compile and eager per-layer losses. Detection training on one BF16
            CUDA device with ``TrainConfig.use_ema=True`` also runs gradient clipping, AdamW and the EMA update
            as one Triton pass; the advanced training guide lists the exact conditions. Defaults to ``False``.
        cuda_graphs: Capture and replay the single-GPU detection training forward with CUDA
            graphs. Removes kernel-launch gaps, so it pays at small batch sizes; at large batch
            sizes it matches eager and ``compile`` is the better lever. Combined with
            ``compile=True`` the replay is delegated to Inductor's CUDA graph trees, which
            stacks both gains at small batch sizes and matches plain compilation at large
            ones. With ``amp_dtype="fp8"`` and ``compile=False``, uses Transformer Engine's
            FP8-aware capture instead, requiring fixed resolution and no gradient accumulation.
            Combining FP8 with both flags stays compile-only. Defaults to ``False``.
        pretrain_weights: Path or URL to pretrained checkpoint. ``None`` trains from scratch.
        device: Target device string (e.g. ``"cuda"``, ``"cpu"``). Auto-detected if not set.
        gradient_checkpointing: Trade compute for memory by checkpointing activations. Defaults
            to ``False``.
    """

    encoder: EncoderName
    out_feature_indexes: list[int]
    dec_layers: int
    two_stage: bool = True
    projector_scale: list[Literal["P3", "P4", "P5"]]
    hidden_dim: int
    patch_size: int
    num_windows: int
    sa_nheads: int
    ca_nheads: int
    dec_n_points: int
    num_queries: int = 300
    # ModelConfig is the sole owner of `num_select` for PTL/inference; it is read via `_namespace_from_configs`.
    num_select: int = 300
    postprocess_trace_alpha: float = Field(default=0.2, ge=0.0)
    bbox_reparam: bool = True
    lite_refpoint_refine: bool = True
    layer_norm: bool = True
    # Deprecated: use TrainConfig.amp_dtype=None instead (see _resolve_amp_dtype). Removal in v1.14.
    amp: bool = True
    num_channels: int = Field(default=3, ge=1)
    num_classes: int = 90
    pretrain_weights: PathLikeStr | None = None
    # torch.device values are accepted at validation time and normalized to string.
    device: str = DEVICE
    resolution: int
    group_detr: int = 13
    gradient_checkpointing: bool = False
    compile: bool = False
    cuda_graphs: bool = False
    fused_optimizer: bool = True
    positional_encoding_size: int
    ia_bce_loss: bool = True
    segmentation_head: bool = False
    use_grouppose_keypoints: bool = False
    keypoint_cross_attn: bool = True
    inter_instance_kp_attn: bool = False
    keypoint_decoder: Literal["grouppose", "detrpose", "detrpose_v2"] = "grouppose"
    # detrpose_v2 only: options of the original-DETRPose layers of the unified decoder (each of the dec_layers layers
    # runs the RF-DETR box layer, then a DETRPose layer on [box, instance, K kps] of every query). Keys (defaults):
    # heads (8), points (4), dim_feedforward (1024), reg_max (32), reg_scale (4.0), dn_number (20),
    # dn_label_noise_ratio (0.5), extra_heads (True), learnable_tgt_init (True), activation_checkpointing (False),
    # ddq (False), ddq_dense_topk (900), ddq_iou_threshold (0.8), ddq_mode ("box" | "pose").
    detrpose_v2: dict[str, Any] = Field(default_factory=dict)
    # Pyramid levels of the second projector (dual_projector); None = projector_scale. detrpose_v2 uses P3/P4/P5.
    cross_attn_projector_scale: list[Literal["P3", "P4", "P5"]] | None = None
    # detrpose only: across-instance keypoint attention runs over the top-k queries of each group (two-stage
    # proposals are score-sorted); remaining queries skip it. ``0`` means all queries.
    detrpose_across_topk: int = 100
    grouppose_keypoint_dim_downscale: int = 1
    # Part branch (grouppose only): the keypoint indices a second, separately trained copy of the keypoint path
    # outputs (e.g. 23..132 = the 110 face and hand points of COCO-WholeBody). Every other weight is frozen and every
    # other output stays the original model's. Empty = off.
    keypoint_part_branch: list[int] = Field(default_factory=list)
    # Part anchors (needs keypoint_part_branch): the parts as [start, end) keypoint ranges (e.g. [[23, 91], [91, 112],
    # [112, 133]] = face, left hand, right hand of COCO-WholeBody). The branch then runs after the original decoder,
    # reads the feature map around the tight box of each part's original keypoints, and outputs a correction to the
    # original keypoints. Empty = off.
    keypoint_part_anchors: list[list[int]] = Field(default_factory=list)
    # Part units (needs keypoint_part_anchors; training only): the branch is also trained on ground-truth part boxes,
    # of people and of part-only instances (annotations with keypoints of one part and no person, from face / hand
    # datasets), with a learned "no person" query in place of the person query. Part-only instances are left out of
    # matching and of the box / class losses.
    keypoint_part_anchor_units: bool = False
    # Box noise of the part units' boxes: box_noise_scale of "DN-DETR: Accelerate DETR Training by Introducing Query
    # DeNoising" (https://arxiv.org/abs/2203.01305), its default.
    keypoint_part_anchor_noise: float = 0.4
    # Box output (needs keypoint_part_anchors): a person's branch keypoints are "part box centre + head output * part
    # box size" (other channels: the head output), the same function the part units train, so what the units learn is
    # what runs at inference. False: "original keypoint + head output * part box size" (a correction).
    keypoint_part_anchor_box_output: bool = False
    # Part fine map (needs keypoint_part_anchors): the branch reads its own feature map at this stride (8 or 4) in
    # place of the frozen model's stride-12 map. The map is built beside the frozen backbone from a few convolutions
    # on the input image and the frozen map resized, after the Spatial Tuning Adapter of "Real-Time Object Detection
    # Meets DINOv3" (https://arxiv.org/abs/2509.20787). 0 = off.
    keypoint_part_fine_stride: Literal[0, 4, 8] = 0
    # Keypoint fine map (GroupPose keypoint decoder, one feature level): every keypoint token reads a feature map at
    # this stride (8 or 4) in place of the projector's map. Same module as the part fine map
    # (rfdetr.models.part_fine_map), here trained with the whole model: a few convolutions on the input image, fused
    # with the map the keypoint tokens read before (resized). With a part branch (needs
    # keypoint_part_branch_freeze=False) the branch reads the same map, for people and for part units. 0 = off.
    keypoint_fine_stride: Literal[0, 4, 8] = 0
    # Part branch: True = only the branch trains, every other weight is frozen. False (needs keypoint_part_anchors) =
    # the whole model trains with the branch (new backbone, keypoint fine map); the original keypoints of the
    # branch's parts, which give the part boxes, then keep their own loss.
    keypoint_part_branch_freeze: bool = True
    # Block tuning (needs keypoint_part_anchors and keypoint_part_branch_freeze=True): these encoder blocks
    # (zero-based) train in place with the part branch, every other weight stays frozen, and only the part branch's
    # loss reaches them (the frozen decoder reads the projectors' maps detached). After "S2HAND: Accuracy-Preservation Trade-Offs
    # for Hand Specialization in Whole-Body Pose Models" (https://arxiv.org/abs/2611.10416): the hand decoder plus
    # three neighbouring Transformer blocks, picked by their sensitivity to the hand loss
    # (rfdetr.training.block_fisher, TrainConfig.block_fisher_batches). None = off.
    keypoint_part_branch_tune_blocks: list[int] | None = None
    # Part regions (GroupPose keypoint decoder, no part branch): the parts as [start, end) keypoint ranges (e.g.
    # [[23, 91], [91, 112], [112, 133]] = face, left hand, right hand of COCO-WholeBody). From the second decoder
    # layer on, the keypoint tokens of a part read the feature map around the tight box of that part's keypoints from
    # the layer before, in place of the person box, and get that box as an added positional query (zero before
    # training). The whole model trains; no second decoder and no extra tokens. After the per-layer reference
    # regions of "Single-Query Person-Centric Bimanual Hand-Object Interaction Detection"
    # (https://arxiv.org/abs/2609.12155). Empty = off.
    keypoint_part_regions: list[list[int]] = Field(default_factory=list)
    # Part tokens (needs keypoint_part_regions, keypoint_fine_stride and a windowed DINOv2 encoder): the indices of
    # the neighbouring encoder blocks (the ones the block sensitivity probe picks for the face and hand loss) that
    # also run finer tokens of the 8 best-scored face / hand tiles; the result is added to the keypoint fine map
    # (rfdetr.models.part_tokens). Empty = off.
    keypoint_part_tokens: list[int] = Field(default_factory=list)
    # Part tokens: tiles kept per image and the enlargement of a tile (2 = patch 6, 3 = patch 4 at patch 12).
    # COCO-WholeBody val at 672 px, faces and hands of at most a tile's size (48 px), fixed tile grid: all fall in 8
    # tiles in 80% of the images with any, in 16 tiles in 94% (60% and 82% with 11 to 14 people).
    keypoint_part_token_tiles: int = Field(default=8, ge=1)
    keypoint_part_token_zoom: Literal[2, 3] = 2
    # Part tokens: side of a tile in cells of the scored grid (DINOv2: tokens of patch 12, 4 = 48 px; HGNetV2: P3
    # cells of stride 8). With HGNetV2, keypoint_part_tokens are the encoder stages (from 0, neighbouring) a zoomed
    # tile runs through after the stem, and the tiles are scored on the projector's P3 map.
    keypoint_part_token_tile: int = Field(default=4, ge=1)
    # Two-stage proposals of every feature level start 0.05 x 0.05 (RF-DETR's size of level 0) instead of
    # 0.05 x 2**level. Warm start of a multi-level model (HGNetV2 P3 / P4 / P5) from a single-level checkpoint: its
    # encoder box head learned the 0.05 start, and every level holds the checkpoint's map after backbone alignment.
    two_stage_one_proposal_size: bool = False
    # Part tokens: tiles placed at the score peaks without overlap in place of the fixed tile grid (the grid splits a
    # small face or hand over 4 tiles at the median on COCO-WholeBody val at 672 px).
    keypoint_part_token_centred: bool = False
    # Part tokens, training: the tokens the decoder's face and hand keypoint tokens sample most are added to the
    # scorer's targets ("Sparse DETR: Efficient End-to-End Object Detection with Learnable Sparsity",
    # https://arxiv.org/abs/2111.14330, decoder cross-attention map).
    keypoint_part_token_dam: bool = False
    # Part tokens: the part regions the scorer is trained on (a subset of keypoint_part_regions), e.g. face and hands
    # only when the feet are part regions too. Empty = every part region.
    keypoint_part_token_regions: list[list[int]] = Field(default_factory=list)
    # Keypoint fine map: upsample the map the keypoint tokens read with a trainable guided filter guided by the
    # image convolutions, in place of bilinear interpolation alone ("Fast End-to-End Trainable Guided Filter",
    # https://arxiv.org/abs/1803.05619). Starts as the plain fine map. Needs keypoint_fine_stride.
    keypoint_fine_guided: bool = False
    # Keypoint fine map: upsample the map the keypoint tokens read with AnyUp ("AnyUp: Universal Feature
    # Upsampling", ICLR 2026, https://arxiv.org/abs/2510.12764) in place of bilinear interpolation: the paper's
    # model, vendored unchanged (rfdetr.models.anyup), plain windowed attention. Its inputs are the normalized
    # input image (guidance) and the keypoint map (features); its output has the keypoint map's channels. Needs
    # keypoint_fine_stride; not with keypoint_fine_guided.
    keypoint_fine_anyup: bool = False
    # AnyUp weights (URL or file) loaded when the start checkpoint has none. Default: the paper's release
    # (anyup_paper.pth, trained on DINOv2 ViT-S/14 features), downloaded once into torch hub's cache as the paper's
    # hubconf.anyup does. None = AnyUp's own initialisation. Read only with keypoint_fine_anyup.
    keypoint_fine_anyup_weights: str | None = (
        "https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth"
    )
    # AnyUp's weights do not train; the gradient still passes through it. The paper's downstream evaluation trains
    # only a probe on AnyUp's output (Sec. 5.1). Needs keypoint_fine_anyup.
    keypoint_fine_anyup_frozen: bool = False
    # AnyUp's attention window, as a fraction of the image per side (its window_ratio). None = the paper's 0.1. The
    # paper trains with 16 x 16 keys (224 px images, patch 14: AnyUp config/base.yaml), where 0.1 gives each output
    # about 14 keys; on a 56 x 56 keypoint map 0.1 gives 136 and 0.025 gives 13. Needs keypoint_fine_anyup.
    keypoint_fine_anyup_window: float | None = None
    # Gate AnyUp into the bilinear resize: bilinear + gate * (AnyUp - bilinear), one gate per channel starting at 0,
    # so the start is the bilinear map the decoder was trained on (zero-initialised start as ControlNet's zero
    # convolutions, ICCV 2023, https://arxiv.org/abs/2302.05543). Needs keypoint_fine_anyup.
    keypoint_fine_anyup_gated: bool = False
    # Where AnyUp's keys come from. "map": the keypoint map it upsamples (keys and values are that map). "encoder":
    # the encoder's last map (DINOv2 block 12 for out_feature_indexes [3, 6, 9, 12]), the features AnyUp was trained
    # on ("AnyUp", ICLR 2026, Sec. 5, https://arxiv.org/abs/2510.12764); the same attention weights upsample A, that
    # encoder map, added through a zero-initialised 1x1 convolution (ControlNet's zero convolution,
    # https://arxiv.org/abs/2302.05543), and B, the keypoint map, through the gate. Needs keypoint_fine_anyup_gated.
    keypoint_fine_anyup_keys: Literal["map", "encoder"] = "map"
    dual_projector: bool = False
    dual_projector_kp_only: bool = False
    num_keypoints_per_class: list[int] = Field(default_factory=list)
    num_decoder_registers: int = 0
    mask_downsample_ratio: int = 4
    backbone_lora: bool = False
    freeze_encoder: bool = False
    # DINOv3 encoders only: load the encoder's own hub weights even when pretrain_weights is set. Needed to warm-start
    # from a checkpoint with another backbone (its encoder and projector weights are dropped at load time).
    load_encoder_weights: bool = False
    # HGNetV2 encoder: path of a DETRPose checkpoint whose backbone and hybrid encoder are loaded into the encoder and
    # the projector (e.g. the released DETRPose-L COCO weights, detrpose_hgnetv2_l.pth). None = the encoder's weights
    # come from pretrain_weights (or start random). Other encoders ignore it.
    pretrained_encoder: str | None = None
    license: str = "Apache-2.0"
    model_name: str | None = Field(
        default=None,
        description=(
            'Name of the model class stored in training checkpoints (e.g. ``"RFDETRLarge"``). '
            "Set automatically by ``RFDETR.train()`` before saving. "
            "Used by ``RFDETR.from_checkpoint()`` to resolve the correct subclass directly "
            "without inspecting ``pretrain_weights``."
        ),
    )

    @model_validator(mode="after")
    def _check_convnext_divisor(self) -> "ModelConfig":
        """Require input padding to a multiple of 32 for DINOv3 ConvNeXt encoders (stride of their last stage).

        RF-DETR pads every batch and picks multi-scale sizes as multiples of ``patch_size * num_windows``.
        """
        block = self.patch_size * self.num_windows
        if self.encoder.startswith(("dinov3_convnext_", "hgnetv2_")) and block % 32:
            raise ValueError(
                f"DINOv3 ConvNeXt needs patch_size * num_windows to be a multiple of 32, got {block} "
                f"(patch_size={self.patch_size}, num_windows={self.num_windows}). Use patch_size=32, num_windows=1."
            )
        return self

    @model_validator(mode="after")
    def _check_part_branch_training(self) -> "ModelConfig":
        """Reject part-branch option sets the model cannot train."""
        if self.keypoint_fine_stride and self.keypoint_part_fine_stride:
            raise ValueError(
                "keypoint_fine_stride and keypoint_part_fine_stride cannot both be set: with keypoint_fine_stride the "
                "part branch reads the keypoint fine map."
            )
        if not self.keypoint_part_branch_freeze and not self.keypoint_part_anchors:
            raise ValueError("keypoint_part_branch_freeze=False needs keypoint_part_anchors.")
        if self.keypoint_part_regions and self.keypoint_part_branch:
            raise ValueError("keypoint_part_regions cannot be combined with keypoint_part_branch.")
        if self.keypoint_part_tokens and not (self.keypoint_part_regions and self.keypoint_fine_stride):
            raise ValueError("keypoint_part_tokens needs keypoint_part_regions and keypoint_fine_stride.")
        if (self.keypoint_part_token_centred or self.keypoint_part_token_dam) and not self.keypoint_part_tokens:
            raise ValueError("keypoint_part_token_centred and keypoint_part_token_dam need keypoint_part_tokens.")
        if self.keypoint_part_token_regions:
            if not self.keypoint_part_tokens:
                raise ValueError("keypoint_part_token_regions needs keypoint_part_tokens.")
            regions = {tuple(region) for region in self.keypoint_part_regions}
            if any(tuple(region) not in regions for region in self.keypoint_part_token_regions):
                raise ValueError("keypoint_part_token_regions must be part regions (keypoint_part_regions).")
        if self.keypoint_fine_guided and not self.keypoint_fine_stride:
            raise ValueError("keypoint_fine_guided needs keypoint_fine_stride.")
        if self.keypoint_fine_anyup and not self.keypoint_fine_stride:
            raise ValueError("keypoint_fine_anyup needs keypoint_fine_stride.")
        if self.keypoint_fine_anyup and self.keypoint_fine_guided:
            raise ValueError("keypoint_fine_anyup and keypoint_fine_guided cannot both be set (two upsamplers).")
        if self.keypoint_fine_anyup_frozen and not self.keypoint_fine_anyup:
            raise ValueError("keypoint_fine_anyup_frozen needs keypoint_fine_anyup.")
        if self.keypoint_fine_anyup_gated and not self.keypoint_fine_anyup:
            raise ValueError("keypoint_fine_anyup_gated needs keypoint_fine_anyup.")
        if self.keypoint_fine_anyup_keys == "encoder" and not self.keypoint_fine_anyup_gated:
            raise ValueError('keypoint_fine_anyup_keys="encoder" needs keypoint_fine_anyup_gated.')
        if self.keypoint_fine_anyup_window is not None:
            if not self.keypoint_fine_anyup:
                raise ValueError("keypoint_fine_anyup_window needs keypoint_fine_anyup.")
            if not 0 < self.keypoint_fine_anyup_window <= 1:
                window = self.keypoint_fine_anyup_window
                raise ValueError(f"keypoint_fine_anyup_window must be in (0, 1], got {window}.")
        if self.keypoint_fine_stride and self.keypoint_part_branch and self.keypoint_part_branch_freeze:
            raise ValueError(
                "keypoint_fine_stride with keypoint_part_branch needs keypoint_part_branch_freeze=False (the keypoint "
                "fine map is trained with the whole model)."
            )
        if self.keypoint_part_branch_tune_blocks is not None:
            blocks = self.keypoint_part_branch_tune_blocks
            if not blocks or len(set(blocks)) != len(blocks) or min(blocks) < 0:
                raise ValueError(f"keypoint_part_branch_tune_blocks needs distinct block indices >= 0, got {blocks}.")
            if not (self.keypoint_part_branch and self.keypoint_part_anchors and self.keypoint_part_branch_freeze):
                raise ValueError(
                    "keypoint_part_branch_tune_blocks needs keypoint_part_branch, keypoint_part_anchors and "
                    "keypoint_part_branch_freeze=True."
                )
            if self.keypoint_part_fine_stride:
                raise ValueError(
                    "keypoint_part_branch_tune_blocks cannot be combined with keypoint_part_fine_stride: the part "
                    "branch must read the projectors' maps."
                )
        return self

    @model_validator(mode="after")
    def _check_dinov3_vit_patch(self) -> "ModelConfig":
        """Require patch size 16 for DINOv3 ViT encoders (the patch size of the released models)."""
        if self.encoder.startswith("dinov3_vit_") and self.patch_size != 16:
            raise ValueError(f"DINOv3 ViT needs patch_size=16, got patch_size={self.patch_size}.")
        return self

    @model_validator(mode="after")
    def _sync_pe_with_resolution(self) -> "ModelConfig":
        """Auto-update positional_encoding_size when resolution is explicitly provided.

        When a user provides a custom ``resolution`` at construction time (e.g., ``RFDETRLarge(resolution=640)``),
        ``positional_encoding_size`` is updated proportionally, provided the class-default PE is formula-derived
        (``default_pe == default_resolution // patch_size``).

        Configs with a pretrained-specific PE (e.g., ``RFDETRBaseConfig`` with ``positional_encoding_size=37`` for
        DINOv2's native 518 px grid, while ``resolution=560``) are left unchanged.
        """
        if "resolution" not in self.model_fields_set or "positional_encoding_size" in self.model_fields_set:
            return self

        cls = type(self)
        default_resolution = cls.model_fields["resolution"].default
        default_pe = cls.model_fields["positional_encoding_size"].default
        default_patch_size = cls.model_fields["patch_size"].default

        # Skip when any relevant default is not a concrete integer (abstract base
        # class fields have no defaults; required fields use PydanticUndefined,
        # not int).
        if (
            not isinstance(default_resolution, int)
            or not isinstance(default_pe, int)
            or not isinstance(default_patch_size, int)
        ):
            return self

        # Only update PE when the class default is formula-derived from the class
        # default resolution and patch size.
        if default_pe == default_resolution // default_patch_size:
            self.positional_encoding_size = self.resolution // self.patch_size

        return self

    @model_validator(mode="after")
    def _warn_pretrain_compatibility(self) -> "ModelConfig":
        """Warn when overrides are likely to prevent published pretrained weights from loading.

        Three cases:

        1. ``pretrain_weights`` was explicitly set to ``None`` and the variant
           has a non-``None`` default → warn that the model is being initialised from scratch.
        2. ``pretrain_weights`` was explicitly set to a non-``None`` custom path
           → suppress the architecture-override check (we cannot know the architecture stored in a user-supplied
           checkpoint at config time). The load-time partial-load detector in
           :func:`rfdetr.models.weights.load_pretrain_weights` covers this case by inspecting the checkpoint contents
           directly.
        3. ``pretrain_weights`` is the variant's published default → check
           architecture-affecting fields against the variant defaults and emit a single consolidated warning listing
           every load-breaking override.

        The warning class is :class:`PretrainWeightsCompatibilityWarning` (a :class:`UserWarning` subclass), silenceable
        via the standard ``warnings.filterwarnings`` machinery.
        """
        cls = type(self)
        fields_set = self.model_fields_set
        pretrain_user_set = "pretrain_weights" in fields_set

        if pretrain_user_set and self.pretrain_weights is None:
            default_pretrain = cls.model_fields["pretrain_weights"].default
            if default_pretrain is not PydanticUndefined and default_pretrain is not None:
                warnings.warn(
                    f"{cls.__name__} was instantiated with pretrain_weights=None. "
                    f"The model will be initialised from scratch, which typically "
                    f"produces lower accuracy than fine-tuning from the published "
                    f"checkpoint ({default_pretrain!r}).",
                    PretrainWeightsCompatibilityWarning,
                    stacklevel=2,
                )
            return self

        if pretrain_user_set and self.pretrain_weights is not None:
            # Custom checkpoint: architecture overrides may match what the
            # checkpoint was trained with.  Defer to the load-time partial-load
            # detector which can read the file.
            # Exception: when the user explicitly passes the variant's own
            # published-default path string (e.g. ``"rf-detr-nano.pth"``), it
            # IS the published checkpoint — treat it as case 3 so architecture-
            # override checks still apply.  Compare after expand_path so bare
            # filenames resolve to the same cache-dir path as self.pretrain_weights.
            _default_pretrain = cls.model_fields["pretrain_weights"].default
            if _default_pretrain is not None and _default_pretrain is not PydanticUndefined:
                _expanded_default = cls.expand_path(_default_pretrain)
                if self.pretrain_weights != _expanded_default:
                    return self
                # Falls through to case-3 when the user passed the exact variant default.
            else:
                return self

        # `pretrain_weights` is the variant's published default — check
        # architecture overrides against the class defaults.
        # Skip entirely when this variant has no published checkpoint (default
        # is None/PydanticUndefined); warning would reference "(None)" which is
        # misleading and confusing for users of the abstract base config.
        _class_default_pretrain = cls.model_fields["pretrain_weights"].default
        if _class_default_pretrain is None or _class_default_pretrain is PydanticUndefined:
            return self

        overrides: list[tuple[str, Any, Any]] = []

        # Fields that, when explicitly overridden to any value other than the
        # variant default, prevent the published checkpoint from loading cleanly.
        # Includes major architecture knobs, "less obvious" knobs (bbox_reparam,
        # lite_refpoint_refine, layer_norm, two_stage), defense-in-depth for
        # fields that currently raise hard errors (patch_size, segmentation_head),
        # and num_channels (loads via heuristic but result isn't real pretrained
        # weights for the new input domain).
        breaking_fields: tuple[str, ...] = (
            "encoder",
            "hidden_dim",
            "dec_layers",
            "num_windows",
            "sa_nheads",
            "ca_nheads",
            "dec_n_points",
            "out_feature_indexes",
            "projector_scale",
            "bbox_reparam",
            "lite_refpoint_refine",
            "layer_norm",
            "two_stage",
            "patch_size",
            "segmentation_head",
            "num_channels",
        )
        # Fields where only an *increase* above the variant default is load-breaking:
        # num_queries / group_detr add slots whose shape differs — decrease is fine.
        breaking_on_increase: tuple[str, ...] = (
            "num_queries",
            "group_detr",
        )

        for name in breaking_fields:
            if name not in fields_set:
                continue
            field_info = cls.model_fields.get(name)
            if field_info is None or field_info.is_required():
                continue
            default = field_info.default
            if default is PydanticUndefined:
                continue
            current = getattr(self, name)
            if current != default:
                overrides.append((name, current, default))

        for name in breaking_on_increase:
            if name not in fields_set:
                continue
            field_info = cls.model_fields.get(name)
            if field_info is None or field_info.is_required():
                continue
            default = field_info.default
            if default is PydanticUndefined or not isinstance(default, int):
                continue
            current = getattr(self, name)
            if isinstance(current, int) and current > default:
                overrides.append((name, current, default))

        # ``mask_downsample_ratio`` only affects segmentation models — skip on
        # detector-only variants to avoid a misleading "weights won't load" warning.
        if "mask_downsample_ratio" in fields_set and self.segmentation_head:
            _mdr_info = cls.model_fields.get("mask_downsample_ratio")
            if _mdr_info is not None and not _mdr_info.is_required():
                _mdr_default = _mdr_info.default
                if _mdr_default is not PydanticUndefined:
                    _mdr_current = self.mask_downsample_ratio
                    if _mdr_current != _mdr_default:
                        overrides.append(("mask_downsample_ratio", _mdr_current, _mdr_default))

        if overrides:
            default_pretrain = cls.model_fields["pretrain_weights"].default
            lines = "\n".join(
                f"  {name}: {current!r} (variant default: {default!r})" for name, current, default in overrides
            )
            warnings.warn(
                f"{cls.__name__} was instantiated with overrides that differ from the variant "
                f"defaults in ways that prevent the published pretrained weights "
                f"({default_pretrain!r}) from loading correctly:\n"
                f"{lines}\n"
                "Loading the checkpoint with this configuration will leave significant portions "
                "of the model randomly initialised, which typically produces lower accuracy. "
                "To suppress this warning: revert the override(s), pick a variant whose defaults "
                "match, or pass pretrain_weights=None to acknowledge that you intend to train "
                "from scratch.",
                PretrainWeightsCompatibilityWarning,
                stacklevel=2,
            )

        return self

    @field_validator("pretrain_weights", mode="before")
    @classmethod
    def expand_path(cls, v: PathLikeStr | None) -> str | None:
        """Expand and resolve the pretrain_weights path.

        Bare filenames (no directory component, e.g. ``rf-detr-base.pth``) are resolved to the model cache directory so
        weights land in a stable, user-configurable location (``~/.roboflow/models`` by default, or the path set via the
        ``RF_HOME`` environment variable) instead of CWD.

        Paths that already contain a directory separator (e.g. ``~/models/x.pth``, ``/abs/path/x.pth``,
        ``models/x.pth``) are normalised with ``os.path.realpath`` as before.
        """
        if v is None:
            return v
        expanded = os.path.expanduser(os.fspath(v))
        if not os.path.dirname(expanded):
            # Bare filename → use model cache dir so weights don't land in CWD.
            from rfdetr.assets.model_weights import get_model_cache_dir

            return os.path.join(get_model_cache_dir(), expanded)
        return os.path.realpath(expanded)

    @field_validator("device", mode="before")
    @classmethod
    def _normalize_device(cls, v: Any) -> str:
        """Normalize supported device inputs to a canonical torch-style string.

        Args:
            v: Device specifier provided by callers. Supported values are
                ``str`` (for example ``"cpu"``, ``"cuda"``, ``"cuda:1"``) and ``torch.device``.

        Returns:
            Canonical string form of the parsed device (for example ``"cuda:1"``).

        Raises:
            ValueError: If a string value cannot be parsed as a valid torch device.
            ValueError: If ``v`` is not a string or ``torch.device``.
        """
        if isinstance(v, torch.device):
            return str(v)
        if isinstance(v, str):
            try:
                return str(torch.device(v))
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"Invalid device specifier: {v!r}.") from exc
        raise ValueError("device must be a string or torch.device.")


class RFDETRBaseConfig(ModelConfig):
    """The configuration for an RF-DETR Base model."""

    encoder: EncoderName = "dinov2_windowed_small"
    hidden_dim: int = 256
    patch_size: int = 14
    num_windows: int = 4
    dec_layers: int = 3
    sa_nheads: int = 8
    ca_nheads: int = 16
    dec_n_points: int = 2
    num_queries: int = 300
    num_select: int = 300
    projector_scale: list[Literal["P3", "P4", "P5"]] = ["P4"]
    out_feature_indexes: list[int] = [2, 5, 8, 11]
    pretrain_weights: PathLikeStr | None = "rf-detr-base.pth"
    resolution: int = 560
    positional_encoding_size: int = 37


class RFDETRLargeDeprecatedConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Large model."""

    encoder: EncoderName = "dinov2_windowed_base"
    hidden_dim: int = 384
    sa_nheads: int = 12
    ca_nheads: int = 24
    dec_n_points: int = 4
    projector_scale: list[Literal["P3", "P4", "P5"]] = ["P3", "P5"]
    pretrain_weights: PathLikeStr | None = "rf-detr-large.pth"


class RFDETRNanoConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Nano model."""

    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 2
    patch_size: int = 16
    resolution: int = 384
    positional_encoding_size: int = 24
    pretrain_weights: PathLikeStr | None = "rf-detr-nano.pth"


class RFDETRSmallConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Small model."""

    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 3
    patch_size: int = 16
    resolution: int = 512
    positional_encoding_size: int = 32
    pretrain_weights: PathLikeStr | None = "rf-detr-small.pth"


class RFDETRMediumConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Medium model."""

    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 16
    resolution: int = 576
    positional_encoding_size: int = 36
    pretrain_weights: PathLikeStr | None = "rf-detr-medium.pth"


# res 704, ps 16, 2 windows, 4 dec layers, 300 queries, ViT-S basis
class RFDETRLargeConfig(ModelConfig):
    """Configuration for the RF-DETR Large model variant."""

    encoder: Literal["dinov2_windowed_small"] = "dinov2_windowed_small"
    hidden_dim: int = 256
    dec_layers: int = 4
    sa_nheads: int = 8
    ca_nheads: int = 16
    dec_n_points: int = 2
    num_windows: int = 2
    patch_size: int = 16
    projector_scale: list[Literal["P3", "P4", "P5"]] = ["P4"]
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_classes: int = 90
    positional_encoding_size: int = 704 // 16
    pretrain_weights: PathLikeStr | None = "rf-detr-large-2026.pth"
    resolution: int = 704
    # Explicit so populate_args and _build_args_from_configs agree.
    # ModelConfig does not define these fields; without them the legacy path
    # picks up populate_args defaults (num_select=100) while the PTL path falls
    # back to TrainConfig.num_select (300), causing a postprocess mismatch.
    num_queries: int = 300
    num_select: int = 300


class RFDETRSegPreviewConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Preview model."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int = 432
    positional_encoding_size: int = 36
    num_queries: int = 200
    num_select: int = 200
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-preview.pt"
    num_classes: int = 90


class RFDETRSegNanoConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Nano model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 1
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int = 312
    positional_encoding_size: int = 312 // 12
    num_queries: int = 100
    num_select: int = 100
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-nano.pt"
    num_classes: int = 90


class RFDETRSegSmallConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Small model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int = 384
    positional_encoding_size: int = 384 // 12
    num_queries: int = 100
    num_select: int = 100
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-small.pt"
    num_classes: int = 90


class RFDETRSegMediumConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Medium model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 5
    patch_size: int = 12
    resolution: int = 432
    positional_encoding_size: int = 432 // 12
    num_queries: int = 200
    num_select: int = 200
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-medium.pt"
    num_classes: int = 90


class RFDETRSegLargeConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Large model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 5
    patch_size: int = 12
    resolution: int = 504
    positional_encoding_size: int = 504 // 12
    num_queries: int = 200
    num_select: int = 200
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-large.pt"
    num_classes: int = 90


class RFDETRSegXLargeConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation XLarge model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 6
    patch_size: int = 12
    resolution: int = 624
    positional_encoding_size: int = 624 // 12
    num_queries: int = 300
    num_select: int = 300
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-xlarge.pt"
    num_classes: int = 90


class RFDETRSeg2XLargeConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation 2XLarge model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 6
    patch_size: int = 12
    resolution: int = 768
    positional_encoding_size: int = 768 // 12
    num_queries: int = 300
    num_select: int = 300
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-xxlarge.pt"
    num_classes: int = 90


class RFDETRKeypointPreviewConfig(RFDETRBaseConfig):
    """Configuration for the preview keypoint model."""

    use_grouppose_keypoints: bool = True
    dual_projector: bool = True
    dual_projector_kp_only: bool = True
    num_keypoints_per_class: list[int] = [17]
    keypoint_cross_attn: bool = True
    inter_instance_kp_attn: bool = False
    grouppose_keypoint_dim_downscale: int = 1
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int = 576
    positional_encoding_size: int = 576 // 12
    num_queries: int = 100
    num_select: int = 100
    pretrain_weights: PathLikeStr | None = "rf-detr-keypoint-preview-xlarge.pth"
    num_classes: int = 90


class TrainConfig(BaseConfig):
    """Training hyperparameters and auto-batching configuration.

    Notes:
        * ``auto_batch_target_effective`` is interpreted as the **global**
          effective batch size target. In multi-GPU / multi-node runs the auto-batch resolver derives a per-device
          target by dividing this value across ``devices * num_nodes`` before selecting ``grad_accum_steps``.
    """

    # extra="forbid" arms BaseConfig.catch_typo_kwargs so typo'd train() kwargs (e.g. ``epoch`` instead of
    # ``epochs``) raise with a helpful message instead of being silently ignored.  Legacy kwargs handled by
    # RFDETR.train() (resolution/device/callbacks/start_epoch/do_benchmark) are popped before construction.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    lr: float = 1e-4
    lr_encoder: float = 1.5e-4
    # LR of the projectors and the keypoint fine map (``rfdetr.training.param_groups.NEW_PART_PREFIXES``): the parts
    # that start from random weights when a trained decoder gets a new encoder. None = ``lr``, as before.
    lr_new_parts: float | None = Field(default=None, gt=0)
    # LR of the encoder blocks tuned with the part branch (ModelConfig.keypoint_part_branch_tune_blocks). None = the
    # encoder's layer-decayed LR. S2HAND (https://arxiv.org/abs/2611.10416): decoder 2e-5, tuned blocks 2e-6.
    lr_tune_blocks: float | None = Field(default=None, gt=0)
    # S2HAND split ("S2HAND: Accuracy-Preservation Trade-Offs for Hand Specialization in Whole-Body Pose Models",
    # https://arxiv.org/abs/2611.10416: hand branch 2e-5, tuned encoder blocks 2e-6, the rest frozen).
    # lr_part_pieces: LR of the pieces the part-region model adds (``rfdetr.training.param_groups.PART_PIECE_PREFIXES``:
    # part regions, part units, part tokens, keypoint fine map). lr_part_token_blocks: LR of the encoder blocks that
    # run the part tokens (ModelConfig.keypoint_part_tokens).
    # train_only_part_pieces: only those two train, everything else stays as loaded. None / False = off.
    lr_part_pieces: float | None = Field(default=None, gt=0)
    lr_part_token_blocks: float | None = Field(default=None, gt=0)
    # LR of the keypoint fine map's AnyUp gate (ModelConfig.keypoint_fine_anyup_gated): 256 numbers that start at 0
    # and must reach about 1 for AnyUp to count. AdamW moves a weight by about LR x (mean gradient / RMS gradient) per
    # step; the comet2d_anyup_gated run measured that ratio at 0.15 for the gate (its Adam state at epoch 3), so the
    # gate rose about 0.0035 per 2,665 steps at 5e-5. None = the gate trains at lr.
    lr_anyup_gate: float | None = Field(default=None, gt=0)
    train_only_part_pieces: bool = False
    # New heads first (needs ModelConfig.keypoint_part_regions): only the part-region pieces train
    # (``rfdetr.training.param_groups.PART_REGION_PREFIXES``); the loaded model stays exactly as trained. A second run
    # that starts from this run's checkpoint with the option off then trains everything: head first, then all, after
    # "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution"
    # (https://arxiv.org/abs/2202.10054). False = off.
    part_region_heads_only: bool = False
    # Start of the part-region pieces (needs ModelConfig.keypoint_part_regions; applied after pretrain_weights, never
    # on a resume): path of a checkpoint of a part-anchor model with box output. Its in-box head, part-box positional
    # query, "no person" token and (with keypoint_fine_stride) the keypoint fine map's image convolutions are copied
    # in place of the zero / random start (rfdetr.models.weights.load_part_region_init). None = off.
    part_region_init_weights: str | None = None
    # Block sensitivity probe on these keypoints only ([start, end) ranges, e.g. the face and hands): the probe's
    # loss is the keypoint loss of these keypoints; box, class and every other keypoint get weight 0
    # (rfdetr.training.block_fisher.restrict_loss_to_keypoints). Needs block_fisher_batches > 0. Empty = the whole
    # training loss.
    block_fisher_keypoints: list[list[int]] = Field(default_factory=list)
    # Block sensitivity probe (rfdetr.training.block_fisher): > 0 = no optimizer step is taken; for the first this
    # many batches the squared gradients of the loss are summed per encoder block, then every rank writes
    # ``<output_dir>/block_fisher_rank<r>.json``. Run with keypoint_part_branch_tune_blocks = every block. 0 = off.
    block_fisher_batches: int = Field(default=0, ge=0)
    batch_size: int | Literal["auto"] = 4
    # Gradient accumulation is an explicit opt-in, not a silent default: max out batch_size for the GPU first
    # and raise this only when memory forces a smaller physical batch. Defaulting to 1 (was 4) drops the
    # default effective batch from 16 to 4 — a training-semantics change, see CHANGELOG. Runs with
    # batch_size="auto" are unaffected: the auto-batch probe overwrites this field (see RFDETR.train).
    grad_accum_steps: int = 1
    # Batch size for the validation, test and predict dataloaders. None (the default) inherits the resolved
    # train batch size, i.e. exactly the pre-existing behavior. Evaluation runs under no_grad, so it avoids
    # autograd activation storage, but in-fit validation still shares device memory with the model and optimizer
    # state and needs memory for its own forward outputs. A train batch_size lowered to fit an optimizer step can
    # therefore still unnecessarily shrink eval batches. The `eval_` prefix (not `val_`) matches the other
    # evaluation-side knobs here (eval_ema_only, eval_max_dets, eval_interval, eval_masks_head_resolution)
    # and reflects that this governs all three eval loaders, not validation alone. Unlike batch_size it
    # accepts no "auto": it is never probed, and an explicit value stays usable even when batch_size="auto"
    # has not been resolved.
    eval_batch_size: int | None = None
    # Pad every training image's targets to this many rows so the loss keeps one shape across batches. XLA keys
    # its compiled graph on shapes, and the detection loss is shaped by the ground-truth box count, so on TPU an
    # unpadded run recompiles whenever a batch presents a new per-image box-count tuple. ``None`` keeps the
    # variable-length path, which is what CUDA wants. Composes with ``pack_targets``: padding runs first in the
    # collate seam, so the packer always sees one shape.
    pad_targets_to: int | None = None
    # Global effective batch size target, divided across devices and nodes. This is a floor, not a cap: the probe
    # only raises grad_accum_steps to *reach* it (see recommend_grad_accum_steps), and never shrinks the micro-batch
    # to hold it. Once the probed micro-batch already meets or exceeds this value, grad_accum_steps stays at 1 and
    # the effective batch is simply whatever fit in memory — so it grows with VRAM while lr stays put. Pin
    # batch_size to a concrete integer when training semantics must match across GPUs of different sizes.
    auto_batch_target_effective: int = 16
    # Auto-batch probe: worst-case assumptions when batch_size="auto".
    auto_batch_max_targets_per_image: int = 100
    auto_batch_ema_headroom: float = 0.7  # scale safe batch by this when use_ema=True (EMA uses extra memory)
    epochs: int = 100
    resume: PathLikeStr | None = None
    ema_decay: float = 0.993
    ema_tau: int = 100
    checkpoint_interval: int = Field(default=10, ge=1)
    # COMET3D: False keeps only the newest checkpoint_<epoch>.ckpt (the resume file; Lightning deletes the previous
    # one only after the new one is written). True keeps every archive, as upstream does.
    keep_epoch_checkpoints: bool = False
    skip_best_epochs: int = Field(default=0, ge=0)
    smooth_alpha: float = 0.0
    warmup_epochs: float = 0.0
    lr_vit_layer_decay: float = 0.8
    lr_component_decay: float = 0.7
    drop_path: float = 0.0
    cls_loss_coef: float = 1.0
    # Detection-vs-keypoint distinction is derived by callers via `include_keypoints`, not
    # stored on this field. See rfdetr.datasets.transforms.AlbumentationsWrapper.from_config
    # for the None/[]/[...] tri-state contract applied at the augmentation-pipeline boundary.
    keypoint_flip_pairs: list[int] = Field(default_factory=list)
    keypoint_l1_loss_coef: float = 0
    keypoint_findable_loss_coef: float = 0
    keypoint_visible_loss_coef: float = 0
    keypoint_nll_loss_coef: float = 0
    # detrpose_v2 (original DETRPose terms): OKS loss, VFL with OKS target on the pose score, OKS matching cost.
    keypoint_oks_loss_coef: float = 4.0
    keypoint_vfl_loss_coef: float = 2.0
    keypoint_oks_cost_coef: float = 4.0
    # GroupPose: DETRPose's OKS loss and OKS matching cost ("DETRPose: Real-time end-to-end transformer model for
    # multi-person pose estimation", https://arxiv.org/abs/2506.13027; DETRPose-L config: loss_oks 4.0, cost_oks 4.0),
    # taken per COCO-WholeBody part (rfdetr.models.part_oks). 0 = off (the GroupPose default so far).
    keypoint_part_oks_loss_coef: float = 0.0
    keypoint_part_oks_cost_coef: float = 0.0
    # Per-part factor on keypoint_oks_sigmas in the OKS loss and matching cost only (never in evaluation), e.g.
    # {face: 0.5, lefthand: 0.5, righthand: 0.5}; parts: body, foot, face, lefthand, righthand.
    keypoint_oks_sigma_scale: dict[str, float] = Field(default_factory=dict)
    # DETRPose KSVF (https://arxiv.org/abs/2506.13027, Table 6): the score target of a matched person with labelled
    # keypoints is its whole-body OKS (official keypoint_oks_sigmas) in place of the box IoU. Needs
    # keypoint_oks_sigmas.
    keypoint_score_oks: bool = False
    # GroupPose contrastive keypoint denoising (rfdetr.models.keypoint_dn; training only): positive / negative pairs
    # per image at most (DETRPose 20; 0 = off), label noise (DINO and DETRPose 0.5) and box noise (DINO 0.4,
    # config/DINO/DINO_4scale.py). The keypoint noise is in OKS of keypoint_oks_sigmas x keypoint_oks_sigma_scale.
    keypoint_dn_number: int = Field(default=0, ge=0)
    keypoint_dn_label_noise_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    keypoint_dn_box_noise_scale: float = Field(default=0.4, ge=0.0)
    # FAMO (NeurIPS'23) balancing of the five COCO-WholeBody parts: dynamic part shares (start = the shares of
    # keypoint_loss_weights) so a part whose loss stalls gains weight; needs 133 keypoint_loss_weights.
    keypoint_famo: bool = False
    keypoint_famo_lr: float = 0.025
    keypoint_famo_gamma: float = 0.01
    keypoint_oks_sigmas: list[float] | None = None
    # Per-keypoint loss weights (length = max keypoints per class). The keypoint loss becomes a weighted mean over
    # each target's valid keypoints, so a group's share of the loss is set by its weights, not its keypoint count.
    keypoint_loss_weights: list[float] | None = None
    # "webdataset" streams pre-packed tar shards instead of loose image files; see
    # rfdetr.datasets.webdataset for the packer and the sizing contract it imposes on the loaders.
    dataset_file: DatasetFile = "roboflow"
    square_resize_div_64: bool = True
    dataset_dir: PathLikeStr | None
    output_dir: PathLikeStr = "output"
    # See MultiScale: "per-batch" (default) / "per-sample" / "off"; True and False alias "per-batch" and "off".
    # XLA/TPU: every distinct (H, W) triggers a separate graph compilation. Set multi_scale=False
    # for a static shape (zero recompilations after the first batch) when training on TPU.
    multi_scale: MultiScale = MultiScale.PER_BATCH
    expanded_scales: bool = True
    use_ema: bool = True
    ema_update_interval: int = 1
    # Validation-only: also evaluate the base model, on top of the model validation already forwards
    # through. Validation evaluates exactly ONE model by default — the EMA-averaged weights when
    # use_ema=True, the base weights otherwise — because the EMA model is the one best-checkpoint
    # selection ships and the base-model pass is diagnostic. Dropping it removes one full forward pass
    # over the validation set per epoch (measured ~3-3.5% of epoch time). Set eval_base_model=True to
    # restore the base+EMA comparison: validation_step then forwards the base model and COCOEvalCallback
    # runs the EMA model in a second no_grad pass, exactly as it did before this default existed.
    # Inert when use_ema=False — the base model is the selected model, so it is evaluated either way.
    # Metric-key routing: val/mAP_50_95 (and val/mAP_50, val/mAR, val/segm_mAP_*) always report the
    # model that was evaluated first-class — the base model when eval_base_model=True, otherwise the
    # selected (EMA) model, mirrored from the EMA track by COCOEvalCallback so every scheduler,
    # early-stopping hook, checkpoint monitor and dashboard watching the primary key keeps receiving a
    # real number. val/ema_* is always the EMA track and is what the EMA checkpoint monitor reads.
    # The EMA-only path mirrors aggregate mAP/mAR and per-class AP onto the primary namespace; val/ema_* remains
    # available for explicit EMA monitors. The printed summary table is titled "val (ema)" when the base model was
    # not evaluated. val/F1 has no parallel EMA-tracked
    # accumulator and always follows validation_step's own forward — under the default that is the EMA
    # model, which now agrees with the mAP under the same key.
    eval_base_model: bool = False
    # Deprecated: superseded by eval_base_model (removal in v1.13). Evaluating only the EMA model is now
    # the default, so this no-op flag remains through the 0.3-cycle deprecation window; setting it emits a
    # FutureWarning. It still requires use_ema=True and contradicts eval_base_model=True.
    eval_ema_only: bool = False
    num_workers: int = 2
    weight_decay: float = 1e-4
    # False: no weight decay on biases and normalisation layers outside the encoder (the encoder never has any).
    weight_decay_norm_bias: bool = True
    amp_dtype: AmpDtype = Field(
        default=_AMP_DTYPE_DEFAULT,
        description=(
            "Mixed-precision training precision. Sole live authority for AMP enable+dtype; see "
            "_resolve_amp_dtype for the deprecated ModelConfig.amp fold-in. "
            "None disables autocast (full fp32). "
            "On TPU, 'auto' and 'bf16' select XLA's bf16-true precision. "
            "Elsewhere, 'auto' selects bf16-mixed on CUDA GPUs with native bf16 (Ampere and newer) and fp16 otherwise, "
            "including pre-Ampere GPUs such as the T4 and V100, where bf16 is only emulated. "
            "'bf16' selects bfloat16 (with a warning where it is only emulated; falls back to fp16 with a warning if "
            "unsupported). "
            "'fp16' selects fp16 on supported CUDA/MPS backends. "
            "Explicit XLA uses full fp32 until CPU/GPU PJRT BF16 execution is verified. "
            "'fp8' uses Lightning's Transformer Engine precision plugin and requires a supported NVIDIA GPU; "
            "an explicit 'fp8' is honored even if the deprecated ModelConfig.amp=False. "
            "Any non-default value here always wins over the deprecated ModelConfig.amp. "
            "The direct CPU accelerator always uses full fp32."
        ),
    )
    best_model_metric: Literal["map", "mar", "map_weighted", "map_weighted_pareto"] = Field(
        default="map",
        description=(
            "Validation metric that selects the best checkpoint, and (when early_stopping=True) "
            "that early stopping monitors. 'map' (default) uses the task's mAP@50:95 (keypoint OKS "
            "AP, segmentation mask AP, or box AP). 'mar' uses box mAR at the configured eval_max_dets "
            "for detection and segmentation, and keypoint mAR (OKS-based) at fixed COCO maxDets=20. "
            "Segmentation mAR is box-level because torchmetrics does not expose a separate mask mAR. "
            "'map_weighted' (keypoints, needs keypoint_part_metrics=True) uses the part-weighted COCO-WholeBody AP: "
            "per-part OKS AP (body, foot, face, left/right hand) weighted by keypoint_part_weights. "
            "'map_weighted_pareto' only counts an epoch as better when the weighted AP rises and no part listed in "
            "keypoint_pareto_parts (body, foot, face, lefthand, righthand, wholebody) falls below its value at the "
            "current best epoch by more than its noise tolerance: no part may be traded for another."
        ),
    )
    # COCO-WholeBody (133 kp) per-part keypoint AP during validation: logs keypoint_map_<part>, keypoint_map_weighted
    # (weights below) and keypoint_map_hmean (harmonic mean of the parts).
    keypoint_part_metrics: bool = False
    keypoint_part_weights: dict[str, float] = Field(
        default_factory=lambda: {"body": 0.25, "foot": 0.10, "face": 0.15, "lefthand": 0.25, "righthand": 0.25}
    )
    # Part -> noise tolerance in AP units (0.001 = 0.1 AP) for best_model_metric='map_weighted_pareto'.
    keypoint_pareto_parts: dict[str, float] = Field(default_factory=dict)
    # Epoch -> square training/validation resolution from that epoch on (e.g. {10: 672}); empty = fixed resolution.
    resolution_schedule: dict[int, int] = Field(default_factory=dict)
    # Short epochs: each epoch trains on one of ``epoch_splits`` disjoint parts of the training set, reshuffled every
    # ``epoch_splits`` epochs (1 = the whole set every epoch). Every epoch-unit setting then counts short epochs.
    epoch_splits: int = Field(default=1, ge=1)
    # No-augmentation epochs: the last ``no_aug_epochs`` epochs train without scale jitter and multi-scale, every image
    # resized straight to ``ModelConfig.resolution`` (the horizontal flip stays), after ``no_aug_epoch`` of the
    # released configs of "Real-Time Object Detection Meets DINOv3" (https://arxiv.org/abs/2509.20787). 0 = off.
    no_aug_epochs: int = Field(default=0, ge=0)
    # Backbone alignment (``rfdetr.training.backbone_align``): path of a checkpoint whose backbone is the frozen
    # teacher. The model's encoder and projectors then train only to reproduce the teacher's backbone maps (L2, after
    # "FitNets: Hints for Thin Deep Nets", https://arxiv.org/abs/1412.6550); everything else is frozen and no label is
    # used. ``backbone_align_teacher_config`` lists the model settings in which the teacher's backbone differs from the
    # model's (``encoder``, ``patch_size``, ``num_windows``, ``positional_encoding_size``). None = off.
    backbone_align_teacher: str | None = None
    backbone_align_teacher_config: dict[str, Any] = Field(default_factory=dict)
    # Feature distillation (``rfdetr.training.feature_distill``): path of a checkpoint of the same architecture whose
    # backbone is a frozen teacher. The model trains as usual plus ``distill_weight`` x the feature loss of "PKD:
    # General Distillation Framework for Object Detectors via Pearson Correlation Coefficient"
    # (https://arxiv.org/abs/2207.02039; 10 = its weight with a one-stage teacher, 6 with a two-stage teacher). The
    # training images are built at ``distill_teacher_resolution``: the teacher reads them at that scale, the model
    # resized down to ``ModelConfig.resolution`` ("Multi-Scale Aligned Distillation for Low-Resolution Detection",
    # https://arxiv.org/abs/2109.06875). None = off.
    distill_teacher: str | None = None
    distill_teacher_resolution: int | None = Field(default=None, gt=0)
    distill_weight: float = Field(default=10.0, gt=0)
    # Start from ``pretrain_weights`` with the checkpoint's keypoint precision outputs as trained. False (default):
    # they are reset to unit values, which suits a new dataset or keypoint schema. True: for a run that continues a
    # trained model on the same data (e.g. feature distillation), so its person scores and uncertainty loss start
    # where the checkpoint left them.
    keep_keypoint_precision: bool = False
    # DINOv3 feature distillation (``rfdetr.training.dinov3_distill``): Hugging Face id (or local directory) of a frozen
    # DINOv3 ViT whose block maps the model's DINOv2 blocks at ``out_feature_indexes`` learn through one linear
    # projector each (negative cosine loss), after "RT-DETRv4: Painlessly Furthering Real-Time Object Detection with
    # Vision Foundation Models" (https://arxiv.org/abs/2510.25257). The loss is on from epoch
    # ``dinov3_distill_start_epoch``; that epoch the ``plateau_swa`` LR schedule restarts (best value and patience
    # cleared, LR factor back to 1). Starting weight ``dinov3_distill_weight``, then GAM moves it each epoch end so the
    # DINOv2 encoder's share of the gradient L1 norm stays in ``rho +- delta`` percent (RT-DETRv4 L model: weight 15,
    # rho 2, delta 0.1). None = off. ``dinov3_distill_blocks``: the blocks distilled, a subset of
    # ``out_feature_indexes`` (teacher maps after the same block numbers); None = all of them. RT-DETRv4 distills one
    # feature, the deepest one before its fusion neck (AIFI output F5, Table 3).
    dinov3_distill_teacher: str | None = None
    dinov3_distill_blocks: list[int] | None = None
    dinov3_distill_start_epoch: int = Field(default=0, ge=0)
    dinov3_distill_weight: float = Field(default=15.0, gt=0)
    dinov3_distill_gam: bool = True
    dinov3_distill_gam_rho: float = Field(default=2.0, gt=0, lt=100)
    dinov3_distill_gam_delta: float = Field(default=0.1, ge=0)
    early_stopping: bool = False
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001
    early_stopping_use_ema: bool = False
    progress_bar: Literal["tqdm", "rich"] | None = None  # Progress bar style: "rich", "tqdm", or None to disable.
    tensorboard: bool = True
    wandb: bool = False
    mlflow: bool = False
    clearml: bool = False  # Not yet implemented — reserved for future use.
    project: str | None = None
    run: str | None = None
    class_names: list[str] | None = None
    run_test: bool = False
    eval_max_dets: int = 500
    eval_interval: int = 1
    log_per_class_metrics: bool = False
    eval_backend: CocoEvalBackend = Field(
        default="vernier",
        description=(
            "COCO evaluation backend used for validation and test mAP. All four ship with 'rfdetr[train]' and "
            "produce identical metrics; 'vernier' is the default and computes fastest, both several times "
            "faster than 'faster_coco_eval', the previous evaluator. 'ufcoco' selects ultrafast-pycocotools."
        ),
    )
    # Segmentation only. Skip upsampling predicted masks to full image resolution during
    # validation/test, returning them at the mask head's native (lower) resolution instead —
    # cheaper, but ground-truth masks must then be compared at that same lower resolution
    # (handled in COCOEvalCallback). No effect on non-segmentation models or on inference output
    # (RFDETR.predict always upsamples regardless of this flag).
    # Metric comparability: GT masks are nearest-downsized to the mask head's native resolution
    # (e.g. 512x512 -> ~16x16) before comparison, so val/segm_mAP under this flag is NOT
    # comparable to a full-resolution run — small objects can collapse to empty masks at the
    # lower resolution, and IoU is computed on a coarser pixel grid either way.
    eval_masks_head_resolution: bool = False
    aug_config: Optional[Dict[str, Any]] = None
    scale_jitter: bool = True
    augmentation_backend: AugmentationBackend | Literal["cpu", "auto"] = "cpu"
    save_dataset_grids: bool = False

    @field_validator("multi_scale", mode="before")
    @classmethod
    def _coerce_multi_scale(cls, v: Any) -> Any:
        """Map the boolean spellings to members: ``True`` is ``"per-batch"`` (the old default), ``False`` is
        ``"off"``."""
        return MultiScale.from_value(v) if isinstance(v, bool) else v

    @field_serializer("multi_scale")
    def _serialize_multi_scale(self, value: MultiScale) -> str:
        """Serialize the mode to its plain string value so ``model_dump`` stays JSON-safe."""
        return value.value

    @field_validator("augmentation_backend", mode="before")
    @classmethod
    def _coerce_augmentation_backend(cls, v: Any) -> Any:
        """Map legacy backend name strings (``"gpu"``, ``"tv"``, ``"albu"``) to their current form.

        ``"cpu"``/``"auto"`` pass through unchanged — they are auto-pick sentinels resolved lazily by
        :meth:`AugmentationBackend.from_str` at dataset-build time, not at config construction time, so a saved config
        stays portable across environments. See :class:`AugmentationBackend` for the full rationale.
        """
        if isinstance(v, str):
            return _LEGACY_AUGMENTATION_BACKEND_ALIASES.get(v, v)
        return v

    @field_serializer("augmentation_backend")
    def _serialize_augmentation_backend(self, value: AugmentationBackend | str) -> str:
        """Serialize the backend selector to its plain string form.

        Returns the enum's ``.value`` for :class:`AugmentationBackend` members and passes the
        ``"cpu"``/``"auto"`` sentinel strings through unchanged. This lets checkpoint writers call
        plain :meth:`model_dump` and still get a JSON-safe ``str`` for this one field, instead of a
        blanket ``model_dump(mode="json")`` that would also coerce every *other* field's serialized
        shape (e.g. the ``int`` keypoint loss coefficients to ``float``). Applies in both python and
        json ``model_dump`` modes, so the two checkpoint writers stay consistent.

        Args:
            value: Stored backend selector — an :class:`AugmentationBackend` member or a
                ``"cpu"``/``"auto"`` sentinel string.

        Returns:
            The plain string form of the backend selector.

        Examples:
            >>> cfg = TrainConfig(dataset_dir="ds", augmentation_backend="torchvision")
            >>> cfg.model_dump()["augmentation_backend"]
            'torchvision'
        """
        if isinstance(value, AugmentationBackend):
            return str(value.value)
        return value

    notes: Optional[Any] = Field(
        default=None,
        description=(
            "User-defined provenance metadata embedded in best-model .pth checkpoints "
            "under checkpoint['args']['notes'] and in exported ONNX files under the "
            "'rfdetr_notes' metadata property. Accepts any JSON-serialisable value "
            "(string, dict, list, int, float, bool). String values are stored verbatim; "
            "all other types are JSON-encoded."
        ),
    )

    @field_validator("progress_bar", mode="before")
    @classmethod
    def _coerce_legacy_progress_bar(cls, value: Any) -> Any:
        """Normalize legacy boolean progress_bar values to the new string/None representation.

        This preserves compatibility with older configs where ``progress_bar`` was a bool.
        """
        if isinstance(value, bool):
            return "tqdm" if value else None
        return value

    @field_validator("amp_dtype", mode="before")
    @classmethod
    def _coerce_amp_dtype(cls, value: Any) -> Any:
        """Fall back to ``'auto'`` (with a warning) for an unrecognised or wrong-typed ``amp_dtype``.

        Mixed precision is a best-effort speed/memory optimisation, so an invalid request degrades to the auto-selected
        dtype rather than failing the whole training run.
        """
        if value not in (None, "auto", "bf16", "fp16", "fp8"):
            # stacklevel=2 points into Pydantic internals; unavoidable with @field_validator in Pydantic v2.
            warnings.warn(
                f"Unknown amp_dtype={value!r}; expected None or one of 'auto', 'bf16', 'fp16', 'fp8'. "
                "Falling back to 'auto'.",
                UserWarning,
                stacklevel=2,
            )
            return "auto"
        return value

    # Promoted from populate_args() — PTL migration (T4-2).
    # device is intentionally absent: PTL auto-detects accelerator via Trainer(accelerator="auto").
    accelerator: str = "auto"
    # ge=0.0 keeps 0.0 as the documented "clipping off" value while rejecting negatives at
    # construction time. Both consumers gate clipping behind ``> 0`` —
    # RFDETRModelModule._clip_manual_optimization_gradients and FusedAdamWEMA (which maps any non-positive norm to
    # math.inf) — so a negative value would otherwise train unclipped for the whole run without raising or warning.
    clip_max_norm: float = Field(default=0.1, ge=0.0)
    seed: int | None = None
    sync_bn: bool = False
    # strategy maps to PTL Trainer(strategy=...). Common values: "auto", "ddp",
    # "ddp_spawn", "fsdp", "deepspeed". Invalid values surface as PTL errors.
    strategy: str = "auto"
    devices: int | str = 1
    # num_nodes maps to PTL Trainer(num_nodes=...) for multi-machine training.
    # Single-machine DDP users should leave this at 1 (the default).
    num_nodes: int = 1
    # Deprecated: no runtime consumer since the PTL migration — eval precision follows amp_dtype
    # (see _warn_deprecated_fp16_eval). Removal in v1.14.
    fp16_eval: bool = False
    lr_scheduler: str | Callable[..., SchedulerType] = "step"
    lr_scheduler_kwargs: dict[str, Any] = Field(default_factory=dict)
    lr_scheduler_interval: Literal["step", "epoch"] = "step"
    lr_scheduler_monitor: str = "val/loss"
    optimizer: str | Callable[..., Optimizer] = "adamw"
    optimizer_kwargs: dict[str, Any] = Field(default_factory=dict)
    dont_save_weights: bool = False
    # PTL runtime/perf tuning knobs.
    train_log_sync_dist: bool = False
    # Component-level train/ metrics honor train_log_on_step for on_step visibility only when
    # compact_train_metrics=False; when True, components are aggregated and logged on_epoch-only regardless.
    train_log_on_step: bool = False
    # When True (default), per-decoder/encoder auxiliary loss keys (e.g. loss_ce_0, loss_bbox_enc) are
    # aggregated into train/<term>_aux and always logged on_epoch-only. When False, every per-layer key is
    # logged individually, honoring train_log_on_step for those component logs too.
    compact_train_metrics: bool = True
    compute_train_metrics: bool = False
    # Restores PTL's pre-training sanity-validation pass (0 = disabled, current default;
    # increase to re-enable and catch val-path errors before a full epoch runs).
    num_sanity_val_steps: int = 0
    compute_val_loss: bool | Literal["auto"] = "auto"
    # No "auto" here: unlike val/loss, nothing (schedulers, callbacks) monitors test/loss, and
    # trainer.test() runs once rather than every epoch, so consumer-based auto-detection doesn't apply.
    compute_test_loss: bool = True
    pin_memory: bool | None = None
    persistent_workers: bool | None = None
    prefetch_factor: int | None = None
    pack_targets: bool = True

    @field_validator("batch_size", mode="after")
    @classmethod
    def validate_batch_size(cls, v: int | Literal["auto"]) -> int | Literal["auto"]:
        """Validate batch_size is a positive integer or the literal 'auto'."""
        if v == "auto":
            return v
        if v < 1:
            raise ValueError("batch_size must be >= 1, or 'auto'.")
        return v

    @field_validator("eval_batch_size", mode="after")
    @classmethod
    def validate_eval_batch_size(cls, v: int | None) -> int | None:
        """Validate eval_batch_size is None (inherit the train batch size) or >= 1."""
        if v is not None and v < 1:
            raise ValueError("eval_batch_size must be >= 1 when provided.")
        return v

    @field_validator("pad_targets_to", mode="after")
    @classmethod
    def validate_pad_targets_to(cls, v: int | None) -> int | None:
        """Validate pad_targets_to is None (keep the variable-length path) or >= 1.

        Catches a non-positive value at construction instead of at the first DataLoader collate, which can run inside a
        worker process.
        """
        if v is not None and v < 1:
            raise ValueError("pad_targets_to must be a positive integer when provided.")
        return v

    @field_validator(
        "grad_accum_steps", "auto_batch_target_effective", "auto_batch_max_targets_per_image", mode="after"
    )
    @classmethod
    def validate_positive_train_steps(cls, v: int) -> int:
        """Validate accumulation, target-effective batch, and max targets are >= 1."""
        if v < 1:
            raise ValueError(
                "grad_accum_steps, auto_batch_target_effective, and auto_batch_max_targets_per_image must be >= 1."
            )
        return v

    @field_validator("auto_batch_ema_headroom", mode="after")
    @classmethod
    def validate_ema_headroom(cls, v: float) -> float:
        """Validate auto_batch_ema_headroom is in (0, 1]."""
        if not (0 < v <= 1.0):
            raise ValueError("auto_batch_ema_headroom must be in (0, 1].")
        return v

    @field_validator("smooth_alpha", mode="after")
    @classmethod
    def validate_smooth_alpha(cls, v: float) -> float:
        """Validate smooth_alpha is in [0.0, 1.0)."""
        if not (0.0 <= v < 1.0):
            raise ValueError("smooth_alpha must be in [0.0, 1.0).")
        return v

    @field_validator("keypoint_loss_weights", mode="after")
    @classmethod
    def validate_keypoint_loss_weights(cls, v: list[float] | None) -> list[float] | None:
        """Validate keypoint loss weights are non-empty, finite and positive."""
        if v is not None and (not v or not all(math.isfinite(w) and w > 0 for w in v)):
            raise ValueError("keypoint_loss_weights must be a non-empty list of positive finite numbers.")
        return v

    @field_validator("ema_update_interval", "eval_interval", mode="after")
    @classmethod
    def validate_positive_intervals(cls, v: int) -> int:
        """Validate interval fields are >= 1."""
        if v < 1:
            raise ValueError("Interval fields must be >= 1.")
        return v

    @model_validator(mode="before")
    @classmethod
    def _desugar_callable_optimizer(cls, data: Any) -> Any:
        """Desugar a reconstructable callable optimizer into its serializable string form.

        A callable ``optimizer`` (a class or ``functools.partial``) that can be imported is rewritten to a dotted import
        path plus ``optimizer_kwargs`` so the config round-trips through ``training_config.json``. User-supplied
        ``optimizer_kwargs`` are ignored for callable optimizers (bake arguments into the callable instead). Non-
        reconstructable callables are kept as-is and only warned about.
        """
        if not isinstance(data, dict):
            return data
        optimizer = data.get("optimizer")
        if optimizer is None or isinstance(optimizer, str) or not callable(optimizer):
            return data

        if data.get("optimizer_kwargs"):
            warnings.warn(
                "optimizer_kwargs is ignored when optimizer is a callable; bake arguments into the "
                "callable (for example with functools.partial) instead.",
                stacklevel=2,
            )

        path, kwargs, reason = _desugar_optimizer_callable(optimizer)
        if reason is None:
            data["optimizer"] = path
            data["optimizer_kwargs"] = kwargs
        else:
            data["optimizer_kwargs"] = {}
            label = getattr(optimizer, "__qualname__", None) or repr(optimizer)
            warnings.warn(
                f"optimizer callable {label!r} cannot be saved to training_config.json and restored: "
                f"{reason}. Training proceeds with the in-memory callable; only saved-config "
                "reproducibility is affected.",
                stacklevel=2,
            )
        return data

    @field_validator("optimizer", mode="after")
    @classmethod
    def validate_optimizer_name(cls, v: str | Callable[..., Optimizer]) -> str | Callable[..., Optimizer]:
        """Validate a string optimizer: a bare name must be a native torch.optim optimizer."""
        if not isinstance(v, str):
            return v
        optimizer = v.strip()
        if not optimizer:
            raise ValueError("optimizer must be a non-empty string.")
        # Bare short names must resolve to a torch.optim optimizer (checked eagerly).
        # Dotted import paths are validated lazily at train start (the module may be optional).
        if "." not in optimizer:
            _resolve_native_optimizer(optimizer)
        return optimizer

    @model_validator(mode="after")
    def validate_fp8_batch_size(self) -> "TrainConfig":
        """Require an explicit FP8 micro-batch until auto-sizing probes converted layers."""
        if self.amp_dtype == "fp8" and self.batch_size == "auto":
            raise ValueError(
                "FP8 training requires an explicit integer batch_size: automatic batch sizing does not "
                "probe Transformer Engine layers. Choose batch_size manually or use amp_dtype='bf16'/'fp16'."
            )
        return self

    @model_validator(mode="after")
    def validate_eval_ema_only(self) -> "TrainConfig":
        """``eval_ema_only`` has no EMA model to evaluate without ``use_ema=True``, and contradicts ``eval_base_model``.

        The flag is deprecated (see ``_warn_deprecated_eval_ema_only``) but still validated: absorbing a contradictory
        pair into the no-op alias would leave one of the two settings silently without effect.
        """
        if self.eval_ema_only and not self.use_ema:
            raise ValueError("eval_ema_only=True requires use_ema=True.")
        if self.eval_ema_only and self.eval_base_model:
            raise ValueError(
                "eval_ema_only=True contradicts eval_base_model=True. Drop the deprecated eval_ema_only: "
                "evaluating only the selected model is now the default."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _warn_deprecated_eval_ema_only(cls, data: Any) -> Any:
        """Warn that ``eval_ema_only`` is superseded by the default single-model evaluation policy.

        Legacy input that contains ``eval_ema_only`` without the new ``eval_base_model`` field is migrated to the
        equivalent old base-plus-EMA policy and warns. New dumps contain both fields, so reloading them stays silent.
        """
        if not isinstance(data, dict):
            return data
        if "eval_ema_only" not in data:
            return data
        if "eval_base_model" in data and not data["eval_base_model"]:
            return data
        data = dict(data)
        if "eval_base_model" not in data:
            data["eval_base_model"] = not bool(data["eval_ema_only"])
        if data.get("eval_ema_only") is not None:
            warnings.warn(
                "eval_ema_only is deprecated. New configurations evaluate only the selected model "
                "(EMA when use_ema=True) by default; legacy configurations are migrated from this flag. "
                "Set eval_base_model=True to also evaluate the base model.",
                FutureWarning,
                stacklevel=2,
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _warn_deprecated_fp16_eval(cls, data: Any) -> Any:
        """Warn that ``fp16_eval`` is inert and superseded by ``amp_dtype``.

        The flag has had no runtime consumer since the PTL migration, so it is warned about rather than migrated: a
        config carrying it already trains and evaluates at the precision ``amp_dtype`` resolves to. A default ``False``
        is skipped silently so reloading a dumped config (which always carries the field) never warns.
        """
        if not isinstance(data, dict):
            return data
        if data.get("fp16_eval"):
            warnings.warn(
                "fp16_eval is deprecated and has no effect; evaluation precision follows amp_dtype. "
                "Set amp_dtype='fp16' to evaluate in fp16.",
                FutureWarning,
                stacklevel=2,
            )
        return data

    @model_validator(mode="after")
    def validate_explicit_val_loss_disable(self) -> "TrainConfig":
        """Reject disabling validation loss for a configured plateau loss monitor.

        Reconstructable scheduler callables are normalized to their dotted path before this validator runs. Non-
        reconstructable callables are checked after their concrete scheduler is created by ``RFDETRModelModule``.
        """
        if (
            self.compute_val_loss is False
            and self.lr_scheduler == "torch.optim.lr_scheduler.ReduceLROnPlateau"
            and self.lr_scheduler_monitor == "val/loss"
        ):
            raise ValueError(
                "compute_val_loss=False requires a non-val/loss monitor when "
                "lr_scheduler is ReduceLROnPlateau. Set compute_val_loss=True or 'auto'."
            )
        return self

    @model_validator(mode="after")
    def validate_optimizer_kwargs(self) -> "TrainConfig":
        """Reserved optimizer kwargs are only rejected for managed (short-name) optimizers."""
        if _is_managed_optimizer_name(self.optimizer):
            reserved_present = _OPTIMIZER_MANAGED_KWARGS.intersection(self.optimizer_kwargs)
            if reserved_present:
                reserved = ", ".join(sorted(reserved_present))
                raise ValueError(f"optimizer_kwargs cannot include RF-DETR-managed key(s): {reserved}.")
        return self

    @model_validator(mode="after")
    def validate_lr_scheduler_kwargs(self) -> "TrainConfig":
        """Reject unknown ``lr_scheduler_kwargs`` keys for the managed ``"step"`` / ``"cosine"`` presets.

        Managed presets consume only ``min_factor`` and ``lr_drop``; any other key would be silently ignored, so surface
        it as an error (mirroring ``validate_optimizer_kwargs``). Explicit schedulers forward their kwargs verbatim to
        the constructor and are left unchecked here.
        """
        if _is_managed_scheduler_name(self.lr_scheduler):
            unknown = set(self.lr_scheduler_kwargs) - _MANAGED_SCHEDULER_KWARGS
            if unknown:
                allowed = ", ".join(sorted(_MANAGED_SCHEDULER_KWARGS))
                unknown_keys = ", ".join(sorted(unknown))
                raise ValueError(
                    f"lr_scheduler_kwargs for a managed preset ({self.lr_scheduler!r}) accepts only "
                    f"{{{allowed}}}; unknown key(s): {unknown_keys}."
                )
            if str(self.lr_scheduler).strip().lower() == "plateau_swa":
                if not self.use_ema:
                    raise ValueError("lr_scheduler='plateau_swa' needs use_ema=True: the SWA average is the EMA model.")
                if int(self.lr_scheduler_kwargs.get("plateau_patience", 0)) <= 0:
                    raise ValueError("lr_scheduler='plateau_swa' needs lr_scheduler_kwargs.plateau_patience > 0.")
        return self

    @model_validator(mode="before")
    @classmethod
    def _desugar_callable_lr_scheduler(cls, data: Any) -> Any:
        """Desugar a reconstructable callable lr_scheduler into its serializable string form.

        A callable ``lr_scheduler`` (a class or ``functools.partial``) that can be imported is rewritten to a dotted
        import path plus ``lr_scheduler_kwargs`` so the config round-trips through ``training_config.json``. User-
        supplied ``lr_scheduler_kwargs`` are ignored for callable schedulers (bake arguments into the callable instead).
        Non-reconstructable callables are kept as-is and only warned about.
        """
        if not isinstance(data, dict):
            return data
        lr_scheduler = data.get("lr_scheduler")
        if lr_scheduler is None or isinstance(lr_scheduler, str) or not callable(lr_scheduler):
            return data

        if data.get("lr_scheduler_kwargs"):
            warnings.warn(
                "lr_scheduler_kwargs is ignored when lr_scheduler is a callable; bake arguments into the "
                "callable (for example with functools.partial) instead.",
                stacklevel=2,
            )

        path, kwargs, reason = _desugar_scheduler_callable(lr_scheduler)
        if reason is None:
            data["lr_scheduler"] = path
            data["lr_scheduler_kwargs"] = kwargs
        else:
            data["lr_scheduler_kwargs"] = {}
            label = getattr(lr_scheduler, "__qualname__", None) or repr(lr_scheduler)
            warnings.warn(
                f"lr_scheduler callable {label!r} cannot be saved to training_config.json and restored: "
                f"{reason}. Training proceeds with the in-memory callable; only saved-config "
                "reproducibility is affected.",
                stacklevel=2,
            )
        return data

    @field_validator("lr_scheduler", mode="after")
    @classmethod
    def validate_lr_scheduler_name(cls, v: str | Callable[..., SchedulerType]) -> str | Callable[..., SchedulerType]:
        """Validate a string lr_scheduler: a bare name must be a managed preset, else use a dotted path."""
        if not isinstance(v, str):
            return v
        lr_scheduler = v.strip()
        if not lr_scheduler:
            raise ValueError("lr_scheduler must be a non-empty string.")
        # Bare names must be a managed preset; dotted import paths are validated lazily at train start.
        if "." not in lr_scheduler and not _is_managed_scheduler_name(lr_scheduler):
            presets = ", ".join(sorted(_MANAGED_SCHEDULER_PRESETS))
            raise ValueError(
                f"Unknown lr_scheduler {v!r}. Bare names must be a managed preset ({presets}); "
                "use a full dotted import path (e.g. 'torch.optim.lr_scheduler.StepLR') or a callable "
                "for anything else."
            )
        return lr_scheduler

    @field_validator("prefetch_factor", mode="after")
    @classmethod
    def validate_prefetch_factor(cls, v: int | None) -> int | None:
        """Validate prefetch_factor is None or >= 1."""
        if v is not None and v < 1:
            raise ValueError("prefetch_factor must be >= 1 when provided.")
        return v

    @field_validator("dataset_dir", "output_dir", mode="before")
    @classmethod
    def expand_paths(cls, v: PathLikeStr | None) -> str | None:
        """Expand and normalize dataset/output directory paths via ``os.fspath`` → ``expanduser`` → ``realpath``."""
        if v is None:
            return v
        return os.path.realpath(os.path.expanduser(os.fspath(v)))

    @field_validator("resume", mode="before")
    @classmethod
    def _coerce_resume_path(cls, v: PathLikeStr | None) -> str | None:
        """Normalise the resume checkpoint value to ``str`` without resolving it.

        Unlike ``dataset_dir``/``output_dir``, ``resume`` is forwarded verbatim to PyTorch Lightning's
        ``trainer.fit(ckpt_path=...)``, which also accepts sentinel values such as ``"last"``. Running
        ``os.path.realpath`` would rewrite those sentinels into spurious absolute paths, so this validator only coerces
        the type (``Path`` -> ``str``) and leaves the value untouched.
        """
        if v is None:
            return v
        return os.fspath(v)


class SegmentationTrainConfig(TrainConfig):
    """Training configuration for instance segmentation models.

    Extends :class:`TrainConfig` with segmentation-specific loss coefficients.

    Attributes:
        mask_point_sample_ratio: Number of points sampled per mask for point-based
            mask loss computation.
        mask_ce_loss_coef: Cross-entropy loss weight for mask prediction.
        mask_dice_loss_coef: Dice loss weight for mask prediction.
        cls_loss_coef: Classification loss weight. Defaults to ``1.0`` to match the
            effective pre-v1.7 value (the v1.7 TrainConfig ownership migration
            silently activated a dormant ``5.0``; this field restores the correct
            weight). To reproduce pre-fix segmentation behaviour pass
            ``cls_loss_coef=5.0`` explicitly.
    """

    mask_point_sample_ratio: int = 16
    mask_ce_loss_coef: float = 5.0
    mask_dice_loss_coef: float = 5.0
    cls_loss_coef: float = 1.0


class KeypointTrainConfig(TrainConfig):
    """Training configuration for keypoint detection models.

    Extends :class:`TrainConfig` with keypoint-specific loss coefficients and
    metric-smoothing defaults tuned for the NLL-Cholesky keypoint head, which
    produces noisy per-epoch OKS metrics during early fine-tuning.

    Attributes:
        cls_loss_coef: Classification loss weight.
        keypoint_l1_loss_coef: L1 regression loss weight for keypoint coordinates.
        keypoint_findable_loss_coef: Loss weight for the keypoint visibility head.
        keypoint_visible_loss_coef: Loss weight for the keypoint visibility score.
        keypoint_nll_loss_coef: NLL-Cholesky loss weight. Restored to ``1.0`` to
            align with the other keypoint loss terms (``keypoint_l1_loss_coef``,
            ``keypoint_findable_loss_coef``, ``keypoint_visible_loss_coef``).
            Previously set to ``0.5`` to dampen OKS@75 oscillation; reverted as
            the under-weighting was not beneficial in practice.
        smooth_alpha: EMA smoothing factor for :class:`BestModelCallback` metric
            comparison. Overrides the :class:`TrainConfig` default of ``0.0``
            (disabled) to ``0.5``, which balances responsiveness and noise
            suppression for noisy keypoint mAP curves.
        skip_best_epochs: Number of epochs to skip before checkpoint selection begins.
            Overrides the :class:`TrainConfig` default of ``0`` to ``10`` because
            ``val/keypoint_map_50_95`` under the NLL-Cholesky loss is noisy in early
            fine-tuning and can lock checkpoint selection to a transient peak.
    """

    cls_loss_coef: float = 2.0  # TODO: verify empirically before final release; ported as-is from internal recipe.
    keypoint_l1_loss_coef: float = 1
    keypoint_findable_loss_coef: float = 1
    keypoint_visible_loss_coef: float = 1
    keypoint_nll_loss_coef: float = 1.0
    smooth_alpha: float = 0.5
    skip_best_epochs: int = Field(default=10, ge=0)


def _resolve_amp_dtype(
    model_config: ModelConfig,
    train_config: TrainConfig,
    *,
    warn_legacy: bool = True,
) -> AmpDtype:
    """Resolve the effective mixed-precision mode from the training and (deprecated) model settings.

    ``TrainConfig.amp_dtype`` is the live authority. The deprecated ``ModelConfig.amp`` toggle is consulted only as a
    fallback, so a caller that sets ``amp_dtype`` never has it silently overridden by a stale ``amp=False`` carried in
    a model config.

    "Set" means holding a non-default value, not ``model_fields_set`` membership: a config reloaded from
    ``training_config.json`` carries every field explicitly, which would otherwise make the legacy toggle inert after a
    single save/load round-trip.

    Args:
        model_config: Architecture configuration, read only for the deprecated ``amp`` toggle.
        train_config: Training configuration holding the authoritative ``amp_dtype``.
        warn_legacy: Emit the deprecation warning when the legacy toggle supplies the result.

    Returns:
        The effective ``amp_dtype``; ``None`` means run in full fp32.

    Examples:
        >>> from rfdetr.config import RFDETRNanoConfig, TrainConfig, _resolve_amp_dtype
        >>> _resolve_amp_dtype(RFDETRNanoConfig(), TrainConfig(dataset_dir="data"))
        'auto'
        >>> _resolve_amp_dtype(RFDETRNanoConfig(), TrainConfig(dataset_dir="data", amp_dtype="bf16"))
        'bf16'
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", FutureWarning)
        ...     _resolve_amp_dtype(RFDETRNanoConfig(amp=False), TrainConfig(dataset_dir="data")) is None
        True
    """
    if train_config.amp_dtype != _AMP_DTYPE_DEFAULT:
        return train_config.amp_dtype
    if not model_config.amp:
        if warn_legacy:
            warnings.warn(
                "ModelConfig.amp is deprecated; pass amp_dtype=None to the training config instead.",
                FutureWarning,
                stacklevel=2,
            )
        return None
    return train_config.amp_dtype
