"""Detector-independent contracts for detection and distillation.

Detector adapters own transforms, target assignment, decoding, postprocessing,
and the rules used to establish student/teacher correspondence.  The criterion
only receives the normalized tensors declared in this module.
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from configs.distillation import DistillConfig

Targets = Sequence[Mapping[str, Any]]
Losses = Dict[str, Tensor]
SampleIds = Tuple[str, ...]


@dataclass(frozen=True)
class DistillationSettings:
    """Immutable settings for one teacher's position-wise KD pass."""

    top_ratio: float
    min_hm: float
    hm_alpha: float = DistillConfig.hm_alpha
    hm_beta: float = DistillConfig.hm_beta
    uncertainty_alpha: float = DistillConfig.un_regular_alpha
    class_balance_min_share: float = 0.0
    class_min_hm_scales: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.top_ratio) or not 0.0 < self.top_ratio <= 1.0:
            raise ValueError("top_ratio must be in (0, 1]")
        if not math.isfinite(self.min_hm) or not 0.0 <= self.min_hm <= 1.0:
            raise ValueError("min_hm must be in [0, 1]")
        if (
            not math.isfinite(self.hm_alpha)
            or not math.isfinite(self.hm_beta)
            or not math.isfinite(self.uncertainty_alpha)
            or self.hm_alpha < 0
            or self.hm_beta < 0
            or self.uncertainty_alpha <= 0
        ):
            raise ValueError(
                "HM exponents must be non-negative and uncertainty_alpha positive"
            )
        if (
            isinstance(self.class_balance_min_share, bool)
            or not math.isfinite(self.class_balance_min_share)
            or not 0.0 <= self.class_balance_min_share <= 1.0
        ):
            raise ValueError("class_balance_min_share must be finite and in [0, 1]")
        if self.class_min_hm_scales is not None:
            scales = tuple(self.class_min_hm_scales)
            if not scales or any(
                isinstance(s, bool) or not math.isfinite(s) or s <= 0.0 for s in scales
            ):
                raise ValueError("class_min_hm_scales must be non-empty positive finite values")
            if self.class_balance_min_share * len(scales) > 1.0 + 1e-9:
                raise ValueError("class_balance_min_share * num_classes must not exceed 1.0")
            object.__setattr__(self, "class_min_hm_scales", tuple(float(s) for s in scales))


@dataclass(frozen=True)
class CriterionResult:
    """Losses plus detector-neutral metrics from a criterion call."""

    losses: Losses
    metrics: Mapping[str, Tensor] = field(default_factory=dict)
    # Optional read-only observations of the exact KD selection, split by image.
    # Consumers must never feed audit annotations back into these masks.
    selected_masks: Optional[Tuple[Tensor, ...]] = None


@dataclass(frozen=True)
class Predictions:
    """Predictions for one image in decoded XYXY pixel coordinates.

    ``class_logits`` contains foreground-only sigmoid logits.  ``boxes`` are
    differentiable decoded boxes in transformed-image coordinates and
    ``quality_logits`` predicts IoU, never centerness.
    """

    class_logits: Tensor
    boxes: Tensor
    quality_logits: Tensor

    def __post_init__(self) -> None:
        if self.class_logits.ndim != 2 or self.class_logits.shape[1] == 0:
            raise ValueError("class_logits must have shape [N, C] with C > 0")
        n = self.class_logits.shape[0]
        if self.boxes.shape != (n, 4):
            raise ValueError("boxes must have shape [N, 4] matching class_logits")
        if self.quality_logits.shape != (n,):
            raise ValueError("quality_logits must have shape [N]")
        tensors = (self.class_logits, self.boxes, self.quality_logits)
        if any(not tensor.is_floating_point() for tensor in tensors):
            raise ValueError("Predictions must be floating point tensors")
        if len({tensor.device for tensor in tensors}) != 1:
            raise ValueError("Predictions must share a device")
        if len({tensor.dtype for tensor in tensors}) != 1:
            raise ValueError("Predictions must share a dtype")

    def detached(self) -> "Predictions":
        return Predictions(
            self.class_logits.detach(),
            self.boxes.detach(),
            self.quality_logits.detach(),
        )


@dataclass(frozen=True)
class AdapterOutput:
    predictions: Tuple[Predictions, ...]
    # Private adapter data: transformed targets, features, anchors/proposals,
    # original/transformed image sizes, and stable sample IDs.
    context: Any = None
    sample_ids: Optional[SampleIds] = None


@dataclass(frozen=True)
class SupervisedBatch:
    """Loss-ready predictions and per-image aligned targets."""

    predictions: Tuple[Predictions, ...]
    targets: Targets
    native_losses: Losses = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.predictions) != len(self.targets):
            raise ValueError("Supervised targets must match the prediction batch")
        for prediction, target in zip(self.predictions, self.targets):
            expected_shapes = {
                "class_targets": prediction.class_logits.shape,
                "box_targets": prediction.boxes.shape,
                "quality_targets": prediction.quality_logits.shape,
                "foreground": prediction.quality_logits.shape,
            }
            for key, shape in expected_shapes.items():
                if key not in target or target[key].shape != shape:
                    raise ValueError(f"{key} must have shape {tuple(shape)}")
                if target[key].device != prediction.class_logits.device:
                    raise ValueError(f"{key} must share the prediction device")
                if target[key].requires_grad:
                    raise ValueError(f"{key} must be detached")
            if target["foreground"].dtype != torch.bool:
                raise ValueError("foreground must be a boolean mask")


@dataclass(frozen=True)
class DistillationPair:
    """Explicitly matched student and teacher predictions."""

    student: Tuple[Predictions, ...]
    teacher: Tuple[Predictions, ...]

    def __post_init__(self) -> None:
        if len(self.student) != len(self.teacher):
            raise ValueError("Distillation requires matched image batches")
        for student, teacher in zip(self.student, self.teacher):
            if student.class_logits.shape != teacher.class_logits.shape:
                raise ValueError("Distillation requires matched rows and classes")
            if student.boxes.shape != teacher.boxes.shape:
                raise ValueError("Distillation requires matched decoded boxes")
            if student.quality_logits.shape != teacher.quality_logits.shape:
                raise ValueError("Distillation requires matched quality rows")
            if student.class_logits.device != teacher.class_logits.device:
                raise ValueError("Distillation pairs must share a device")

    def detached_teacher(self) -> "DistillationPair":
        return DistillationPair(
            self.student,
            tuple(prediction.detached() for prediction in self.teacher),
        )


@dataclass(frozen=True)
class ObjectFeaturePair:
    """Aligned spatial features and resized GT, prepared by a detector adapter."""

    student: Tuple[Tensor, ...]
    teacher: Tuple[Tensor, ...]
    targets: Targets
    spatial_scales: Tuple[float, ...]
    levels: Tuple[str, ...]


@dataclass(frozen=True)
class MaskedFeaturePair:
    """Aligned FPN features, per-level MIC masks, and optional teacher foreground maps for MFR."""

    student: Tuple[Tensor, ...]
    teachers: Tuple[Tuple[Tensor, ...], ...]
    teacher_weights: Tuple[float, ...]
    masks: Tuple[Tensor, ...]
    levels: Tuple[str, ...]
    fg_scores: Optional[Tuple[Tensor, ...]] = None


class DetectorAdapter(nn.Module, ABC):
    """Adapter seam shared by detector families."""

    def select_training_resize_short_edge(self) -> Optional[int]:
        """Choose one shared training geometry when the detector needs it."""

        return None

    @contextmanager
    def resize_short_edge(self, short_edge: Optional[int]):
        """Temporarily apply a shared resize; detector adapters may override."""

        yield

    @abstractmethod
    def forward(
        self,
        images: Sequence[Tensor],
        targets: Optional[Targets] = None,
        sample_ids: Optional[SampleIds] = None,
    ) -> AdapterOutput:
        raise NotImplementedError

    @abstractmethod
    def prepare_supervised(
        self, output: AdapterOutput, targets: Targets
    ) -> SupervisedBatch:
        raise NotImplementedError

    @abstractmethod
    def prepare_distillation(
        self, student: AdapterOutput, teacher: AdapterOutput
    ) -> DistillationPair:
        raise NotImplementedError

    @abstractmethod
    def postprocess(
        self, output: AdapterOutput
    ) -> Sequence[Mapping[str, Tensor]]:
        raise NotImplementedError


class DetectorCriterion(nn.Module, ABC):
    """Shared loss formulas receive prepared data, never detector internals."""

    @abstractmethod
    def supervised(self, batch: SupervisedBatch) -> CriterionResult:
        raise NotImplementedError

    @abstractmethod
    def distillation(
        self, pair: DistillationPair, settings: DistillationSettings
    ) -> CriterionResult:
        raise NotImplementedError
