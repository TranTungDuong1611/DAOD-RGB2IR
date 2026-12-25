"""Teacher selection, distillation threshold and EMA settings."""

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

from .types import Phase


@dataclass
class TeacherSchedule:
    """Holds (ratio, min_hm) pairs for each curriculum phase."""
    # Format: (ratio, min_hm)
    phase1: Tuple[float, float]
    phase2: Tuple[float, float]
    phase3: Tuple[float, float]
    phase4: Tuple[float, float]

    def __post_init__(self):
        for phase_name in ("phase1", "phase2", "phase3", "phase4"):
            ratio, min_hm = getattr(self, phase_name)
            if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
                raise ValueError(f"{phase_name} top ratio must be in (0, 1]")
            if not math.isfinite(min_hm) or not 0.0 <= min_hm <= 1.0:
                raise ValueError(f"{phase_name} min_hm must be in [0, 1]")

    def get_params(self, phase: Phase) -> Tuple[float, float]:
        mapping = {
            Phase.PHASE1_RGB_WARMUP: self.phase1,
            Phase.PHASE2_TRANSITION:    self.phase2,
            Phase.PHASE3_ADAPTATION:     self.phase3,
            Phase.PHASE4_IR_FOCUS:   self.phase4,
        }
        return mapping[phase]


@dataclass
class DistillConfig:
    # Adaptive Threshold Schedules for RGB and IR Teachers
    # RGB Teacher: Learns faster, more reliable early on
    rgb_teacher: TeacherSchedule = field(default_factory=lambda: TeacherSchedule(
        phase1=(0.010, 0.45), phase2=(0.020, 0.35),
        phase3=(0.040, 0.25), phase4=(0.060, 0.20)
    ))

    # IR Teacher: Noisier, requires stricter filtering in early phases
    ir_teacher: TeacherSchedule = field(default_factory=lambda: TeacherSchedule(
        phase1=(0.002, 0.60), phase2=(0.005, 0.50),
        phase3=(0.015, 0.35), phase4=(0.030, 0.25)
    ))

    # Harmony Measure (HM) parameters: (prob^alpha) * (iou^beta)
    hm_alpha: float = 0.5
    hm_beta: float = 0.5

    # Uncertainty Weighting: weight = exp(-(1-HM) / un_regular_alpha)
    un_regular_alpha: float = 1.0
    kd_gamma: float = 2.0
    # KD denominator normalization: "reliability" matches the exp(-(1-HM)/alpha)
    # numerator weights; "hm" keeps the legacy selected_hm.sum() denominator.
    kd_denominator_mode: str = "reliability"
    # Class-balanced KD selection: reserve up to min_share of top-K per class
    # (only from rows clearing min_hm * scale[c]) to protect rare/small classes.
    class_balance_min_share: float = 0.15
    class_min_hm_scales: Tuple[float, ...] = (0.9, 1.0, 0.75)
    # Dynamic Reliability-Guided Dual-Teacher Distillation (DRG-KD).
    dynamic_kd_enabled: bool = True
    dynamic_kd_ir_real_max_delta: float = 0.15
    dynamic_kd_ir_real_min_total_weight: float = 0.5
    dynamic_kd_ir_real_attenuation_temperature: float = 0.15
    dynamic_kd_artifact_max_delta: float = 0.10
    dynamic_kd_temperature: float = 0.10
    dynamic_kd_ema_momentum: float = 0.98
    dynamic_kd_min_weight: float = 0.05
    dynamic_kd_max_weight: float = 0.95

    def __post_init__(self):
        if self.hm_alpha < 0 or self.hm_beta < 0 or self.un_regular_alpha <= 0:
            raise ValueError("invalid HM/uncertainty settings")
        if self.kd_denominator_mode not in {"hm", "reliability"}:
            raise ValueError("kd_denominator_mode must be 'hm' or 'reliability'")
        scales = tuple(self.class_min_hm_scales)
        if not scales or any(
            isinstance(s, bool) or not math.isfinite(s) or s <= 0.0 for s in scales
        ):
            raise ValueError("class_min_hm_scales must be non-empty positive finite values")
        self.class_min_hm_scales = tuple(float(s) for s in scales)
        if (
            isinstance(self.class_balance_min_share, bool)
            or not math.isfinite(self.class_balance_min_share)
            or not 0.0 <= self.class_balance_min_share <= 1.0 / len(self.class_min_hm_scales) + 1e-12
        ):
            raise ValueError(
                f"class_balance_min_share must be finite and in [0, 1/{len(self.class_min_hm_scales)}]"
            )
        self.class_balance_min_share = float(self.class_balance_min_share)
        if not isinstance(self.dynamic_kd_enabled, bool):
            raise ValueError("dynamic_kd_enabled must be a boolean")
        for name in ("dynamic_kd_ir_real_max_delta", "dynamic_kd_artifact_max_delta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 0.5:
                raise ValueError(f"{name} must be finite and in [0, 0.5]")
            setattr(self, name, float(value))
        if (
            isinstance(self.dynamic_kd_ir_real_min_total_weight, bool)
            or not math.isfinite(self.dynamic_kd_ir_real_min_total_weight)
            or not 0.0 < self.dynamic_kd_ir_real_min_total_weight <= 1.0
        ):
            raise ValueError("dynamic_kd_ir_real_min_total_weight must be finite and in (0, 1]")
        self.dynamic_kd_ir_real_min_total_weight = float(self.dynamic_kd_ir_real_min_total_weight)
        if (
            isinstance(self.dynamic_kd_ir_real_attenuation_temperature, bool)
            or not math.isfinite(self.dynamic_kd_ir_real_attenuation_temperature)
            or self.dynamic_kd_ir_real_attenuation_temperature <= 0.0
        ):
            raise ValueError("dynamic_kd_ir_real_attenuation_temperature must be finite and positive")
        self.dynamic_kd_ir_real_attenuation_temperature = float(
            self.dynamic_kd_ir_real_attenuation_temperature
        )
        if (
            isinstance(self.dynamic_kd_temperature, bool)
            or not math.isfinite(self.dynamic_kd_temperature)
            or self.dynamic_kd_temperature <= 0.0
        ):
            raise ValueError("dynamic_kd_temperature must be finite and positive")
        self.dynamic_kd_temperature = float(self.dynamic_kd_temperature)
        if (
            isinstance(self.dynamic_kd_ema_momentum, bool)
            or not math.isfinite(self.dynamic_kd_ema_momentum)
            or not 0.0 <= self.dynamic_kd_ema_momentum < 1.0
        ):
            raise ValueError("dynamic_kd_ema_momentum must be finite and in [0, 1)")
        self.dynamic_kd_ema_momentum = float(self.dynamic_kd_ema_momentum)
        for name in ("dynamic_kd_min_weight", "dynamic_kd_max_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            setattr(self, name, float(value))
        if not 0.0 < self.dynamic_kd_min_weight < self.dynamic_kd_max_weight < 1.0:
            raise ValueError(
                "dynamic_kd_min_weight and dynamic_kd_max_weight must satisfy 0 < min < max < 1"
            )


@dataclass
class EMAConfig:
    """Exponential Moving Average settings for teacher update."""
    alpha: float = 0.9996          # EMA decay factor (higher = slower teacher update)
    start_steps: Optional[int] = None

    def __post_init__(self):
        if not math.isfinite(self.alpha) or not 0.0 <= self.alpha <= 1.0:
            raise ValueError("EMA alpha must be in [0, 1]")
        if self.start_steps is not None and (
            not isinstance(self.start_steps, int) or self.start_steps < 0
        ):
            raise ValueError("EMA start_steps must be None or a non-negative integer")


__all__ = ['TeacherSchedule', 'DistillConfig', 'EMAConfig']
