"""Supervised, distillation, feature-consistency and phase loss weights."""

from dataclasses import dataclass
import math
from typing import Tuple

from .types import Phase


@dataclass
class LossConfig:
    """
    Phase-based loss weights to control the balance between
    Supervised (Ground Truth) and Unsupervised (Knowledge Distillation) learning.
    """
    # Supervised GT component weights (D3T/FCOS standard 1:1:1 balance).
    sup_weight_cls: float = 1.0
    sup_weight_box: float = 1.0
    sup_weight_quality: float = 1.0
    sup_box_loss_type: str = "giou"
    # Distillation component weights (D3T scales KD cls logits by 4.0).
    weight_logits: float = 4.0
    weight_deltas: float = 1.0
    weight_quality: float = 1.0
    weight_uhl: float = 1.0
    color_consistency_weight: float = 0.5
    gan_feature_consistency_weight: float = 0.25
    feature_consistency_stage5_scale: float = 0.5
    color_consistency_levels: Tuple[str, ...] = ("p3", "p4", "p5")
    color_consistency_level_weights: Tuple[float, ...] = (1.0, 1.0, 1.0)
    color_consistency_assignment: str = "fpn_canonical"
    color_consistency_canonical_scale: float = 112.0
    color_consistency_grid_size: int = 3
    color_consistency_metric: str = "cosine"
    # Asymmetric training-only Foreground-Guided Masked IR Feature Reconstruction (MFR v2) on MIC-masked ir_real views.
    mfr_weight: float = 0.1
    mfr_stage5_scale: float = 0.5
    mfr_target: str = "ir"
    mfr_levels: Tuple[str, ...] = ("p3", "p4", "p5")
    mfr_mask_threshold: float = 0.5
    mfr_fg_threshold: float = 0.15
    mfr_bg_weight: float = 0.0

    # Phase 1: Pure Supervised Warmup (RGB + GT)
    p1_sup_weight: float = 1.0
    p1_distill_weight: float = 0.0

    # Phase 2: Transition (RGB/IR flows with GT + Distill)
    p2_sup_weight: float = 1.0
    p2_distill_weight: float = 0.7

    # Phase 3: Adaptation (Shift weight towards Distill)
    p3_sup_weight: float = 0.5
    p3_distill_weight: float = 1.0

    # Phase 4: GT applies only to RGB steps; unlabeled IR still uses KD only.
    p4_sup_weight: float = 1.0
    p4_distill_weight: float = 1.0

    def __post_init__(self):
        self.color_consistency_levels = tuple(self.color_consistency_levels)
        self.color_consistency_level_weights = tuple(self.color_consistency_level_weights)
        self.mfr_levels = tuple(self.mfr_levels)
        for name in (
            "sup_weight_cls",
            "sup_weight_box",
            "sup_weight_quality",
            "color_consistency_weight",
            "gan_feature_consistency_weight",
            "feature_consistency_stage5_scale",
            "mfr_weight",
            "mfr_stage5_scale",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.sup_box_loss_type not in {"iou", "giou"}:
            raise ValueError("sup_box_loss_type must be 'iou' or 'giou'")
        levels = self.color_consistency_levels
        weights = self.color_consistency_level_weights
        if not levels or len(set(levels)) != len(levels) or any(level not in {"p3", "p4", "p5"} for level in levels):
            raise ValueError("color_consistency_levels must be unique P3-P5 names")
        if (
            len(weights) != len(levels)
            or any(isinstance(w, bool) or not math.isfinite(w) or w < 0 for w in weights)
            or not any(w > 0 for w in weights)
        ):
            raise ValueError("color consistency level weights must match levels and have a finite positive sum")
        if not math.isfinite(sum(weights)):
            raise ValueError("color consistency level weight sum must be finite")
        if self.color_consistency_assignment not in {"fpn_canonical", "all"}:
            raise ValueError("color_consistency_assignment must be 'fpn_canonical' or 'all'")
        if (
            isinstance(self.color_consistency_canonical_scale, bool)
            or not math.isfinite(self.color_consistency_canonical_scale)
            or self.color_consistency_canonical_scale <= 0
        ):
            raise ValueError("color_consistency_canonical_scale must be finite and positive")
        if (
            isinstance(self.color_consistency_grid_size, bool)
            or not isinstance(self.color_consistency_grid_size, int)
            or self.color_consistency_grid_size < 1
        ):
            raise ValueError("color_consistency_grid_size must be a positive integer")
        if self.color_consistency_metric not in {"cosine", "l1"}:
            raise ValueError("color_consistency_metric must be 'cosine' or 'l1'")
        if self.mfr_target not in {"dual", "ir"}:
            raise ValueError("mfr_target must be 'dual' or 'ir'")
        if (
            not self.mfr_levels
            or len(set(self.mfr_levels)) != len(self.mfr_levels)
            or any(level not in {"p3", "p4", "p5"} for level in self.mfr_levels)
        ):
            raise ValueError("mfr_levels must be unique P3-P5 names")
        if (
            isinstance(self.mfr_mask_threshold, bool)
            or not math.isfinite(self.mfr_mask_threshold)
            or not 0.0 < self.mfr_mask_threshold <= 1.0
        ):
            raise ValueError("mfr_mask_threshold must be finite and in (0, 1]")
        if (
            isinstance(self.mfr_fg_threshold, bool)
            or not math.isfinite(self.mfr_fg_threshold)
            or not 0.0 <= self.mfr_fg_threshold < 1.0
        ):
            raise ValueError("mfr_fg_threshold must be finite and in [0, 1)")
        if (
            isinstance(self.mfr_bg_weight, bool)
            or not math.isfinite(self.mfr_bg_weight)
            or not 0.0 <= self.mfr_bg_weight <= 1.0
        ):
            raise ValueError("mfr_bg_weight must be finite and in [0, 1]")

    def get_phase_weights(self, phase: Phase) -> Tuple[float, float]:
        """Helper to retrieve (supervised_weight, distillation_weight) for a given phase."""
        mapping = {
            Phase.PHASE1_RGB_WARMUP: (self.p1_sup_weight, self.p1_distill_weight),
            Phase.PHASE2_TRANSITION: (self.p2_sup_weight, self.p2_distill_weight),
            Phase.PHASE3_ADAPTATION: (self.p3_sup_weight, self.p3_distill_weight),
            Phase.PHASE4_IR_FOCUS:   (self.p4_sup_weight, self.p4_distill_weight),
        }
        return mapping[phase]


__all__ = ['LossConfig']
