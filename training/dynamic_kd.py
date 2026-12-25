"""Dynamic Reliability-Guided Dual-Teacher Distillation (DRG-KD).

Reuses already-computed teacher forward outputs to modulate per-image convex KD
weights around the configured stage priors:
  - Branch A (ir_real): relative HM + binary-entropy reliability with per-teacher
    EMA calibration removal.
  - Branch B (ir_gan / saga): pre-NMS aligned-anchor translation fidelity against
    the clean RGB teacher with per-domain EMA baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch

from configs.distillation import DistillConfig
from loss.detection_criterion import _iou_loss_xyxy, _select_distillation_rows
from models.detector_adapter import AdapterOutput, DistillationSettings, Predictions

_EMA_KEYS = (
    "ema_rel_ir",
    "ema_rel_rgb",
    "ema_fidelity_ir_gan",
    "ema_fidelity_saga",
)


def _mean_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return float(sum(valid) / len(valid))


def _update_ema(
    current: Optional[float], batch_mean: Optional[float], momentum: float
) -> Optional[float]:
    if batch_mean is None:
        return current
    if current is None:
        return float(batch_mean)
    return float(momentum * current + (1.0 - momentum) * batch_mean)


def _validate_optional_ema(value, key: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{key} must be None or a finite number")
    return float(value)


@torch.no_grad()
def per_image_teacher_reliability(
    predictions: Sequence[Predictions],
    settings: DistillationSettings,
) -> Tuple[Optional[float], ...]:
    """Score each image by mean sqrt(HM * (1 - H_norm(p))) over selected rows."""
    if not predictions:
        return ()
    counts = [int(p.boxes.shape[0]) for p in predictions]
    if sum(counts) == 0:
        return tuple(None for _ in predictions)

    probs = torch.cat([p.class_logits.detach() for p in predictions], dim=0).sigmoid()
    qual_probs = torch.cat([p.quality_logits.detach() for p in predictions], dim=0).sigmoid()
    selected, hm = _select_distillation_rows(probs, qual_probs, settings)
    log2 = math.log(2.0)

    scores = []
    for sel_b, hm_b, prob_b in zip(
        selected.split(counts, dim=0),
        hm.split(counts, dim=0),
        probs.split(counts, dim=0),
    ):
        if not bool(sel_b.any().item()):
            scores.append(None)
            continue
        p = prob_b[sel_b].clamp(1e-6, 1.0 - 1e-6)
        entropy_norm = -(p * p.log() + (1.0 - p) * (1.0 - p).log()) / log2
        certainty = (1.0 - entropy_norm.mean(dim=1)).clamp(0.0, 1.0)
        rel = torch.sqrt((hm_b[sel_b].clamp(0.0, 1.0) * certainty).clamp_min(0.0)).mean()
        scores.append(float(rel.item()))
    return tuple(scores)


@torch.no_grad()
def per_image_translation_fidelity(
    ir_predictions: Sequence[Predictions],
    rgb_predictions: Sequence[Predictions],
    rgb_settings: DistillationSettings,
) -> Tuple[Optional[float], ...]:
    """Measure pre-NMS class + box agreement at rgb_teacher's selected anchors."""
    if len(ir_predictions) != len(rgb_predictions):
        raise ValueError("ir_predictions and rgb_predictions must have matching batch sizes")
    if not rgb_predictions:
        return ()
    for ir_pred, rgb_pred in zip(ir_predictions, rgb_predictions):
        if ir_pred.class_logits.shape != rgb_pred.class_logits.shape:
            raise ValueError("translation fidelity requires matching class_logits shapes")
        if ir_pred.boxes.shape != rgb_pred.boxes.shape:
            raise ValueError("translation fidelity requires matching boxes shapes")

    counts = [int(p.boxes.shape[0]) for p in rgb_predictions]
    if sum(counts) == 0:
        return tuple(None for _ in rgb_predictions)

    rgb_probs = torch.cat([p.class_logits.detach() for p in rgb_predictions], dim=0).sigmoid()
    rgb_qual_probs = torch.cat([p.quality_logits.detach() for p in rgb_predictions], dim=0).sigmoid()
    ir_probs = torch.cat([p.class_logits.detach() for p in ir_predictions], dim=0).sigmoid()
    selected, _ = _select_distillation_rows(rgb_probs, rgb_qual_probs, rgb_settings)

    fidelities = []
    for sel_b, rgb_prob_b, ir_prob_b, rgb_pred, ir_pred in zip(
        selected.split(counts, dim=0),
        rgb_probs.split(counts, dim=0),
        ir_probs.split(counts, dim=0),
        rgb_predictions,
        ir_predictions,
    ):
        if not bool(sel_b.any().item()):
            fidelities.append(None)
            continue
        ir_p = ir_prob_b[sel_b].to(device=rgb_prob_b.device, dtype=rgb_prob_b.dtype)
        rgb_p = rgb_prob_b[sel_b]
        cls_agree = (1.0 - (ir_p - rgb_p).abs().mean(dim=1)).clamp(0.0, 1.0).mean()

        rgb_b = rgb_pred.boxes.detach()[sel_b]
        ir_b = ir_pred.boxes.detach()[sel_b].to(device=rgb_b.device, dtype=rgb_b.dtype)
        box_iou = (1.0 - _iou_loss_xyxy(ir_b, rgb_b)).clamp(0.0, 1.0).mean()
        fidelities.append(float((0.5 * (cls_agree + box_iou)).item()))
    return tuple(fidelities)


@dataclass
class DynamicReliabilityGate:
    """Stateful EMA-calibrated residual gate modulating per-image dual-teacher KD weights."""

    enabled: bool = True
    ir_real_max_delta: float = 0.15
    ir_real_min_total_weight: float = 0.5
    ir_real_attenuation_temperature: float = 0.15
    artifact_max_delta: float = 0.10
    temperature: float = 0.10
    ema_momentum: float = 0.98
    min_weight: float = 0.05
    max_weight: float = 0.95
    ema_rel_ir: Optional[float] = None
    ema_rel_rgb: Optional[float] = None
    ema_fidelity_ir_gan: Optional[float] = None
    ema_fidelity_saga: Optional[float] = None

    @classmethod
    def from_config(cls, distill_config: DistillConfig) -> "DynamicReliabilityGate":
        return cls(
            enabled=distill_config.dynamic_kd_enabled,
            ir_real_max_delta=distill_config.dynamic_kd_ir_real_max_delta,
            ir_real_min_total_weight=distill_config.dynamic_kd_ir_real_min_total_weight,
            ir_real_attenuation_temperature=distill_config.dynamic_kd_ir_real_attenuation_temperature,
            artifact_max_delta=distill_config.dynamic_kd_artifact_max_delta,
            temperature=distill_config.dynamic_kd_temperature,
            ema_momentum=distill_config.dynamic_kd_ema_momentum,
            min_weight=distill_config.dynamic_kd_min_weight,
            max_weight=distill_config.dynamic_kd_max_weight,
        )

    @property
    def ir_real_attenuation_active(self) -> bool:
        return self.enabled and self.ir_real_min_total_weight < 1.0

    @property
    def ir_real_active(self) -> bool:
        return self.enabled and (
            self.ir_real_max_delta > 0.0 or self.ir_real_min_total_weight < 1.0
        )

    @property
    def artifact_active(self) -> bool:
        return self.enabled and self.artifact_max_delta > 0.0

    def _bounded_weight(self, base_weight: float, delta: float, max_delta: float) -> float:
        low = min(self.min_weight, base_weight)
        high = max(self.max_weight, base_weight)
        raw = base_weight + max_delta * math.tanh(delta / self.temperature)
        return float(max(low, min(high, raw)))

    def _joint_total_weight(self, best_relative_delta: Optional[float]) -> float:
        if (
            not self.ir_real_attenuation_active
            or best_relative_delta is None
            or best_relative_delta >= 0.0
        ):
            return 1.0
        floor = float(self.ir_real_min_total_weight)
        scale = floor + (1.0 - floor) * math.exp(
            best_relative_delta / self.ir_real_attenuation_temperature
        )
        return float(max(floor, min(1.0, scale)))

    def compute_ir_real_weights(
        self,
        ir_output: AdapterOutput,
        rgb_output: AdapterOutput,
        settings: DistillationSettings,
        *,
        base_rgb_weight: float,
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...], Dict[str, float]]:
        """Compute per-image convex (w_ir, w_rgb) weights on unlabeled ir_real."""
        batch_size = len(ir_output.predictions)
        if batch_size != len(rgb_output.predictions):
            raise ValueError("ir_output and rgb_output must have matching batch sizes")
        base_rgb = float(base_rgb_weight)
        if not self.ir_real_active or batch_size == 0:
            return (1.0 - base_rgb,) * batch_size, (base_rgb,) * batch_size, {}

        rel_ir = per_image_teacher_reliability(ir_output.predictions, settings)
        rel_rgb = per_image_teacher_reliability(rgb_output.predictions, settings)
        batch_mean_ir = _mean_or_none(rel_ir)
        batch_mean_rgb = _mean_or_none(rel_rgb)
        ref_ir = self.ema_rel_ir if self.ema_rel_ir is not None else batch_mean_ir
        ref_rgb = self.ema_rel_rgb if self.ema_rel_rgb is not None else batch_mean_rgb

        w_rgb_list = []
        w_ir_list = []
        total_w_list = []
        for r_ir, r_rgb in zip(rel_ir, rel_rgb):
            if r_ir is None and r_rgb is None:
                w_rgb_rel = base_rgb
                best_delta = None
            elif r_ir is None:
                w_rgb_rel = self._bounded_weight(base_rgb, r_rgb, self.ir_real_max_delta)
                best_delta = None if ref_rgb is None else (r_rgb - ref_rgb)
            elif r_rgb is None:
                w_rgb_rel = self._bounded_weight(base_rgb, -r_ir, self.ir_real_max_delta)
                best_delta = None if ref_ir is None else (r_ir - ref_ir)
            else:
                d_rgb = r_rgb - ref_rgb
                d_ir = r_ir - ref_ir
                w_rgb_rel = self._bounded_weight(base_rgb, d_rgb - d_ir, self.ir_real_max_delta)
                best_delta = max(d_rgb, d_ir)
            total_w_b = self._joint_total_weight(best_delta)
            w_rgb_list.append(total_w_b * w_rgb_rel)
            w_ir_list.append(total_w_b * (1.0 - w_rgb_rel))
            total_w_list.append(total_w_b)

        self.ema_rel_ir = _update_ema(self.ema_rel_ir, batch_mean_ir, self.ema_momentum)
        self.ema_rel_rgb = _update_ema(self.ema_rel_rgb, batch_mean_rgb, self.ema_momentum)

        metrics: Dict[str, float] = {
            "dyn_kd_rgb_w_mean": float(sum(w_rgb_list) / len(w_rgb_list)),
            "dyn_kd_rgb_w_min": float(min(w_rgb_list)),
            "dyn_kd_rgb_w_max": float(max(w_rgb_list)),
            "dyn_kd_total_w_mean": float(sum(total_w_list) / len(total_w_list)),
            "dyn_kd_total_w_min": float(min(total_w_list)),
            "dyn_kd_total_w_max": float(max(total_w_list)),
        }
        if batch_mean_ir is not None:
            metrics["dyn_kd_rel_ir"] = batch_mean_ir
        if batch_mean_rgb is not None:
            metrics["dyn_kd_rel_rgb"] = batch_mean_rgb
        if self.ema_rel_ir is not None:
            metrics["dyn_kd_ema_rel_ir"] = self.ema_rel_ir
        if self.ema_rel_rgb is not None:
            metrics["dyn_kd_ema_rel_rgb"] = self.ema_rel_rgb
        return tuple(w_ir_list), tuple(w_rgb_list), metrics

    def compute_privileged_weights(
        self,
        domain: str,
        ir_output: AdapterOutput,
        rgb_ref_output: AdapterOutput,
        rgb_settings: DistillationSettings,
        *,
        base_priv_weight: float,
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...], Dict[str, float]]:
        """Compute per-image convex (w_ir, w_rgb_priv) weights on ir_gan or saga."""
        if domain not in {"ir_gan", "saga"}:
            raise ValueError(f"Unsupported artifact-gating domain: {domain}")
        batch_size = len(ir_output.predictions)
        if batch_size != len(rgb_ref_output.predictions):
            raise ValueError("ir_output and rgb_ref_output must have matching batch sizes")
        base_priv = float(base_priv_weight)
        if not self.artifact_active or batch_size == 0:
            return (1.0 - base_priv,) * batch_size, (base_priv,) * batch_size, {}

        ema_attr = "ema_fidelity_ir_gan" if domain == "ir_gan" else "ema_fidelity_saga"
        current_ema = getattr(self, ema_attr)
        fidelities = per_image_translation_fidelity(
            ir_output.predictions, rgb_ref_output.predictions, rgb_settings,
        )
        batch_mean_f = _mean_or_none(fidelities)
        ref_f = current_ema if current_ema is not None else batch_mean_f

        w_priv_list = []
        w_ir_list = []
        for fidelity in fidelities:
            if fidelity is None or ref_f is None:
                w_priv_b = base_priv
            else:
                delta = ref_f - fidelity
                w_priv_b = self._bounded_weight(base_priv, delta, self.artifact_max_delta)
            w_priv_list.append(w_priv_b)
            w_ir_list.append(1.0 - w_priv_b)

        updated_ema = _update_ema(current_ema, batch_mean_f, self.ema_momentum)
        setattr(self, ema_attr, updated_ema)

        metrics: Dict[str, float] = {
            "dyn_kd_priv_w_mean": float(sum(w_priv_list) / len(w_priv_list)),
            "dyn_kd_priv_w_min": float(min(w_priv_list)),
            "dyn_kd_priv_w_max": float(max(w_priv_list)),
        }
        if batch_mean_f is not None:
            metrics["dyn_kd_fidelity_mean"] = batch_mean_f
        if updated_ema is not None:
            metrics["dyn_kd_ema_fidelity"] = updated_ema
        return tuple(w_ir_list), tuple(w_priv_list), metrics

    def state_dict(self) -> Dict[str, Optional[float]]:
        return {key: getattr(self, key) for key in _EMA_KEYS}

    def load_state_dict(self, state: Mapping[str, Optional[float]]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("dynamic_kd_gate state must be a mapping")
        validated = {
            key: _validate_optional_ema(state.get(key), key)
            for key in _EMA_KEYS
        }
        for key, value in validated.items():
            setattr(self, key, value)


__all__ = [
    "DynamicReliabilityGate",
    "per_image_teacher_reliability",
    "per_image_translation_fidelity",
]
