"""Execute loss computation with weights and KD settings resolved by the caller."""

import torch


def component_weight(name: str, *, uhl: float, quality: float, deltas: float, logits: float):
    """Apply the original name matching order to explicitly supplied weights."""
    if "uhl" in name:
        return uhl
    if "quality" in name:
        return quality
    if "box" in name or "delta" in name:
        return deltas
    if "cls" in name or "logit" in name:
        return logits
    return 1.0


class LossFlow:
    """Accumulate one iteration's losses without selecting phases or teachers."""

    def __init__(
        self,
        *,
        uhl: float,
        quality: float,
        deltas: float,
        logits: float,
        sup_cls: float = 1.0,
        sup_box: float = 1.0,
        sup_quality: float = 1.0,
    ):
        # Each instance belongs to one iteration. Resolve configuration upstream
        # and keep its differentiable total separate from detached log values.
        self._kd_weights = dict(uhl=uhl, quality=quality, deltas=deltas, logits=logits)
        self._sup_weights = dict(uhl=1.0, quality=sup_quality, deltas=sup_box, logits=sup_cls)
        self.total_loss = None
        self.logs = {}

    def _add(self, name, value, phase_weight, log_name, *, weights=None):
        # Keep multiplication and accumulation order for numerical parity.
        scale = 1.0 if weights is None else component_weight(name, **weights)
        weighted = value * phase_weight * scale
        self.total_loss = (
            weighted if self.total_loss is None else self.total_loss + weighted
        )
        self.logs[log_name] = float(weighted.detach().item())

    def supervised(self, student, student_output, targets, *, phase_weight: float):
        # Reuse the existing student forward to compute GT losses; apply the
        # supervised component weights (independent of KD logit scaling).
        for name, value in student.supervised_from_output(student_output, targets).losses.items():
            self._add(name, value, phase_weight, f"sup_{name}", weights=self._sup_weights)

    def color_consistency(
        self,
        student,
        student_output,
        teacher_output,
        *,
        weight: float,
        levels,
        level_weights,
        assignment: str | None = None,
        canonical_scale: float | None = None,
        grid_size: int | None = None,
        metric: str | None = None,
    ):
        """Accumulate multi-level object feature consistency with one explicit weight."""
        kwargs = {"levels": levels, "level_weights": level_weights}
        if assignment is not None:
            kwargs["assignment"] = assignment
        if canonical_scale is not None:
            kwargs["canonical_scale"] = canonical_scale
        if grid_size is not None:
            kwargs["grid_size"] = grid_size
        if metric is not None:
            kwargs["metric"] = metric
        result = student.color_consistency_from_outputs(
            student_output, teacher_output, **kwargs,
        )
        for name, value in result.losses.items():
            self._add(name, value, weight, name)
        for name, value in result.metrics.items():
            self.logs[name] = float(value.detach().item()) if isinstance(value, torch.Tensor) else value
        return result

    def distill(
        self, student, student_output, teacher_output, settings,
        *, teacher_name: str, phase_weight: float,
    ):
        # The caller has already selected and forwarded this teacher. Delegate
        # prediction matching and loss formulas to the existing wrapper/criterion.
        result = student.distill_from_outputs(student_output, teacher_output, settings)
        # Teacher-specific names keep contributions distinct when aggregating
        # multiple distillation results into the same iteration total.
        for name, value in result.losses.items():
            self._add(name, value, phase_weight, f"{name}_{teacher_name}", weights=self._kd_weights)
        # Diagnostics are observations only; they never contribute to backward.
        for name, value in result.metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                self.logs[f"{name}_{teacher_name}"] = float(value.detach().item())
        # The observer may inspect selection metadata from this same KD call.
        # Only the loss/metric fields above enter the existing training path.
        return result

    def distill_consensus(
        self,
        student,
        student_output,
        teacher_outputs,
        teacher_weights,
        settings,
        *,
        teacher_name: str = "consensus",
        phase_weight: float,
    ):
        """Filter ir_real anchors by fused dual-teacher HM while keeping primary teacher boxes."""
        result = student.distill_consensus_from_outputs(
            student_output, teacher_outputs, teacher_weights, settings,
        )
        for name, value in result.losses.items():
            self._add(name, value, phase_weight, f"{name}_{teacher_name}", weights=self._kd_weights)
        for name, value in result.metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                self.logs[f"{name}_{teacher_name}"] = float(value.detach().item())
        return result

    def background_mining(
        self,
        student,
        student_output,
        teacher_outputs,
        selected_masks_list,
        *,
        weight: float,
        teacher_thresh: float,
        student_thresh: float,
        max_ratio: float,
        hm_denominator: float,
    ):
        """Accumulate gentle confident-background negative mining on unlabeled ir_real."""
        result = student.background_mining_from_outputs(
            student_output,
            teacher_outputs,
            selected_masks_list,
            teacher_thresh=teacher_thresh,
            student_thresh=student_thresh,
            max_ratio=max_ratio,
            hm_denominator=hm_denominator,
        )
        for name, value in result.losses.items():
            self._add(name, value, weight, name)
        for name, value in result.metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                self.logs[name] = float(value.detach().item())
        return result
