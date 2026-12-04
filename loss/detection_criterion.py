"""Detector-neutral supervised and distillation losses."""

import math
from typing import Optional, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F
from torchvision.ops import roi_align

from configs.distillation import DistillConfig
from configs.loss import LossConfig
from configs.model import FCOSModelConfig
from models.detector_adapter import (
    CriterionResult,
    DetectorCriterion,
    DistillationPair,
    DistillationSettings,
    ObjectFeaturePair,
    Predictions,
    SupervisedBatch,
)


def _hm_focal_elementwise(
    logits: Tensor,
    targets: Tensor,
    alpha: float,
    gamma: float,
    weight_type: str = FCOSModelConfig.vfl_weight_type,
) -> Tensor:
    """Return unreduced HM/varifocal-style BCE terms."""

    if logits.shape != targets.shape:
        raise ValueError("HM-Focal logits and targets must have the same shape")
    probabilities = logits.sigmoid()
    targets = targets.to(dtype=logits.dtype)
    positive = targets > 0
    negative_weight = alpha * (probabilities - targets).abs().pow(gamma)
    if weight_type == "iou":
        positive_weight = targets
    elif weight_type == "hm":
        positive_weight = torch.sqrt(
            probabilities.detach().clamp_min(0) * targets.clamp_min(0)
        )
    elif weight_type == "hm_rev":
        positive_weight = 1.0 - torch.sqrt(
            probabilities.detach().clamp_min(0) * targets.clamp_min(0)
        )
    elif weight_type in {"binary", "ones"}:
        positive_weight = torch.ones_like(targets)
    else:
        raise ValueError(f"Unsupported HM-Focal weight_type: {weight_type}")
    focal_weight = torch.where(positive, positive_weight, negative_weight)
    return F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    ) * focal_weight


def _iou_loss_xyxy(
    pred_boxes: Tensor, target_boxes: Tensor, eps: float = 1e-7
) -> Tensor:
    """Return unreduced aligned ``1 - IoU`` for decoded XYXY boxes."""

    if pred_boxes.shape != target_boxes.shape or pred_boxes.shape[-1] != 4:
        raise ValueError("pred_boxes and target_boxes must both have shape [N, 4]")
    top_left = torch.maximum(pred_boxes[..., :2], target_boxes[..., :2])
    bottom_right = torch.minimum(pred_boxes[..., 2:], target_boxes[..., 2:])
    intersection_wh = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    pred_wh = (pred_boxes[..., 2:] - pred_boxes[..., :2]).clamp_min(0)
    target_wh = (target_boxes[..., 2:] - target_boxes[..., :2]).clamp_min(0)
    pred_area = pred_wh[..., 0] * pred_wh[..., 1]
    target_area = target_wh[..., 0] * target_wh[..., 1]
    union = pred_area + target_area - intersection
    return 1.0 - intersection / union.clamp_min(eps)


def _giou_loss_xyxy(
    pred_boxes: Tensor, target_boxes: Tensor, eps: float = 1e-7
) -> Tensor:
    """Return unreduced aligned GIoU loss for decoded XYXY boxes."""

    if pred_boxes.shape != target_boxes.shape or pred_boxes.shape[-1] != 4:
        raise ValueError("pred_boxes and target_boxes must both have shape [N, 4]")
    top_left = torch.maximum(pred_boxes[..., :2], target_boxes[..., :2])
    bottom_right = torch.minimum(pred_boxes[..., 2:], target_boxes[..., 2:])
    intersection_wh = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    pred_wh = (pred_boxes[..., 2:] - pred_boxes[..., :2]).clamp_min(0)
    target_wh = (target_boxes[..., 2:] - target_boxes[..., :2]).clamp_min(0)
    pred_area = pred_wh[..., 0] * pred_wh[..., 1]
    target_area = target_wh[..., 0] * target_wh[..., 1]
    union = pred_area + target_area - intersection
    iou = intersection / union.clamp_min(eps)
    enclosing_top_left = torch.minimum(pred_boxes[..., :2], target_boxes[..., :2])
    enclosing_bottom_right = torch.maximum(pred_boxes[..., 2:], target_boxes[..., 2:])
    enclosing_wh = (enclosing_bottom_right - enclosing_top_left).clamp_min(0)
    enclosing_area = enclosing_wh[..., 0] * enclosing_wh[..., 1]
    giou = iou - (enclosing_area - union) / enclosing_area.clamp_min(eps)
    return 1.0 - giou


def _pairwise_iou_xyxy(boxes: Tensor, eps: float = 1e-7) -> Tensor:
    """Return the IoU matrix for decoded XYXY boxes from one image."""

    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape [N, 4]")
    top_left = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    bottom_right = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection_wh = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0)
    area = wh[:, 0] * wh[:, 1]
    union = area[:, None] + area[None, :] - intersection
    return intersection / union.clamp_min(eps)


def _zero_with_grad(*tensors: Tensor) -> Tensor:
    """Create a scalar zero connected to every supplied computation graph."""

    connected = None
    for tensor in tensors:
        term = tensor.sum() * 0.0
        connected = term if connected is None else connected + term
    if connected is None:
        return torch.tensor(0.0)
    return connected


def _cat_or_none(tensors: Sequence[Tensor]) -> Optional[Tensor]:
    if not tensors:
        return None
    return torch.cat(tuple(tensors), dim=0)


@torch.no_grad()
def _select_distillation_rows(teacher_prob, teacher_quality_prob, settings):
    """Share the exact batch-global / class-balanced HM/top-k rule between KD and evaluation."""
    max_prob, pred_class = teacher_prob.max(dim=1)
    hm = max_prob.pow(settings.hm_alpha)
    hm = hm * teacher_quality_prob.pow(settings.hm_beta)
    total_rows, num_classes = teacher_prob.shape
    if total_rows == 0:
        return torch.zeros(0, dtype=torch.bool, device=teacher_prob.device), hm
    count = min(total_rows, max(1, int(math.ceil(total_rows * settings.top_ratio))))

    if settings.class_min_hm_scales is not None:
        if len(settings.class_min_hm_scales) != num_classes:
            raise ValueError(
                f"class_min_hm_scales length ({len(settings.class_min_hm_scales)}) "
                f"must match num_classes ({num_classes})"
            )
        scales = torch.tensor(
            settings.class_min_hm_scales, dtype=hm.dtype, device=hm.device
        )
        row_min_hm = settings.min_hm * scales[pred_class]
    else:
        row_min_hm = settings.min_hm

    eligible = hm >= row_min_hm
    selected = torch.zeros(total_rows, dtype=torch.bool, device=hm.device)
    min_share = float(settings.class_balance_min_share)

    if min_share > 0.0 and num_classes > 1 and count >= num_classes:
        per_class_quota = min(count // num_classes, max(1, int(count * min_share)))
        for cls_idx in range(num_classes):
            cls_indices = torch.nonzero(
                eligible & (pred_class == cls_idx), as_tuple=False
            ).squeeze(1)
            if cls_indices.numel() == 0:
                continue
            take = min(per_class_quota, int(cls_indices.numel()))
            if take == int(cls_indices.numel()):
                selected[cls_indices] = True
            else:
                top_rel = hm[cls_indices].topk(take, dim=0).indices
                selected[cls_indices[top_rel]] = True

    remaining = count - int(selected.sum().item())
    if remaining > 0:
        rem_indices = torch.nonzero(eligible & (~selected), as_tuple=False).squeeze(1)
        if rem_indices.numel() > 0:
            take = min(remaining, int(rem_indices.numel()))
            if take == int(rem_indices.numel()):
                selected[rem_indices] = True
            else:
                top_rel = hm[rem_indices].topk(take, dim=0).indices
                selected[rem_indices[top_rel]] = True

    return selected, hm


@torch.no_grad()
def select_distillation_masks(predictions, settings):
    """Select teacher rows without student forward or computation of KD losses."""
    if not predictions:
        return ()
    selected, _ = _select_distillation_rows(
        torch.cat([p.class_logits for p in predictions]).sigmoid(),
        torch.cat([p.quality_logits for p in predictions]).sigmoid(), settings,
    )
    return tuple(selected.split([len(p.boxes) for p in predictions]))


_FPN_LEVEL_NUMBERS = {"p3": 3, "p4": 4, "p5": 5}


def _assign_rois_to_levels(
    boxes: Tensor,
    levels: Sequence[str],
    *,
    assignment: str,
    canonical_scale: float,
) -> tuple[Optional[Tensor], ...]:
    """Partition valid ROI rows ``[M, 5]`` across FPN levels."""
    if assignment == "all":
        return tuple(boxes for _ in levels)
    if any(level not in _FPN_LEVEL_NUMBERS for level in levels):
        raise ValueError("fpn_canonical assignment supports P3-P5 levels")
    wh = (boxes[:, 3:5] - boxes[:, 1:3]).clamp_min(1e-6)
    scales = torch.sqrt(wh[:, 0] * wh[:, 1])
    # Canonical FPN level k = floor(4 + log2(sqrt(w*h) / canonical_scale)).
    # With canonical_scale=112 (FCOS starts at P3, one octave above Faster R-CNN's P2):
    #   sqrt(w*h) < 112 -> P3, [112, 224) -> P4, >= 224 -> P5.
    target_levels = torch.floor(
        4.0 + torch.log2(scales / float(canonical_scale)) + 1e-6
    ).to(torch.long)
    sorted_indices = sorted(range(len(levels)), key=lambda i: _FPN_LEVEL_NUMBERS[levels[i]])
    sorted_numbers = torch.tensor(
        [_FPN_LEVEL_NUMBERS[levels[i]] for i in sorted_indices],
        device=boxes.device,
        dtype=torch.long,
    )
    nearest_sorted = (target_levels[:, None] - sorted_numbers[None, :]).abs().argmin(dim=1)
    sorted_to_orig = torch.tensor(sorted_indices, device=boxes.device, dtype=torch.long)
    assigned_index = sorted_to_orig[nearest_sorted]
    per_level = []
    for index in range(len(levels)):
        mask = assigned_index == index
        per_level.append(boxes[mask] if bool(mask.any().item()) else None)
    return tuple(per_level)


class DetectionLossCriterion(DetectorCriterion):
    """HM-Focal supervised loss and position-wise distillation."""

    def __init__(
        self,
        alpha: float = FCOSModelConfig.vfl_alpha,
        gamma: float = FCOSModelConfig.vfl_gamma,
        weight_type: str = FCOSModelConfig.vfl_weight_type,
        kd_gamma: float = DistillConfig.kd_gamma,
        sup_box_loss_type: str = "giou",
    ) -> None:
        super().__init__()
        if alpha < 0 or gamma < 0 or kd_gamma < 0:
            raise ValueError("loss exponents must be non-negative")
        if sup_box_loss_type not in {"iou", "giou"}:
            raise ValueError("sup_box_loss_type must be 'iou' or 'giou'")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.weight_type = weight_type
        self.kd_gamma = float(kd_gamma)
        self.sup_box_loss_type = sup_box_loss_type

    def color_consistency(
        self,
        pair: ObjectFeaturePair,
        *,
        level_weights,
        assignment: str = LossConfig.color_consistency_assignment,
        canonical_scale: float = LossConfig.color_consistency_canonical_scale,
        grid_size: int = LossConfig.color_consistency_grid_size,
        metric: str = LossConfig.color_consistency_metric,
    ) -> CriterionResult:
        """Object-level feature consistency across configured FPN levels.

        ROIAlign uses GT in resized-image coordinates. Teacher features are
        detached before pooling; only student features receive this gradient.
        With ``assignment="fpn_canonical"``, each box is matched to its canonical
        FPN level (P3/P4/P5) and active level weights are renormalized so empty
        levels never dilute the batch loss.
        """
        count = len(pair.student)
        if not count or any(
            len(items) != count
            for items in (pair.teacher, pair.spatial_scales, pair.levels, level_weights)
        ):
            raise ValueError("color consistency levels, features and weights must match")
        if (
            any(not math.isfinite(w) or w < 0 for w in level_weights)
            or not math.isfinite(sum(level_weights))
            or sum(level_weights) <= 0
        ):
            raise ValueError("color consistency weights must have a finite positive sum")
        if assignment not in {"fpn_canonical", "all"}:
            raise ValueError("color consistency assignment must be 'fpn_canonical' or 'all'")
        if isinstance(canonical_scale, bool) or not math.isfinite(canonical_scale) or canonical_scale <= 0:
            raise ValueError("color consistency canonical_scale must be finite and positive")
        if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 1:
            raise ValueError("color consistency grid_size must be a positive integer")
        if metric not in {"cosine", "l1"}:
            raise ValueError("color consistency metric must be 'cosine' or 'l1'")
        reference = pair.student[0]
        for student, teacher, scale in zip(pair.student, pair.teacher, pair.spatial_scales):
            if (
                student.ndim != 4
                or student.shape != teacher.shape
                or student.shape[0] != len(pair.targets)
                or student.device != teacher.device
                or student.dtype != teacher.dtype
                or student.device != reference.device
                or student.dtype != reference.dtype
                or not student.is_floating_point()
                or not math.isfinite(scale)
                or scale <= 0
            ):
                raise ValueError("color consistency requires matched floating point feature maps and targets")
        rois = []
        for index, target in enumerate(pair.targets):
            boxes = target["boxes"].detach().to(device=reference.device, dtype=reference.dtype)
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("object boxes must have shape [N, 4]")
            valid = torch.isfinite(boxes).all(dim=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[valid]
            if boxes.numel():
                rois.append(torch.cat((boxes.new_full((len(boxes), 1), index), boxes), dim=1))
        losses = []
        actives = []
        metrics = {"color_objects": sum(len(roi) for roi in rois)}
        all_boxes = torch.cat(rois) if rois else None
        per_level_boxes = (
            _assign_rois_to_levels(
                all_boxes,
                pair.levels,
                assignment=assignment,
                canonical_scale=canonical_scale,
            )
            if all_boxes is not None
            else (None,) * count
        )
        for level, student, teacher, scale, level_boxes in zip(
            pair.levels, pair.student, pair.teacher, pair.spatial_scales, per_level_boxes
        ):
            level_count = 0 if level_boxes is None else int(level_boxes.shape[0])
            metrics[f"color_objects_{level}"] = level_count
            if level_count == 0:
                loss = _zero_with_grad(student)
                actives.append(False)
            else:
                student_rois = roi_align(
                    student, level_boxes, output_size=grid_size, spatial_scale=scale,
                    sampling_ratio=-1, aligned=True,
                )
                with torch.no_grad():
                    teacher_rois = roi_align(
                        teacher.detach(), level_boxes, output_size=grid_size, spatial_scale=scale,
                        sampling_ratio=-1, aligned=True,
                    )
                    teacher_norm = F.normalize(teacher_rois, dim=1, eps=1e-6)
                student_norm = F.normalize(student_rois, dim=1, eps=1e-6)
                if metric == "cosine":
                    loss = (1.0 - (student_norm * teacher_norm).sum(dim=1)).mean()
                else:
                    loss = F.l1_loss(student_norm, teacher_norm)
                actives.append(True)
            losses.append(loss)
            metrics[f"color_loss_{level}"] = loss.detach()
        active_weight_sum = sum(
            weight for weight, active in zip(level_weights, actives) if active
        )
        if active_weight_sum > 0:
            total = sum(
                loss * (weight / active_weight_sum) if active else loss
                for loss, weight, active in zip(losses, level_weights, actives)
            )
        else:
            total = _zero_with_grad(*pair.student)
        return CriterionResult({"loss_color_consistency": total}, metrics)

    @staticmethod
    def _supervised_tensors(batch: SupervisedBatch):
        predictions = batch.predictions
        targets = batch.targets
        class_logits = _cat_or_none([p.class_logits for p in predictions])
        boxes = _cat_or_none([p.boxes for p in predictions])
        quality_logits = _cat_or_none([p.quality_logits for p in predictions])
        class_targets = _cat_or_none([t["class_targets"] for t in targets])
        box_targets = _cat_or_none([t["box_targets"] for t in targets])
        quality_targets = _cat_or_none([t["quality_targets"] for t in targets])
        foreground = _cat_or_none([t["foreground"] for t in targets])
        return (
            class_logits,
            boxes,
            quality_logits,
            class_targets,
            box_targets,
            quality_targets,
            foreground,
        )

    def supervised(self, batch: SupervisedBatch) -> CriterionResult:
        (
            class_logits,
            boxes,
            quality_logits,
            class_targets,
            box_targets,
            quality_targets,
            foreground,
        ) = self._supervised_tensors(batch)
        if class_logits is None:
            zero = _zero_with_grad()
            return CriterionResult({"loss_cls": zero, "loss_box": zero, "loss_quality": zero})

        num_foreground = int(foreground.sum().item())
        denominator = max(1, num_foreground)
        cls_elementwise = _hm_focal_elementwise(
            class_logits,
            class_targets,
            alpha=self.alpha,
            gamma=self.gamma,
            weight_type=self.weight_type,
        )
        loss_cls = cls_elementwise.sum() / denominator
        if num_foreground:
            box_loss_fn = (
                _giou_loss_xyxy if self.sup_box_loss_type == "giou" else _iou_loss_xyxy
            )
            loss_box = box_loss_fn(
                boxes[foreground], box_targets[foreground]
            ).sum() / denominator
            loss_quality = F.binary_cross_entropy_with_logits(
                quality_logits[foreground],
                quality_targets[foreground].to(dtype=quality_logits.dtype),
                reduction="sum",
            ) / denominator
        else:
            loss_box = _zero_with_grad(boxes)
            loss_quality = _zero_with_grad(quality_logits)
        return CriterionResult({
            "loss_cls": loss_cls,
            "loss_box": loss_box,
            "loss_quality": loss_quality,
        })

    @staticmethod
    def _pair_tensors(pair: DistillationPair):
        student = pair.student
        teacher = pair.teacher
        s_cls = _cat_or_none([p.class_logits for p in student])
        t_cls = _cat_or_none([p.class_logits for p in teacher])
        s_boxes = _cat_or_none([p.boxes for p in student])
        t_boxes = _cat_or_none([p.boxes for p in teacher])
        s_quality = _cat_or_none([p.quality_logits for p in student])
        t_quality = _cat_or_none([p.quality_logits for p in teacher])
        return s_cls, t_cls, s_boxes, t_boxes, s_quality, t_quality

    def _uhl_loss(self, pair: DistillationPair, selected: Tensor) -> Tensor:
        """Build overlap targets per image and supervise student logits."""

        logits = []
        targets = []
        offset = 0
        for student, teacher in zip(pair.student, pair.teacher):
            row_count = student.class_logits.shape[0]
            image_selected = selected[offset : offset + row_count]
            offset += row_count
            if int(image_selected.sum().item()) <= 1:
                continue

            selected_boxes = student.boxes[image_selected].detach()
            pairwise_iou = _pairwise_iou_xyxy(selected_boxes)
            pairwise_iou.fill_diagonal_(0.0)
            max_iou = pairwise_iou.max(dim=1).values
            overlapping = max_iou > 0
            if not overlapping.any():
                continue

            selected_logits = student.class_logits[image_selected]
            teacher_labels = (
                teacher.class_logits.detach().sigmoid().argmax(dim=1)[image_selected]
            )
            image_targets = torch.zeros_like(selected_logits)
            image_targets[overlapping, teacher_labels[overlapping]] = max_iou[
                overlapping
            ]
            logits.append(selected_logits[overlapping])
            targets.append(image_targets[overlapping])

        if not logits:
            return _zero_with_grad(*(p.class_logits for p in pair.student))
        return _hm_focal_elementwise(
            torch.cat(logits, dim=0),
            torch.cat(targets, dim=0),
            alpha=self.alpha,
            gamma=self.gamma,
            weight_type=self.weight_type,
        ).mean()

    @staticmethod
    def _metrics(
        device: torch.device,
        count: int,
        total: int,
        hm_sum: float,
    ):
        ratio = count / total if total else 0.0
        empty = float(count == 0)
        values = {
            "kd_selected_count": torch.tensor(float(count), device=device),
            "kd_selected_ratio": torch.tensor(ratio, device=device),
            "kd_hm_sum": torch.tensor(hm_sum, device=device),
            "kd_empty_mask": torch.tensor(empty, device=device),
        }
        return values

    def distillation(
        self,
        pair: DistillationPair,
        settings: DistillationSettings,
    ):
        (
            student_cls,
            teacher_cls,
            student_boxes,
            teacher_boxes,
            student_quality,
            teacher_quality,
        ) = self._pair_tensors(pair)
        if student_cls is None:
            zero = _zero_with_grad()
            metrics = self._metrics(torch.device("cpu"), 0, 0, 0.0)
            return CriterionResult(
                losses={
                    "loss_kd_cls": zero,
                    "loss_kd_box": zero,
                    "loss_kd_quality": zero,
                    "loss_kd_uhl": zero,
                },
                metrics=metrics,
                selected_masks=(),
            )

        total_rows = student_cls.shape[0]
        if total_rows != teacher_cls.shape[0]:
            raise ValueError("distillation rows must match")
        device = student_cls.device
        with torch.no_grad():
            teacher_prob = teacher_cls.detach().sigmoid()
            teacher_quality_prob = teacher_quality.detach().sigmoid()
            selected, hm = _select_distillation_rows(teacher_prob, teacher_quality_prob, settings)
            selected_hm = hm[selected]
            hm_sum = float(selected_hm.sum().item())
            denominator = selected_hm.sum().clamp_min(1.0)
            reliability = torch.exp(
                -(1.0 - hm) / settings.uncertainty_alpha
            ).detach()

        if selected.any():
            student_prob = student_cls.sigmoid()
            cls_elementwise = F.binary_cross_entropy(
                student_prob[selected],
                teacher_prob[selected],
                reduction="none",
            ) * (
                student_prob[selected] - teacher_prob[selected]
            ).abs().pow(self.kd_gamma)
            cls_per_row = cls_elementwise.sum(dim=1)
            loss_kd_cls = (
                cls_per_row * reliability[selected]
            ).sum() / denominator

            box_per_row = _giou_loss_xyxy(
                student_boxes[selected], teacher_boxes[selected].detach()
            )
            loss_kd_box = (
                box_per_row * reliability[selected]
            ).sum() / denominator
            quality_per_row = F.binary_cross_entropy_with_logits(
                student_quality[selected],
                teacher_quality_prob[selected],
                reduction="none",
            )
            loss_kd_quality = (
                quality_per_row * reliability[selected]
            ).sum() / denominator
        else:
            loss_kd_cls = _zero_with_grad(student_cls)
            loss_kd_box = _zero_with_grad(student_boxes)
            loss_kd_quality = _zero_with_grad(student_quality)

        loss_kd_uhl = self._uhl_loss(pair, selected)

        return CriterionResult(
            losses={
                "loss_kd_cls": loss_kd_cls,
                "loss_kd_box": loss_kd_box,
                "loss_kd_quality": loss_kd_quality,
                "loss_kd_uhl": loss_kd_uhl,
            },
            metrics=self._metrics(device, int(selected.sum().item()), total_rows, hm_sum),
            # Reuse the mask above rather than recomputing top-k for diagnostics.
            # Splitting preserves batch-global selection and per-image identity.
            selected_masks=tuple(selected.detach().split(
                [p.class_logits.shape[0] for p in pair.teacher]
            )),
        )

    def consensus_distillation(
        self,
        pairs: Sequence[DistillationPair],
        teacher_weights: Sequence[float],
        settings: DistillationSettings,
    ) -> CriterionResult:
        """Filter ir_real anchors by fused dual-teacher HM without altering primary teacher boxes."""
        if len(pairs) < 2 or len(pairs) != len(teacher_weights):
            raise ValueError("consensus_distillation requires at least two pairs matching teacher_weights")
        fused_predictions = fuse_teacher_scores_keep_primary_boxes(
            tuple(pair.teacher for pair in pairs),
            teacher_weights,
        )
        fused_pair = DistillationPair(pairs[0].student, fused_predictions)
        return self.distillation(fused_pair, settings)

    def confident_background_mining(
        self,
        pairs: Sequence[DistillationPair],
        selected_masks_list: Sequence[Sequence[Tensor]],
        *,
        teacher_thresh: float = LossConfig.ir_real_bg_teacher_thresh,
        student_thresh: float = LossConfig.ir_real_bg_student_thresh,
        max_ratio: float = LossConfig.ir_real_bg_max_ratio,
        hm_denominator: float = 1.0,
    ) -> CriterionResult:
        """Apply a gentle focal negative loss only where all teachers agree on background
        and the student fires a clear false positive.
        """
        if not pairs or len(pairs) != len(selected_masks_list):
            raise ValueError("pairs and selected_masks_list must be non-empty and match in length")
        for name, value in (("teacher_thresh", teacher_thresh), ("student_thresh", student_thresh)):
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if isinstance(max_ratio, bool) or not math.isfinite(max_ratio) or max_ratio <= 0.0:
            raise ValueError("max_ratio must be finite and positive")
        if isinstance(hm_denominator, bool) or not math.isfinite(hm_denominator) or hm_denominator < 0.0:
            raise ValueError("hm_denominator must be finite and non-negative")

        student_cls = _cat_or_none([p.class_logits for p in pairs[0].student])
        if student_cls is None or student_cls.shape[0] == 0:
            device = torch.device("cpu") if student_cls is None else student_cls.device
            zero = _zero_with_grad() if student_cls is None else _zero_with_grad(student_cls)
            return CriterionResult(
                losses={"loss_kd_bg_neg": zero},
                metrics={
                    "bg_neg_candidates": torch.tensor(0.0, device=device),
                    "bg_neg_mined_count": torch.tensor(0.0, device=device),
                },
            )

        total_rows = student_cls.shape[0]
        device = student_cls.device
        with torch.no_grad():
            any_selected = torch.zeros(total_rows, dtype=torch.bool, device=device)
            all_teachers_bg = torch.ones(total_rows, dtype=torch.bool, device=device)
            for pair, masks in zip(pairs, selected_masks_list):
                t_cls = _cat_or_none([p.class_logits for p in pair.teacher])
                if t_cls is None or t_cls.shape != student_cls.shape:
                    raise ValueError("teacher class logits must match student shape")
                t_max_prob = t_cls.detach().sigmoid().max(dim=1).values
                all_teachers_bg &= t_max_prob < teacher_thresh
                if masks:
                    sel = torch.cat([m.to(device=device, dtype=torch.bool) for m in masks], dim=0)
                    if sel.shape != (total_rows,):
                        raise ValueError("selected_masks must match total anchor count")
                    any_selected |= sel

            bg_anchor_mask = (~any_selected) & all_teachers_bg
            bg_candidates = int(bg_anchor_mask.sum().item())

            s_prob = student_cls.detach().sigmoid()
            hard_mask = bg_anchor_mask[:, None] & (s_prob > student_thresh)
            flat_indices = torch.nonzero(hard_mask.reshape(-1), as_tuple=False).squeeze(1)
            selected_count = max(1, int(any_selected.sum().item()))
            max_cells = max(16, int(math.ceil(max_ratio * selected_count)))
            if flat_indices.numel() > max_cells:
                flat_probs = s_prob.reshape(-1)[flat_indices]
                top_rel = flat_probs.topk(max_cells, dim=0).indices
                flat_indices = flat_indices[top_rel]

        mined_count = int(flat_indices.numel())
        if mined_count > 0:
            mined_logits = student_cls.reshape(-1)[flat_indices]
            mined_probs = mined_logits.sigmoid()
            focal_weight = self.alpha * mined_probs.pow(self.gamma)
            per_cell = (
                F.binary_cross_entropy_with_logits(
                    mined_logits, torch.zeros_like(mined_logits), reduction="none"
                )
                * focal_weight
            )
            denominator = max(1.0, float(hm_denominator))
            loss_bg_neg = per_cell.sum() / denominator
        else:
            loss_bg_neg = _zero_with_grad(student_cls)

        return CriterionResult(
            losses={"loss_kd_bg_neg": loss_bg_neg},
            metrics={
                "bg_neg_candidates": torch.tensor(float(bg_candidates), device=device),
                "bg_neg_mined_count": torch.tensor(float(mined_count), device=device),
            },
        )


@torch.no_grad()
def fuse_teacher_scores_keep_primary_boxes(
    teacher_predictions_list: Sequence[Sequence[Predictions]],
    teacher_weights: Sequence[float],
) -> tuple[Predictions, ...]:
    """Fuse anchor-aligned class & quality probabilities for HM filtering while keeping primary boxes untouched."""
    if len(teacher_predictions_list) < 2 or len(teacher_predictions_list) != len(teacher_weights):
        raise ValueError("fuse_teacher_scores_keep_primary_boxes requires >=2 teachers matching teacher_weights")
    weights = [float(w) for w in teacher_weights]
    if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError("teacher_weights must be finite, non-negative and have a positive sum")
    weight_sum = sum(weights)
    norm_weights = [w / weight_sum for w in weights]

    batch_size = len(teacher_predictions_list[0])
    if any(len(preds) != batch_size for preds in teacher_predictions_list):
        raise ValueError("all teachers must produce the same batch size")

    fused_list = []
    for image_index in range(batch_size):
        preds = [teacher_preds[image_index] for teacher_preds in teacher_predictions_list]
        ref = preds[0]
        for other in preds[1:]:
            if (
                other.class_logits.shape != ref.class_logits.shape
                or other.boxes.shape != ref.boxes.shape
                or other.quality_logits.shape != ref.quality_logits.shape
            ):
                raise ValueError("teacher predictions must share identical anchor shapes")

        if ref.class_logits.shape[0] == 0:
            fused_list.append(
                Predictions(
                    class_logits=ref.class_logits.detach().clone(),
                    boxes=ref.boxes.detach().clone(),
                    quality_logits=ref.quality_logits.detach().clone(),
                )
            )
            continue

        prob_ens = None
        quality_ens = None
        for pred, w in zip(preds, norm_weights):
            prob = pred.class_logits.detach().sigmoid()
            quality = pred.quality_logits.detach().sigmoid()
            prob_ens = w * prob if prob_ens is None else prob_ens + w * prob
            quality_ens = w * quality if quality_ens is None else quality_ens + w * quality

        eps = 1e-6
        prob_ens = prob_ens.clamp(eps, 1.0 - eps)
        quality_ens = quality_ens.clamp(eps, 1.0 - eps)
        fused_list.append(
            Predictions(
                class_logits=torch.logit(prob_ens),
                boxes=ref.boxes.detach().clone(),
                quality_logits=torch.logit(quality_ens),
            )
        )
    return tuple(fused_list)


__all__ = [
    "DetectionLossCriterion",
    "fuse_teacher_scores_keep_primary_boxes",
    "select_distillation_masks",
    "_hm_focal_elementwise",
    "_iou_loss_xyxy",
    "_zero_with_grad",
]
