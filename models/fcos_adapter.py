"""Torchvision FCOS adapter for detector-neutral training.

Only this module knows Torchvision's FCOS head layout, anchor assignment, box
coder, and native detection postprocessing.  The public output is decoded XYXY
boxes plus foreground/quality logits.
"""

from dataclasses import dataclass
import copy
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from torchvision.models.detection.fcos import FCOSClassificationHead, FCOSHead
from torchvision.models.detection.transform import resize_boxes

from configs.model import FCOSModelConfig
from configs.types import ClassificationInitMode

from .detector_adapter import (
    AdapterOutput,
    DetectorAdapter,
    DistillationPair,
    MaskedFeaturePair,
    ObjectFeaturePair,
    Predictions,
    SupervisedBatch,
    Targets,
)


class _RegressionHeadWithoutCenterness(nn.Module):
    """Torchvision regression tower and predictor without the old ctrness head."""

    def __init__(self, conv: nn.Module, bbox_reg: nn.Module, num_anchors: int):
        super().__init__()
        self.conv = conv
        self.bbox_reg = bbox_reg
        self.num_anchors = num_anchors

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        outputs = []
        for feature in features:
            regression_feature = self.conv(feature)
            regression = F.relu(self.bbox_reg(regression_feature))
            batch, _, height, width = regression.shape
            regression = regression.view(
                batch, self.num_anchors, 4, height, width
            )
            regression = regression.permute(0, 3, 4, 1, 2).reshape(
                batch, -1, 4
            )
            outputs.append(regression)
        return torch.cat(outputs, dim=1)


def _new_quality_predictor(in_channels: int, num_anchors: int) -> nn.Conv2d:
    predictor = nn.Conv2d(
        in_channels, num_anchors, kernel_size=3, stride=1, padding=1
    )
    nn.init.normal_(predictor.weight, mean=0.0, std=0.01)
    nn.init.zeros_(predictor.bias)
    return predictor


def _flatten_level(output: Tensor, channels_per_anchor: int) -> Tensor:
    batch, _, height, width = output.shape
    output = output.view(
        batch, -1, channels_per_anchor, height, width
    )
    return output.permute(0, 3, 4, 1, 2).reshape(
        batch, -1, channels_per_anchor
    )


class FCOSIoUHead(nn.Module):
    """FCOS head with a three-class predictor and an IoU quality branch.

    The regression tower and bbox predictor are copied from ``base_head`` in
    both modes.  In ``COCO_TOWER`` the classification convolution tower is
    copied too; ``RANDOM_HEAD`` obtains a freshly initialized tower from a new
    Torchvision classification head.  Neither mode retains the COCO
    classification predictor or centerness predictor.
    """

    def __init__(
        self,
        base_head: FCOSHead,
        num_classes: int,
        classification_init_mode: ClassificationInitMode,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if not isinstance(base_head, FCOSHead):
            raise TypeError("base_head must be a torchvision FCOSHead")
        mode = ClassificationInitMode(classification_init_mode)

        base_classification = base_head.classification_head
        base_regression = base_head.regression_head
        first_conv = next(
            (module for module in base_classification.conv if isinstance(module, nn.Conv2d)),
            None,
        )
        if first_conv is None:
            raise ValueError("FCOS classification head has no convolution")
        in_channels = first_conv.in_channels
        num_anchors = base_classification.num_anchors
        num_convs = sum(
            isinstance(module, nn.Conv2d)
            for module in base_classification.conv
        )

        if mode is ClassificationInitMode.COCO_TOWER:
            classification_head = copy.deepcopy(base_classification)
            classification_head.num_classes = num_classes
            classification_head.cls_logits = nn.Conv2d(
                in_channels,
                num_anchors * num_classes,
                kernel_size=3,
                stride=1,
                padding=1,
            )
            nn.init.normal_(classification_head.cls_logits.weight, std=0.01)
            prior_probability = 0.01
            nn.init.constant_(
                classification_head.cls_logits.bias,
                -torch.log(
                    torch.tensor((1.0 - prior_probability) / prior_probability)
                ).item(),
            )
        else:
            classification_head = FCOSClassificationHead(
                in_channels=in_channels,
                num_anchors=num_anchors,
                num_classes=num_classes,
                num_convs=num_convs,
            )

        self.classification_head = classification_head
        self.regression_head = _RegressionHeadWithoutCenterness(
            conv=copy.deepcopy(base_regression.conv),
            bbox_reg=copy.deepcopy(base_regression.bbox_reg),
            num_anchors=num_anchors,
        )
        self.quality_predictor = _new_quality_predictor(
            in_channels, num_anchors
        )
        self.classification_init_mode = mode
        self.num_classes = num_classes
        self.num_anchors = num_anchors

    def forward(self, features: Sequence[Tensor]) -> dict[str, Tensor]:
        if not features:
            raise ValueError("FCOSIoUHead requires at least one feature level")
        cls_outputs = []
        quality_outputs = []
        for feature in features:
            cls_feature = self.classification_head.conv(feature)
            cls_outputs.append(
                _flatten_level(
                    self.classification_head.cls_logits(cls_feature),
                    self.num_classes,
                )
            )
            quality_outputs.append(
                _flatten_level(
                    self.quality_predictor(cls_feature),
                    1,
                )
            )

        return {
            "cls_logits": torch.cat(cls_outputs, dim=1),
            "bbox_regression": self.regression_head(features),
            "quality_logits": torch.cat(quality_outputs, dim=1),
        }


@dataclass(frozen=True)
class FCOSAdapterContext:
    transformed_images: Any
    transformed_targets: Optional[Tuple[Mapping[str, Any], ...]]
    original_image_sizes: Tuple[Tuple[int, int], ...]
    anchors_per_image: Tuple[Tensor, ...]
    anchors_per_level: Tuple[Tuple[Tensor, ...], ...]
    num_anchors_per_level: Tuple[int, ...]
    raw_head_outputs: Mapping[str, Tensor]
    sample_ids: Optional[Tuple[str, ...]] = None
    class_names: Tuple[str, ...] = FCOSModelConfig.class_names
    features: Tuple[Tensor, ...] = ()

    @property
    def transformed_image_sizes(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(tuple(size) for size in self.transformed_images.image_sizes)


def _aligned_box_iou(pred_boxes: Tensor, target_boxes: Tensor, eps: float = 1e-7) -> Tensor:
    if pred_boxes.shape != target_boxes.shape or pred_boxes.shape[-1] != 4:
        raise ValueError("aligned boxes must both have shape [N, 4]")
    top_left = torch.maximum(pred_boxes[:, :2], target_boxes[:, :2])
    bottom_right = torch.minimum(pred_boxes[:, 2:], target_boxes[:, 2:])
    intersection = (bottom_right - top_left).clamp_min(0)
    intersection_area = intersection[:, 0] * intersection[:, 1]
    pred_wh = (pred_boxes[:, 2:] - pred_boxes[:, :2]).clamp_min(0)
    target_wh = (target_boxes[:, 2:] - target_boxes[:, :2]).clamp_min(0)
    union = (
        pred_wh[:, 0] * pred_wh[:, 1]
        + target_wh[:, 0] * target_wh[:, 1]
        - intersection_area
    )
    return intersection_area / union.clamp_min(eps)


class TorchvisionFCOSAdapter(DetectorAdapter):
    """Run Torchvision FCOS once and expose normalized detection tensors."""

    def __init__(
        self,
        detector: nn.Module,
        class_names: Sequence[str] = FCOSModelConfig.class_names,
    ) -> None:
        super().__init__()
        names = tuple(class_names)
        self.detector = detector
        self.class_names = names
        self.num_classes = len(names)

    def select_training_resize_short_edge(self) -> int:
        """Choose once so student and EMA teachers use identical anchors."""

        return int(
            self.detector.transform.torch_choice(
                self.detector.transform.min_size
            )
        )

    @contextmanager
    def resize_short_edge(self, short_edge: Optional[int]):
        """Force one shared short edge while preserving the configured schedule."""

        if short_edge is None:
            yield
            return
        previous = self.detector.transform.min_size
        self.detector.transform.min_size = (int(short_edge),)
        try:
            yield
        finally:
            self.detector.transform.min_size = previous

    def forward(
        self,
        images: Sequence[Tensor] | Tensor,
        targets: Optional[Targets] = None,
        sample_ids: Optional[Tuple[str, ...]] = None,
    ) -> AdapterOutput:
        image_list = images
        target_list = None if targets is None else list(targets)
        resolved_ids = sample_ids

        original_sizes = tuple(
            (int(image.shape[-2]), int(image.shape[-1])) for image in image_list
        )
        transformed_images, transformed_targets = self.detector.transform(
            list(image_list), target_list
        )
        features = self.detector.backbone(transformed_images.tensors)
        if isinstance(features, Tensor):
            features = OrderedDict([("0", features)])
        feature_list = tuple(features.values())
        head_outputs = self.detector.head(feature_list)
        anchors_list = tuple(
            self.detector.anchor_generator(transformed_images, list(feature_list))
        )
        anchors_per_location = tuple(
            self.detector.anchor_generator.num_anchors_per_location()
        )
        num_anchors_per_level = tuple(
            int(feature.shape[-2] * feature.shape[-1] * anchors_per_location[level])
            for level, feature in enumerate(feature_list)
        )
        cls_logits = head_outputs["cls_logits"]
        bbox_regression = head_outputs["bbox_regression"]
        quality_logits = head_outputs["quality_logits"]
        predictions = []
        anchors_per_level = []
        for image_index, anchors in enumerate(anchors_list):
            levels = tuple(anchors.split(num_anchors_per_level, dim=0))
            anchors_per_level.append(levels)
            decoded_boxes = self.detector.box_coder.decode(
                bbox_regression[image_index], anchors
            )
            predictions.append(
                Predictions(
                    class_logits=cls_logits[image_index],
                    boxes=decoded_boxes,
                    quality_logits=quality_logits[image_index].squeeze(-1),
                )
            )

        context = FCOSAdapterContext(
            transformed_images=transformed_images,
            transformed_targets=(
                None
                if transformed_targets is None
                else tuple(transformed_targets)
            ),
            original_image_sizes=original_sizes,
            anchors_per_image=anchors_list,
            anchors_per_level=tuple(anchors_per_level),
            num_anchors_per_level=num_anchors_per_level,
            raw_head_outputs=head_outputs,
            sample_ids=resolved_ids,
            class_names=self.class_names,
            features=feature_list[:3],
        )
        return AdapterOutput(
            tuple(predictions), context=context, sample_ids=resolved_ids
        )

    def prepare_color_consistency(self, student, teacher, *, levels):
        """Expose corresponding P3-P5 features and GT without computing loss."""
        s_context, t_context = student.context, teacher.context
        if not isinstance(s_context, FCOSAdapterContext) or not isinstance(t_context, FCOSAdapterContext):
            raise ValueError("color consistency requires FCOS contexts")
        if student.sample_ids is None or teacher.sample_ids is None or student.sample_ids != teacher.sample_ids:
            raise ValueError("color consistency requires corresponding sample IDs")
        if (
            s_context.original_image_sizes != t_context.original_image_sizes
            or s_context.transformed_image_sizes != t_context.transformed_image_sizes
            or s_context.transformed_images.tensors.shape != t_context.transformed_images.tensors.shape
        ):
            raise ValueError("color consistency requires the same image sizes and resize")
        if s_context.transformed_targets is None:
            raise ValueError("color consistency requires source GT")
        indices = {"p3": 0, "p4": 1, "p5": 2}
        if not levels or any(level not in indices for level in levels):
            raise ValueError("color consistency supports P3-P5")
        if any(indices[level] >= len(context.features) for context in (s_context, t_context) for level in levels):
            raise ValueError("missing FPN features for color consistency")
        return ObjectFeaturePair(
            tuple(s_context.features[indices[level]] for level in levels),
            tuple(t_context.features[indices[level]].detach() for level in levels),
            s_context.transformed_targets,
            tuple(1.0 / (8 * 2 ** indices[level]) for level in levels),
            tuple(levels),
        )

    def prepare_masked_feature_reconstruction(
        self,
        student: AdapterOutput,
        teachers: Sequence[AdapterOutput],
        teacher_weights: Sequence[float],
        mic_mask: Tensor,
        *,
        levels: Sequence[str],
        mask_threshold: float,
    ) -> MaskedFeaturePair:
        """Align MIC pixel masks with FCOS P3-P5 features (padding regions stay unmasked)."""
        import math

        s_context = student.context
        if not isinstance(s_context, FCOSAdapterContext):
            raise ValueError("masked feature reconstruction requires FCOS student context")
        if not teachers or len(teachers) != len(teacher_weights):
            raise ValueError("masked feature reconstruction requires >=1 teacher matching teacher_weights")
        weights = tuple(float(w) for w in teacher_weights)
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("teacher_weights must be finite, non-negative with positive sum")
        weight_sum = sum(weights)
        norm_weights = tuple(w / weight_sum for w in weights)

        if student.sample_ids is None:
            raise ValueError("masked feature reconstruction requires sample IDs")
        t_contexts = []
        for teacher in teachers:
            t_context = teacher.context
            if not isinstance(t_context, FCOSAdapterContext):
                raise ValueError("masked feature reconstruction requires FCOS teacher contexts")
            if teacher.sample_ids is None or teacher.sample_ids != student.sample_ids:
                raise ValueError("masked feature reconstruction requires corresponding sample IDs")
            if (
                s_context.original_image_sizes != t_context.original_image_sizes
                or s_context.transformed_image_sizes != t_context.transformed_image_sizes
                or s_context.transformed_images.tensors.shape != t_context.transformed_images.tensors.shape
            ):
                raise ValueError("masked feature reconstruction requires matching image sizes and resize")
            t_contexts.append(t_context)

        indices = {"p3": 0, "p4": 1, "p5": 2}
        levels_t = tuple(levels)
        if not levels_t or len(set(levels_t)) != len(levels_t) or any(level not in indices for level in levels_t):
            raise ValueError("masked feature reconstruction supports unique P3-P5 levels")
        if any(
            indices[level] >= len(context.features)
            for context in (s_context, *t_contexts)
            for level in levels_t
        ):
            raise ValueError("missing FPN features for masked feature reconstruction")
        if not math.isfinite(mask_threshold) or not 0.0 < mask_threshold <= 1.0:
            raise ValueError("mask_threshold must be finite and in (0, 1]")

        if mic_mask.ndim == 3:
            mask_4d = mic_mask.unsqueeze(1)
        elif mic_mask.ndim == 4 and mic_mask.shape[1] == 1:
            mask_4d = mic_mask
        else:
            raise ValueError("mic_mask must have shape [B, 1, H, W] or [B, H, W]")

        batch_size, _, pad_h, pad_w = s_context.transformed_images.tensors.shape
        if mask_4d.shape[0] != batch_size:
            raise ValueError("mic_mask batch size must match student batch size")
        device = s_context.features[indices[levels_t[0]]].device
        mask_4d = mask_4d.detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        aligned_mask = torch.zeros((batch_size, 1, pad_h, pad_w), device=device, dtype=torch.float32)
        valid_region = torch.zeros((batch_size, 1, pad_h, pad_w), device=device, dtype=torch.float32)
        for img_idx, (orig_size, resized_size) in enumerate(
            zip(s_context.original_image_sizes, s_context.transformed_image_sizes)
        ):
            orig_h, orig_w = orig_size
            resized_h, resized_w = resized_size
            if mask_4d.shape[-2] < orig_h or mask_4d.shape[-1] < orig_w:
                raise ValueError("mic_mask spatial dimensions must cover original image size")
            cropped = mask_4d[img_idx : img_idx + 1, :, :orig_h, :orig_w]
            resized = F.interpolate(cropped, size=(resized_h, resized_w), mode="nearest")
            aligned_mask[img_idx : img_idx + 1, :, :resized_h, :resized_w] = resized
            valid_region[img_idx : img_idx + 1, :, :resized_h, :resized_w] = 1.0

        student_feats = tuple(s_context.features[indices[level]] for level in levels_t)
        teacher_feats = tuple(
            tuple(t_context.features[indices[level]].detach() for level in levels_t)
            for t_context in t_contexts
        )
        level_masks = tuple(
            (
                F.adaptive_avg_pool2d(aligned_mask, feat.shape[-2:]).squeeze(1)
                >= float(mask_threshold)
            )
            for feat in student_feats
        )
        # Extract per-level teacher foreground HM confidence maps (0 extra forward passes)
        # and dilate 3x3 to cover object boundaries around FCOS center-sampled hotspots.
        with torch.no_grad():
            teacher_head_splits = []
            for t_context in t_contexts:
                cls_splits = t_context.raw_head_outputs["cls_logits"].detach().split(
                    t_context.num_anchors_per_level, dim=1
                )
                qual_splits = t_context.raw_head_outputs["quality_logits"].detach().split(
                    t_context.num_anchors_per_level, dim=1
                )
                teacher_head_splits.append((cls_splits, qual_splits))

            fg_scores_list = []
            for level_idx, level in enumerate(levels_t):
                feat_idx = indices[level]
                h, w_sp = student_feats[level_idx].shape[-2:]
                valid_lvl = (
                    F.adaptive_avg_pool2d(valid_region, (h, w_sp)).squeeze(1) > 0.0
                ).to(dtype=torch.float32)
                blended_hm = None
                for (cls_splits, qual_splits), weight in zip(teacher_head_splits, norm_weights):
                    if weight == 0.0:
                        continue
                    cls_lvl = cls_splits[feat_idx]
                    qual_lvl = qual_splits[feat_idx]
                    if cls_lvl.shape[1] % (h * w_sp) != 0:
                        raise ValueError("teacher head logits do not align with FPN spatial shape")
                    num_a = cls_lvl.shape[1] // (h * w_sp)
                    cls_prob = cls_lvl.reshape(batch_size, h, w_sp, num_a, -1).sigmoid().amax(dim=-1)
                    qual_prob = qual_lvl.reshape(batch_size, h, w_sp, num_a).sigmoid()
                    hm_map = torch.sqrt((cls_prob * qual_prob).clamp_min(0.0)).amax(dim=-1)
                    hm_map = hm_map.to(device=device, dtype=torch.float32)
                    blended_hm = weight * hm_map if blended_hm is None else blended_hm + weight * hm_map
                blended_hm = blended_hm * valid_lvl
                fg_dilated = F.max_pool2d(
                    blended_hm.unsqueeze(1), kernel_size=3, stride=1, padding=1
                ).squeeze(1)
                fg_scores_list.append(fg_dilated)

        return MaskedFeaturePair(
            student=student_feats,
            teachers=teacher_feats,
            teacher_weights=norm_weights,
            masks=level_masks,
            levels=levels_t,
            fg_scores=tuple(fg_scores_list),
        )

    def _match_anchors_to_targets(
        self,
        anchors: Tensor,
        target: Mapping[str, Any],
        num_anchors_per_level: Sequence[int],
    ) -> Tensor:
        """Assign FCOS locations with configured center sampling."""

        gt_boxes = target["boxes"].to(device=anchors.device, dtype=anchors.dtype)
        if gt_boxes.numel() == 0:
            return torch.full(
                (anchors.shape[0],),
                -1,
                dtype=torch.int64,
                device=anchors.device,
            )

        gt_centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
        anchor_centers = (anchors[:, :2] + anchors[:, 2:]) / 2
        anchor_sizes = anchors[:, 2] - anchors[:, 0]
        radius = float(self.detector.center_sampling_radius)

        x, y = anchor_centers.unsqueeze(dim=2).unbind(dim=1)
        x0, y0, x1, y1 = gt_boxes.unsqueeze(dim=0).unbind(dim=2)
        pairwise_dist = torch.stack(
            [x - x0, y - y0, x1 - x, y1 - y], dim=2
        )
        inside_match = pairwise_dist.min(dim=2).values > 0

        lower_bound = anchor_sizes * 4
        lower_bound = lower_bound.clone()
        lower_bound[: num_anchors_per_level[0]] = 0
        upper_bound = anchor_sizes * 8
        upper_bound = upper_bound.clone()
        upper_bound[-num_anchors_per_level[-1] :] = float("inf")
        max_regression = pairwise_dist.max(dim=2).values
        level_match = (
            (max_regression >= lower_bound[:, None])
            & (max_regression <= upper_bound[:, None])
        )

        candidate = inside_match & level_match
        if radius > 0:
            center_match = (
                anchor_centers[:, None, :] - gt_centers[None, :, :]
            ).abs().amax(dim=2) < radius * anchor_sizes[:, None]
            candidate &= center_match
        gt_areas = (
            (gt_boxes[:, 2] - gt_boxes[:, 0])
            * (gt_boxes[:, 3] - gt_boxes[:, 1])
        )
        scores = candidate.to(torch.float32) * (1e8 - gt_areas[None, :])
        max_values, matched = scores.max(dim=1)
        matched[max_values < 1e-5] = -1
        return matched.to(torch.int64)

    @torch.no_grad()
    def assign_diagnostic_targets(self, output: AdapterOutput, targets):
        """Align audit-only GT to existing FCOS geometry without another forward."""
        context = output.context
        if not isinstance(context, FCOSAdapterContext):
            raise ValueError("FCOS diagnostics require FCOS context")
        if len(targets) != len(output.predictions):
            raise ValueError("diagnostic targets must align with output images")
        assigned = []
        # Use sizes from this teacher forward, not a new transform that could
        # choose a different resize. Never modify its context or training GT.
        for target, prediction, anchors, original_size, resized_size in zip(
            targets, output.predictions, context.anchors_per_image,
            context.original_image_sizes, context.transformed_image_sizes,
        ):
            if target is None:
                assigned.append(None)
                continue
            boxes = resize_boxes(target["boxes"].to(prediction.boxes), original_size, resized_size)
            labels = target["labels"].to(device=boxes.device, dtype=torch.long)
            if labels.shape != (len(boxes),) or bool(((labels < 0) | (labels >= self.num_classes)).any()):
                raise ValueError("diagnostic labels must match FCOS classes and boxes")
            aligned = {"boxes": boxes, "labels": labels}
            # Share the detector's existing location/scale/center assignment.
            # Matching GT for observation never changes the criterion's KD mask.
            aligned["matched_idxs"] = self._match_anchors_to_targets(
                anchors, aligned, context.num_anchors_per_level
            )
            assigned.append(aligned)
        return tuple(assigned)

    def prepare_supervised(
        self, output: AdapterOutput, targets: Targets
    ) -> SupervisedBatch:
        if not isinstance(output.context, FCOSAdapterContext):
            raise ValueError("FCOS supervised preparation requires FCOS context")
        context = output.context
        if context.transformed_targets is None:
            raise ValueError(
                "raw output was created without targets; run raw(images, targets)"
            )

        prepared_targets = []
        for prediction, transformed_target, anchors in zip(
            output.predictions,
            context.transformed_targets,
            context.anchors_per_image,
        ):
            matched = self._match_anchors_to_targets(
                anchors,
                transformed_target,
                context.num_anchors_per_level,
            )
            foreground = matched >= 0
            class_targets = torch.zeros(
                prediction.class_logits.shape,
                dtype=prediction.class_logits.dtype,
                device=prediction.class_logits.device,
            )
            box_targets = torch.zeros_like(prediction.boxes)
            quality_targets = torch.zeros_like(prediction.quality_logits)
            if foreground.any():
                matched_fg = matched[foreground]
                gt_boxes = transformed_target["boxes"].to(
                    device=prediction.boxes.device,
                    dtype=prediction.boxes.dtype,
                )
                gt_labels = transformed_target["labels"].to(
                    device=prediction.class_logits.device,
                    dtype=torch.long,
                )
                labels_fg = gt_labels[matched_fg]
                if (
                    labels_fg.numel()
                    and (
                        labels_fg.min() < 0
                        or labels_fg.max() >= self.num_classes
                    )
                ):
                    raise ValueError("FCOS target labels must be zero-based")
                matched_boxes = gt_boxes[matched_fg]
                box_targets[foreground] = matched_boxes.detach()
                with torch.no_grad():
                    iou = _aligned_box_iou(
                        prediction.boxes[foreground].detach(),
                        matched_boxes,
                    ).clamp(0.0, 1.0)
                quality_targets[foreground] = iou.detach()
                class_targets[foreground, labels_fg] = iou.detach().to(
                    class_targets.dtype
                )

            prepared_targets.append(
                {
                    "class_targets": class_targets.detach(),
                    "box_targets": box_targets.detach(),
                    "quality_targets": quality_targets.detach(),
                    "foreground": foreground.detach(),
                    "matched_idxs": matched.detach(),
                }
            )
        return SupervisedBatch(
            predictions=output.predictions,
            targets=tuple(prepared_targets),
            native_losses={},
        )

    def prepare_distillation(
        self, student: AdapterOutput, teacher: AdapterOutput
    ) -> DistillationPair:
        if not isinstance(student.context, FCOSAdapterContext) or not isinstance(
            teacher.context, FCOSAdapterContext
        ):
            raise ValueError("FCOS distillation requires FCOS adapter contexts")
        s_context = student.context
        t_context = teacher.context
        if s_context.sample_ids is None or t_context.sample_ids is None:
            raise ValueError("sample_ids are required for position-wise FCOS KD")
        if s_context.sample_ids != t_context.sample_ids:
            raise ValueError("student and teacher sample IDs do not correspond")
        if s_context.transformed_image_sizes != t_context.transformed_image_sizes:
            raise ValueError("student and teacher transformed image sizes differ")
        if s_context.num_anchors_per_level != t_context.num_anchors_per_level:
            raise ValueError("student and teacher FPN anchor counts differ")
        if s_context.class_names != t_context.class_names:
            raise ValueError("student and teacher class order differs")
        if len(s_context.anchors_per_image) != len(t_context.anchors_per_image):
            raise ValueError("student and teacher image counts differ")
        for s_anchors, t_anchors in zip(
            s_context.anchors_per_image, t_context.anchors_per_image
        ):
            if s_anchors.shape != t_anchors.shape or not torch.equal(
                s_anchors, t_anchors
            ):
                raise ValueError("student and teacher anchor geometry differs")
        return DistillationPair(
            tuple(student.predictions), tuple(teacher.predictions)
        )

    def postprocess(
        self, output: AdapterOutput
    ) -> Sequence[Mapping[str, Tensor]]:
        if not isinstance(output.context, FCOSAdapterContext):
            raise ValueError("FCOS postprocessing requires FCOS context")
        context = output.context
        per_level_outputs = {
            key: list(value.split(context.num_anchors_per_level, dim=1))
            for key, value in context.raw_head_outputs.items()
        }
        native_outputs = self.detector.postprocess_detections(
            {
                "cls_logits": per_level_outputs["cls_logits"],
                "bbox_regression": per_level_outputs["bbox_regression"],
                # Torchvision's native postprocessor uses this third tensor in
                # sqrt(sigmoid(class) * sigmoid(quality)).
                "bbox_ctrness": per_level_outputs["quality_logits"],
            },
            [list(levels) for levels in context.anchors_per_level],
            list(context.transformed_images.image_sizes),
        )
        return self.detector.transform.postprocess(
            native_outputs,
            list(context.transformed_images.image_sizes),
            list(context.original_image_sizes),
        )


__all__ = [
    "ClassificationInitMode",
    "FCOSAdapterContext",
    "FCOSIoUHead",
    "TorchvisionFCOSAdapter",
]
