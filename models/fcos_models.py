"""Build FCOS models and manage their teacher forward and EMA operations."""

import copy
from typing import Callable, Optional, Tuple

import torch
from torch import nn
from torchvision.models import (
    ResNet50_Weights,
    VGG16_BN_Weights,
    VGG16_Weights,
    vgg16,
    vgg16_bn,
)
from torchvision.models.detection import (
    FCOS,
    FCOS_ResNet50_FPN_Weights,
    fcos_resnet50_fpn,
)
from torchvision.models.detection.backbone_utils import (
    BackboneWithFPN,
    _validate_trainable_layers,
)
from torchvision.ops import misc as misc_nn_ops
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from config import EMAConfig, FCOSModelConfig, TrainingConfig
from loss.detection_criterion import DetectionLossCriterion
from .detector_wrapper import DetectorWrapper
from .fcos_adapter import (
    ClassificationInitMode,
    FCOSIoUHead,
    TorchvisionFCOSAdapter,
)


_VGG16_STAGE_STARTS = (0, 5, 10, 17, 24)
_VGG16_BN_STAGE_STARTS = (0, 7, 14, 24, 34)


def _resolve_fcos_weights(value):
    if value is None:
        return None
    if isinstance(value, FCOS_ResNet50_FPN_Weights):
        return value
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in {"DEFAULT", "COCO_V1", "FCOS_RESNET50_FPN_COCO_V1"}:
            return FCOS_ResNet50_FPN_Weights.DEFAULT
        if normalized in {"NONE", ""}:
            return None
    raise ValueError(
        "weights must be None, 'DEFAULT', or a supported FCOS weight identifier"
    )


def _resolve_vgg16_weights(value):
    if value is None:
        return None
    if isinstance(value, VGG16_Weights):
        return value
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in {"DEFAULT", "IMAGENET1K_V1"}:
            return VGG16_Weights.IMAGENET1K_V1
        if normalized in {"NONE", ""}:
            return None
    raise ValueError(
        "VGG16 weights must be None, 'DEFAULT', 'IMAGENET1K_V1', or VGG16_Weights"
    )


def _resolve_vgg16_bn_weights(value):
    if value is None:
        return None
    if isinstance(value, VGG16_BN_Weights):
        return value
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in {"DEFAULT", "IMAGENET1K_V1"}:
            return VGG16_BN_Weights.IMAGENET1K_V1
        if normalized in {"NONE", ""}:
            return None
    raise ValueError(
        "VGG16-BN weights must be None, 'DEFAULT', 'IMAGENET1K_V1', or VGG16_BN_Weights"
    )


def _replace_bn_with_frozen_bn(features: nn.Sequential) -> None:
    """Convert pretrained BatchNorm2d layers to FrozenBatchNorm2d (matching ResNet50 FCOS)."""
    for index, layer in enumerate(features):
        if isinstance(layer, nn.BatchNorm2d):
            frozen = misc_nn_ops.FrozenBatchNorm2d(layer.num_features, eps=layer.eps)
            with torch.no_grad():
                if layer.weight is not None:
                    frozen.weight.copy_(layer.weight)
                if layer.bias is not None:
                    frozen.bias.copy_(layer.bias)
                if layer.running_mean is not None:
                    frozen.running_mean.copy_(layer.running_mean)
                if layer.running_var is not None:
                    frozen.running_var.copy_(layer.running_var)
            features[index] = frozen


def fcos_vgg16_fpn(
    *,
    weights=None,
    weights_backbone=None,
    num_classes: int = 91,
    trainable_backbone_layers: Optional[int] = None,
    **kwargs,
) -> FCOS:
    """Build Torchvision FCOS with an ImageNet-pretrained VGG16-FPN (P3-P7) backbone."""
    if weights is not None:
        raise ValueError("fcos_vgg16_fpn has no COCO detector weights; use weights_backbone")
    weights_backbone = VGG16_Weights.verify(weights_backbone)
    is_trained = weights_backbone is not None
    trainable_backbone_layers = _validate_trainable_layers(
        is_trained, trainable_backbone_layers, 5, 3
    )

    features = vgg16(weights=weights_backbone).features
    freeze_before = (
        len(features)
        if trainable_backbone_layers == 0
        else _VGG16_STAGE_STARTS[5 - trainable_backbone_layers]
    )
    for layer in features[:freeze_before]:
        for parameter in layer.parameters():
            parameter.requires_grad_(False)

    backbone = BackboneWithFPN(
        features,
        return_layers={"22": "0", "29": "1", "30": "2"},
        in_channels_list=[512, 512, 512],
        out_channels=256,
        extra_blocks=LastLevelP6P7(256, 256),
    )
    return FCOS(backbone, num_classes=num_classes, **kwargs)


def fcos_vgg16_bn_fpn(
    *,
    weights=None,
    weights_backbone=None,
    num_classes: int = 91,
    trainable_backbone_layers: Optional[int] = None,
    **kwargs,
) -> FCOS:
    """Build Torchvision FCOS with an ImageNet-pretrained VGG16-BN-FPN (P3-P7) backbone."""
    if weights is not None:
        raise ValueError("fcos_vgg16_bn_fpn has no COCO detector weights; use weights_backbone")
    weights_backbone = VGG16_BN_Weights.verify(weights_backbone)
    is_trained = weights_backbone is not None
    trainable_backbone_layers = _validate_trainable_layers(
        is_trained, trainable_backbone_layers, 5, 3
    )

    features = vgg16_bn(weights=weights_backbone).features
    if is_trained:
        _replace_bn_with_frozen_bn(features)
    freeze_before = (
        len(features)
        if trainable_backbone_layers == 0
        else _VGG16_BN_STAGE_STARTS[5 - trainable_backbone_layers]
    )
    for layer in features[:freeze_before]:
        for parameter in layer.parameters():
            parameter.requires_grad_(False)

    backbone = BackboneWithFPN(
        features,
        return_layers={"32": "0", "42": "1", "43": "2"},
        in_channels_list=[512, 512, 512],
        out_channels=256,
        extra_blocks=LastLevelP6P7(256, 256),
    )
    return FCOS(backbone, num_classes=num_classes, **kwargs)


def _make_base_detector(
    config: TrainingConfig,
    detector_builder: Optional[Callable[..., nn.Module]] = None,
) -> nn.Module:
    model_config: FCOSModelConfig = config.model
    if model_config.backbone == "vgg16":
        builder = detector_builder or fcos_vgg16_fpn
        weights = None
        weights_backbone = _resolve_vgg16_weights(
            model_config.weights
            if model_config.weights is not None
            else ("DEFAULT" if model_config.pretrained_backbone else None)
        )
        base_num_classes = 91
    elif model_config.backbone == "vgg16_bn":
        builder = detector_builder or fcos_vgg16_bn_fpn
        weights = None
        weights_backbone = _resolve_vgg16_bn_weights(
            model_config.weights
            if model_config.weights is not None
            else ("DEFAULT" if model_config.pretrained_backbone else None)
        )
        base_num_classes = 91
    else:
        builder = detector_builder or fcos_resnet50_fpn
        weights = _resolve_fcos_weights(model_config.weights)
        if weights is not None:
            weights_backbone = None
            base_num_classes = len(weights.meta.get("categories", ())) or 91
        else:
            weights_backbone = (
                ResNet50_Weights.DEFAULT if model_config.pretrained_backbone else None
            )
            base_num_classes = 91
    return builder(
        weights=weights,
        weights_backbone=weights_backbone,
        num_classes=base_num_classes,
        trainable_backbone_layers=model_config.trainable_backbone_layers,
        min_size=model_config.min_sizes,
        max_size=model_config.max_size,
        center_sampling_radius=model_config.center_sampling_radius,
        score_thresh=model_config.score_thresh,
        nms_thresh=model_config.nms_thresh,
        topk_candidates=model_config.topk_candidates,
        detections_per_img=model_config.detections_per_img,
    )


def build_fcos_model(
    config: TrainingConfig,
    *,
    base_detector: Optional[nn.Module] = None,
    detector_builder: Optional[Callable[..., nn.Module]] = None,
) -> DetectorWrapper:
    """Build one student wrapper from the effective FCOS configuration."""

    if base_detector is None:
        base_detector = _make_base_detector(config, detector_builder)
    base_detector.head = FCOSIoUHead(
        base_detector.head,
        num_classes=config.model.num_classes,
        classification_init_mode=config.model.classification_init_mode,
        bbox_reg_mode=config.model.bbox_reg_mode,
    )
    # Apply the effective settings to freshly built or supplied FCOS detectors.
    base_detector.transform.min_size = config.model.min_sizes
    base_detector.transform.max_size = config.model.max_size
    for name in (
        "center_sampling_radius",
        "score_thresh",
        "nms_thresh",
        "topk_candidates",
        "detections_per_img",
    ):
        setattr(base_detector, name, getattr(config.model, name))

    adapter = TorchvisionFCOSAdapter(
        base_detector,
        class_names=config.model.class_names,
    )
    criterion = DetectionLossCriterion(
        alpha=config.model.vfl_alpha,
        gamma=config.model.vfl_gamma,
        weight_type=config.model.vfl_weight_type,
        kd_gamma=config.distill.kd_gamma,
        sup_box_loss_type=config.loss.sup_box_loss_type,
    )
    wrapper = DetectorWrapper(adapter, criterion)
    wrapper.effective_config = config
    wrapper.classification_init_mode = config.model.classification_init_mode
    return wrapper


def build_fcos_trio(
    config: TrainingConfig,
    *,
    base_detector: Optional[nn.Module] = None,
    detector_builder: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[DetectorWrapper, Optional[DetectorWrapper], Optional[DetectorWrapper]]:
    """Build student plus independent RGB/IR teachers."""

    student = build_fcos_model(
        config,
        base_detector=base_detector,
        detector_builder=detector_builder,
    )
    rgb_teacher = (
        copy.deepcopy(student)
        if config.teacher_mode in {"rgb", "two_teacher"}
        else None
    )
    ir_teacher = (
        copy.deepcopy(student)
        if config.teacher_mode in {"ir", "two_teacher"}
        else None
    )
    for teacher in (rgb_teacher, ir_teacher):
        if teacher is None:
            continue
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False
    return student, rgb_teacher, ir_teacher


def initialize_teachers(student, teachers, *, names):
    """Hard-copy selected teachers when the caller reaches the EMA start step."""
    for name in names:
        teacher = teachers[name]
        if teacher is None:
            raise ValueError(f"EMA start requires the '{name}' teacher")
        copy_student_to_teacher(teacher, student)


def get_teacher(teachers, name):
    """Resolve a configured teacher and restore inference mode before use."""
    teacher = teachers.get(name)
    if teacher is None:
        raise ValueError(f"teacher '{name}' is not configured")
    teacher.eval()
    return teacher


def forward_teacher(teacher, images, *, sample_ids, resize_short_edge):
    """Reuse student-selected geometry and keep teacher forward outside autograd."""
    with torch.no_grad():
        kwargs = {"sample_ids": sample_ids}
        if resize_short_edge is not None:
            kwargs["resize_short_edge"] = resize_short_edge
        return teacher.raw(images, **kwargs)


def copy_student_to_teacher(teacher: nn.Module, student: nn.Module) -> None:
    """Hard-copy student parameters and buffers into a teacher."""
    with torch.no_grad():
        for t_p, s_p in zip(teacher.parameters(), student.parameters()):
            t_p.data.copy_(s_p.data)
        for t_b, s_b in zip(teacher.buffers(), student.buffers()):
            t_b.data.copy_(s_b.data)


def ema_update(
    teacher: nn.Module,
    student: nn.Module,
    alpha: float = EMAConfig.alpha,
    global_step: Optional[int] = None,
    *,
    update_step: Optional[int] = None,
) -> None:
    """Update teacher parameters and buffers with per-teacher warmup decay."""
    step = global_step if update_step is None else update_step
    if step is not None:
        warmup_alpha = (1.0 + step) / (10.0 + step)
        alpha = min(alpha, warmup_alpha)

    with torch.no_grad():
        t_params = dict(teacher.named_parameters())
        s_params = dict(student.named_parameters())
        for name, t_p in t_params.items():
            if name in s_params:
                t_p.data.mul_(alpha).add_(s_params[name].data, alpha=1.0 - alpha)

        t_bufs = dict(teacher.named_buffers())
        s_bufs = dict(student.named_buffers())
        for name, t_b in t_bufs.items():
            if name not in s_bufs:
                continue
            s_b = s_bufs[name]
            if t_b.is_floating_point():
                t_b.data.mul_(alpha).add_(s_b.data, alpha=1.0 - alpha)
            else:
                # Integral counters follow the student without interpolation.
                t_b.data.copy_(s_b.data)


__all__ = [
    "ClassificationInitMode",
    "fcos_vgg16_fpn",
    "fcos_vgg16_bn_fpn",
    "build_fcos_model",
    "build_fcos_trio",
    "initialize_teachers",
    "get_teacher",
    "forward_teacher",
    "copy_student_to_teacher",
    "ema_update",
]
