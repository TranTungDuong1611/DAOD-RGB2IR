"""Detector-neutral optimizer and iteration-based LR scheduler builders."""

import math

import torch
from torch import nn

from config import TrainingConfig


class WarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    """Linear warmup, optional flat plateau, then cosine decay to min_lr_ratio."""

    def __init__(
        self,
        optimizer,
        *,
        total_iters: int,
        warmup_iters: int,
        warmup_factor: float,
        decay_start_iter: int,
        min_lr_ratio: float,
        last_epoch: int = -1,
    ) -> None:
        if total_iters <= 0:
            raise ValueError("total_iters must be positive")
        if warmup_iters < 0:
            raise ValueError("warmup_iters must be non-negative")
        if not math.isfinite(warmup_factor) or not 0.0 < warmup_factor <= 1.0:
            raise ValueError("warmup_factor must be in (0, 1]")
        if not math.isfinite(min_lr_ratio) or not 0.0 < min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in (0, 1]")
        self.total_iters = int(total_iters)
        self.warmup_iters = int(warmup_iters)
        self.warmup_factor = float(warmup_factor)
        # Never decay while warmup is still ramping up.
        self.decay_start_iter = max(self.warmup_iters, int(decay_start_iter))
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        iteration = self.last_epoch
        if self.warmup_iters > 0 and iteration < self.warmup_iters:
            alpha = iteration / self.warmup_iters
            factor = self.warmup_factor * (1.0 - alpha) + alpha
        elif iteration <= self.decay_start_iter or self.decay_start_iter >= self.total_iters:
            factor = 1.0
        else:
            progress = min(
                1.0,
                (iteration - self.decay_start_iter) / (self.total_iters - self.decay_start_iter),
            )
            factor = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        return [base_lr * factor for base_lr in self.base_lrs]


def _is_backbone_body_param(name: str) -> bool:
    parts = name.split(".")
    return any(
        parts[idx] == "backbone" and parts[idx + 1] == "body"
        for idx in range(len(parts) - 1)
    )


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.SGD:
    """Build D3T-style SGD over every trainable student parameter exactly once."""

    settings = config.optimizer
    if settings.backbone_lr_mult == 1.0:
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("student model has no trainable parameters")
        return torch.optim.SGD(
            parameters,
            lr=settings.base_lr,
            momentum=settings.momentum,
            weight_decay=settings.weight_decay,
        )

    other_params = []
    backbone_body_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if _is_backbone_body_param(name):
            backbone_body_params.append(parameter)
        else:
            other_params.append(parameter)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": settings.base_lr})
    if backbone_body_params:
        param_groups.append(
            {
                "params": backbone_body_params,
                "lr": settings.base_lr * settings.backbone_lr_mult,
            }
        )
    if not param_groups:
        raise ValueError("student model has no trainable parameters")
    return torch.optim.SGD(
        param_groups,
        lr=settings.base_lr,
        momentum=settings.momentum,
        weight_decay=settings.weight_decay,
    )


def build_rgb_teacher_optimizer(
    rgb_teacher: nn.Module, config: TrainingConfig
) -> torch.optim.SGD:
    """Build a dedicated SGD optimizer for the decoupled supervised RGB teacher."""

    optimizer = build_optimizer(rgb_teacher, config)
    lr_mult = float(config.gan_bridge.rgb_teacher_lr_mult)
    for group in optimizer.param_groups:
        group["lr"] = float(group["lr"]) * lr_mult
    return optimizer


def sync_rgb_teacher_lr(
    rgb_teacher_optimizer: torch.optim.Optimizer,
    student_optimizer: torch.optim.Optimizer,
    lr_mult: float,
) -> float:
    """Mirror the student's current iteration LR schedule onto rgb_teacher."""

    student_lrs = [float(group["lr"]) for group in student_optimizer.param_groups]
    for index, group in enumerate(rgb_teacher_optimizer.param_groups):
        source_lr = student_lrs[min(index, len(student_lrs) - 1)]
        group["lr"] = source_lr * float(lr_mult)
    return float(rgb_teacher_optimizer.param_groups[0]["lr"])


def build_lr_scheduler(optimizer, config: TrainingConfig) -> WarmupCosineLR:
    """Build the warmup + flat-then-cosine schedule."""

    settings = config.optimizer
    decay_start_iter = round(config.total_iters * settings.cosine_decay_start_fraction)
    return WarmupCosineLR(
        optimizer,
        total_iters=config.total_iters,
        warmup_iters=settings.warmup_iters,
        warmup_factor=settings.warmup_factor,
        decay_start_iter=decay_start_iter,
        min_lr_ratio=settings.min_lr_ratio,
    )


__all__ = [
    "WarmupCosineLR",
    "build_lr_scheduler",
    "build_optimizer",
    "build_rgb_teacher_optimizer",
    "sync_rgb_teacher_lr",
]
