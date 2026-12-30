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


def build_optimizer(
    model: nn.Module,
    config: TrainingConfig,
    *,
    extra_modules=(),
) -> torch.optim.SGD:
    """Build D3T-style SGD over every trainable student (and optional auxiliary) parameter once."""

    settings = config.optimizer
    extra_params = [
        parameter
        for module in extra_modules
        if module is not None
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    if settings.backbone_lr_mult == 1.0:
        parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ] + extra_params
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
    other_params.extend(extra_params)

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


__all__ = ["WarmupCosineLR", "build_lr_scheduler", "build_optimizer"]
