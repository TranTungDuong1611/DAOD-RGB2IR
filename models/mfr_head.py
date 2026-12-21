"""Asymmetric training-only predictor for Masked IR Feature Reconstruction (MFR)."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn


class MaskedFeatureReconstructor(nn.Module):
    """Dilated residual predictor reconstructing clean teacher FPN features at MIC-masked cells.

    - Shared across FPN levels (P3-P5) to preserve FCOS's shared feature space.
    - Stacks local (d=1) and dilated (d=2) depthwise 3x3 convolutions before the
      pointwise and final 3x3 projection (9x9 FPN receptive field) so masked cells
      can gather unmasked surrounding context without blurring backbone boundaries.
    - Final projection conv is zero-initialized so the predictor starts cleanly at the
      identity mapping when unlabeled real-IR steps begin in Stage 3 (zero shock to
      pre-converged FPN features).
    - Used ONLY on the student during training and omitted completely from teachers
      and inference checkpoints (zero deployment parameter/latency overhead).
    """

    def __init__(self, channels: int = 256, num_groups: int = 32) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
            raise ValueError("channels must be a positive integer")
        if isinstance(num_groups, bool) or not isinstance(num_groups, int) or num_groups <= 0:
            raise ValueError("num_groups must be a positive integer")
        groups = min(num_groups, channels)
        while channels % groups != 0:
            groups -= 1
        self.channels = channels
        self.num_groups = groups

        final_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(final_conv.weight)
        nn.init.zeros_(final_conv.bias)

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False
            ),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            final_conv,
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError(
                f"Expected 4D [B, {self.channels}, H, W] feature map, got {tuple(features.shape)}"
            )
        return features + self.block(features)


def infer_fpn_channels(student: nn.Module) -> Optional[int]:
    """Read FPN output channels from an FCOS wrapper, or None for stub adapters."""
    adapter = getattr(student, "adapter", None)
    detector = getattr(adapter, "detector", None)
    backbone = getattr(detector, "backbone", None)
    out_channels = getattr(backbone, "out_channels", None)
    if isinstance(out_channels, int) and not isinstance(out_channels, bool) and out_channels > 0:
        return out_channels
    return None


def build_mfr_head(student: nn.Module, config) -> Optional[MaskedFeatureReconstructor]:
    """Instantiate the training-only MFR head when enabled and supported by the detector."""
    if config.workflow == "rgb_baseline" or config.loss.mfr_weight <= 0.0:
        return None
    channels = infer_fpn_channels(student)
    if channels is None:
        return None
    return MaskedFeatureReconstructor(channels=channels)


__all__ = ["MaskedFeatureReconstructor", "build_mfr_head", "infer_fpn_channels"]
