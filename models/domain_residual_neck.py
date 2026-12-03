"""Post-FPN identity-skip residual neck with domain-specific adapters, SE and zero-init gates."""

from collections import OrderedDict
from collections.abc import Mapping
from typing import Optional

import torch
from torch import Tensor, nn


def normalize_domain(domain: str) -> str:
    """Validate the selected RGB/IR branch; thermal aliases IR."""
    if not isinstance(domain, str):
        raise TypeError("domain must be a string")
    normalized = domain.strip().lower()
    if normalized == "thermal":
        normalized = "ir"
    if normalized not in {"rgb", "ir"}:
        raise ValueError("domain must be 'rgb', 'ir', or 'thermal'")
    return normalized


class SEBlock(nn.Module):
    """Generate one sigmoid weight per channel and broadcast over H/W."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        if isinstance(channels, bool) or isinstance(reduction, bool) or channels <= 0 or reduction <= 0:
            raise ValueError("channels and reduction must be positive integers")
        hidden = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.se(x)


class DomainBottleneck(nn.Module):
    """Identity-skip bottleneck with shared convs, domain adapter/SE and zero-init residual gate.

    Starts as an exact identity (``gamma_rgb = gamma_ir = 0``) without a learned
    skip projection or trailing ReLU so pretrained COCO FPN/head channel alignment
    and signed FPN activations are preserved at initialization.
    """

    def __init__(
        self,
        in_channels: int = 256,
        mid_channels: int = 64,
        out_channels: int = 256,
        reduction: int = 16,
    ):
        super().__init__()
        if any(isinstance(v, bool) for v in (in_channels, mid_channels, out_channels, reduction)):
            raise ValueError("channel dimensions and reduction must be positive integers")
        if min(in_channels, mid_channels, out_channels, reduction) <= 0:
            raise ValueError("channel dimensions and reduction must be positive")
        if in_channels != out_channels:
            raise ValueError("identity-skip DomainBottleneck requires in_channels == out_channels")
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, 1)
        self.rgb_adapter = nn.Conv2d(mid_channels, mid_channels, 1)
        self.ir_adapter = nn.Conv2d(mid_channels, mid_channels, 1)
        self.rgb_se = SEBlock(out_channels, reduction)
        self.ir_se = SEBlock(out_channels, reduction)
        self.gamma_rgb = nn.Parameter(torch.zeros(1))
        self.gamma_ir = nn.Parameter(torch.zeros(1))
        self.relu = nn.ReLU()

    def forward(self, x: Tensor, domain: str) -> Tensor:
        domain = normalize_domain(domain)
        h = self.relu(self.conv1(x))
        adapter = self.rgb_adapter if domain == "rgb" else self.ir_adapter
        h = self.relu(self.conv2(h) + adapter(h))
        z = self.conv3(h)
        attention = self.rgb_se if domain == "rgb" else self.ir_se
        gamma = self.gamma_rgb if domain == "rgb" else self.gamma_ir
        return x + gamma * attention(z)


class DomainResidualNeck(nn.Module):
    """Apply an independent domain-specific residual bottleneck to each FPN level."""

    def __init__(
        self,
        channels: int = 256,
        bottleneck_channels: int = 64,
        num_levels: int = 5,
        se_reduction: int = 16,
    ):
        super().__init__()
        if any(isinstance(v, bool) for v in (channels, bottleneck_channels, num_levels, se_reduction)):
            raise ValueError("dimensions, num_levels and se_reduction must be positive integers")
        if min(channels, bottleneck_channels, num_levels, se_reduction) <= 0:
            raise ValueError("dimensions, num_levels and se_reduction must be positive")
        self.channels = int(channels)
        self.bottleneck_channels = int(bottleneck_channels)
        self.num_levels = int(num_levels)
        self.se_reduction = int(se_reduction)
        self.blocks = nn.ModuleList(
            DomainBottleneck(channels, bottleneck_channels, channels, se_reduction)
            for _ in range(num_levels)
        )

    def initialize_ir_from_rgb(self, source: Optional["DomainResidualNeck"] = None) -> None:
        """Warm-start IR adapters, SE blocks and gates from RGB branches once."""
        src = self if source is None else source
        if not isinstance(src, DomainResidualNeck) or len(src.blocks) != len(self.blocks):
            raise ValueError("source must be a compatible DomainResidualNeck")
        with torch.no_grad():
            for target_block, source_block in zip(self.blocks, src.blocks):
                target_block.ir_adapter.load_state_dict(source_block.rgb_adapter.state_dict())
                target_block.ir_se.load_state_dict(source_block.rgb_se.state_dict())
                target_block.gamma_ir.copy_(source_block.gamma_rgb)

    def forward(
        self, features: Mapping[str, Tensor], *, domain: str,
    ) -> OrderedDict[str, Tensor]:
        domain = normalize_domain(domain)
        if len(features) != self.num_levels:
            raise ValueError(f"expected {self.num_levels} FPN levels, got {len(features)}")
        return OrderedDict(
            (name, block(feature, domain))
            for (name, feature), block in zip(features.items(), self.blocks)
        )


__all__ = [
    "DomainBottleneck",
    "DomainResidualNeck",
    "SEBlock",
    "normalize_domain",
]
