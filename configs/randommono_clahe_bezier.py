"""RandomMono + light CLAHE + Random Bezier intermediate domain configuration."""

from dataclasses import dataclass
import math
from numbers import Real


@dataclass
class RandomMonoCLAHEBezierConfig:
    """Hyperparameters for the source-only RandomMono -> CLAHE -> Bezier bridge."""

    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    clahe_strength: float = 0.5
    bezier_prob: float = 0.8
    bezier_invert_prob: float = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.clahe_clip_limit, Real)
            or isinstance(self.clahe_clip_limit, bool)
            or not math.isfinite(self.clahe_clip_limit)
            or self.clahe_clip_limit < 0.0
        ):
            raise ValueError("clahe_clip_limit must be finite and non-negative")
        if (
            isinstance(self.clahe_tile_grid_size, bool)
            or not isinstance(self.clahe_tile_grid_size, int)
            or self.clahe_tile_grid_size <= 0
        ):
            raise ValueError("clahe_tile_grid_size must be a positive integer")
        for name in ("clahe_strength", "bezier_prob", "bezier_invert_prob"):
            value = getattr(self, name)
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be finite and in [0, 1]")


__all__ = ['RandomMonoCLAHEBezierConfig']
