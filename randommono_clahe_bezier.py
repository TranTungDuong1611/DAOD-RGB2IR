"""Source-only RandomMono + light CLAHE + Random Bezier intermediate domain."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch

from config import RandomMonoCLAHEBezierConfig


_CONTROL_MIN = 0.1
_CONTROL_SPAN = 0.8
_LUT_SIZE = 256
_BEZIER_SAMPLES = 512


def require_clahe():
    """Resolve OpenCV CLAHE lazily with a clear installation error."""
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "CLAHE requires opencv-python or opencv-python-headless; "
            "install it in the training environment"
        ) from error
    factory = getattr(cv2, "createCLAHE", None)
    if factory is None:
        raise RuntimeError("OpenCV installation is missing cv2.createCLAHE")
    return factory


def cubic_bezier_lut(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    inverted: bool = False,
    lut_size: int = _LUT_SIZE,
    num_samples: int = _BEZIER_SAMPLES,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a strictly monotonic 1D lookup table on [0, 1] from a cubic Bezier curve.

    Control points P0=(0, 0), P3=(1, 1) yield a strictly increasing positive tone
    curve when y1 <= y2; P0=(0, 1), P3=(1, 0) yield a strictly decreasing inverted
    tone curve when y1 >= y2. Ordering y1 and y2 guarantees zero contrast collapse
    across the full intensity range while preserving gamma and S-curve diversity.
    """
    if lut_size < 2 or num_samples < 2:
        raise ValueError("lut_size and num_samples must be at least 2")
    for name, value in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)):
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be finite and strictly inside (0, 1)")

    lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
    if inverted:
        y0, y_ctrl1, y_ctrl2, y3 = 1.0, hi, lo, 0.0
    else:
        y0, y_ctrl1, y_ctrl2, y3 = 0.0, lo, hi, 1.0

    u = torch.linspace(0.0, 1.0, num_samples, device=device, dtype=torch.float32)
    om = 1.0 - u
    x = 3.0 * (om * om) * u * x1 + 3.0 * om * (u * u) * x2 + (u * u * u)
    y = (
        (om * om * om) * y0
        + 3.0 * (om * om) * u * y_ctrl1
        + 3.0 * om * (u * u) * y_ctrl2
        + (u * u * u) * y3
    )
    x[0], x[-1] = 0.0, 1.0
    y[0], y[-1] = y0, y3

    t = torch.linspace(0.0, 1.0, lut_size, device=device, dtype=torch.float32)
    idx_hi = torch.searchsorted(x, t, right=False).clamp(1, num_samples - 1)
    idx_lo = idx_hi - 1
    x_lo, x_hi = x[idx_lo], x[idx_hi]
    y_lo, y_hi = y[idx_lo], y[idx_hi]
    frac = ((t - x_lo) / (x_hi - x_lo).clamp_min(1e-12)).clamp(0.0, 1.0)
    lut = (y_lo + frac * (y_hi - y_lo)).clamp(0.0, 1.0)
    lut[0], lut[-1] = y0, y3
    return lut.to(dtype=dtype)


def apply_lut(mono: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply a 1D LUT to a [0, 1] tensor using continuous linear interpolation."""
    scaled = mono.float().clamp(0.0, 1.0) * (lut.numel() - 1)
    lo = scaled.floor().long()
    hi = (lo + 1).clamp_max(lut.numel() - 1)
    frac = scaled - lo.to(scaled.dtype)
    lut_f = lut.float()
    return (lut_f[lo] + frac * (lut_f[hi] - lut_f[lo])).clamp(0.0, 1.0)


class RandomMonoCLAHEBezier:
    """Pixel-wise RandomMono -> light CLAHE -> Random Bezier bridge views.

    - Operates purely at pixel/local-histogram level without using bounding boxes
      (zero GT-box shortcut leakage) and without spatial blurring (preserves
      small person/bicycle edges).
    - Alpha=1 returns exact RGB clones and consumes no RNG or CLAHE work.
    - When a Bezier curve is inverted (only allowed for alpha <= 0.5), rendering
      combines inverted luminance with scaled chroma residual ``alpha * (RGB - mono)``
      so mid-curriculum views (alpha=0.5) never cancel contrast to flat 0.5 gray.
    - All randomness uses PyTorch RNG for deterministic seeding.
    """

    def __init__(
        self,
        config: RandomMonoCLAHEBezierConfig | None = None,
        *,
        clahe_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.config = config or RandomMonoCLAHEBezierConfig()
        self._clahe_fn = clahe_fn

    def _apply_clahe(self, mono: torch.Tensor) -> torch.Tensor:
        if self.config.clahe_clip_limit <= 0.0 or self.config.clahe_strength <= 0.0:
            return mono
        source = np.ascontiguousarray(mono.detach().cpu().numpy(), dtype=np.float32)
        if self._clahe_fn is not None:
            enhanced = np.asarray(self._clahe_fn(source), dtype=np.float32)
        else:
            tile = self.config.clahe_tile_grid_size
            clahe = require_clahe()(
                clipLimit=float(self.config.clahe_clip_limit),
                tileGridSize=(tile, tile),
            )
            uint8 = np.rint(np.clip(source, 0.0, 1.0) * 255.0).astype(np.uint8)
            enhanced = clahe.apply(uint8).astype(np.float32) / 255.0
        if enhanced.shape != source.shape or not np.isfinite(enhanced).all():
            raise ValueError("CLAHE must return a finite intensity image of the original size")
        enhanced_t = torch.from_numpy(enhanced).to(device=mono.device, dtype=torch.float32)
        strength = float(self.config.clahe_strength)
        return (mono + strength * (enhanced_t - mono)).clamp(0.0, 1.0)

    def make_views(self, images, alphas: Sequence[float]):
        alphas = tuple(float(alpha) for alpha in alphas)
        if any(not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0 for alpha in alphas):
            raise ValueError("bridge alphas must be finite values in [0, 1]")
        stacked = isinstance(images, torch.Tensor)
        if stacked and images.ndim != 4:
            raise ValueError("images must have shape [B, 3, H, W]")
        items = tuple(images)
        if not items or any(
            image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point()
            for image in items
        ):
            raise ValueError("images must contain non-empty floating-point RGB tensors")
        if any(image.shape[1] == 0 or image.shape[2] == 0 for image in items):
            raise ValueError("image dimensions must be positive")
        if not alphas:
            return ()
        if all(alpha == 1.0 for alpha in alphas):
            return tuple(
                images.clone() if stacked else tuple(image.clone() for image in items)
                for _ in alphas
            )
        if any(
            not bool(torch.isfinite(image).all())
            or bool((image < 0.0).any())
            or bool((image > 1.0).any())
            for image in items
        ):
            raise ValueError(
                "bridge inputs must be finite values in [0, 1] before detector normalization"
            )

        batch_size = len(items)
        # Uniform draws on the 2-simplex Delta^2 via normalized Exp(1) samples.
        u = torch.rand(batch_size, 3, 1, 1).clamp(1e-7, 1.0 - 1e-7)
        exp_draws = -torch.log(u)
        weights = exp_draws / exp_draws.sum(dim=1, keepdim=True).clamp_min(1e-12)

        bezier_draws = torch.rand(batch_size)
        invert_draws = torch.rand(batch_size)
        ctrl_draws = _CONTROL_MIN + _CONTROL_SPAN * torch.rand(batch_size, 4)
        allow_inversion = any(alpha <= 0.5 for alpha in alphas)

        prepared = []
        for idx, image in enumerate(items):
            img_f = image.detach().float()
            mono = (img_f * weights[idx].to(img_f.device)).sum(dim=0).clamp(0.0, 1.0)
            base_tone = self._apply_clahe(mono)

            apply_bezier = float(bezier_draws[idx].item()) < self.config.bezier_prob
            is_inverted = (
                apply_bezier
                and allow_inversion
                and float(invert_draws[idx].item()) < self.config.bezier_invert_prob
            )

            if apply_bezier:
                x1, y1, x2, y2 = (float(v) for v in ctrl_draws[idx].tolist())
                lut = cubic_bezier_lut(
                    x1, y1, x2, y2,
                    inverted=is_inverted,
                    device=img_f.device,
                    dtype=torch.float32,
                )
                toned = apply_lut(base_tone, lut)
                if is_inverted:
                    endpoint_inv = toned
                    endpoint_pos = (1.0 - toned).clamp(0.0, 1.0)
                else:
                    endpoint_pos = toned
                    endpoint_inv = None
            else:
                endpoint_pos = base_tone
                endpoint_inv = None

            prepared.append((image, img_f, mono, endpoint_pos, endpoint_inv))

        rendered_views = []
        for alpha in alphas:
            view_items = []
            for image, img_f, mono, endpoint_pos, endpoint_inv in prepared:
                if alpha == 1.0:
                    view_items.append(image.clone())
                elif endpoint_inv is not None and alpha <= 0.5:
                    chroma = img_f - mono.unsqueeze(0)
                    blended = (endpoint_inv.unsqueeze(0) + alpha * chroma).clamp(0.0, 1.0)
                    view_items.append(blended.to(dtype=image.dtype))
                else:
                    blended = (alpha * img_f + (1.0 - alpha) * endpoint_pos.unsqueeze(0)).clamp(0.0, 1.0)
                    view_items.append(blended.to(dtype=image.dtype))
            rendered_views.append(torch.stack(view_items) if stacked else tuple(view_items))
        return tuple(rendered_views)


__all__ = ["RandomMonoCLAHEBezier", "apply_lut", "cubic_bezier_lut", "require_clahe"]
