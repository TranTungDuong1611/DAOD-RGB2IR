"""RandomMono-SRD spectral-radial and noise-gated detail bridge configuration."""

from dataclasses import dataclass
import math
from numbers import Real


def _check_real(name: str, value, *, min_value: float | None = None, max_value: float | None = None, strict_min: bool = False) -> None:
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if min_value is not None:
        if strict_min and value <= min_value:
            raise ValueError(f"{name} must be > {min_value}")
        if not strict_min and value < min_value:
            raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}")


def _check_int(name: str, value, *, min_value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}")


@dataclass
class RandomMonoSRDConfig:
    """Hyperparameters for RandomMono -> MAD Wavelet -> Pre-FFT Gamma-DC + 1D RPSD -> Noise-Gated DDE."""

    dirichlet_alpha: float = 1.5
    denoise_enabled: bool = True
    denoise_hh1_scale: float = 1.5
    denoise_edge1_scale: float = 0.70
    denoise_hh2_scale: float = 0.90
    rpsd_num_bins: int = 48
    rpsd_gamma: float = 0.85
    rpsd_jitter_scale: float = 0.55
    rpsd_g_min: float = 0.35
    rpsd_g_max: float = 2.25
    dc_blend: float = 0.55
    dc_gamma_min: float = 0.65
    dc_gamma_max: float = 1.55
    dde_strength: float = 0.55
    dde_gate_k: float = 2.5
    dde_saturation: float = 0.14
    stats_max_samples: int = 512
    stats_seed: int = 42

    def __post_init__(self):
        _check_real("dirichlet_alpha", self.dirichlet_alpha, min_value=0.0, strict_min=True)
        if not isinstance(self.denoise_enabled, bool):
            raise ValueError("denoise_enabled must be a boolean")
        _check_real("denoise_hh1_scale", self.denoise_hh1_scale, min_value=0.0)
        _check_real("denoise_edge1_scale", self.denoise_edge1_scale, min_value=0.0)
        _check_real("denoise_hh2_scale", self.denoise_hh2_scale, min_value=0.0)
        _check_int("rpsd_num_bins", self.rpsd_num_bins, min_value=2)
        _check_real("rpsd_gamma", self.rpsd_gamma, min_value=0.0, max_value=2.0)
        _check_real("rpsd_jitter_scale", self.rpsd_jitter_scale, min_value=0.0)
        _check_real("rpsd_g_min", self.rpsd_g_min, min_value=0.0, strict_min=True)
        _check_real("rpsd_g_max", self.rpsd_g_max, min_value=0.0, strict_min=True)
        if self.rpsd_g_min > self.rpsd_g_max:
            raise ValueError("rpsd_g_min must be <= rpsd_g_max")
        _check_real("dc_blend", self.dc_blend, min_value=0.0, max_value=1.0)
        _check_real("dc_gamma_min", self.dc_gamma_min, min_value=0.0, strict_min=True)
        _check_real("dc_gamma_max", self.dc_gamma_max, min_value=0.0, strict_min=True)
        if self.dc_gamma_min > self.dc_gamma_max:
            raise ValueError("dc_gamma_min must be <= dc_gamma_max")
        _check_real("dde_strength", self.dde_strength, min_value=0.0)
        _check_real("dde_gate_k", self.dde_gate_k, min_value=0.0, strict_min=True)
        _check_real("dde_saturation", self.dde_saturation, min_value=0.0, strict_min=True)
        _check_int("stats_max_samples", self.stats_max_samples, min_value=0)
        _check_int("stats_seed", self.stats_seed, min_value=0)


__all__ = ["RandomMonoSRDConfig"]
