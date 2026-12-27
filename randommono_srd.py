"""RandomMono-SRD: Spectral-Radial & Noise-Gated Detail intermediate domain.

Pure-PyTorch GPU pipeline (0 learnable parameters, 0 GT-box leakage, 0 inference overhead):
  1. RandomMono (Dirichlet alpha=1.5) removes RGB color while curbing extreme noisy channels.
  2. MAD Adaptive Wavelet Soft-Thresholding (2-level zero-phase Haar SWT) suppresses
     pre-existing nighttime sensor speckles without blurring small object boundaries.
  3. Pre-FFT Gamma-Anchored DC alignment + Target-Calibrated 1D Radial PSD (RPSD) matches
     disjoint unlabeled target IR spectral statistics across all frequencies while keeping
     100% geometric phase intact and avoiding additive DC gray veils.
  4. Noise-Gated Detail Enhancement (DDE) boosts above-noise horizontal/vertical object edges
     (LH/HL) with saturation tapering to emulate FLIR Tau 2 sharpness without halos.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from config import RandomMonoSRDConfig


def _swt1d_step(x: torch.Tensor, dilation: int, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    shifted = torch.roll(x, shifts=-dilation, dims=dim)
    return 0.5 * (x + shifted), 0.5 * (x - shifted)


def _iswt1d_step(low: torch.Tensor, high: torch.Tensor, dilation: int, dim: int) -> torch.Tensor:
    low_prev = torch.roll(low, shifts=dilation, dims=dim)
    high_prev = torch.roll(high, shifts=dilation, dims=dim)
    return 0.5 * (low + low_prev) + 0.5 * (high - high_prev)


def swt2d(
    x_b1hw: torch.Tensor, levels: int = 2
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], int]:
    """2D zero-phase stationary Haar wavelet transform with exact reconstruction."""
    pad = 1 << levels
    min_side = min(x_b1hw.shape[-2], x_b1hw.shape[-1])
    pad_mode = "reflect" if pad < min_side else "replicate"
    x_pad = F.pad(x_b1hw.float(), (pad, pad, pad, pad), mode=pad_mode)
    ll = x_pad
    details: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for lvl in range(levels):
        d = 1 << lvl
        l_row, h_row = _swt1d_step(ll, d, dim=-2)
        ll, lh = _swt1d_step(l_row, d, dim=-1)
        hl, hh = _swt1d_step(h_row, d, dim=-1)
        details.append((lh, hl, hh))
    return ll, details, pad


def iswt2d(
    ll: torch.Tensor,
    details: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    pad: int,
) -> torch.Tensor:
    """Inverse 2D zero-phase stationary Haar wavelet transform."""
    cur = ll
    for lvl in range(len(details) - 1, -1, -1):
        d = 1 << lvl
        lh, hl, hh = details[lvl]
        l_row = _iswt1d_step(cur, lh, d, dim=-1)
        h_row = _iswt1d_step(hl, hh, d, dim=-1)
        cur = _iswt1d_step(l_row, h_row, d, dim=-2)
    if pad > 0:
        cur = cur[..., pad:-pad, pad:-pad]
    return cur


def sample_random_mono(
    rgb_bchw: torch.Tensor,
    *,
    dirichlet_alpha: float = 1.5,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project RGB batch [B, 3, H, W] to single-channel monochrome via Dirichlet channel weights."""
    batch_size = rgb_bchw.shape[0]
    device = rgb_bchw.device
    if weights is None:
        if abs(dirichlet_alpha - 1.0) < 1e-6:
            u = torch.rand(batch_size, 3, 1, 1, device=device).clamp(1e-7, 1.0 - 1e-7)
            draws = -torch.log(u)
        else:
            conc = torch.full((batch_size, 3, 1, 1), float(dirichlet_alpha), device=device)
            draws = torch._standard_gamma(conc).clamp_min(1e-7)
        weights = draws / draws.sum(dim=1, keepdim=True).clamp_min(1e-12)
    else:
        weights = weights.to(device=device, dtype=torch.float32)
    mono = (rgb_bchw.float() * weights).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    return mono, weights


def detect_letterbox_masks(
    img_bchw: torch.Tensor,
    *,
    black_thresh: float = 2.0 / 255.0,
    erode_radius: int = 2,
    min_valid_fraction: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detect border-connected black warp/letterbox padding and eroded valid-interior mask.

    Uses exact 4-edge monotonic prefix scans (left/right/top/bottom cumprod) on pixels where
    all channels are <= black_thresh, so genuine dark objects/shadows inside the scene are
    never mistakenly flagged as padding.

    Returns:
        border_pad: [B, 1, H, W] bool — True on border-connected black padding slabs.
        interior_mask: [B, 1, H, W] bool — valid image content eroded away from border_pad
            by erode_radius pixels (safe for MAD noise and Gamma-DC mean estimation).
    """
    batch_size, _, h, w = img_bchw.shape
    is_black = img_bchw.float().max(dim=1, keepdim=True).values <= float(black_thresh)

    # Exact 4-edge ray-connected black mask: captures left/right/top/bottom strips and
    # slanted homography warp trapezoids without ever touching interior dark regions.
    from_left = is_black.to(torch.int8).cumprod(dim=-1).bool()
    from_right = is_black.flip(-1).to(torch.int8).cumprod(dim=-1).flip(-1).bool()
    from_top = is_black.to(torch.int8).cumprod(dim=-2).bool()
    from_bottom = is_black.flip(-2).to(torch.int8).cumprod(dim=-2).flip(-2).bool()
    border_pad = from_left | from_right | from_top | from_bottom

    # Guard against degenerate all-black synthetic tensors.
    for i in range(batch_size):
        if float(border_pad[i].float().mean().item()) > (1.0 - min_valid_fraction):
            border_pad[i] = False

    valid_content = ~border_pad
    if erode_radius > 0 and min(h, w) > 2 * erode_radius and bool(border_pad.any()):
        k = 2 * int(erode_radius) + 1
        # Zero padding on max_pool2d ensures only transitions touching actual border_pad
        # pixels are eroded; genuine non-padded image edges remain intact.
        dilated_pad = F.max_pool2d(
            border_pad.float(), kernel_size=k, stride=1, padding=int(erode_radius)
        ) > 0.5
        interior_mask = ~dilated_pad
    else:
        interior_mask = valid_content.clone()

    for i in range(batch_size):
        if float(interior_mask[i].float().mean().item()) < min_valid_fraction:
            if float(valid_content[i].float().mean().item()) >= min_valid_fraction:
                interior_mask[i] = valid_content[i]
            else:
                interior_mask[i] = True

    return border_pad, interior_mask


def _masked_abs_median(tensor_b1hw: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Compute per-image median of |tensor| strictly over valid_mask when provided."""
    batch_size = tensor_b1hw.shape[0]
    abs_t = tensor_b1hw.abs()
    if valid_mask is None or bool(valid_mask.all()):
        return abs_t.reshape(batch_size, -1).median(dim=1).values
    vals = []
    for i in range(batch_size):
        m = valid_mask[i, 0]
        if bool(m.any()):
            vals.append(abs_t[i, 0][m].median())
        else:
            vals.append(abs_t[i, 0].reshape(-1).median())
    return torch.stack(vals, dim=0)


def _masked_mean_sq(tensor_b1hw: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Compute per-image mean of tensor^2 strictly over valid_mask when provided."""
    batch_size = tensor_b1hw.shape[0]
    sq_t = tensor_b1hw.pow(2)
    if valid_mask is None or bool(valid_mask.all()):
        return sq_t.mean(dim=(-2, -1)).squeeze(1)
    vals = []
    for i in range(batch_size):
        m = valid_mask[i, 0]
        if bool(m.any()):
            vals.append(sq_t[i, 0][m].mean())
        else:
            vals.append(sq_t[i, 0].mean())
    return torch.stack(vals, dim=0)


def estimate_mad_noise_hh1(
    mono_b1hw: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Estimate per-image sensor noise std via Donoho-Johnstone MAD on level-1 HH subband."""
    _, dets, pad = swt2d(mono_b1hw, levels=1)
    hh1 = dets[0][2][..., pad:-pad, pad:-pad]
    return _masked_abs_median(hh1, valid_mask) / 0.6745


def _soft_threshold(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (x.abs() - tau).clamp_min(0.0)


def apply_mad_wavelet_denoise(
    mono_b1hw: torch.Tensor,
    *,
    hh1_scale: float = 1.5,
    edge1_scale: float = 0.70,
    hh2_scale: float = 0.90,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Adaptive BayesShrink soft-thresholding on 2-level zero-phase Haar SWT."""
    batch_size = mono_b1hw.shape[0]
    ll, dets, pad = swt2d(mono_b1hw, levels=2)
    hh1_crop = dets[0][2][..., pad:-pad, pad:-pad]
    sigma_n1 = _masked_abs_median(hh1_crop, valid_mask) / 0.6745
    sigma_n2 = 0.65 * sigma_n1

    def _shrink(band: torch.Tensor, sigma_n: torch.Tensor, scale: float, max_mult: float) -> torch.Tensor:
        if scale <= 0.0:
            return band
        bc = band[..., pad:-pad, pad:-pad]
        var_y = _masked_mean_sq(bc, valid_mask)
        var_n = sigma_n.pow(2)
        sigma_x = (var_y - var_n).clamp_min(0.0).sqrt()
        tau = torch.minimum(scale * var_n / sigma_x.clamp_min(1e-5), max_mult * sigma_n)
        return _soft_threshold(band, tau.view(batch_size, 1, 1, 1))

    lh1, hl1, hh1 = dets[0]
    lh2, hl2, hh2 = dets[1]
    new_dets = [
        (
            _shrink(lh1, sigma_n1, edge1_scale, max_mult=1.8),
            _shrink(hl1, sigma_n1, edge1_scale, max_mult=1.8),
            _shrink(hh1, sigma_n1, hh1_scale, max_mult=3.0),
        ),
        (lh2, hl2, _shrink(hh2, sigma_n2, hh2_scale, max_mult=2.2)),
    ]
    return iswt2d(ll, new_dets, pad).clamp(0.0, 1.0)


def _radial_grid_and_bins(
    h: int, w: int, num_bins: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fy = torch.fft.fftfreq(h, device=device)
    fx = torch.fft.rfftfreq(w, device=device)
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(yy * yy + xx * xx)
    r_norm = (radius / math.sqrt(0.5)).clamp(0.0, 1.0)
    bin_idx = (r_norm * (num_bins - 1)).round().long().clamp(0, num_bins - 1)
    dc_mask = (yy == 0) & (xx == 0)
    return r_norm, bin_idx, dc_mask


def compute_radial_log_amp(
    img_b1hw: torch.Tensor, num_bins: int = 48, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 1D isotropic radial log-amplitude spectrum across K concentric frequency rings."""
    batch_size, _, h, w = img_b1hw.shape
    device = img_b1hw.device
    r_axis = torch.linspace(0.0, 1.0, num_bins, device=device)
    if h * w <= 1:
        return torch.full((batch_size, num_bins), math.log(eps), device=device, dtype=torch.float32), r_axis
    spec = torch.fft.rfft2(img_b1hw[:, 0].float()) / math.sqrt(h * w)
    amp = spec.abs()
    _, bin_idx, dc_mask = _radial_grid_and_bins(h, w, num_bins, device)
    valid = ~dc_mask
    flat_idx = bin_idx[valid]
    flat_amp = amp[:, valid]
    sums = torch.zeros((batch_size, num_bins), device=device, dtype=torch.float32)
    counts = torch.zeros((num_bins,), device=device, dtype=torch.float32)
    sums.scatter_add_(1, flat_idx.unsqueeze(0).expand(batch_size, -1), flat_amp)
    counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
    mean_amp = sums / counts.clamp_min(1.0).unsqueeze(0)
    # Fill empty low/intermediate bins smoothly on very small images.
    nonzero = counts > 0
    if not bool(nonzero.all()) and bool(nonzero.any()):
        valid_pos = torch.nonzero(nonzero, as_tuple=False).squeeze(1)
        all_pos = torch.arange(num_bins, device=device)
        nearest_idx = torch.argmin((all_pos.unsqueeze(1) - valid_pos.unsqueeze(0)).abs(), dim=1)
        nearest_bin = valid_pos[nearest_idx]
        mean_amp = torch.where(nonzero.unsqueeze(0), mean_amp, mean_amp[:, nearest_bin])
    return torch.log(mean_amp + eps), r_axis


def _smooth_1d(vec_bk: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    k_size = min(int(kernel_size), vec_bk.shape[-1])
    if k_size <= 1:
        return vec_bk
    if k_size % 2 == 0:
        k_size -= 1
    pad = k_size // 2
    x = F.pad(vec_bk.unsqueeze(1), (pad, pad), mode="replicate")
    kernel = torch.ones((1, 1, k_size), device=vec_bk.device, dtype=vec_bk.dtype) / k_size
    return F.conv1d(x, kernel).squeeze(1)


@dataclass
class TargetIRSpectralStats:
    """Global 1D radial amplitude and intensity statistics fitted on disjoint unlabeled IR train."""

    rpsd_log_mean: torch.Tensor
    rpsd_log_std: torch.Tensor
    img_mean_mu: float
    img_mean_std: float
    img_std_mu: float
    img_std_std: float
    num_images: int = 0

    def __post_init__(self):
        self.rpsd_log_mean = self.rpsd_log_mean.detach().float().cpu().reshape(-1)
        self.rpsd_log_std = self.rpsd_log_std.detach().float().cpu().reshape(-1).clamp_min(1e-4)
        if self.rpsd_log_mean.numel() < 2 or self.rpsd_log_mean.shape != self.rpsd_log_std.shape:
            raise ValueError("rpsd_log_mean and rpsd_log_std must be matching 1D tensors of length >= 2")
        if not bool(torch.isfinite(self.rpsd_log_mean).all()) or not bool(torch.isfinite(self.rpsd_log_std).all()):
            raise ValueError("TargetIRSpectralStats spectral vectors must be finite")
        self.img_mean_mu = float(self.img_mean_mu)
        self.img_mean_std = max(float(self.img_mean_std), 1e-3)
        self.img_std_mu = float(self.img_std_mu)
        self.img_std_std = max(float(self.img_std_std), 1e-3)
        self.num_images = int(self.num_images)
        for name, value in (
            ("img_mean_mu", self.img_mean_mu),
            ("img_mean_std", self.img_mean_std),
            ("img_std_mu", self.img_std_mu),
            ("img_std_std", self.img_std_std),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")

    @property
    def num_bins(self) -> int:
        return int(self.rpsd_log_mean.numel())

    def to_state_dict(self) -> dict:
        """Pure tensor/primitive dict safe for torch.load(..., weights_only=True)."""
        return {
            "rpsd_log_mean": self.rpsd_log_mean.clone().cpu(),
            "rpsd_log_std": self.rpsd_log_std.clone().cpu(),
            "img_mean_mu": float(self.img_mean_mu),
            "img_mean_std": float(self.img_mean_std),
            "img_std_mu": float(self.img_std_mu),
            "img_std_std": float(self.img_std_std),
            "num_images": int(self.num_images),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "TargetIRSpectralStats":
        return cls(
            rpsd_log_mean=torch.as_tensor(state["rpsd_log_mean"], dtype=torch.float32),
            rpsd_log_std=torch.as_tensor(state["rpsd_log_std"], dtype=torch.float32),
            img_mean_mu=float(state["img_mean_mu"]),
            img_mean_std=float(state["img_mean_std"]),
            img_std_mu=float(state["img_std_mu"]),
            img_std_std=float(state["img_std_std"]),
            num_images=int(state.get("num_images", 0)),
        )


@torch.no_grad()
def fit_target_ir_spectral_stats_from_paths(
    ir_paths: Sequence[Path | str],
    *,
    num_bins: int = 48,
    max_samples: int = 512,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> TargetIRSpectralStats:
    """Fit 1D radial PSD + brightness stats on disjoint unlabeled IR image paths."""
    paths = [Path(p) for p in ir_paths]
    if not paths:
        raise ValueError("ir_paths must be non-empty to fit target IR spectral statistics")
    if max_samples > 0 and len(paths) > max_samples:
        rng = np.random.default_rng(int(seed))
        indices = rng.choice(len(paths), size=int(max_samples), replace=False)
        selected = [paths[int(i)] for i in sorted(indices.tolist())]
    else:
        selected = paths

    dev = torch.device(device)
    rpsd_list: List[torch.Tensor] = []
    img_means: List[float] = []
    img_stds: List[float] = []
    for path in selected:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).to(device=dev).unsqueeze(0).unsqueeze(0)
        prof, _ = compute_radial_log_amp(x, num_bins=num_bins)
        rpsd_list.append(prof[0].cpu())
        img_means.append(float(x.mean().item()))
        img_stds.append(float(x.std(unbiased=False).item()))

    rpsd_t = torch.stack(rpsd_list, dim=0)
    return TargetIRSpectralStats(
        rpsd_log_mean=rpsd_t.mean(dim=0),
        rpsd_log_std=rpsd_t.std(dim=0, unbiased=False).clamp_min(1e-4),
        img_mean_mu=float(np.mean(img_means)),
        img_mean_std=max(float(np.std(img_means)), 1e-3),
        img_std_mu=float(np.mean(img_stds)),
        img_std_std=max(float(np.std(img_stds)), 1e-3),
        num_images=len(selected),
    )


@torch.no_grad()
def fit_target_ir_spectral_stats_from_tensors(
    batches: Iterable[torch.Tensor],
    *,
    num_bins: int = 48,
    max_samples: int = 512,
    device: torch.device | str = "cpu",
) -> TargetIRSpectralStats:
    """Fit 1D radial PSD + brightness stats from an iterable of [B, C, H, W] or [C, H, W] IR tensors."""
    dev = torch.device(device)
    rpsd_list: List[torch.Tensor] = []
    img_means: List[float] = []
    img_stds: List[float] = []
    collected = 0
    for item in batches:
        tensor = item[0] if isinstance(item, (tuple, list)) else item
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4:
            raise ValueError(f"Expected 3D or 4D IR tensor, got shape {tuple(tensor.shape)}")
        gray = tensor[:, :1].float().to(device=dev)
        if max_samples > 0 and collected + gray.shape[0] > max_samples:
            gray = gray[: max_samples - collected]
        prof, _ = compute_radial_log_amp(gray, num_bins=num_bins)
        for i in range(gray.shape[0]):
            rpsd_list.append(prof[i].cpu())
            img_means.append(float(gray[i].mean().item()))
            img_stds.append(float(gray[i].std(unbiased=False).item()))
        collected += gray.shape[0]
        if max_samples > 0 and collected >= max_samples:
            break

    if not rpsd_list:
        raise ValueError("No IR tensors were provided to fit target IR spectral statistics")
    rpsd_t = torch.stack(rpsd_list, dim=0)
    return TargetIRSpectralStats(
        rpsd_log_mean=rpsd_t.mean(dim=0),
        rpsd_log_std=rpsd_t.std(dim=0, unbiased=False).clamp_min(1e-4),
        img_mean_mu=float(np.mean(img_means)),
        img_mean_std=max(float(np.std(img_means)), 1e-3),
        img_std_mu=float(np.mean(img_stds)),
        img_std_std=max(float(np.std(img_stds)), 1e-3),
        num_images=collected,
    )


def apply_rpsd_on_mono(
    mono_b1hw: torch.Tensor,
    stats: TargetIRSpectralStats,
    *,
    gamma: float = 0.85,
    jitter_scale: float = 0.55,
    g_min: float = 0.35,
    g_max: float = 2.25,
    dc_blend: float = 0.55,
    dc_gamma_min: float = 0.65,
    dc_gamma_max: float = 1.55,
    valid_mask: Optional[torch.Tensor] = None,
    border_pad_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply Pre-FFT Gamma-Anchored DC alignment followed by 1D Radial PSD matching."""
    batch_size, _, h, w = mono_b1hw.shape
    device = mono_b1hw.device
    num_bins = stats.num_bins
    mu_ir = stats.rpsd_log_mean.to(device=device, dtype=torch.float32).unsqueeze(0)
    sd_ir = stats.rpsd_log_std.to(device=device, dtype=torch.float32).unsqueeze(0)

    # 1) Pre-FFT Gamma-Anchored DC alignment keeps pure dark night pixels anchored at 0
    #    and bright highlights at 1 without distorting the post-RPSD amplitude curve.
    #    Mean intensity is measured strictly over valid_mask so warped black letterbox
    #    borders never drag src_m downward and over-brighten night skies.
    work = mono_b1hw.float().clamp(0.0, 1.0).clone()
    has_border = border_pad_mask is not None and bool(border_pad_mask.any())
    if dc_blend > 0.0:
        xi_dc = torch.randn((batch_size,), device=device, dtype=torch.float32).clamp(-1.5, 1.5)
        tgt_means = (
            float(stats.img_mean_mu) + float(jitter_scale) * xi_dc * float(stats.img_mean_std)
        ).clamp(0.25, 0.78)
        for i in range(batch_size):
            if valid_mask is not None and bool(valid_mask[i, 0].any()):
                src_m = float(work[i, 0][valid_mask[i, 0]].mean().item())
            else:
                src_m = float(work[i, 0].mean().item())
            if 0.04 < src_m < 0.96:
                eff_tgt = max(
                    0.05,
                    min(0.95, (1.0 - dc_blend) * src_m + dc_blend * float(tgt_means[i].item())),
                )
                gamma_dc = max(
                    dc_gamma_min,
                    min(dc_gamma_max, math.log(eff_tgt) / math.log(src_m)),
                )
                work[i, 0] = work[i, 0].clamp_min(1e-6).pow(gamma_dc).clamp(0.0, 1.0)
                if has_border and bool(border_pad_mask[i, 0].any()):
                    work[i, 0] = torch.where(
                        border_pad_mask[i, 0], torch.zeros_like(work[i, 0]), work[i, 0]
                    )

    if gamma <= 0.0 or h * w <= 1:
        return work

    # Neutralize border-connected padding slabs with the interior mean before FFT so the
    # artificial cliff between black padding and image content does not corrupt the 1D PSD
    # or induce vertical ringing stripes; padding is restored to 0.0 right after IFFT.
    fft_work = work
    if has_border:
        fft_work = work.clone()
        for i in range(batch_size):
            if bool(border_pad_mask[i, 0].any()):
                if valid_mask is not None and bool(valid_mask[i, 0].any()):
                    fill_val = work[i, 0][valid_mask[i, 0]].mean()
                else:
                    fill_val = work[i, 0][~border_pad_mask[i, 0]].mean()
                fft_work[i, 0] = torch.where(border_pad_mask[i, 0], fill_val, work[i, 0])

    # 2) Target-calibrated smooth 1D radial PSD matching (amplitude only; 100% phase preserved).
    src_prof, _ = compute_radial_log_amp(fft_work, num_bins=num_bins)
    xi = _smooth_1d(
        torch.randn((batch_size, num_bins), device=device, dtype=torch.float32).clamp(-1.5, 1.5),
        kernel_size=5,
    )
    tgt_prof = mu_ir + float(jitter_scale) * xi * sd_ir
    gain_1d = _smooth_1d(
        torch.exp(float(gamma) * (tgt_prof - src_prof)).clamp(g_min, g_max),
        kernel_size=5,
    )

    r_norm, _, dc_mask = _radial_grid_and_bins(h, w, num_bins, device)
    pos = r_norm * (num_bins - 1)
    idx_lo = pos.floor().long().clamp(0, num_bins - 1)
    idx_hi = (idx_lo + 1).clamp_max(num_bins - 1)
    frac = pos - idx_lo.float()

    # Vectorized 2D isotropic radial gain interpolation [B, H, W_rfft].
    g2d = gain_1d[:, idx_lo] * (1.0 - frac).unsqueeze(0) + gain_1d[:, idx_hi] * frac.unsqueeze(0)
    g2d = torch.where(dc_mask.unsqueeze(0), torch.ones_like(g2d), g2d)

    spec = torch.fft.rfft2(fft_work[:, 0])
    rec = torch.fft.irfft2(spec * g2d, s=(h, w)).clamp(0.0, 1.0).unsqueeze(1)
    if has_border:
        rec = torch.where(border_pad_mask, torch.zeros_like(rec), rec)
    return rec


def apply_noise_gated_dde(
    mono_b1hw: torch.Tensor,
    *,
    strength: float = 0.55,
    gate_k: float = 2.5,
    saturation: float = 0.14,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Boost above-noise horizontal/vertical edges (LH/HL) with saturation tapering."""
    if strength <= 0.0:
        return mono_b1hw.clamp(0.0, 1.0)
    batch_size = mono_b1hw.shape[0]
    ll, dets, pad = swt2d(mono_b1hw, levels=2)
    hh1_crop = dets[0][2][..., pad:-pad, pad:-pad]
    sigma_n1 = (_masked_abs_median(hh1_crop, valid_mask) / 0.6745).clamp_min(1e-4)
    sigma_n2 = 0.65 * sigma_n1

    def _boost(band: torch.Tensor, sigma_n: torch.Tensor, lvl_strength: float) -> torch.Tensor:
        th = (gate_k * sigma_n).view(batch_size, 1, 1, 1)
        a = band.abs()
        gate = (a * a) / (a * a + th * th + 1e-12)
        taper = 1.0 / (1.0 + a / saturation)
        return band * (1.0 + lvl_strength * gate * taper)

    lh1, hl1, hh1 = dets[0]
    lh2, hl2, hh2 = dets[1]
    new_dets = [
        (_boost(lh1, sigma_n1, strength), _boost(hl1, sigma_n1, strength), hh1),
        (_boost(lh2, sigma_n2, 0.7 * strength), _boost(hl2, sigma_n2, 0.7 * strength), hh2),
    ]
    return iswt2d(ll, new_dets, pad).clamp(0.0, 1.0)


class RandomMonoSRD:
    """RandomMono -> MAD Wavelet -> Pre-FFT Gamma-DC + 1D RPSD -> Noise-Gated DDE bridge."""

    def __init__(
        self,
        config: RandomMonoSRDConfig | None = None,
        *,
        stats: TargetIRSpectralStats | None = None,
    ):
        self.config = config or RandomMonoSRDConfig()
        self._stats: TargetIRSpectralStats | None = None
        if stats is not None:
            self.set_target_stats(stats)

    @property
    def stats(self) -> TargetIRSpectralStats | None:
        return self._stats

    def set_target_stats(self, stats: TargetIRSpectralStats | None) -> None:
        if stats is None:
            self._stats = None
            return
        if stats.num_bins != self.config.rpsd_num_bins:
            raise ValueError(
                f"TargetIRSpectralStats has {stats.num_bins} bins, expected {self.config.rpsd_num_bins}"
            )
        self._stats = stats

    def state_dict(self) -> dict | None:
        return None if self._stats is None else self._stats.to_state_dict()

    def load_state_dict(self, state: dict | None) -> None:
        if state is None:
            self._stats = None
        else:
            self.set_target_stats(TargetIRSpectralStats.from_state_dict(state))

    def _transform_batch_endpoint(self, batch_bchw: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        with torch.no_grad():
            border_pad, interior_mask = detect_letterbox_masks(batch_bchw)
            has_border = bool(border_pad.any())
            mono, _ = sample_random_mono(batch_bchw, dirichlet_alpha=cfg.dirichlet_alpha)
            cur = mono
            if cfg.denoise_enabled:
                cur = apply_mad_wavelet_denoise(
                    cur,
                    hh1_scale=cfg.denoise_hh1_scale,
                    edge1_scale=cfg.denoise_edge1_scale,
                    hh2_scale=cfg.denoise_hh2_scale,
                    valid_mask=interior_mask if has_border else None,
                )
            if self._stats is not None:
                cur = apply_rpsd_on_mono(
                    cur,
                    self._stats,
                    gamma=cfg.rpsd_gamma,
                    jitter_scale=cfg.rpsd_jitter_scale,
                    g_min=cfg.rpsd_g_min,
                    g_max=cfg.rpsd_g_max,
                    dc_blend=cfg.dc_blend,
                    dc_gamma_min=cfg.dc_gamma_min,
                    dc_gamma_max=cfg.dc_gamma_max,
                    valid_mask=interior_mask if has_border else None,
                    border_pad_mask=border_pad if has_border else None,
                )
            if cfg.dde_strength > 0.0:
                cur = apply_noise_gated_dde(
                    cur,
                    strength=cfg.dde_strength,
                    gate_k=cfg.dde_gate_k,
                    saturation=cfg.dde_saturation,
                    valid_mask=interior_mask if has_border else None,
                )
            if has_border:
                cur = torch.where(border_pad, torch.zeros_like(cur), cur)
            return cur.clamp(0.0, 1.0).repeat(1, 3, 1, 1)

    def make_views(self, images, alphas: Sequence[float]):
        """Generate aligned bridge views for each alpha in [0, 1] using a shared SRD endpoint."""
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

        if stacked:
            endpoint_bchw = self._transform_batch_endpoint(images)
            src_f = images.float()
            views = []
            for alpha in alphas:
                if alpha == 1.0:
                    views.append(images.clone())
                elif alpha == 0.0:
                    views.append(endpoint_bchw.to(dtype=images.dtype))
                else:
                    blended = (alpha * src_f + (1.0 - alpha) * endpoint_bchw).clamp(0.0, 1.0)
                    views.append(blended.to(dtype=images.dtype))
            return tuple(views)

        endpoints = [
            self._transform_batch_endpoint(image.unsqueeze(0))[0]
            for image in items
        ]
        views = []
        for alpha in alphas:
            rendered = []
            for image, endpoint in zip(items, endpoints):
                if alpha == 1.0:
                    rendered.append(image.clone())
                elif alpha == 0.0:
                    rendered.append(endpoint.to(dtype=image.dtype))
                else:
                    blended = (alpha * image.float() + (1.0 - alpha) * endpoint).clamp(0.0, 1.0)
                    rendered.append(blended.to(dtype=image.dtype))
            views.append(tuple(rendered))
        return tuple(views)


__all__ = [
    "RandomMonoSRD",
    "TargetIRSpectralStats",
    "apply_mad_wavelet_denoise",
    "apply_noise_gated_dde",
    "apply_rpsd_on_mono",
    "compute_radial_log_amp",
    "detect_letterbox_masks",
    "estimate_mad_noise_hh1",
    "fit_target_ir_spectral_stats_from_paths",
    "fit_target_ir_spectral_stats_from_tensors",
    "iswt2d",
    "sample_random_mono",
    "swt2d",
]
