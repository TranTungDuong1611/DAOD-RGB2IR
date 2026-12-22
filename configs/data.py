"""Dataset, loader and general augmentation settings."""

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple


SUPPORTED_DATASETS: Tuple[str, ...] = ("flir", "kaist")
DATASET_CLASS_NAMES = {
    "flir": ("person", "car", "bicycle"),
    "kaist": ("person",),
}


@dataclass
class DataConfig:
    root: str = "/home/intern/D3T/data/align"
    dataset: str = "flir"
    annotation_root: Optional[str] = None
    split_dir: Optional[str] = None
    rgb_min_area: float = 16.0
    ir_val_min_area: float = 0.0
    # LVIS Repeat Factor Sampling threshold for labeled RGB source loader (0 disables).
    rgb_rfs_threshold: float = 0.25
    # KAIST-specific D3T protocol options (ignored when dataset='flir').
    kaist_eval_nonempty_only: bool = True
    kaist_include_cyclist: bool = True
    kaist_ignore_heavy_occlusion: bool = True

    def __post_init__(self):
        if not isinstance(self.dataset, str) or self.dataset.strip().lower() not in SUPPORTED_DATASETS:
            raise ValueError(f"dataset must be one of {SUPPORTED_DATASETS}")
        self.dataset = self.dataset.strip().lower()
        for opt_name in ("annotation_root", "split_dir"):
            opt_val = getattr(self, opt_name)
            if opt_val is not None:
                if not isinstance(opt_val, str) or not opt_val.strip():
                    raise ValueError(f"{opt_name} must be None or a non-empty path string")
                setattr(self, opt_name, opt_val.strip())
        for flag_name in (
            "kaist_eval_nonempty_only",
            "kaist_include_cyclist",
            "kaist_ignore_heavy_occlusion",
        ):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be a boolean")
        for name in ("rgb_min_area", "ir_val_min_area", "rgb_rfs_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

    @property
    def class_names(self) -> Tuple[str, ...]:
        return DATASET_CLASS_NAMES[self.dataset]


@dataclass
class TrainLoaderConfig:
    batch_size: int = 4
    num_workers: int = 4
    shuffle: bool = True
    drop_last: bool = True


@dataclass
class EvalLoaderConfig:
    batch_size: int = 4
    num_workers: int = 4
    shuffle: bool = False
    seed: int = 0


@dataclass
class DataLoaderConfig:
    train: TrainLoaderConfig = field(default_factory=TrainLoaderConfig)
    eval: EvalLoaderConfig   = field(default_factory=EvalLoaderConfig)


@dataclass
class AugConfig:
    """Augmentation config for student (applied on top of DataLoader transforms)."""
    # Geometric
    hflip_prob:              float = 0.5   # horizontal flip
    # Photometric (applied independently per image in the batch)
    blur_prob:               float = 0.25
    blur_sigma_max:          float = 1.0
    brightness_prob:         float = 0.5
    brightness_mag:          float = 0.2   # ±20% brightness
    contrast_prob:           float = 0.5
    contrast_mag:            float = 0.2   # ±20% contrast
    # Small-Patch Masked Image Consistency (applied to unlabeled ir_real student views)
    mic_prob:                float = 0.8
    mic_patch_size:          int   = 32
    mic_mask_ratio:          float = 0.35

    def __post_init__(self):
        for name in (
            "hflip_prob",
            "blur_prob",
            "brightness_prob",
            "contrast_prob",
            "mic_prob",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        for name in ("brightness_mag", "contrast_mag"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if (
            isinstance(self.blur_sigma_max, bool)
            or not math.isfinite(self.blur_sigma_max)
            or self.blur_sigma_max < 0.1
        ):
            raise ValueError("blur_sigma_max must be finite and >= 0.1")
        if type(self.mic_patch_size) is not int or self.mic_patch_size < 1:
            raise ValueError("mic_patch_size must be a positive integer")
        if (
            isinstance(self.mic_mask_ratio, bool)
            or not math.isfinite(self.mic_mask_ratio)
            or not 0.0 <= self.mic_mask_ratio < 1.0
        ):
            raise ValueError("mic_mask_ratio must be finite and in [0, 1)")


__all__ = [
    'DataConfig',
    'TrainLoaderConfig',
    'EvalLoaderConfig',
    'DataLoaderConfig',
    'AugConfig',
]
