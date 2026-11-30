"""Load and execute frozen RGB-to-IR GAN translation."""

import os
from pathlib import Path
import pickle
import tempfile
import types
import zipfile

import torch
from torch import nn
from torch.nn import functional as F

from models.cyclegan_generator import CycleGANGenerator


class FrozenGANTranslator(nn.Module):
    """Translate [B,3,H,W] RGB in [0,1] without changing detector coordinates."""

    def __init__(self, generator: nn.Module):
        super().__init__()
        self.generator = generator
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # The translator remains inference-only even if an owning module trains.
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        if (not isinstance(images, torch.Tensor) or images.ndim != 4
                or images.shape[1] != 3 or any(size == 0 for size in images.shape)
                or not images.is_floating_point() or not bool(torch.isfinite(images).all())
                or bool((images < 0).any()) or bool((images > 1).any())):
            raise ValueError("GAN input must be a finite nonempty float [B,3,H,W] tensor in [0,1]")
        height, width = images.shape[-2:]
        pad_h = max(8, (height + 3) // 4 * 4) - height
        pad_w = max(8, (width + 3) // 4 * 4) - width
        outputs = []
        # One image at a time bounds generator activations independently of batch size.
        for image in images.split(1):
            gan_input = F.pad(image * 2 - 1, (0, pad_w, 0, pad_h), mode="replicate")
            output = self.generator(gan_input)
            if (not isinstance(output, torch.Tensor)
                    or output.shape != (1, 1, height + pad_h, width + pad_w)
                    or output.device != images.device or not bool(torch.isfinite(output).all())
                    or bool((output.abs() > 1.00001).any())):
                raise ValueError("GAN output must be finite [1,1,H,W] in [-1,1] at the padded input size")
            thermal = ((output[:, :, :height, :width] + 1) * 0.5).clamp(0, 1)
            outputs.append(thermal.repeat(1, 3, 1, 1))
        return torch.cat(outputs, dim=0)


def is_valid_gan_checkpoint_path(checkpoint: str | Path) -> bool:
    """Accept standard .pth/.pt files as well as Kaggle auto-unpacked checkpoint directories."""
    path = Path(checkpoint)
    if path.is_file():
        return True
    if path.is_dir():
        if any(path.rglob("data.pkl")):
            return True
        if any(c.is_file() for c in path.rglob("*.pth")) or any(c.is_file() for c in path.rglob("*.pt")):
            return True
    return False


class _CrossOSUnpickler(pickle.Unpickler):
    def find_class(self, mod_name: str, name: str):
        if mod_name == "pathlib" and name in ("PosixPath", "WindowsPath"):
            return Path
        return super().find_class(mod_name, name)


def _torch_load_checkpoint(file_path: Path):
    """Prefer weights_only=True; fall back for resume dicts (e.g. F-LSeSim flsesim_resume_latest.pth)."""
    try:
        return torch.load(file_path, map_location="cpu", weights_only=True)
    except Exception:
        safe_pickle = types.SimpleNamespace(**{k: getattr(pickle, k) for k in dir(pickle)})
        safe_pickle.Unpickler = _CrossOSUnpickler
        return torch.load(file_path, map_location="cpu", weights_only=False, pickle_module=safe_pickle)


def _load_raw_checkpoint(path: Path):
    if path.is_file():
        return _torch_load_checkpoint(path)
    if path.is_dir():
        nested = [c for c in sorted(path.rglob("*.pth")) if c.is_file()] + [
            c for c in sorted(path.rglob("*.pt")) if c.is_file()
        ]
        if nested:
            return _torch_load_checkpoint(nested[0])
        pkl_candidates = sorted(path.rglob("data.pkl"))
        if pkl_candidates:
            root = pkl_candidates[0].parent
            fd, tmp_name = tempfile.mkstemp(suffix=".pth")
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as archive:
                    for item in sorted(root.rglob("*")):
                        if item.is_file():
                            archive.write(item, "archive/" + item.relative_to(root).as_posix())
                return _torch_load_checkpoint(tmp_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()
    raise FileNotFoundError(f"GAN checkpoint not found: {path}")


def _extract_generator_state(raw):
    if isinstance(raw, dict):
        for key in ("netG", "state_dict"):
            if key in raw and isinstance(raw[key], dict):
                return raw[key]
    return raw


def load_gan_translator(checkpoint: str, device, *, generator_factory=CycleGANGenerator):
    """Load CycleGAN / F-LSeSim G_A weights, freeze the translator and move to device."""
    path = Path(checkpoint)
    raw = _load_raw_checkpoint(path)
    state = _extract_generator_state(raw)
    if not isinstance(state, dict) or not state or not all(isinstance(key, str) for key in state):
        raise ValueError("GAN checkpoint must contain a generator state dict")
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    # Discard initialization RNG consumption: loading a frozen auxiliary model
    # must not change detector initialization or augmentation randomness.
    with torch.random.fork_rng(devices=[]):
        generator = generator_factory()
    try:
        generator.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("GAN checkpoint is incompatible with the RGB(3)->IR(1) ResNet-9/instance-norm architecture") from error
    return FrozenGANTranslator(generator).to(device)
