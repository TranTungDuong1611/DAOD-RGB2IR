"""Unit tests for per-image student photometric augmentation and Small-Patch MIC."""

import random
import pytest
import torch

from config import AugConfig, TrainingConfig
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from training.data_flow import RouteDataFlow
from training.gan_bridge import FrozenGANTranslator


class _IdentityGrayGenerator(torch.nn.Module):
    def forward(self, images):
        return images[:, :1]


def test_aug_config_defaults_and_validation():
    defaults = AugConfig()
    assert defaults.hflip_prob == 0.5
    assert defaults.blur_prob == 0.25
    assert defaults.blur_sigma_max == 1.0
    assert defaults.brightness_prob == 0.5
    assert defaults.brightness_mag == 0.2
    assert defaults.contrast_prob == 0.5
    assert defaults.contrast_mag == 0.2
    assert defaults.strong_aug is True
    assert defaults.strong_aug_erasing is False
    assert defaults.strong_aug_stage1_only is True
    assert defaults.mic_prob == 0.8
    assert defaults.mic_patch_size == 32
    assert defaults.mic_mask_ratio == 0.35

    invalid_cases = [
        {"hflip_prob": -0.1},
        {"blur_prob": 1.1},
        {"brightness_prob": float("nan")},
        {"contrast_prob": True},
        {"mic_prob": 1.5},
        {"brightness_mag": -0.1},
        {"contrast_mag": 1.2},
        {"blur_sigma_max": 0.05},
        {"mic_patch_size": 0},
        {"mic_patch_size": True},
        {"mic_patch_size": 32.0},
        {"mic_mask_ratio": -0.1},
        {"mic_mask_ratio": 1.0},
        {"strong_aug": 1},
        {"strong_aug_erasing": "yes"},
        {"strong_aug_stage1_only": "no"},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            AugConfig(**kwargs)


def test_photometric_aug_is_per_image_bounded_and_non_mutating():
    random.seed(1234)
    cfg = TrainingConfig(
        aug=AugConfig(
            hflip_prob=0.0,
            blur_prob=0.0,
            brightness_prob=1.0,
            brightness_mag=0.2,
            contrast_prob=1.0,
            contrast_mag=0.2,
            mic_prob=0.0,
        )
    )
    augmentor = StudentAugmentor(cfg)
    base = torch.linspace(0.1, 0.9, 3 * 16 * 16).reshape(1, 3, 16, 16)
    batch = base.repeat(4, 1, 1, 1)
    snapshot = batch.clone()

    out = augmentor.apply_photometric_aug(batch)
    assert out.shape == batch.shape
    assert torch.equal(batch, snapshot)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
    # Independent per-image draws should produce distinct outputs for identical inputs.
    pairwise_equal = [
        torch.allclose(out[i], out[j])
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    assert not all(pairwise_equal)


def test_photometric_aug_supports_per_image_blur_and_zero_prob_noop():
    random.seed(7)
    noop_cfg = TrainingConfig(
        aug=AugConfig(hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0, mic_prob=0.0)
    )
    images = torch.rand(2, 3, 16, 16)
    noop_out = StudentAugmentor(noop_cfg).apply_photometric_aug(images)
    assert torch.equal(noop_out, images)
    assert noop_out.data_ptr() != images.data_ptr()

    blur_cfg = TrainingConfig(
        aug=AugConfig(hflip_prob=0.0, blur_prob=1.0, brightness_prob=0.0, contrast_prob=0.0, mic_prob=0.0)
    )
    blur_out = StudentAugmentor(blur_cfg).apply_photometric_aug(images)
    assert blur_out.shape == images.shape
    assert not torch.equal(blur_out, images)


def test_mic_mask_fills_patches_with_per_channel_mean_and_respects_boundaries():
    random.seed(11)
    torch.manual_seed(11)
    cfg = TrainingConfig(
        aug=AugConfig(
            hflip_prob=0.0,
            blur_prob=0.0,
            brightness_prob=0.0,
            contrast_prob=0.0,
            mic_prob=1.0,
            mic_patch_size=32,
            mic_mask_ratio=0.35,
        )
    )
    augmentor = StudentAugmentor(cfg)
    # Use FLIR-like 512x640 images with distinct channel distributions.
    images = torch.rand(2, 3, 512, 640)
    images[:, 0] *= 0.4
    images[:, 1] = 0.3 + images[:, 1] * 0.4
    images[:, 2] = 0.6 + images[:, 2] * 0.4
    snapshot = images.clone()

    masked = augmentor.apply_mic_mask(images)
    assert masked.shape == images.shape
    assert torch.equal(images, snapshot)

    changed_masks = []
    for idx in range(2):
        diff = (masked[idx] - images[idx]).abs().amax(dim=0) > 1e-6
        changed_fraction = float(diff.float().mean().item())
        assert 0.20 <= changed_fraction <= 0.50
        changed_masks.append(diff)
        channel_means = images[idx].mean(dim=(-2, -1))
        for ch in range(3):
            torch.testing.assert_close(
                masked[idx, ch][diff],
                torch.full_like(masked[idx, ch][diff], float(channel_means[ch])),
            )
        # Unmasked pixels stay untouched.
        assert torch.equal(masked[idx][:, ~diff], images[idx][:, ~diff])

    # Independent per-image masks within the batch.
    assert not torch.equal(changed_masks[0], changed_masks[1])


def test_mic_mask_handles_non_divisible_sizes_disabled_and_never_blanks_full_image():
    random.seed(5)
    torch.manual_seed(5)
    images = torch.rand(2, 3, 50, 70)

    # Disabled when mic_prob == 0 or mic_mask_ratio == 0.
    for kwargs in ({"mic_prob": 0.0, "mic_mask_ratio": 0.35}, {"mic_prob": 1.0, "mic_mask_ratio": 0.0}):
        out = StudentAugmentor(TrainingConfig(aug=AugConfig(**kwargs))).apply_mic_mask(images)
        assert torch.equal(out, images)

    # Non-divisible 50x70 with patch_size=32 -> 2x3 grid; extreme ratio still keeps >=1 patch unmasked.
    extreme_cfg = TrainingConfig(
        aug=AugConfig(mic_prob=1.0, mic_patch_size=32, mic_mask_ratio=0.999999)
    )
    out = StudentAugmentor(extreme_cfg).apply_mic_mask(images)
    for idx in range(2):
        unmasked_pixels = ((out[idx] - images[idx]).abs().amax(dim=0) <= 1e-6).sum().item()
        assert unmasked_pixels > 0

    # Single-patch image (smaller than patch_size) is left unchanged instead of blanked out.
    tiny = torch.rand(1, 3, 8, 8)
    tiny_out = StudentAugmentor(extreme_cfg).apply_mic_mask(tiny)
    assert torch.equal(tiny_out, tiny)


def test_data_flow_applies_mic_only_to_unlabeled_ir_real_student_views():
    random.seed(42)
    torch.manual_seed(42)
    cfg = TrainingConfig(
        aug=AugConfig(
            hflip_prob=0.0,
            blur_prob=0.0,
            brightness_prob=0.0,
            contrast_prob=0.0,
            strong_aug=False,
            mic_prob=1.0,
            mic_patch_size=16,
            mic_mask_ratio=0.5,
        ),
        intermediate_domain="saga",
    )
    rgb_img = torch.rand(1, 3, 64, 64)
    ir_img = torch.rand(1, 3, 64, 64)
    target = {"boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]), "labels": torch.tensor([0]), "stem": "src"}
    flow = RouteDataFlow(
        [(rgb_img, [target], ("src",))],
        [(ir_img, ("tgt",))],
        device="cpu",
        augmentor=StudentAugmentor(cfg),
        gan_translator=FrozenGANTranslator(_IdentityGrayGenerator()),
    )

    # Labeled source domains (rgb, saga, ir_gan) must NOT apply MIC.
    for domain in ("rgb", "saga", "ir_gan"):
        batch = flow.prepare(
            source_domain="rgb",
            use_gt=True,
            student_alpha=0.5,
            teacher_alpha=0.5,
            appearance_domain=domain,
        )
        assert torch.equal(batch["student_images"], batch["teacher_images"])

    # Unlabeled ir_real must keep teacher clean and mask only student.
    ir_batch = flow.prepare(
        source_domain="ir",
        use_gt=False,
        student_alpha=None,
        teacher_alpha=None,
        appearance_domain="ir_real",
    )
    assert torch.equal(ir_batch["teacher_images"], ir_img)
    assert not torch.equal(ir_batch["student_images"], ir_batch["teacher_images"])


def test_cli_parses_mic_and_stage5_defaults_and_overrides():
    default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cfg.aug.blur_prob == 0.25
    assert default_cfg.aug.brightness_prob == 0.5
    assert default_cfg.aug.contrast_prob == 0.5
    assert default_cfg.aug.mic_prob == 0.8
    assert default_cfg.aug.mic_patch_size == 32
    assert default_cfg.aug.mic_mask_ratio == 0.35
    assert default_cfg.bridge_schedule.phase_ratios[2] == (3, 0, 6, 1)
    assert default_cfg.bridge_schedule.phase_ratios[3] == (2, 0, 6, 2)
    assert default_cfg.bridge_schedule.phase_ratios[4] == (2, 0, 4, 4)
    assert default_cfg.loss.feature_consistency_stage5_scale == 0.5

    custom_cfg = build_training_config(parse_args([
        "--data_root", "synthetic",
        "--blur-prob", "0.1",
        "--mic-prob", "0.6",
        "--mic-patch-size", "16",
        "--mic-mask-ratio", "0.25",
        "--feature-consistency-stage5-scale", "0.25",
    ]))
    assert custom_cfg.aug.blur_prob == 0.1
    assert custom_cfg.aug.mic_prob == 0.6
    assert custom_cfg.aug.mic_patch_size == 16
    assert custom_cfg.aug.mic_mask_ratio == 0.25
    assert custom_cfg.loss.feature_consistency_stage5_scale == 0.25


def test_strong_aug_bounds_grayscale_clone_safety_and_erasing_controls():
    random.seed(123)
    torch.manual_seed(123)
    cfg = TrainingConfig(aug=AugConfig(strong_aug=True, strong_aug_erasing=True))
    augmentor = StudentAugmentor(cfg)
    # Force grayscale (p=1.0) + erasing to verify cloned view prevents in-place view RuntimeError.
    from torchvision import transforms as T
    augmentor._strong_grayscale = T.RandomGrayscale(p=1.0)
    augmentor._strong_erasing_stages = ((1.0, (0.05, 0.2), (0.5, 2.0)),)

    images = torch.rand(2, 3, 64, 64)
    snapshot = images.clone()
    out = augmentor.apply_strong_aug(images, include_erasing=True)
    assert out.shape == images.shape
    assert torch.equal(images, snapshot)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
    assert not torch.equal(out, images)

    # Tiny images should not crash GaussianBlur or RandomErasing.
    tiny = torch.rand(1, 3, 2, 4)
    tiny_out = augmentor.apply_strong_aug(tiny, include_erasing=True)
    assert tiny_out.shape == tiny.shape
    assert float(tiny_out.min()) >= 0.0 and float(tiny_out.max()) <= 1.0

    # CLI flags toggle strong_aug, strong_aug_erasing, and strong_aug_stage1_only cleanly.
    default_cli = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cli.aug.strong_aug is True
    assert default_cli.aug.strong_aug_erasing is False
    assert default_cli.aug.strong_aug_stage1_only is True

    enabled_erasing_cli = build_training_config(parse_args([
        "--data_root", "synthetic", "--strong-aug-erasing",
    ]))
    assert enabled_erasing_cli.aug.strong_aug_erasing is True

    disabled_cli = build_training_config(parse_args([
        "--data_root", "synthetic", "--no-strong-aug", "--no-strong-aug-erasing",
        "--strong-aug-all-stages",
    ]))
    assert disabled_cli.aug.strong_aug is False
    assert disabled_cli.aug.strong_aug_erasing is False
    assert disabled_cli.aug.strong_aug_stage1_only is False


def test_data_flow_strong_aug_respects_erasing_flag_and_mic_no_double_mask():
    from unittest import mock

    rgb_img = torch.rand(1, 3, 64, 64)
    ir_img = torch.rand(1, 3, 64, 64)
    target = {"boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]), "labels": torch.tensor([0]), "stem": "src"}

    # With strong_aug=True, strong_aug_erasing=True, mic_prob=0.8:
    # rgb gets include_erasing=True; ir_real gets include_erasing=False (no double-masking).
    cfg = TrainingConfig(
        aug=AugConfig(hflip_prob=0.0, strong_aug=True, strong_aug_erasing=True, mic_prob=0.8),
        intermediate_domain="saga",
    )
    augmentor = StudentAugmentor(cfg)
    flow = RouteDataFlow(
        [(rgb_img, [target], ("src",))],
        [(ir_img, ("tgt",))],
        device="cpu",
        augmentor=augmentor,
        gan_translator=FrozenGANTranslator(_IdentityGrayGenerator()),
    )
    with mock.patch.object(augmentor, "apply_strong_aug", wraps=augmentor.apply_strong_aug) as spy:
        flow.prepare(source_domain="rgb", use_gt=True, student_alpha=1.0, teacher_alpha=1.0, appearance_domain="rgb")
        assert spy.call_args.kwargs["include_erasing"] is True
        flow.prepare(source_domain="ir", use_gt=False, student_alpha=None, teacher_alpha=None, appearance_domain="ir_real")
        assert spy.call_args.kwargs["include_erasing"] is False

    # With strong_aug_erasing=False: rgb also skips RandomErasing.
    cfg_no_erase = TrainingConfig(
        aug=AugConfig(hflip_prob=0.0, strong_aug=True, strong_aug_erasing=False, mic_prob=0.0),
        intermediate_domain="saga",
    )
    aug2 = StudentAugmentor(cfg_no_erase)
    flow2 = RouteDataFlow(
        [(rgb_img, [target], ("src",))],
        [(ir_img, ("tgt",))],
        device="cpu",
        augmentor=aug2,
        gan_translator=FrozenGANTranslator(_IdentityGrayGenerator()),
    )
    with mock.patch.object(aug2, "apply_strong_aug", wraps=aug2.apply_strong_aug) as spy2:
        flow2.prepare(source_domain="rgb", use_gt=True, student_alpha=1.0, teacher_alpha=1.0, appearance_domain="rgb")
        assert spy2.call_args.kwargs["include_erasing"] is False
        flow2.prepare(source_domain="ir", use_gt=False, student_alpha=None, teacher_alpha=None, appearance_domain="ir_real")
        assert spy2.call_args.kwargs["include_erasing"] is False
