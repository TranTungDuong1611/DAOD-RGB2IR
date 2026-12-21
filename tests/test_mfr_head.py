"""Unit and integration tests for Foreground-Guided MFR v2 Head and 11k schedule."""

import random
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch

from config import (
    AugConfig,
    BridgeScheduleConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    LossConfig,
    RandomMonoCLAHEBezierConfig,
    TeacherSchedule,
    TrainingConfig,
)
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from loss.detection_criterion import DetectionLossCriterion
from models import fcos_models
from models.detector_adapter import MaskedFeaturePair
from models.detector_wrapper import DetectorWrapper
from models.fcos_models import build_fcos_trio
from models.mfr_head import MaskedFeatureReconstructor, build_mfr_head
from optimization import build_optimizer
from scheduler import BridgeDomainScheduler
from test_fcos_adapter import build_adapter
from test_gan_bridge import FirstChannelGenerator
from trainer import CurriculumDomainAdaptationTrainer
from training.data_flow import RouteDataFlow
from training.gan_bridge import FrozenGANTranslator
from training.step_policy import resolve_step


def test_11k_schedule_and_mfr_v2_defaults_and_validation():
    cfg = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    assert cfg.total_iters == 11000
    assert cfg.bridge_schedule.phase_fractions == (0.13636, 0.31818, 0.54545, 0.81818, 1.0)
    ends = cfg.bridge_schedule.phase_ends(cfg.total_iters)
    assert ends == (1500, 3500, 6000, 9000, 11000)
    assert cfg.optimizer.warmup_iters == 1000
    assert cfg.ema.start_steps == 750
    assert cfg.distill.ir_teacher.phase4 == (0.030, 0.25)

    # Refined Small-Patch MIC defaults for FLIR 512x640.
    assert cfg.aug.mic_prob == 0.8
    assert cfg.aug.mic_patch_size == 16
    assert cfg.aug.mic_mask_ratio == 0.25

    # Foreground-guided IR-only MFR v2 defaults.
    assert cfg.loss.mfr_weight == 0.1
    assert cfg.loss.mfr_stage5_scale == 0.5
    assert cfg.loss.mfr_target == "ir"
    assert cfg.loss.mfr_levels == ("p3", "p4", "p5")
    assert cfg.loss.mfr_mask_threshold == 0.5
    assert cfg.loss.mfr_fg_threshold == 0.15
    assert cfg.loss.mfr_bg_weight == 0.0

    for bad in (
        {"mfr_weight": -0.1},
        {"mfr_weight": float("nan")},
        {"mfr_weight": True},
        {"mfr_stage5_scale": -0.1},
        {"mfr_stage5_scale": float("inf")},
        {"mfr_stage5_scale": True},
        {"mfr_target": "rgb"},
        {"mfr_levels": ()},
        {"mfr_levels": ("p3", "p3")},
        {"mfr_levels": ("p6",)},
        {"mfr_mask_threshold": 0.0},
        {"mfr_mask_threshold": 1.1},
        {"mfr_mask_threshold": True},
        {"mfr_fg_threshold": -0.05},
        {"mfr_fg_threshold": 1.0},
        {"mfr_fg_threshold": True},
        {"mfr_bg_weight": -0.1},
        {"mfr_bg_weight": 1.1},
        {"mfr_bg_weight": True},
    ):
        with pytest.raises(ValueError):
            LossConfig(**bad)


def test_mfr_head_zero_init_identity_dilated_rf_and_factory_behavior():
    head = MaskedFeatureReconstructor(channels=64, num_groups=32)
    for hw in ((16, 20), (8, 10), (4, 5)):
        feat = torch.randn(2, 64, *hw)
        out = head(feat)
        # Zero-init final conv guarantees exact identity mapping at initialization.
        torch.testing.assert_close(out, feat, atol=0.0, rtol=0.0)

    # Verify 9x9 convolutional receptive field (d=1 + d=2 + 3x3) without GroupNorm's global stats coupling.
    torch.manual_seed(0)
    rf_head = MaskedFeatureReconstructor(channels=8, num_groups=4)
    with torch.no_grad():
        rf_head.block[-1].weight.fill_(0.05)
    conv_only = torch.nn.Sequential(
        *(layer for layer in rf_head.block if not isinstance(layer, torch.nn.GroupNorm))
    )
    x = torch.randn(1, 8, 13, 13, requires_grad=True)
    y = x + conv_only(x)
    y[0, :, 6, 6].sum().backward()
    grad_map = x.grad[0].abs().sum(dim=0)
    # Radius 4 (9x9 window around center 6,6) receives gradient; radius 5 stays strictly 0.
    assert float(grad_map[6, 2]) > 0.0
    assert float(grad_map[6, 10]) > 0.0
    assert float(grad_map[2, 6]) > 0.0
    assert float(grad_map[10, 6]) > 0.0
    assert float(grad_map[6, 1]) == 0.0
    assert float(grad_map[6, 11]) == 0.0
    assert float(grad_map[1, 6]) == 0.0
    assert float(grad_map[11, 6]) == 0.0

    # Odd channel count falls back cleanly to valid GroupNorm groups.
    odd = MaskedFeatureReconstructor(channels=10, num_groups=32)
    assert odd.num_groups == 10
    z = torch.randn(1, 10, 4, 4)
    torch.testing.assert_close(odd(z), z, atol=0.0, rtol=0.0)

    student = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    cfg_on = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        loss=LossConfig(mfr_weight=0.1),
    )
    built = build_mfr_head(student, cfg_on)
    assert isinstance(built, MaskedFeatureReconstructor)
    assert built.channels == 64

    cfg_off = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        loss=LossConfig(mfr_weight=0.0),
    )
    assert build_mfr_head(student, cfg_off) is None

    cfg_base = TrainingConfig(workflow="rgb_baseline", loss=LossConfig(mfr_weight=0.1))
    assert build_mfr_head(student, cfg_base) is None


def test_apply_mic_mask_returns_exact_binary_mask_without_changing_rng():
    cfg = TrainingConfig(
        aug=AugConfig(mic_prob=1.0, mic_patch_size=16, mic_mask_ratio=0.5),
    )
    aug = StudentAugmentor(cfg)
    images = torch.rand(2, 3, 48, 64)

    random.seed(123)
    torch.manual_seed(456)
    img_only = aug.apply_mic_mask(images)

    random.seed(123)
    torch.manual_seed(456)
    img_with_mask, mask = aug.apply_mic_mask(images, return_mask=True)

    torch.testing.assert_close(img_only, img_with_mask)
    assert mask.shape == (2, 1, 48, 64)
    assert mask.dtype == torch.float32
    assert set(mask.unique().tolist()).issubset({0.0, 1.0})
    assert mask.sum() > 0

    for b in range(2):
        m = mask[b, 0].bool()
        unmasked_diff = (img_with_mask[b][:, ~m] - images[b][:, ~m]).abs().max()
        assert float(unmasked_diff) == 0.0
        mean_val = images[b].mean(dim=(-2, -1), keepdim=True)
        expected_fill = mean_val.expand_as(images[b])[:, m]
        torch.testing.assert_close(img_with_mask[b][:, m], expected_fill)

    cfg_zero = TrainingConfig(aug=AugConfig(mic_prob=0.0))
    _, zero_mask = StudentAugmentor(cfg_zero).apply_mic_mask(images, return_mask=True)
    assert float(zero_mask.sum()) == 0.0


def test_fcos_adapter_mfr_mask_and_fg_score_alignment_excludes_padding_and_dilates():
    # Image 32x50 resized to 64x100 -> FCOS pads width to 128 (cols 100..127 are padding!).
    # P3 (stride 8) has width 16: cols 0..11 fully inside image (0..96), col 12 half (96..104),
    # cols 13..15 strictly padding (104..128) -> MUST stay False even when full image is masked!
    model = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    images = torch.rand(1, 3, 32, 50)
    s_out = model.raw(images, sample_ids=("ir_0",), resize_short_edge=64)
    with torch.no_grad():
        t_out = model.raw(images, sample_ids=("ir_0",), resize_short_edge=64)

    full_mask = torch.ones(1, 1, 32, 50)
    pair = model.adapter.prepare_masked_feature_reconstruction(
        s_out, (t_out,), (1.0,), full_mask, levels=("p3", "p4", "p5"), mask_threshold=0.5,
    )
    p3_mask = pair.masks[0][0]  # [8, 16]
    assert p3_mask.shape == (8, 16)
    assert bool(p3_mask[:, :12].all())
    assert not bool(p3_mask[:, 13:].any())

    # Foreground guidance maps are returned for every configured level, detached in [0, 1],
    # and strictly zero in interior padding columns (>=14 on P3 after 3x3 dilation from col 12).
    assert pair.fg_scores is not None and len(pair.fg_scores) == 3
    for fg, feat in zip(pair.fg_scores, pair.student):
        assert fg.shape == (feat.shape[0], feat.shape[2], feat.shape[3])
        assert not fg.requires_grad
        assert float(fg.min()) >= 0.0 and float(fg.max()) <= 1.0
    assert float(pair.fg_scores[0][0, :, 14:].max()) == 0.0

    # Verify 3x3 spatial dilation propagates a single P3 hotspot to its 8 neighbors.
    cls_hot = torch.full_like(t_out.context.raw_head_outputs["cls_logits"], -20.0)
    qual_hot = torch.full_like(t_out.context.raw_head_outputs["quality_logits"], -20.0)
    # P3 cell (3, 4) -> linear index 3 * 16 + 4 = 52.
    cls_hot[0, 3 * 16 + 4, 0] = 20.0
    qual_hot[0, 3 * 16 + 4, 0] = 20.0
    # Also place a bogus activation deep inside padding col 15 -> must be zeroed!
    cls_hot[0, 3 * 16 + 15, 0] = 20.0
    qual_hot[0, 3 * 16 + 15, 0] = 20.0
    t_out_hot = type(t_out)(
        t_out.predictions,
        context=type(t_out.context)(
            **{
                **t_out.context.__dict__,
                "raw_head_outputs": {
                    **t_out.context.raw_head_outputs,
                    "cls_logits": cls_hot,
                    "quality_logits": qual_hot,
                },
            }
        ),
        sample_ids=t_out.sample_ids,
    )
    hot_pair = model.adapter.prepare_masked_feature_reconstruction(
        s_out, (t_out_hot,), (1.0,), full_mask, levels=("p3",), mask_threshold=0.5,
    )
    fg_p3 = hot_pair.fg_scores[0][0]
    assert bool((fg_p3[2:5, 3:6] > 0.99).all())
    assert float(fg_p3[0, 0]) < 1e-3
    assert float(fg_p3[:, 14:].max()) == 0.0


def test_mfr_criterion_foreground_guided_weighting_bg_suppression_and_grad_isolation():
    criterion = DetectionLossCriterion()
    proj = torch.nn.Identity()

    # Cell (0,0): angle 90 deg (cos_dist = 1.0), fg_score = 0.8 (high-conf object)
    # Cell (0,1): angle 0 deg  (cos_dist = 0.0), fg_score = 0.2 (dim object >= 0.15)
    # Cell (1,0): angle 180 deg (cos_dist = 2.0), fg_score = 0.05 (empty background < 0.15)
    # Cell (1,1): unmasked
    s = torch.zeros(1, 2, 2, 2)
    s[0, :, 0, 0] = torch.tensor([1.0, 0.0])
    s[0, :, 0, 1] = torch.tensor([1.0, 0.0])
    s[0, :, 1, 0] = torch.tensor([-1.0, 0.0])
    s[0, :, 1, 1] = torch.tensor([1.0, 0.0])
    s.requires_grad_(True)

    t_ir = torch.zeros(1, 2, 2, 2)
    t_ir[0, :, 0, 0] = torch.tensor([0.0, 1.0])  # cos_dist = 1.0
    t_ir[0, :, 0, 1] = torch.tensor([1.0, 0.0])  # cos_dist = 0.0
    t_ir[0, :, 1, 0] = torch.tensor([1.0, 0.0])  # cos_dist = 2.0
    t_ir[0, :, 1, 1] = torch.tensor([0.0, 1.0])

    mask = torch.tensor([[[True, True], [True, False]]])
    fg_scores = torch.tensor([[[0.8, 0.2], [0.05, 0.9]]])

    # Pure foreground mode (bg_weight=0.0): expected = (0.8*1.0 + 0.2*0.0) / (0.8 + 0.2) = 0.8.
    # Background cell (1,0) MUST NOT contribute or receive any gradient!
    t_ir_req = t_ir.clone().requires_grad_(True)
    res_fg = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s,), ((t_ir_req,),), (1.0,), (mask,), ("p3",), fg_scores=(fg_scores,)),
        proj,
        fg_threshold=0.15,
        bg_weight=0.0,
    )
    torch.testing.assert_close(res_fg.losses["loss_mfr"], torch.tensor(0.8), atol=1e-5, rtol=0.0)
    assert res_fg.metrics["mfr_masked_cells"] == 3
    assert res_fg.metrics["mfr_fg_cells"] == 2
    res_fg.losses["loss_mfr"].backward()
    assert s.grad[0, :, 0, 0].abs().sum() > 0
    assert s.grad[0, :, 1, 0].abs().sum() == 0  # background suppressed!
    assert s.grad[0, :, 1, 1].abs().sum() == 0  # unmasked!
    assert t_ir_req.grad is None

    # Bounded bg_weight=0.1 on mixed fg+bg: expected = (0.8 + 0.1 * 2.0) / (1.0 + 0.1) = 1.0 / 1.1.
    s_bg = s.detach().clone().requires_grad_(True)
    res_mix = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s_bg,), ((t_ir,),), (1.0,), (mask,), ("p3",), fg_scores=(fg_scores,)),
        proj,
        fg_threshold=0.15,
        bg_weight=0.1,
    )
    torch.testing.assert_close(
        res_mix.losses["loss_mfr"], torch.tensor((0.8 + 0.1 * 2.0) / 1.1), atol=1e-5, rtol=0.0
    )

    # Multi-level check: empty-fg P5 MUST NOT dilute active-fg P3, and bg-only level NEVER blows up to 1.0!
    fg_p5_empty = torch.full((1, 2, 2), 0.02)
    s_p3 = s.detach().clone().requires_grad_(True)
    s_p5 = s.detach().clone().requires_grad_(True)
    res_multi_fg = criterion.masked_feature_reconstruction(
        MaskedFeaturePair(
            (s_p3, s_p5),
            ((t_ir, t_ir),),
            (1.0,),
            (mask, mask),
            ("p3", "p5"),
            fg_scores=(fg_scores, fg_p5_empty),
        ),
        proj,
        fg_threshold=0.15,
        bg_weight=0.0,
    )
    torch.testing.assert_close(res_multi_fg.losses["loss_mfr"], torch.tensor(0.8), atol=1e-5, rtol=0.0)
    assert res_multi_fg.metrics["mfr_fg_cells_p3"] == 2
    assert res_multi_fg.metrics["mfr_fg_cells_p5"] == 0

    # All levels empty-fg with bg_weight=0.05 -> strictly (0.05 / 1.05) * bg_mean (NOT 1.0 * bg_mean!).
    s_only_bg = s.detach().clone().requires_grad_(True)
    res_bg_only = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s_only_bg,), ((t_ir,),), (1.0,), (mask,), ("p5",), fg_scores=(fg_p5_empty,)),
        proj,
        fg_threshold=0.15,
        bg_weight=0.05,
    )
    expected_bg_mean = (1.0 + 0.0 + 2.0) / 3.0
    torch.testing.assert_close(
        res_bg_only.losses["loss_mfr"],
        torch.tensor((0.05 / 1.05) * expected_bg_mean),
        atol=1e-5,
        rtol=0.0,
    )

    # All levels empty-fg with bg_weight=0.0 -> exact finite 0.0 connected to student.
    s_zero = s.detach().clone().requires_grad_(True)
    res_zero = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s_zero,), ((t_ir,),), (1.0,), (mask,), ("p5",), fg_scores=(fg_p5_empty,)),
        proj,
        fg_threshold=0.15,
        bg_weight=0.0,
    )
    assert res_zero.losses["loss_mfr"].item() == 0.0
    res_zero.losses["loss_mfr"].backward()
    assert s_zero.grad is not None and s_zero.grad.abs().sum() == 0

    # Dual-teacher fallback without fg_scores still computes analytical convex target cosine cleanly.
    s_d = torch.zeros(1, 2, 2, 2)
    s_d[:, 0] = 1.0
    s_d.requires_grad_(True)
    t1 = torch.zeros(1, 2, 2, 2)
    t1[:, 0] = 1.0
    t2 = torch.zeros(1, 2, 2, 2)
    t2[:, 1] = 1.0
    single_mask = torch.tensor([[[True, False], [False, False]]])
    res_dual = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s_d,), ((t1,), (t2,)), (0.5, 0.5), (single_mask,), ("p3",)),
        proj,
    )
    torch.testing.assert_close(
        res_dual.losses["loss_mfr"], torch.tensor(1.0 - (1.0 / (2.0 ** 0.5))), atol=1e-5, rtol=0.0
    )


def test_step_policy_enables_mfr_only_on_ir_real_and_decays_in_stage5():
    for domain in ("rgb", "saga", "ir_gan", "ir_real"):
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        cfg = TrainingConfig(
            workflow="gan_bridge",
            total_iters=10,
            gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
            bridge_schedule=BridgeScheduleConfig(
                phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
            loss=LossConfig(mfr_weight=0.1, mfr_stage5_scale=0.5),
        )
        sched = BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters)
        for step in range(4):
            sched.get_next_domain(step)
        plan_s3 = resolve_step(cfg, sched, 4, ema_initialized=True)
        expected_s3 = 0.1 if domain == "ir_real" else 0.0
        assert plan_s3.mfr_weight == pytest.approx(expected_s3)
        assert plan_s3.log_metadata(did_step=True, ema_initialized=True)["mfr_weight"] == pytest.approx(expected_s3)

        # Advance into Stage 5 (step 8) -> MFR weight halves cleanly on ir_real!
        for step in range(5, 8):
            sched.get_next_domain(step)
        plan_s5 = resolve_step(cfg, sched, 8, ema_initialized=True)
        expected_s5 = 0.05 if domain == "ir_real" else 0.0
        assert plan_s5.mfr_weight == pytest.approx(expected_s5)

    # Zero mfr_weight, zero stage5 scale (in stage 5), or disabled MIC disables MFR cleanly.
    ir_ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
    for step, loss_kw, aug_kw in (
        (4, {"mfr_weight": 0.0}, {}),
        (8, {"mfr_weight": 0.1, "mfr_stage5_scale": 0.0}, {}),
        (4, {"mfr_weight": 0.1}, {"mic_prob": 0.0}),
        (4, {"mfr_weight": 0.1}, {"mic_mask_ratio": 0.0}),
    ):
        cfg = TrainingConfig(
            workflow="gan_bridge",
            total_iters=10,
            gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
            bridge_schedule=BridgeScheduleConfig(
                phase_ratios=ir_ratios,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
            loss=LossConfig(**loss_kw),
            aug=AugConfig(**aug_kw),
        )
        sched = BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters)
        for s in range(step):
            sched.get_next_domain(s)
        plan = resolve_step(cfg, sched, step, ema_initialized=True)
        assert plan.mfr_weight == 0.0


def _make_real_fcos_mfr_trainer(
    domain: str,
    stage_idx: int,
    *,
    mfr_weight: float = 0.1,
    mfr_stage5_scale: float = 0.5,
    mfr_target: str = "ir",
    mfr_fg_threshold: float = 0.15,
    mfr_bg_weight: float = 0.0,
    output_dir: str = "outputs",
):
    row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    schedule = TeacherSchedule(phase1=(1.0, 0.0), phase2=(1.0, 0.0), phase3=(1.0, 0.0), phase4=(1.0, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        output_dir=output_dir,
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
        loss=LossConfig(
            color_consistency_weight=0.5,
            gan_feature_consistency_weight=0.25,
            mfr_weight=mfr_weight,
            mfr_stage5_scale=mfr_stage5_scale,
            mfr_target=mfr_target,
            mfr_fg_threshold=mfr_fg_threshold,
            mfr_bg_weight=mfr_bg_weight,
        ),
        randommono_clahe_bezier=RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=0.0, clahe_strength=0.0, bezier_prob=0.0,
        ),
        aug=AugConfig(
            hflip_prob=0.0,
            blur_prob=0.0,
            brightness_prob=0.0,
            contrast_prob=0.0,
            mic_prob=1.0,
            mic_patch_size=16,
            mic_mask_ratio=0.5,
        ),
    )
    config.distill.rgb_teacher = schedule
    config.distill.ir_teacher = schedule
    student = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
        student, rgb_teacher, ir_teacher = build_fcos_trio(config)
    mfr_head = build_mfr_head(student, config)
    optimizer = build_optimizer(student, config, extra_modules=() if mfr_head is None else (mfr_head,))
    rgb_images = torch.rand(1, 3, 32, 48)
    ir_images = torch.rand(1, 3, 32, 48)
    targets = [{"boxes": torch.tensor([[4.0, 4.0, 22.0, 24.0]]), "labels": torch.tensor([0]), "stem": "src"}]
    data_flow = RouteDataFlow(
        [(rgb_images, targets, ("src",))],
        [(ir_images, ("tgt",))],
        device="cpu",
        augmentor=StudentAugmentor(config),
        gan_translator=FrozenGANTranslator(FirstChannelGenerator()),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    target_step = stage_idx * 2
    for step in range(target_step):
        scheduler.get_next_domain(step)
    trainer = CurriculumDomainAdaptationTrainer(
        student=student,
        rgb_teacher=rgb_teacher,
        ir_teacher=ir_teacher,
        optimizer=optimizer,
        config=config,
        data_flow=data_flow,
        scheduler=scheduler,
        mfr_head=mfr_head,
    )
    trainer.global_step = target_step
    trainer.ema_initialized = stage_idx >= 1
    return trainer


def test_trainer_mfr_v2_zero_extra_forwards_fg_guided_and_checkpoint_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(29)
        random.seed(29)
        trainer = _make_real_fcos_mfr_trainer(
            "ir_real", stage_idx=2, mfr_weight=0.1, mfr_target="ir", mfr_fg_threshold=0.15, output_dir=tmp
        )
        assert trainer.mfr_head is not None
        # Pure FCOS deployment parity: student and teachers have identical state_dict keys (zero MFR params!).
        assert set(trainer.student.state_dict()) == set(trainer.ir_teacher.state_dict())
        assert set(trainer.student.state_dict()) == set(trainer.rgb_teacher.state_dict())

        # Simulate a warmed-up IR teacher producing foreground detections >= 0.15 and distinct features.
        with torch.no_grad():
            for p in trainer.ir_teacher.parameters():
                p.add_(0.05)
            trainer.ir_teacher.adapter.detector.head.classification_head.cls_logits.bias.fill_(0.0)

        mfr_before = {k: v.detach().clone() for k, v in trainer.mfr_head.state_dict().items()}
        with (
            mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as spy_raw,
            mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as spy_teacher,
        ):
            logs = trainer.train_one_iteration()

        # 0 extra backbone/FPN forwards: 1 student + 2 teachers (shared with Dual-Teacher KD).
        assert spy_raw.call_count == 1
        assert spy_teacher.call_count == 2
        assert logs["domain"] == "ir_real"
        assert logs["mfr_weight"] == pytest.approx(0.1)
        assert logs["mfr_masked_cells"] > 0
        assert logs["mfr_fg_cells"] > 0
        assert logs["loss_mfr"] > 0.0
        assert torch.isfinite(torch.tensor(logs["total_loss"]))
        assert trainer.ema_updates == {"rgb": 0, "ir": 1}
        assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
        assert all(p.grad is None for p in trainer.ir_teacher.parameters())
        # Final conv of MFR head receives gradient and updates on ir_real!
        assert any(
            not torch.equal(mfr_before[k], v)
            for k, v in trainer.mfr_head.state_dict().items()
            if k.endswith("weight") or k.endswith("bias")
        )

        # Checkpoint save/load persists mfr_head while keeping student/teacher pure FCOS.
        trainer.save_checkpoint("mfr_ckpt.pth")
        saved = torch.load(Path(tmp) / "mfr_ckpt.pth", map_location="cpu", weights_only=False)
        assert "mfr_head" in saved and saved["mfr_head"] is not None
        assert set(saved["ir_teacher"]) == set(trainer.ir_teacher.state_dict())

        resumed = _make_real_fcos_mfr_trainer(
            "ir_real", stage_idx=2, mfr_weight=0.1, mfr_target="ir", output_dir=tmp
        )
        resumed.load_checkpoint(str(Path(tmp) / "mfr_ckpt.pth"))
        for k, v in trainer.mfr_head.state_dict().items():
            torch.testing.assert_close(resumed.mfr_head.state_dict()[k], v)

    # Low-confidence (background-only) teacher safely yields 0 fg cells and finite 0.0 MFR loss.
    torch.manual_seed(41)
    random.seed(41)
    trainer_bg = _make_real_fcos_mfr_trainer("ir_real", stage_idx=4, mfr_weight=0.1, mfr_stage5_scale=0.5)
    logs_bg = trainer_bg.train_one_iteration()
    assert logs_bg["mfr_weight"] == pytest.approx(0.05)
    assert logs_bg["mfr_fg_cells"] == 0
    assert logs_bg["loss_mfr"] == 0.0
    assert torch.isfinite(torch.tensor(logs_bg["total_loss"]))

    # Non-ir_real step (ir_gan): MFR stays inactive and mfr_head weights stay untouched!
    torch.manual_seed(31)
    trainer_gan = _make_real_fcos_mfr_trainer("ir_gan", stage_idx=2, mfr_weight=0.1)
    mfr_gan_before = {k: v.detach().clone() for k, v in trainer_gan.mfr_head.state_dict().items()}
    logs_gan = trainer_gan.train_one_iteration()
    assert logs_gan["mfr_weight"] == 0.0
    assert "loss_mfr" not in logs_gan
    for k, v in trainer_gan.mfr_head.state_dict().items():
        assert torch.equal(mfr_gan_before[k], v)

    # Dual-target ablation and disabled MFR both work cleanly.
    torch.manual_seed(37)
    random.seed(37)
    trainer_dual = _make_real_fcos_mfr_trainer(
        "ir_real", stage_idx=4, mfr_weight=0.2, mfr_stage5_scale=0.5, mfr_target="dual", mfr_bg_weight=0.05
    )
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as spy_dual:
        logs_dual = trainer_dual.train_one_iteration()
    assert spy_dual.call_count == 2
    assert logs_dual["mfr_weight"] == pytest.approx(0.1)
    assert "loss_mfr" in logs_dual

    trainer_off = _make_real_fcos_mfr_trainer("ir_real", stage_idx=4, mfr_weight=0.0)
    assert trainer_off.mfr_head is None
    logs_off = trainer_off.train_one_iteration()
    assert logs_off["mfr_weight"] == 0.0
    assert "loss_mfr" not in logs_off


def test_cli_parses_mfr_v2_defaults_and_overrides():
    default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cfg.total_iters == 11000
    assert default_cfg.loss.mfr_weight == 0.1
    assert default_cfg.loss.mfr_stage5_scale == 0.5
    assert default_cfg.loss.mfr_target == "ir"
    assert default_cfg.loss.mfr_levels == ("p3", "p4", "p5")
    assert default_cfg.loss.mfr_mask_threshold == 0.5
    assert default_cfg.loss.mfr_fg_threshold == 0.15
    assert default_cfg.loss.mfr_bg_weight == 0.0
    assert default_cfg.aug.mic_patch_size == 16
    assert default_cfg.aug.mic_mask_ratio == 0.25

    custom_cfg = build_training_config(parse_args([
        "--data_root", "synthetic",
        "--mfr-weight", "0.15",
        "--mfr-stage5-scale", "0.25",
        "--mfr-target", "dual",
        "--mfr-levels", "p3", "p4",
        "--mfr-mask-threshold", "0.75",
        "--mfr-fg-threshold", "0.2",
        "--mfr-bg-weight", "0.05",
    ]))
    assert custom_cfg.loss.mfr_weight == 0.15
    assert custom_cfg.loss.mfr_stage5_scale == 0.25
    assert custom_cfg.loss.mfr_target == "dual"
    assert custom_cfg.loss.mfr_levels == ("p3", "p4")
    assert custom_cfg.loss.mfr_mask_threshold == 0.75
    assert custom_cfg.loss.mfr_fg_threshold == 0.2
    assert custom_cfg.loss.mfr_bg_weight == 0.05
