"""Unit and integration tests for Asymmetric Training-Only MFR Head and 11k schedule."""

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


def test_11k_schedule_and_mfr_defaults_and_validation():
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

    assert cfg.loss.mfr_weight == 0.2
    assert cfg.loss.mfr_target == "dual"
    assert cfg.loss.mfr_levels == ("p3", "p4", "p5")
    assert cfg.loss.mfr_mask_threshold == 0.5

    for bad in (
        {"mfr_weight": -0.1},
        {"mfr_weight": float("nan")},
        {"mfr_weight": True},
        {"mfr_target": "rgb"},
        {"mfr_levels": ()},
        {"mfr_levels": ("p3", "p3")},
        {"mfr_levels": ("p6",)},
        {"mfr_mask_threshold": 0.0},
        {"mfr_mask_threshold": 1.1},
        {"mfr_mask_threshold": True},
    ):
        with pytest.raises(ValueError):
            LossConfig(**bad)


def test_mfr_head_zero_init_identity_and_factory_behavior():
    head = MaskedFeatureReconstructor(channels=64, num_groups=32)
    for hw in ((16, 20), (8, 10), (4, 5)):
        feat = torch.randn(2, 64, *hw)
        out = head(feat)
        # Zero-init final conv guarantees exact identity mapping at initialization.
        torch.testing.assert_close(out, feat, atol=0.0, rtol=0.0)

    # Odd channel count falls back cleanly to valid GroupNorm groups.
    odd = MaskedFeatureReconstructor(channels=10, num_groups=32)
    assert odd.num_groups == 10
    torch.testing.assert_close(odd(torch.randn(1, 10, 4, 4)), torch.zeros(1, 10, 4, 4) + odd(torch.zeros(1, 10, 4, 4)), atol=1e2, rtol=1e2)

    student = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    cfg_on = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        loss=LossConfig(mfr_weight=0.2),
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

    cfg_base = TrainingConfig(workflow="rgb_baseline", loss=LossConfig(mfr_weight=0.2))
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


def test_fcos_adapter_mfr_mask_alignment_excludes_padding_regions():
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

    # Top-left quadrant mask activates top-left P3 cells only.
    quad_mask = torch.zeros(1, 1, 32, 50)
    quad_mask[:, :, :16, :25] = 1.0
    quad_pair = model.adapter.prepare_masked_feature_reconstruction(
        s_out, (t_out,), (1.0,), quad_mask, levels=("p3",), mask_threshold=0.5,
    )
    qp3 = quad_pair.masks[0][0]
    assert bool(qp3[:4, :6].all())
    assert not bool(qp3[4:, :].any())
    assert not bool(qp3[:, 7:].any())


def test_mfr_criterion_dual_and_single_teacher_cosine_and_grad_isolation():
    # Single-teacher & dual-teacher analytical cosine check.
    s = torch.zeros(1, 2, 2, 2)
    s[:, 0] = 1.0
    s.requires_grad_(True)

    t_ir = torch.zeros(1, 2, 2, 2)
    t_ir[:, 0] = 1.0  # angle 0 from student
    t_rgb = torch.zeros(1, 2, 2, 2)
    t_rgb[:, 1] = 1.0  # angle 90 deg from student

    mask = torch.tensor([[[True, False], [False, False]]])
    proj = torch.nn.Identity()
    criterion = DetectionLossCriterion()

    # IR-only: student == t_ir -> cosine distance = 0.0.
    res_ir = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s,), ((t_ir,),), (1.0,), (mask,), ("p3",)),
        proj,
    )
    torch.testing.assert_close(res_ir.losses["loss_mfr"], torch.tensor(0.0), atol=1e-6, rtol=0.0)

    # Dual-teacher equal 0.5/0.5: normalized target = (1/sqrt(2), 1/sqrt(2)) -> 1 - 1/sqrt(2).
    res_dual = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s,), ((t_ir.clone().requires_grad_(True),), (t_rgb.clone().requires_grad_(True),)), (0.5, 0.5), (mask,), ("p3",)),
        proj,
    )
    expected = 1.0 - (1.0 / (2.0 ** 0.5))
    torch.testing.assert_close(res_dual.losses["loss_mfr"], torch.tensor(expected), atol=1e-5, rtol=0.0)

    # Backprop: ONLY masked cell (0,0) gets student grad; teachers stay grad=None!
    t_ir_req = t_ir.clone().requires_grad_(True)
    t_rgb_req = t_rgb.clone().requires_grad_(True)
    s2 = s.detach().clone().requires_grad_(True)
    res_g = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s2,), ((t_ir_req,), (t_rgb_req,)), (0.5, 0.5), (mask,), ("p3",)),
        proj,
    )
    res_g.losses["loss_mfr"].backward()
    assert s2.grad[0, :, 0, 0].abs().sum() > 0
    assert s2.grad[0, :, 0, 1].abs().sum() == 0
    assert s2.grad[0, :, 1, 0].abs().sum() == 0
    assert s2.grad[0, :, 1, 1].abs().sum() == 0
    assert t_ir_req.grad is None and t_rgb_req.grad is None

    # Empty mask -> exact finite 0.0 connected to student, no NaN.
    empty_mask = torch.zeros_like(mask)
    s3 = s.detach().clone().requires_grad_(True)
    res_empty = criterion.masked_feature_reconstruction(
        MaskedFeaturePair((s3,), ((t_ir,),), (1.0,), (empty_mask,), ("p3",)),
        proj,
    )
    assert res_empty.losses["loss_mfr"].item() == 0.0
    assert res_empty.metrics["mfr_masked_cells"] == 0
    res_empty.losses["loss_mfr"].backward()
    assert s3.grad is not None and s3.grad.abs().sum() == 0


def test_step_policy_enables_mfr_only_on_ir_real_with_mic():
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
            loss=LossConfig(mfr_weight=0.2),
        )
        sched = BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters)
        for step in range(4):
            sched.get_next_domain(step)
        plan = resolve_step(cfg, sched, 4, ema_initialized=True)
        expected = 0.2 if domain == "ir_real" else 0.0
        assert plan.mfr_weight == expected
        assert plan.log_metadata(did_step=True, ema_initialized=True)["mfr_weight"] == expected

    # Zero mfr_weight OR disabled MIC disables MFR cleanly.
    ir_ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
    for loss_kw, aug_kw in (
        ({"mfr_weight": 0.0}, {}),
        ({"mfr_weight": 0.2}, {"mic_prob": 0.0}),
        ({"mfr_weight": 0.2}, {"mic_mask_ratio": 0.0}),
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
        for step in range(4):
            sched.get_next_domain(step)
        plan = resolve_step(cfg, sched, 4, ema_initialized=True)
        assert plan.mfr_weight == 0.0


def _make_real_fcos_mfr_trainer(
    domain: str,
    stage_idx: int,
    *,
    mfr_weight: float = 0.2,
    mfr_target: str = "dual",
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
            mfr_target=mfr_target,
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


def test_trainer_mfr_zero_extra_forwards_training_only_and_checkpoint_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(29)
        random.seed(29)
        trainer = _make_real_fcos_mfr_trainer("ir_real", stage_idx=2, mfr_weight=0.2, mfr_target="dual", output_dir=tmp)
        assert trainer.mfr_head is not None
        # Pure FCOS deployment parity: student and teachers have identical state_dict keys (zero MFR params!).
        assert set(trainer.student.state_dict()) == set(trainer.ir_teacher.state_dict())
        assert set(trainer.student.state_dict()) == set(trainer.rgb_teacher.state_dict())

        # Perturb teacher weights slightly so clean teacher features differ from student's masked features.
        with torch.no_grad():
            for p in trainer.ir_teacher.parameters():
                p.add_(0.05)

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
        assert logs["mfr_weight"] == 0.2
        assert logs["mfr_masked_cells"] > 0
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

        resumed = _make_real_fcos_mfr_trainer("ir_real", stage_idx=2, mfr_weight=0.2, mfr_target="dual", output_dir=tmp)
        resumed.load_checkpoint(str(Path(tmp) / "mfr_ckpt.pth"))
        for k, v in trainer.mfr_head.state_dict().items():
            torch.testing.assert_close(resumed.mfr_head.state_dict()[k], v)

    # Non-ir_real step (ir_gan): MFR stays inactive and mfr_head weights stay untouched!
    torch.manual_seed(31)
    trainer_gan = _make_real_fcos_mfr_trainer("ir_gan", stage_idx=2, mfr_weight=0.2)
    mfr_gan_before = {k: v.detach().clone() for k, v in trainer_gan.mfr_head.state_dict().items()}
    logs_gan = trainer_gan.train_one_iteration()
    assert logs_gan["mfr_weight"] == 0.0
    assert "loss_mfr" not in logs_gan
    for k, v in trainer_gan.mfr_head.state_dict().items():
        assert torch.equal(mfr_gan_before[k], v)

    # IR-only target and disabled MFR ablation both work cleanly.
    torch.manual_seed(37)
    random.seed(37)
    trainer_ir = _make_real_fcos_mfr_trainer("ir_real", stage_idx=4, mfr_weight=0.25, mfr_target="ir")
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as spy_ir:
        logs_ir = trainer_ir.train_one_iteration()
    assert spy_ir.call_count == 2
    assert logs_ir["mfr_weight"] == 0.25
    assert "loss_mfr" in logs_ir

    trainer_off = _make_real_fcos_mfr_trainer("ir_real", stage_idx=4, mfr_weight=0.0)
    assert trainer_off.mfr_head is None
    logs_off = trainer_off.train_one_iteration()
    assert logs_off["mfr_weight"] == 0.0
    assert "loss_mfr" not in logs_off


def test_cli_parses_mfr_defaults_and_overrides():
    default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cfg.total_iters == 11000
    assert default_cfg.loss.mfr_weight == 0.2
    assert default_cfg.loss.mfr_target == "dual"
    assert default_cfg.loss.mfr_levels == ("p3", "p4", "p5")
    assert default_cfg.loss.mfr_mask_threshold == 0.5

    custom_cfg = build_training_config(parse_args([
        "--data_root", "synthetic",
        "--mfr-weight", "0.15",
        "--mfr-target", "ir",
        "--mfr-levels", "p3", "p4",
        "--mfr-mask-threshold", "0.75",
    ]))
    assert custom_cfg.loss.mfr_weight == 0.15
    assert custom_cfg.loss.mfr_target == "ir"
    assert custom_cfg.loss.mfr_levels == ("p3", "p4")
    assert custom_cfg.loss.mfr_mask_threshold == 0.75
