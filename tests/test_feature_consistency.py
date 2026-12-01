"""Exercise P3-P5 object feature consistency across criterion, policy, and 5-stage GAN bridge."""

from dataclasses import replace
from unittest import mock

import pytest
import torch

from config import (
    AugConfig,
    BridgeScheduleConfig,
    CurriculumConfig,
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
from models.detector_adapter import ObjectFeaturePair
from models.detector_wrapper import DetectorWrapper
from models.fcos_models import build_fcos_trio
from scheduler import BridgeDomainScheduler, CurriculumScheduler
from test_fcos_adapter import build_adapter
from test_gan_bridge import FirstChannelGenerator
from trainer import CurriculumDomainAdaptationTrainer
from training.data_flow import RouteDataFlow
from training.gan_bridge import FrozenGANTranslator
from training.step_policy import resolve_step


def feature_pair(*, empty=False):
    student, teacher = [], []
    for size in (8, 4, 2):
        s = torch.zeros(1, 2, size, size)
        t = torch.zeros_like(s)
        s[:, 0] = 1
        t[:, 1] = 1
        student.append(s.requires_grad_())
        teacher.append(t.requires_grad_())
    return ObjectFeaturePair(
        tuple(student),
        tuple(teacher),
        ({"boxes": torch.empty(0, 4) if empty else torch.tensor([[0.0, 0.0, 64.0, 64.0]])},),
        (1 / 8, 1 / 16, 1 / 32),
        ("p3", "p4", "p5"),
    )


def test_criterion_averages_levels_and_backpropagates_only_to_student():
    pair = feature_pair()
    result = DetectionLossCriterion().color_consistency(pair, level_weights=(1, 1, 1))
    loss = result.losses["loss_color_consistency"]
    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert set(result.metrics) == {"color_loss_p3", "color_loss_p4", "color_loss_p5", "color_objects"}
    loss.backward()
    for student, teacher in zip(pair.student, pair.teacher):
        assert student.grad is not None and student.grad.abs().sum() > 0
        assert teacher.grad is None


def test_criterion_uses_normalized_level_weights_and_object_embeddings():
    pair = feature_pair()
    teacher = (pair.teacher[0], pair.student[1].detach() * 7, pair.teacher[2])
    result = DetectionLossCriterion().color_consistency(replace(pair, teacher=teacher), level_weights=(1, 2, 3))
    torch.testing.assert_close(result.losses["loss_color_consistency"], torch.tensor(2 / 3))


def test_no_valid_objects_produces_finite_zero_with_student_gradient():
    pair = feature_pair(empty=True)
    result = DetectionLossCriterion().color_consistency(pair, level_weights=(1, 1, 1))
    loss = result.losses["loss_color_consistency"]
    assert loss.item() == 0.0
    loss.backward()
    assert all(feature.grad is not None for feature in pair.student)
    assert all(feature.grad is None for feature in pair.teacher)


@pytest.mark.parametrize("kwargs", [
    {"color_consistency_weight": -1},
    {"color_consistency_weight": float("nan")},
    {"color_consistency_weight": True},
    {"gan_feature_consistency_weight": -0.1},
    {"gan_feature_consistency_weight": float("inf")},
    {"gan_feature_consistency_weight": False},
    {"feature_consistency_stage5_scale": -0.5},
    {"feature_consistency_stage5_scale": float("nan")},
    {"feature_consistency_stage5_scale": True},
    {"color_consistency_levels": ("p3", "p3")},
    {"color_consistency_levels": ("p6",)},
    {"color_consistency_level_weights": (1, 1)},
    {"color_consistency_level_weights": (0, 0, 0)},
    {"color_consistency_level_weights": (1, float("inf"), 1)},
])
def test_loss_config_rejects_invalid_feature_consistency_settings(kwargs):
    with pytest.raises(ValueError):
        LossConfig(**kwargs)


def test_fcos_adapter_prepares_aligned_p3_p5_and_rejects_mismatch():
    model = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    images = torch.rand(1, 3, 32, 48)
    targets = [{"boxes": torch.tensor([[3.0, 4.0, 20.0, 25.0]]), "labels": torch.tensor([0])}]
    student_output = model.raw(images, targets, sample_ids=("a",), resize_short_edge=64)
    with torch.no_grad():
        teacher_output = model.raw(images, sample_ids=("a",), resize_short_edge=64)
    pair = model.adapter.prepare_color_consistency(student_output, teacher_output, levels=("p3", "p4", "p5"))
    assert pair.levels == ("p3", "p4", "p5")
    assert pair.spatial_scales == (1 / 8, 1 / 16, 1 / 32)
    assert all(not t.requires_grad for t in pair.teacher)
    with pytest.raises(ValueError, match="sample IDs"):
        model.adapter.prepare_color_consistency(
            student_output, replace(teacher_output, sample_ids=("other",)), levels=pair.levels,
        )
    with pytest.raises(ValueError, match="size"):
        model.adapter.prepare_color_consistency(
            student_output,
            replace(teacher_output, context=replace(teacher_output.context, original_image_sizes=((20, 28),))),
            levels=pair.levels,
        )


@pytest.mark.parametrize("step,ratio,teacher_mode,weight,enabled", [
    (0, 1.0, "two_teacher", 0.1, False),
    (2, 1.0, "two_teacher", 0.1, True),
    (2, 0.0, "two_teacher", 0.1, True),
    (4, 0.0, "two_teacher", 0.1, False),
    (6, 1.0, "two_teacher", 0.1, False),
    (2, 1.0, "ir", 0.1, False),
    (2, 1.0, "two_teacher", 0.0, False),
])
def test_curriculum_policy_only_enables_color_on_source_appearance_routes(step, ratio, teacher_mode, weight, enabled):
    config = TrainingConfig(
        teacher_mode=teacher_mode,
        loss=LossConfig(color_consistency_weight=weight),
        curriculum=CurriculumConfig(
            phase1_end=2, phase2_end=4, phase3_end=6,
            phase2_rgb_sampling_ratio=ratio, phase3_rgb_sampling_ratio=ratio,
        ),
    )
    plan = resolve_step(config, CurriculumScheduler(config), step, ema_initialized=True)
    assert plan.color_consistency == enabled
    assert plan.feature_consistency_weight == (weight if enabled else 0.0)


@pytest.mark.parametrize("stage_idx,domain,stage5_scale,expected_weight", [
    # Stage 1 (warmup) -> always 0
    (0, "rgb", 0.5, 0.0),
    # Stage 2 -> intermediate=3.0, ir_gan=1.5, rgb=0
    (1, "rgb", 0.5, 0.0),
    (1, "saga", 0.5, 3.0),
    (1, "ir_gan", 0.5, 1.5),
    # Stage 3 -> intermediate=3.0, ir_gan=1.5, rgb/ir_real=0
    (2, "rgb", 0.5, 0.0),
    (2, "saga", 0.5, 3.0),
    (2, "ir_gan", 0.5, 1.5),
    (2, "ir_real", 0.5, 0.0),
    # Stage 4 -> intermediate=3.0, ir_gan=1.5, rgb/ir_real=0
    (3, "saga", 0.5, 3.0),
    (3, "ir_gan", 0.5, 1.5),
    (3, "ir_real", 0.5, 0.0),
    # Stage 5 (default scale=0.5) -> intermediate=1.5, ir_gan=0.75, rgb/ir_real=0
    (4, "rgb", 0.5, 0.0),
    (4, "saga", 0.5, 1.5),
    (4, "ir_gan", 0.5, 0.75),
    (4, "ir_real", 0.5, 0.0),
    # Stage 5 (scale=0.0 disables FC) -> all 0
    (4, "rgb", 0.0, 0.0),
    (4, "saga", 0.0, 0.0),
    (4, "ir_gan", 0.0, 0.0),
    (4, "ir_real", 0.0, 0.0),
    # Stage 5 (scale=1.0 keeps full weights) -> intermediate=3.0, ir_gan=1.5, rgb/ir_real=0
    (4, "rgb", 1.0, 0.0),
    (4, "saga", 1.0, 3.0),
    (4, "ir_gan", 1.0, 1.5),
    (4, "ir_real", 1.0, 0.0),
])
def test_gan_bridge_policy_applies_feature_consistency_per_stage_and_domain(
    stage_idx, domain, stage5_scale, expected_weight,
):
    if stage_idx == 0:
        ratios = ((1, 0, 0, 0),) * 5
    else:
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        ratios = ((1, 0, 0, 0),) + (row,) * 4
    config = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        loss=LossConfig(feature_consistency_stage5_scale=stage5_scale),
        total_iters=10,
        bridge_schedule=BridgeScheduleConfig(phase_ratios=ratios),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    target_step = stage_idx * 2
    for step in range(target_step):
        scheduler.get_next_domain(step)
    plan = resolve_step(config, scheduler, target_step, ema_initialized=stage_idx >= 1)
    assert plan.feature_consistency_weight == expected_weight
    assert plan.color_consistency == (expected_weight > 0.0)


def _make_real_fcos_bridge_trainer(
    domain: str,
    stage_idx: int,
    *,
    stage5_scale: float = 0.5,
    color_weight: float = 3.0,
    gan_fc_weight: float = 1.5,
):
    row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    schedule = TeacherSchedule(phase1=(1.0, 0.0), phase2=(1.0, 0.0), phase3=(1.0, 0.0), phase4=(1.0, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        bridge_schedule=BridgeScheduleConfig(phase_ratios=((1, 0, 0, 0),) + (row,) * 4),
        loss=LossConfig(
            color_consistency_weight=color_weight,
            gan_feature_consistency_weight=gan_fc_weight,
            feature_consistency_stage5_scale=stage5_scale,
        ),
        randommono_clahe_bezier=RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=0.0, clahe_strength=0.0, bezier_prob=0.0,
        ),
        aug=AugConfig(
            hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0, mic_prob=0.0,
        ),
    )
    config.distill.rgb_teacher = schedule
    config.distill.ir_teacher = schedule
    student = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
        student, rgb_teacher, ir_teacher = build_fcos_trio(config)
    rgb_images = torch.rand(1, 3, 32, 48)
    ir_images = torch.full((1, 3, 32, 48), 0.35)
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
        optimizer=torch.optim.SGD(student.parameters(), lr=0.001),
        config=config,
        data_flow=data_flow,
        scheduler=scheduler,
    )
    trainer.global_step = target_step
    trainer.ema_initialized = stage_idx >= 1
    return trainer, rgb_images, ir_images


def test_stage2_intermediate_reuses_single_rgb_teacher_forward_for_kd_and_feature_consistency():
    torch.manual_seed(7)
    trainer, rgb_images, _ = _make_real_fcos_bridge_trainer("saga", stage_idx=1)
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
        logs = trainer.train_one_iteration()
    # Stage 2 intermediate: T_rgb sees pure RGB once -> reused for both KD and feature consistency.
    assert fwd.call_count == 1
    assert fwd.call_args.args[0] is trainer.rgb_teacher
    torch.testing.assert_close(fwd.call_args.args[1], rgb_images)
    assert logs["ema_target"] == "rgb"
    assert logs["feature_consistency_weight"] == 3.0
    assert logs["loss_color_consistency"] > 0.0
    expected = 3.0 * sum(logs[f"color_loss_{lvl}"] for lvl in ("p3", "p4", "p5")) / 3.0
    assert logs["loss_color_consistency"] == pytest.approx(expected)
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())


def test_stage2_and_stage3_ir_gan_aligns_student_to_frozen_rgb_teacher_and_updates_ir_ema():
    for stage_idx in (1, 2):
        torch.manual_seed(13 + stage_idx)
        trainer, rgb_images, _ = _make_real_fcos_bridge_trainer("ir_gan", stage_idx=stage_idx)
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs = trainer.train_one_iteration()
        # First forward: T_ir on ir_gan for KD. Second forward: T_rgb on pure RGB for feature consistency.
        assert fwd.call_count == 2
        assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
        assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
        torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
        assert logs["ema_target"] == "ir"
        assert logs["feature_consistency_weight"] == 1.5
        assert logs["loss_color_consistency"] > 0.0
        expected = 1.5 * sum(logs[f"color_loss_{lvl}"] for lvl in ("p3", "p4", "p5")) / 3.0
        assert logs["loss_color_consistency"] == pytest.approx(expected)
        assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
        assert all(p.grad is None for p in trainer.ir_teacher.parameters())


def test_stage3_intermediate_uses_ir_teacher_for_kd_and_rgb_teacher_for_feature_consistency():
    torch.manual_seed(21)
    trainer, rgb_images, _ = _make_real_fcos_bridge_trainer("saga", stage_idx=2)
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
        logs = trainer.train_one_iteration()
    assert fwd.call_count == 2
    assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
    assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
    torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
    # T_ir receives pure monochrome intermediate (R == G == B), NOT pure RGB.
    ir_teacher_in = fwd.call_args_list[0].args[1]
    torch.testing.assert_close(ir_teacher_in[:, 0], ir_teacher_in[:, 1])
    torch.testing.assert_close(ir_teacher_in[:, 0], ir_teacher_in[:, 2])
    assert logs["ema_target"] == "ir"
    assert logs["feature_consistency_weight"] == 3.0
    assert logs["loss_color_consistency"] > 0.0


def test_stage5_scales_feature_consistency_by_default_and_respects_zero_and_full_scale():
    # Default scale=0.5: saga=1.5, ir_gan=0.75, ir_real=0.0.
    for domain, expected_weight in (("saga", 1.5), ("ir_gan", 0.75)):
        trainer, rgb_images, _ = _make_real_fcos_bridge_trainer(domain, stage_idx=4, stage5_scale=0.5)
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs = trainer.train_one_iteration()
        assert fwd.call_count == 2
        assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
        torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
        assert logs["feature_consistency_weight"] == expected_weight
        assert logs["loss_color_consistency"] > 0.0

    # Zero scale disables FC in Stage 5 across all domains.
    for domain in ("saga", "ir_gan", "ir_real"):
        trainer, _, ir_images = _make_real_fcos_bridge_trainer(domain, stage_idx=4, stage5_scale=0.0)
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs = trainer.train_one_iteration()
        if domain == "ir_real":
            # Dual-Teacher KD on ir_real forwards both ir_teacher and rgb_teacher on clean ir_images (no FC).
            assert fwd.call_count == 2
            assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
            assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
            torch.testing.assert_close(fwd.call_args_list[0].args[1], ir_images)
            torch.testing.assert_close(fwd.call_args_list[1].args[1], ir_images)
            assert logs["ema_target"] == "ir"
            assert logs["teacher_names"] == "ir,rgb"
            assert "loss_kd_cls_ir" in logs and "loss_kd_cls_rgb" in logs
            assert trainer.ema_updates == {"rgb": 0, "ir": 1}
            assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
            assert all(p.grad is None for p in trainer.ir_teacher.parameters())
        else:
            assert fwd.call_count == 1
            assert fwd.call_args.args[0] is trainer.ir_teacher
        assert logs["feature_consistency_weight"] == 0.0
        assert "loss_color_consistency" not in logs

    # Disabling ir_real RGB teacher weights returns ir_real to single-teacher (ir_teacher only).
    trainer_single, _, _ = _make_real_fcos_bridge_trainer("ir_real", stage_idx=4, stage5_scale=0.0)
    trainer_single.config.gan_bridge = GANBridgeConfig(
        checkpoint="fixture.pth", ir_real_rgb_teacher_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
        logs_single = trainer_single.train_one_iteration()
    assert fwd.call_count == 1
    assert fwd.call_args.args[0] is trainer_single.ir_teacher
    assert logs_single["teacher_names"] == "ir"
    assert "loss_kd_cls_rgb" not in logs_single

    # Full scale=1.0 retains the full Stage 2-4 weights.
    trainer_full, rgb_images, _ = _make_real_fcos_bridge_trainer("ir_gan", stage_idx=4, stage5_scale=1.0)
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
        logs_full = trainer_full.train_one_iteration()
    assert fwd.call_count == 2
    assert fwd.call_args_list[1].args[0] is trainer_full.rgb_teacher
    torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
    assert logs_full["feature_consistency_weight"] == 1.5
    assert logs_full["loss_color_consistency"] > 0.0


def test_loss_config_rejects_invalid_stage5_scale():
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            LossConfig(feature_consistency_stage5_scale=bad)


def test_cli_parses_feature_consistency_options():
    args = parse_args([
        "--data_root", "synthetic",
        "--color-consistency-weight", "0.2",
        "--gan-feature-consistency-weight", "0.08",
        "--feature-consistency-stage5-scale", "0.25",
        "--color-consistency-levels", "p3", "p4",
        "--color-consistency-level-weights", "2", "1",
    ])
    loss = build_training_config(args).loss
    assert loss.color_consistency_weight == 0.2
    assert loss.gan_feature_consistency_weight == 0.08
    assert loss.feature_consistency_stage5_scale == 0.25
    assert loss.color_consistency_levels == ("p3", "p4")
    assert loss.color_consistency_level_weights == (2.0, 1.0)
