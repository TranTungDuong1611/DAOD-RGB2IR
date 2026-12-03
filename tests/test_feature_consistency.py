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
from loss.detection_criterion import DetectionLossCriterion, extract_pseudo_feature_targets
from models import fcos_models
from models.detector_adapter import ObjectFeaturePair, Predictions
from models.detector_wrapper import DetectorWrapper
from models.fcos_models import build_fcos_trio
from scheduler import BridgeDomainScheduler, CurriculumScheduler
from test_fcos_adapter import build_adapter
from test_gan_bridge import FirstChannelGenerator
from trainer import CurriculumDomainAdaptationTrainer
from training.data_flow import RouteDataFlow
from training.gan_bridge import FrozenGANTranslator
from training.step_policy import resolve_step


def feature_pair(*, empty=False, boxes=None):
    student, teacher = [], []
    for size in (32, 16, 8):
        s = torch.zeros(1, 2, size, size)
        t = torch.zeros_like(s)
        s[:, 0] = 1
        t[:, 1] = 1
        student.append(s.requires_grad_())
        teacher.append(t.requires_grad_())
    if boxes is None:
        boxes = torch.empty(0, 4) if empty else torch.tensor([[0.0, 0.0, 64.0, 64.0]])
    return ObjectFeaturePair(
        tuple(student),
        tuple(teacher),
        ({"boxes": boxes},),
        (1 / 8, 1 / 16, 1 / 32),
        ("p3", "p4", "p5"),
    )


def test_criterion_legacy_all_assignment_averages_levels_and_backpropagates_only_to_student():
    pair = feature_pair()
    result = DetectionLossCriterion().color_consistency(
        pair, level_weights=(1, 1, 1), assignment="all", grid_size=1, metric="l1",
    )
    loss = result.losses["loss_color_consistency"]
    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert set(result.metrics) == {
        "color_loss_p3", "color_loss_p4", "color_loss_p5",
        "color_objects", "color_objects_p3", "color_objects_p4", "color_objects_p5",
    }
    assert result.metrics["color_objects_p3"] == 1
    assert result.metrics["color_objects_p4"] == 1
    assert result.metrics["color_objects_p5"] == 1
    loss.backward()
    for student, teacher in zip(pair.student, pair.teacher):
        assert student.grad is not None and student.grad.abs().sum() > 0
        assert teacher.grad is None


def test_criterion_uses_normalized_level_weights_and_object_embeddings():
    # Three boxes spanning P3 (<112), P4 ([112,224)), and P5 (>=224).
    boxes = torch.tensor([
        [0.0, 0.0, 64.0, 64.0],
        [0.0, 0.0, 160.0, 160.0],
        [0.0, 0.0, 240.0, 240.0],
    ])
    pair = feature_pair(boxes=boxes)
    teacher = (pair.teacher[0], pair.student[1].detach() * 7, pair.teacher[2])
    result = DetectionLossCriterion().color_consistency(replace(pair, teacher=teacher), level_weights=(1, 2, 3))
    # P3 cosine=1, P4 cosine=0 (scale-invariant), P5 cosine=1 -> (1*1 + 2*0 + 3*1) / 6 = 2/3.
    torch.testing.assert_close(result.losses["loss_color_consistency"], torch.tensor(2 / 3))
    assert result.metrics["color_objects"] == 3
    assert result.metrics["color_objects_p3"] == 1
    assert result.metrics["color_objects_p4"] == 1
    assert result.metrics["color_objects_p5"] == 1


def test_canonical_fpn_assignment_routes_by_scale_and_renormalizes_active_levels():
    # Only small (P3: 48px) and medium (P4: 160px) boxes -> P5 is empty.
    boxes = torch.tensor([
        [0.0, 0.0, 48.0, 48.0],
        [0.0, 0.0, 160.0, 160.0],
    ])
    pair = feature_pair(boxes=boxes)
    # P3: orthogonal (cosine=1.0), P4: identical direction (cosine=0.0), P5: empty (0 boxes).
    teacher = (pair.teacher[0], pair.student[1].detach(), pair.teacher[2])
    result = DetectionLossCriterion().color_consistency(
        replace(pair, teacher=teacher), level_weights=(1, 3, 10),
    )
    # Active-level normalization divides only by w_p3 + w_p4 = 4 (ignores empty P5 weight=10).
    torch.testing.assert_close(result.losses["loss_color_consistency"], torch.tensor(1 / 4))
    assert result.metrics["color_objects_p3"] == 1
    assert result.metrics["color_objects_p4"] == 1
    assert result.metrics["color_objects_p5"] == 0
    result.losses["loss_color_consistency"].backward()
    assert pair.student[0].grad.abs().sum() > 0
    assert pair.student[1].grad is not None
    # Empty P5 still stays connected with zero gradient (DDP-safe) and receives zero noise.
    assert pair.student[2].grad is not None and pair.student[2].grad.abs().sum() == 0
    assert all(t.grad is None for t in pair.teacher)


def test_canonical_fpn_assignment_handles_zero_weight_active_level_and_subsets():
    pair = feature_pair(boxes=torch.tensor([[0.0, 0.0, 48.0, 48.0]]))
    # Only P3 has a box, but its level weight is 0 -> total must be exact zero, no leak.
    result = DetectionLossCriterion().color_consistency(pair, level_weights=(0.0, 1.0, 1.0))
    assert result.losses["loss_color_consistency"].item() == 0.0
    result.losses["loss_color_consistency"].backward()
    assert all(s.grad is not None and s.grad.abs().sum() == 0 for s in pair.student)

    # Subset levels=("p3", "p4") snaps large box (>=224) to highest configured level ("p4").
    subset_pair = ObjectFeaturePair(
        pair.student[:2],
        pair.teacher[:2],
        ({"boxes": torch.tensor([[0.0, 0.0, 240.0, 240.0]])},),
        pair.spatial_scales[:2],
        ("p3", "p4"),
    )
    sub_res = DetectionLossCriterion().color_consistency(subset_pair, level_weights=(1.0, 1.0))
    assert sub_res.metrics["color_objects_p3"] == 0
    assert sub_res.metrics["color_objects_p4"] == 1
    torch.testing.assert_close(sub_res.losses["loss_color_consistency"], torch.tensor(1.0))


def test_spatial_grid_3x3_detects_part_inversion_missed_by_global_1x1():
    # Box covers [0, 0, 96, 96] on P3 (12x12 feature region): top half [1,0], bottom half [0,1].
    # Teacher flips top/bottom so both have IDENTICAL global spatial average [0.5, 0.5]!
    s = torch.zeros(1, 2, 16, 16)
    t = torch.zeros(1, 2, 16, 16)
    s[:, 0, :6, :12] = 1.0
    s[:, 1, 6:12, :12] = 1.0
    t[:, 1, :6, :12] = 1.0
    t[:, 0, 6:12, :12] = 1.0
    pair = ObjectFeaturePair(
        (s.requires_grad_(),),
        (t,),
        ({"boxes": torch.tensor([[0.0, 0.0, 96.0, 96.0]])},),
        (1 / 8,),
        ("p3",),
    )
    global_loss = DetectionLossCriterion().color_consistency(
        pair, level_weights=(1.0,), grid_size=1, metric="cosine",
    ).losses["loss_color_consistency"]
    spatial_loss = DetectionLossCriterion().color_consistency(
        pair, level_weights=(1.0,), grid_size=3, metric="cosine",
    ).losses["loss_color_consistency"]
    torch.testing.assert_close(global_loss, torch.tensor(0.0), atol=1e-5, rtol=0)
    # Top row & bottom row of 3x3 grid are orthogonal (1.0), middle row matches (0.0) -> 2/3.
    torch.testing.assert_close(spatial_loss, torch.tensor(2 / 3), atol=1e-5, rtol=0)


def test_cosine_distance_opposite_vectors_and_high_dim_scale():
    s = torch.zeros(1, 2, 16, 16)
    t = torch.zeros(1, 2, 16, 16)
    s[:, 0] = 1.0
    t[:, 0] = -1.0
    pair = ObjectFeaturePair(
        (s.requires_grad_(),),
        (t,),
        ({"boxes": torch.tensor([[0.0, 0.0, 64.0, 64.0]])},),
        (1 / 8,),
        ("p3",),
    )
    cos_loss = DetectionLossCriterion().color_consistency(
        pair, level_weights=(1.0,), grid_size=3, metric="cosine",
    ).losses["loss_color_consistency"]
    l1_loss = DetectionLossCriterion().color_consistency(
        pair, level_weights=(1.0,), grid_size=3, metric="l1",
    ).losses["loss_color_consistency"]
    torch.testing.assert_close(cos_loss, torch.tensor(2.0))
    torch.testing.assert_close(l1_loss, torch.tensor(1.0))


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
    {"color_consistency_assignment": "nearest"},
    {"color_consistency_canonical_scale": 0.0},
    {"color_consistency_canonical_scale": -112.0},
    {"color_consistency_canonical_scale": float("nan")},
    {"color_consistency_canonical_scale": True},
    {"color_consistency_grid_size": 0},
    {"color_consistency_grid_size": -3},
    {"color_consistency_grid_size": 1.5},
    {"color_consistency_grid_size": True},
    {"color_consistency_metric": "l2"},
    {"uhl_class_aware": 1},
    {"ir_real_feature_consistency_weight": -0.1},
    {"ir_real_feature_consistency_weight": float("nan")},
    {"ir_real_feature_consistency_weight": True},
    {"ir_real_fc_score_thresh": -0.05},
    {"ir_real_fc_score_thresh": 1.1},
    {"ir_real_fc_score_thresh": True},
    {"color_consistency_class_weights": ()},
    {"color_consistency_class_weights": (1.0, 0.0, 2.0)},
    {"color_consistency_class_weights": (1.0, -1.0, 2.0)},
    {"color_consistency_class_weights": (1.0, float("inf"), 2.0)},
    {"color_consistency_class_weights": (1.0, True, 2.0)},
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
    # Stage 2 -> intermediate=0.5, ir_gan=0.25, rgb=0
    (1, "rgb", 0.5, 0.0),
    (1, "saga", 0.5, 0.5),
    (1, "ir_gan", 0.5, 0.25),
    # Stage 3 -> intermediate=0.5, ir_gan=0.25, ir_real=0.15, rgb=0
    (2, "rgb", 0.5, 0.0),
    (2, "saga", 0.5, 0.5),
    (2, "ir_gan", 0.5, 0.25),
    (2, "ir_real", 0.5, 0.15),
    # Stage 4 -> intermediate=0.5, ir_gan=0.25, ir_real=0.15
    (3, "saga", 0.5, 0.5),
    (3, "ir_gan", 0.5, 0.25),
    (3, "ir_real", 0.5, 0.15),
    # Stage 5 (default scale=0.5) -> intermediate=0.25, ir_gan=0.125, ir_real=0.15 (unscaled), rgb=0
    (4, "rgb", 0.5, 0.0),
    (4, "saga", 0.5, 0.25),
    (4, "ir_gan", 0.5, 0.125),
    (4, "ir_real", 0.5, 0.15),
    # Stage 5 (scale=0.0 disables RGB-ref FC; ir_real FC remains active via its own weight)
    (4, "rgb", 0.0, 0.0),
    (4, "saga", 0.0, 0.0),
    (4, "ir_gan", 0.0, 0.0),
    (4, "ir_real", 0.0, 0.15),
    # Stage 5 (scale=1.0 keeps full weights) -> intermediate=0.5, ir_gan=0.25, ir_real=0.15, rgb=0
    (4, "rgb", 1.0, 0.0),
    (4, "saga", 1.0, 0.5),
    (4, "ir_gan", 1.0, 0.25),
    (4, "ir_real", 1.0, 0.15),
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
    color_weight: float = 0.5,
    gan_fc_weight: float = 0.25,
    ir_real_fc_weight: float = 0.15,
    ir_real_fc_score_thresh: float = 0.40,
    mic_prob: float = 0.0,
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
            ir_real_feature_consistency_weight=ir_real_fc_weight,
            ir_real_fc_score_thresh=ir_real_fc_score_thresh,
            feature_consistency_stage5_scale=stage5_scale,
        ),
        randommono_clahe_bezier=RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=0.0, clahe_strength=0.0, bezier_prob=0.0,
        ),
        aug=AugConfig(
            hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0,
            mic_prob=mic_prob, mic_patch_size=8 if mic_prob > 0.0 else 32,
        ),
    )
    config.distill.rgb_teacher = schedule
    config.distill.ir_teacher = schedule
    student = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
        student, rgb_teacher, ir_teacher = build_fcos_trio(config)
    rgb_images = torch.rand(1, 3, 32, 48)
    ir_images = torch.rand(1, 3, 32, 48) if mic_prob > 0.0 else torch.full((1, 3, 32, 48), 0.35)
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
    # Stage 2 intermediate: T_rgb sees pure RGB once -> reused for both KD and feature consistency (no rgb_priv).
    assert fwd.call_count == 1
    assert fwd.call_args.args[0] is trainer.rgb_teacher
    torch.testing.assert_close(fwd.call_args.args[1], rgb_images)
    assert logs["ema_target"] == "rgb"
    assert logs["teacher_names"] == "rgb"
    assert "loss_kd_cls_rgb" in logs
    assert "loss_kd_cls_rgb_priv" not in logs
    assert logs["feature_consistency_weight"] == 0.5
    assert logs["loss_color_consistency"] > 0.0
    # Box [4,4,22,24] resized 2x -> [8,8,44,48] (sqrt(w*h)~38 < 112) -> routed only to P3.
    assert logs["color_objects_p3"] == 1
    assert logs["color_objects_p4"] == 0
    assert logs["color_objects_p5"] == 0
    assert logs["loss_color_consistency"] == pytest.approx(0.5 * logs["color_loss_p3"])
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())


def test_stage2_and_stage3_ir_gan_aligns_student_to_frozen_rgb_teacher_and_updates_ir_ema():
    for stage_idx, expected_priv_w in ((1, 0.4), (2, 0.3)):
        torch.manual_seed(13 + stage_idx)
        trainer, rgb_images, _ = _make_real_fcos_bridge_trainer("ir_gan", stage_idx=stage_idx)
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs = trainer.train_one_iteration()
        # First forward: T_ir on ir_gan for KD. Second forward: T_rgb on pure RGB shared by rgb_priv KD and FC (0 extra forwards).
        assert fwd.call_count == 2
        assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
        assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
        torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
        assert logs["ema_target"] == "ir"
        assert logs["teacher_names"] == "ir,rgb_priv"
        assert logs["privileged_rgb_weight"] == pytest.approx(expected_priv_w)
        assert "loss_kd_cls_ir" in logs and "loss_kd_cls_rgb_priv" in logs
        assert logs["feature_consistency_weight"] == 0.25
        assert logs["loss_color_consistency"] > 0.0
        assert logs["color_objects_p3"] == 1
        assert logs["color_objects_p4"] == 0
        assert logs["color_objects_p5"] == 0
        assert logs["loss_color_consistency"] == pytest.approx(0.25 * logs["color_loss_p3"])
        assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
        assert all(p.grad is None for p in trainer.ir_teacher.parameters())


def test_stage3_intermediate_uses_ir_teacher_for_kd_and_rgb_teacher_for_feature_consistency():
    torch.manual_seed(21)
    trainer, rgb_images, _ = _make_real_fcos_bridge_trainer("saga", stage_idx=2)
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
        logs = trainer.train_one_iteration()
    # Exactly 2 teacher forwards: T_ir on inter, T_rgb once on pure RGB shared for rgb_priv KD + FC.
    assert fwd.call_count == 2
    assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
    assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
    torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
    # T_ir receives pure monochrome intermediate (R == G == B), NOT pure RGB.
    ir_teacher_in = fwd.call_args_list[0].args[1]
    torch.testing.assert_close(ir_teacher_in[:, 0], ir_teacher_in[:, 1])
    torch.testing.assert_close(ir_teacher_in[:, 0], ir_teacher_in[:, 2])
    assert logs["ema_target"] == "ir"
    assert logs["teacher_names"] == "ir,rgb_priv"
    assert logs["privileged_rgb_weight"] == pytest.approx(0.4)
    assert "loss_kd_cls_ir" in logs and "loss_kd_cls_rgb_priv" in logs
    assert logs["feature_consistency_weight"] == 0.5
    assert logs["loss_color_consistency"] > 0.0


def test_stage5_scales_feature_consistency_by_default_and_respects_zero_and_full_scale():
    # Default scale=0.5: saga=0.25, ir_gan=0.125, ir_real=0.0; rgb_teacher forward shared with rgb_priv KD.
    for domain, expected_weight in (("saga", 0.25), ("ir_gan", 0.125)):
        trainer, rgb_images, _ = _make_real_fcos_bridge_trainer(domain, stage_idx=4, stage5_scale=0.5)
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs = trainer.train_one_iteration()
        assert fwd.call_count == 2
        assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
        torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
        assert logs["feature_consistency_weight"] == expected_weight
        assert logs["loss_color_consistency"] > 0.0
        assert "loss_kd_cls_rgb_priv" in logs

    # Zero scale disables RGB-reference FC in Stage 5, while ir_real FC stays governed by its own weight.
    for domain in ("saga", "ir_gan", "ir_real"):
        trainer, rgb_images, ir_images = _make_real_fcos_bridge_trainer(domain, stage_idx=4, stage5_scale=0.0)
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs = trainer.train_one_iteration()
        if domain == "ir_real":
            # Dual-Teacher KD + ir_real MIC FC reuses ir_teacher forward (still exactly 2 teacher forwards).
            assert fwd.call_count == 2
            assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
            assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
            torch.testing.assert_close(fwd.call_args_list[0].args[1], ir_images)
            torch.testing.assert_close(fwd.call_args_list[1].args[1], ir_images)
            assert logs["ema_target"] == "ir"
            assert logs["teacher_names"] == "ir,rgb"
            assert "loss_kd_cls_ir" in logs and "loss_kd_cls_rgb" in logs
            assert logs["feature_consistency_weight"] == 0.15
            assert "loss_color_consistency" in logs
            assert trainer.ema_updates == {"rgb": 0, "ir": 1}
            assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
            assert all(p.grad is None for p in trainer.ir_teacher.parameters())
        else:
            # FC is off, but privileged RGB KD remains active on pure RGB reference images.
            assert fwd.call_count == 2
            assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
            assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
            torch.testing.assert_close(fwd.call_args_list[1].args[1], rgb_images)
            assert "loss_kd_cls_rgb_priv" in logs
            assert logs["feature_consistency_weight"] == 0.0
            assert "loss_color_consistency" not in logs

    # Disabling both FC (stage5_scale=0.0) and privileged RGB KD leaves only a single ir_teacher forward.
    for domain in ("saga", "ir_gan"):
        trainer_no_priv, _, _ = _make_real_fcos_bridge_trainer(domain, stage_idx=4, stage5_scale=0.0)
        trainer_no_priv.config.gan_bridge = GANBridgeConfig(
            checkpoint="fixture.pth",
            inter_privileged_rgb_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
            ir_gan_privileged_rgb_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
            logs_no_priv = trainer_no_priv.train_one_iteration()
        assert fwd.call_count == 1
        assert fwd.call_args.args[0] is trainer_no_priv.ir_teacher
        assert logs_no_priv["teacher_names"] == "ir"
        assert "loss_kd_cls_rgb_priv" not in logs_no_priv
        assert "loss_color_consistency" not in logs_no_priv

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
    assert logs_full["feature_consistency_weight"] == 0.25
    assert logs_full["loss_color_consistency"] > 0.0


def test_loss_config_rejects_invalid_stage5_scale():
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            LossConfig(feature_consistency_stage5_scale=bad)


def test_color_consistency_class_weights_and_confidence_scores():
    # Two separated P3 boxes in the same image: left region matches teacher (loss=0), right orthogonal (loss=1).
    s = torch.zeros(1, 2, 16, 16)
    t = torch.zeros(1, 2, 16, 16)
    s[:, 0, :, :8] = 1.0
    t[:, 0, :, :8] = 1.0  # car box -> identical direction (cosine=0)
    s[:, 0, :, 8:] = 1.0
    t[:, 1, :, 8:] = 1.0  # bicycle box -> orthogonal (cosine=1)
    boxes = torch.tensor([[0.0, 0.0, 48.0, 48.0], [80.0, 0.0, 128.0, 48.0]])
    labels = torch.tensor([1, 2])  # car=1, bicycle=2

    pair = ObjectFeaturePair(
        (s.clone().requires_grad_(),),
        (t.clone().requires_grad_(),),
        ({"boxes": boxes, "labels": labels},),
        (1 / 8,),
        ("p3",),
    )
    # Class weights (1, 1, 2) -> (1*0 + 2*1) / (1 + 2) = 2/3.
    res = DetectionLossCriterion().color_consistency(
        pair, level_weights=(1.0,), grid_size=3, metric="cosine", class_weights=(1.0, 1.0, 2.0),
    )
    torch.testing.assert_close(res.losses["loss_color_consistency"], torch.tensor(2.0 / 3.0))
    res.losses["loss_color_consistency"].backward()
    assert pair.student[0].grad.abs().sum() > 0
    assert pair.teacher[0].grad is None

    # Combine class_weights with per-ROI confidence scores: car w=1*0.8=0.8, bicycle w=2*0.4=0.8 -> 0.5.
    pair_scored = ObjectFeaturePair(
        (s.clone().requires_grad_(),),
        (t.clone(),),
        ({"boxes": boxes, "labels": labels, "scores": torch.tensor([0.8, 0.4])},),
        (1 / 8,),
        ("p3",),
    )
    res_scored = DetectionLossCriterion().color_consistency(
        pair_scored, level_weights=(1.0,), grid_size=3, metric="cosine", class_weights=(1.0, 1.0, 2.0),
    )
    torch.testing.assert_close(res_scored.losses["loss_color_consistency"], torch.tensor(0.5))

    # Out-of-range label raises clearly.
    bad_pair = ObjectFeaturePair(
        (s.clone(),),
        (t.clone(),),
        ({"boxes": boxes, "labels": torch.tensor([0, 5])},),
        (1 / 8,),
        ("p3",),
    )
    with pytest.raises(ValueError, match="out of range"):
        DetectionLossCriterion().color_consistency(bad_pair, level_weights=(1.0,), class_weights=(1.0, 1.0, 2.0))


def test_extract_pseudo_feature_targets_filters_clamps_nms_and_handles_empty():
    # 5 anchors on image 0 (size 100x100):
    # 0: high-score car [10,10,50,50], HM=0.80 -> kept
    # 1: overlapping duplicate car [12,12,52,52], HM=0.60 -> suppressed by NMS
    # 2: overlapping bicycle [10,10,50,50], HM=0.33 >= 0.40*0.75=0.30 -> kept (different class!)
    # 3: sub-threshold car [60,60,90,90], HM=0.35 < 0.40*1.0 -> filtered
    # 4: tiny out-of-bounds person [-5,-5,2,2] clamped to [0,0,2,2] (< 4px) -> filtered
    probs = torch.tensor([
        [0.01, 0.80, 0.01],
        [0.01, 0.60, 0.01],
        [0.01, 0.01, 0.33],
        [0.01, 0.35, 0.01],
        [0.90, 0.01, 0.01],
    ])
    boxes = torch.tensor([
        [10.0, 10.0, 50.0, 50.0],
        [12.0, 12.0, 52.0, 52.0],
        [10.0, 10.0, 50.0, 50.0],
        [60.0, 60.0, 90.0, 90.0],
        [-5.0, -5.0, 2.0, 2.0],
    ])
    pred0 = Predictions(torch.logit(probs), boxes, torch.full((5,), 10.0))  # quality ~ 1.0
    # Image 1: all low scores -> empty target
    pred1 = Predictions(torch.full((2, 3), -5.0), torch.tensor([[0.0, 0.0, 20.0, 20.0], [20.0, 20.0, 40.0, 40.0]]), torch.full((2,), -5.0))
    targets = extract_pseudo_feature_targets(
        (pred0, pred1),
        ((100, 100), (100, 100)),
        hm_alpha=1.0,
        hm_beta=0.0,
        score_thresh=0.40,
        class_min_hm_scales=(0.9, 1.0, 0.75),
    )
    assert len(targets) == 2
    assert targets[0]["labels"].tolist() == [1, 2]
    assert targets[0]["boxes"].shape == (2, 4)
    torch.testing.assert_close(targets[0]["scores"], torch.tensor([0.80, 0.33]), atol=1e-4, rtol=0)
    assert targets[1]["boxes"].shape == (0, 4)
    assert targets[1]["labels"].shape == (0,)
    assert targets[1]["scores"].shape == (0,)


def test_ir_real_cross_view_fc_reuses_ir_teacher_zero_extra_forwards_and_toggles_cleanly():
    # Active ir_real FC with MIC enabled: reuses ir_teacher forward (2 teacher forwards total: ir + rgb KD).
    torch.manual_seed(31)
    trainer, _, ir_images = _make_real_fcos_bridge_trainer(
        "ir_real", stage_idx=4, ir_real_fc_weight=0.15, ir_real_fc_score_thresh=0.40, mic_prob=1.0,
    )
    # Give the frozen ir_teacher confident logits and non-degenerate box deltas so default thresh=0.40 selects ROIs.
    with torch.no_grad():
        trainer.ir_teacher.adapter.detector.head.classification_head.cls_logits.bias.fill_(1.0)
        trainer.ir_teacher.adapter.detector.head.quality_predictor.bias.fill_(1.0)
        trainer.ir_teacher.adapter.detector.head.regression_head.bbox_reg.bias.fill_(2.0)
    with mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as fwd:
        logs = trainer.train_one_iteration()
    assert fwd.call_count == 2
    assert fwd.call_args_list[0].args[0] is trainer.ir_teacher
    assert fwd.call_args_list[1].args[0] is trainer.rgb_teacher
    torch.testing.assert_close(fwd.call_args_list[0].args[1], ir_images)
    assert logs["feature_consistency_weight"] == 0.15
    assert "loss_color_consistency" in logs
    assert logs["color_objects"] >= 1
    assert logs["loss_color_consistency"] > 0.0
    assert trainer.ema_updates == {"rgb": 0, "ir": 1}
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())

    # Very high threshold yields 0 pseudo-boxes -> safe finite zero loss.
    trainer_empty, _, _ = _make_real_fcos_bridge_trainer(
        "ir_real", stage_idx=4, ir_real_fc_weight=0.15, ir_real_fc_score_thresh=0.999, mic_prob=1.0,
    )
    logs_empty = trainer_empty.train_one_iteration()
    assert logs_empty["color_objects"] == 0
    assert logs_empty["loss_color_consistency"] == 0.0

    # Setting ir_real_feature_consistency_weight=0.0 disables ir_real FC cleanly.
    trainer_off, _, _ = _make_real_fcos_bridge_trainer(
        "ir_real", stage_idx=4, ir_real_fc_weight=0.0, mic_prob=1.0,
    )
    logs_off = trainer_off.train_one_iteration()
    assert logs_off["feature_consistency_weight"] == 0.0
    assert "loss_color_consistency" not in logs_off


def test_cli_parses_feature_consistency_options():
    default_loss = build_training_config(parse_args(["--data_root", "synthetic"])).loss
    assert default_loss.uhl_class_aware is True
    assert default_loss.color_consistency_weight == 0.5
    assert default_loss.gan_feature_consistency_weight == 0.25
    assert default_loss.ir_real_feature_consistency_weight == 0.15
    assert default_loss.ir_real_fc_score_thresh == 0.40
    assert default_loss.color_consistency_class_weights == (1.0, 1.0, 2.0)
    assert default_loss.color_consistency_assignment == "fpn_canonical"
    assert default_loss.color_consistency_canonical_scale == 112.0
    assert default_loss.color_consistency_grid_size == 3
    assert default_loss.color_consistency_metric == "cosine"

    args = parse_args([
        "--data_root", "synthetic",
        "--no-uhl-class-aware",
        "--color-consistency-weight", "0.2",
        "--gan-feature-consistency-weight", "0.08",
        "--ir-real-feature-consistency-weight", "0.2",
        "--ir-real-fc-score-thresh", "0.35",
        "--feature-consistency-stage5-scale", "0.25",
        "--color-consistency-levels", "p3", "p4",
        "--color-consistency-level-weights", "2", "1",
        "--color-consistency-class-weights", "1.0", "1.0", "2.5",
        "--color-consistency-assignment", "all",
        "--color-consistency-canonical-scale", "128",
        "--color-consistency-grid-size", "1",
        "--color-consistency-metric", "l1",
    ])
    loss = build_training_config(args).loss
    assert loss.uhl_class_aware is False
    assert loss.color_consistency_weight == 0.2
    assert loss.gan_feature_consistency_weight == 0.08
    assert loss.ir_real_feature_consistency_weight == 0.2
    assert loss.ir_real_fc_score_thresh == 0.35
    assert loss.feature_consistency_stage5_scale == 0.25
    assert loss.color_consistency_levels == ("p3", "p4")
    assert loss.color_consistency_level_weights == (2.0, 1.0)
    assert loss.color_consistency_class_weights == (1.0, 1.0, 2.5)
    assert loss.color_consistency_assignment == "all"
    assert loss.color_consistency_canonical_scale == 128.0
    assert loss.color_consistency_grid_size == 1
    assert loss.color_consistency_metric == "l1"
