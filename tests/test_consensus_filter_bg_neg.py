"""Tests for 11k schedule, Consensus HM filtering (no box fusion), and gentle BG negative mining."""

from unittest import mock

import torch

from config import (
    AugConfig,
    BridgeScheduleConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    LossConfig,
    Phase,
    RandomMonoCLAHEBezierConfig,
    TeacherSchedule,
    TrainingConfig,
)
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from loss.detection_criterion import (
    DetectionLossCriterion,
    fuse_teacher_scores_keep_primary_boxes,
)
from models import fcos_models
from models.detector_adapter import DistillationPair, DistillationSettings, Predictions
from models.detector_wrapper import DetectorWrapper
from models.fcos_models import build_fcos_trio
from scheduler import BridgeDomainScheduler
from test_fcos_adapter import build_adapter
from test_gan_bridge import FirstChannelGenerator
from trainer import CurriculumDomainAdaptationTrainer
from training.data_flow import RouteDataFlow
from training.gan_bridge import FrozenGANTranslator
from training.step_policy import resolve_step


def test_default_11k_schedule_keeps_original_phase4_ir_threshold():
    cfg = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    assert cfg.total_iters == 11000
    ends = cfg.bridge_schedule.phase_ends(cfg.total_iters)
    assert ends == (1500, 3500, 6000, 9000, 11000)
    assert [ends[0]] + [ends[i] - ends[i - 1] for i in range(1, 5)] == [1500, 2000, 2500, 3000, 2000]
    assert cfg.optimizer.warmup_iters == 1000
    assert cfg.ema.start_steps == 750
    # Original Phase 4 IR threshold is preserved verbatim.
    assert cfg.distill.ir_teacher.phase4 == (0.030, 0.25)
    assert cfg.gan_bridge.ir_real_consensus_filter is True
    assert cfg.loss.ir_real_bg_neg_weight == 0.15
    assert cfg.loss.ir_real_bg_teacher_thresh == 0.03
    assert cfg.loss.ir_real_bg_student_thresh == 0.20
    assert cfg.loss.ir_real_bg_max_ratio == 2.0
    assert cfg.get_phase(1499) is Phase.PHASE1_RGB_WARMUP
    assert cfg.get_phase(1500) is Phase.PHASE2_TRANSITION
    assert cfg.get_phase(3500) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(8999) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(9000) is Phase.PHASE4_IR_FOCUS


def _pred(probs, boxes, quality_probs):
    return Predictions(
        class_logits=torch.logit(probs.clamp(1e-6, 1.0 - 1e-6)),
        boxes=boxes,
        quality_logits=torch.logit(quality_probs.clamp(1e-6, 1.0 - 1e-6)),
    )


def test_consensus_hm_filter_rejects_single_teacher_outlier_and_keeps_primary_boxes_untouched():
    # Row 0: rgb_teacher high (0.50/0.50), ir_teacher very low (0.04/0.10) -> HM_ens = 0.24 < 0.35 -> REJECTED!
    # Row 1: ir_teacher high (0.60/0.60), rgb_teacher agrees (0.50/0.60) -> HM_ens > 0.55 -> KEPT!
    # Row 2: ir_teacher very high (0.90/0.85), rgb_teacher low (0.10/0.20) -> HM_ens ~ 0.585 -> KEPT!
    ir_probs = torch.tensor([
        [0.04, 0.01, 0.01],
        [0.60, 0.02, 0.02],
        [0.90, 0.01, 0.01],
    ])
    rgb_probs = torch.tensor([
        [0.50, 0.01, 0.01],
        [0.50, 0.02, 0.02],
        [0.10, 0.01, 0.01],
    ])
    ir_q = torch.tensor([0.10, 0.60, 0.85])
    rgb_q = torch.tensor([0.50, 0.60, 0.20])
    ir_boxes = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [10.0, 10.0, 30.0, 30.0],
        [100.0, 100.0, 140.0, 140.0],
    ])
    rgb_boxes = torch.tensor([
        [5.0, 5.0, 15.0, 15.0],
        [20.0, 20.0, 50.0, 50.0],
        [0.0, 0.0, 20.0, 20.0],
    ])

    (fused,) = fuse_teacher_scores_keep_primary_boxes(
        ((_pred(ir_probs, ir_boxes, ir_q),), (_pred(rgb_probs, rgb_boxes, rgb_q),)),
        (0.6, 0.4),
    )
    torch.testing.assert_close(fused.class_logits.sigmoid(), 0.6 * ir_probs + 0.4 * rgb_probs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused.quality_logits.sigmoid(), 0.6 * ir_q + 0.4 * rgb_q, atol=1e-5, rtol=1e-5)
    # No box fusion: boxes MUST equal ir_teacher's raw boxes bit-for-bit!
    assert torch.equal(fused.boxes, ir_boxes)

    s_logits = torch.zeros_like(ir_probs, requires_grad=True)
    s_boxes = (ir_boxes + 2.0).requires_grad_(True)
    s_q = torch.zeros_like(ir_q, requires_grad=True)
    s_pred = Predictions(class_logits=s_logits, boxes=s_boxes, quality_logits=s_q)
    pair_ir = DistillationPair((s_pred,), (_pred(ir_probs, ir_boxes, ir_q),))
    pair_rgb = DistillationPair((s_pred,), (_pred(rgb_probs, rgb_boxes, rgb_q),))
    settings = DistillationSettings(
        top_ratio=1.0, min_hm=0.35, hm_alpha=0.5, hm_beta=0.5,
        uncertainty_alpha=1.0, class_balance_min_share=0.0,
    )
    result = DetectionLossCriterion().consensus_distillation((pair_ir, pair_rgb), (0.6, 0.4), settings)
    assert result.selected_masks[0].tolist() == [False, True, True]
    sum(result.losses.values()).backward()
    assert s_logits.grad[0].abs().sum().item() == 0.0
    assert s_logits.grad[1].abs().sum().item() > 0.0
    assert s_logits.grad[2].abs().sum().item() > 0.0


def test_gentle_confident_bg_mining_requires_both_teachers_bg_and_clear_student_fp():
    # Row 0: selected foreground -> never penalized
    # Row 1: both teachers < 0.03, student fires 0.55 (> 0.20) -> PENALIZED
    # Row 2: ir_teacher < 0.03, rgb_teacher = 0.08 (>= 0.03) -> PROTECTED (0 grad!)
    # Row 3: both teachers < 0.03, student fires 0.15 (<= 0.20) -> PROTECTED (0 grad!)
    s_probs = torch.tensor([
        [0.80, 0.01, 0.01],
        [0.55, 0.01, 0.01],
        [0.75, 0.01, 0.01],
        [0.15, 0.01, 0.01],
    ])
    t_ir_probs = torch.tensor([
        [0.85, 0.01, 0.01],
        [0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01],
    ])
    t_rgb_probs = torch.tensor([
        [0.75, 0.01, 0.01],
        [0.02, 0.01, 0.01],
        [0.08, 0.01, 0.01],
        [0.01, 0.01, 0.01],
    ])
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]]).repeat(4, 1)
    q = torch.full((4,), 0.5)
    s_logits = torch.logit(s_probs).requires_grad_(True)
    pair_ir = DistillationPair(
        (Predictions(s_logits, boxes, torch.zeros(4)),),
        (_pred(t_ir_probs, boxes, q),),
    )
    pair_rgb = DistillationPair(
        (Predictions(s_logits, boxes, torch.zeros(4)),),
        (_pred(t_rgb_probs, boxes, q),),
    )
    sel = (torch.tensor([True, False, False, False]),)

    res = DetectionLossCriterion().confident_background_mining(
        (pair_ir, pair_rgb),
        (sel, sel),
        teacher_thresh=0.03,
        student_thresh=0.20,
        max_ratio=2.0,
        hm_denominator=2.0,
    )
    assert res.metrics["bg_neg_candidates"].item() == 2.0  # rows 1 & 3
    assert res.metrics["bg_neg_mined_count"].item() == 1.0  # only cell (1, 0)
    res.losses["loss_kd_bg_neg"].backward()
    assert s_logits.grad[1, 0].item() > 0.0
    assert s_logits.grad[0].abs().sum().item() == 0.0
    assert s_logits.grad[2].abs().sum().item() == 0.0
    assert s_logits.grad[3].abs().sum().item() == 0.0


def test_trainer_runs_consensus_filter_and_gentle_bg_mining_with_zero_extra_forwards():
    torch.manual_seed(15)
    row = (0, 0, 0, 1)
    schedule = TeacherSchedule(phase1=(0.05, 0.0), phase2=(0.05, 0.0), phase3=(0.05, 0.0), phase4=(0.05, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth", ir_real_consensus_filter=True),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
        loss=LossConfig(
            ir_real_bg_neg_weight=0.15,
            ir_real_bg_teacher_thresh=0.99,  # force candidates on random init
            ir_real_bg_student_thresh=0.0,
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
    for step in range(4):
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
    trainer.global_step = 4
    trainer.ema_initialized = True

    with (
        mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as student_raw,
        mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as teacher_fwd,
    ):
        logs = trainer.train_one_iteration()

    assert student_raw.call_count == 1
    assert teacher_fwd.call_count == 2  # ir_teacher + rgb_teacher only; 0 extra forwards
    assert logs["use_consensus_distill"] == 1.0
    assert logs["bg_neg_mining_weight"] == 0.15
    assert "loss_kd_cls_consensus" in logs
    assert "loss_kd_cls_ir" not in logs
    assert logs["loss_kd_bg_neg"] > 0.0
    assert logs["bg_neg_mined_count"] > 0.0
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())

    # Both toggles are independently ablatable.
    config.gan_bridge.ir_real_consensus_filter = False
    config.loss.ir_real_bg_neg_weight = 0.0
    logs_off = trainer.train_one_iteration()
    assert logs_off["use_consensus_distill"] == 0.0
    assert logs_off["bg_neg_mining_weight"] == 0.0
    assert "loss_kd_cls_ir" in logs_off and "loss_kd_cls_rgb" in logs_off
    assert "loss_kd_bg_neg" not in logs_off


def test_cli_and_step_policy_for_combined_branch():
    cfg = build_training_config(parse_args(["--data_root", "unused"]))
    assert cfg.total_iters == 11000
    assert cfg.gan_bridge.ir_real_consensus_filter is True
    assert cfg.loss.ir_real_bg_neg_weight == 0.15
    assert cfg.loss.ir_real_bg_teacher_thresh == 0.03
    assert cfg.loss.ir_real_bg_student_thresh == 0.20
    assert cfg.loss.ir_real_bg_max_ratio == 2.0

    custom = build_training_config(parse_args([
        "--data_root", "unused",
        "--no-ir-real-consensus-filter",
        "--ir-real-bg-neg-weight", "0.1",
        "--ir-real-bg-teacher-thresh", "0.02",
        "--ir-real-bg-student-thresh", "0.25",
        "--ir-real-bg-max-ratio", "1.5",
    ]))
    assert custom.gan_bridge.ir_real_consensus_filter is False
    assert custom.loss.ir_real_bg_neg_weight == 0.1
    assert custom.loss.ir_real_bg_teacher_thresh == 0.02
    assert custom.loss.ir_real_bg_student_thresh == 0.25
    assert custom.loss.ir_real_bg_max_ratio == 1.5

    # Only ir_real activates consensus filter and bg negative mining.
    for domain, expected in (("rgb", False), ("saga", False), ("ir_gan", False), ("ir_real", True)):
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        c = TrainingConfig(
            workflow="gan_bridge",
            total_iters=10,
            gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
            bridge_schedule=BridgeScheduleConfig(
                phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
        )
        sched = BridgeDomainScheduler(c.bridge_schedule, c.total_iters)
        for s in range(4):
            sched.get_next_domain(s)
        plan = resolve_step(c, sched, 4, ema_initialized=True)
        assert plan.use_consensus_distill is expected
        assert (plan.bg_neg_mining_weight > 0.0) is expected
