"""Unit and integration tests for 14k schedule and Dual-Teacher Consensus Fusion."""

from unittest import mock

import pytest
import torch

from config import (
    AugConfig,
    BridgeScheduleConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    Phase,
    RandomMonoCLAHEBezierConfig,
    TeacherSchedule,
    TrainingConfig,
)
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from loss.detection_criterion import DetectionLossCriterion, fuse_teacher_predictions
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


def test_default_14k_schedule_stage_boundaries_and_phase_durations():
    cfg = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    assert cfg.total_iters == 14000
    ends = cfg.bridge_schedule.phase_ends(cfg.total_iters)
    assert ends == (2000, 5500, 8000, 11000, 14000)
    durations = [ends[0]] + [ends[i] - ends[i - 1] for i in range(1, 5)]
    assert durations == [2000, 3500, 2500, 3000, 3000]
    assert cfg.optimizer.warmup_iters == 1000
    assert cfg.ema.start_steps == 1000
    assert cfg.get_phase(1999) is Phase.PHASE1_RGB_WARMUP
    assert cfg.get_phase(2000) is Phase.PHASE2_TRANSITION
    assert cfg.get_phase(5500) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(10999) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(11000) is Phase.PHASE4_IR_FOCUS


def _pred(probs, boxes, quality_probs):
    return Predictions(
        class_logits=torch.logit(probs.clamp(1e-6, 1.0 - 1e-6)),
        boxes=boxes,
        quality_logits=torch.logit(quality_probs.clamp(1e-6, 1.0 - 1e-6)),
    )


def test_fuse_teacher_predictions_suppresses_single_teacher_fp_and_weights_boxes_by_hm():
    # Row 0: Single-teacher FP (rgb_teacher hallucinates 0.50/0.50, ir_teacher says 0.04/0.10)
    #   with w_ir=0.6, w_rgb=0.4 -> p_ens=0.224, q_ens=0.26 -> HM_ens=0.241 < 0.35 (filtered out!)
    # Row 1: Strong agreement (ir=0.60/0.60, rgb=0.50/0.60) -> HM_ens > 0.55 (selected, smooth box avg)
    # Row 2: Nighttime IR-only object (ir=0.90/0.85, rgb=0.10/0.20) -> HM_ens ~ 0.585 (kept!)
    #   and box must be dominated by ir_teacher (~90% share, NOT naive 60/40!)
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
        [0.0, 0.0, 10.0, 10.0],
        [14.0, 14.0, 34.0, 34.0],
        [0.0, 0.0, 20.0, 20.0],  # garbage box where rgb_teacher didn't see the IR object
    ])

    (fused,), (ir_share,) = fuse_teacher_predictions(
        ((_pred(ir_probs, ir_boxes, ir_q),), (_pred(rgb_probs, rgb_boxes, rgb_q),)),
        (0.6, 0.4),
        hm_alpha=0.5,
        hm_beta=0.5,
    )
    p_ens = fused.class_logits.sigmoid()
    q_ens = fused.quality_logits.sigmoid()
    torch.testing.assert_close(p_ens, 0.6 * ir_probs + 0.4 * rgb_probs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q_ens, 0.6 * ir_q + 0.4 * rgb_q, atol=1e-5, rtol=1e-5)

    # Row 2 IR box share must be ~0.90 (far above raw stage weight 0.60), keeping fused box close to ir_boxes[2].
    assert ir_share[2].item() > 0.88
    assert fused.boxes[2, 0].item() > 88.0

    # Now run consensus_distillation with min_hm=0.35 -> row 0 (single-teacher FP) MUST be rejected, rows 1 & 2 kept!
    s_logits = torch.zeros_like(ir_probs, requires_grad=True)
    s_boxes = ir_boxes.clone().requires_grad_(True)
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
    assert result.metrics["kd_selected_count"].item() == 2.0
    assert 0.5 < result.metrics["consensus_box_ir_share"].item() < 1.0

    sum(result.losses.values()).backward()
    assert s_logits.grad is not None
    # Rejected row 0 receives zero gradient; selected rows 1 & 2 receive non-zero gradient.
    assert s_logits.grad[0].abs().sum().item() == 0.0
    assert s_logits.grad[1].abs().sum().item() > 0.0
    assert s_logits.grad[2].abs().sum().item() > 0.0


def test_gan_bridge_config_validates_consensus_flag():
    with pytest.raises(ValueError):
        GANBridgeConfig(ir_real_consensus_fusion="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize("stage_idx,domain,consensus_on,rgb_weights,expected", [
    (0, "rgb", True, (0.0, 0.0, 0.5, 0.4, 0.3), False),
    (1, "saga", True, (0.0, 0.0, 0.5, 0.4, 0.3), False),
    (1, "ir_gan", True, (0.0, 0.0, 0.5, 0.4, 0.3), False),
    (2, "saga", True, (0.0, 0.0, 0.5, 0.4, 0.3), False),
    (2, "ir_gan", True, (0.0, 0.0, 0.5, 0.4, 0.3), False),
    (2, "ir_real", True, (0.0, 0.0, 0.5, 0.4, 0.3), True),
    (3, "ir_real", True, (0.0, 0.0, 0.5, 0.4, 0.3), True),
    (4, "ir_real", True, (0.0, 0.0, 0.5, 0.4, 0.3), True),
    (2, "ir_real", False, (0.0, 0.0, 0.5, 0.4, 0.3), False),
    # Single-teacher ir_real (rgb_weight=0) gracefully falls back to non-consensus.
    (2, "ir_real", True, (0.0, 0.0, 0.0, 0.0, 0.0), False),
])
def test_step_policy_enables_consensus_only_on_dual_teacher_ir_real(
    stage_idx, domain, consensus_on, rgb_weights, expected,
):
    if stage_idx == 0:
        ratios = ((1, 0, 0, 0),) * 5
    else:
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        ratios = ((1, 0, 0, 0),) + (row,) * 4
    config = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            ir_real_rgb_teacher_weights=rgb_weights,
            ir_real_consensus_fusion=consensus_on,
        ),
        total_iters=10,
        bridge_schedule=BridgeScheduleConfig(phase_ratios=ratios),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    target_step = stage_idx * 2
    for step in range(target_step):
        scheduler.get_next_domain(step)
    plan = resolve_step(config, scheduler, target_step, ema_initialized=stage_idx >= 1)
    assert plan.use_consensus_distill is expected
    assert plan.log_metadata(did_step=True, ema_initialized=stage_idx >= 1)["use_consensus_distill"] == float(expected)


def test_trainer_ir_real_consensus_runs_single_kd_pass_and_zero_extra_forwards():
    torch.manual_seed(12)
    row = (0, 0, 0, 1)
    schedule = TeacherSchedule(phase1=(0.05, 0.0), phase2=(0.05, 0.0), phase3=(0.05, 0.0), phase4=(0.05, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth", ir_real_consensus_fusion=True),
        bridge_schedule=BridgeScheduleConfig(phase_ratios=((1, 0, 0, 0),) + (row,) * 4),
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
    assert "loss_kd_cls_consensus" in logs
    assert "loss_kd_box_consensus" in logs
    assert "loss_kd_cls_ir" not in logs
    assert "loss_kd_cls_rgb" not in logs
    assert "consensus_box_ir_share_consensus" in logs
    assert logs["ema_target"] == "ir"
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())

    # Ablation toggle: ir_real_consensus_fusion=False restores separate ir + rgb KD passes.
    config.gan_bridge.ir_real_consensus_fusion = False
    logs_off = trainer.train_one_iteration()
    assert logs_off["use_consensus_distill"] == 0.0
    assert "loss_kd_cls_ir" in logs_off and "loss_kd_cls_rgb" in logs_off
    assert "loss_kd_cls_consensus" not in logs_off


def test_cli_parses_consensus_fusion_flag():
    default_cfg = build_training_config(parse_args(["--data_root", "unused"]))
    assert default_cfg.total_iters == 14000
    assert default_cfg.gan_bridge.ir_real_consensus_fusion is True

    off_cfg = build_training_config(parse_args(["--data_root", "unused", "--no-ir-real-consensus-fusion"]))
    assert off_cfg.gan_bridge.ir_real_consensus_fusion is False
