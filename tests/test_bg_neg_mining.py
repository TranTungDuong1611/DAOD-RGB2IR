"""Unit and integration tests for 14k schedule and Confident-Background Negative Mining."""

from unittest import mock

import pytest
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
from loss.detection_criterion import DetectionLossCriterion
from models import fcos_models
from models.detector_adapter import DistillationPair, Predictions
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
    # Verify Phase labels at every stage boundary.
    assert cfg.get_phase(0) is Phase.PHASE1_RGB_WARMUP
    assert cfg.get_phase(1999) is Phase.PHASE1_RGB_WARMUP
    assert cfg.get_phase(2000) is Phase.PHASE2_TRANSITION
    assert cfg.get_phase(5499) is Phase.PHASE2_TRANSITION
    assert cfg.get_phase(5500) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(7999) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(8000) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(10999) is Phase.PHASE3_ADAPTATION
    assert cfg.get_phase(11000) is Phase.PHASE4_IR_FOCUS
    assert cfg.get_phase(13999) is Phase.PHASE4_IR_FOCUS


def _pred(logits, boxes=None, quality=None):
    n = logits.shape[0]
    if boxes is None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]]).repeat(n, 1)
    if quality is None:
        quality = torch.zeros(n)
    return Predictions(class_logits=logits, boxes=boxes, quality_logits=quality)


def test_confident_background_mining_requires_all_teachers_bg_and_protects_uncertain_zone():
    # 4 anchors x 3 classes:
    # row 0: selected foreground -> MUST NOT be penalized
    # row 1: both teachers confident bg (p < 0.05), student fires p_s=0.60 on class 0 -> PENALIZED
    # row 2: uncertain (ir_teacher bg 0.02, rgb_teacher unsure 0.12), student fires 0.80 -> PROTECTED (0 grad!)
    # row 3: both teachers confident bg (0.01), student low (0.03 < 0.10) -> NOT MINED (0 grad!)
    s_probs = torch.tensor([
        [0.80, 0.02, 0.02],
        [0.60, 0.02, 0.02],
        [0.80, 0.02, 0.02],
        [0.03, 0.02, 0.02],
    ])
    t_ir_probs = torch.tensor([
        [0.85, 0.01, 0.01],
        [0.01, 0.01, 0.01],
        [0.02, 0.01, 0.01],
        [0.01, 0.01, 0.01],
    ])
    t_rgb_probs = torch.tensor([
        [0.75, 0.01, 0.01],
        [0.02, 0.01, 0.01],
        [0.12, 0.01, 0.01],
        [0.01, 0.01, 0.01],
    ])
    s_logits = torch.logit(s_probs).requires_grad_(True)
    t_ir_logits = torch.logit(t_ir_probs).requires_grad_(True)
    t_rgb_logits = torch.logit(t_rgb_probs).requires_grad_(True)

    pair_ir = DistillationPair((_pred(s_logits),), (_pred(t_ir_logits),))
    pair_rgb = DistillationPair((_pred(s_logits),), (_pred(t_rgb_logits),))
    sel_ir = (torch.tensor([True, False, False, False]),)
    sel_rgb = (torch.tensor([True, False, False, False]),)

    criterion = DetectionLossCriterion(alpha=0.75, gamma=2.0)
    result = criterion.confident_background_mining(
        (pair_ir, pair_rgb),
        (sel_ir, sel_rgb),
        teacher_thresh=0.05,
        student_thresh=0.10,
        max_ratio=3.0,
        hm_denominator=2.0,
    )
    assert result.metrics["bg_neg_candidates"].item() == 2.0  # rows 1 and 3
    assert result.metrics["bg_neg_mined_count"].item() == 1.0  # only cell (1, 0)

    # Exact expected value: 0.75 * 0.6^2 * BCE(logit(0.6), 0) / 2.0
    expected = (
        0.75 * (0.60 ** 2) * (-torch.log(torch.tensor(1.0 - 0.60))) / 2.0
    )
    torch.testing.assert_close(result.losses["loss_kd_bg_neg"], expected, atol=1e-5, rtol=1e-5)

    result.losses["loss_kd_bg_neg"].backward()
    assert t_ir_logits.grad is None
    assert t_rgb_logits.grad is None
    # Positive gradient on (1, 0) pushes the false-positive logit downward; all other rows have exact 0 grad!
    assert s_logits.grad[1, 0].item() > 0.0
    assert s_logits.grad[0].abs().sum().item() == 0.0
    assert s_logits.grad[2].abs().sum().item() == 0.0
    assert s_logits.grad[3].abs().sum().item() == 0.0


def test_confident_background_mining_caps_hard_negatives_and_handles_empty():
    # 30 confident-bg rows all firing above 0.10; 1 selected row, max_ratio=1.0 -> cap = max(16, 1) = 16 cells.
    n = 31
    s_probs = torch.full((n, 3), 0.02)
    s_probs[1:, 0] = torch.linspace(0.15, 0.95, n - 1)
    t_probs = torch.full((n, 3), 0.01)
    t_probs[0, 0] = 0.90
    s_logits = torch.logit(s_probs).requires_grad_(True)
    pair = DistillationPair((_pred(s_logits),), (_pred(torch.logit(t_probs)),))
    sel = (torch.tensor([True] + [False] * (n - 1)),)

    res = DetectionLossCriterion().confident_background_mining(
        (pair,), (sel,), teacher_thresh=0.05, student_thresh=0.10, max_ratio=1.0, hm_denominator=1.0,
    )
    assert res.metrics["bg_neg_mined_count"].item() == 16.0
    res.losses["loss_kd_bg_neg"].backward()
    # Highest-prob rows (15..30, top 16) receive positive grad; lower-prob rows (1..14) receive 0 grad.
    assert (s_logits.grad[15:, 0] > 0).all()
    assert s_logits.grad[1:15, 0].abs().sum().item() == 0.0

    # Empty mined case returns differentiable zero.
    s_low = torch.logit(torch.full((4, 3), 0.02)).requires_grad_(True)
    pair_empty = DistillationPair((_pred(s_low),), (_pred(torch.logit(torch.full((4, 3), 0.01))),))
    res_empty = DetectionLossCriterion().confident_background_mining(
        (pair_empty,), ((torch.zeros(4, dtype=torch.bool),),),
        teacher_thresh=0.05, student_thresh=0.10, max_ratio=3.0, hm_denominator=1.0,
    )
    assert res_empty.metrics["bg_neg_mined_count"].item() == 0.0
    assert res_empty.losses["loss_kd_bg_neg"].item() == 0.0
    res_empty.losses["loss_kd_bg_neg"].backward()
    assert s_low.grad is not None and s_low.grad.abs().sum().item() == 0.0


def test_loss_config_validates_bg_neg_mining_params():
    with pytest.raises(ValueError):
        LossConfig(ir_real_bg_neg_weight=-0.1)
    with pytest.raises(ValueError):
        LossConfig(ir_real_bg_teacher_thresh=1.5)
    with pytest.raises(ValueError):
        LossConfig(ir_real_bg_student_thresh=-0.01)
    with pytest.raises(ValueError):
        LossConfig(ir_real_bg_max_ratio=0.0)


@pytest.mark.parametrize("stage_idx,domain,bg_weight,expected", [
    (0, "rgb", 0.5, 0.0),
    (1, "saga", 0.5, 0.0),
    (1, "ir_gan", 0.5, 0.0),
    (2, "rgb", 0.5, 0.0),
    (2, "saga", 0.5, 0.0),
    (2, "ir_gan", 0.5, 0.0),
    (2, "ir_real", 0.5, 0.5),
    (3, "ir_real", 0.5, 0.5),
    (4, "ir_real", 0.5, 0.5),
    (2, "ir_real", 0.0, 0.0),
])
def test_step_policy_enables_bg_neg_mining_only_on_ir_real(stage_idx, domain, bg_weight, expected):
    if stage_idx == 0:
        ratios = ((1, 0, 0, 0),) * 5
    else:
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        ratios = ((1, 0, 0, 0),) + (row,) * 4
    config = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        loss=LossConfig(ir_real_bg_neg_weight=bg_weight),
        total_iters=10,
        bridge_schedule=BridgeScheduleConfig(phase_ratios=ratios),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    target_step = stage_idx * 2
    for step in range(target_step):
        scheduler.get_next_domain(step)
    plan = resolve_step(config, scheduler, target_step, ema_initialized=stage_idx >= 1)
    assert plan.bg_neg_mining_weight == expected
    assert plan.log_metadata(did_step=True, ema_initialized=stage_idx >= 1)["bg_neg_mining_weight"] == expected


def test_trainer_ir_real_bg_neg_mining_uses_zero_extra_forwards():
    torch.manual_seed(11)
    row = (0, 0, 0, 1)
    schedule = TeacherSchedule(phase1=(0.05, 0.0), phase2=(0.05, 0.0), phase3=(0.05, 0.0), phase4=(0.05, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        bridge_schedule=BridgeScheduleConfig(phase_ratios=((1, 0, 0, 0),) + (row,) * 4),
        loss=LossConfig(
            ir_real_bg_neg_weight=0.5,
            ir_real_bg_teacher_thresh=0.99,  # force confident-bg candidates on random init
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
    assert logs["bg_neg_mining_weight"] == 0.5
    assert logs["bg_neg_candidates"] > 0.0
    assert logs["bg_neg_mined_count"] > 0.0
    assert logs["loss_kd_bg_neg"] > 0.0
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())


def test_cli_parses_bg_neg_mining_flags():
    default_cfg = build_training_config(parse_args(["--data_root", "unused"]))
    assert default_cfg.total_iters == 14000
    assert default_cfg.loss.ir_real_bg_neg_weight == 0.5
    assert default_cfg.loss.ir_real_bg_teacher_thresh == 0.05
    assert default_cfg.loss.ir_real_bg_student_thresh == 0.10
    assert default_cfg.loss.ir_real_bg_max_ratio == 3.0

    custom_cfg = build_training_config(parse_args([
        "--data_root", "unused",
        "--ir-real-bg-neg-weight", "0.25",
        "--ir-real-bg-teacher-thresh", "0.03",
        "--ir-real-bg-student-thresh", "0.15",
        "--ir-real-bg-max-ratio", "2.0",
    ]))
    assert custom_cfg.loss.ir_real_bg_neg_weight == 0.25
    assert custom_cfg.loss.ir_real_bg_teacher_thresh == 0.03
    assert custom_cfg.loss.ir_real_bg_student_thresh == 0.15
    assert custom_cfg.loss.ir_real_bg_max_ratio == 2.0
