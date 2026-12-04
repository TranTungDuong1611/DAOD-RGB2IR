"""Unit and integration tests for Consensus v2 on ir_real and the 11k bridge schedule."""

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
from loss.detection_criterion import DetectionLossCriterion, build_consensus_v2_masks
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


def test_11k_bridge_defaults_and_original_ir_phase4_thresholds():
    cfg = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    assert cfg.total_iters == 11000
    assert cfg.bridge_schedule.phase_fractions == (0.13636, 0.31818, 0.54545, 0.81818, 1.0)
    ends = cfg.bridge_schedule.phase_ends(cfg.total_iters)
    assert ends == (1500, 3500, 6000, 9000, 11000)
    durations = tuple(b - a for a, b in zip((0,) + ends[:-1], ends))
    assert durations == (1500, 2000, 2500, 3000, 2000)
    assert cfg.optimizer.warmup_iters == 1000
    assert cfg.ema.start_steps == 750
    assert cfg.gan_bridge.ir_real_consensus_filter is True
    # Original IR Phase 4 threshold must remain untouched.
    assert cfg.distill.ir_teacher.phase4 == (0.030, 0.25)


def test_consensus_v2_masks_and_dual_teacher_box_preservation():
    # 5 anchors across 1 image covering all 5 Consensus v2 behaviors:
    # row 0: car, both strong (IR=0.80, RGB=0.70) -> BOTH distill with their own boxes
    # row 1: person, weak single-teacher FP (IR=0.40, RGB=0.02 -> p_ens=0.248 < 0.35) -> NEITHER distills
    # row 2: person, strong nighttime IR-only (IR=0.80, RGB=0.05 -> p_ens=0.50 >= 0.35) -> ONLY IR distills
    # row 3: bicycle, RGB-only (IR=0.05, RGB=0.30 >= 0.35*0.75=0.2625 -> p_ens=0.15) -> PROTECTED, ONLY RGB distills
    # row 4: bicycle, both strong (IR=0.55, RGB=0.50) -> BOTH distill with their own boxes
    ir_probs = torch.tensor([
        [0.01, 0.80, 0.01],  # row 0: car
        [0.40, 0.01, 0.01],  # row 1: person (weak IR-only FP)
        [0.80, 0.01, 0.01],  # row 2: person (strong nighttime IR-only)
        [0.01, 0.01, 0.05],  # row 3: bicycle (IR misses)
        [0.01, 0.01, 0.55],  # row 4: bicycle (IR sees)
    ], dtype=torch.float32)
    rgb_probs = torch.tensor([
        [0.01, 0.70, 0.01],  # row 0: car
        [0.02, 0.01, 0.01],  # row 1: person (RGB sees background)
        [0.05, 0.01, 0.01],  # row 2: person (RGB blind at night)
        [0.01, 0.01, 0.30],  # row 3: bicycle (RGB sees)
        [0.01, 0.01, 0.50],  # row 4: bicycle (RGB sees)
    ], dtype=torch.float32)

    q_logits = torch.full((5,), 10.0)  # sigmoid ~ 1.0
    ir_boxes = torch.tensor([
        [10.0, 10.0, 40.0, 40.0],
        [10.0, 10.0, 30.0, 30.0],
        [20.0, 20.0, 50.0, 50.0],
        [0.0, 0.0, 5.0, 5.0],       # garbage IR box on row 3
        [5.0, 5.0, 25.0, 25.0],
    ])
    rgb_boxes = torch.tensor([
        [14.0, 14.0, 44.0, 44.0],   # distinct RGB box on row 0
        [10.0, 10.0, 30.0, 30.0],
        [0.0, 0.0, 5.0, 5.0],       # garbage RGB box on row 2
        [30.0, 30.0, 55.0, 55.0],   # good RGB bicycle box on row 3
        [8.0, 8.0, 28.0, 28.0],     # distinct RGB box on row 4
    ])

    ir_preds = (Predictions(torch.logit(ir_probs), ir_boxes, q_logits),)
    rgb_preds = (Predictions(torch.logit(rgb_probs), rgb_boxes, q_logits),)

    settings = DistillationSettings(
        top_ratio=1.0,
        min_hm=0.35,
        hm_alpha=1.0,
        hm_beta=0.0,
        class_balance_min_share=0.15,
        class_min_hm_scales=(1.0, 1.0, 0.75),
    )

    masks_ir, masks_rgb = build_consensus_v2_masks(
        (ir_preds, rgb_preds),
        teacher_weights=(0.6, 0.4),
        settings=settings,
    )
    assert masks_ir[0].tolist() == [True, False, True, False, True]
    assert masks_rgb[0].tolist() == [True, False, False, True, True]

    # Verify gradients through forced_selected distillation for both teachers.
    criterion = DetectionLossCriterion()
    s_cls = torch.zeros(5, 3, requires_grad=True)
    s_boxes = torch.tensor([
        [12.0, 12.0, 42.0, 42.0],
        [12.0, 12.0, 32.0, 32.0],
        [22.0, 22.0, 52.0, 52.0],
        [28.0, 28.0, 53.0, 53.0],
        [6.0, 6.0, 26.0, 26.0],
    ], requires_grad=True)
    s_q = torch.zeros(5, requires_grad=True)
    student_preds = (Predictions(s_cls, s_boxes, s_q),)

    res_ir = criterion.distillation(
        DistillationPair(student_preds, ir_preds), settings, forced_selected=masks_ir,
    )
    res_rgb = criterion.distillation(
        DistillationPair(student_preds, rgb_preds), settings, forced_selected=masks_rgb,
    )
    assert res_ir.metrics["kd_selected_count"] == 3.0
    assert res_rgb.metrics["kd_selected_count"] == 3.0

    # Check individual teacher box gradients prove row 2 only uses IR, row 3 only uses RGB, row 1 has zero grad.
    res_ir.losses["loss_kd_box"].backward(retain_graph=True)
    grad_box_ir = s_boxes.grad.detach().clone()
    s_boxes.grad.zero_()
    res_rgb.losses["loss_kd_box"].backward(retain_graph=True)
    grad_box_rgb = s_boxes.grad.detach().clone()
    s_boxes.grad.zero_()

    # Row 0 (car both) & row 4 (bicycle both): both teachers push student boxes in opposite directions!
    assert grad_box_ir[0].abs().sum() > 0 and grad_box_rgb[0].abs().sum() > 0
    assert grad_box_ir[0, 0] > 0 and grad_box_rgb[0, 0] < 0  # IR pulls left (10), RGB pulls right (14)
    assert grad_box_ir[4].abs().sum() > 0 and grad_box_rgb[4].abs().sum() > 0
    # Row 1 (single-teacher FP): zero box & cls grad from BOTH teachers.
    assert grad_box_ir[1].abs().sum() == 0 and grad_box_rgb[1].abs().sum() == 0
    # Row 2 (nighttime IR-only person): IR pulls box, RGB produces EXACT zero grad (garbage RGB box excluded!).
    assert grad_box_ir[2].abs().sum() > 0 and grad_box_rgb[2].abs().sum() == 0
    # Row 3 (protected RGB-only bicycle): RGB pulls box, IR produces EXACT zero grad (garbage IR box excluded!).
    assert grad_box_ir[3].abs().sum() == 0 and grad_box_rgb[3].abs().sum() > 0

    total_cls = 0.6 * res_ir.losses["loss_kd_cls"] + 0.4 * res_rgb.losses["loss_kd_cls"]
    total_cls.backward()
    assert s_cls.grad[1].abs().sum() == 0
    assert s_cls.grad[0].abs().sum() > 0
    assert s_cls.grad[2].abs().sum() > 0
    assert s_cls.grad[3].abs().sum() > 0
    assert s_cls.grad[4].abs().sum() > 0


def test_consensus_v2_masks_multi_image_and_edge_cases():
    settings = DistillationSettings(top_ratio=1.0, min_hm=0.35, hm_alpha=1.0, hm_beta=0.0)
    # Multi-image batch splits masks cleanly by per-image anchor count.
    img1 = Predictions(torch.logit(torch.tensor([[0.01, 0.8, 0.01]])), torch.zeros(1, 4), torch.full((1,), 10.0))
    img2 = Predictions(
        torch.logit(torch.tensor([[0.01, 0.05, 0.01], [0.01, 0.01, 0.7]])),
        torch.zeros(2, 4),
        torch.full((2,), 10.0),
    )
    masks_a, masks_b = build_consensus_v2_masks(((img1, img2), (img1, img2)), (0.6, 0.4), settings)
    assert len(masks_a) == 2 and len(masks_b) == 2
    assert masks_a[0].tolist() == [True]
    assert masks_a[1].tolist() == [False, True]

    # Zero anchors per image returns empty boolean masks cleanly.
    empty = Predictions(torch.empty(0, 3), torch.empty(0, 4), torch.empty(0))
    m0, m1 = build_consensus_v2_masks(((empty,), (empty,)), (0.5, 0.5), settings)
    assert m0[0].shape == (0,) and m0[0].dtype == torch.bool
    assert m1[0].shape == (0,) and m1[0].dtype == torch.bool

    # Validation errors on bad inputs.
    with pytest.raises(ValueError):
        build_consensus_v2_masks(((img1,),), (1.0,), settings)
    with pytest.raises(ValueError):
        build_consensus_v2_masks(((img1,), (img1,)), (0.0, 0.0), settings)
    with pytest.raises(ValueError):
        build_consensus_v2_masks(((img1,), (img2,)), (0.5, 0.5), settings)
    with pytest.raises(ValueError, match="forced_selected"):
        DetectionLossCriterion().distillation(
            DistillationPair((img2,), (img2,)),
            settings,
            forced_selected=(torch.tensor([True]),),
        )


def test_step_policy_enables_consensus_only_on_ir_real_dual_teacher():
    for domain in ("rgb", "saga", "ir_gan", "ir_real"):
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        cfg = TrainingConfig(
            workflow="gan_bridge",
            total_iters=10,
            gan_bridge=GANBridgeConfig(checkpoint="fixture.pth", ir_real_consensus_filter=True),
            bridge_schedule=BridgeScheduleConfig(
                phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
        )
        sched = BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters)
        for step in range(4):
            sched.get_next_domain(step)
        plan = resolve_step(cfg, sched, 4, ema_initialized=True)
        expected = domain == "ir_real"
        assert plan.use_consensus_distill is expected
        assert plan.log_metadata(did_step=True, ema_initialized=True)["use_consensus_distill"] == float(expected)

    # Disabling via flag OR zeroing ir_real RGB weights turns use_consensus_distill off.
    ir_ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
    for gb_kwargs in (
        {"ir_real_consensus_filter": False},
        {"ir_real_consensus_filter": True, "ir_real_rgb_teacher_weights": (0.0, 0.0, 0.0, 0.0, 0.0)},
    ):
        cfg = TrainingConfig(
            workflow="gan_bridge",
            total_iters=10,
            gan_bridge=GANBridgeConfig(checkpoint="fixture.pth", **gb_kwargs),
            bridge_schedule=BridgeScheduleConfig(
                phase_ratios=ir_ratios,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
        )
        sched = BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters)
        for step in range(4):
            sched.get_next_domain(step)
        plan = resolve_step(cfg, sched, 4, ema_initialized=True)
        assert plan.use_consensus_distill is False


def _make_real_fcos_ir_real_trainer(*, consensus_filter: bool):
    ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
    schedule = TeacherSchedule(phase1=(1.0, 0.0), phase2=(1.0, 0.0), phase3=(1.0, 0.0), phase4=(1.0, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            ir_real_consensus_filter=consensus_filter,
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=ratios,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
        loss=LossConfig(color_consistency_weight=0.5, gan_feature_consistency_weight=0.25),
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
    return trainer


def test_trainer_ir_real_consensus_v2_runs_with_zero_extra_forwards_and_ablation_flag():
    torch.manual_seed(17)
    trainer_on = _make_real_fcos_ir_real_trainer(consensus_filter=True)
    with (
        mock.patch.object(trainer_on.student, "raw", wraps=trainer_on.student.raw) as spy_raw,
        mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as spy_teacher,
        mock.patch.object(
            trainer_on.student,
            "build_consensus_masks_from_outputs",
            wraps=trainer_on.student.build_consensus_masks_from_outputs,
        ) as spy_consensus,
    ):
        logs_on = trainer_on.train_one_iteration()

    assert spy_raw.call_count == 1
    assert spy_teacher.call_count == 2
    assert spy_consensus.call_count == 1
    assert logs_on["domain"] == "ir_real"
    assert logs_on["teacher_names"] == "ir,rgb"
    assert logs_on["use_consensus_distill"] == 1.0
    assert "loss_kd_cls_ir" in logs_on and "loss_kd_box_ir" in logs_on
    assert "loss_kd_cls_rgb" in logs_on and "loss_kd_box_rgb" in logs_on
    assert torch.isfinite(torch.tensor(logs_on["total_loss"]))
    assert trainer_on.ema_updates == {"rgb": 0, "ir": 1}
    assert all(p.grad is None for p in trainer_on.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer_on.ir_teacher.parameters())

    # Ablation flag cleanly bypasses consensus mask builder and runs independent dual-teacher KD.
    torch.manual_seed(17)
    trainer_off = _make_real_fcos_ir_real_trainer(consensus_filter=False)
    with (
        mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as spy_teacher_off,
        mock.patch.object(
            trainer_off.student,
            "build_consensus_masks_from_outputs",
            wraps=trainer_off.student.build_consensus_masks_from_outputs,
        ) as spy_consensus_off,
    ):
        logs_off = trainer_off.train_one_iteration()

    assert spy_teacher_off.call_count == 2
    assert spy_consensus_off.call_count == 0
    assert logs_off["use_consensus_distill"] == 0.0
    assert "loss_kd_cls_ir" in logs_off and "loss_kd_cls_rgb" in logs_off


def test_cli_and_config_validation_for_ir_real_consensus_filter():
    default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cfg.total_iters == 11000
    assert default_cfg.gan_bridge.ir_real_consensus_filter is True

    off_cfg = build_training_config(parse_args(["--data_root", "synthetic", "--no-ir-real-consensus-filter"]))
    assert off_cfg.gan_bridge.ir_real_consensus_filter is False

    on_cfg = build_training_config(parse_args(["--data_root", "synthetic", "--ir-real-consensus-filter"]))
    assert on_cfg.gan_bridge.ir_real_consensus_filter is True

    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="ir_real_consensus_filter"):
            GANBridgeConfig(ir_real_consensus_filter=bad)
