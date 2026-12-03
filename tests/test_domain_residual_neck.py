"""Unit and integration tests for post-FPN Domain SE Residual Neck v2."""

from collections import OrderedDict
from pathlib import Path
import tempfile
from unittest import mock

import pytest
import torch
from torchvision.models.detection import FCOS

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
import evaluate_coco
from evaluator import TrainingEvaluator
from example_flir import build_training_config, parse_args
from loss.detection_criterion import DetectionLossCriterion
from models import fcos_models
from models.domain_residual_neck import (
    DomainBottleneck,
    DomainResidualNeck,
    SEBlock,
    normalize_domain,
)
from models.fcos_models import build_fcos_model, build_fcos_trio
from scheduler import BridgeDomainScheduler
from test_fcos_adapter import TinyBackbone
from test_gan_bridge import FirstChannelGenerator
from trainer import CurriculumDomainAdaptationTrainer
from training.checkpointing import load_checkpoint, save_checkpoint
from training.data_flow import RouteDataFlow
from training.gan_bridge import FrozenGANTranslator
from training.step_policy import resolve_step


def _tiny_fcos_detector(**kwargs):
    return FCOS(
        TinyBackbone(),
        num_classes=kwargs.get("num_classes", 91),
        min_size=kwargs.get("min_size", (64,)),
        max_size=kwargs.get("max_size", 128),
        score_thresh=kwargs.get("score_thresh", 0.0),
        nms_thresh=kwargs.get("nms_thresh", 1.0),
        detections_per_img=kwargs.get("detections_per_img", 20),
        topk_candidates=kwargs.get("topk_candidates", 20),
    )


def _make_neck_bridge_trainer(
    domain: str,
    stage_idx: int,
    *,
    domain_neck_enabled: bool = True,
    ema_initialized: bool | None = None,
    ir_neck_initialized: bool | None = None,
):
    row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    schedule = TeacherSchedule(phase1=(1.0, 0.0), phase2=(1.0, 0.0), phase3=(1.0, 0.0), phase4=(1.0, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        model=FCOSModelConfig(
            weights=None,
            pretrained_backbone=False,
            min_sizes=(64,),
            max_size=128,
            domain_neck_enabled=domain_neck_enabled,
            domain_neck_bottleneck_channels=16,
            domain_neck_se_reduction=4,
        ),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        bridge_schedule=BridgeScheduleConfig(phase_ratios=((1, 0, 0, 0),) + (row,) * 4),
        loss=LossConfig(
            color_consistency_weight=0.5,
            gan_feature_consistency_weight=0.25,
            feature_consistency_stage5_scale=0.5,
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
    student, rgb_teacher, ir_teacher = build_fcos_trio(config, detector_builder=_tiny_fcos_detector)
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
        optimizer=torch.optim.SGD(student.parameters(), lr=0.01),
        config=config,
        data_flow=data_flow,
        scheduler=scheduler,
    )
    trainer.global_step = target_step
    trainer.ema_initialized = (stage_idx >= 1) if ema_initialized is None else ema_initialized
    trainer.ir_neck_initialized = (stage_idx >= 1) if ir_neck_initialized is None else ir_neck_initialized
    return trainer, rgb_images, ir_images


def test_normalize_domain_accepts_rgb_ir_thermal_and_rejects_invalid():
    assert normalize_domain("rgb") == "rgb"
    assert normalize_domain(" RGB ") == "rgb"
    assert normalize_domain("ir") == "ir"
    assert normalize_domain("IR") == "ir"
    assert normalize_domain("thermal") == "ir"
    assert normalize_domain(" Thermal ") == "ir"
    with pytest.raises(TypeError):
        normalize_domain(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        normalize_domain("hsv")


def test_domain_bottleneck_starts_as_exact_identity_without_skip_conv_or_trailing_relu():
    torch.manual_seed(0)
    block = DomainBottleneck(in_channels=16, mid_channels=4, out_channels=16, reduction=4)
    assert not hasattr(block, "skip")
    assert isinstance(block.gamma_rgb, torch.nn.Parameter)
    assert isinstance(block.gamma_ir, torch.nn.Parameter)
    assert block.gamma_rgb.item() == 0.0
    assert block.gamma_ir.item() == 0.0

    # Signed tensor containing both negative and positive FPN-like values.
    x = torch.randn(2, 16, 8, 8)
    assert (x < 0).any()
    out_rgb = block(x, "rgb")
    out_ir = block(x, "ir")
    assert torch.equal(out_rgb, x)
    assert torch.equal(out_ir, x)


def test_domain_bottleneck_gradient_flows_to_gamma_at_step_one_and_isolates_domains():
    torch.manual_seed(1)
    block = DomainBottleneck(in_channels=16, mid_channels=4, out_channels=16, reduction=4)
    x = torch.randn(2, 16, 6, 6)
    target = torch.randn_like(x)

    # Step 1 (gamma_rgb == 0): dL/d(gamma_rgb) must be non-zero so the gate can open immediately.
    loss = (block(x, "rgb") - target).pow(2).mean()
    loss.backward()
    assert block.gamma_rgb.grad is not None and block.gamma_rgb.grad.abs().item() > 0.0
    assert block.gamma_ir.grad is None
    assert all(p.grad is None for p in block.ir_adapter.parameters())
    assert all(p.grad is None for p in block.ir_se.parameters())

    # Open gamma_rgb, then verify RGB backward updates only RGB + shared params, never IR.
    with torch.no_grad():
        block.gamma_rgb.fill_(0.25)
    block.zero_grad(set_to_none=True)
    (block(x, "rgb") - target).pow(2).mean().backward()
    assert block.gamma_rgb.grad is not None and block.gamma_rgb.grad.abs().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.rgb_adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.rgb_se.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.conv2.parameters())
    assert block.gamma_ir.grad is None
    assert all(p.grad is None for p in block.ir_adapter.parameters())
    assert all(p.grad is None for p in block.ir_se.parameters())

    # Open gamma_ir, then verify IR backward updates only IR + shared params, never RGB.
    with torch.no_grad():
        block.gamma_ir.fill_(0.25)
    block.zero_grad(set_to_none=True)
    (block(x, "ir") - target).pow(2).mean().backward()
    assert block.gamma_ir.grad is not None and block.gamma_ir.grad.abs().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.ir_adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.ir_se.parameters())
    assert block.gamma_rgb.grad is None
    assert all(p.grad is None for p in block.rgb_adapter.parameters())
    assert all(p.grad is None for p in block.rgb_se.parameters())


def test_domain_residual_neck_warm_start_copies_adapter_se_and_gamma():
    torch.manual_seed(2)
    neck = DomainResidualNeck(channels=16, bottleneck_channels=4, num_levels=5, se_reduction=4)
    with torch.no_grad():
        for idx, block in enumerate(neck.blocks):
            block.rgb_adapter.weight.fill_(0.1 * (idx + 1))
            block.rgb_adapter.bias.fill_(0.05 * (idx + 1))
            for p in block.rgb_se.parameters():
                p.add_(0.2)
            block.gamma_rgb.fill_(0.3 + 0.1 * idx)
            block.ir_adapter.weight.zero_()
            block.gamma_ir.zero_()

    features = OrderedDict((str(i), torch.randn(1, 16, 8, 8)) for i in range(5))
    before_rgb = neck(features, domain="rgb")
    before_ir = neck(features, domain="ir")
    assert not torch.allclose(before_rgb["0"], before_ir["0"])

    neck.initialize_ir_from_rgb()
    for block in neck.blocks:
        torch.testing.assert_close(block.ir_adapter.weight, block.rgb_adapter.weight)
        torch.testing.assert_close(block.ir_adapter.bias, block.rgb_adapter.bias)
        torch.testing.assert_close(block.gamma_ir, block.gamma_rgb)
        for p_ir, p_rgb in zip(block.ir_se.parameters(), block.rgb_se.parameters()):
            torch.testing.assert_close(p_ir, p_rgb)

    after_rgb = neck(features, domain="rgb")
    after_ir = neck(features, domain="ir")
    for key in features:
        torch.testing.assert_close(after_ir[key], after_rgb[key])

    with pytest.raises(ValueError):
        neck(OrderedDict([("0", features["0"])]), domain="rgb")


def test_validation_rejects_invalid_neck_dimensions():
    with pytest.raises(ValueError):
        SEBlock(0, 4)
    with pytest.raises(ValueError):
        SEBlock(True, 4)
    with pytest.raises(ValueError):
        DomainBottleneck(16, 4, 32, 4)
    with pytest.raises(ValueError):
        DomainResidualNeck(16, 0, 5, 4)
    with pytest.raises(ValueError):
        FCOSModelConfig(domain_neck_enabled="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FCOSModelConfig(domain_neck_bottleneck_channels=0)
    with pytest.raises(ValueError):
        FCOSModelConfig(domain_neck_se_reduction=False)  # type: ignore[arg-type]


def test_build_fcos_model_wires_neck_and_post_neck_feature_consistency():
    torch.manual_seed(3)
    cfg_on = TrainingConfig(
        model=FCOSModelConfig(
            weights=None,
            pretrained_backbone=False,
            min_sizes=(64,),
            max_size=128,
            domain_neck_enabled=True,
            domain_neck_bottleneck_channels=16,
            domain_neck_se_reduction=4,
        )
    )
    cfg_off = TrainingConfig(
        model=FCOSModelConfig(
            weights=None,
            pretrained_backbone=False,
            min_sizes=(64,),
            max_size=128,
            domain_neck_enabled=False,
        )
    )
    model_on = build_fcos_model(cfg_on, detector_builder=_tiny_fcos_detector)
    model_off = build_fcos_model(cfg_off, detector_builder=_tiny_fcos_detector)
    assert model_off.adapter.domain_neck is None
    neck = model_on.adapter.domain_neck
    assert isinstance(neck, DomainResidualNeck)
    assert neck.channels == TinyBackbone.out_channels
    assert neck.bottleneck_channels == 16
    assert neck.num_levels == 5
    assert neck.se_reduction == 4
    assert model_on.adapter.supports_domain_routing is True

    # Open gamma_ir so post-neck P3 features visibly differ from raw FPN output.
    with torch.no_grad():
        for block in neck.blocks:
            block.gamma_ir.fill_(0.5)
            block.gamma_rgb.fill_(0.2)

    images = [torch.rand(3, 32, 48)]
    targets = [{"boxes": torch.tensor([[4.0, 4.0, 22.0, 24.0]]), "labels": torch.tensor([0])}]
    teacher = build_fcos_model(cfg_on, detector_builder=_tiny_fcos_detector).eval()
    student_out = model_on.raw(images, targets, sample_ids=("s0",), resize_short_edge=64, domain="ir")
    with torch.no_grad():
        teacher_out = teacher.raw(images, sample_ids=("s0",), resize_short_edge=64, domain="rgb")

    assert student_out.context.domain == "ir"
    assert teacher_out.context.domain == "rgb"

    # Confirm context.features[0] is post-neck (differs from raw backbone P3 when gamma_ir != 0).
    raw_backbone_p3 = model_on.adapter.detector.backbone(student_out.context.transformed_images.tensors)["0"]
    assert not torch.allclose(student_out.context.features[0], raw_backbone_p3)

    # Confirm post-neck feature consistency backpropagates directly into IR neck branch, not RGB.
    model_on.zero_grad(set_to_none=True)
    pair = model_on.adapter.prepare_color_consistency(student_out, teacher_out, levels=("p3", "p4", "p5"))
    fc_result = DetectionLossCriterion().color_consistency(pair, level_weights=(1.0, 1.0, 1.0))
    fc_result.losses["loss_color_consistency"].backward()

    p3_block = neck.blocks[0]
    assert p3_block.gamma_ir.grad is not None and p3_block.gamma_ir.grad.abs().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in p3_block.ir_adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in p3_block.ir_se.parameters())
    assert p3_block.gamma_rgb.grad is None
    assert all(p.grad is None for p in p3_block.rgb_adapter.parameters())
    assert all(p.grad is None for p in p3_block.rgb_se.parameters())


@pytest.mark.parametrize("stage_idx,domain,expected_student,expected_teachers,expected_init", [
    (0, "rgb", "rgb", (), False),
    (1, "rgb", "rgb", ("rgb",), True),
    (1, "saga", "ir", ("rgb",), True),
    (1, "ir_gan", "ir", ("ir",), True),
    (2, "rgb", "rgb", ("rgb",), True),
    (2, "saga", "ir", ("ir",), True),
    (2, "ir_gan", "ir", ("ir",), True),
    (2, "ir_real", "ir", ("ir", "rgb"), True),
    (3, "saga", "ir", ("ir",), True),
    (3, "ir_gan", "ir", ("ir",), True),
    (3, "ir_real", "ir", ("ir", "rgb"), True),
    (4, "rgb", "rgb", ("rgb",), True),
    (4, "saga", "ir", ("ir",), True),
    (4, "ir_gan", "ir", ("ir",), True),
    (4, "ir_real", "ir", ("ir", "rgb"), True),
])
def test_gan_bridge_step_policy_routes_neck_domains_and_warm_start(
    stage_idx, domain, expected_student, expected_teachers, expected_init,
):
    if stage_idx == 0:
        ratios = ((1, 0, 0, 0),) * 5
    else:
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        ratios = ((1, 0, 0, 0),) + (row,) * 4
    config = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        total_iters=10,
        bridge_schedule=BridgeScheduleConfig(phase_ratios=ratios),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    target_step = stage_idx * 2
    for step in range(target_step):
        scheduler.get_next_domain(step)

    plan = resolve_step(
        config,
        scheduler,
        target_step,
        ema_initialized=stage_idx >= 1,
        ir_neck_initialized=False,
    )
    assert plan.student_neck_domain == expected_student
    assert plan.teacher_neck_domains == expected_teachers
    assert plan.initialize_ir_neck is expected_init
    assert plan.log_metadata(did_step=True, ema_initialized=stage_idx >= 1)["student_neck_domain"] == expected_student

    # Once warm-started, initialize_ir_neck stays False.
    scheduler2 = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    for step in range(target_step):
        scheduler2.get_next_domain(step)
    plan_after = resolve_step(
        config,
        scheduler2,
        target_step,
        ema_initialized=stage_idx >= 1,
        ir_neck_initialized=True,
    )
    assert plan_after.initialize_ir_neck is False

    # Disabled neck never requests warm-start.
    config_off = TrainingConfig(
        workflow="gan_bridge",
        model=FCOSModelConfig(domain_neck_enabled=False),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        total_iters=10,
        bridge_schedule=BridgeScheduleConfig(phase_ratios=ratios),
    )
    scheduler3 = BridgeDomainScheduler(config_off.bridge_schedule, config_off.total_iters)
    for step in range(target_step):
        scheduler3.get_next_domain(step)
    plan_off = resolve_step(
        config_off,
        scheduler3,
        target_step,
        ema_initialized=stage_idx >= 1,
        ir_neck_initialized=False,
    )
    assert plan_off.initialize_ir_neck is False


def test_trainer_warm_starts_ir_neck_before_seeding_ir_teacher_at_stage2_start():
    torch.manual_seed(4)
    trainer, _, _ = _make_neck_bridge_trainer(
        "saga",
        stage_idx=1,
        ema_initialized=False,
        ir_neck_initialized=False,
    )
    # Simulate Stage 1 learning on student's RGB neck while IR neck is still zero-init.
    student_neck = trainer.student.adapter.domain_neck
    with torch.no_grad():
        for idx, block in enumerate(student_neck.blocks):
            block.rgb_adapter.weight.fill_(0.25 + 0.05 * idx)
            block.gamma_rgb.fill_(0.4)
            block.ir_adapter.weight.zero_()
            block.gamma_ir.zero_()
    expected_p3_weight = student_neck.blocks[0].rgb_adapter.weight.detach().clone()
    expected_gamma = student_neck.blocks[0].gamma_rgb.detach().clone()

    logs = trainer.train_one_iteration()
    assert trainer.ir_neck_initialized is True
    assert trainer.ema_initialized is True
    assert logs["student_neck_domain"] == "ir"

    # ir_teacher was seeded right after IR neck warm-start (and not EMA-updated on Stage 2 saga),
    # so its IR neck must equal the pre-step warm-started RGB weights (not zero!).
    ir_teacher_neck = trainer.ir_teacher.adapter.domain_neck
    torch.testing.assert_close(ir_teacher_neck.blocks[0].ir_adapter.weight, expected_p3_weight)
    torch.testing.assert_close(ir_teacher_neck.blocks[0].gamma_ir, expected_gamma)

    # Next step must NOT overwrite IR neck again.
    with torch.no_grad():
        student_neck.blocks[0].rgb_adapter.weight.fill_(9.0)
    trainer.train_one_iteration()
    assert not torch.allclose(
        student_neck.blocks[0].ir_adapter.weight,
        torch.full_like(student_neck.blocks[0].ir_adapter.weight, 9.0),
    )


def test_trainer_routes_exact_domains_with_zero_extra_forwards():
    cases = [
        # (domain, stage_idx, expected_student_domain, expected_teacher_calls [(teacher_attr, domain)])
        ("saga", 1, "ir", [("rgb_teacher", "rgb")]),
        ("saga", 2, "ir", [("ir_teacher", "ir"), ("rgb_teacher", "rgb")]),
        ("ir_gan", 2, "ir", [("ir_teacher", "ir"), ("rgb_teacher", "rgb")]),
        ("ir_real", 2, "ir", [("ir_teacher", "ir"), ("rgb_teacher", "rgb")]),
    ]
    for domain, stage_idx, expected_student_domain, expected_teacher_calls in cases:
        torch.manual_seed(5)
        trainer, _, _ = _make_neck_bridge_trainer(domain, stage_idx=stage_idx)
        with (
            mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as student_raw,
            mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as teacher_fwd,
        ):
            logs = trainer.train_one_iteration()

        assert student_raw.call_count == 1
        assert student_raw.call_args.kwargs["domain"] == expected_student_domain
        assert logs["student_neck_domain"] == expected_student_domain

        observed_teachers = [
            (
                "rgb_teacher" if call.args[0] is trainer.rgb_teacher else "ir_teacher",
                call.kwargs["domain"],
            )
            for call in teacher_fwd.call_args_list
        ]
        assert observed_teachers == expected_teacher_calls


def test_checkpointing_persists_ir_neck_initialized_and_neck_weights():
    torch.manual_seed(6)
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _, _ = _make_neck_bridge_trainer("ir_gan", stage_idx=2)
        trainer.config.output_dir = tmp
        trainer.ir_neck_initialized = True
        with torch.no_grad():
            trainer.student.adapter.domain_neck.blocks[0].gamma_ir.fill_(0.77)

        save_checkpoint(trainer, "ckpt.pth")
        ckpt_path = Path(tmp) / "ckpt.pth"
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert saved["ir_neck_initialized"] is True
        assert saved["metadata"]["model"]["domain_neck_enabled"] is True
        assert saved["metadata"]["model"]["domain_neck_bottleneck_channels"] == 16
        assert saved["metadata"]["model"]["domain_neck_se_reduction"] == 4

        restored, _, _ = _make_neck_bridge_trainer(
            "ir_gan", stage_idx=2, ema_initialized=False, ir_neck_initialized=False,
        )
        load_checkpoint(restored, str(ckpt_path))
        assert restored.ir_neck_initialized is True
        torch.testing.assert_close(
            restored.student.adapter.domain_neck.blocks[0].gamma_ir,
            torch.tensor([0.77]),
        )

        # Older checkpoints without ir_neck_initialized fall back to ema_initialized.
        del saved["ir_neck_initialized"]
        legacy_path = Path(tmp) / "legacy.pth"
        torch.save(saved, legacy_path)
        restored_legacy, _, _ = _make_neck_bridge_trainer(
            "ir_gan", stage_idx=2, ema_initialized=False, ir_neck_initialized=False,
        )
        load_checkpoint(restored_legacy, str(legacy_path))
        assert restored_legacy.ir_neck_initialized is True


def test_evaluators_route_rgb_and_ir_domains_correctly():
    cfg = TrainingConfig(
        device="cpu",
        model=FCOSModelConfig(
            weights=None,
            pretrained_backbone=False,
            min_sizes=(64,),
            max_size=128,
            domain_neck_enabled=True,
            domain_neck_bottleneck_channels=16,
            domain_neck_se_reduction=4,
        ),
    )
    student, rgb_teacher, ir_teacher = build_fcos_trio(cfg, detector_builder=_tiny_fcos_detector)
    batch = (
        torch.rand(1, 3, 32, 48),
        [{"boxes": torch.tensor([[4.0, 4.0, 20.0, 20.0]]), "labels": torch.tensor([0])}],
        ("s0",),
    )

    class _DummyMetric:
        def reset(self):
            pass

        def update(self, predictions, targets):
            pass

        def compute(self):
            return {"mAP@0.5": 0.5}

    evaluator = TrainingEvaluator(
        cfg,
        ir_val_loader=[batch],
        rgb_val_loader=[batch],
        evaluator=_DummyMetric(),
    )
    student_domains = []
    teacher_domains = []
    orig_student_raw = student.raw
    orig_teacher_raw = ir_teacher.raw

    def spy_student_raw(*args, **kwargs):
        student_domains.append(kwargs.get("domain"))
        return orig_student_raw(*args, **kwargs)

    def spy_teacher_raw(*args, **kwargs):
        teacher_domains.append(kwargs.get("domain"))
        return orig_teacher_raw(*args, **kwargs)

    with (
        mock.patch.object(student, "raw", side_effect=spy_student_raw),
        mock.patch.object(ir_teacher, "raw", side_effect=spy_teacher_raw),
    ):
        evaluator.evaluate(student, 10, Phase.PHASE2_TRANSITION, ir_teacher=ir_teacher)

    assert student_domains == ["ir", "rgb"]
    assert teacher_domains == ["ir"]

    # evaluate_coco._collect forwards requested domain to models supporting domain routing.
    coco_domains = []

    def spy_rgb_raw(*args, **kwargs):
        coco_domains.append(kwargs.get("domain"))
        return orig_teacher_raw(*args, **kwargs)

    with mock.patch.object(rgb_teacher, "raw", side_effect=spy_rgb_raw):
        evaluate_coco._collect(rgb_teacher, [batch], torch.device("cpu"), domain="rgb")
        evaluate_coco._collect(rgb_teacher, [batch], torch.device("cpu"), domain="ir")
    assert coco_domains == ["rgb", "ir"]


def test_cli_parses_domain_neck_flags():
    default_cfg = build_training_config(parse_args(["--data_root", "unused"]))
    assert default_cfg.model.domain_neck_enabled is True
    assert default_cfg.model.domain_neck_bottleneck_channels == 64
    assert default_cfg.model.domain_neck_se_reduction == 16

    custom_cfg = build_training_config(parse_args([
        "--data_root", "unused",
        "--no-domain-neck",
        "--domain-neck-bottleneck-channels", "32",
        "--domain-neck-se-reduction", "8",
    ]))
    assert custom_cfg.model.domain_neck_enabled is False
    assert custom_cfg.model.domain_neck_bottleneck_channels == 32
    assert custom_cfg.model.domain_neck_se_reduction == 8


def test_ir_real_mic_fc_runs_post_neck_with_ir_domain_and_zero_extra_forwards():
    torch.manual_seed(8)
    trainer, _, _ = _make_neck_bridge_trainer("ir_real", stage_idx=2)
    trainer.config.loss.ir_real_feature_consistency_weight = 0.15
    trainer.config.loss.ir_real_fc_score_thresh = 0.0
    trainer.config.aug.mic_prob = 1.0
    trainer.config.aug.mic_patch_size = 8
    trainer.config.aug.mic_mask_ratio = 0.35

    # Open both IR and RGB neck gates so post-neck gradients are observable.
    with torch.no_grad():
        for model in (trainer.student, trainer.ir_teacher, trainer.rgb_teacher):
            for block in model.adapter.domain_neck.blocks:
                block.gamma_ir.fill_(0.35)
                block.gamma_rgb.fill_(0.25)

    # Track rgb_adapter weights before step to ensure ir_real step never touches RGB neck.
    rgb_before = [
        block.rgb_adapter.weight.detach().clone()
        for block in trainer.student.adapter.domain_neck.blocks
    ]
    ir_before = [
        block.ir_adapter.weight.detach().clone()
        for block in trainer.student.adapter.domain_neck.blocks
    ]

    with (
        mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as student_raw,
        mock.patch("models.fcos_models.forward_teacher", wraps=fcos_models.forward_teacher) as teacher_fwd,
    ):
        logs = trainer.train_one_iteration()

    assert student_raw.call_count == 1
    assert student_raw.call_args.kwargs["domain"] == "ir"
    # Exactly 2 teacher forwards (ir_teacher + rgb_teacher for Dual-Teacher KD); ir_real MIC FC adds 0 extra.
    assert teacher_fwd.call_count == 2
    observed = [
        ("ir_teacher" if c.args[0] is trainer.ir_teacher else "rgb_teacher", c.kwargs["domain"])
        for c in teacher_fwd.call_args_list
    ]
    assert observed == [("ir_teacher", "ir"), ("rgb_teacher", "rgb")]
    assert logs["feature_consistency_weight"] == pytest.approx(0.15)
    assert logs["student_neck_domain"] == "ir"

    # Student RGB neck adapters remain untouched while IR neck adapters update.
    for block, w_rgb in zip(trainer.student.adapter.domain_neck.blocks, rgb_before):
        torch.testing.assert_close(block.rgb_adapter.weight, w_rgb)
    assert any(
        not torch.allclose(block.ir_adapter.weight, w_ir)
        for block, w_ir in zip(trainer.student.adapter.domain_neck.blocks, ir_before)
    )

