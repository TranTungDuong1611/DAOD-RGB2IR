"""Unit and integration tests for Dynamic Reliability-Guided Dual-Teacher KD (DRG-KD)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import tempfile
from unittest import mock

import pytest
import torch
from torch.utils.data import DataLoader

from config import (
    AugConfig,
    BridgeScheduleConfig,
    DistillConfig,
    EMAConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    RandomMonoCLAHEBezierConfig,
    TeacherSchedule,
    TrainingConfig,
)
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from loss.detection_criterion import DetectionLossCriterion
from models.detector_adapter import (
    AdapterOutput,
    DistillationPair,
    DistillationSettings,
    Predictions,
)
from models.detector_wrapper import DetectorWrapper
from models.fcos_models import build_fcos_trio
from scheduler import BridgeDomainScheduler
from test_fcos_adapter import build_adapter
from test_gan_bridge import FirstChannelGenerator
from trainer import CurriculumDomainAdaptationTrainer
from training.data_flow import RouteDataFlow
from training.dynamic_kd import (
    DynamicReliabilityGate,
    per_image_teacher_reliability,
    per_image_translation_fidelity,
)
from training.gan_bridge import FrozenGANTranslator


def _make_pred(probs, boxes, quality_probs, *, requires_grad=False):
    cls_logits = torch.logit(torch.tensor(probs, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5))
    box_t = torch.tensor(boxes, dtype=torch.float32)
    qual_logits = torch.logit(torch.tensor(quality_probs, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5))
    if requires_grad:
        cls_logits.requires_grad_()
        box_t.requires_grad_()
        qual_logits.requires_grad_()
    return Predictions(cls_logits, box_t, qual_logits)


def _collate_rgb(batch):
    return (
        torch.stack([item[0] for item in batch]),
        [item[1] for item in batch],
        tuple(item[2] for item in batch),
    )


def _collate_ir(batch):
    return torch.stack([item[0] for item in batch]), tuple(item[1] for item in batch)


def _make_real_fcos_drg_trainer(
    domain: str,
    stage_idx: int,
    *,
    output_dir: str = "outputs",
    dynamic_kd_enabled: bool = True,
    ir_real_max_delta: float = 0.15,
    ir_real_min_total_weight: float = 0.5,
    ir_real_attenuation_temperature: float = 0.15,
    artifact_max_delta: float = 0.10,
    kd_denominator_mode: str = "reliability",
    batch_size: int = 2,
):
    torch.manual_seed(7)
    row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    schedule = TeacherSchedule(phase1=(0.5, 0.0), phase2=(0.5, 0.0), phase3=(0.5, 0.0), phase4=(0.5, 0.0))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        device="cpu",
        output_dir=output_dir,
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        distill=DistillConfig(
            rgb_teacher=schedule,
            ir_teacher=schedule,
            kd_denominator_mode=kd_denominator_mode,
            dynamic_kd_enabled=dynamic_kd_enabled,
            dynamic_kd_ir_real_max_delta=ir_real_max_delta,
            dynamic_kd_ir_real_min_total_weight=ir_real_min_total_weight,
            dynamic_kd_ir_real_attenuation_temperature=ir_real_attenuation_temperature,
            dynamic_kd_artifact_max_delta=artifact_max_delta,
            dynamic_kd_temperature=0.10,
            dynamic_kd_ema_momentum=0.9,
            dynamic_kd_min_weight=0.05,
            dynamic_kd_max_weight=0.95,
        ),
        ema=EMAConfig(alpha=0.5, start_steps=2),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
        randommono_clahe_bezier=RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=0.0, clahe_strength=0.0, bezier_prob=0.0,
        ),
        aug=AugConfig(
            hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0, mic_prob=0.0,
        ),
    )
    student = DetectorWrapper(build_adapter(min_size=(64,), max_size=128), DetectionLossCriterion())
    with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
        student, rgb_teacher, ir_teacher = build_fcos_trio(config)

    rgb_samples = [
        (
            torch.rand(3, 32, 48),
            {"boxes": torch.tensor([[4.0, 4.0, 22.0, 24.0]]), "labels": torch.tensor([0]), "stem": f"rgb-{i}"},
            f"rgb-{i}",
        )
        for i in range(batch_size)
    ]
    ir_samples = [(torch.rand(3, 32, 48), f"ir-{i}") for i in range(batch_size)]
    data_flow = RouteDataFlow(
        DataLoader(rgb_samples, batch_size=batch_size, shuffle=False, collate_fn=_collate_rgb),
        DataLoader(ir_samples, batch_size=batch_size, shuffle=False, collate_fn=_collate_ir),
        device=torch.device("cpu"),
        augmentor=StudentAugmentor(config),
        gan_translator=FrozenGANTranslator(FirstChannelGenerator()),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    target_step = stage_idx * 2
    for step in range(target_step):
        scheduler.get_next_domain(step)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
    trainer = CurriculumDomainAdaptationTrainer(
        student=student,
        rgb_teacher=rgb_teacher,
        ir_teacher=ir_teacher,
        optimizer=optimizer,
        config=config,
        data_flow=data_flow,
        scheduler=scheduler,
    )
    trainer.global_step = target_step
    trainer.initialized_teachers = {"rgb", "ir"}
    trainer.ema_updates = {"rgb": 3, "ir": 4}
    # Perturb teachers differently so weights/predictions diverge cleanly.
    with torch.no_grad():
        for param in trainer.rgb_teacher.parameters():
            param.add_(0.05)
        for param in trainer.ir_teacher.parameters():
            param.sub_(0.05)
    return trainer


# ---------------------------------------------------------------------------
# 1. Config defaults & validation
# ---------------------------------------------------------------------------

def test_defaults_11k_and_distill_config_validation():
    defaults = TrainingConfig()
    assert defaults.total_iters == 11000
    assert defaults.bridge_schedule.phase_fractions == (0.13636, 0.31818, 0.54545, 0.81818, 1.0)
    assert defaults.bridge_schedule.phase_ends(11000) == (1500, 3500, 6000, 9000, 11000)

    d = DistillConfig()
    assert d.kd_denominator_mode == "reliability"
    assert d.dynamic_kd_enabled is True
    assert d.dynamic_kd_ir_real_max_delta == 0.15
    assert d.dynamic_kd_ir_real_min_total_weight == 0.5
    assert d.dynamic_kd_ir_real_attenuation_temperature == 0.15
    assert d.dynamic_kd_artifact_max_delta == 0.10
    assert d.dynamic_kd_temperature == 0.10
    assert d.dynamic_kd_ema_momentum == 0.98
    assert d.dynamic_kd_min_weight == 0.05
    assert d.dynamic_kd_max_weight == 0.95
    assert defaults.gan_bridge.ir_real_rgb_teacher_weights == (0.0, 0.0, 0.5, 0.45, 0.4)
    assert defaults.gan_bridge.inter_privileged_rgb_weights == (0.0, 0.0, 0.4, 0.35, 0.3)
    assert defaults.gan_bridge.ir_gan_privileged_rgb_weights == (0.0, 0.4, 0.35, 0.3, 0.25)

    invalid_cases = [
        {"kd_denominator_mode": "invalid"},
        {"dynamic_kd_enabled": 1},
        {"dynamic_kd_ir_real_max_delta": -0.01},
        {"dynamic_kd_ir_real_max_delta": 0.51},
        {"dynamic_kd_ir_real_max_delta": float("nan")},
        {"dynamic_kd_ir_real_max_delta": True},
        {"dynamic_kd_ir_real_min_total_weight": 0.0},
        {"dynamic_kd_ir_real_min_total_weight": -0.2},
        {"dynamic_kd_ir_real_min_total_weight": 1.1},
        {"dynamic_kd_ir_real_min_total_weight": float("nan")},
        {"dynamic_kd_ir_real_min_total_weight": True},
        {"dynamic_kd_ir_real_attenuation_temperature": 0.0},
        {"dynamic_kd_ir_real_attenuation_temperature": -0.1},
        {"dynamic_kd_ir_real_attenuation_temperature": float("inf")},
        {"dynamic_kd_ir_real_attenuation_temperature": False},
        {"dynamic_kd_artifact_max_delta": -0.1},
        {"dynamic_kd_artifact_max_delta": 0.6},
        {"dynamic_kd_artifact_max_delta": float("inf")},
        {"dynamic_kd_artifact_max_delta": False},
        {"dynamic_kd_temperature": 0.0},
        {"dynamic_kd_temperature": -0.1},
        {"dynamic_kd_temperature": float("nan")},
        {"dynamic_kd_temperature": True},
        {"dynamic_kd_ema_momentum": -0.1},
        {"dynamic_kd_ema_momentum": 1.0},
        {"dynamic_kd_ema_momentum": float("inf")},
        {"dynamic_kd_ema_momentum": True},
        {"dynamic_kd_min_weight": 0.0},
        {"dynamic_kd_min_weight": 0.5, "dynamic_kd_max_weight": 0.5},
        {"dynamic_kd_min_weight": 0.7, "dynamic_kd_max_weight": 0.3},
        {"dynamic_kd_max_weight": 1.0},
        {"dynamic_kd_min_weight": True},
        {"dynamic_kd_max_weight": float("nan")},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            DistillConfig(**kwargs)


# ---------------------------------------------------------------------------
# 2. Criterion per-image numerator weighting
# ---------------------------------------------------------------------------

def test_criterion_image_weights_parity_asymmetric_grads_and_validation():
    criterion = DetectionLossCriterion()
    settings = DistillationSettings(top_ratio=1.0, min_hm=0.0)

    # Overlapping boxes in both images trigger loss_kd_uhl as well as cls/box/quality.
    s0 = _make_pred([[0.2, 0.7, 0.1], [0.3, 0.6, 0.1]], [[0, 0, 20, 20], [5, 5, 25, 25]], [0.6, 0.5], requires_grad=True)
    s1 = _make_pred([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]], [[10, 10, 30, 30], [12, 12, 32, 32]], [0.7, 0.8], requires_grad=True)
    t0 = _make_pred([[0.1, 0.85, 0.05], [0.1, 0.80, 0.1]], [[1, 1, 19, 19], [4, 4, 24, 24]], [0.85, 0.8])
    t1 = _make_pred([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9]], [[11, 11, 29, 29], [13, 13, 31, 31]], [0.9, 0.9])

    pair = DistillationPair((s0, s1), (t0, t1))
    base = criterion.distillation(pair, settings)
    const_scale = 0.37
    scaled = criterion.distillation(pair, settings, image_weights=(const_scale, const_scale))

    for key in ("loss_kd_cls", "loss_kd_box", "loss_kd_quality", "loss_kd_uhl"):
        assert float(scaled.losses[key].item()) == pytest.approx(
            const_scale * float(base.losses[key].item()), rel=1e-5, abs=1e-6,
        )
    # Selection masks and denominator statistics remain identical.
    assert float(scaled.metrics["kd_selected_count"]) == float(base.metrics["kd_selected_count"])
    assert float(scaled.metrics["kd_hm_sum"]) == pytest.approx(float(base.metrics["kd_hm_sum"]), rel=1e-6)
    for m_base, m_scaled in zip(base.selected_masks, scaled.selected_masks):
        assert torch.equal(m_base, m_scaled)

    # Asymmetric weighting: weight=0.0 silences image 0 completely while weight=2.0 doubles image 1.
    def _grads(weights):
        a0 = _make_pred([[0.2, 0.7, 0.1], [0.3, 0.6, 0.1]], [[0, 0, 20, 20], [5, 5, 25, 25]], [0.6, 0.5], requires_grad=True)
        a1 = _make_pred([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]], [[10, 10, 30, 30], [12, 12, 32, 32]], [0.7, 0.8], requires_grad=True)
        res = criterion.distillation(DistillationPair((a0, a1), (t0, t1)), settings, image_weights=weights)
        total = sum(res.losses.values())
        total.backward()
        return a0.class_logits.grad.detach(), a1.class_logits.grad.detach()

    g0_base, g1_base = _grads((1.0, 1.0))
    g0_asym, g1_asym = _grads((0.0, 2.0))
    assert float(g0_asym.abs().sum().item()) == 0.0
    assert float(g0_base.abs().sum().item()) > 0.0
    assert torch.allclose(g1_asym, 2.0 * g1_base, rtol=1e-5, atol=1e-6)

    # Validation errors including empty pair.
    for bad in ((0.5,), (0.5, -0.1), (0.5, float("nan")), (0.5, float("inf")), (0.5, True)):
        with pytest.raises(ValueError):
            criterion.distillation(pair, settings, image_weights=bad)
    empty_pair = DistillationPair((), ())
    empty_res = criterion.distillation(empty_pair, settings, image_weights=())
    assert float(empty_res.metrics["kd_selected_count"]) == 0.0
    with pytest.raises(ValueError):
        criterion.distillation(empty_pair, settings, image_weights=(1.0,))


def test_criterion_reliability_denominator_eliminates_low_hm_amplification():
    criterion = DetectionLossCriterion()
    # Compare two 4-anchor uniform batches with identical box error (GIoU=1-IoU)
    # and different teacher HM levels: high (0.85) vs low (0.35).
    s_boxes = [[0, 0, 20, 20]] * 4
    t_boxes = [[5, 0, 25, 20]] * 4
    s_pred = _make_pred([[0.5, 0.1, 0.1]] * 4, s_boxes, [0.5] * 4)
    t_high = _make_pred([[0.85, 0.05, 0.05]] * 4, t_boxes, [0.85] * 4)
    t_low = _make_pred([[0.35, 0.05, 0.05]] * 4, t_boxes, [0.35] * 4)

    hm_settings = DistillationSettings(top_ratio=1.0, min_hm=0.0, denominator_mode="hm")
    rel_settings = DistillationSettings(top_ratio=1.0, min_hm=0.0, denominator_mode="reliability")

    # Legacy hm denominator amplifies low-HM batch box loss (~1.49x vs ~1.01x).
    hm_high = float(criterion.distillation(DistillationPair((s_pred,), (t_high,)), hm_settings).losses["loss_kd_box"])
    hm_low = float(criterion.distillation(DistillationPair((s_pred,), (t_low,)), hm_settings).losses["loss_kd_box"])
    assert hm_low > hm_high * 1.4

    # Matched reliability denominator keeps uniform-batch box loss invariant (1.0x)
    # so per-image attenuation g_b directly reduces low-reliability batch loss.
    rel_high = float(criterion.distillation(DistillationPair((s_pred,), (t_high,)), rel_settings).losses["loss_kd_box"])
    rel_low = float(criterion.distillation(DistillationPair((s_pred,), (t_low,)), rel_settings).losses["loss_kd_box"])
    rel_low_atten = float(
        criterion.distillation(
            DistillationPair((s_pred,), (t_low,)), rel_settings, image_weights=(0.55,),
        ).losses["loss_kd_box"]
    )
    assert rel_low == pytest.approx(rel_high, rel=1e-5)
    assert rel_low_atten == pytest.approx(0.55 * rel_high, rel=1e-5)

    with pytest.raises(ValueError):
        DistillationSettings(top_ratio=1.0, min_hm=0.0, denominator_mode="unknown")


# ---------------------------------------------------------------------------
# 3. Reliability scoring & Branch A (ir_real)
# ---------------------------------------------------------------------------

def test_per_image_reliability_entropy_count_invariance_and_empty_image():
    settings = DistillationSettings(top_ratio=1.0, min_hm=0.5, hm_alpha=1.0, hm_beta=0.0)
    # Same max prob (0.60) and quality (1.0): sharp beats ambiguous.
    sharp = _make_pred([[0.60, 0.01, 0.01]], [[0, 0, 10, 10]], [1.0])
    ambig = _make_pred([[0.60, 0.55, 0.50]], [[0, 0, 10, 10]], [1.0])
    # Empty image (below min_hm=0.5) returns None.
    empty = _make_pred([[0.10, 0.05, 0.05]], [[0, 0, 10, 10]], [1.0])
    scores = per_image_teacher_reliability((sharp, ambig, empty), settings)
    assert scores[0] is not None and scores[1] is not None
    assert scores[0] > scores[1]
    assert scores[2] is None

    # Mean invariance: 10 identical anchors score identically to 2 identical anchors.
    p_row = [0.85, 0.02, 0.02]
    b_row = [0, 0, 10, 10]
    two = _make_pred([p_row] * 2, [b_row] * 2, [0.9] * 2)
    ten = _make_pred([p_row] * 10, [b_row] * 10, [0.9] * 10)
    s_two, s_ten = per_image_teacher_reliability((two, ten), settings)
    assert s_two == pytest.approx(s_ten, rel=1e-6, abs=1e-6)


def test_branch_a_ema_calibration_bounds_and_edge_cases():
    settings = DistillationSettings(top_ratio=1.0, min_hm=0.5, hm_alpha=1.0, hm_beta=0.0)
    gate = DynamicReliabilityGate(
        enabled=True, ir_real_max_delta=0.15, artifact_max_delta=0.10,
        temperature=0.10, ema_momentum=0.5, min_weight=0.05, max_weight=0.95,
    )

    # Constant calibration offset: IR always higher than RGB, both equal to their EMAs -> base weight 0.40.
    ir_const = _make_pred([[0.90, 0.01, 0.01]], [[0, 0, 10, 10]], [1.0])
    rgb_const = _make_pred([[0.65, 0.02, 0.02]], [[0, 0, 10, 10]], [1.0])
    for _ in range(5):
        w_ir, w_rgb, _ = gate.compute_ir_real_weights(
            AdapterOutput((ir_const,)), AdapterOutput((rgb_const,)), settings, base_rgb_weight=0.40,
        )
        assert w_rgb[0] == pytest.approx(0.40, abs=1e-5)
        assert w_ir[0] == pytest.approx(0.60, abs=1e-5)

    # Day-like image where RGB rises above its EMA while IR drops below its EMA -> w_rgb increases.
    ir_drop = _make_pred([[0.55, 0.45, 0.40]], [[0, 0, 10, 10]], [1.0])
    rgb_rise = _make_pred([[0.95, 0.01, 0.01]], [[0, 0, 10, 10]], [1.0])
    # Night-like image where IR stays high and RGB drops -> w_rgb decreases.
    ir_hi = _make_pred([[0.96, 0.01, 0.01]], [[0, 0, 10, 10]], [1.0])
    rgb_lo = _make_pred([[0.52, 0.48, 0.45]], [[0, 0, 10, 10]], [1.0])
    w_ir, w_rgb, metrics = gate.compute_ir_real_weights(
        AdapterOutput((ir_drop, ir_hi)),
        AdapterOutput((rgb_rise, rgb_lo)),
        settings,
        base_rgb_weight=0.40,
    )
    assert 0.40 < w_rgb[0] <= 0.55 + 1e-9
    assert 0.25 - 1e-9 <= w_rgb[1] < 0.40
    assert w_ir[0] + w_rgb[0] == pytest.approx(1.0)
    assert w_ir[1] + w_rgb[1] == pytest.approx(1.0)
    assert metrics["dyn_kd_rgb_w_max"] == pytest.approx(w_rgb[0])
    assert metrics["dyn_kd_rgb_w_min"] == pytest.approx(w_rgb[1])

    # Edge cases: both empty -> base weight; only one empty -> shift toward non-empty without poisoning EMA.
    ema_ir_before, ema_rgb_before = gate.ema_rel_ir, gate.ema_rel_rgb
    empty = _make_pred([[0.10, 0.05, 0.05]], [[0, 0, 10, 10]], [1.0])
    w_ir_e, w_rgb_e, _ = gate.compute_ir_real_weights(
        AdapterOutput((empty, empty, rgb_rise)),
        AdapterOutput((empty, rgb_rise, empty)),
        settings,
        base_rgb_weight=0.40,
    )
    assert w_rgb_e[0] == pytest.approx(0.40)
    assert w_rgb_e[1] > 0.40
    assert w_rgb_e[2] < 0.40
    assert all(math.isclose(a + b, 1.0) for a, b in zip(w_ir_e, w_rgb_e))
    # Only the single non-empty observation updated each teacher's EMA.
    expected_single = per_image_teacher_reliability((rgb_rise,), settings)[0]
    assert gate.ema_rel_ir == pytest.approx(0.5 * ema_ir_before + 0.5 * expected_single)
    assert gate.ema_rel_rgb == pytest.approx(0.5 * ema_rgb_before + 0.5 * expected_single)

    # Disabled / zero-delta returns constant base weights and empty metrics.
    off_gate = DynamicReliabilityGate(enabled=False)
    w_ir_off, w_rgb_off, m_off = off_gate.compute_ir_real_weights(
        AdapterOutput((ir_drop,)), AdapterOutput((rgb_rise,)), settings, base_rgb_weight=0.30,
    )
    assert w_ir_off == (0.70,) and w_rgb_off == (0.30,) and m_off == {}


def test_branch_a_joint_unreliability_attenuation_all_cases_and_ratio_preservation():
    settings = DistillationSettings(top_ratio=1.0, min_hm=0.5, hm_alpha=1.0, hm_beta=0.0)
    gate = DynamicReliabilityGate(
        enabled=True,
        ir_real_max_delta=0.15,
        ir_real_min_total_weight=0.5,
        ir_real_attenuation_temperature=0.15,
        temperature=0.10,
        ema_momentum=0.98,
        min_weight=0.05,
        max_weight=0.95,
    )
    # Seed explicit historical EMA baselines.
    gate.ema_rel_ir = 0.80
    gate.ema_rel_rgb = 0.75

    high_p = _make_pred([[0.96, 0.01, 0.01]], [[0, 0, 10, 10]], [1.0])
    mid_high_p = _make_pred([[0.90, 0.02, 0.02]], [[0, 0, 10, 10]], [1.0])
    mid_weak_p = _make_pred([[0.70, 0.15, 0.15]], [[0, 0, 10, 10]], [1.0])
    weak_p = _make_pred([[0.55, 0.45, 0.40]], [[0, 0, 10, 10]], [1.0])
    very_weak_p = _make_pred([[0.52, 0.48, 0.45]], [[0, 0, 10, 10]], [1.0])
    empty_p = _make_pred([[0.10, 0.05, 0.05]], [[0, 0, 10, 10]], [1.0])

    # 6 test images covering every case:
    # 0: both above EMA -> g_b == 1.0
    # 1: RGB above, IR below -> g_b == 1.0
    # 2: IR above, RGB below -> g_b == 1.0
    # 3: BOTH below EMA equally -> g_b in [0.5, 1.0)
    # 4: BOTH below EMA asymmetrically (IR drops less than RGB) -> g_b < 1.0 and ratio shifts to IR
    # 5: IR empty, RGB below EMA -> g_b < 1.0 and ratio shifts to RGB
    ir_out = AdapterOutput((mid_high_p, weak_p, high_p, weak_p, mid_weak_p, empty_p))
    rgb_out = AdapterOutput((high_p, high_p, weak_p, weak_p, very_weak_p, weak_p))
    w_ir, w_rgb, metrics = gate.compute_ir_real_weights(
        ir_out, rgb_out, settings, base_rgb_weight=0.45,
    )
    totals = [a + b for a, b in zip(w_ir, w_rgb)]
    assert totals[0] == pytest.approx(1.0)
    assert totals[1] == pytest.approx(1.0)
    assert totals[2] == pytest.approx(1.0)
    assert 0.5 <= totals[3] < 1.0
    assert 0.5 <= totals[4] < 1.0
    assert 0.5 <= totals[5] < 1.0
    # Ratios still reflect relative teacher advantage when attenuated.
    assert (w_rgb[4] / totals[4]) < 0.45
    assert (w_rgb[5] / totals[5]) > 0.45
    assert metrics["dyn_kd_total_w_max"] == pytest.approx(1.0)
    assert metrics["dyn_kd_total_w_min"] == pytest.approx(min(totals))

    # Attenuation-only ablation (ir_real_max_delta=0.0, min_total_weight=0.5):
    # keeps exact stage ratio (0.45/0.55) while attenuating when both teachers drop.
    atten_only = DynamicReliabilityGate(
        enabled=True,
        ir_real_max_delta=0.0,
        ir_real_min_total_weight=0.5,
        ir_real_attenuation_temperature=0.15,
    )
    atten_only.ema_rel_ir = 0.80
    atten_only.ema_rel_rgb = 0.75
    w_ir_ao, w_rgb_ao, _ = atten_only.compute_ir_real_weights(
        AdapterOutput((weak_p,)), AdapterOutput((very_weak_p,)), settings, base_rgb_weight=0.45,
    )
    total_ao = w_ir_ao[0] + w_rgb_ao[0]
    assert 0.5 <= total_ao < 1.0
    assert (w_rgb_ao[0] / total_ao) == pytest.approx(0.45, abs=1e-6)
    assert (w_ir_ao[0] / total_ao) == pytest.approx(0.55, abs=1e-6)

    # Setting min_total_weight=1.0 disables attenuation cleanly (strict sum == 1.0).
    no_atten = DynamicReliabilityGate(
        enabled=True, ir_real_max_delta=0.15, ir_real_min_total_weight=1.0,
    )
    no_atten.ema_rel_ir = 0.80
    no_atten.ema_rel_rgb = 0.75
    w_ir_na, w_rgb_na, _ = no_atten.compute_ir_real_weights(
        AdapterOutput((weak_p,)), AdapterOutput((very_weak_p,)), settings, base_rgb_weight=0.45,
    )
    assert w_ir_na[0] + w_rgb_na[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Translation fidelity & Branch B (ir_gan / saga)
# ---------------------------------------------------------------------------

def test_branch_b_fidelity_artifact_shift_and_separate_domain_emas():
    rgb_settings = DistillationSettings(top_ratio=1.0, min_hm=0.5, hm_alpha=1.0, hm_beta=0.0)
    rgb_faithful = _make_pred([[0.90, 0.05, 0.05]], [[10, 10, 30, 30]], [1.0])
    ir_faithful = _make_pred([[0.88, 0.06, 0.04]], [[10, 10, 30, 30]], [1.0])
    rgb_art = _make_pred([[0.90, 0.05, 0.05]], [[10, 10, 30, 30]], [1.0])
    ir_art = _make_pred([[0.10, 0.80, 0.10]], [[40, 40, 60, 60]], [1.0])
    rgb_empty = _make_pred([[0.05, 0.05, 0.05]], [[0, 0, 10, 10]], [1.0])

    f_vals = per_image_translation_fidelity(
        (ir_faithful, ir_art, ir_art),
        (rgb_faithful, rgb_art, rgb_empty),
        rgb_settings,
    )
    assert f_vals[0] > 0.95
    assert f_vals[1] < 0.30
    assert f_vals[2] is None

    gate = DynamicReliabilityGate(
        enabled=True, ir_real_max_delta=0.15, artifact_max_delta=0.10,
        temperature=0.10, ema_momentum=0.5, min_weight=0.05, max_weight=0.95,
    )
    w_ir, w_priv, metrics = gate.compute_privileged_weights(
        "ir_gan",
        AdapterOutput((ir_faithful, ir_art, ir_art)),
        AdapterOutput((rgb_faithful, rgb_art, rgb_empty)),
        rgb_settings,
        base_priv_weight=0.30,
    )
    # Faithful image lowers w_priv; artifact image raises w_priv; empty image stays at base 0.30.
    assert 0.20 - 1e-9 <= w_priv[0] < 0.30
    assert 0.30 < w_priv[1] <= 0.40 + 1e-9
    assert w_priv[2] == pytest.approx(0.30)
    assert all(math.isclose(a + b, 1.0) for a, b in zip(w_ir, w_priv))
    assert gate.ema_fidelity_ir_gan is not None
    assert gate.ema_fidelity_saga is None
    assert "dyn_kd_fidelity_mean" in metrics

    # Updating saga keeps ir_gan EMA untouched.
    saved_gan_ema = gate.ema_fidelity_ir_gan
    gate.compute_privileged_weights(
        "saga",
        AdapterOutput((ir_faithful,)),
        AdapterOutput((rgb_faithful,)),
        rgb_settings,
        base_priv_weight=0.40,
    )
    assert gate.ema_fidelity_ir_gan == saved_gan_ema
    assert gate.ema_fidelity_saga is not None and gate.ema_fidelity_saga != saved_gan_ema


# ---------------------------------------------------------------------------
# 5. End-to-end lightweight Torchvision FCOS integration & checkpointing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("domain", "stage_idx", "expected_log_keys"),
    [
        (
            "ir_real",
            2,
            (
                "dyn_kd_rgb_w_mean",
                "dyn_kd_rgb_w_min",
                "dyn_kd_rgb_w_max",
                "dyn_kd_total_w_mean",
                "dyn_kd_total_w_min",
                "dyn_kd_total_w_max",
                "dyn_kd_rel_ir",
                "dyn_kd_rel_rgb",
            ),
        ),
        ("ir_gan", 2, ("dyn_kd_priv_w_mean", "dyn_kd_priv_w_min", "dyn_kd_priv_w_max", "dyn_kd_fidelity_mean")),
        ("saga", 2, ("dyn_kd_priv_w_mean", "dyn_kd_priv_w_min", "dyn_kd_priv_w_max", "dyn_kd_fidelity_mean")),
    ],
)
def test_real_fcos_trainer_drg_kd_zero_extra_forwards_and_ir_only_ema(
    domain, stage_idx, expected_log_keys, caplog,
):
    trainer = _make_real_fcos_drg_trainer(domain, stage_idx)
    rgb_before = [p.detach().clone() for p in trainer.rgb_teacher.parameters()]
    ir_before = [p.detach().clone() for p in trainer.ir_teacher.parameters()]

    with (
        mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as spy_student_raw,
        mock.patch.object(trainer.ir_teacher, "raw", wraps=trainer.ir_teacher.raw) as spy_ir_raw,
        mock.patch.object(trainer.rgb_teacher, "raw", wraps=trainer.rgb_teacher.raw) as spy_rgb_raw,
        caplog.at_level(logging.INFO, logger="trainer"),
    ):
        logs = trainer.train_one_iteration()
        trainer._log(logs)

    # Zero extra forward passes: 1 student, 1 ir_teacher, 1 rgb_teacher.
    assert spy_student_raw.call_count == 1
    assert spy_ir_raw.call_count == 1
    assert spy_rgb_raw.call_count == 1

    for key in expected_log_keys:
        assert key in logs
        assert math.isfinite(logs[key])
    # observability.py logs all float metrics containing "kd_".
    assert "dyn_kd_" in caplog.text

    # Student-only gradients; teachers remain frozen and only ir_teacher gets EMA.
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trainer.student.parameters())
    assert all(p.grad is None for p in trainer.rgb_teacher.parameters())
    assert all(p.grad is None for p in trainer.ir_teacher.parameters())
    assert all(torch.equal(a, b) for a, b in zip(rgb_before, trainer.rgb_teacher.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(ir_before, trainer.ir_teacher.parameters()))
    assert trainer.ema_updates == {"rgb": 3, "ir": 5}


@pytest.mark.parametrize("domain", ("ir_real", "ir_gan", "saga"))
def test_disabled_flag_matches_zero_max_delta_exactly(domain):
    t_off = _make_real_fcos_drg_trainer(domain, 2, dynamic_kd_enabled=False)
    t_zero = _make_real_fcos_drg_trainer(
        domain,
        2,
        dynamic_kd_enabled=True,
        ir_real_max_delta=0.0,
        ir_real_min_total_weight=1.0,
        artifact_max_delta=0.0,
    )
    torch.manual_seed(99)
    logs_off = t_off.train_one_iteration()
    torch.manual_seed(99)
    logs_zero = t_zero.train_one_iteration()
    assert logs_off["total_loss"] == pytest.approx(logs_zero["total_loss"], rel=1e-6, abs=1e-6)
    for key in ("loss_kd_cls_ir", "loss_kd_box_ir", "loss_kd_quality_ir", "loss_kd_uhl_ir"):
        assert logs_off[key] == pytest.approx(logs_zero[key], rel=1e-6, abs=1e-6)
    assert not any(k.startswith("dyn_kd_") for k in logs_off)
    assert not any(k.startswith("dyn_kd_") for k in logs_zero)


def test_checkpoint_roundtrip_and_legacy_checkpoint_without_gate():
    with tempfile.TemporaryDirectory() as tmp:
        trainer = _make_real_fcos_drg_trainer("ir_real", 2, output_dir=tmp)
        trainer.dynamic_kd_gate.ema_rel_ir = 0.71
        trainer.dynamic_kd_gate.ema_rel_rgb = 0.64
        trainer.dynamic_kd_gate.ema_fidelity_ir_gan = 0.82
        trainer.dynamic_kd_gate.ema_fidelity_saga = 0.77
        trainer.save_checkpoint("drg.pth")

        reloaded = _make_real_fcos_drg_trainer("ir_real", 2, output_dir=tmp)
        reloaded.load_checkpoint(str(Path(tmp) / "drg.pth"))
        assert reloaded.dynamic_kd_gate.state_dict() == {
            "ema_rel_ir": pytest.approx(0.71),
            "ema_rel_rgb": pytest.approx(0.64),
            "ema_fidelity_ir_gan": pytest.approx(0.82),
            "ema_fidelity_saga": pytest.approx(0.77),
        }

        # Legacy checkpoint without dynamic_kd_gate key loads cleanly with None EMAs.
        legacy_path = Path(tmp) / "legacy.pth"
        payload = torch.load(Path(tmp) / "drg.pth", map_location="cpu", weights_only=False)
        payload.pop("dynamic_kd_gate")
        torch.save(payload, legacy_path)
        reloaded_legacy = _make_real_fcos_drg_trainer("ir_real", 2, output_dir=tmp)
        reloaded_legacy.load_checkpoint(str(legacy_path))
        assert reloaded_legacy.dynamic_kd_gate.state_dict() == {
            "ema_rel_ir": None,
            "ema_rel_rgb": None,
            "ema_fidelity_ir_gan": None,
            "ema_fidelity_saga": None,
        }


def test_cli_parses_dynamic_kd_flags_and_11k_defaults():
    default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cfg.total_iters == 11000
    assert default_cfg.distill.kd_denominator_mode == "reliability"
    assert default_cfg.distill.dynamic_kd_enabled is True
    assert default_cfg.distill.dynamic_kd_ir_real_max_delta == 0.15
    assert default_cfg.distill.dynamic_kd_ir_real_min_total_weight == 0.5
    assert default_cfg.distill.dynamic_kd_ir_real_attenuation_temperature == 0.15
    assert default_cfg.distill.dynamic_kd_artifact_max_delta == 0.10
    assert default_cfg.gan_bridge.ir_real_rgb_teacher_weights == (0.0, 0.0, 0.5, 0.45, 0.4)
    assert default_cfg.gan_bridge.inter_privileged_rgb_weights == (0.0, 0.0, 0.4, 0.35, 0.3)
    assert default_cfg.gan_bridge.ir_gan_privileged_rgb_weights == (0.0, 0.4, 0.35, 0.3, 0.25)

    disabled_cfg = build_training_config(parse_args([
        "--data_root", "synthetic",
        "--kd-denominator-mode", "hm",
        "--no-dynamic-kd",
        "--dynamic-kd-ir-real-max-delta", "0.2",
        "--dynamic-kd-ir-real-min-total-weight", "0.6",
        "--dynamic-kd-ir-real-attenuation-temperature", "0.2",
        "--dynamic-kd-artifact-max-delta", "0.05",
        "--dynamic-kd-temperature", "0.15",
        "--dynamic-kd-ema-momentum", "0.95",
        "--dynamic-kd-min-weight", "0.1",
        "--dynamic-kd-max-weight", "0.9",
    ]))
    assert disabled_cfg.distill.kd_denominator_mode == "hm"
    assert disabled_cfg.distill.dynamic_kd_enabled is False
    assert disabled_cfg.distill.dynamic_kd_ir_real_max_delta == 0.2
    assert disabled_cfg.distill.dynamic_kd_ir_real_min_total_weight == 0.6
    assert disabled_cfg.distill.dynamic_kd_ir_real_attenuation_temperature == 0.2
    assert disabled_cfg.distill.dynamic_kd_artifact_max_delta == 0.05
    assert disabled_cfg.distill.dynamic_kd_temperature == 0.15
    assert disabled_cfg.distill.dynamic_kd_ema_momentum == 0.95
    assert disabled_cfg.distill.dynamic_kd_min_weight == 0.1
    assert disabled_cfg.distill.dynamic_kd_max_weight == 0.9

    reenabled_cfg = build_training_config(parse_args([
        "--data_root", "synthetic", "--no-dynamic-kd", "--dynamic-kd",
    ]))
    assert reenabled_cfg.distill.dynamic_kd_enabled is True
