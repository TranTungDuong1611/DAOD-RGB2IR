"""Unit and integration tests for Part 5: small-object & rare-class (bicycle) upgrades."""

import math
from pathlib import Path
import tempfile

from PIL import Image
import pytest
import torch
from torch.utils.data import WeightedRandomSampler

from config import (
    BridgeScheduleConfig,
    DataConfig,
    DistillConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    LossConfig,
    Phase,
    TrainingConfig,
)
from data.dataloaders import (
    build_ir_train_dataloader,
    build_ir_val_dataloader,
    build_rgb_train_dataloader,
    compute_repeat_factors,
)
from data.datasets import FLIRRGBDataset
from example_flir import build_training_config, parse_args
from loss.detection_criterion import (
    DetectionLossCriterion,
    _select_distillation_rows,
    select_distillation_masks,
)
from models.detector_adapter import (
    DistillationPair,
    DistillationSettings,
    Predictions,
    SupervisedBatch,
)
from training.step_policy import distillation_settings


# ---------------------------------------------------------------------------
# 5A: center_sampling_radius + supervised GIoU box loss
# ---------------------------------------------------------------------------

def test_part5a_defaults_and_loss_config_validation():
    assert FCOSModelConfig().center_sampling_radius == 1.5
    assert LossConfig().sup_box_loss_type == "giou"
    assert LossConfig(sup_box_loss_type="iou").sup_box_loss_type == "iou"
    for bad in ("ciou", "", "GIoU", None):
        with pytest.raises(ValueError):
            LossConfig(sup_box_loss_type=bad)
    with pytest.raises(ValueError):
        DetectionLossCriterion(sup_box_loss_type="diou")


def test_supervised_giou_gives_nonzero_gradient_on_disjoint_small_boxes():
    # Two small boxes that do not overlap at all: [50, 50, 70, 70] vs [100, 100, 120, 120].
    def _run(box_loss_type: str):
        criterion = DetectionLossCriterion(sup_box_loss_type=box_loss_type)
        boxes = torch.tensor([[50.0, 50.0, 70.0, 70.0]], requires_grad=True)
        batch = SupervisedBatch(
            (Predictions(torch.zeros(1, 3, requires_grad=True), boxes, torch.zeros(1, requires_grad=True)),),
            ({
                "class_targets": torch.tensor([[0.0, 0.0, 1.0]]),
                "box_targets": torch.tensor([[100.0, 100.0, 120.0, 120.0]]),
                "quality_targets": torch.ones(1),
                "foreground": torch.ones(1, dtype=torch.bool),
            },),
        )
        loss_box = criterion.supervised(batch).losses["loss_box"]
        loss_box.backward()
        return float(loss_box.item()), boxes.grad.detach().clone()

    iou_loss, iou_grad = _run("iou")
    giou_loss, giou_grad = _run("giou")

    # Plain IoU saturates at 1.0 with zero gradient on disjoint boxes.
    assert iou_loss == pytest.approx(1.0)
    assert float(iou_grad.abs().sum()) == 0.0

    # GIoU > 1.0 and produces finite gradients whose descent step reduces loss and pulls the box toward GT.
    assert giou_loss > 1.0
    assert torch.isfinite(giou_grad).all()
    assert float(giou_grad.abs().sum()) > 0.0
    # Right/bottom edges expand toward GT [100, 100, 120, 120] and box center moves toward GT.
    assert giou_grad[0, 2] < 0 and giou_grad[0, 3] < 0
    stepped = torch.tensor([[50.0, 50.0, 70.0, 70.0]]) - 50.0 * giou_grad
    assert stepped[0, [0, 2]].mean() > 60.0
    assert stepped[0, [1, 3]].mean() > 60.0
    next_batch = SupervisedBatch(
        (Predictions(torch.zeros(1, 3), stepped, torch.zeros(1)),),
        ({
            "class_targets": torch.tensor([[0.0, 0.0, 1.0]]),
            "box_targets": torch.tensor([[100.0, 100.0, 120.0, 120.0]]),
            "quality_targets": torch.ones(1),
            "foreground": torch.ones(1, dtype=torch.bool),
        },),
    )
    assert float(DetectionLossCriterion(sup_box_loss_type="giou").supervised(next_batch).losses["loss_box"]) < giou_loss


# ---------------------------------------------------------------------------
# 5B: Class-balanced KD Top-K + class-aware min_hm
# ---------------------------------------------------------------------------

def test_part5b_distill_config_and_settings_validation():
    defaults = DistillConfig()
    assert defaults.class_balance_min_share == 0.15
    assert defaults.class_min_hm_scales == (0.9, 1.0, 0.75)

    for kwargs in (
        {"class_balance_min_share": -0.01},
        {"class_balance_min_share": 0.4},  # > 1/3 for 3 classes
        {"class_balance_min_share": float("nan")},
        {"class_balance_min_share": True},
        {"class_min_hm_scales": ()},
        {"class_min_hm_scales": (1.0, 0.0, 1.0)},
        {"class_min_hm_scales": (1.0, -0.5, 1.0)},
        {"class_min_hm_scales": (1.0, float("inf"), 1.0)},
        {"class_min_hm_scales": (1.0, True, 1.0)},
    ):
        with pytest.raises(ValueError):
            DistillConfig(**kwargs)

    cfg = TrainingConfig()
    resolved = distillation_settings(cfg, "ir", Phase.PHASE4_IR_FOCUS)
    assert resolved.class_balance_min_share == 0.15
    assert resolved.class_min_hm_scales == (0.9, 1.0, 0.75)


def test_class_balanced_kd_protects_rare_bicycle_without_exceeding_budget():
    # 200 rows: 100 cars (HM=0.85), 50 persons (HM=0.65), 4 bicycles (HM=0.28), 46 low noise (HM=0.05).
    probs = torch.full((200, 3), 0.01)
    probs[:100, 1] = 0.85      # car
    probs[100:150, 0] = 0.65   # person
    probs[150:154, 2] = 0.28   # bicycle
    probs[154:, 0] = 0.05      # background noise
    quality = torch.ones(200)

    # Global top-K (top_ratio=0.10 -> budget=20, min_hm=0.35) starves bicycle completely.
    legacy = DistillationSettings(top_ratio=0.10, min_hm=0.35, hm_alpha=1.0, hm_beta=0.0)
    legacy_mask, _ = _select_distillation_rows(probs, quality, legacy)
    assert int(legacy_mask.sum()) == 20
    assert int(legacy_mask[150:154].sum()) == 0
    assert int(legacy_mask[:100].sum()) == 20

    # Class-balanced (min_share=0.15 -> reserve up to 3 per class, scales=(0.9, 1.0, 0.75)):
    # bicycle threshold = 0.35 * 0.75 = 0.2625 -> 0.28 clears it and secures 3 reserved slots.
    balanced = DistillationSettings(
        top_ratio=0.10,
        min_hm=0.35,
        hm_alpha=1.0,
        hm_beta=0.0,
        class_balance_min_share=0.15,
        class_min_hm_scales=(0.9, 1.0, 0.75),
    )
    bal_mask, _ = _select_distillation_rows(probs, quality, balanced)
    assert int(bal_mask.sum()) == 20
    assert int(bal_mask[150:154].sum()) == 3  # bicycle protected!
    assert int(bal_mask[100:150].sum()) == 3  # person reserved!
    assert int(bal_mask[:100].sum()) == 14    # car fills remaining global quota
    assert int(bal_mask[154:].sum()) == 0     # zero background noise


def test_class_balanced_kd_never_picks_below_floor_noise_and_matches_audit_masks():
    # Batch has strong cars (0.85) and only weak bicycle noise (0.10 < 0.35 * 0.75 = 0.2625).
    probs = torch.full((100, 3), 0.01)
    probs[:40, 1] = 0.85
    probs[40:, 2] = 0.10
    quality = torch.ones(100)
    settings = DistillationSettings(
        top_ratio=0.10,
        min_hm=0.35,
        hm_alpha=1.0,
        hm_beta=0.0,
        class_balance_min_share=0.15,
        class_min_hm_scales=(0.9, 1.0, 0.75),
    )
    mask, _ = _select_distillation_rows(probs, quality, settings)
    assert int(mask.sum()) == 10
    assert int(mask[40:].sum()) == 0  # never pulls sub-threshold bicycle noise
    assert int(mask[:40].sum()) == 10

    # Uniform scales + min_share=0 matches legacy behavior bit-for-bit.
    legacy = DistillationSettings(top_ratio=0.10, min_hm=0.35, hm_alpha=1.0, hm_beta=0.0)
    uniform = DistillationSettings(
        top_ratio=0.10, min_hm=0.35, hm_alpha=1.0, hm_beta=0.0,
        class_balance_min_share=0.0, class_min_hm_scales=(1.0, 1.0, 1.0),
    )
    m_legacy, _ = _select_distillation_rows(probs, quality, legacy)
    m_uniform, _ = _select_distillation_rows(probs, quality, uniform)
    assert torch.equal(m_legacy, m_uniform)

    # Audit helper select_distillation_masks matches criterion.distillation().selected_masks.
    logits = torch.logit(probs)
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]]).repeat(50, 1)
    q_logits = torch.full((50,), 10.0)
    preds = (
        Predictions(logits[:50], boxes, q_logits),
        Predictions(logits[50:], boxes, q_logits),
    )
    kd_res = DetectionLossCriterion().distillation(DistillationPair(preds, preds), settings)
    audit_masks = select_distillation_masks(preds, settings)
    for m_kd, m_audit in zip(kd_res.selected_masks, audit_masks):
        assert torch.equal(m_kd, m_audit)

    # Mismatched class_min_hm_scales length raises clearly.
    bad_scales = DistillationSettings(top_ratio=0.5, min_hm=0.1, class_min_hm_scales=(1.0, 1.0))
    with pytest.raises(ValueError, match="class_min_hm_scales"):
        _select_distillation_rows(probs, quality, bad_scales)


# ---------------------------------------------------------------------------
# 5C: Repeat Factor Sampling (LVIS) on labeled RGB source loader only
# ---------------------------------------------------------------------------

def _write_synthetic_flir(root: Path, rgb_specs, ir_count: int = 4):
    """Create a minimal disjoint FLIR directory for RFS dataloader tests."""
    (root / "JPEGImages").mkdir(parents=True)
    (root / "Annotations").mkdir(parents=True)
    total = len(rgb_specs)
    assert total == ir_count, "disjoint split halves align_train.txt equally"

    train_stems = []
    for idx, boxes in enumerate(rgb_specs):
        stem = f"FLIR_{idx:05d}_PreviewData"
        train_stems.append(stem)
        rgb_name = stem.replace("_PreviewData", "") + "_RGB.jpg"
        Image.new("RGB", (64, 64)).save(root / "JPEGImages" / rgb_name)
        Image.new("L", (64, 64)).save(root / "JPEGImages" / f"{stem}.jpeg")
        objs = "".join(
            f"<object><name>{name}</name><bndbox>"
            f"<xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>"
            f"</bndbox></object>"
            for name, x1, y1, x2, y2 in boxes
        )
        (root / "Annotations" / f"{stem}.xml").write_text(
            f"<annotation><size><width>64</width><height>64</height></size>{objs}</annotation>",
            encoding="utf-8",
        )

    for idx in range(ir_count):
        stem = f"FLIR_{100 + idx:05d}_PreviewData"
        train_stems.append(stem)
        Image.new("L", (64, 64)).save(root / "JPEGImages" / f"{stem}.jpeg")

    val_stem = "FLIR_90000_PreviewData"
    Image.new("L", (64, 64)).save(root / "JPEGImages" / f"{val_stem}.jpeg")
    (root / "Annotations" / f"{val_stem}.xml").write_text(
        "<annotation><object><name>car</name><bndbox>"
        "<xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax>"
        "</bndbox></object></annotation>",
        encoding="utf-8",
    )
    (root / "align_train.txt").write_text("\n".join(train_stems) + "\n", encoding="utf-8")
    (root / "align_validation.txt").write_text(val_stem + "\n", encoding="utf-8")


def test_rfs_exact_lvis_formula_and_source_only_isolation():
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            DataConfig(rgb_rfs_threshold=bad)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 20 labeled RGB images:
        # - 18 images with car (freq = 18/20 = 0.90 >= 0.25 -> r = 1.0)
        # - 1 image with bicycle (freq = 1/20 = 0.05 < 0.25 -> r = sqrt(0.25/0.05) = sqrt(5))
        # - 1 image with only a tiny ignored box (< min_area=16) -> treated as empty -> r = 1.0
        rgb_specs = (
            [[("car", 10, 10, 40, 40)] for _ in range(18)]
            + [[("bicycle", 10, 10, 30, 30)]]
            + [[("bicycle", 1, 1, 3, 3)]]  # area = 4 < min_area=16 -> ignored!
        )
        _write_synthetic_flir(root, rgb_specs, ir_count=20)
        stems = [f"FLIR_{i:05d}_PreviewData" for i in range(20)]
        dataset = FLIRRGBDataset(str(root), split="train", stems=stems, min_area=16.0)

        factors = compute_repeat_factors(dataset, threshold=0.25)
        assert factors.shape == (20,)
        for i in range(18):
            assert factors[i].item() == pytest.approx(1.0)
        assert factors[18].item() == pytest.approx(math.sqrt(0.25 / 0.05))
        assert factors[19].item() == pytest.approx(1.0)

        # Disabled threshold -> all 1.0.
        assert torch.equal(compute_repeat_factors(dataset, threshold=0.0), torch.ones(20, dtype=torch.double))

        # Build dataloaders: ONLY rgb_train uses WeightedRandomSampler.
        cfg = TrainingConfig(data=DataConfig(root=str(root), rgb_rfs_threshold=0.25), device="cpu")
        cfg.loader.train.num_workers = 0
        cfg.loader.eval.num_workers = 0
        rgb_loader = build_rgb_train_dataloader(cfg)
        ir_loader = build_ir_train_dataloader(cfg)
        ir_val_loader = build_ir_val_dataloader(cfg)
        assert isinstance(rgb_loader.sampler, WeightedRandomSampler)
        assert not isinstance(ir_loader.sampler, WeightedRandomSampler)
        assert not isinstance(ir_val_loader.sampler, WeightedRandomSampler)

        # Disabled RFS -> standard random sampler (not WeightedRandomSampler).
        cfg_off = TrainingConfig(data=DataConfig(root=str(root), rgb_rfs_threshold=0.0), device="cpu")
        cfg_off.loader.train.num_workers = 0
        rgb_loader_off = build_rgb_train_dataloader(cfg_off)
        assert not isinstance(rgb_loader_off.sampler, WeightedRandomSampler)


def test_part5_cli_parses_defaults_and_overrides():
    default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
    assert default_cfg.model.center_sampling_radius == 1.5
    assert default_cfg.loss.sup_box_loss_type == "giou"
    assert default_cfg.distill.class_balance_min_share == 0.15
    assert default_cfg.distill.class_min_hm_scales == (0.9, 1.0, 0.75)
    assert default_cfg.data.rgb_rfs_threshold == 0.25

    custom_cfg = build_training_config(parse_args([
        "--data_root", "synthetic",
        "--center_sampling_radius", "2.0",
        "--sup-box-loss-type", "iou",
        "--kd-class-balance-share", "0.1",
        "--kd-class-min-hm-scales", "0.95", "1.0", "0.8",
        "--rgb-rfs-threshold", "0.0",
    ]))
    assert custom_cfg.model.center_sampling_radius == 2.0
    assert custom_cfg.loss.sup_box_loss_type == "iou"
    assert custom_cfg.distill.class_balance_min_share == 0.1
    assert custom_cfg.distill.class_min_hm_scales == (0.95, 1.0, 0.8)
    assert custom_cfg.data.rgb_rfs_threshold == 0.0


def test_dual_teacher_ir_real_propagates_class_balanced_kd_to_both_teachers():
    from scheduler import BridgeDomainScheduler
    from training.step_policy import resolve_step

    config = TrainingConfig(
        workflow="gan_bridge",
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        total_iters=10,
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=(
                (1, 0, 0, 0),
                (1, 0, 0, 0),
                (0, 0, 0, 1),
                (0, 0, 0, 1),
                (0, 0, 0, 1),
            ),
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    expected_weights = {2: (0.5, 0.5), 3: (0.55, 0.45), 4: (0.6, 0.4)}
    for stage_idx, weights in expected_weights.items():
        scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
        target_step = stage_idx * 2
        for step in range(target_step):
            scheduler.get_next_domain(step)
        plan = resolve_step(config, scheduler, target_step, ema_initialized=True)
        assert plan.appearance_domain == "ir_real"
        assert plan.teacher_names == ("ir", "rgb")
        assert plan.ema_target == "ir"
        assert plan.teacher_distill_weights == pytest.approx(weights)
        ir_top, ir_hm = config.distill.ir_teacher.get_params(plan.phase)
        assert len(plan.distillation) == 2
        for _, settings in plan.distillation:
            assert settings.top_ratio == ir_top
            assert settings.min_hm == ir_hm
            assert settings.class_balance_min_share == 0.15
            assert settings.class_min_hm_scales == (0.9, 1.0, 0.75)
