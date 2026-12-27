"""Unit and integration tests for tools/diagnose_slow_teacher.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from config import FCOSModelConfig, TrainingConfig
from models.fcos_models import build_fcos_model
from tools import diagnose_slow_teacher as diag


def _write_fake_flir_val(root: Path, stems=("FLIR_00001_PreviewData", "FLIR_00002_PreviewData")) -> None:
    jpeg_dir = root / "JPEGImages"
    ann_dir = root / "Annotations"
    jpeg_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    (root / "align_validation.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
    for idx, stem in enumerate(stems):
        img = Image.new("L", (160, 120), color=80 + idx * 30)
        img.save(jpeg_dir / f"{stem}.jpeg", format="JPEG")
        xml = f"""<annotation>
  <size><width>160</width><height>120</height><depth>1</depth></size>
  <object>
    <name>car</name>
    <bndbox><xmin>{20 + idx * 5}</xmin><ymin>30</ymin><xmax>{90 + idx * 5}</xmax><ymax>95</ymax></bndbox>
  </object>
  <object>
    <name>person</name>
    <bndbox><xmin>105</xmin><ymin>25</ymin><xmax>140</xmax><ymax>100</ymax></bndbox>
  </object>
</annotation>
"""
        (ann_dir / f"{stem}.xml").write_text(xml, encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_curves_cli_compares_runs_and_plots_png(tmp_path: Path):
    e0_dir = tmp_path / "exp_E0"
    e1_dir = tmp_path / "exp_E1"

    def _rec(step, teacher, valid, fg, sel, iou, mae, cov, *, final=False):
        return {
            "global_step": step,
            "phase": "PHASE3_ADAPTATION" if step < 10000 else "PHASE4_IR_FOCUS",
            "teacher": teacher,
            "trigger": "final" if final else "periodic",
            "scope": "full_ir_validation" if final else "fixed_ir_validation",
            "metrics": {
                "selected_rows": sel,
                "selected_foreground_rows": fg,
                "valid_rows": int(round(sel * valid)),
                "valid_fraction": valid,
                "foreground_class_accuracy": 0.92,
                "foreground_box_iou_mean": iou,
                "quality_mae_foreground": mae,
                "gt_coverage": cov,
            },
        }

    _write_jsonl(
        e0_dir / "logs" / "pseudo_label_eval.jsonl",
        [
            _rec(4000, "ir", 0.72, 820, 1000, 0.74, 0.08, 0.65),
            _rec(4000, "rgb", 0.70, 800, 1000, 0.73, 0.08, 0.64),
            _rec(8000, "ir", 0.78, 860, 1000, 0.77, 0.07, 0.72),
            _rec(8000, "rgb", 0.77, 855, 1000, 0.77, 0.07, 0.71),
            _rec(12000, "ir", 0.75, 830, 1000, 0.75, 0.09, 0.70),
            _rec(12000, "rgb", 0.77, 850, 1000, 0.76, 0.07, 0.71),
            _rec(12000, "ir", 0.74, 3300, 4000, 0.75, 0.09, 0.69, final=True),
            _rec(12000, "rgb", 0.76, 3400, 4000, 0.76, 0.07, 0.70, final=True),
        ],
    )
    (e0_dir / "logs" / "train_20261227_100000.log").write_text(
        "10:00:00  step=4000 phase=PHASE3_ADAPTATION mAP@0.5=0.6800 ir_teacher_mAP@0.5=0.6950\n"
        "10:00:00  step=8000 phase=PHASE3_ADAPTATION mAP@0.5=0.7050 ir_teacher_mAP@0.5=0.7200\n"
        "10:00:00  step=12000 phase=PHASE4_IR_FOCUS mAP@0.5=0.6950 ir_teacher_mAP@0.5=0.7100\n",
        encoding="utf-8",
    )

    # E1: stronger drop and live-log fallback without final print_history summary.
    _write_jsonl(
        e1_dir / "logs" / "pseudo_label_eval.jsonl",
        [
            _rec(4000, "ir", 0.72, 820, 1000, 0.74, 0.08, 0.65),
            _rec(8000, "ir", 0.76, 840, 1000, 0.76, 0.09, 0.70),
            _rec(12000, "ir", 0.64, 710, 1000, 0.70, 0.14, 0.61),
        ],
    )
    (e1_dir / "logs" / "train_20261227_110000.log").write_text(
        "11:00:00  [003990] Phase: PHASE3_ADAPTATION | Loss: 1.5\n"
        "11:01:00  [IR Val] mAP@0.5: 0.6700 (50.0s)\n"
        "11:02:00  [IR Teacher Val] mAP@0.5: 0.6900 (50.0s)\n"
        "11:10:00  [007980] Phase: PHASE3_ADAPTATION | Loss: 1.3\n"
        "11:11:00  [IR Val] mAP@0.5: 0.6900 (50.0s)\n"
        "11:12:00  [IR Teacher Val] mAP@0.5: 0.7050 (50.0s)\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "diag_curves"
    diag.main([
        "curves",
        "--run", f"E0={e0_dir}",
        "--run", f"E1={e1_dir}",
        "--output-dir", str(out_dir),
    ])

    summary_json = json.loads((out_dir / "summary_curves.json").read_text(encoding="utf-8"))
    assert summary_json["runs"]["E0"]["drift_summary"]["ir"]["valid_drop_from_peak"] == pytest.approx(-0.03)
    assert summary_json["runs"]["E1"]["drift_summary"]["ir"]["valid_drop_from_peak"] == pytest.approx(-0.12)
    assert summary_json["runs"]["E1"]["drift_summary"]["ir"]["last_bg_fp_rate"] == pytest.approx(0.29)
    assert len(summary_json["runs"]["E0"]["online_eval"]) == 3
    assert len(summary_json["runs"]["E1"]["online_eval"]) == 2
    assert (out_dir / "summary_curves.txt").is_file()
    plot_file = out_dir / "confirmation_bias_curves.png"
    assert plot_file.is_file() and plot_file.stat().st_size > 5000


def test_compute_weight_lag_groups_and_skips_int_buffers():
    ir_state = {
        "adapter.detector.backbone.body.conv1.weight": torch.tensor([3.0, 4.0]),
        "adapter.detector.backbone.body.bn1.num_batches_tracked": torch.tensor(100, dtype=torch.long),
        "adapter.detector.head.classification_head.cls_logits.weight": torch.tensor([1.0, 0.0]),
    }
    slow_state = {
        "adapter.detector.backbone.body.conv1.weight": torch.tensor([3.0, 4.0]),
        "adapter.detector.backbone.body.bn1.num_batches_tracked": torch.tensor(20, dtype=torch.long),
        "adapter.detector.head.classification_head.cls_logits.weight": torch.tensor([0.0, 1.0]),
    }
    lag = diag.compute_weight_lag(ir_state, slow_state)
    assert lag["backbone"]["cosine_similarity"] == pytest.approx(1.0)
    assert lag["backbone"]["l2_distance"] == pytest.approx(0.0)
    assert lag["backbone"]["numel"] == 2
    assert lag["head_cls"]["cosine_similarity"] == pytest.approx(0.0)
    assert lag["head_cls"]["l2_distance"] == pytest.approx(2.0 ** 0.5)
    assert lag["overall"]["numel"] == 4


def test_collapse_and_match_nms_boxes_handles_duplicates_and_scaling():
    # Two overlapping anchors on the same object + one distant FP anchor
    pred = SimpleNamespace(
        boxes=torch.tensor([
            [10.0, 20.0, 50.0, 60.0],
            [12.0, 21.0, 51.0, 61.0],
            [100.0, 100.0, 130.0, 130.0],
        ]),
        class_logits=torch.tensor([
            [3.0, -3.0, -3.0],
            [2.0, -3.0, -3.0],
            [-3.0, 2.5, -3.0],
        ]),
        quality_logits=torch.tensor([2.0, 1.0, 1.5]),
    )
    selected = torch.tensor([True, True, True])
    hm = torch.tensor([0.90, 0.70, 0.80])

    # Transformed size (200, 200) -> original size (400, 400) scales x2
    collapsed = diag.collapse_kd_pseudo_boxes(
        pred, selected, hm, transformed_size=(200, 200), original_size=(400, 400), nms_iou=0.5
    )
    assert collapsed["boxes"].shape == (2, 4)
    assert collapsed["boxes"][0].tolist() == pytest.approx([20.0, 40.0, 100.0, 120.0])

    gt_boxes = torch.tensor([[20.0, 40.0, 100.0, 120.0], [300.0, 10.0, 350.0, 60.0]])
    gt_labels = torch.tensor([0, 2], dtype=torch.long)
    matched = diag.match_nms_boxes_to_gt(collapsed, gt_boxes, gt_labels, iou_threshold=0.5)
    assert matched["tp"] == 1
    assert matched["fp"] == 1
    assert matched["fn"] == 1
    assert matched["precision"] == pytest.approx(0.5)
    assert matched["recall"] == pytest.approx(0.5)
    assert matched["gt_matched"] == [True, False]


def test_checkpoint_diagnostics_end_to_end_with_visualizations(tmp_path: Path):
    data_root = tmp_path / "flir_align"
    _write_fake_flir_val(data_root)

    model_cfg = FCOSModelConfig(
        weights=None,
        pretrained_backbone=False,
        min_sizes=(128,),
        max_size=192,
        trainable_backbone_layers=1,
    )
    train_cfg = TrainingConfig(model=model_cfg, device="cpu")
    ir_model = build_fcos_model(train_cfg)
    slow_model = build_fcos_model(train_cfg)
    # Perturb slow_model slightly so weight lag is non-zero and deterministic.
    with torch.no_grad():
        for p_slow, p_ir in zip(slow_model.parameters(), ir_model.parameters()):
            p_slow.copy_(p_ir)
            p_slow.add_(0.01)

    ckpt_path = tmp_path / "e0_final.pth"
    cmp_ckpt_path = tmp_path / "e1_final.pth"
    payload = {
        "metadata": {
            "model": {
                **vars(model_cfg),
                "classification_init_mode": model_cfg.classification_init_mode.value,
            }
        },
        "student": ir_model.state_dict(),
        "ir_teacher": ir_model.state_dict(),
        "rgb_teacher": slow_model.state_dict(),
        "global_step": 12000,
        "ema_updates": {"ir": 6400, "rgb": 4500},
    }
    torch.save(payload, ckpt_path)
    torch.save(payload, cmp_ckpt_path)

    out_dir = tmp_path / "diag_ckpt"
    diag.main([
        "checkpoint",
        "--checkpoint", str(ckpt_path),
        "--compare-checkpoint", str(cmp_ckpt_path),
        "--compare-label", "E1_teacher_ir",
        "--data-root", str(data_root),
        "--output-dir", str(out_dir),
        "--phase", "phase4",
        "--max-images", "2",
        "--batch-size", "2",
        "--workers", "0",
        "--device", "cpu",
        "--num-vis", "2",
    ])

    report = json.loads((out_dir / "checkpoint_report.json").read_text(encoding="utf-8"))
    assert report["images_evaluated"] == 2
    assert report["global_step"] == 12000
    assert report["weight_lag"]["overall"]["l2_distance"] > 0.0
    assert set(report["matched_ir_kd_audit"]) == {"teacher_ir", "teacher_slow", "E1_teacher_ir"}
    assert "overconfidence_bias_fg" in report["matched_ir_kd_audit"]["teacher_ir"]
    assert report["gt_rescue_kd_mask"]["overall"]["gt_total"] == 4
    assert len(report["visualizations"]) == 2
    assert (out_dir / "summary.txt").is_file()
    assert (out_dir / "vis" / "index_summary.csv").is_file()

    pngs = sorted((out_dir / "vis").glob("*.png"))
    assert len(pngs) == 2
    for png in pngs:
        assert png.stat().st_size > 5000
        with Image.open(png) as img:
            assert img.width > 1200  # 4-panel horizontal visualization


def test_render_comparison_figure_highlights_slow_rescue_without_font_warnings(tmp_path: Path, recwarn):
    data_root = tmp_path / "flir_vis"
    _write_fake_flir_val(data_root, stems=("FLIR_00010_PreviewData",))
    img_path = data_root / "JPEGImages" / "FLIR_00010_PreviewData.jpeg"

    gt_boxes = torch.tensor([[20.0, 30.0, 90.0, 95.0], [105.0, 25.0, 140.0, 100.0]])
    gt_labels = torch.tensor([1, 0], dtype=torch.long)

    # teacher_ir misses person GT and emits a background FP
    ir_pred = {
        "boxes": torch.tensor([[21.0, 31.0, 89.0, 94.0], [5.0, 5.0, 25.0, 25.0]]),
        "labels": torch.tensor([1, 2], dtype=torch.long),
        "scores": torch.tensor([0.85, 0.62]),
    }
    # teacher_slow gets both car + rescued person GT with 0 FPs
    slow_pred = {
        "boxes": torch.tensor([[20.0, 30.0, 90.0, 95.0], [106.0, 26.0, 139.0, 99.0]]),
        "labels": torch.tensor([1, 0], dtype=torch.long),
        "scores": torch.tensor([0.88, 0.79]),
    }
    ir_rec = {
        "sel_count": 20,
        "valid_fraction": 0.5,
        "bg_fp_rate": 0.4,
        "nms_pred": ir_pred,
        "nms_match": diag.match_nms_boxes_to_gt(ir_pred, gt_boxes, gt_labels),
    }
    slow_rec = {
        "sel_count": 22,
        "valid_fraction": 0.9,
        "bg_fp_rate": 0.05,
        "nms_pred": slow_pred,
        "nms_match": diag.match_nms_boxes_to_gt(slow_pred, gt_boxes, gt_labels),
    }

    out_png = tmp_path / "rescue_3panel.png"
    diag.render_comparison_figure(
        img_path,
        "FLIR_00010_PreviewData",
        gt_boxes,
        gt_labels,
        ("person", "car", "bicycle"),
        ir_rec,
        slow_rec,
        out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 5000
    glyph_warnings = [w for w in recwarn if "missing from font" in str(w.message).lower()]
    assert not glyph_warnings
    with Image.open(out_png) as img:
        assert img.width > 900  # 3-panel horizontal visualization

