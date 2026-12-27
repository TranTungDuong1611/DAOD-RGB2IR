"""Offline diagnostics for teacher_slow vs teacher_ir (E0 / E1 confirmation-bias proof).

Two standalone subcommands:
1. ``curves``:
   Read ``logs/pseudo_label_eval.jsonl`` (and optional ``logs/train_*.log``) from
   one or more runs (e.g. E0 vs E1), print a summary table, save JSON metrics,
   and plot confirmation-bias curves (valid_fraction, bg_fp_rate, box IoU,
   quality MAE, GT coverage, online IR mAP@0.5).
2. ``checkpoint``:
   Load a saved checkpoint (``best_ir_teacher.pth``, ``final_model.pth``, ...),
   measure weight lag between ``teacher_slow`` (``rgb_teacher``) and
   ``teacher_ir`` (``ir_teacher``), run a matched-threshold ``ir_real`` KD
   pseudo-label audit + disagreement rescue analysis on FLIR IR Val, and save
   multi-panel bounding-box visualizations directly on dataset images.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.ops import batched_nms, box_iou

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import EvalLoaderConfig, Phase, TrainingConfig
from data import FLIRIRDataset
from data.dataloaders import build_loader
from data.ir_annotations import IRAnnotationReader
from evaluate_coco import _build_model_from_checkpoint
from evaluator import (
    aggregate_pseudo_label_metrics,
    evaluate_pseudo_labels,
    select_fixed_ir_subset,
)
from loss.detection_criterion import _select_distillation_rows
from models.fcos_adapter import _aligned_box_iou
from training.step_policy import distillation_settings


PHASE_MAP: Dict[str, Phase] = {
    "phase1": Phase.PHASE1_RGB_WARMUP,
    "phase2": Phase.PHASE2_TRANSITION,
    "phase3": Phase.PHASE3_ADAPTATION,
    "phase4": Phase.PHASE4_IR_FOCUS,
}

TEACHER_DISPLAY = {
    "ir": "teacher_ir",
    "rgb": "teacher_slow",
}

GT_CLASS_COLORS = {
    "person": "#00E5FF",
    "car": "#FFA726",
    "bicycle": "#FF4081",
}


def _safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    return float(numerator) / float(denominator) if denominator else None


def _fmt_pct(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return "  N/A "
    return f"{value * 100.0:6.2f}%"


def _fmt_num(value: Optional[float], digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def _bg_fp_rate(metrics: Mapping[str, Any]) -> Optional[float]:
    selected = metrics.get("selected_rows") or 0
    fg = metrics.get("selected_foreground_rows") or 0
    if selected <= 0:
        return None
    return float(selected - fg) / float(selected)


# ---------------------------------------------------------------------------
# Subcommand 1: curves (pseudo_label_eval.jsonl + train log)
# ---------------------------------------------------------------------------

def _resolve_jsonl_path(run_path: Path) -> Path:
    if run_path.is_file():
        return run_path
    candidate = run_path / "logs" / "pseudo_label_eval.jsonl"
    if candidate.is_file():
        return candidate
    direct = run_path / "pseudo_label_eval.jsonl"
    if direct.is_file():
        return direct
    raise FileNotFoundError(
        f"Could not find pseudo_label_eval.jsonl under {run_path}"
    )


def load_pseudo_label_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            text = line.strip()
            if not text:
                continue
            item = json.loads(text)
            metrics = dict(item.get("metrics") or {})
            metrics["bg_fp_rate"] = _bg_fp_rate(metrics)
            item["metrics"] = metrics
            records.append(item)
    return records


_HISTORY_RE = re.compile(
    r"step=(\d+)\s+phase=(\S+)\s+mAP@0\.5=([0-9.]+)(?:.*?ir_teacher_mAP@0\.5=([0-9.]+))?"
)
_ITER_RE = re.compile(r"\[(\d{6})\]\s+Phase:")
_IR_VAL_RE = re.compile(r"\[IR Val\]\s+mAP@0\.5:\s+([0-9.]+)")
_IR_TEACHER_VAL_RE = re.compile(r"\[IR Teacher Val\]\s+mAP@0\.5:\s+([0-9.]+)")


def parse_online_eval_history(run_path: Path, eval_period: int = 500) -> List[Dict[str, Any]]:
    """Parse online IR Val & IR Teacher Val mAP@0.5 from train logs if present."""
    run_dir = run_path.parent.parent if run_path.is_file() and run_path.parent.name == "logs" else run_path
    if not run_dir.is_dir():
        return []
    candidates: List[Path] = []
    logs_dir = run_dir / "logs"
    if logs_dir.is_dir():
        candidates.extend(sorted(logs_dir.glob("train_*.log"), key=lambda p: p.stat().st_mtime, reverse=True))
    nohup = run_dir / "nohup.log"
    if nohup.is_file():
        candidates.append(nohup)

    for log_path in candidates:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        history_rows: Dict[int, Dict[str, Any]] = {}
        for match in _HISTORY_RE.finditer(text):
            step = int(match.group(1))
            entry: Dict[str, Any] = {
                "step": step,
                "phase": match.group(2),
                "student_map": float(match.group(3)),
            }
            if match.group(4) is not None:
                entry["ir_teacher_map"] = float(match.group(4))
            history_rows[step] = entry
        if history_rows:
            return [history_rows[k] for k in sorted(history_rows)]

        # Mid-run fallback: pair incremental [IR Val] / [IR Teacher Val] with nearest step.
        live_rows: Dict[int, Dict[str, Any]] = {}
        last_iter = 0
        current_eval_step: Optional[int] = None
        for line in text.splitlines():
            iter_m = _ITER_RE.search(line)
            if iter_m:
                last_iter = int(iter_m.group(1))
                continue
            ir_m = _IR_VAL_RE.search(line)
            if ir_m:
                step = 0 if last_iter == 0 else int(round(last_iter / eval_period) * eval_period)
                current_eval_step = step
                live_rows.setdefault(step, {"step": step})["student_map"] = float(ir_m.group(1))
                continue
            irt_m = _IR_TEACHER_VAL_RE.search(line)
            if irt_m and current_eval_step is not None:
                live_rows.setdefault(current_eval_step, {"step": current_eval_step})[
                    "ir_teacher_map"
                ] = float(irt_m.group(1))
        if live_rows:
            return [live_rows[k] for k in sorted(live_rows)]
    return []


def summarize_curve_runs(
    run_specs: Sequence[Tuple[str, Path]],
    teachers: Sequence[str] = ("ir", "rgb"),
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"runs": {}}
    for label, raw_path in run_specs:
        jsonl_path = _resolve_jsonl_path(raw_path)
        records = load_pseudo_label_jsonl(jsonl_path)
        periodic: Dict[str, List[Dict[str, Any]]] = {t: [] for t in teachers}
        final_recs: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            teacher = rec.get("teacher")
            if teacher not in periodic:
                continue
            if rec.get("trigger") == "final" or rec.get("scope") == "full_ir_validation":
                final_recs[teacher] = rec
            else:
                periodic[teacher].append(rec)
        for teacher in periodic:
            periodic[teacher].sort(key=lambda r: int(r["global_step"]))

        online_eval = parse_online_eval_history(raw_path)
        drift_summary: Dict[str, Any] = {}
        for teacher, rows in periodic.items():
            if not rows:
                continue
            valid_vals = [
                (int(r["global_step"]), r["metrics"].get("valid_fraction"))
                for r in rows
                if r["metrics"].get("valid_fraction") is not None
            ]
            peak_step, peak_valid = (
                max(valid_vals, key=lambda pair: pair[1]) if valid_vals else (None, None)
            )
            last_row = rows[-1]
            last_valid = last_row["metrics"].get("valid_fraction")
            drift_summary[teacher] = {
                "num_points": len(rows),
                "first_step": int(rows[0]["global_step"]),
                "last_step": int(last_row["global_step"]),
                "peak_valid_step": peak_step,
                "peak_valid_fraction": peak_valid,
                "last_valid_fraction": last_valid,
                "valid_drop_from_peak": (
                    None
                    if peak_valid is None or last_valid is None
                    else float(last_valid - peak_valid)
                ),
                "last_bg_fp_rate": last_row["metrics"].get("bg_fp_rate"),
                "last_box_iou": last_row["metrics"].get("foreground_box_iou_mean"),
                "last_quality_mae": last_row["metrics"].get("quality_mae_foreground"),
                "last_gt_coverage": last_row["metrics"].get("gt_coverage"),
                "final_full_1013": final_recs.get(teacher, {}).get("metrics"),
            }
        summary["runs"][label] = {
            "jsonl_path": str(jsonl_path),
            "periodic": periodic,
            "final": final_recs,
            "drift_summary": drift_summary,
            "online_eval": online_eval,
        }
    return summary


def plot_confirmation_bias_curves(
    summary: Mapping[str, Any],
    output_path: Path,
    teachers: Sequence[str] = ("ir", "rgb"),
) -> Path:
    metrics_spec = [
        ("valid_fraction", "Pseudo-Label Valid Fraction (higher = cleaner)", True),
        ("bg_fp_rate", "Background FP Rate (lower = less drift)", True),
        ("foreground_box_iou_mean", "Foreground Box IoU (higher = tighter boxes)", False),
        ("quality_mae_foreground", "Quality MAE |pred_IoU - true_IoU| (lower = less overconf.)", False),
        ("gt_coverage", "GT Object Coverage / Recall (higher = better)", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=150)
    axes_flat = axes.ravel()
    palette = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E", "#17BECF"]
    run_labels = list(summary["runs"].keys())

    for ax_idx, (metric_key, title, as_pct) in enumerate(metrics_spec):
        ax = axes_flat[ax_idx]
        for run_idx, run_label in enumerate(run_labels):
            color = palette[run_idx % len(palette)]
            periodic = summary["runs"][run_label]["periodic"]
            for teacher in teachers:
                rows = periodic.get(teacher) or []
                xs, ys = [], []
                for row in rows:
                    val = row["metrics"].get(metric_key)
                    if val is None or not math.isfinite(val):
                        continue
                    xs.append(int(row["global_step"]))
                    ys.append(float(val) * (100.0 if as_pct else 1.0))
                if not xs:
                    continue
                linestyle = "-" if teacher == "ir" else "--"
                marker = "o" if teacher == "ir" else "s"
                display_name = TEACHER_DISPLAY.get(teacher, teacher)
                ax.plot(
                    xs,
                    ys,
                    label=f"{run_label}: {display_name}",
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=3.5,
                    linewidth=1.8 if teacher == "ir" else 1.4,
                    alpha=0.95 if teacher == "ir" else 0.78,
                )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("%" if as_pct else "Value")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

    # 6th subplot: Online IR Val mAP@0.5
    ax_map = axes_flat[5]
    has_map = False
    for run_idx, run_label in enumerate(run_labels):
        color = palette[run_idx % len(palette)]
        eval_rows = summary["runs"][run_label].get("online_eval") or []
        xs_t = [r["step"] for r in eval_rows if "ir_teacher_map" in r]
        ys_t = [r["ir_teacher_map"] * 100.0 for r in eval_rows if "ir_teacher_map" in r]
        xs_s = [r["step"] for r in eval_rows if "student_map" in r and r["step"] > 0]
        ys_s = [r["student_map"] * 100.0 for r in eval_rows if "student_map" in r and r["step"] > 0]
        if xs_t:
            has_map = True
            ax_map.plot(
                xs_t, ys_t, label=f"{run_label}: teacher_ir",
                color=color, linestyle="-", marker="o", markersize=3.5, linewidth=1.8,
            )
        if xs_s:
            has_map = True
            ax_map.plot(
                xs_s, ys_s, label=f"{run_label}: student",
                color=color, linestyle=":", marker="^", markersize=3.0, linewidth=1.3, alpha=0.75,
            )
    ax_map.set_title("Online IR Val mAP@0.5 (Stage 4->5 Drift)", fontsize=10.5, fontweight="bold")
    ax_map.set_xlabel("Iteration")
    ax_map.set_ylabel("mAP@0.5 (%)")
    ax_map.grid(True, linestyle=":", alpha=0.5)
    if has_map:
        ax_map.legend(fontsize=8, loc="best")
    else:
        ax_map.text(0.5, 0.5, "No train_*.log found", ha="center", va="center", transform=ax_map.transAxes)

    fig.suptitle("Confirmation-Bias & Pseudo-Label Audit Curves (FLIR IR Val)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def format_curves_table(summary: Mapping[str, Any], teachers: Sequence[str]) -> str:
    lines = [
        "=== Pseudo-Label & Confirmation-Bias Curve Summary ===",
        f"{'Run':<14} {'Teacher':<13} {'Steps':<11} {'PeakValid':<15} {'LastValid':<10} {'Drop':<9} {'LastBgFP':<9} {'BoxIoU':<8} {'QualMAE':<8} {'GTCov':<8}",
        "-" * 112,
    ]
    for run_label, data in summary["runs"].items():
        for teacher in teachers:
            d = data["drift_summary"].get(teacher)
            if not d:
                continue
            step_span = f"{d['first_step']}->{d['last_step']}"
            peak_str = (
                f"{d['peak_valid_fraction']*100:.2f}%@{d['peak_valid_step']}"
                if d["peak_valid_fraction"] is not None
                else "N/A"
            )
            drop_str = (
                f"{d['valid_drop_from_peak']*100:+.2f}%"
                if d["valid_drop_from_peak"] is not None
                else "N/A"
            )
            lines.append(
                f"{run_label:<14} {TEACHER_DISPLAY.get(teacher, teacher):<13} {step_span:<11} "
                f"{peak_str:<15} {_fmt_pct(d['last_valid_fraction']):<10} {drop_str:<9} "
                f"{_fmt_pct(d['last_bg_fp_rate']):<9} {_fmt_num(d['last_box_iou']):<8} "
                f"{_fmt_num(d['last_quality_mae']):<8} {_fmt_pct(d['last_gt_coverage']):<8}"
            )
            final_m = d.get("final_full_1013")
            if final_m:
                lines.append(
                    f"  -> Final full 1013 ({TEACHER_DISPLAY.get(teacher, teacher)}): "
                    f"valid={_fmt_pct(final_m.get('valid_fraction')).strip()} | "
                    f"bgFP={_fmt_pct(final_m.get('bg_fp_rate')).strip()} | "
                    f"boxIoU={_fmt_num(final_m.get('foreground_box_iou_mean'))} | "
                    f"qualMAE={_fmt_num(final_m.get('quality_mae_foreground'))} | "
                    f"gtCov={_fmt_pct(final_m.get('gt_coverage')).strip()}"
                )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand 2: checkpoint (weight lag + matched-threshold KD + rescue + vis)
# ---------------------------------------------------------------------------

def _param_group_for_key(key: str) -> str:
    if ".backbone.body." in key:
        return "backbone"
    if ".backbone.fpn." in key:
        return "fpn"
    if "classification_head" in key:
        return "head_cls"
    if "regression_head" in key:
        return "head_reg"
    if "quality_predictor" in key:
        return "head_quality"
    return "other"


def compute_weight_lag(
    ir_state: Mapping[str, torch.Tensor],
    slow_state: Mapping[str, torch.Tensor],
) -> Dict[str, Dict[str, float]]:
    """Measure weight proximity between teacher_ir and teacher_slow by module group."""
    buckets: Dict[str, Dict[str, float]] = {}

    def _accumulate(group: str, w_ir: torch.Tensor, w_slow: torch.Tensor) -> None:
        entry = buckets.setdefault(
            group,
            {"dot": 0.0, "norm_ir_sq": 0.0, "norm_slow_sq": 0.0, "diff_sq": 0.0, "abs_sum": 0.0, "numel": 0.0},
        )
        a = w_ir.detach().to(dtype=torch.float64).reshape(-1)
        b = w_slow.detach().to(dtype=torch.float64).reshape(-1)
        diff = b - a
        entry["dot"] += float(torch.dot(a, b).item())
        entry["norm_ir_sq"] += float(torch.dot(a, a).item())
        entry["norm_slow_sq"] += float(torch.dot(b, b).item())
        entry["diff_sq"] += float(torch.dot(diff, diff).item())
        entry["abs_sum"] += float(diff.abs().sum().item())
        entry["numel"] += float(a.numel())

    for key, w_ir in ir_state.items():
        if key not in slow_state:
            continue
        w_slow = slow_state[key]
        if not w_ir.is_floating_point() or w_ir.shape != w_slow.shape:
            continue
        group = _param_group_for_key(key)
        _accumulate(group, w_ir, w_slow)
        _accumulate("overall", w_ir, w_slow)

    report: Dict[str, Dict[str, float]] = {}
    for group, stats in buckets.items():
        norm_ir = math.sqrt(stats["norm_ir_sq"])
        norm_slow = math.sqrt(stats["norm_slow_sq"])
        l2_diff = math.sqrt(stats["diff_sq"])
        denom = norm_ir * norm_slow
        report[group] = {
            "cosine_similarity": stats["dot"] / denom if denom > 0 else float("nan"),
            "l2_distance": l2_diff,
            "relative_l2": l2_diff / norm_ir if norm_ir > 0 else float("nan"),
            "mean_abs_diff": stats["abs_sum"] / stats["numel"] if stats["numel"] > 0 else float("nan"),
            "numel": int(stats["numel"]),
        }
    return report


def _scale_boxes_to_original(
    boxes: torch.Tensor,
    transformed_size: Tuple[int, int],
    original_size: Tuple[int, int],
) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.clone()
    th, tw = transformed_size
    oh, ow = original_size
    scaled = boxes.clone()
    scaled[:, [0, 2]] *= float(ow) / float(tw)
    scaled[:, [1, 3]] *= float(oh) / float(th)
    scaled[:, [0, 2]] = scaled[:, [0, 2]].clamp(0.0, float(ow))
    scaled[:, [1, 3]] = scaled[:, [1, 3]].clamp(0.0, float(oh))
    return scaled


@torch.no_grad()
def collapse_kd_pseudo_boxes(
    prediction,
    selected_mask: torch.Tensor,
    hm: torch.Tensor,
    transformed_size: Tuple[int, int],
    original_size: Tuple[int, int],
    *,
    nms_iou: float = 0.5,
    max_boxes: int = 100,
) -> Dict[str, torch.Tensor]:
    """Collapse dense KD-selected anchors into per-object pseudo-label boxes via NMS."""
    finite = (
        torch.isfinite(prediction.boxes).all(dim=1)
        & torch.isfinite(prediction.class_logits).all(dim=1)
        & torch.isfinite(prediction.quality_logits)
    )
    keep_mask = selected_mask & finite
    if not bool(keep_mask.any().item()):
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.long),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "cls_probs": torch.zeros((0,), dtype=torch.float32),
            "qualities": torch.zeros((0,), dtype=torch.float32),
        }

    probs = prediction.class_logits[keep_mask].sigmoid()
    cls_probs, labels = probs.max(dim=1)
    qualities = prediction.quality_logits[keep_mask].sigmoid()
    scores = hm[keep_mask]
    boxes = _scale_boxes_to_original(
        prediction.boxes[keep_mask].detach().cpu(),
        transformed_size,
        original_size,
    )
    labels_cpu = labels.detach().cpu()
    scores_cpu = scores.detach().cpu()
    cls_probs_cpu = cls_probs.detach().cpu()
    qualities_cpu = qualities.detach().cpu()

    keep = batched_nms(boxes, scores_cpu, labels_cpu, iou_threshold=nms_iou)[:max_boxes]
    return {
        "boxes": boxes[keep],
        "labels": labels_cpu[keep],
        "scores": scores_cpu[keep],
        "cls_probs": cls_probs_cpu[keep],
        "qualities": qualities_cpu[keep],
    }


def match_nms_boxes_to_gt(
    pred: Mapping[str, torch.Tensor],
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    *,
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Greedy 1-to-1 matching by descending KD HM score for crisp TP/FP/FN audit."""
    num_preds = int(pred["boxes"].shape[0])
    num_gts = int(gt_boxes.shape[0])
    order = pred["scores"].argsort(descending=True) if num_preds else torch.zeros((0,), dtype=torch.long)

    pred_is_tp = [False] * num_preds
    pred_best_iou = [0.0] * num_preds
    pred_matched_gt = [-1] * num_preds
    gt_matched = [False] * num_gts
    tp_ious: List[float] = []

    if num_preds > 0 and num_gts > 0:
        ious = box_iou(pred["boxes"], gt_boxes)
        for idx_t in order:
            idx = int(idx_t.item())
            pred_label = int(pred["labels"][idx].item())
            same_cls = (gt_labels == pred_label)
            if not bool(same_cls.any().item()):
                pred_best_iou[idx] = float(ious[idx].max().item())
                continue
            candidate_ious = ious[idx].clone()
            for gt_i in range(num_gts):
                if gt_matched[gt_i] or int(gt_labels[gt_i].item()) != pred_label:
                    candidate_ious[gt_i] = -1.0
            best_iou, best_gt = candidate_ious.max(dim=0)
            best_iou_f = float(best_iou.item())
            best_gt_i = int(best_gt.item())
            if best_iou_f >= iou_threshold and best_gt_i >= 0:
                gt_matched[best_gt_i] = True
                pred_is_tp[idx] = True
                pred_best_iou[idx] = best_iou_f
                pred_matched_gt[idx] = best_gt_i
                tp_ious.append(best_iou_f)
            else:
                pred_best_iou[idx] = float(ious[idx, same_cls].max().item())

    tp = sum(1 for flag in pred_is_tp if flag)
    fp = num_preds - tp
    fn = sum(1 for flag in gt_matched if not flag)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_count": num_gts,
        "precision": _safe_ratio(tp, num_preds),
        "recall": _safe_ratio(tp, num_gts),
        "mean_tp_iou": _safe_ratio(sum(tp_ious), len(tp_ious)),
        "pred_is_tp": pred_is_tp,
        "pred_best_iou": pred_best_iou,
        "pred_matched_gt": pred_matched_gt,
        "gt_matched": gt_matched,
    }


def _compute_image_anchor_details(
    prediction,
    selected: torch.Tensor,
    hm: torch.Tensor,
    assigned_target: Optional[Mapping[str, torch.Tensor]],
    iou_threshold: float,
) -> Dict[str, Any]:
    """Per-anchor validity & calibration tensors for one image and one teacher."""
    num_rows = int(selected.shape[0])
    device = selected.device
    finite = (
        torch.isfinite(prediction.boxes).all(dim=1)
        & torch.isfinite(prediction.class_logits).all(dim=1)
        & torch.isfinite(prediction.quality_logits)
    )
    pred_labels = prediction.class_logits.argmax(dim=1)
    pred_iou = prediction.quality_logits.sigmoid()
    is_fg = torch.zeros((num_rows,), dtype=torch.bool, device=device)
    is_valid = torch.zeros((num_rows,), dtype=torch.bool, device=device)
    is_correct_cls = torch.zeros((num_rows,), dtype=torch.bool, device=device)
    true_iou = torch.zeros((num_rows,), dtype=torch.float32, device=device)
    matched_gt = torch.full((num_rows,), -1, dtype=torch.long, device=device)

    gt_count = 0
    covered_gt_mask = torch.zeros((0,), dtype=torch.bool)
    if assigned_target is not None:
        gt_count = int(assigned_target["boxes"].shape[0])
        covered_gt_mask = torch.zeros((gt_count,), dtype=torch.bool)
        matched = assigned_target["matched_idxs"]
        matched_gt = matched
        fg = (matched >= 0) & finite
        is_fg = fg
        if bool(fg.any().item()):
            gt_indices = matched[fg]
            iou_vals = _aligned_box_iou(
                prediction.boxes[fg], assigned_target["boxes"][gt_indices]
            ).clamp(0.0, 1.0)
            corr_cls = pred_labels[fg] == assigned_target["labels"][gt_indices]
            val_fg = corr_cls & (iou_vals >= iou_threshold)
            true_iou[fg] = iou_vals
            is_correct_cls[fg] = corr_cls
            is_valid[fg] = val_fg
            sel_valid_gt = matched[selected & is_valid]
            if sel_valid_gt.numel() > 0:
                covered_gt_mask[sel_valid_gt.detach().cpu().unique()] = True

    sel_fg = selected & is_fg
    sel_valid = selected & is_valid
    return {
        "selected": selected,
        "hm": hm,
        "finite": finite,
        "pred_labels": pred_labels,
        "pred_iou": pred_iou,
        "is_fg": is_fg,
        "is_valid": is_valid,
        "is_correct_cls": is_correct_cls,
        "true_iou": true_iou,
        "matched_gt": matched_gt,
        "sel_count": int(selected.sum().item()),
        "sel_fg_count": int(sel_fg.sum().item()),
        "sel_valid_count": int(sel_valid.sum().item()),
        "sel_hm_sum": float(hm[selected & finite].sum().item()) if bool((selected & finite).any().item()) else 0.0,
        "sel_finite_count": int((selected & finite).sum().item()),
        "fg_pred_iou_sum": float(pred_iou[sel_fg].sum().item()) if bool(sel_fg.any().item()) else 0.0,
        "fg_true_iou_sum": float(true_iou[sel_fg].sum().item()) if bool(sel_fg.any().item()) else 0.0,
        "gt_count": gt_count,
        "covered_gt_mask": covered_gt_mask,
    }


def _draw_panel(
    ax,
    image_np: np.ndarray,
    title: str,
    *,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    class_names: Sequence[str],
    pred: Optional[Mapping[str, torch.Tensor]] = None,
    match: Optional[Mapping[str, Any]] = None,
    rescued_gt_indices: Optional[set] = None,
) -> None:
    ax.imshow(image_np)
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
    ax.axis("off")

    if pred is None or match is None:
        # Ground Truth panel
        for box, label_t in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = box.tolist()
            cls_name = class_names[int(label_t.item())]
            color = GT_CLASS_COLORS.get(cls_name, "#00E5FF")
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.8, edgecolor=color, facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1 + 1, max(2, y1 - 3), cls_name,
                fontsize=7.2, color="black", fontweight="bold",
                bbox={"facecolor": color, "alpha": 0.85, "pad": 1.0, "edgecolor": "none"},
            )
        return

    # Draw missed GT boxes first (dashed yellow)
    for gt_i, (box, label_t) in enumerate(zip(gt_boxes, gt_labels)):
        if not match["gt_matched"][gt_i]:
            x1, y1, x2, y2 = box.tolist()
            cls_name = class_names[int(label_t.item())]
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.6, linestyle="--", edgecolor="#FFD60A", facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1 + 1, min(image_np.shape[0] - 8, y2 + 9), f"MISS:{cls_name}",
                fontsize=6.6, color="#FFD60A", fontweight="bold",
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 0.8, "edgecolor": "none"},
            )

    # Draw FP boxes (red) then TP boxes (green / cyan rescue) on top
    rescued_set = rescued_gt_indices or set()
    draw_order = [i for i, tp in enumerate(match["pred_is_tp"]) if not tp] + [
        i for i, tp in enumerate(match["pred_is_tp"]) if tp
    ]
    for idx in draw_order:
        x1, y1, x2, y2 = pred["boxes"][idx].tolist()
        cls_name = class_names[int(pred["labels"][idx].item())]
        score = float(pred["scores"][idx].item())
        is_tp = match["pred_is_tp"][idx]
        matched_gt = match["pred_matched_gt"][idx]
        is_rescue = is_tp and (matched_gt in rescued_set)

        if is_rescue:
            color, lw = "#00E5FF", 2.4
            tag = f"[RESCUE] {cls_name} {score:.2f}"
        elif is_tp:
            color, lw = "#2ECC71", 1.8
            tag = f"{cls_name} {score:.2f}"
        else:
            color, lw = "#FF3B30", 1.8
            tag = f"{cls_name} {score:.2f} FP"

        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=lw, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1 + 1, max(2, y1 - 3), tag,
            fontsize=6.8, color="black" if is_tp else "white", fontweight="bold",
            bbox={"facecolor": color, "alpha": 0.86, "pad": 1.0, "edgecolor": "none"},
        )


def render_comparison_figure(
    image_path: Path,
    stem: str,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    class_names: Sequence[str],
    ir_record: Mapping[str, Any],
    slow_record: Mapping[str, Any],
    output_path: Path,
    *,
    compare_record: Optional[Mapping[str, Any]] = None,
    compare_label: str = "E1_teacher_ir",
) -> Path:
    """Save a 3-panel (or 4-panel with compare ckpt) bounding-box visualization."""
    image_np = np.asarray(Image.open(image_path).convert("RGB"))
    num_panels = 4 if compare_record is not None else 3
    fig, axes = plt.subplots(1, num_panels, figsize=(6.2 * num_panels, 5.4), dpi=150)

    ir_match = ir_record["nms_match"]
    slow_match = slow_record["nms_match"]
    rescued_gt = {
        gt_i
        for gt_i in range(len(gt_boxes))
        if slow_match["gt_matched"][gt_i] and not ir_match["gt_matched"][gt_i]
    }

    gt_title = f"Ground Truth ({stem})\nGT objects: {len(gt_boxes)}"
    _draw_panel(
        axes[0], image_np, gt_title,
        gt_boxes=gt_boxes, gt_labels=gt_labels, class_names=class_names,
    )

    ir_title = (
        f"teacher_ir (Fast EMA) | TP={ir_match['tp']} FP={ir_match['fp']} FN={ir_match['fn']}\n"
        f"KD rows={ir_record['sel_count']} valid={_fmt_pct(ir_record['valid_fraction']).strip()} "
        f"bgFP={_fmt_pct(ir_record['bg_fp_rate']).strip()}"
    )
    _draw_panel(
        axes[1], image_np, ir_title,
        gt_boxes=gt_boxes, gt_labels=gt_labels, class_names=class_names,
        pred=ir_record["nms_pred"], match=ir_match,
    )

    fp_delta = ir_match["fp"] - slow_match["fp"]
    slow_title = (
        f"teacher_slow (Slow EMA) | TP={slow_match['tp']} FP={slow_match['fp']} FN={slow_match['fn']}\n"
        f"KD rows={slow_record['sel_count']} valid={_fmt_pct(slow_record['valid_fraction']).strip()} "
        f"bgFP={_fmt_pct(slow_record['bg_fp_rate']).strip()} | rescue=+{len(rescued_gt)}GT, {-fp_delta:+d}FP"
    )
    _draw_panel(
        axes[2], image_np, slow_title,
        gt_boxes=gt_boxes, gt_labels=gt_labels, class_names=class_names,
        pred=slow_record["nms_pred"], match=slow_match, rescued_gt_indices=rescued_gt,
    )

    if compare_record is not None:
        cmp_match = compare_record["nms_match"]
        cmp_title = (
            f"{compare_label} | TP={cmp_match['tp']} FP={cmp_match['fp']} FN={cmp_match['fn']}\n"
            f"KD rows={compare_record['sel_count']} valid={_fmt_pct(compare_record['valid_fraction']).strip()} "
            f"bgFP={_fmt_pct(compare_record['bg_fp_rate']).strip()}"
        )
        _draw_panel(
            axes[3], image_np, cmp_title,
            gt_boxes=gt_boxes, gt_labels=gt_labels, class_names=class_names,
            pred=compare_record["nms_pred"], match=cmp_match,
        )

    legend_handles = [
        patches.Patch(facecolor="#2ECC71", label="TP (correct class, IoU>=0.5)"),
        patches.Patch(facecolor="#00E5FF", label="Slow Rescue (TP by slow, missed by ir)"),
        patches.Patch(facecolor="#FF3B30", label="FP (bg / wrong class / low IoU)"),
        patches.Patch(facecolor="none", edgecolor="#FFD60A", linestyle="--", linewidth=1.6, label="Missed GT"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True)
    fig.tight_layout(rect=[0, 0.06, 1, 1.0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _select_visualization_records(
    image_records: Sequence[Mapping[str, Any]],
    *,
    num_vis: int,
    requested_stems: Sequence[str] = (),
) -> List[Tuple[str, Mapping[str, Any]]]:
    if not image_records or num_vis <= 0:
        return []
    by_stem = {rec["stem"]: rec for rec in image_records}
    chosen: List[Tuple[str, Mapping[str, Any]]] = []
    seen = set()

    if requested_stems:
        for stem in requested_stems:
            if stem in by_stem and stem not in seen:
                chosen.append(("requested", by_stem[stem]))
                seen.add(stem)
        return chosen

    rescue_quota = max(1, int(math.ceil(num_vis * 0.75)))
    ir_better_quota = max(0, num_vis - rescue_quota)

    ranked_slow = sorted(
        image_records,
        key=lambda r: (r["slow_advantage_score"], r["gt_count"]),
        reverse=True,
    )
    for rec in ranked_slow:
        if len(chosen) >= rescue_quota:
            break
        if rec["stem"] not in seen:
            tag = "slow_rescue" if rec["slow_advantage_score"] > 0 else "balanced"
            chosen.append((tag, rec))
            seen.add(rec["stem"])

    if ir_better_quota > 0:
        ranked_ir = sorted(
            image_records,
            key=lambda r: (-r["slow_advantage_score"], r["gt_count"]),
            reverse=True,
        )
        added_ir = 0
        for rec in ranked_ir:
            if added_ir >= ir_better_quota or len(chosen) >= num_vis:
                break
            if rec["stem"] not in seen:
                tag = "ir_better" if rec["slow_advantage_score"] < 0 else "balanced"
                chosen.append((tag, rec))
                seen.add(rec["stem"])
                added_ir += 1

    for rec in ranked_slow:
        if len(chosen) >= num_vis:
            break
        if rec["stem"] not in seen:
            chosen.append(("extra", rec))
            seen.add(rec["stem"])
    return chosen


def run_checkpoint_diagnostics(
    *,
    checkpoint_path: Path,
    data_root: Path,
    output_dir: Path,
    phase_name: str = "phase4",
    iou_threshold: float = 0.5,
    nms_iou: float = 0.5,
    max_images: int = 256,
    batch_size: int = 4,
    workers: int = 4,
    device_str: str = "cuda",
    num_vis: int = 12,
    image_ids: Sequence[str] = (),
    seed: int = 0,
    compare_checkpoint: Optional[Path] = None,
    compare_label: str = "E1_teacher_ir",
) -> Dict[str, Any]:
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)
    phase = PHASE_MAP[phase_name]

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if ckpt.get("ir_teacher") is None or ckpt.get("rgb_teacher") is None:
        raise ValueError(
            f"Checkpoint {checkpoint_path} must contain both 'ir_teacher' and 'rgb_teacher' weights"
        )

    weight_lag = compute_weight_lag(ckpt["ir_teacher"], ckpt["rgb_teacher"])
    ir_model, class_names = _build_model_from_checkpoint(
        ckpt, device, score_thresh=0.05, model_key="ir_teacher", checkpoint_path=str(checkpoint_path)
    )
    slow_model, _ = _build_model_from_checkpoint(
        ckpt, device, score_thresh=0.05, model_key="rgb_teacher", checkpoint_path=str(checkpoint_path)
    )

    compare_model = None
    if compare_checkpoint is not None:
        cmp_ckpt = torch.load(str(compare_checkpoint), map_location="cpu", weights_only=False)
        compare_model, _ = _build_model_from_checkpoint(
            cmp_ckpt, device, score_thresh=0.05, model_key="ir_teacher", checkpoint_path=str(compare_checkpoint)
        )

    # Matched IR-domain KD threshold (exact same rule as ir_real during training).
    base_cfg = TrainingConfig()
    ir_settings = distillation_settings(base_cfg, "ir", phase)
    resize_short_edge = int(ir_model.adapter.detector.transform.min_size[-1])

    dataset = FLIRIRDataset(str(data_root), split="validation")
    reader = IRAnnotationReader(str(data_root))
    if image_ids:
        requested_set = set(image_ids)
        indices = [i for i, p in enumerate(dataset.ir_paths) if p.stem in requested_set]
        if not indices:
            raise ValueError(f"None of the requested --image-ids were found in {data_root}")
        eval_dataset = torch.utils.data.Subset(dataset, indices)
    elif max_images > 0 and max_images < len(dataset):
        subset_indices = select_fixed_ir_subset(
            dataset.ir_paths, reader, sample_size=max_images, seed=seed
        )
        eval_dataset = torch.utils.data.Subset(dataset, subset_indices)
    else:
        eval_dataset = dataset

    def _ir_collate(batch):
        images, stems = zip(*batch)
        return tuple(images), tuple(stems)

    loader = build_loader(
        eval_dataset,
        EvalLoaderConfig(batch_size=batch_size, num_workers=workers),
        collate_fn=_ir_collate,
        device=device,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )

    ir_batches, slow_batches, cmp_batches = [], [], []
    calib = {
        name: {"hm_sum": 0.0, "sel_finite": 0, "fg_pred_iou": 0.0, "fg_true_iou": 0.0, "fg_count": 0}
        for name in ("teacher_ir", "teacher_slow", "compare_ir")
    }
    anchor_disagree = {
        "both_selected": 0, "both_ir_valid": 0, "both_slow_valid": 0,
        "both_class_disagree": 0, "both_class_disagree_slow_right": 0, "both_class_disagree_ir_right": 0,
        "both_fg": 0, "both_fg_slow_higher_iou": 0, "both_fg_ir_iou_sum": 0.0, "both_fg_slow_iou_sum": 0.0,
        "slow_only": 0, "slow_only_valid": 0, "slow_only_fg": 0, "slow_only_fg_iou_sum": 0.0,
        "ir_only": 0, "ir_only_valid": 0, "ir_only_fg": 0, "ir_only_fg_iou_sum": 0.0,
    }
    gt_rescue_overall = {"gt_total": 0, "both": 0, "slow_only": 0, "ir_only": 0, "missed_both": 0}
    gt_rescue_per_class = {
        cls_name: {"gt_total": 0, "both": 0, "slow_only": 0, "ir_only": 0, "missed_both": 0}
        for cls_name in class_names
    }
    nms_totals = {
        name: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "tp_iou_sum": 0.0}
        for name in ("teacher_ir", "teacher_slow", "compare_ir")
    }
    nms_gt_rescue = {"slow_only": 0, "ir_only": 0, "both": 0, "missed_both": 0}
    image_records: List[Dict[str, Any]] = []

    with torch.inference_mode():
        for images, stems in loader:
            gpu_images = tuple(img.to(device) for img in images)
            ir_out = ir_model.raw(gpu_images, sample_ids=stems, resize_short_edge=resize_short_edge)
            slow_out = slow_model.raw(gpu_images, sample_ids=stems, resize_short_edge=resize_short_edge)
            cmp_out = (
                compare_model.raw(gpu_images, sample_ids=stems, resize_short_edge=resize_short_edge)
                if compare_model is not None
                else None
            )

            annotations = reader.read(stems, ir_out.context.original_image_sizes, hflipped=False)
            ir_sel_cat, ir_hm_cat = _select_distillation_rows(
                torch.cat([p.class_logits for p in ir_out.predictions]).sigmoid(),
                torch.cat([p.quality_logits for p in ir_out.predictions]).sigmoid(),
                ir_settings,
            )
            slow_sel_cat, slow_hm_cat = _select_distillation_rows(
                torch.cat([p.class_logits for p in slow_out.predictions]).sigmoid(),
                torch.cat([p.quality_logits for p in slow_out.predictions]).sigmoid(),
                ir_settings,
            )
            splits = [len(p.boxes) for p in ir_out.predictions]
            ir_masks = tuple(ir_sel_cat.split(splits))
            ir_hms = tuple(ir_hm_cat.split(splits))
            slow_masks = tuple(slow_sel_cat.split(splits))
            slow_hms = tuple(slow_hm_cat.split(splits))

            ir_batches.append(
                evaluate_pseudo_labels(ir_model.adapter, ir_out, ir_masks, annotations, iou_threshold=iou_threshold)
            )
            slow_batches.append(
                evaluate_pseudo_labels(slow_model.adapter, slow_out, slow_masks, annotations, iou_threshold=iou_threshold)
            )

            ir_assigned = ir_model.adapter.assign_diagnostic_targets(ir_out, [r.target for r in annotations])
            slow_assigned = slow_model.adapter.assign_diagnostic_targets(slow_out, [r.target for r in annotations])

            cmp_masks = cmp_hms = cmp_assigned = None
            if cmp_out is not None:
                cmp_sel_cat, cmp_hm_cat = _select_distillation_rows(
                    torch.cat([p.class_logits for p in cmp_out.predictions]).sigmoid(),
                    torch.cat([p.quality_logits for p in cmp_out.predictions]).sigmoid(),
                    ir_settings,
                )
                cmp_masks = tuple(cmp_sel_cat.split(splits))
                cmp_hms = tuple(cmp_hm_cat.split(splits))
                cmp_batches.append(
                    evaluate_pseudo_labels(
                        compare_model.adapter, cmp_out, cmp_masks, annotations, iou_threshold=iou_threshold
                    )
                )
                cmp_assigned = compare_model.adapter.assign_diagnostic_targets(
                    cmp_out, [r.target for r in annotations]
                )

            for i, stem in enumerate(stems):
                ann = annotations[i]
                if ann.target is None:
                    continue
                ir_det = _compute_image_anchor_details(
                    ir_out.predictions[i], ir_masks[i], ir_hms[i], ir_assigned[i], iou_threshold
                )
                slow_det = _compute_image_anchor_details(
                    slow_out.predictions[i], slow_masks[i], slow_hms[i], slow_assigned[i], iou_threshold
                )
                for key_name, det in (("teacher_ir", ir_det), ("teacher_slow", slow_det)):
                    calib[key_name]["hm_sum"] += det["sel_hm_sum"]
                    calib[key_name]["sel_finite"] += det["sel_finite_count"]
                    calib[key_name]["fg_pred_iou"] += det["fg_pred_iou_sum"]
                    calib[key_name]["fg_true_iou"] += det["fg_true_iou_sum"]
                    calib[key_name]["fg_count"] += det["sel_fg_count"]

                # Anchor-level disagreement
                both = ir_det["selected"] & slow_det["selected"]
                slow_only = slow_det["selected"] & (~ir_det["selected"])
                ir_only = ir_det["selected"] & (~slow_det["selected"])

                anchor_disagree["both_selected"] += int(both.sum().item())
                anchor_disagree["both_ir_valid"] += int((both & ir_det["is_valid"]).sum().item())
                anchor_disagree["both_slow_valid"] += int((both & slow_det["is_valid"]).sum().item())

                cls_dis = both & (ir_det["pred_labels"] != slow_det["pred_labels"]) & ir_det["is_fg"]
                anchor_disagree["both_class_disagree"] += int(cls_dis.sum().item())
                anchor_disagree["both_class_disagree_slow_right"] += int(
                    (cls_dis & slow_det["is_correct_cls"]).sum().item()
                )
                anchor_disagree["both_class_disagree_ir_right"] += int(
                    (cls_dis & ir_det["is_correct_cls"]).sum().item()
                )

                both_fg = both & ir_det["is_fg"] & slow_det["is_fg"]
                if bool(both_fg.any().item()):
                    anchor_disagree["both_fg"] += int(both_fg.sum().item())
                    anchor_disagree["both_fg_slow_higher_iou"] += int(
                        (slow_det["true_iou"][both_fg] > ir_det["true_iou"][both_fg]).sum().item()
                    )
                    anchor_disagree["both_fg_ir_iou_sum"] += float(ir_det["true_iou"][both_fg].sum().item())
                    anchor_disagree["both_fg_slow_iou_sum"] += float(slow_det["true_iou"][both_fg].sum().item())

                anchor_disagree["slow_only"] += int(slow_only.sum().item())
                anchor_disagree["slow_only_valid"] += int((slow_only & slow_det["is_valid"]).sum().item())
                so_fg = slow_only & slow_det["is_fg"]
                anchor_disagree["slow_only_fg"] += int(so_fg.sum().item())
                if bool(so_fg.any().item()):
                    anchor_disagree["slow_only_fg_iou_sum"] += float(slow_det["true_iou"][so_fg].sum().item())

                anchor_disagree["ir_only"] += int(ir_only.sum().item())
                anchor_disagree["ir_only_valid"] += int((ir_only & ir_det["is_valid"]).sum().item())
                io_fg = ir_only & ir_det["is_fg"]
                anchor_disagree["ir_only_fg"] += int(io_fg.sum().item())
                if bool(io_fg.any().item()):
                    anchor_disagree["ir_only_fg_iou_sum"] += float(ir_det["true_iou"][io_fg].sum().item())

                # GT-object-level KD coverage rescue
                gt_labels = ann.target["labels"].cpu()
                gt_boxes = ann.target["boxes"].cpu()
                ir_cov = ir_det["covered_gt_mask"]
                slow_cov = slow_det["covered_gt_mask"]
                for gt_i in range(len(gt_labels)):
                    cls_name = class_names[int(gt_labels[gt_i].item())]
                    c_ir = bool(ir_cov[gt_i].item())
                    c_slow = bool(slow_cov[gt_i].item())
                    for bucket in (gt_rescue_overall, gt_rescue_per_class[cls_name]):
                        bucket["gt_total"] += 1
                        if c_ir and c_slow:
                            bucket["both"] += 1
                        elif c_slow and not c_ir:
                            bucket["slow_only"] += 1
                        elif c_ir and not c_slow:
                            bucket["ir_only"] += 1
                        else:
                            bucket["missed_both"] += 1

                # NMS-collapsed KD pseudo-label boxes for crisp evaluation & visualization
                t_size = ir_out.context.transformed_image_sizes[i]
                o_size = ir_out.context.original_image_sizes[i]
                ir_nms = collapse_kd_pseudo_boxes(
                    ir_out.predictions[i], ir_masks[i], ir_hms[i], t_size, o_size, nms_iou=nms_iou
                )
                slow_nms = collapse_kd_pseudo_boxes(
                    slow_out.predictions[i], slow_masks[i], slow_hms[i], t_size, o_size, nms_iou=nms_iou
                )
                ir_match = match_nms_boxes_to_gt(ir_nms, gt_boxes, gt_labels, iou_threshold=iou_threshold)
                slow_match = match_nms_boxes_to_gt(slow_nms, gt_boxes, gt_labels, iou_threshold=iou_threshold)

                for key_name, m in (("teacher_ir", ir_match), ("teacher_slow", slow_match)):
                    nms_totals[key_name]["tp"] += m["tp"]
                    nms_totals[key_name]["fp"] += m["fp"]
                    nms_totals[key_name]["fn"] += m["fn"]
                    nms_totals[key_name]["gt"] += m["gt_count"]
                    if m["mean_tp_iou"] is not None:
                        nms_totals[key_name]["tp_iou_sum"] += m["mean_tp_iou"] * m["tp"]

                nms_slow_rescued = 0
                nms_ir_only_img = 0
                for gt_i in range(len(gt_labels)):
                    m_ir = ir_match["gt_matched"][gt_i]
                    m_slow = slow_match["gt_matched"][gt_i]
                    if m_ir and m_slow:
                        nms_gt_rescue["both"] += 1
                    elif m_slow and not m_ir:
                        nms_gt_rescue["slow_only"] += 1
                        nms_slow_rescued += 1
                    elif m_ir and not m_slow:
                        nms_gt_rescue["ir_only"] += 1
                        nms_ir_only_img += 1
                    else:
                        nms_gt_rescue["missed_both"] += 1

                cmp_img_rec = None
                if cmp_out is not None and cmp_masks is not None and cmp_hms is not None and cmp_assigned is not None:
                    cmp_det = _compute_image_anchor_details(
                        cmp_out.predictions[i], cmp_masks[i], cmp_hms[i], cmp_assigned[i], iou_threshold
                    )
                    calib["compare_ir"]["hm_sum"] += cmp_det["sel_hm_sum"]
                    calib["compare_ir"]["sel_finite"] += cmp_det["sel_finite_count"]
                    calib["compare_ir"]["fg_pred_iou"] += cmp_det["fg_pred_iou_sum"]
                    calib["compare_ir"]["fg_true_iou"] += cmp_det["fg_true_iou_sum"]
                    calib["compare_ir"]["fg_count"] += cmp_det["sel_fg_count"]
                    cmp_nms = collapse_kd_pseudo_boxes(
                        cmp_out.predictions[i], cmp_masks[i], cmp_hms[i], t_size, o_size, nms_iou=nms_iou
                    )
                    cmp_match = match_nms_boxes_to_gt(cmp_nms, gt_boxes, gt_labels, iou_threshold=iou_threshold)
                    nms_totals["compare_ir"]["tp"] += cmp_match["tp"]
                    nms_totals["compare_ir"]["fp"] += cmp_match["fp"]
                    nms_totals["compare_ir"]["fn"] += cmp_match["fn"]
                    nms_totals["compare_ir"]["gt"] += cmp_match["gt_count"]
                    if cmp_match["mean_tp_iou"] is not None:
                        nms_totals["compare_ir"]["tp_iou_sum"] += cmp_match["mean_tp_iou"] * cmp_match["tp"]
                    cmp_img_rec = {
                        "sel_count": cmp_det["sel_count"],
                        "valid_fraction": _safe_ratio(cmp_det["sel_valid_count"], cmp_det["sel_count"]),
                        "bg_fp_rate": _safe_ratio(cmp_det["sel_count"] - cmp_det["sel_fg_count"], cmp_det["sel_count"]),
                        "nms_pred": cmp_nms,
                        "nms_match": cmp_match,
                    }

                ir_valid_frac = _safe_ratio(ir_det["sel_valid_count"], ir_det["sel_count"]) or 0.0
                slow_valid_frac = _safe_ratio(slow_det["sel_valid_count"], slow_det["sel_count"]) or 0.0
                fp_avoided = ir_match["fp"] - slow_match["fp"]
                slow_adv = 3.0 * (nms_slow_rescued - nms_ir_only_img) + 1.5 * fp_avoided + 2.0 * (
                    slow_valid_frac - ir_valid_frac
                )

                image_records.append({
                    "stem": stem,
                    "image_path": data_root / "JPEGImages" / f"{stem}.jpeg",
                    "gt_boxes": gt_boxes,
                    "gt_labels": gt_labels,
                    "gt_count": len(gt_labels),
                    "nms_slow_rescued": nms_slow_rescued,
                    "nms_ir_only": nms_ir_only_img,
                    "fp_avoided_by_slow": fp_avoided,
                    "slow_advantage_score": float(slow_adv),
                    "ir": {
                        "sel_count": ir_det["sel_count"],
                        "valid_fraction": _safe_ratio(ir_det["sel_valid_count"], ir_det["sel_count"]),
                        "bg_fp_rate": _safe_ratio(ir_det["sel_count"] - ir_det["sel_fg_count"], ir_det["sel_count"]),
                        "nms_pred": ir_nms,
                        "nms_match": ir_match,
                    },
                    "slow": {
                        "sel_count": slow_det["sel_count"],
                        "valid_fraction": _safe_ratio(slow_det["sel_valid_count"], slow_det["sel_count"]),
                        "bg_fp_rate": _safe_ratio(slow_det["sel_count"] - slow_det["sel_fg_count"], slow_det["sel_count"]),
                        "nms_pred": slow_nms,
                        "nms_match": slow_match,
                    },
                    "compare": cmp_img_rec,
                })

    def _finalize_teacher_metrics(batches, cal_key: str) -> Dict[str, Any]:
        agg = aggregate_pseudo_label_metrics(batches)
        agg["bg_fp_rate"] = _bg_fp_rate(agg)
        c = calib[cal_key]
        mean_pred_iou = _safe_ratio(c["fg_pred_iou"], c["fg_count"])
        mean_true_iou = _safe_ratio(c["fg_true_iou"], c["fg_count"])
        agg["mean_selected_hm"] = _safe_ratio(c["hm_sum"], c["sel_finite"])
        agg["mean_pred_iou_fg"] = mean_pred_iou
        agg["mean_true_iou_fg"] = mean_true_iou
        agg["overconfidence_bias_fg"] = (
            None
            if mean_pred_iou is None or mean_true_iou is None
            else float(mean_pred_iou - mean_true_iou)
        )
        nt = nms_totals[cal_key]
        agg["nms_tp"] = nt["tp"]
        agg["nms_fp"] = nt["fp"]
        agg["nms_fn"] = nt["fn"]
        agg["nms_precision"] = _safe_ratio(nt["tp"], nt["tp"] + nt["fp"])
        agg["nms_recall"] = _safe_ratio(nt["tp"], nt["gt"])
        agg["nms_mean_tp_iou"] = _safe_ratio(nt["tp_iou_sum"], nt["tp"])
        return agg

    matched_audit: Dict[str, Any] = {
        "teacher_ir": _finalize_teacher_metrics(ir_batches, "teacher_ir"),
        "teacher_slow": _finalize_teacher_metrics(slow_batches, "teacher_slow"),
    }
    if cmp_batches:
        matched_audit[compare_label] = _finalize_teacher_metrics(cmp_batches, "compare_ir")

    anchor_disagree_summary = {
        **anchor_disagree,
        "both_ir_valid_rate": _safe_ratio(anchor_disagree["both_ir_valid"], anchor_disagree["both_selected"]),
        "both_slow_valid_rate": _safe_ratio(anchor_disagree["both_slow_valid"], anchor_disagree["both_selected"]),
        "both_fg_slow_higher_iou_rate": _safe_ratio(
            anchor_disagree["both_fg_slow_higher_iou"], anchor_disagree["both_fg"]
        ),
        "both_fg_mean_iou_ir": _safe_ratio(anchor_disagree["both_fg_ir_iou_sum"], anchor_disagree["both_fg"]),
        "both_fg_mean_iou_slow": _safe_ratio(anchor_disagree["both_fg_slow_iou_sum"], anchor_disagree["both_fg"]),
        "slow_only_valid_rate": _safe_ratio(anchor_disagree["slow_only_valid"], anchor_disagree["slow_only"]),
        "slow_only_bg_fp_rate": _safe_ratio(
            anchor_disagree["slow_only"] - anchor_disagree["slow_only_fg"], anchor_disagree["slow_only"]
        ),
        "ir_only_valid_rate": _safe_ratio(anchor_disagree["ir_only_valid"], anchor_disagree["ir_only"]),
        "ir_only_bg_fp_rate": _safe_ratio(
            anchor_disagree["ir_only"] - anchor_disagree["ir_only_fg"], anchor_disagree["ir_only"]
        ),
    }

    gt_rescue_overall["net_slow_rescue"] = gt_rescue_overall["slow_only"] - gt_rescue_overall["ir_only"]
    for stats in gt_rescue_per_class.values():
        stats["net_slow_rescue"] = stats["slow_only"] - stats["ir_only"]

    # Visualizations on real FLIR IR images
    vis_dir = output_dir / "vis"
    selected_vis = _select_visualization_records(
        image_records, num_vis=num_vis, requested_stems=image_ids
    )
    vis_index_rows: List[Dict[str, Any]] = []
    for rank, (tag, rec) in enumerate(selected_vis, start=1):
        out_png = vis_dir / f"{rank:02d}_{tag}_{rec['stem']}.png"
        render_comparison_figure(
            rec["image_path"],
            rec["stem"],
            rec["gt_boxes"],
            rec["gt_labels"],
            class_names,
            rec["ir"],
            rec["slow"],
            out_png,
            compare_record=rec["compare"],
            compare_label=compare_label,
        )
        vis_index_rows.append({
            "rank": rank,
            "tag": tag,
            "stem": rec["stem"],
            "png": out_png.name,
            "gt_count": rec["gt_count"],
            "ir_tp": rec["ir"]["nms_match"]["tp"],
            "ir_fp": rec["ir"]["nms_match"]["fp"],
            "slow_tp": rec["slow"]["nms_match"]["tp"],
            "slow_fp": rec["slow"]["nms_match"]["fp"],
            "nms_slow_rescued": rec["nms_slow_rescued"],
            "nms_ir_only": rec["nms_ir_only"],
            "fp_avoided_by_slow": rec["fp_avoided_by_slow"],
            "ir_valid_fraction": rec["ir"]["valid_fraction"],
            "slow_valid_fraction": rec["slow"]["valid_fraction"],
            "slow_advantage_score": round(rec["slow_advantage_score"], 4),
        })

    if vis_index_rows:
        vis_dir.mkdir(parents=True, exist_ok=True)
        with (vis_dir / "index_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(vis_index_rows[0].keys()))
            writer.writeheader()
            writer.writerows(vis_index_rows)

    report = {
        "checkpoint": str(checkpoint_path),
        "global_step": ckpt.get("global_step"),
        "ema_updates": ckpt.get("ema_updates"),
        "compare_checkpoint": None if compare_checkpoint is None else str(compare_checkpoint),
        "phase": phase_name,
        "ir_kd_settings": {
            "top_ratio": ir_settings.top_ratio,
            "min_hm": ir_settings.min_hm,
            "class_balance_min_share": ir_settings.class_balance_min_share,
            "class_min_hm_scales": list(ir_settings.class_min_hm_scales or ()),
        },
        "images_evaluated": len(image_records),
        "iou_threshold": iou_threshold,
        "nms_iou": nms_iou,
        "weight_lag": weight_lag,
        "matched_ir_kd_audit": matched_audit,
        "anchor_disagreement": anchor_disagree_summary,
        "gt_rescue_kd_mask": {
            "overall": gt_rescue_overall,
            "per_class": gt_rescue_per_class,
        },
        "gt_rescue_nms": {
            **nms_gt_rescue,
            "net_slow_rescue": nms_gt_rescue["slow_only"] - nms_gt_rescue["ir_only"],
        },
        "visualizations": vis_index_rows,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "checkpoint_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    summary_text = format_checkpoint_report(report)
    (output_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    return report


def format_checkpoint_report(report: Mapping[str, Any]) -> str:
    lines = [
        "=== Matched-Threshold ir_real Slow-Teacher Diagnostic Report ===",
        f"Checkpoint: {report['checkpoint']} (step={report.get('global_step')}, ema_updates={report.get('ema_updates')})",
        f"Images: {report['images_evaluated']} | Phase: {report['phase']} | "
        f"KD threshold: top_ratio={report['ir_kd_settings']['top_ratio']}, min_hm={report['ir_kd_settings']['min_hm']}",
        "",
        "1) Weight Lag (teacher_slow vs teacher_ir):",
        f"   {'Group':<14} {'CosineSim':<12} {'RelL2':<10} {'L2Dist':<10} {'MeanAbsDiff':<12}",
    ]
    for group in ("overall", "backbone", "fpn", "head_cls", "head_reg", "head_quality"):
        g = report["weight_lag"].get(group)
        if g:
            lines.append(
                f"   {group:<14} {g['cosine_similarity']:<12.6f} {g['relative_l2']:<10.5f} "
                f"{g['l2_distance']:<10.4f} {g['mean_abs_diff']:<12.6f}"
            )

    lines.extend([
        "",
        "2) Matched-Threshold ir_real Pseudo-Label Quality:",
        f"   {'Teacher':<16} {'Valid%':<9} {'BgFP%':<9} {'ClsAcc%':<9} {'BoxIoU':<8} "
        f"{'QualMAE':<8} {'OverConf':<9} {'GTCov%':<9} {'NMS Prec/Rec (TP/FP)'}",
    ])
    for name, m in report["matched_ir_kd_audit"].items():
        overconf = (
            f"{m['overconfidence_bias_fg']:+.4f}"
            if m.get("overconfidence_bias_fg") is not None
            else "N/A"
        )
        nms_str = (
            f"{_fmt_pct(m.get('nms_precision')).strip()}/{_fmt_pct(m.get('nms_recall')).strip()} "
            f"({m.get('nms_tp', 0)}/{m.get('nms_fp', 0)})"
        )
        lines.append(
            f"   {name:<16} {_fmt_pct(m.get('valid_fraction')):<9} {_fmt_pct(m.get('bg_fp_rate')):<9} "
            f"{_fmt_pct(m.get('foreground_class_accuracy')):<9} {_fmt_num(m.get('foreground_box_iou_mean')):<8} "
            f"{_fmt_num(m.get('quality_mae_foreground')):<8} {overconf:<9} "
            f"{_fmt_pct(m.get('gt_coverage')):<9} {nms_str}"
        )

    ad = report["anchor_disagreement"]
    lines.extend([
        "",
        "3) Anchor-Level Disagreement (teacher_slow vs teacher_ir):",
        f"   - Selected ONLY by teacher_slow: {ad['slow_only']} rows | "
        f"valid={_fmt_pct(ad['slow_only_valid_rate']).strip()} | bgFP={_fmt_pct(ad['slow_only_bg_fp_rate']).strip()}",
        f"   - Selected ONLY by teacher_ir  : {ad['ir_only']} rows | "
        f"valid={_fmt_pct(ad['ir_only_valid_rate']).strip()} | bgFP={_fmt_pct(ad['ir_only_bg_fp_rate']).strip()}",
        f"   - Selected by BOTH ({ad['both_selected']} rows): "
        f"slow_valid={_fmt_pct(ad['both_slow_valid_rate']).strip()} vs ir_valid={_fmt_pct(ad['both_ir_valid_rate']).strip()} | "
        f"slow_higher_IoU={_fmt_pct(ad['both_fg_slow_higher_iou_rate']).strip()} "
        f"(IoU {_fmt_num(ad['both_fg_slow_iou_sum']/ad['both_fg'] if ad['both_fg'] else None)} vs "
        f"{_fmt_num(ad['both_fg_ir_iou_sum']/ad['both_fg'] if ad['both_fg'] else None)})",
        f"   - Class disagreement on foreground ({ad['both_class_disagree']} rows): "
        f"slow_right={ad['both_class_disagree_slow_right']} vs ir_right={ad['both_class_disagree_ir_right']}",
        "",
        "4) GT-Object Rescue (KD Mask & NMS Boxes):",
    ])
    gto = report["gt_rescue_kd_mask"]["overall"]
    lines.append(
        f"   - KD Mask Overall ({gto['gt_total']} GT): both={gto['both']} | "
        f"slow_rescued={gto['slow_only']} | ir_only={gto['ir_only']} | "
        f"net_slow={gto['net_slow_rescue']:+d} | missed_both={gto['missed_both']}"
    )
    for cls_name, st in report["gt_rescue_kd_mask"]["per_class"].items():
        lines.append(
            f"     * {cls_name:<8} ({st['gt_total']:4d} GT): both={st['both']:4d} | "
            f"slow_rescued={st['slow_only']:3d} | ir_only={st['ir_only']:3d} | net_slow={st['net_slow_rescue']:+d}"
        )
    gnms = report["gt_rescue_nms"]
    lines.append(
        f"   - NMS Boxes Overall: both={gnms['both']} | slow_rescued={gnms['slow_only']} | "
        f"ir_only={gnms['ir_only']} | net_slow={gnms['net_slow_rescue']:+d} | missed_both={gnms['missed_both']}"
    )
    lines.append(f"   - Visualizations saved: {len(report['visualizations'])} PNGs")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_run_spec(raw: str) -> Tuple[str, Path]:
    if "=" in raw:
        label, path_str = raw.split("=", 1)
        return label.strip(), Path(path_str.strip())
    path = Path(raw.strip())
    return path.name, path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline confirmation-bias & pseudo-label diagnostics for teacher_slow vs teacher_ir."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_curves = subparsers.add_parser(
        "curves",
        help="Read pseudo_label_eval.jsonl (+ train logs) from E0/E1 and plot confirmation-bias curves.",
    )
    p_curves.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec as LABEL=OUTPUT_DIR (repeatable, e.g. --run E0=outputs/exp_E0 --run E1=outputs/exp_E1)",
    )
    p_curves.add_argument("--output-dir", required=True)
    p_curves.add_argument(
        "--teachers",
        nargs="+",
        choices=("ir", "rgb"),
        default=("ir", "rgb"),
        help="Which teachers from pseudo_label_eval.jsonl to include (ir=teacher_ir, rgb=teacher_slow)",
    )

    p_ckpt = subparsers.add_parser(
        "checkpoint",
        help="Matched-threshold ir_real audit, weight lag, disagreement rescue, and bounding-box visualizations.",
    )
    p_ckpt.add_argument("--checkpoint", required=True, help="Checkpoint .pth with ir_teacher and rgb_teacher")
    p_ckpt.add_argument("--data-root", "--data_root", dest="data_root", required=True)
    p_ckpt.add_argument("--output-dir", required=True)
    p_ckpt.add_argument("--compare-checkpoint", default=None, help="Optional 2nd checkpoint (e.g. E1 final_model.pth)")
    p_ckpt.add_argument("--compare-label", default="E1_teacher_ir")
    p_ckpt.add_argument("--phase", choices=tuple(PHASE_MAP.keys()), default="phase4")
    p_ckpt.add_argument("--iou-threshold", type=float, default=0.5)
    p_ckpt.add_argument("--nms-iou", type=float, default=0.5)
    p_ckpt.add_argument("--max-images", type=int, default=256, help="0 evaluates all 1013 IR val images")
    p_ckpt.add_argument("--batch-size", type=int, default=4)
    p_ckpt.add_argument("--workers", type=int, default=4)
    p_ckpt.add_argument("--device", default="cuda")
    p_ckpt.add_argument("--num-vis", type=int, default=12)
    p_ckpt.add_argument("--image-ids", nargs="*", default=())
    p_ckpt.add_argument("--seed", type=int, default=0)

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "curves":
        run_specs = [_parse_run_spec(item) for item in args.run]
        summary = summarize_curve_runs(run_specs, teachers=args.teachers)
        table = format_curves_table(summary, teachers=args.teachers)
        print(table)
        (out_dir / "summary_curves.txt").write_text(table + "\n", encoding="utf-8")
        with (out_dir / "summary_curves.json").open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
        plot_path = plot_confirmation_bias_curves(
            summary, out_dir / "confirmation_bias_curves.png", teachers=args.teachers
        )
        print(f"\nSaved curve plot -> {plot_path}")
        return

    if args.command == "checkpoint":
        report = run_checkpoint_diagnostics(
            checkpoint_path=Path(args.checkpoint),
            data_root=Path(args.data_root),
            output_dir=out_dir,
            phase_name=args.phase,
            iou_threshold=args.iou_threshold,
            nms_iou=args.nms_iou,
            max_images=args.max_images,
            batch_size=args.batch_size,
            workers=args.workers,
            device_str=args.device,
            num_vis=args.num_vis,
            image_ids=args.image_ids,
            seed=args.seed,
            compare_checkpoint=(
                Path(args.compare_checkpoint) if args.compare_checkpoint else None
            ),
            compare_label=args.compare_label,
        )
        print(format_checkpoint_report(report))
        print(f"\nSaved JSON report -> {out_dir / 'checkpoint_report.json'}")
        print(f"Saved visualizations -> {out_dir / 'vis'}")


if __name__ == "__main__":
    main()
