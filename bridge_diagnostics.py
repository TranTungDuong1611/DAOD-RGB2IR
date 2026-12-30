"""All-in-One 4-Step Proof & Anti-Shock Diagnostic Suite for Intermediate Domains.

Evaluates the 4-domain bridge trajectory:
    RGB  ->  RandomMono-SRD (MID)  ->  F-LSeSim IR_GAN  ->  Real IR

Steps executed cleanly in one run:
  Step 1: Train canonical Stage-1 RGB-only FCOS (1500 iters, StrongAug, COCO pretrained),
          save shared checkpoint `stage1_rgb_1500.pth`, run COCO + TP/FP/FN audit across
          all 4 domains, and save 30+ high-res 4-column detection & clean/zoom visuals.
  Step 2: Model-free image, spectral, and geometric similarity analysis across all 4 domains
          (4x4 matrices: 1D Radial PSD L1, Intensity EMD full+ROI, ResNet-50 Fréchet Distance,
          plus GT-box Phase Correlation, Edge IoU/Cosine, and SSIM complementarity).
  Step 3: FCOS FPN (P3-P5 ROIAlign 3x3) feature-space analysis comparing BEFORE (@1500) vs
          AFTER (best_ir_teacher): Paired Cosine Similarity, Linear CKA, Multi-Kernel MMD^2,
          Proxy A-Distance (PAD), plus side-by-side t-SNE & UMAP/PCA plots.
  Step 4: Instantaneous transition shock audit at step 1500 -> 1501 (using `stage1_rgb_1500`
          without mutating weights): Pseudo-Label Shock (Precision/Recall/F1 under exact HM
          selector + decoded boxes) and Gradient Shock (grad_norm + cosine alignment vs RGB
          reference across backbone, FPN, and head).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision
from torchvision.ops import box_iou, roi_align

from config import (
    DataConfig,
    DataLoaderConfig,
    EvalLoaderConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    Phase,
    RandomMonoSRDConfig,
    TrainLoaderConfig,
    TrainingConfig,
)
from data import FLIR_CLASSES, NUM_CLASSES
from data.augmentations import default_ir_transform, default_rgb_transform
from data.dataloaders import _disjoint_train_stems
from data.datasets import FLIRIRDataset, _resolve_split_file
from data.preprocessing import objects_to_tensors, parse_voc_xml
from evaluate_coco import _build_model_from_checkpoint, build_coco_inputs, summarize_coco_eval
from loss.detection_criterion import (
    DetectionLossCriterion,
    _assign_rois_to_levels,
    _select_distillation_rows,
)
from models import fcos_models
from randommono_srd import (
    RandomMonoSRD,
    TargetIRSpectralStats,
    compute_radial_log_amp,
    detect_letterbox_masks,
    fit_target_ir_spectral_stats_from_paths,
)
from training import checkpointing
from training.bootstrap import build_training
from training.gan_bridge import load_gan_translator
from training.loss_flow import LossFlow
from training.step_policy import distillation_settings
from utils.helper import ir_stem_to_rgb_filename, read_split_file

logger = logging.getLogger(__name__)

DOMAINS: Tuple[str, ...] = ("rgb", "srd", "ir_gan", "ir_real")
DOMAIN_LABELS: Dict[str, str] = {
    "rgb": "RGB (Source)",
    "srd": "RandomMono-SRD (MID)",
    "ir_gan": "F-LSeSim IR_GAN",
    "ir_real": "Real IR (Target)",
}
DOMAIN_COLORS: Dict[str, str] = {
    "rgb": "#1f77b4",
    "srd": "#ff7f0e",
    "ir_gan": "#9467bd",
    "ir_real": "#d62728",
}
CLASS_COLORS: Dict[int, str] = {
    0: "#e41a1c",  # person
    1: "#377eb8",  # car
    2: "#4daf4a",  # bicycle
}
SMALL_AREA_THRESH = 32.0 * 32.0
MEDIUM_AREA_THRESH = 96.0 * 96.0


# ---------------------------------------------------------------------------
# Paired 4-Domain FLIR Validation Dataset & Deterministic Domain Synthesis
# ---------------------------------------------------------------------------

class PairedFLIRValDataset(Dataset):
    """Spatially aligned (RGB, Real IR, GT) validation scenes ordered by stem."""

    def __init__(
        self,
        root: str | Path,
        split: str = "validation",
        *,
        max_images: Optional[int] = None,
        min_area: float = 0.0,
    ) -> None:
        self.root = Path(root)
        self.rgb_transform = default_rgb_transform()
        self.ir_transform = default_ir_transform()
        self.min_area = float(min_area)

        split_file = _resolve_split_file(self.root, split)
        all_stems = read_split_file(split_file)
        stems = [
            s
            for s in all_stems
            if (self.root / "JPEGImages" / ir_stem_to_rgb_filename(s)).is_file()
            and (self.root / "JPEGImages" / f"{s}.jpeg").is_file()
            and (self.root / "Annotations" / f"{s}.xml").is_file()
        ]
        if max_images is not None and max_images > 0:
            stems = stems[: int(max_images)]
        self.stems = stems

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        stem = self.stems[idx]
        rgb_path = self.root / "JPEGImages" / ir_stem_to_rgb_filename(stem)
        ir_path = self.root / "JPEGImages" / f"{stem}.jpeg"
        ann_path = self.root / "Annotations" / f"{stem}.xml"

        with Image.open(rgb_path) as rgb_im:
            rgb_t = self.rgb_transform(rgb_im.convert("RGB"))
        with Image.open(ir_path) as ir_im:
            ir_t = self.ir_transform(ir_im)

        objects = parse_voc_xml(ann_path)
        boxes, labels = objects_to_tensors(objects, self.min_area)
        return {
            "index": idx,
            "stem": stem,
            "rgb": rgb_t,
            "ir_real": ir_t,
            "target": {"boxes": boxes, "labels": labels, "stem": stem},
        }


def paired_val_collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "indices": [item["index"] for item in batch],
        "stems": [item["stem"] for item in batch],
        "rgb": torch.stack([item["rgb"] for item in batch], dim=0),
        "ir_real": torch.stack([item["ir_real"] for item in batch], dim=0),
        "targets": [item["target"] for item in batch],
    }


class FourDomainSynthesizer:
    """Deterministically materialize {rgb, srd, ir_gan, ir_real} for aligned batches."""

    def __init__(
        self,
        srd_bridge: RandomMonoSRD,
        gan_translator: nn.Module,
        *,
        device: torch.device,
        base_seed: int = 2026,
    ) -> None:
        self.srd_bridge = srd_bridge
        self.gan_translator = gan_translator
        self.device = device
        self.base_seed = int(base_seed)

    @torch.no_grad()
    def render_batch(
        self,
        rgb_bchw: torch.Tensor,
        ir_bchw: torch.Tensor,
        indices: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        rgb = rgb_bchw.to(self.device, non_blocking=True).float().clamp(0.0, 1.0)
        ir_real = ir_bchw.to(self.device, non_blocking=True).float().clamp(0.0, 1.0)

        # Per-image deterministic SRD rendering so Step 1, 2, 3, and 4 all see the
        # exact same SRD realization for every validation scene regardless of batch size.
        srd_items = []
        devices = [self.device] if self.device.type == "cuda" else []
        for pos, scene_idx in enumerate(indices):
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.base_seed + int(scene_idx) * 9973)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(self.base_seed + int(scene_idx) * 9973)
                (srd_one,) = self.srd_bridge.make_views(rgb[pos : pos + 1], (0.0,))
                srd_items.append(srd_one)
        srd = torch.cat(srd_items, dim=0).clamp(0.0, 1.0)

        ir_gan = self.gan_translator(rgb).clamp(0.0, 1.0)
        return {
            "rgb": rgb,
            "srd": srd,
            "ir_gan": ir_gan,
            "ir_real": ir_real,
        }


def fit_disjoint_srd_bridge(
    data_root: str | Path,
    *,
    srd_cfg: Optional[RandomMonoSRDConfig] = None,
    device: torch.device | str = "cpu",
) -> Tuple[RandomMonoSRD, TargetIRSpectralStats]:
    """Fit RandomMono-SRD stats strictly on disjoint unlabeled ir_train (zero val leakage)."""
    cfg = srd_cfg or RandomMonoSRDConfig()
    _, target_stems = _disjoint_train_stems(data_root)
    ir_train = FLIRIRDataset(str(data_root), split="train", stems=target_stems)
    stats = fit_target_ir_spectral_stats_from_paths(
        ir_train.ir_paths,
        num_bins=cfg.rpsd_num_bins,
        max_samples=cfg.stats_max_samples,
        seed=cfg.stats_seed,
        device=device,
    )
    return RandomMonoSRD(cfg, stats=stats), stats


# ---------------------------------------------------------------------------
# Step 1A: Canonical Stage-1 RGB Training (@1500) + Shared Checkpoint Export
# ---------------------------------------------------------------------------

def train_canonical_stage1_rgb(
    *,
    data_root: str,
    gan_weights: str,
    output_dir: str | Path,
    stage1_iters: int = 1500,
    total_iters: int = 12000,
    batch_size: int = 4,
    eval_batch_size: int = 4,
    workers: int = 0,
    device: str = "cuda",
    eval_every: int = 500,
    log_interval: int = 50,
    seed: int = 42,
    weights: Optional[str] = "DEFAULT",
    pretrained_backbone: bool = False,
    min_sizes: Optional[Tuple[int, ...]] = None,
    max_size: Optional[int] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Train exact canonical Stage-1 RGB warmup (StrongAug, COCO pretrained) and save checkpoint."""
    from notebook_support import seed_everything

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / f"stage1_rgb_{stage1_iters}.pth"

    seed_everything(seed)
    model_kwargs: Dict[str, Any] = {
        "num_classes": NUM_CLASSES,
        "class_names": tuple(FLIR_CLASSES),
        "weights": weights,
        "pretrained_backbone": bool(pretrained_backbone),
    }
    if min_sizes is not None:
        model_kwargs["min_sizes"] = tuple(int(v) for v in min_sizes)
    if max_size is not None:
        model_kwargs["max_size"] = int(max_size)
    config = TrainingConfig(
        model=FCOSModelConfig(**model_kwargs),
        data=DataConfig(root=str(data_root)),
        gan_bridge=GANBridgeConfig(checkpoint=str(gan_weights)),
        loader=DataLoaderConfig(
            train=TrainLoaderConfig(batch_size=int(batch_size), num_workers=int(workers)),
            eval=EvalLoaderConfig(batch_size=int(eval_batch_size), num_workers=int(workers)),
        ),
        total_iters=int(total_iters),
        output_dir=str(out),
        device=str(device),
        workflow="gan_bridge",
        teacher_mode="two_teacher",
        intermediate_domain="randommono_srd",
        log_interval=int(log_interval),
        eval_period=int(eval_every),
        checkpoint_period=int(total_iters) + 1,
    )
    warmup_end = config.bridge_schedule.phase_ends(config.total_iters)[0]
    if stage1_iters > warmup_end:
        raise ValueError(
            f"stage1_iters ({stage1_iters}) exceeds Stage-1 warmup_end ({warmup_end})"
        )

    trainer = build_training(config, logger=logger)
    history: List[Dict[str, Any]] = []
    for _ in range(int(stage1_iters)):
        logs = trainer.train_one_iteration()
        if trainer.global_step % config.log_interval == 0 or trainer.global_step == stage1_iters:
            logger.info(
                "[Stage1 %04d/%04d] loss=%.4f lr=%.6f ema_rgb=%d",
                trainer.global_step,
                stage1_iters,
                float(logs.get("total_loss", 0.0)),
                float(logs.get("lr", 0.0)),
                int(trainer.ema_updates.get("rgb", 0)),
            )
        if trainer.global_step % config.eval_period == 0 or trainer.global_step == stage1_iters:
            eval_res = trainer.evaluate(
                current_phase=Phase.PHASE1_RGB_WARMUP,
                trigger_reason="manual",
            )
            if eval_res:
                history.append({
                    "step": int(trainer.global_step),
                    "ir_map50": float(eval_res.get("mAP@0.5", float("nan"))),
                    "rgb_map50": float(eval_res.get("rgb_mAP@0.5", float("nan"))),
                })

    # Mirror the exact Stage 1 -> Stage 2 handoff: ensure rgb_teacher is initialized
    # and seed ir_teacher from rgb_teacher so checkpoint @1500 is immediately ready
    # for both diagnostics and fair Group-B ablation branching.
    if "rgb" not in trainer.initialized_teachers:
        fcos_models.initialize_teachers(
            trainer.student, trainer._teacher_models(), names=("rgb",),
        )
        trainer.initialized_teachers.add("rgb")
    if "ir" not in trainer.initialized_teachers:
        fcos_models.initialize_teachers(
            trainer.rgb_teacher, trainer._teacher_models(), names=("ir",),
        )
        trainer.initialized_teachers.add("ir")
        trainer.ema_updates["ir"] = 0

    checkpointing.save_checkpoint(trainer, ckpt_path.name)
    summary = {
        "checkpoint": str(ckpt_path),
        "stage1_iters": int(stage1_iters),
        "total_iters_schedule": int(total_iters),
        "lr_at_end": float(trainer.optimizer.param_groups[0]["lr"]),
        "ema_rgb_updates": int(trainer.ema_updates.get("rgb", 0)),
        "eval_history": history,
    }
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path, summary


# ---------------------------------------------------------------------------
# Shared Detection Matching (TP / FP / FN) & COCO Scoring
# ---------------------------------------------------------------------------

def match_detections_tp_fp_fn(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_labels: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    *,
    score_thresh: float = 0.35,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Greedy score-sorted per-class matching returning exact TP, FP, FN indices."""
    keep = pred_scores >= float(score_thresh)
    p_boxes = pred_boxes[keep].float().cpu()
    p_scores = pred_scores[keep].float().cpu()
    p_labels = pred_labels[keep].long().cpu()
    g_boxes = gt_boxes.float().cpu()
    g_labels = gt_labels.long().cpu()

    order = torch.argsort(p_scores, descending=True)
    p_boxes = p_boxes[order]
    p_scores = p_scores[order]
    p_labels = p_labels[order]

    gt_matched = torch.zeros(len(g_boxes), dtype=torch.bool)
    tp_mask = torch.zeros(len(p_boxes), dtype=torch.bool)
    tp_ious: List[float] = []

    if len(p_boxes) > 0 and len(g_boxes) > 0:
        ious = box_iou(p_boxes, g_boxes)
        for pi in range(len(p_boxes)):
            same_cls = (g_labels == p_labels[pi]) & (~gt_matched)
            if not bool(same_cls.any()):
                continue
            cand_ious = torch.where(same_cls, ious[pi], torch.full_like(ious[pi], -1.0))
            best_iou, best_gi = cand_ious.max(dim=0)
            if float(best_iou.item()) >= float(iou_thresh):
                gt_matched[int(best_gi.item())] = True
                tp_mask[pi] = True
                tp_ious.append(float(best_iou.item()))

    fn_mask = ~gt_matched
    fp_mask = ~tp_mask
    return {
        "pred_boxes": p_boxes,
        "pred_scores": p_scores,
        "pred_labels": p_labels,
        "tp_mask": tp_mask,
        "fp_mask": fp_mask,
        "gt_boxes": g_boxes,
        "gt_labels": g_labels,
        "fn_mask": fn_mask,
        "tp": int(tp_mask.sum().item()),
        "fp": int(fp_mask.sum().item()),
        "fn": int(fn_mask.sum().item()),
        "mean_tp_iou": float(np.mean(tp_ious)) if tp_ious else 0.0,
    }


def summarize_error_counts(
    predictions: Sequence[Mapping[str, torch.Tensor]],
    targets: Sequence[Mapping[str, torch.Tensor]],
    class_names: Sequence[str],
    *,
    score_thresh: float = 0.35,
    iou_thresh: float = 0.50,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Aggregate TP / FP / FN overall, per class, and for small objects across a dataset."""
    per_image: List[Dict[str, Any]] = []
    tot_tp = tot_fp = tot_fn = 0
    small_tp = small_fn = 0
    cls_stats = {name: {"tp": 0, "fp": 0, "fn": 0} for name in class_names}

    for pred, target in zip(predictions, targets):
        m = match_detections_tp_fp_fn(
            pred["boxes"],
            pred["scores"],
            pred["labels"],
            target["boxes"],
            target["labels"],
            score_thresh=score_thresh,
            iou_thresh=iou_thresh,
        )
        tot_tp += m["tp"]
        tot_fp += m["fp"]
        tot_fn += m["fn"]

        gt_areas = (
            (m["gt_boxes"][:, 2] - m["gt_boxes"][:, 0]).clamp_min(0)
            * (m["gt_boxes"][:, 3] - m["gt_boxes"][:, 1]).clamp_min(0)
            if len(m["gt_boxes"])
            else torch.zeros(0)
        )
        is_small = gt_areas < SMALL_AREA_THRESH
        small_fn += int((m["fn_mask"] & is_small).sum().item())
        small_tp += int(((~m["fn_mask"]) & is_small).sum().item())

        for ci, cname in enumerate(class_names):
            cls_stats[cname]["tp"] += int((m["tp_mask"] & (m["pred_labels"] == ci)).sum().item())
            cls_stats[cname]["fp"] += int((m["fp_mask"] & (m["pred_labels"] == ci)).sum().item())
            cls_stats[cname]["fn"] += int((m["fn_mask"] & (m["gt_labels"] == ci)).sum().item())

        per_image.append({
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "num_gt": int(len(m["gt_boxes"])),
            "small_gt": int(is_small.sum().item()),
            "small_fn": int((m["fn_mask"] & is_small).sum().item()),
            "has_bicycle": bool((m["gt_labels"] == 2).any().item()) if len(m["gt_labels"]) else False,
            "has_person": bool((m["gt_labels"] == 0).any().item()) if len(m["gt_labels"]) else False,
        })

    def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}

    summary: Dict[str, Any] = {
        "score_thresh": float(score_thresh),
        "iou_thresh": float(iou_thresh),
        "overall": _prf(tot_tp, tot_fp, tot_fn),
        "small_recall": small_tp / (small_tp + small_fn) if (small_tp + small_fn) > 0 else 0.0,
        "small_tp": small_tp,
        "small_fn": small_fn,
        "per_class": {cname: _prf(**vals) for cname, vals in cls_stats.items()},
    }
    return summary, per_image


def run_coco_metrics(
    predictions: Sequence[Mapping[str, torch.Tensor]],
    targets: Sequence[Mapping[str, torch.Tensor]],
    class_names: Sequence[str],
) -> Dict[str, float]:
    """Compute official pycocotools COCO metrics from collected predictions & targets."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    dataset, detections = build_coco_inputs(predictions, targets, class_names)
    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()
    if detections:
        coco_dt = coco_gt.loadRes(detections)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": dataset["images"],
            "categories": dataset["categories"],
            "annotations": [],
        }
        coco_dt.createIndex()
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.catIds = list(range(1, len(class_names) + 1))
    coco_eval.params.imgIds = list(range(1, len(targets) + 1))
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return summarize_coco_eval(coco_eval, class_names)


# ---------------------------------------------------------------------------
# Combined Single-Pass Collector for Step 1 (Detections) & Step 3 (FPN ROI Features)
# ---------------------------------------------------------------------------

def _extract_roi_vectors_from_raw(
    raw_out,
    *,
    grid_size: int = 3,
    canonical_scale: float = 112.0,
) -> Dict[str, np.ndarray]:
    """Extract canonical and per-level P3/P4/P5 ROIAlign 3x3 features for all valid GT boxes."""
    ctx = raw_out.context
    fpn_levels = ctx.features[:3]  # (P3, P4, P5)
    scales = (1.0 / 8.0, 1.0 / 16.0, 1.0 / 32.0)
    level_names = ("p3", "p4", "p5")
    device = fpn_levels[0].device
    dtype = fpn_levels[0].dtype

    rois_list = []
    labels_list = []
    orig_areas_list = []
    img_indices_list = []
    for b_idx, (t_resized, orig_size, res_size) in enumerate(
        zip(ctx.transformed_targets, ctx.original_image_sizes, ctx.transformed_image_sizes)
    ):
        boxes = t_resized["boxes"].detach().to(device=device, dtype=dtype)
        labels = t_resized["labels"].detach().long().cpu()
        if boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) == 0:
            continue
        valid = (
            torch.isfinite(boxes).all(dim=1)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        if not bool(valid.any()):
            continue
        boxes = boxes[valid]
        labels = labels[valid.cpu()]
        # Convert resized box areas back to original FLIR pixel areas for COCO small/med/large buckets.
        scale_y = float(orig_size[0]) / max(1.0, float(res_size[0]))
        scale_x = float(orig_size[1]) / max(1.0, float(res_size[1]))
        wh = (boxes[:, 2:4] - boxes[:, 0:2]).clamp_min(0)
        orig_area = (wh[:, 0] * scale_x * wh[:, 1] * scale_y).cpu()

        batch_col = boxes.new_full((len(boxes), 1), float(b_idx))
        rois_list.append(torch.cat([batch_col, boxes], dim=1))
        labels_list.append(labels)
        orig_areas_list.append(orig_area)
        img_indices_list.append(torch.full((len(boxes),), b_idx, dtype=torch.long))

    if not rois_list:
        empty = np.zeros((0, fpn_levels[0].shape[1]), dtype=np.float32)
        return {
            "canonical": empty,
            "p3": empty,
            "p4": empty,
            "p5": empty,
            "labels": np.zeros((0,), dtype=np.int64),
            "areas": np.zeros((0,), dtype=np.float32),
            "canonical_level": np.zeros((0,), dtype=np.int64),
        }

    all_rois = torch.cat(rois_list, dim=0)
    labels_cat = torch.cat(labels_list, dim=0).numpy()
    areas_cat = torch.cat(orig_areas_list, dim=0).numpy().astype(np.float32)

    # Extract per-level ROIAlign 3x3 -> channel-normalized spatial-averaged 256-d vectors.
    per_level_vecs: Dict[str, torch.Tensor] = {}
    for lname, feat, sc in zip(level_names, fpn_levels, scales):
        pooled = roi_align(
            feat,
            all_rois,
            output_size=int(grid_size),
            spatial_scale=float(sc),
            sampling_ratio=-1,
            aligned=True,
        )  # [M, C, 3, 3]
        vec = pooled.mean(dim=(-2, -1))
        per_level_vecs[lname] = F.normalize(vec.float(), dim=1, eps=1e-6)

    # Determine canonical FPN level for every box (identical rule to DetectionLossCriterion).
    wh_res = (all_rois[:, 3:5] - all_rois[:, 1:3]).clamp_min(1e-6)
    box_scales = torch.sqrt(wh_res[:, 0] * wh_res[:, 1])
    target_lvl = torch.floor(4.0 + torch.log2(box_scales / float(canonical_scale)) + 1e-6).long()
    lvl_idx = (target_lvl - 3).clamp(0, 2)  # 0=p3, 1=p4, 2=p5

    stacked = torch.stack([per_level_vecs["p3"], per_level_vecs["p4"], per_level_vecs["p5"]], dim=0)
    canonical = stacked[lvl_idx, torch.arange(len(all_rois), device=device)]

    return {
        "canonical": canonical.cpu().numpy().astype(np.float32),
        "p3": per_level_vecs["p3"].cpu().numpy().astype(np.float32),
        "p4": per_level_vecs["p4"].cpu().numpy().astype(np.float32),
        "p5": per_level_vecs["p5"].cpu().numpy().astype(np.float32),
        "labels": labels_cat,
        "areas": areas_cat,
        "canonical_level": lvl_idx.cpu().numpy().astype(np.int64),
    }


@torch.inference_mode()
def collect_model_4domain_predictions_and_features(
    model: nn.Module,
    val_loader,
    synthesizer: FourDomainSynthesizer,
    *,
    device: torch.device,
    class_names: Sequence[str] = FLIR_CLASSES,
    score_thresh_audit: float = 0.35,
    compute_coco: bool = True,
) -> Dict[str, Any]:
    """Run one forward pass per domain collecting COCO predictions + FPN P3-P5 ROI vectors."""
    model.eval()
    preds_by_domain: Dict[str, List[Dict[str, torch.Tensor]]] = {d: [] for d in DOMAINS}
    targets_all: List[Dict[str, torch.Tensor]] = []
    stems_all: List[str] = []

    feats_accum: Dict[str, Dict[str, List[np.ndarray]]] = {
        d: {"canonical": [], "p3": [], "p4": [], "p5": []} for d in DOMAINS
    }
    roi_labels: List[np.ndarray] = []
    roi_areas: List[np.ndarray] = []
    roi_levels: List[np.ndarray] = []

    for batch_idx, batch in enumerate(val_loader, start=1):
        rendered = synthesizer.render_batch(batch["rgb"], batch["ir_real"], batch["indices"])
        batch_targets_dev = [
            {
                "boxes": t["boxes"].to(device, non_blocking=True),
                "labels": t["labels"].to(device, non_blocking=True),
                "stem": t["stem"],
            }
            for t in batch["targets"]
        ]
        sample_ids = tuple(batch["stems"])
        stems_all.extend(batch["stems"])
        targets_all.extend(
            {"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in batch["targets"]
        )

        for d_idx, domain in enumerate(DOMAINS):
            raw_out = model.raw(
                rendered[domain],
                targets=batch_targets_dev,
                sample_ids=sample_ids,
            )
            dets = model.adapter.postprocess(raw_out)
            preds_by_domain[domain].extend(
                {k: v.detach().cpu() for k, v in item.items()} for item in dets
            )
            roi_pack = _extract_roi_vectors_from_raw(raw_out)
            for key in ("canonical", "p3", "p4", "p5"):
                feats_accum[domain][key].append(roi_pack[key])
            if d_idx == 0:
                roi_labels.append(roi_pack["labels"])
                roi_areas.append(roi_pack["areas"])
                roi_levels.append(roi_pack["canonical_level"])

        if batch_idx % 25 == 0 or batch_idx == len(val_loader):
            logger.info("Collected 4-domain detections & FPN ROIs: %d/%d batches", batch_idx, len(val_loader))

    coco_by_domain: Dict[str, Dict[str, float]] = {}
    errors_by_domain: Dict[str, Dict[str, Any]] = {}
    per_image_errors: Dict[str, List[Dict[str, Any]]] = {}
    for domain in DOMAINS:
        if compute_coco:
            coco_by_domain[domain] = run_coco_metrics(
                preds_by_domain[domain], targets_all, class_names
            )
        err_sum, per_img = summarize_error_counts(
            preds_by_domain[domain],
            targets_all,
            class_names,
            score_thresh=score_thresh_audit,
        )
        errors_by_domain[domain] = err_sum
        per_image_errors[domain] = per_img

    features_packed: Dict[str, Dict[str, np.ndarray]] = {
        domain: {
            key: np.concatenate(feats_accum[domain][key], axis=0)
            if feats_accum[domain][key]
            else np.zeros((0, 256), dtype=np.float32)
            for key in ("canonical", "p3", "p4", "p5")
        }
        for domain in DOMAINS
    }
    meta_packed = {
        "labels": np.concatenate(roi_labels, axis=0) if roi_labels else np.zeros((0,), dtype=np.int64),
        "areas": np.concatenate(roi_areas, axis=0) if roi_areas else np.zeros((0,), dtype=np.float32),
        "canonical_level": np.concatenate(roi_levels, axis=0) if roi_levels else np.zeros((0,), dtype=np.int64),
    }

    return {
        "stems": stems_all,
        "targets": targets_all,
        "predictions": preds_by_domain,
        "coco": coco_by_domain,
        "errors": errors_by_domain,
        "per_image_errors": per_image_errors,
        "features": features_packed,
        "roi_meta": meta_packed,
    }


# ---------------------------------------------------------------------------
# Step 2: Model-Free Image, Spectral, Distribution & Geometric Similarity
# ---------------------------------------------------------------------------

def _frechet_distance_from_samples(x: np.ndarray, y: np.ndarray) -> float:
    """Exact, unconditionally stable Fréchet distance between two [N, D] feature clouds.

    Uses the Sylvester singular-value identity:
      Tr((Sigma_1 Sigma_2)^(1/2)) = sum_k sigma_k(A B^T)
    where A = (X - mu_X)/sqrt(N-1), B = (Y - mu_Y)/sqrt(M-1).
    Exact to machine precision, strictly real/nonnegative, and O(min(N, D)^3).
    """
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    mu1 = x64.mean(axis=0)
    mu2 = y64.mean(axis=0)
    diff_sq = float(np.dot(mu1 - mu2, mu1 - mu2))
    if len(x64) < 2 or len(y64) < 2:
        return max(0.0, diff_sq)
    a = (x64 - mu1) / math.sqrt(len(x64) - 1)
    b = (y64 - mu2) / math.sqrt(len(y64) - 1)
    tr1 = float(np.sum(a * a))
    tr2 = float(np.sum(b * b))
    if a.shape[0] <= a.shape[1] and b.shape[0] <= b.shape[1]:
        # N x M Gram-like product (much faster when N < D, e.g. 1013 < 2048).
        svals = np.linalg.svd(a @ b.T, compute_uv=False)
    else:
        # D x D fallback when N > D: singular values of B A^T == singular values of (cov1^1/2 cov2^1/2).
        _, sa, vta = np.linalg.svd(a, full_matrices=False)
        _, sb, vtb = np.linalg.svd(b, full_matrices=False)
        cross = (sa[:, None] * vta) @ (sb[:, None] * vtb).T
        svals = np.linalg.svd(cross, compute_uv=False)
    val = diff_sq + tr1 + tr2 - 2.0 * float(svals.sum())
    return max(0.0, val)


def _sobel_gradients(gray_b1hw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=gray_b1hw.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray_b1hw, kx, padding=1)
    gy = F.conv2d(gray_b1hw, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return gx, gy, mag


def _phase_cosine_similarity(img_a_hw: torch.Tensor, img_b_hw: torch.Tensor) -> float:
    """Mean cosine of Fourier phase difference across non-DC frequencies."""
    fa = torch.fft.rfft2(img_a_hw.float())
    fb = torch.fft.rfft2(img_b_hw.float())
    pa = fa / fa.abs().clamp_min(1e-8)
    pb = fb / fb.abs().clamp_min(1e-8)
    cos_diff = (pa.real * pb.real + pa.imag * pb.imag)
    cos_diff[0, 0] = 0.0
    denom = max(1, cos_diff.numel() - 1)
    return float(cos_diff.sum().item() / denom)


def _ssim_patch(a: torch.Tensor, b: torch.Tensor) -> float:
    """Luminance-normalized structural correlation (contrast + structure SSIM) on a patch."""
    x = a.float().reshape(-1)
    y = b.float().reshape(-1)
    if x.numel() < 4:
        return float("nan")
    mx, my = x.mean(), y.mean()
    vx = ((x - mx) ** 2).mean()
    vy = ((y - my) ** 2).mean()
    cov = ((x - mx) * (y - my)).mean()
    c2 = 0.03 ** 2
    return float(((2.0 * cov + c2) / (vx + vy + c2)).clamp(-1.0, 1.0).item())


def _edge_metrics_patch(
    gx_ref: torch.Tensor,
    gy_ref: torch.Tensor,
    mag_ref: torch.Tensor,
    gx_tgt: torch.Tensor,
    gy_tgt: torch.Tensor,
    mag_tgt: torch.Tensor,
) -> Tuple[float, float]:
    """Compute magnitude-weighted gradient orientation cosine and top-25% edge IoU."""
    if mag_ref.numel() < 9:
        return float("nan"), float("nan")
    dot = (gx_ref * gx_tgt + gy_ref * gy_tgt).abs()
    # Absolute cosine measures aligned edge orientation independent of thermal polarity flip!
    orient_cos = float((dot / (mag_ref * mag_tgt + 1e-6)).mean().item())
    th_ref = torch.quantile(mag_ref.reshape(-1), 0.75)
    th_tgt = torch.quantile(mag_tgt.reshape(-1), 0.75)
    e_ref = mag_ref >= th_ref.clamp_min(1e-4)
    e_tgt = mag_tgt >= th_tgt.clamp_min(1e-4)
    inter = float((e_ref & e_tgt).sum().item())
    union = float((e_ref | e_tgt).sum().item())
    edge_iou = inter / union if union > 0 else 0.0
    return orient_cos, edge_iou


@torch.inference_mode()
def run_step2_image_spectral_geometry_analysis(
    val_loader,
    synthesizer: FourDomainSynthesizer,
    *,
    device: torch.device,
    rpsd_bins: int = 48,
    pretrained_resnet_fid: bool = True,
    class_names: Sequence[str] = FLIR_CLASSES,
) -> Dict[str, Any]:
    """Model-free Step 2: 4x4 image/spectral/FID matrices + GT-box geometric complementarity."""
    weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained_resnet_fid else None
    resnet = torchvision.models.resnet50(weights=weights)
    resnet.fc = nn.Identity()
    resnet.to(device).eval()

    mean_norm = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_norm = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    rpsd_profiles: Dict[str, List[np.ndarray]] = {d: [] for d in DOMAINS}
    resnet_feats: Dict[str, List[np.ndarray]] = {d: [] for d in DOMAINS}
    hist_full: Dict[str, np.ndarray] = {d: np.zeros(64, dtype=np.float64) for d in DOMAINS}
    hist_roi_all: Dict[str, np.ndarray] = {d: np.zeros(64, dtype=np.float64) for d in DOMAINS}
    hist_roi_cls: Dict[str, Dict[str, np.ndarray]] = {
        d: {c: np.zeros(64, dtype=np.float64) for c in class_names} for d in DOMAINS
    }
    scene_brightness: List[float] = []
    bin_edges = np.linspace(0.0, 1.0, 65)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Geometric fidelity vs RGB across all GT boxes & small GT boxes (<32^2).
    geom_records: Dict[str, Dict[str, List[float]]] = {
        d: {
            "phase_cos_img": [],
            "edge_orient_all": [],
            "edge_iou_all": [],
            "ssim_all": [],
            "edge_orient_small": [],
            "edge_iou_small": [],
            "ssim_small": [],
        }
        for d in ("srd", "ir_gan", "ir_real")
    }

    for batch_idx, batch in enumerate(val_loader, start=1):
        rendered = synthesizer.render_batch(batch["rgb"], batch["ir_real"], batch["indices"])
        border_pad, interior_mask = detect_letterbox_masks(rendered["rgb"])

        # Track RGB interior brightness per scene for night/day curation later.
        rgb_luma = (
            0.299 * rendered["rgb"][:, 0]
            + 0.587 * rendered["rgb"][:, 1]
            + 0.114 * rendered["rgb"][:, 2]
        )
        for bi in range(rgb_luma.shape[0]):
            m = interior_mask[bi, 0]
            val = float(rgb_luma[bi][m].mean().item()) if bool(m.any()) else float(rgb_luma[bi].mean().item())
            scene_brightness.append(val)

        gray_by_domain: Dict[str, torch.Tensor] = {}
        sobel_by_domain: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for domain in DOMAINS:
            imgs = rendered[domain]
            gray = imgs.mean(dim=1, keepdim=True) if domain != "rgb" else rgb_luma.unsqueeze(1)
            gray_by_domain[domain] = gray
            sobel_by_domain[domain] = _sobel_gradients(gray)

            # 1D Radial PSD (fill RGB/SRD border padding neutrally so PSD measures real scene content).
            fft_in = gray.clone()
            if domain in ("rgb", "srd") and bool(border_pad.any()):
                for bi in range(fft_in.shape[0]):
                    if bool(border_pad[bi, 0].any()):
                        fill = gray[bi, 0][interior_mask[bi, 0]].mean()
                        fft_in[bi, 0] = torch.where(border_pad[bi, 0], fill, gray[bi, 0])
            prof, _ = compute_radial_log_amp(fft_in, num_bins=rpsd_bins)
            rpsd_profiles[domain].append(prof.cpu().numpy())

            # Full-image intensity histogram over valid interior.
            for bi in range(gray.shape[0]):
                if domain in ("rgb", "srd") and bool(border_pad[bi, 0].any()):
                    vals = gray[bi, 0][interior_mask[bi, 0]].cpu().numpy()
                else:
                    vals = gray[bi, 0].reshape(-1).cpu().numpy()
                h_cnt, _ = np.histogram(vals, bins=bin_edges)
                hist_full[domain] += h_cnt

            # Neutral ResNet-50 ImageNet features for Fréchet Distance (224x224).
            resized = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
            normed = (resized - mean_norm) / std_norm
            fvec = resnet(normed).cpu().numpy().astype(np.float32)
            resnet_feats[domain].append(fvec)

        # GT-box ROI intensity histograms & geometric fidelity vs RGB.
        _, _, H, W = rendered["rgb"].shape
        for bi, target in enumerate(batch["targets"]):
            # Full-scene phase cosine vs RGB.
            for domain in ("srd", "ir_gan", "ir_real"):
                pcos = _phase_cosine_similarity(
                    gray_by_domain["rgb"][bi, 0], gray_by_domain[domain][bi, 0]
                )
                geom_records[domain]["phase_cos_img"].append(pcos)

            boxes = target["boxes"]
            labels = target["labels"]
            for box, lbl in zip(boxes, labels):
                x1 = max(0, int(math.floor(float(box[0]))))
                y1 = max(0, int(math.floor(float(box[1]))))
                x2 = min(W, int(math.ceil(float(box[2]))))
                y2 = min(H, int(math.ceil(float(box[3]))))
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                area = float((x2 - x1) * (y2 - y1))
                is_small = area < SMALL_AREA_THRESH
                cname = class_names[int(lbl)]

                for domain in DOMAINS:
                    patch = gray_by_domain[domain][bi, 0, y1:y2, x1:x2].cpu().numpy().reshape(-1)
                    h_cnt, _ = np.histogram(patch, bins=bin_edges)
                    hist_roi_all[domain] += h_cnt
                    hist_roi_cls[domain][cname] += h_cnt

                gx_r, gy_r, mag_r = (
                    sobel_by_domain["rgb"][0][bi, 0, y1:y2, x1:x2],
                    sobel_by_domain["rgb"][1][bi, 0, y1:y2, x1:x2],
                    sobel_by_domain["rgb"][2][bi, 0, y1:y2, x1:x2],
                )
                p_r = gray_by_domain["rgb"][bi, 0, y1:y2, x1:x2]
                for domain in ("srd", "ir_gan", "ir_real"):
                    gx_d, gy_d, mag_d = (
                        sobel_by_domain[domain][0][bi, 0, y1:y2, x1:x2],
                        sobel_by_domain[domain][1][bi, 0, y1:y2, x1:x2],
                        sobel_by_domain[domain][2][bi, 0, y1:y2, x1:x2],
                    )
                    p_d = gray_by_domain[domain][bi, 0, y1:y2, x1:x2]
                    ocos, eiou = _edge_metrics_patch(gx_r, gy_r, mag_r, gx_d, gy_d, mag_d)
                    ssim_v = _ssim_patch(p_r, p_d)
                    if math.isfinite(ocos):
                        geom_records[domain]["edge_orient_all"].append(ocos)
                        geom_records[domain]["edge_iou_all"].append(eiou)
                        if is_small:
                            geom_records[domain]["edge_orient_small"].append(ocos)
                            geom_records[domain]["edge_iou_small"].append(eiou)
                    if math.isfinite(ssim_v):
                        geom_records[domain]["ssim_all"].append(ssim_v)
                        if is_small:
                            geom_records[domain]["ssim_small"].append(ssim_v)

        if batch_idx % 25 == 0 or batch_idx == len(val_loader):
            logger.info("Step 2 image/spectral/geometry progress: %d/%d batches", batch_idx, len(val_loader))

    del resnet
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Aggregate 4x4 matrices.
    rpsd_all = {d: np.concatenate(rpsd_profiles[d], axis=0) for d in DOMAINS}
    rpsd_mean = {d: rpsd_all[d].mean(axis=0) for d in DOMAINS}
    rpsd_std = {d: rpsd_all[d].std(axis=0) for d in DOMAINS}

    mat_rpsd_l1 = {a: {} for a in DOMAINS}
    mat_rpsd_paired_l1 = {a: {} for a in DOMAINS}
    mat_emd_full = {a: {} for a in DOMAINS}
    mat_emd_roi = {a: {} for a in DOMAINS}
    mat_emd_roi_cls = {c: {a: {} for a in DOMAINS} for c in class_names}
    mat_fid = {a: {} for a in DOMAINS}

    # Concatenate ResNet-50 embeddings per domain for exact SVD Fréchet Distance.
    rf_arrs: Dict[str, np.ndarray] = {
        d: np.concatenate(resnet_feats[d], axis=0).astype(np.float32) for d in DOMAINS
    }

    def _hist_emd(h1: np.ndarray, h2: np.ndarray) -> float:
        w1 = h1 / max(1.0, float(h1.sum()))
        w2 = h2 / max(1.0, float(h2.sum()))
        return float(wasserstein_distance(bin_centers, bin_centers, w1, w2))

    for i, a in enumerate(DOMAINS):
        for j, b in enumerate(DOMAINS):
            if j < i:
                mat_rpsd_l1[a][b] = mat_rpsd_l1[b][a]
                mat_rpsd_paired_l1[a][b] = mat_rpsd_paired_l1[b][a]
                mat_emd_full[a][b] = mat_emd_full[b][a]
                mat_emd_roi[a][b] = mat_emd_roi[b][a]
                for c in class_names:
                    mat_emd_roi_cls[c][a][b] = mat_emd_roi_cls[c][b][a]
                mat_fid[a][b] = mat_fid[b][a]
            else:
                mat_rpsd_l1[a][b] = float(np.abs(rpsd_mean[a] - rpsd_mean[b]).mean())
                mat_rpsd_paired_l1[a][b] = float(np.abs(rpsd_all[a] - rpsd_all[b]).mean())
                mat_emd_full[a][b] = _hist_emd(hist_full[a], hist_full[b])
                mat_emd_roi[a][b] = _hist_emd(hist_roi_all[a], hist_roi_all[b])
                for c in class_names:
                    mat_emd_roi_cls[c][a][b] = _hist_emd(hist_roi_cls[a][c], hist_roi_cls[b][c])
                mat_fid[a][b] = 0.0 if a == b else _frechet_distance_from_samples(rf_arrs[a], rf_arrs[b])

    geom_summary = {
        d: {k: float(np.mean(v)) if v else float("nan") for k, v in rec.items()}
        for d, rec in geom_records.items()
    }

    return {
        "rpsd_mean": {d: rpsd_mean[d].tolist() for d in DOMAINS},
        "rpsd_std": {d: rpsd_std[d].tolist() for d in DOMAINS},
        "matrices": {
            "rpsd_global_l1": mat_rpsd_l1,
            "rpsd_paired_l1": mat_rpsd_paired_l1,
            "intensity_emd_full": mat_emd_full,
            "intensity_emd_roi_all": mat_emd_roi,
            "intensity_emd_roi_per_class": mat_emd_roi_cls,
            "resnet50_fid": mat_fid,
        },
        "geometric_fidelity_vs_rgb": geom_summary,
        "scene_brightness": scene_brightness,
    }


# ---------------------------------------------------------------------------
# Step 3: FCOS FPN Feature-Space Similarity (Cosine, CKA, MMD^2, PAD, t-SNE)
# ---------------------------------------------------------------------------

def compute_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered Kernel Alignment (linear kernel) between paired [N, D] representations."""
    if len(x) < 2 or x.shape != y.shape:
        return float("nan")
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(xc.T @ yc, ord="fro") ** 2
    hsic_xx = np.linalg.norm(xc.T @ xc, ord="fro")
    hsic_yy = np.linalg.norm(yc.T @ yc, ord="fro")
    denom = hsic_xx * hsic_yy
    return float(hsic_xy / denom) if denom > 1e-12 else 0.0


def compute_multikernel_mmd2(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_samples: int = 1200,
    seed: int = 42,
) -> float:
    """Unbiased multi-bandwidth RBF MMD^2 between [N, D] and [M, D] feature clouds."""
    if len(x) < 4 or len(y) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), size=max_samples, replace=False)]
    if len(y) > max_samples:
        y = y[rng.choice(len(y), size=max_samples, replace=False)]
    x = x.astype(np.float64)
    y = y.astype(np.float64)

    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=1, keepdims=True)
        b2 = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))

    d_xx = _sq_dists(x, x)
    d_yy = _sq_dists(y, y)
    d_xy = _sq_dists(x, y)
    med = float(np.median(d_xy[d_xy > 0])) if np.any(d_xy > 0) else 1.0
    sigmas = [med * mult for mult in (0.5, 1.0, 2.0, 4.0)]

    n, m = len(x), len(y)
    mmd2 = 0.0
    for s in sigmas:
        s = max(s, 1e-6)
        k_xx = np.exp(-d_xx / (2.0 * s))
        k_yy = np.exp(-d_yy / (2.0 * s))
        k_xy = np.exp(-d_xy / (2.0 * s))
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        mmd2 += (k_xx.sum() / (n * (n - 1)) + k_yy.sum() / (m * (m - 1)) - 2.0 * k_xy.mean())
    return float(max(0.0, mmd2 / len(sigmas)))


def compute_proxy_a_distance(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_samples: int = 1500,
    seed: int = 42,
) -> float:
    """Ben-David Proxy A-Distance: PAD = 2 * (1 - 2 * err) in [0, 2] via 5-fold CV."""
    if len(x) < 10 or len(y) < 10:
        return float("nan")
    rng = np.random.default_rng(seed)
    n = min(len(x), len(y), int(max_samples))
    xs = x[rng.choice(len(x), size=n, replace=False)] if len(x) > n else x
    ys = y[rng.choice(len(y), size=n, replace=False)] if len(y) > n else y
    feats = np.concatenate([xs, ys], axis=0)
    labels = np.concatenate([np.zeros(len(xs), dtype=np.int64), np.ones(len(ys), dtype=np.int64)])
    n_splits = min(5, max(2, n // 4))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=300, C=1.0, solver="lbfgs")
    acc = float(cross_val_score(clf, feats, labels, cv=cv, scoring="accuracy").mean())
    err = 1.0 - acc
    return float(max(0.0, min(2.0, 2.0 * (1.0 - 2.0 * err))))


def analyze_feature_space(
    features_by_domain: Mapping[str, Mapping[str, np.ndarray]],
    roi_meta: Mapping[str, np.ndarray],
    *,
    class_names: Sequence[str] = FLIR_CLASSES,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Paired Cosine, Linear CKA, MMD^2, and PAD across FPN levels, classes, and scales."""
    results: Dict[str, Any] = {"by_level": {}, "per_class_canonical": {}, "per_scale_canonical": {}}
    labels = roi_meta["labels"]
    areas = roi_meta["areas"]

    for level in ("canonical", "p3", "p4", "p5"):
        mat_cos = {a: {} for a in DOMAINS}
        mat_cka = {a: {} for a in DOMAINS}
        mat_mmd = {a: {} for a in DOMAINS}
        mat_pad = {a: {} for a in DOMAINS}
        for i, a in enumerate(DOMAINS):
            xa = features_by_domain[a][level]
            for j, b in enumerate(DOMAINS):
                xb = features_by_domain[b][level]
                if a == b:
                    mat_cos[a][b] = 1.0
                    mat_cka[a][b] = 1.0
                    mat_mmd[a][b] = 0.0
                    mat_pad[a][b] = 0.0
                elif j < i:
                    mat_cos[a][b] = mat_cos[b][a]
                    mat_cka[a][b] = mat_cka[b][a]
                    mat_mmd[a][b] = mat_mmd[b][a]
                    mat_pad[a][b] = mat_pad[b][a]
                else:
                    mat_cos[a][b] = float((xa * xb).sum(axis=1).mean()) if len(xa) else float("nan")
                    mat_cka[a][b] = compute_linear_cka(xa, xb)
                    mat_mmd[a][b] = compute_multikernel_mmd2(xa, xb, seed=seed)
                    mat_pad[a][b] = compute_proxy_a_distance(xa, xb, seed=seed)
        results["by_level"][level] = {
            "paired_cosine": mat_cos,
            "linear_cka": mat_cka,
            "mmd2": mat_mmd,
            "pad": mat_pad,
        }

    # Per-class canonical cosine & PAD (crucial for person / car / bicycle analysis).
    for ci, cname in enumerate(class_names):
        mask = labels == ci
        count = int(mask.sum())
        pair_cos: Dict[str, float] = {}
        pair_pad: Dict[str, float] = {}
        for a, b in (("rgb", "srd"), ("rgb", "ir_gan"), ("rgb", "ir_real"), ("srd", "ir_gan"), ("srd", "ir_real"), ("ir_gan", "ir_real")):
            xa = features_by_domain[a]["canonical"][mask]
            xb = features_by_domain[b]["canonical"][mask]
            pair_cos[f"{a}_vs_{b}"] = float((xa * xb).sum(axis=1).mean()) if count else float("nan")
            pair_pad[f"{a}_vs_{b}"] = compute_proxy_a_distance(xa, xb, seed=seed) if count >= 10 else float("nan")
        results["per_class_canonical"][cname] = {
            "count": count,
            "paired_cosine": pair_cos,
            "pad": pair_pad,
        }

    # Per-scale (small / medium / large) canonical cosine.
    scale_masks = {
        "small": areas < SMALL_AREA_THRESH,
        "medium": (areas >= SMALL_AREA_THRESH) & (areas < MEDIUM_AREA_THRESH),
        "large": areas >= MEDIUM_AREA_THRESH,
    }
    for sname, mask in scale_masks.items():
        count = int(mask.sum())
        pair_cos = {}
        for a, b in (("rgb", "srd"), ("rgb", "ir_gan"), ("rgb", "ir_real"), ("srd", "ir_gan"), ("srd", "ir_real"), ("ir_gan", "ir_real")):
            xa = features_by_domain[a]["canonical"][mask]
            xb = features_by_domain[b]["canonical"][mask]
            pair_cos[f"{a}_vs_{b}"] = float((xa * xb).sum(axis=1).mean()) if count else float("nan")
        results["per_scale_canonical"][sname] = {"count": count, "paired_cosine": pair_cos}

    results["num_objects"] = int(len(labels))
    return results


# ---------------------------------------------------------------------------
# Step 4: Instantaneous Transition Shock Audit at step 1500 -> 1501
# ---------------------------------------------------------------------------

def _split_parameter_groups(student: nn.Module) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
    groups: Dict[str, List[Tuple[str, nn.Parameter]]] = {
        "all": [],
        "backbone": [],
        "fpn": [],
        "head": [],
    }
    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue
        groups["all"].append((name, param))
        if "backbone.body" in name:
            groups["backbone"].append((name, param))
        elif "backbone.fpn" in name:
            groups["fpn"].append((name, param))
        else:
            groups["head"].append((name, param))
    return groups


def _flatten_group_grads(params: Sequence[Tuple[str, nn.Parameter]]) -> torch.Tensor:
    flats = []
    for _, p in params:
        if p.grad is not None:
            flats.append(p.grad.detach().float().reshape(-1))
        else:
            flats.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
    if not flats:
        return torch.zeros(1)
    return torch.cat(flats, dim=0)


def _apply_mic_mask_batch(images: torch.Tensor, *, patch_size: int = 32, ratio: float = 0.35) -> torch.Tensor:
    b, _, h, w = images.shape
    gh = max(1, math.ceil(h / patch_size))
    gw = max(1, math.ceil(w / patch_size))
    keep = (torch.rand((b, 1, gh, gw), device=images.device) >= ratio).float()
    mask = F.interpolate(keep, size=(h, w), mode="nearest")
    return images * mask


def run_step4_transition_shock_audit(
    stage1_checkpoint_path: str | Path,
    val_loader,
    synthesizer: FourDomainSynthesizer,
    *,
    device: torch.device,
    num_batches: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure Pseudo-Label Shock and Gradient Shock right at step 1500 -> 1501 without weight updates."""
    ckpt = torch.load(str(stage1_checkpoint_path), map_location="cpu", weights_only=False)
    student, class_names = _build_model_from_checkpoint(
        ckpt, device, score_thresh=0.05, model_key="student", checkpoint_path=str(stage1_checkpoint_path)
    )
    teacher_key = "rgb_teacher" if ckpt.get("rgb_teacher") is not None else "student"
    teacher, _ = _build_model_from_checkpoint(
        ckpt, device, score_thresh=0.05, model_key=teacher_key, checkpoint_path=str(stage1_checkpoint_path)
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Restore exact trainable backbone layers from training config (default trainable_backbone_layers=3).
    cfg_ref = TrainingConfig(device=str(device))
    # Ensure only the parameters that actually train in Stage 2 require grad.
    # _build_model_from_checkpoint builds with trainable_backbone_layers from saved metadata.
    student.train()
    param_groups = _split_parameter_groups(student)

    ir_kd_settings_p2 = distillation_settings(cfg_ref, "ir", Phase.PHASE2_TRANSITION)
    ir_kd_settings_p3 = distillation_settings(cfg_ref, "ir", Phase.PHASE3_ADAPTATION)
    rgb_kd_settings_p2 = distillation_settings(cfg_ref, "rgb", Phase.PHASE2_TRANSITION)

    candidates = (
        "srd_stage2_actual",      # GT + RGB teacher KD + Feature Consistency on SRD (actual Stage-2 bridge!)
        "srd_sup_only",           # Pure GT on SRD (isolates appearance shock)
        "ir_gan_stage2_actual",   # GT + Teacher KD + Feature Consistency on IR_GAN (actual Stage-2 bridge!)
        "ir_gan_sup_only",        # Pure GT on IR_GAN
        "ir_real_direct_jump_p2", # Direct jump to Real IR with Stage-2 IR KD + MIC (NO intermediate domain!)
        "ir_real_direct_jump_p3", # Direct jump to Real IR with Stage-3 IR KD + MIC (looser threshold)
        "ir_real_oracle_gt",      # Oracle upper bound: Real IR if it even had GT boxes
    )

    grad_metrics: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        cand: {
            gname: {"norm": [], "norm_ratio": [], "cos_with_rgb": []}
            for gname in param_groups
        }
        for cand in candidates
    }
    rgb_ref_norms: Dict[str, List[float]] = {gname: [] for gname in param_groups}
    cand_grad_sum: Dict[str, Optional[torch.Tensor]] = {c: None for c in candidates}
    cand_grad_cnt: Dict[str, int] = {c: 0 for c in candidates}

    # Pseudo-label quality statistics (teacher @1500 across the 4 domains on the same batches).
    pl_box_preds: Dict[str, List[Dict[str, torch.Tensor]]] = {d: [] for d in DOMAINS}
    pl_targets: List[Dict[str, torch.Tensor]] = []
    hm_selection_stats: Dict[str, Dict[str, List[float]]] = {
        d: {"selected_count": [], "fg_precision": [], "gt_covered_recall": [], "mean_hm": []}
        for d in DOMAINS
    }

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    processed = 0
    for batch in val_loader:
        if processed >= int(num_batches):
            break
        # Skip batches that have zero GT boxes across all images so RGB gradient is well-defined.
        if sum(len(t["boxes"]) for t in batch["targets"]) == 0:
            continue

        rendered = synthesizer.render_batch(batch["rgb"], batch["ir_real"], batch["indices"])
        batch_targets_dev = [
            {
                "boxes": t["boxes"].to(device, non_blocking=True),
                "labels": t["labels"].to(device, non_blocking=True),
                "stem": t["stem"],
            }
            for t in batch["targets"]
        ]
        sample_ids = tuple(batch["stems"])
        resize_short_edge = int(student.adapter.detector.transform.min_size[-1])
        pl_targets.extend({"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in batch["targets"])

        # 1) Measure teacher @1500 pseudo-label quality on all 4 domains.
        teacher_raw_by_domain: Dict[str, Any] = {}
        with torch.no_grad():
            for domain in DOMAINS:
                t_raw = fcos_models.forward_teacher(
                    teacher,
                    rendered[domain],
                    sample_ids=sample_ids,
                    resize_short_edge=resize_short_edge,
                )
                teacher_raw_by_domain[domain] = t_raw
                dets = teacher.adapter.postprocess(t_raw)
                pl_box_preds[domain].extend(
                    {k: v.detach().cpu() for k, v in item.items()} for item in dets
                )
                # Audit the exact HM/top-k dense KD row selector against aligned GT.
                assigned = teacher.adapter.assign_diagnostic_targets(t_raw, batch_targets_dev)
                probs = torch.cat([p.class_logits for p in t_raw.predictions]).sigmoid()
                qprobs = torch.cat([p.quality_logits for p in t_raw.predictions]).sigmoid()
                selected_all, hm_all = _select_distillation_rows(probs, qprobs, ir_kd_settings_p3)
                splits = selected_all.split([len(p.boxes) for p in t_raw.predictions])
                fg_hits = 0
                sel_tot = 0
                gt_covered = 0
                gt_tot = 0
                for sel_i, p_i, a_i in zip(splits, t_raw.predictions, assigned):
                    sel_cnt = int(sel_i.sum().item())
                    sel_tot += sel_cnt
                    if a_i is None:
                        continue
                    gt_cnt = int(len(a_i["boxes"]))
                    gt_tot += gt_cnt
                    if sel_cnt > 0 and gt_cnt > 0:
                        matched_idxs = a_i["matched_idxs"][sel_i]
                        pred_cls = p_i.class_logits[sel_i].sigmoid().argmax(dim=1)
                        valid_fg = matched_idxs >= 0
                        if bool(valid_fg.any()):
                            cls_ok = pred_cls[valid_fg] == a_i["labels"][matched_idxs[valid_fg]]
                            fg_hits += int(cls_ok.sum().item())
                            gt_covered += int(matched_idxs[valid_fg][cls_ok].unique().numel())
                hm_selection_stats[domain]["selected_count"].append(float(sel_tot))
                hm_selection_stats[domain]["fg_precision"].append(fg_hits / sel_tot if sel_tot > 0 else 0.0)
                hm_selection_stats[domain]["gt_covered_recall"].append(gt_covered / gt_tot if gt_tot > 0 else 0.0)
                hm_selection_stats[domain]["mean_hm"].append(
                    float(hm_all[selected_all].mean().item()) if bool(selected_all.any()) else 0.0
                )

        # Helper to compute gradients cleanly without stepping optimizer.
        def _measure_grads(loss_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
            student.zero_grad(set_to_none=True)
            if loss_tensor.requires_grad and bool(torch.isfinite(loss_tensor).item()):
                loss_tensor.backward()
            out_g = {gname: _flatten_group_grads(params) for gname, params in param_groups.items()}
            student.zero_grad(set_to_none=True)
            return out_g

        def _make_loss_flow() -> LossFlow:
            return LossFlow(
                uhl=cfg_ref.loss.weight_uhl,
                quality=cfg_ref.loss.weight_quality,
                deltas=cfg_ref.loss.weight_deltas,
                logits=cfg_ref.loss.weight_logits,
                sup_cls=cfg_ref.loss.sup_weight_cls,
                sup_box=cfg_ref.loss.sup_weight_box,
                sup_quality=cfg_ref.loss.sup_weight_quality,
            )

        # 2) Compute Reference RGB Supervised Gradient g_RGB.
        s_rgb = student.raw(
            rendered["rgb"],
            batch_targets_dev,
            sample_ids=sample_ids,
            resize_short_edge=resize_short_edge,
        )
        lf_rgb = _make_loss_flow()
        lf_rgb.supervised(student, s_rgb, batch_targets_dev, phase_weight=1.0)
        g_rgb = _measure_grads(lf_rgb.total_loss)
        for gname in param_groups:
            rgb_ref_norms[gname].append(float(g_rgb[gname].norm().item()))

        # 3) Compute Candidate Step-1501 Gradients one-by-one (frees VRAM immediately after each backward).
        def _record_candidate(cname: str, loss_t: torch.Tensor) -> None:
            g_cand = _measure_grads(loss_t)
            # Exact O(1)-RAM running sum for mean pairwise cosine across K unit vectors:
            #   mean_{i<j} <u_i, u_j> = (||sum_i u_i||_2^2 - K) / (K * (K - 1)).
            vec_cpu = F.normalize(g_cand["all"].detach().cpu(), dim=0, eps=1e-8)
            if cand_grad_sum[cname] is None:
                cand_grad_sum[cname] = vec_cpu.clone()
            else:
                cand_grad_sum[cname].add_(vec_cpu)
            cand_grad_cnt[cname] += 1
            for gname in param_groups:
                norm_c = float(g_cand[gname].norm().item())
                norm_r = float(g_rgb[gname].norm().item())
                cos_v = (
                    float(F.cosine_similarity(g_rgb[gname].unsqueeze(0), g_cand[gname].unsqueeze(0)).item())
                    if norm_c > 1e-12 and norm_r > 1e-12
                    else 0.0
                )
                grad_metrics[cname][gname]["norm"].append(norm_c)
                grad_metrics[cname][gname]["norm_ratio"].append(norm_c / max(norm_r, 1e-8))
                grad_metrics[cname][gname]["cos_with_rgb"].append(cos_v)
            del g_cand, vec_cpu

        # (a) SRD Stage-2 actual (GT + RGB teacher KD on clean RGB + Feature Consistency)
        s_srd = student.raw(
            rendered["srd"],
            batch_targets_dev,
            sample_ids=sample_ids,
            resize_short_edge=resize_short_edge,
        )
        lf = _make_loss_flow()
        lf.supervised(student, s_srd, batch_targets_dev, phase_weight=1.0)
        lf.distill(
            student,
            s_srd,
            teacher_raw_by_domain["rgb"],
            rgb_kd_settings_p2,
            teacher_name="rgb",
            phase_weight=0.5,
        )
        lf.color_consistency(
            student,
            s_srd,
            teacher_raw_by_domain["rgb"],
            weight=cfg_ref.loss.color_consistency_weight,
            levels=cfg_ref.loss.color_consistency_levels,
            level_weights=cfg_ref.loss.color_consistency_level_weights,
            assignment=cfg_ref.loss.color_consistency_assignment,
            canonical_scale=cfg_ref.loss.color_consistency_canonical_scale,
            grid_size=cfg_ref.loss.color_consistency_grid_size,
            metric=cfg_ref.loss.color_consistency_metric,
        )
        _record_candidate("srd_stage2_actual", lf.total_loss)
        del s_srd, lf

        # (b) SRD pure supervised
        s_srd2 = student.raw(
            rendered["srd"],
            batch_targets_dev,
            sample_ids=sample_ids,
            resize_short_edge=resize_short_edge,
        )
        lf = _make_loss_flow()
        lf.supervised(student, s_srd2, batch_targets_dev, phase_weight=1.0)
        _record_candidate("srd_sup_only", lf.total_loss)
        del s_srd2, lf

        # (c) IR_GAN Stage-2 actual (GT + Teacher KD + Priv RGB KD + Feature Consistency)
        s_gan = student.raw(
            rendered["ir_gan"],
            batch_targets_dev,
            sample_ids=sample_ids,
            resize_short_edge=resize_short_edge,
        )
        lf = _make_loss_flow()
        lf.supervised(student, s_gan, batch_targets_dev, phase_weight=1.0)
        lf.distill(
            student,
            s_gan,
            teacher_raw_by_domain["ir_gan"],
            ir_kd_settings_p2,
            teacher_name="ir",
            phase_weight=0.5 * 0.6,
        )
        lf.distill(
            student,
            s_gan,
            teacher_raw_by_domain["rgb"],
            rgb_kd_settings_p2,
            teacher_name="rgb_priv",
            phase_weight=0.5 * 0.4,
        )
        lf.color_consistency(
            student,
            s_gan,
            teacher_raw_by_domain["rgb"],
            weight=cfg_ref.loss.gan_feature_consistency_weight,
            levels=cfg_ref.loss.color_consistency_levels,
            level_weights=cfg_ref.loss.color_consistency_level_weights,
            assignment=cfg_ref.loss.color_consistency_assignment,
            canonical_scale=cfg_ref.loss.color_consistency_canonical_scale,
            grid_size=cfg_ref.loss.color_consistency_grid_size,
            metric=cfg_ref.loss.color_consistency_metric,
        )
        _record_candidate("ir_gan_stage2_actual", lf.total_loss)
        del s_gan, lf

        # (d) IR_GAN pure supervised
        s_gan2 = student.raw(
            rendered["ir_gan"],
            batch_targets_dev,
            sample_ids=sample_ids,
            resize_short_edge=resize_short_edge,
        )
        lf = _make_loss_flow()
        lf.supervised(student, s_gan2, batch_targets_dev, phase_weight=1.0)
        _record_candidate("ir_gan_sup_only", lf.total_loss)
        del s_gan2, lf

        # (e) Direct Jump to Real IR (MIC + Unsupervised KD from teacher @1500, P2 and P3 thresholds)
        ir_mic = _apply_mic_mask_batch(rendered["ir_real"], patch_size=32, ratio=0.35)
        for cname, kd_set, p_weight in (
            ("ir_real_direct_jump_p2", ir_kd_settings_p2, 0.5),
            ("ir_real_direct_jump_p3", ir_kd_settings_p3, 1.0),
        ):
            s_ir = student.raw(
                ir_mic,
                None,
                sample_ids=sample_ids,
                resize_short_edge=resize_short_edge,
            )
            lf = _make_loss_flow()
            lf.distill(
                student,
                s_ir,
                teacher_raw_by_domain["ir_real"],
                kd_set,
                teacher_name="ir",
                phase_weight=p_weight,
            )
            _record_candidate(cname, lf.total_loss)
            del s_ir, lf

        # (f) Real IR Oracle Supervised (diagnostic upper bound if Real IR had GT)
        s_ir_gt = student.raw(
            rendered["ir_real"],
            batch_targets_dev,
            sample_ids=sample_ids,
            resize_short_edge=resize_short_edge,
        )
        lf = _make_loss_flow()
        lf.supervised(student, s_ir_gt, batch_targets_dev, phase_weight=1.0)
        _record_candidate("ir_real_oracle_gt", lf.total_loss)
        del s_ir_gt, lf, g_rgb, teacher_raw_by_domain

        processed += 1
        if processed % 10 == 0 or processed == num_batches:
            logger.info("Step 4 transition shock audit: %d/%d batches", processed, num_batches)

    # Summarize Pseudo-Label Shock at score=0.35 and score=0.50 + dense HM selector.
    pl_summary: Dict[str, Any] = {}
    for domain in DOMAINS:
        err_35, _ = summarize_error_counts(pl_box_preds[domain], pl_targets, class_names, score_thresh=0.35)
        err_50, _ = summarize_error_counts(pl_box_preds[domain], pl_targets, class_names, score_thresh=0.50)
        pl_summary[domain] = {
            "box_pseudo_035": err_35,
            "box_pseudo_050": err_50,
            "dense_hm_selector_p3": {
                k: float(np.mean(v)) if v else 0.0 for k, v in hm_selection_stats[domain].items()
            },
        }

    # Summarize Gradient Shock.
    grad_summary: Dict[str, Any] = {
        "rgb_ref_norm_mean": {g: float(np.mean(v)) if v else 0.0 for g, v in rgb_ref_norms.items()},
        "candidates": {},
    }
    for cname in candidates:
        entry: Dict[str, Any] = {}
        for gname in param_groups:
            norms = np.asarray(grad_metrics[cname][gname]["norm"], dtype=np.float64)
            ratios = np.asarray(grad_metrics[cname][gname]["norm_ratio"], dtype=np.float64)
            coss = np.asarray(grad_metrics[cname][gname]["cos_with_rgb"], dtype=np.float64)
            entry[gname] = {
                "norm_mean": float(norms.mean()) if len(norms) else 0.0,
                "norm_std": float(norms.std()) if len(norms) else 0.0,
                "norm_p95": float(np.percentile(norms, 95)) if len(norms) else 0.0,
                "norm_ratio_mean": float(ratios.mean()) if len(ratios) else 0.0,
                "cos_mean": float(coss.mean()) if len(coss) else 0.0,
                "cos_std": float(coss.std()) if len(coss) else 0.0,
                "negative_cos_frac": float((coss < 0.0).mean()) if len(coss) else 0.0,
            }
        # Exact batch-to-batch gradient consistency via running sum (avoids storing 210x128MB vectors).
        k_cnt = cand_grad_cnt[cname]
        if k_cnt >= 2 and cand_grad_sum[cname] is not None:
            sq_norm = float(cand_grad_sum[cname].pow(2).sum().item())
            entry["batch_to_batch_cosine"] = (sq_norm - k_cnt) / (k_cnt * (k_cnt - 1))
        else:
            entry["batch_to_batch_cosine"] = 0.0
        grad_summary["candidates"][cname] = entry

    del student, teacher, cand_grad_sum
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "num_batches": int(processed),
        "num_images": int(len(pl_targets)),
        "pseudo_label_shock": pl_summary,
        "gradient_shock": grad_summary,
    }


# ---------------------------------------------------------------------------
# Rich High-Resolution Visualizations (30 Detections + 12 Clean/Zoom + Plots)
# ---------------------------------------------------------------------------

def select_curated_scenes(
    per_image_errors: Mapping[str, Sequence[Mapping[str, Any]]],
    scene_brightness: Sequence[float],
    *,
    n_night: int = 10,
    n_day: int = 10,
    n_bridge_gain: int = 10,
) -> Dict[str, List[int]]:
    """Select 30 diverse, visually informative scenes (10 night, 10 day, 10 small/bridge-gain)."""
    n_total = len(scene_brightness)
    if n_total == 0:
        return {"night": [], "day": [], "bridge_gain": []}

    err_ir = per_image_errors["ir_real"]
    err_srd = per_image_errors["srd"]
    err_gan = per_image_errors["ir_gan"]
    err_rgb = per_image_errors["rgb"]

    # Prefer scenes with meaningful traffic (>= 2 GT objects).
    rich = [i for i in range(n_total) if err_ir[i]["num_gt"] >= 2]
    if len(rich) < min(n_total, n_night + n_day + n_bridge_gain):
        rich = list(range(n_total))

    # 1) Highest bridge-advantage / small-object recovery scenes:
    #    High FN on ir_real while SRD and/or IR_GAN recover objects, prioritizing person/bicycle.
    def _gain_score(i: int) -> float:
        ir_fn = err_ir[i]["fn"]
        srd_gain = max(0, ir_fn - err_srd[i]["fn"])
        gan_gain = max(0, ir_fn - err_gan[i]["fn"])
        bonus = (2.5 if err_ir[i]["has_bicycle"] else 0.0) + (1.0 if err_ir[i]["has_person"] else 0.0)
        small_bonus = 0.5 * err_ir[i]["small_fn"]
        rgb_ok = 0.5 * max(0, err_rgb[i]["tp"] - err_ir[i]["tp"])
        return 2.0 * srd_gain + 2.0 * gan_gain + bonus + small_bonus + rgb_ok

    used: set[int] = set()
    gain_sorted = sorted(rich, key=_gain_score, reverse=True)
    bridge_gain = []
    for idx in gain_sorted:
        if len(bridge_gain) >= n_bridge_gain:
            break
        bridge_gain.append(idx)
        used.add(idx)

    # 2) Night scenes (darkest valid RGB interior with rich objects & visible IR misses).
    rem = [i for i in rich if i not in used]
    night_pool = sorted(rem, key=lambda i: (scene_brightness[i], -err_ir[i]["num_gt"]))
    # Take from darkest 25% ranked by object richness + gain.
    dark_cut = max(n_night * 3, len(night_pool) // 4)
    night_cands = sorted(night_pool[:dark_cut], key=lambda i: (_gain_score(i) + 0.3 * err_ir[i]["num_gt"]), reverse=True)
    night = []
    for idx in night_cands + night_pool:
        if idx in used:
            continue
        night.append(idx)
        used.add(idx)
        if len(night) >= n_night:
            break

    # 3) Day / backlit scenes (brightest RGB interior with multi-class objects).
    rem2 = [i for i in rich if i not in used]
    day_pool = sorted(rem2, key=lambda i: (-scene_brightness[i], -err_ir[i]["num_gt"]))
    bright_cut = max(n_day * 3, len(day_pool) // 3)
    day_cands = sorted(day_pool[:bright_cut], key=lambda i: (_gain_score(i) + 0.3 * err_ir[i]["num_gt"]), reverse=True)
    day = []
    for idx in day_cands + day_pool:
        if idx in used:
            continue
        day.append(idx)
        used.add(idx)
        if len(day) >= n_day:
            break

    return {"night": night, "day": day, "bridge_gain": bridge_gain}


def _draw_detection_axis(
    ax,
    img_hwc: np.ndarray,
    match_res: Mapping[str, Any],
    title: str,
    class_names: Sequence[str],
) -> None:
    ax.imshow(np.clip(img_hwc, 0.0, 1.0))
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=4)
    ax.axis("off")

    # 1) Ground truth (green dashed) & FN (thick red solid highlight for missed objects).
    for box, lbl, is_fn in zip(match_res["gt_boxes"], match_res["gt_labels"], match_res["fn_mask"]):
        x1, y1, x2, y2 = [float(v) for v in box]
        if bool(is_fn):
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2.2, edgecolor="#ff1e1e", facecolor="none", linestyle="-",
            )
            ax.add_patch(rect)
            ax.text(
                x1 + 1, max(10, y1 - 2), f"MISS:{class_names[int(lbl)]}",
                color="white", fontsize=6.5, fontweight="bold",
                bbox={"facecolor": "#d62728", "alpha": 0.85, "pad": 0.8, "edgecolor": "none"},
            )
        else:
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.1, edgecolor="#00e676", facecolor="none", linestyle="--",
            )
            ax.add_patch(rect)

    # 2) Predictions: TP (cyan solid) and FP (orange dotted).
    for box, score, lbl, is_tp in zip(
        match_res["pred_boxes"],
        match_res["pred_scores"],
        match_res["pred_labels"],
        match_res["tp_mask"],
    ):
        x1, y1, x2, y2 = [float(v) for v in box]
        cname = class_names[int(lbl)]
        if bool(is_tp):
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5, edgecolor="#00d4ff", facecolor="none", linestyle="-",
            )
            ax.add_patch(rect)
            ax.text(
                x1 + 1, min(img_hwc.shape[0] - 4, y2 - 2), f"{cname}:{float(score):.2f}",
                color="black", fontsize=6.2, fontweight="bold",
                bbox={"facecolor": "#00d4ff", "alpha": 0.78, "pad": 0.6, "edgecolor": "none"},
            )
        else:
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.2, edgecolor="#ff9800", facecolor="none", linestyle=":",
            )
            ax.add_patch(rect)
            ax.text(
                x1 + 1, max(10, y1 - 2), f"FP:{cname}:{float(score):.2f}",
                color="black", fontsize=6.0,
                bbox={"facecolor": "#ffb74d", "alpha": 0.80, "pad": 0.5, "edgecolor": "none"},
            )


def _save_contact_sheet(image_paths: Sequence[Path], out_path: Path, *, cols: int = 2) -> Optional[Path]:
    if not image_paths:
        return None
    opened = [Image.open(p).convert("RGB") for p in image_paths]
    try:
        w, h = opened[0].size
        scale = min(1.0, 960.0 / max(1, w))
        tw, th = int(round(w * scale)), int(round(h * scale))
        rows = math.ceil(len(opened) / cols)
        sheet = Image.new("RGB", (tw * cols, th * rows), "white")
        for idx, im in enumerate(opened):
            r, c = divmod(idx, cols)
            sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (c * tw, r * th))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path)
    finally:
        for im in opened:
            im.close()
    return out_path


def save_curated_visualizations(
    val_dataset: PairedFLIRValDataset,
    synthesizer: FourDomainSynthesizer,
    before_pack: Mapping[str, Any],
    after_pack: Optional[Mapping[str, Any]],
    curated: Mapping[str, Sequence[int]],
    *,
    output_dir: str | Path,
    class_names: Sequence[str] = FLIR_CLASSES,
    score_thresh: float = 0.35,
) -> Dict[str, Any]:
    """Export 30 high-res 4-domain detection panels, 10 before/after panels, 12 clean+zoom panels & grids."""
    out = Path(output_dir)
    det_dir = out / "viz_detections"
    clean_dir = out / "viz_clean_domains"
    ba_dir = out / "viz_before_after"
    det_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    if after_pack is not None:
        ba_dir.mkdir(parents=True, exist_ok=True)

    saved_det_by_bucket: Dict[str, List[Path]] = {"night": [], "day": [], "bridge_gain": []}
    saved_clean: List[Path] = []
    saved_ba: List[Path] = []

    def _render_single(idx: int) -> Tuple[str, Dict[str, np.ndarray], Dict[str, torch.Tensor]]:
        item = val_dataset[idx]
        rendered = synthesizer.render_batch(
            item["rgb"].unsqueeze(0), item["ir_real"].unsqueeze(0), [item["index"]]
        )
        imgs_hwc = {
            d: rendered[d][0].permute(1, 2, 0).detach().cpu().numpy() for d in DOMAINS
        }
        return item["stem"], imgs_hwc, item["target"]

    # 1) 30 individual 4-column Detection Comparison panels (Model @1500).
    counter = 0
    for bucket in ("bridge_gain", "night", "day"):
        for idx in curated.get(bucket, ()):
            counter += 1
            stem, imgs_hwc, target = _render_single(idx)
            fig, axes = plt.subplots(1, 4, figsize=(20, 4.6), dpi=160)
            for ax, domain in zip(axes, DOMAINS):
                pred = before_pack["predictions"][domain][idx]
                m = match_detections_tp_fp_fn(
                    pred["boxes"], pred["scores"], pred["labels"],
                    target["boxes"], target["labels"],
                    score_thresh=score_thresh,
                )
                ttl = f"{DOMAIN_LABELS[domain]}\nTP={m['tp']} | MISS(FN)={m['fn']} | FP={m['fp']}"
                _draw_detection_axis(ax, imgs_hwc[domain], m, ttl, class_names)
            fig.suptitle(
                f"Stage-1 RGB-Only (@1500) Zero-Shot Detection | [{bucket.upper()}] {stem} "
                f"(GT={len(target['boxes'])})  [Green--: GT | Cyan: TP | Red: MISS(FN) | Orange: FP]",
                fontsize=10.5, fontweight="bold", y=0.99,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            fpath = det_dir / f"scene_{counter:02d}_{bucket}_{stem}.png"
            fig.savefig(fpath, dpi=160)
            plt.close(fig)
            saved_det_by_bucket[bucket].append(fpath)

    # Contact sheets for rapid visual selection.
    overview_paths: Dict[str, str] = {}
    for bucket, paths in saved_det_by_bucket.items():
        ov = _save_contact_sheet(paths, out / f"overview_detections_{bucket}.png", cols=2)
        if ov is not None:
            overview_paths[f"detections_{bucket}"] = str(ov)

    # 2) 12 individual Clean 4-Domain + Small-Object Zoom + 1D Radial PSD panels (6 night + 6 day).
    clean_indices = list(curated.get("night", ())[:6]) + list(curated.get("day", ())[:6])
    for ci, idx in enumerate(clean_indices, start=1):
        tag = "night" if ci <= len(curated.get("night", ())[:6]) else "day"
        stem, imgs_hwc, target = _render_single(idx)
        H, W = imgs_hwc["rgb"].shape[:2]

        # Pick a prominent small/medium object box (prefer bicycle -> person -> smallest car) for zoomed crop.
        crop_box = (W // 3, H // 3, 2 * W // 3, 2 * H // 3)
        if len(target["boxes"]) > 0:
            boxes_np = target["boxes"].numpy()
            labels_np = target["labels"].numpy()
            areas = (boxes_np[:, 2] - boxes_np[:, 0]) * (boxes_np[:, 3] - boxes_np[:, 1])
            best_score = -1e9
            for b, l, a in zip(boxes_np, labels_np, areas):
                if a < 100:
                    continue
                prio = (5.0 if int(l) == 2 else (3.0 if int(l) == 0 else 1.0)) + (2.0 if a < 3200 else 0.0)
                if prio > best_score:
                    best_score = prio
                    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                    half = max(36.0, 0.9 * max(b[2] - b[0], b[3] - b[1]))
                    x1 = max(0, int(cx - half))
                    y1 = max(0, int(cy - half))
                    x2 = min(W, int(cx + half))
                    y2 = min(H, int(cy + half))
                    if x2 - x1 >= 24 and y2 - y1 >= 24:
                        crop_box = (x1, y1, x2, y2)

        fig = plt.figure(figsize=(20, 8.2), dpi=160)
        gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.15])
        x1, y1, x2, y2 = crop_box
        for col, domain in enumerate(DOMAINS):
            ax_top = fig.add_subplot(gs[0, col])
            ax_top.imshow(np.clip(imgs_hwc[domain], 0.0, 1.0))
            ax_top.add_patch(
                patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor="#ffeb3b", facecolor="none")
            )
            ax_top.set_title(DOMAIN_LABELS[domain], fontsize=9.5, fontweight="bold")
            ax_top.axis("off")

            ax_bot = fig.add_subplot(gs[1, col])
            ax_bot.imshow(np.clip(imgs_hwc[domain][y1:y2, x1:x2], 0.0, 1.0))
            ax_bot.set_title("Zoomed ROI (Yellow Box)", fontsize=8.5)
            ax_bot.axis("off")

        # Rightmost column: 1D Radial PSD overlay for this exact scene.
        ax_psd = fig.add_subplot(gs[:, 4])
        for domain in DOMAINS:
            gray_t = torch.from_numpy(imgs_hwc[domain].mean(axis=2)).unsqueeze(0).unsqueeze(0)
            prof, r_axis = compute_radial_log_amp(gray_t, num_bins=48)
            ax_psd.plot(
                r_axis.numpy(), prof[0].numpy(),
                label=DOMAIN_LABELS[domain], color=DOMAIN_COLORS[domain], linewidth=2.0,
            )
        ax_psd.set_title("1D Radial Log-Amplitude PSD", fontsize=9.5, fontweight="bold")
        ax_psd.set_xlabel("Normalized Spatial Frequency r")
        ax_psd.set_ylabel("log(|F(r)|)")
        ax_psd.grid(alpha=0.3)
        ax_psd.legend(fontsize=7.5)

        fig.suptitle(f"Clean 4-Domain Bridge Visual + Zoom + 1D PSD | [{tag.upper()}] {stem}", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        cpath = clean_dir / f"clean_{ci:02d}_{tag}_{stem}.png"
        fig.savefig(cpath, dpi=160)
        plt.close(fig)
        saved_clean.append(cpath)

    ov_clean = _save_contact_sheet(saved_clean, out / "overview_clean_domains.png", cols=2)
    if ov_clean is not None:
        overview_paths["clean_domains"] = str(ov_clean)

    # 3) 10 individual Before (@1500) vs After (best_ir_teacher) Detection Comparison panels on Real IR & Bridges.
    if after_pack is not None:
        ba_indices = list(curated.get("bridge_gain", ())[:6]) + list(curated.get("night", ())[:4])
        for bi, idx in enumerate(ba_indices, start=1):
            stem, imgs_hwc, target = _render_single(idx)
            fig, axes = plt.subplots(2, 4, figsize=(20, 8.8), dpi=160)
            for row_idx, (label_row, pack) in enumerate((("BEFORE (@1500 RGB-only)", before_pack), ("AFTER (best_ir_teacher 12k)", after_pack))):
                for col_idx, domain in enumerate(DOMAINS):
                    pred = pack["predictions"][domain][idx]
                    m = match_detections_tp_fp_fn(
                        pred["boxes"], pred["scores"], pred["labels"],
                        target["boxes"], target["labels"],
                        score_thresh=score_thresh,
                    )
                    ttl = f"{label_row} — {DOMAIN_LABELS[domain]}\nTP={m['tp']} | MISS={m['fn']} | FP={m['fp']}"
                    _draw_detection_axis(axes[row_idx, col_idx], imgs_hwc[domain], m, ttl, class_names)
            fig.suptitle(f"Before vs After Dual-Bridge Adaptation | {stem} (GT={len(target['boxes'])})", fontsize=11, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            bpath = ba_dir / f"ba_{bi:02d}_{stem}.png"
            fig.savefig(bpath, dpi=160)
            plt.close(fig)
            saved_ba.append(bpath)
        ov_ba = _save_contact_sheet(saved_ba, out / "overview_before_after.png", cols=2)
        if ov_ba is not None:
            overview_paths["before_after"] = str(ov_ba)

    return {
        "detections": {k: [str(p) for p in v] for k, v in saved_det_by_bucket.items()},
        "clean_domains": [str(p) for p in saved_clean],
        "before_after": [str(p) for p in saved_ba],
        "overviews": overview_paths,
    }


# ---------------------------------------------------------------------------
# Summary Charts for Steps 1, 2, 3, and 4
# ---------------------------------------------------------------------------

def plot_step1_staircase(
    before_coco: Mapping[str, Mapping[str, float]],
    after_coco: Optional[Mapping[str, Mapping[str, float]]],
    before_errors: Mapping[str, Mapping[str, Any]],
    after_errors: Optional[Mapping[str, Mapping[str, Any]]],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0), dpi=170)
    x = np.arange(len(DOMAINS))
    labels = [DOMAIN_LABELS[d] for d in DOMAINS]

    # Panel 1: AP50 & AP staircase across 4 domains
    ax = axes[0]
    b_ap50 = [before_coco[d]["AP50"] * 100.0 for d in DOMAINS]
    b_ap = [before_coco[d]["AP"] * 100.0 for d in DOMAINS]
    ax.plot(x, b_ap50, "o-", linewidth=2.5, markersize=8, color="#d62728", label="Before @1500 — AP50")
    ax.plot(x, b_ap, "s--", linewidth=2.0, markersize=7, color="#ff7f0e", label="Before @1500 — AP")
    if after_coco is not None:
        a_ap50 = [after_coco[d]["AP50"] * 100.0 for d in DOMAINS]
        a_ap = [after_coco[d]["AP"] * 100.0 for d in DOMAINS]
        ax.plot(x, a_ap50, "o-", linewidth=2.5, markersize=8, color="#1f77b4", label="After Bridge — AP50")
        ax.plot(x, a_ap, "s--", linewidth=2.0, markersize=7, color="#2ca02c", label="After Bridge — AP")
    for xi, v in zip(x, b_ap50):
        ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#d62728", fontweight="bold")
    if after_coco is not None:
        for xi, v in zip(x, a_ap50):
            ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("COCO Score (%)")
    ax.set_title("Step 1: Zero-Shot Staircase vs Adapted AP50 / AP", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Per-class AP50 on @1500
    ax = axes[1]
    width = 0.24
    for ci, cname in enumerate(FLIR_CLASSES):
        vals = [before_coco[d][f"AP50/{cname}"] * 100.0 for d in DOMAINS]
        ax.bar(x + (ci - 1) * width, vals, width=width, label=cname, color=CLASS_COLORS[ci], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("AP50 (%)")
    ax.set_title("Step 1: Per-Class Zero-Shot AP50 (@1500)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 3: Missed objects (FN) & Small-object recall on @1500
    ax = axes[2]
    fns = [before_errors[d]["overall"]["fn"] for d in DOMAINS]
    fps = [before_errors[d]["overall"]["fp"] for d in DOMAINS]
    ax.bar(x - 0.17, fns, width=0.32, label="Missed Objects (FN)", color="#d62728", alpha=0.85)
    ax.bar(x + 0.17, fps, width=0.32, label="False Positives (FP)", color="#ff9800", alpha=0.85)
    for xi, v in zip(x, fns):
        ax.text(xi - 0.17, v + max(fns) * 0.015, str(v), ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Count on FLIR Val (score ≥ 0.35)")
    ax.set_title("Step 1: Missed Objects (FN) & FP Across Domains (@1500)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def plot_step2_summary(step2: Mapping[str, Any], out_dir: Path) -> Dict[str, str]:
    paths: Dict[str, str] = {}

    # 1) 4x4 Distance Heatmaps (PSD L1, Intensity EMD Full, Intensity EMD ROI, ResNet50 FID)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8), dpi=170)
    short_names = ["RGB", "SRD", "IR_GAN", "Real IR"]
    panels = [
        ("rpsd_global_l1", "1D Radial PSD L1 ↓"),
        ("intensity_emd_full", "Intensity EMD (Full) ↓"),
        ("intensity_emd_roi_all", "Intensity EMD (GT Boxes) ↓"),
        ("resnet50_fid", "ResNet-50 FID ↓"),
    ]
    for ax, (key, title) in zip(axes, panels):
        mat = np.array([[step2["matrices"][key][a][b] for b in DOMAINS] for a in DOMAINS], dtype=np.float64)
        im = ax.imshow(mat, cmap="YlOrRd")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
        ax.set_yticklabels(short_names, fontsize=8.5)
        ax.set_title(title, fontweight="bold", fontsize=10)
        vmax = float(mat.max()) if mat.size else 1.0
        for i in range(4):
            for j in range(4):
                fmt = f"{mat[i, j]:.1f}" if key == "resnet50_fid" else f"{mat[i, j]:.3f}"
                txt_col = "white" if mat[i, j] > 0.58 * vmax else "black"
                ax.text(j, i, fmt, ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Step 2: Model-Free 4×4 Domain Distance Matrices (FLIR Val, n=1013)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = out_dir / "step2_distance_heatmaps.png"
    fig.savefig(p1, dpi=170)
    plt.close(fig)
    paths["heatmaps"] = str(p1)

    # 2) Global 1D Radial PSD Curves + Geometric Complementarity Bars
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=170)
    ax = axes[0]
    r_axis = np.linspace(0.0, 1.0, len(step2["rpsd_mean"]["rgb"]))
    for d in DOMAINS:
        mu = np.asarray(step2["rpsd_mean"][d])
        sd = np.asarray(step2["rpsd_std"][d])
        ax.plot(r_axis, mu, label=DOMAIN_LABELS[d], color=DOMAIN_COLORS[d], linewidth=2.3)
        ax.fill_between(r_axis, mu - 0.5 * sd, mu + 0.5 * sd, color=DOMAIN_COLORS[d], alpha=0.12)
    ax.set_title("Global 1D Radial Log-Amplitude Spectrum (Mean ± 0.5 Std)", fontweight="bold")
    ax.set_xlabel("Normalized Radial Frequency r")
    ax.set_ylabel("log(|F(r)|)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    metrics_keys = [
        ("phase_cos_img", "Fourier Phase\nPreservation"),
        ("edge_orient_all", "Edge Orient.\n(All GT)"),
        ("edge_orient_small", "Edge Orient.\n(Small GT)"),
        ("edge_iou_small", "Edge IoU\n(Small GT)"),
        ("ssim_small", "Struct. SSIM\n(Small GT)"),
    ]
    x = np.arange(len(metrics_keys))
    w = 0.25
    for idx, d in enumerate(("srd", "ir_gan", "ir_real")):
        vals = [step2["geometric_fidelity_vs_rgb"][d][k] for k, _ in metrics_keys]
        ax.bar(x + (idx - 1) * w, vals, width=w, label=DOMAIN_LABELS[d], color=DOMAIN_COLORS[d], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_keys], fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Similarity to Source RGB ↑")
    ax.set_title("Geometric & Structural Fidelity vs RGB (Why SRD Complements GAN)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    p2 = out_dir / "step2_rpsd_and_complementarity.png"
    fig.savefig(p2, dpi=170)
    plt.close(fig)
    paths["rpsd_and_complementarity"] = str(p2)
    return paths


def _project_2d(x: np.ndarray, *, method: str, seed: int = 42) -> Tuple[np.ndarray, str]:
    n = len(x)
    if n < 5:
        return np.zeros((n, 2), dtype=np.float32), method
    pca_dim = min(50, x.shape[1], n - 1)
    x_pca = PCA(n_components=pca_dim, random_state=seed).fit_transform(x)
    if method == "tsne":
        perp = min(30, max(5, (n - 1) // 4))
        emb = TSNE(
            n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed,
        ).fit_transform(x_pca)
        return emb, "t-SNE"
    if method == "umap":
        try:
            import umap
            emb = umap.UMAP(n_components=2, n_neighbors=min(25, n - 1), min_dist=0.25, random_state=seed).fit_transform(x_pca)
            return emb, "UMAP"
        except Exception:
            pca2 = PCA(n_components=2, random_state=seed)
            emb = pca2.fit_transform(x)
            var_pct = 100.0 * float(pca2.explained_variance_ratio_.sum())
            return emb, f"PCA (2D, {var_pct:.1f}% var)"
    pca2 = PCA(n_components=2, random_state=seed)
    emb = pca2.fit_transform(x)
    var_pct = 100.0 * float(pca2.explained_variance_ratio_.sum())
    return emb, f"PCA (2D, {var_pct:.1f}% var)"


def plot_step3_feature_visuals(
    before_feats: Mapping[str, Mapping[str, np.ndarray]],
    before_meta: Mapping[str, np.ndarray],
    before_stats: Mapping[str, Any],
    after_feats: Optional[Mapping[str, Mapping[str, np.ndarray]]],
    after_meta: Optional[Mapping[str, np.ndarray]],
    after_stats: Optional[Mapping[str, Any]],
    out_dir: Path,
    *,
    class_names: Sequence[str] = FLIR_CLASSES,
    max_objects_per_domain: int = 500,
    seed: int = 42,
) -> Dict[str, str]:
    """Generate Before-vs-After heatmaps, per-class gap bars, t-SNE (canonical + P3/P4/P5), and UMAP/PCA."""
    paths: Dict[str, str] = {}
    short_names = ["RGB", "SRD", "IR_GAN", "Real IR"]

    # 1) Feature Similarity Heatmaps: Before vs After (Cosine, CKA, MMD^2, PAD)
    rows = 2 if after_stats is not None else 1
    fig, axes = plt.subplots(rows, 4, figsize=(21, 4.7 * rows), dpi=170)
    if rows == 1:
        axes = axes[np.newaxis, :]
    metric_specs = [
        ("paired_cosine", "Paired ROI Cosine ↑", "YlGnBu", False),
        ("linear_cka", "Linear CKA ↑", "YlGnBu", False),
        ("mmd2", "Multi-Kernel MMD² ↓", "YlOrRd", True),
        ("pad", "Proxy A-Distance (PAD) ↓", "YlOrRd", True),
    ]
    model_rows = [("BEFORE (@1500 RGB-only)", before_stats)]
    if after_stats is not None:
        model_rows.append(("AFTER (best_ir_teacher 12k)", after_stats))

    for r_idx, (rlabel, st) in enumerate(model_rows):
        lvl = st["by_level"]["canonical"]
        for c_idx, (mkey, mtitle, cmap, lower_better) in enumerate(metric_specs):
            ax = axes[r_idx, c_idx]
            mat = np.array([[lvl[mkey][a][b] for b in DOMAINS] for a in DOMAINS], dtype=np.float64)
            im = ax.imshow(mat, cmap=cmap)
            ax.set_xticks(range(4))
            ax.set_yticks(range(4))
            ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
            ax.set_yticklabels(short_names, fontsize=8.5)
            ax.set_title(f"{rlabel}\n{mtitle}", fontweight="bold", fontsize=9.5)
            vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
            mid = vmin + 0.58 * (vmax - vmin) if vmax > vmin else vmin
            for i in range(4):
                for j in range(4):
                    txt_col = "white" if mat[i, j] > mid else "black"
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Step 3: FCOS FPN (P3–P5 Canonical ROIAlign 3×3) Feature Alignment — Before vs After", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p_hm = out_dir / "step3_feature_similarity_heatmaps.png"
    fig.savefig(p_hm, dpi=170)
    plt.close(fig)
    paths["feature_heatmaps"] = str(p_hm)

    # 2) Paired Stratified Sampling for 2D projections (same object indices across all 4 domains!)
    rng = np.random.default_rng(seed)

    def _sample_indices(labels: np.ndarray) -> np.ndarray:
        n = len(labels)
        if n <= max_objects_per_domain:
            return np.arange(n)
        chosen = []
        per_cls = max(1, max_objects_per_domain // max(1, len(class_names)))
        for ci in range(len(class_names)):
            pool = np.flatnonzero(labels == ci)
            if len(pool) == 0:
                continue
            take = min(len(pool), per_cls)
            chosen.append(rng.choice(pool, size=take, replace=False))
        idx = np.concatenate(chosen) if chosen else rng.choice(n, size=max_objects_per_domain, replace=False)
        return np.sort(idx)

    def _build_cloud(feats_dict, meta_dict, level: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = _sample_indices(meta_dict["labels"])
        xs, dom_ids, cls_ids = [], [], []
        for di, d in enumerate(DOMAINS):
            xs.append(feats_dict[d][level][idx])
            dom_ids.append(np.full(len(idx), di, dtype=np.int64))
            cls_ids.append(meta_dict["labels"][idx])
        return np.concatenate(xs, axis=0), np.concatenate(dom_ids, axis=0), np.concatenate(cls_ids, axis=0)

    def _plot_projection_pair(method: str, filename: str, level: str = "canonical") -> Path:
        cols = 2 if after_feats is not None else 1
        fig, axes = plt.subplots(2, cols, figsize=(7.5 * cols, 12.2), dpi=170)
        if cols == 1:
            axes = axes[:, np.newaxis]

        entries = [("BEFORE (@1500 RGB-only)", before_feats, before_meta)]
        if after_feats is not None and after_meta is not None:
            entries.append(("AFTER (best_ir_teacher 12k)", after_feats, after_meta))

        method_used = method.upper()
        for c_idx, (title_col, fdict, mdict) in enumerate(entries):
            x_cloud, d_ids, c_ids = _build_cloud(fdict, mdict, level)
            emb, method_used = _project_2d(x_cloud, method=method, seed=seed)

            # Row 0: Colored by Domain (with centroids + bridge arrows!)
            ax_dom = axes[0, c_idx]
            centroids = []
            for di, d in enumerate(DOMAINS):
                m = d_ids == di
                ax_dom.scatter(
                    emb[m, 0], emb[m, 1], s=14, alpha=0.52,
                    color=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d], edgecolors="none",
                )
                cx, cy = float(emb[m, 0].mean()), float(emb[m, 1].mean())
                centroids.append((cx, cy))
                ax_dom.scatter([cx], [cy], s=140, color=DOMAIN_COLORS[d], edgecolors="black", linewidth=1.8, zorder=10, marker="D")
            for k in range(len(centroids) - 1):
                ax_dom.annotate(
                    "", xy=centroids[k + 1], xytext=centroids[k],
                    arrowprops={"arrowstyle": "->", "color": "black", "lw": 2.2, "shrinkA": 6, "shrinkB": 6},
                    zorder=11,
                )
            ax_dom.set_title(f"{title_col} — Colored by Domain ({level.upper()})", fontweight="bold")
            ax_dom.legend(fontsize=8.5, loc="best")
            ax_dom.grid(alpha=0.2)

            # Row 1: Colored by Object Class
            ax_cls = axes[1, c_idx]
            for ci, cname in enumerate(class_names):
                m = c_ids == ci
                ax_cls.scatter(
                    emb[m, 0], emb[m, 1], s=14, alpha=0.55,
                    color=CLASS_COLORS[ci], label=cname, edgecolors="none",
                )
            ax_cls.set_title(f"{title_col} — Colored by Object Class ({level.upper()})", fontweight="bold")
            ax_cls.legend(fontsize=8.5, loc="best")
            ax_cls.grid(alpha=0.2)

        fig.suptitle(
            f"Step 3: FCOS FPN {level.upper()} Object Feature Space ({method_used}) — Domain Bridge & Class Clustering",
            fontsize=12.5, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_p = out_dir / filename
        fig.savefig(out_p, dpi=170)
        plt.close(fig)
        return out_p

    paths["tsne_canonical"] = str(_plot_projection_pair("tsne", "step3_tsne_canonical_domain_and_class.png", "canonical"))
    paths["umap_or_pca_canonical"] = str(_plot_projection_pair("umap", "step3_umap_or_pca_domain_and_class.png", "canonical"))

    # 3) Per-FPN-Level t-SNE (P3, P4, P5 separately — Before vs After)
    rows_l = 2 if after_feats is not None else 1
    fig, axes = plt.subplots(rows_l, 3, figsize=(19, 5.8 * rows_l), dpi=165)
    if rows_l == 1:
        axes = axes[np.newaxis, :]
    entries_l = [("BEFORE (@1500)", before_feats, before_meta)]
    if after_feats is not None and after_meta is not None:
        entries_l.append(("AFTER (best_ir_teacher)", after_feats, after_meta))
    for r_idx, (rlabel, fdict, mdict) in enumerate(entries_l):
        for c_idx, lvl in enumerate(("p3", "p4", "p5")):
            ax = axes[r_idx, c_idx]
            x_cloud, d_ids, _ = _build_cloud(fdict, mdict, lvl)
            emb, _ = _project_2d(x_cloud, method="tsne", seed=seed + c_idx)
            centroids = []
            for di, d in enumerate(DOMAINS):
                m = d_ids == di
                ax.scatter(emb[m, 0], emb[m, 1], s=11, alpha=0.48, color=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d])
                cx, cy = float(emb[m, 0].mean()), float(emb[m, 1].mean())
                centroids.append((cx, cy))
                ax.scatter([cx], [cy], s=110, color=DOMAIN_COLORS[d], edgecolors="black", linewidth=1.6, zorder=10, marker="D")
            for k in range(len(centroids) - 1):
                ax.annotate("", xy=centroids[k + 1], xytext=centroids[k], arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.8})
            ax.set_title(f"{rlabel} — FPN {lvl.upper()}", fontweight="bold")
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle("Step 3: Per-FPN-Level t-SNE Trajectory (P3 Small → P4 Medium → P5 Large)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p_lvl = out_dir / "step3_tsne_per_fpn_level.png"
    fig.savefig(p_lvl, dpi=165)
    plt.close(fig)
    paths["tsne_per_level"] = str(p_lvl)

    # 4) Per-class RGB <-> IR_real vs Bridge Cosine Improvement Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), dpi=170)
    pairs = [("rgb_vs_srd", "RGB↔SRD"), ("rgb_vs_ir_gan", "RGB↔GAN"), ("ir_gan_vs_ir_real", "GAN↔IR"), ("srd_vs_ir_real", "SRD↔IR"), ("rgb_vs_ir_real", "RGB↔IR (Direct)")]
    x = np.arange(len(pairs))
    w = 0.25
    ax = axes[0]
    for ci, cname in enumerate(class_names):
        vals = [before_stats["per_class_canonical"][cname]["paired_cosine"][pk] for pk, _ in pairs]
        ax.bar(x + (ci - 1) * w, vals, width=w, label=cname, color=CLASS_COLORS[ci], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pairs], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Paired ROI Cosine Similarity ↑")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("BEFORE (@1500): Per-Class ROI Cosine Across Pairs", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    if after_stats is not None:
        for ci, cname in enumerate(class_names):
            vals = [after_stats["per_class_canonical"][cname]["paired_cosine"][pk] for pk, _ in pairs]
            ax.bar(x + (ci - 1) * w, vals, width=w, label=cname, color=CLASS_COLORS[ci], alpha=0.88)
        ax.set_title("AFTER (best_ir_teacher): Per-Class ROI Cosine Across Pairs", fontweight="bold")
    else:
        for si, sname in enumerate(("small", "medium", "large")):
            vals = [before_stats["per_scale_canonical"][sname]["paired_cosine"][pk] for pk, _ in pairs]
            ax.bar(x + (si - 1) * w, vals, width=w, label=sname, alpha=0.88)
        ax.set_title("BEFORE (@1500): Per-Scale ROI Cosine Across Pairs", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pairs], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Paired ROI Cosine Similarity ↑")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p_bar = out_dir / "step3_per_class_feature_gap.png"
    fig.savefig(p_bar, dpi=170)
    plt.close(fig)
    paths["per_class_bars"] = str(p_bar)

    return paths


def plot_step4_shock_summary(step4: Mapping[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.4), dpi=170)

    # Panel 1: Pseudo-label Precision / Recall / F1 at score>=0.35 across 4 domains
    ax = axes[0]
    x = np.arange(len(DOMAINS))
    w = 0.25
    precs = [step4["pseudo_label_shock"][d]["box_pseudo_035"]["overall"]["precision"] for d in DOMAINS]
    recs = [step4["pseudo_label_shock"][d]["box_pseudo_035"]["overall"]["recall"] for d in DOMAINS]
    f1s = [step4["pseudo_label_shock"][d]["box_pseudo_035"]["overall"]["f1"] for d in DOMAINS]
    ax.bar(x - w, precs, width=w, label="Precision", color="#1f77b4")
    ax.bar(x, recs, width=w, label="Recall", color="#ff7f0e")
    ax.bar(x + w, f1s, width=w, label="F1", color="#2ca02c")
    for xi, v in zip(x, f1s):
        ax.text(xi + w, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Step 4A: Teacher @1500 Pseudo-Label Quality\n(Note: SRD & IR_GAN also use exact RGB GT!)", fontweight="bold", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Gradient Cosine Alignment with RGB reference (all / backbone / fpn / head)
    ax = axes[1]
    cand_order = [
        ("srd_stage2_actual", "SRD\n(Stage2)"),
        ("ir_gan_stage2_actual", "IR_GAN\n(Stage2)"),
        ("srd_sup_only", "SRD\n(GT only)"),
        ("ir_gan_sup_only", "IR_GAN\n(GT only)"),
        ("ir_real_direct_jump_p2", "Real IR\nJump(P2)"),
        ("ir_real_direct_jump_p3", "Real IR\nJump(P3)"),
        ("ir_real_oracle_gt", "Real IR\n(Oracle GT)"),
    ]
    cx = np.arange(len(cand_order))
    c_all = [step4["gradient_shock"]["candidates"][k]["all"]["cos_mean"] for k, _ in cand_order]
    c_bb = [step4["gradient_shock"]["candidates"][k]["backbone"]["cos_mean"] for k, _ in cand_order]
    c_hd = [step4["gradient_shock"]["candidates"][k]["head"]["cos_mean"] for k, _ in cand_order]
    ax.bar(cx - 0.25, c_all, width=0.25, label="All Params", color="#1f77b4")
    ax.bar(cx, c_bb, width=0.25, label="Backbone (R50)", color="#9467bd")
    ax.bar(cx + 0.25, c_hd, width=0.25, label="Head", color="#ff7f0e")
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xticks(cx)
    ax.set_xticklabels([lbl for _, lbl in cand_order], fontsize=7.8)
    ax.set_ylabel("cos(∇L_RGB, ∇L_step1501) ↑")
    ax.set_title("Step 4B: Gradient Alignment with RGB Reference\n(Near 0 or Negative = Gradient Conflict / Shock)", fontweight="bold", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Gradient Norm Ratio & Negative-Cosine Conflict Rate
    ax = axes[2]
    ratios = [step4["gradient_shock"]["candidates"][k]["all"]["norm_ratio_mean"] for k, _ in cand_order]
    neg_pct = [100.0 * step4["gradient_shock"]["candidates"][k]["all"]["negative_cos_frac"] for k, _ in cand_order]
    bars = ax.bar(cx, ratios, width=0.52, color=["#ff7f0e", "#9467bd", "#ffb74d", "#ce93d8", "#d62728", "#b71c1c", "#607d8b"])
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.1, label="RGB Ref Norm = 1.0")
    for xi, (r, npct) in enumerate(zip(ratios, neg_pct)):
        ax.text(xi, r + max(ratios) * 0.02, f"{r:.2f}×\n(neg:{npct:.0f}%)", ha="center", fontsize=7.2, fontweight="bold")
    ax.set_xticks(cx)
    ax.set_xticklabels([lbl for _, lbl in cand_order], fontsize=7.8)
    ax.set_ylabel("‖∇L_domain‖₂ / ‖∇L_RGB‖₂")
    ax.set_title("Step 4C: Gradient Norm Ratio & Conflict % (cos < 0)", fontweight="bold", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Master End-to-End Orchestrator for Group A (All 4 Steps in One Run)
# ---------------------------------------------------------------------------

def run_full_bridge_proof_suite(
    *,
    data_root: str,
    gan_weights: str,
    output_dir: str | Path,
    adapted_checkpoint: Optional[str] = None,
    stage1_checkpoint: Optional[str] = None,
    stage1_iters: int = 1500,
    total_iters_schedule: int = 12000,
    train_batch_size: int = 4,
    eval_batch_size: int = 8,
    workers: int = 0,
    device: str = "cuda",
    max_val_images: Optional[int] = None,
    shock_batches: int = 30,
    n_night: int = 10,
    n_day: int = 10,
    n_bridge_gain: int = 10,
    seed: int = 42,
    weights: Optional[str] = "DEFAULT",
    pretrained_backbone: bool = False,
    pretrained_resnet_fid: bool = True,
    compute_coco: bool = True,
    min_sizes: Optional[Tuple[int, ...]] = None,
    max_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute Steps 1, 2, 3, and 4 end-to-end and write full JSON + PNG reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    # --- STEP 1A: Train (or load) canonical Stage-1 RGB-only checkpoint (@1500) ---
    if stage1_checkpoint and Path(stage1_checkpoint).is_file():
        s1_ckpt_path = Path(stage1_checkpoint)
        s1_train_summary = {"checkpoint": str(s1_ckpt_path), "reused_existing": True}
        logger.info("Reusing existing Stage-1 checkpoint: %s", s1_ckpt_path)
    else:
        s1_ckpt_path, s1_train_summary = train_canonical_stage1_rgb(
            data_root=data_root,
            gan_weights=gan_weights,
            output_dir=out,
            stage1_iters=stage1_iters,
            total_iters=total_iters_schedule,
            batch_size=train_batch_size,
            eval_batch_size=min(eval_batch_size, 4),
            workers=workers,
            device=str(dev),
            eval_every=max(1, min(500, stage1_iters)),
            seed=seed,
            weights=weights,
            pretrained_backbone=pretrained_backbone,
            min_sizes=min_sizes,
            max_size=max_size,
        )

    # --- Prepare Disjoint SRD Bridge (fixed letterbox) + Frozen F-LSeSim GAN + Paired Val ---
    srd_bridge, ir_stats = fit_disjoint_srd_bridge(data_root, device=dev)
    gan_translator = load_gan_translator(gan_weights, dev)
    synthesizer = FourDomainSynthesizer(srd_bridge, gan_translator, device=dev, base_seed=2026)

    val_dataset = PairedFLIRValDataset(data_root, split="validation", max_images=max_val_images)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=int(eval_batch_size),
        shuffle=False,
        num_workers=int(workers),
        collate_fn=paired_val_collate,
        pin_memory=(dev.type == "cuda"),
    )
    logger.info("Paired FLIR validation ready: %d aligned scenes across 4 domains", len(val_dataset))

    # --- STEP 2: Model-Free Image, Spectral, Distribution & Geometric Analysis ---
    logger.info("=== Running Step 2: Model-Free Image / Spectral / Geometry Similarity ===")
    step2 = run_step2_image_spectral_geometry_analysis(
        val_loader,
        synthesizer,
        device=dev,
        pretrained_resnet_fid=pretrained_resnet_fid,
    )
    step2_plots = plot_step2_summary(step2, out)

    # --- STEP 1B + STEP 3 (BEFORE @1500): Single-pass 4-domain detections & FPN ROIs ---
    logger.info("=== Running Step 1B + Step 3 (BEFORE @1500) ===")
    s1_ckpt = torch.load(str(s1_ckpt_path), map_location="cpu", weights_only=False)
    before_key = "rgb_teacher" if s1_ckpt.get("rgb_teacher") is not None else "student"
    before_model, class_names = _build_model_from_checkpoint(
        s1_ckpt, dev, score_thresh=0.05, model_key=before_key, checkpoint_path=str(s1_ckpt_path)
    )
    before_pack = collect_model_4domain_predictions_and_features(
        before_model, val_loader, synthesizer, device=dev, class_names=class_names, compute_coco=compute_coco
    )
    before_feat_stats = analyze_feature_space(
        before_pack["features"], before_pack["roi_meta"], class_names=class_names, seed=seed
    )
    del before_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # --- STEP 1B + STEP 3 (AFTER best_ir_teacher, if provided) ---
    after_pack = None
    after_feat_stats = None
    if adapted_checkpoint and Path(adapted_checkpoint).is_file():
        logger.info("=== Running Step 1B + Step 3 (AFTER best_ir_teacher: %s) ===", adapted_checkpoint)
        a_ckpt = torch.load(str(adapted_checkpoint), map_location="cpu", weights_only=False)
        after_key = "ir_teacher" if a_ckpt.get("ir_teacher") is not None else "student"
        after_model, _ = _build_model_from_checkpoint(
            a_ckpt, dev, score_thresh=0.05, model_key=after_key, checkpoint_path=str(adapted_checkpoint)
        )
        after_pack = collect_model_4domain_predictions_and_features(
            after_model, val_loader, synthesizer, device=dev, class_names=class_names, compute_coco=compute_coco
        )
        after_feat_stats = analyze_feature_space(
            after_pack["features"], after_pack["roi_meta"], class_names=class_names, seed=seed
        )
        del after_model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # --- STEP 1C & STEP 3 PLOTS + 30 Detection & 12 Clean/Zoom High-Res Figures ---
    curated = select_curated_scenes(
        before_pack["per_image_errors"],
        step2["scene_brightness"],
        n_night=n_night,
        n_day=n_day,
        n_bridge_gain=n_bridge_gain,
    )
    viz_manifest = save_curated_visualizations(
        val_dataset,
        synthesizer,
        before_pack,
        after_pack,
        curated,
        output_dir=out,
        class_names=class_names,
    )
    step1_plot = None
    if compute_coco:
        step1_plot = str(
            plot_step1_staircase(
                before_pack["coco"],
                None if after_pack is None else after_pack["coco"],
                before_pack["errors"],
                None if after_pack is None else after_pack["errors"],
                out / "step1_detection_staircase.png",
            )
        )
    step3_plots = plot_step3_feature_visuals(
        before_pack["features"],
        before_pack["roi_meta"],
        before_feat_stats,
        None if after_pack is None else after_pack["features"],
        None if after_pack is None else after_pack["roi_meta"],
        after_feat_stats,
        out,
        class_names=class_names,
        seed=seed,
    )
    # Extract summary dicts and release heavy feature/prediction arrays before Step 4.
    before_coco_out = before_pack["coco"]
    before_errors_out = before_pack["errors"]
    after_coco_out = None if after_pack is None else after_pack["coco"]
    after_errors_out = None if after_pack is None else after_pack["errors"]
    del before_pack, after_pack
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # --- STEP 4: Instantaneous Transition Shock Audit at step 1500 -> 1501 ---
    logger.info("=== Running Step 4: Instantaneous Transition Shock Audit (@1500 -> 1501) ===")
    shock_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=min(int(train_batch_size), len(val_dataset)),
        shuffle=False,
        num_workers=int(workers),
        collate_fn=paired_val_collate,
        pin_memory=(dev.type == "cuda"),
    )
    step4 = run_step4_transition_shock_audit(
        s1_ckpt_path,
        shock_loader,
        synthesizer,
        device=dev,
        num_batches=shock_batches,
        seed=seed,
    )
    step4_plot = str(plot_step4_shock_summary(step4, out / "step4_transition_shock.png"))

    # --- Master Report JSON (compact, clean, no raw brightness arrays) ---
    step2_clean = {k: v for k, v in step2.items() if k != "scene_brightness"}
    report = {
        "num_val_scenes": len(val_dataset),
        "srd_target_ir_stats": {
            "num_images": ir_stats.num_images,
            "num_bins": ir_stats.num_bins,
            "img_mean_mu": ir_stats.img_mean_mu,
            "img_mean_std": ir_stats.img_mean_std,
            "img_std_mu": ir_stats.img_std_mu,
            "img_std_std": ir_stats.img_std_std,
        },
        "step1_stage1_training": s1_train_summary,
        "step1_detection_before": {
            "model_key": before_key,
            "coco": before_coco_out,
            "errors": before_errors_out,
        },
        "step1_detection_after": (
            None
            if after_coco_out is None
            else {
                "checkpoint": str(adapted_checkpoint),
                "coco": after_coco_out,
                "errors": after_errors_out,
            }
        ),
        "step2_image_spectral_geometry": step2_clean,
        "step3_feature_space_before": before_feat_stats,
        "step3_feature_space_after": after_feat_stats,
        "step4_transition_shock": step4,
        "curated_scene_stems": {
            k: [val_dataset.stems[i] for i in idxs] for k, idxs in curated.items()
        },
        "plots": {
            "step1_staircase": step1_plot,
            "step2": step2_plots,
            "step3": step3_plots,
            "step4": step4_plot,
            "visualizations": viz_manifest,
        },
    }
    report_path = out / "bridge_proof_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved complete 4-step proof report -> %s", report_path)
    return report


__all__ = [
    "DOMAINS",
    "DOMAIN_LABELS",
    "FourDomainSynthesizer",
    "PairedFLIRValDataset",
    "analyze_feature_space",
    "collect_model_4domain_predictions_and_features",
    "compute_linear_cka",
    "compute_multikernel_mmd2",
    "compute_proxy_a_distance",
    "fit_disjoint_srd_bridge",
    "match_detections_tp_fp_fn",
    "run_full_bridge_proof_suite",
    "run_step2_image_spectral_geometry_analysis",
    "run_step4_transition_shock_audit",
    "select_curated_scenes",
    "summarize_error_counts",
    "train_canonical_stage1_rgb",
]
