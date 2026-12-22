"""Evaluate a D3T FCOS checkpoint with the official COCO detection metric."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from config import EvalLoaderConfig, FCOSModelConfig, TrainingConfig
from data import (
    FLIRIRValDataset,
    FLIRRGBDataset,
    KAISTIRValDataset,
    KAISTRGBDataset,
    detection_collate,
)
from data.dataloaders import build_loader
from models.fcos_models import build_fcos_model


logger = logging.getLogger(__name__)


def _xyxy_to_xywh(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = (float(value) for value in box)
    return [x1, y1, x2 - x1, y2 - y1]


def build_coco_inputs(predictions, targets, class_names: Sequence[str]):
    """Convert zero-based FLIR tensors into one-based COCO dictionaries."""

    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must contain the same images")
    categories = [
        {"id": index + 1, "name": name}
        for index, name in enumerate(class_names)
    ]
    images = [{"id": index + 1} for index in range(len(targets))]
    annotations = []
    detections = []
    annotation_id = 1

    for image_index, (prediction, target) in enumerate(
        zip(predictions, targets), start=1
    ):
        for box, label in zip(target["boxes"], target["labels"]):
            category_id = int(label) + 1
            if not 1 <= category_id <= len(categories):
                raise ValueError("target label is outside the configured class range")
            xywh = _xyxy_to_xywh(box.tolist())
            annotations.append({
                "id": annotation_id,
                "image_id": image_index,
                "category_id": category_id,
                "bbox": xywh,
                "area": xywh[2] * xywh[3],
                "iscrowd": 0,
            })
            annotation_id += 1

        for box, score, label in zip(
            prediction["boxes"], prediction["scores"], prediction["labels"]
        ):
            category_id = int(label) + 1
            if not 1 <= category_id <= len(categories):
                raise ValueError("prediction label is outside the configured class range")
            detections.append({
                "image_id": image_index,
                "category_id": category_id,
                "bbox": _xyxy_to_xywh(box.tolist()),
                "score": float(score),
            })

    dataset = {
        "info": {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    return dataset, detections


def _mean_valid(values: np.ndarray) -> float:
    valid = values[values > -1]
    return float(valid.mean()) if valid.size else float("nan")


def summarize_coco_eval(coco_eval, class_names: Sequence[str]) -> dict[str, float]:
    """Return standard COCO summary metrics plus AP for each category."""

    stat_names = (
        "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
        "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
    )
    metrics = {
        name: float(coco_eval.stats[index])
        for index, name in enumerate(stat_names)
    }
    precision = coco_eval.eval["precision"]  # [IoU, recall, class, area, maxDet]
    area_index = list(coco_eval.params.areaRngLbl).index("all")
    max_det_index = len(coco_eval.params.maxDets) - 1
    iou_thresholds = np.asarray(coco_eval.params.iouThrs)

    for class_index, class_name in enumerate(class_names):
        class_precision = precision[:, :, class_index, area_index, max_det_index]
        metrics[f"AP/{class_name}"] = _mean_valid(class_precision)
        for threshold, label in ((0.5, "AP50"), (0.75, "AP75")):
            matches = np.flatnonzero(np.isclose(iou_thresholds, threshold))
            metrics[f"{label}/{class_name}"] = (
                _mean_valid(class_precision[matches[0]])
                if matches.size
                else float("nan")
            )
    return metrics


MODEL_KEYS = ("student", "ir_teacher", "rgb_teacher")
MODEL_KEY_GROUPS = {
    "teachers": ("ir_teacher", "rgb_teacher"),
    "all": ("student", "ir_teacher", "rgb_teacher"),
}


def _build_model_from_checkpoint(
    checkpoint: dict,
    device: torch.device,
    score_thresh: float,
    model_key: str,
    *,
    checkpoint_path: str = "",
):
    if model_key not in MODEL_KEYS:
        raise ValueError(
            f"Unsupported model_key {model_key!r}; expected one of {MODEL_KEYS}"
        )
    state_dict = checkpoint.get(model_key)
    if state_dict is None:
        source = f" {checkpoint_path!r}" if checkpoint_path else ""
        raise ValueError(f"Checkpoint{source} does not contain '{model_key}' weights")
    metadata = checkpoint["metadata"]
    # Keep existing checkpoints readable alongside the compact model-only format.
    saved_model = metadata.get("model", metadata.get("config", {}).get("model", {}))
    model_config = FCOSModelConfig(**{
        **saved_model,
        "weights": None,
        "pretrained_backbone": False,
        "score_thresh": score_thresh,
        "detections_per_img": 100,
    })
    config = TrainingConfig(
        model=model_config,
        device=str(device),
    )
    model = build_fcos_model(config)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, model_config.class_names


def _load_checkpoint_model(
    checkpoint_path: str,
    device: torch.device,
    score_thresh: float,
    model_key: str = "student",
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return _build_model_from_checkpoint(
        checkpoint,
        device,
        score_thresh,
        model_key,
        checkpoint_path=checkpoint_path,
    )


def _build_loader(
    data_root: str,
    domain: str,
    batch_size: int,
    workers: int,
    device,
    *,
    dataset: str = "flir",
    annotation_root: str | None = None,
    split_dir: str | None = None,
    include_empty_val: bool = False,
    include_cyclist: bool = True,
    ignore_heavy_occlusion: bool = True,
):
    if dataset == "kaist":
        if domain == "ir":
            val_dataset = KAISTIRValDataset(
                data_root,
                split="validation",
                annotation_root=annotation_root,
                split_dir=split_dir,
                include_cyclist=include_cyclist,
                ignore_heavy_occlusion=ignore_heavy_occlusion,
                nonempty_only=not include_empty_val,
            )
        else:
            val_dataset = KAISTRGBDataset(
                data_root,
                split="validation",
                annotation_root=annotation_root,
                split_dir=split_dir,
                include_cyclist=include_cyclist,
                ignore_heavy_occlusion=ignore_heavy_occlusion,
                nonempty_only=not include_empty_val,
            )
    else:
        if domain == "ir":
            val_dataset = FLIRIRValDataset(data_root, split="validation")
        else:
            val_dataset = FLIRRGBDataset(data_root, split="validation")
    settings = EvalLoaderConfig(batch_size=batch_size, num_workers=workers)
    return build_loader(val_dataset, settings, collate_fn=detection_collate, device=device,
                        shuffle=False, drop_last=False,
                        generator=torch.Generator().manual_seed(settings.seed))


def _collect(model, loader, device: torch.device):
    predictions = []
    targets = []
    with torch.inference_mode():
        for batch_index, (images, batch_targets, sample_ids) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            output = model(images, sample_ids=sample_ids)
            predictions.extend(
                {key: value.detach().cpu() for key, value in item.items()}
                for item in output
            )
            targets.extend(
                {
                    key: value.detach().cpu()
                    for key, value in item.items()
                    if isinstance(value, torch.Tensor)
                }
                for item in batch_targets
            )
            if batch_index % 50 == 0:
                logger.info("Evaluated %d/%d batches", batch_index, len(loader))
    return predictions, targets


def _evaluate_loaded_model(
    model,
    class_names: Sequence[str],
    loader,
    device: torch.device,
    *,
    coco_cls,
    coco_eval_cls,
    model_key: str,
) -> dict[str, float]:
    predictions, targets = _collect(model, loader, device)
    dataset, detections = build_coco_inputs(predictions, targets, class_names)

    coco_gt = coco_cls()
    coco_gt.dataset = dataset
    coco_gt.createIndex()
    if detections:
        coco_dt = coco_gt.loadRes(detections)
    else:
        coco_dt = coco_cls()
        coco_dt.dataset = {
            "images": dataset["images"],
            "categories": dataset["categories"],
            "annotations": [],
        }
        coco_dt.createIndex()
    coco_eval = coco_eval_cls(coco_gt, coco_dt, "bbox")
    coco_eval.params.catIds = list(range(1, len(class_names) + 1))
    coco_eval.params.imgIds = list(range(1, len(targets) + 1))
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    metrics = summarize_coco_eval(coco_eval, class_names)

    print(f"\nPer-class COCO metrics ({model_key})")
    for class_name in class_names:
        print(
            f"{class_name:>10}: "
            f"AP={metrics[f'AP/{class_name}']:.4f}  "
            f"AP50={metrics[f'AP50/{class_name}']:.4f}  "
            f"AP75={metrics[f'AP75/{class_name}']:.4f}"
        )
    return metrics


def _print_comparison_table(
    all_metrics: dict[str, dict[str, float]],
    class_names: Sequence[str],
) -> None:
    print("\nSummary comparison")
    class_headers = "  ".join(f"{name:>8}" for name in class_names)
    print(f"{'model':>12}  {'AP':>6}  {'AP50':>6}  {'AP75':>6}  |  {class_headers} (AP50)")
    for key, metrics in all_metrics.items():
        class_values = "  ".join(f"{metrics[f'AP50/{name}']:8.4f}" for name in class_names)
        print(
            f"{key:>12}  {metrics['AP']:6.4f}  {metrics['AP50']:6.4f}  "
            f"{metrics['AP75']:6.4f}  |  {class_values}"
        )


def evaluate(args) -> dict:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError(
            "COCO evaluation requires pycocotools; install it with "
            "'pip install pycocotools' inside the training environment"
        ) from error

    device = torch.device(args.device)
    model_key = getattr(args, "model_key", "student")
    dataset_name = getattr(args, "dataset", "flir")
    loader_kwargs = {}
    if dataset_name != "flir":
        loader_kwargs = {
            "dataset": dataset_name,
            "annotation_root": getattr(args, "annotation_root", None),
            "split_dir": getattr(args, "split_dir", None),
            "include_empty_val": getattr(args, "include_empty_val", False),
            "include_cyclist": not getattr(args, "no_cyclist_as_person", False),
            "ignore_heavy_occlusion": not getattr(args, "keep_heavy_occlusion", False),
        }
    loader = _build_loader(
        args.data_root, args.domain, args.batch_size, args.workers, device, **loader_kwargs
    )

    if model_key in MODEL_KEYS:
        model, class_names = _load_checkpoint_model(
            args.checkpoint, device, args.score_thresh, model_key=model_key
        )
        logger.info(
            "COCO evaluation: checkpoint=%s model_key=%s domain=%s images=%d device=%s",
            args.checkpoint, model_key, args.domain.upper(), len(loader.dataset), device,
        )
        result = _evaluate_loaded_model(
            model,
            class_names,
            loader,
            device,
            coco_cls=COCO,
            coco_eval_cls=COCOeval,
            model_key=model_key,
        )
    elif model_key in MODEL_KEY_GROUPS:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        step = checkpoint.get("global_step", "?")
        requested_keys = MODEL_KEY_GROUPS[model_key]
        available_keys = [key for key in requested_keys if checkpoint.get(key) is not None]
        if not available_keys:
            raise ValueError(
                f"Checkpoint {args.checkpoint!r} contains none of {requested_keys}"
            )
        for skipped in requested_keys:
            if skipped not in available_keys:
                logger.warning("Skipping %s: not present in %s", skipped, args.checkpoint)
        result = {}
        class_names = ()
        for key in available_keys:
            print(f"\n========== Evaluating {key} (step={step}) ==========")
            logger.info(
                "COCO evaluation: checkpoint=%s model_key=%s step=%s domain=%s images=%d device=%s",
                args.checkpoint, key, step, args.domain.upper(), len(loader.dataset), device,
            )
            model, class_names = _build_model_from_checkpoint(
                checkpoint,
                device,
                args.score_thresh,
                key,
                checkpoint_path=args.checkpoint,
            )
            result[key] = _evaluate_loaded_model(
                model,
                class_names,
                loader,
                device,
                coco_cls=COCO,
                coco_eval_cls=COCOeval,
                model_key=key,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        _print_comparison_table(result, class_names)
    else:
        raise ValueError(
            f"Unsupported model_key {model_key!r}; expected one of "
            f"{(*MODEL_KEYS, *MODEL_KEY_GROUPS)}"
        )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        logger.info("Metrics saved -> %s", output_path)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a D3T FCOS checkpoint with official COCO bbox metrics"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", "--data_root", dest="data_root", required=True)
    parser.add_argument("--dataset", choices=("flir", "kaist"), default="flir")
    parser.add_argument(
        "--annotation-root", "--annotation_root", dest="annotation_root", default=None,
        help="Optional KAIST annotation directory (e.g., AR-CNN KAIST-Paired .txt or Kaggle XML)",
    )
    parser.add_argument(
        "--split-dir", "--split_dir", dest="split_dir", default=None,
        help="Optional directory containing KAIST split files (defaults to splits/ inside --annotation-root or --data-root)",
    )
    parser.add_argument(
        "--include-empty-val", action="store_true", default=False,
        help="Evaluate on all 2,252 KAIST test images instead of D3T's non-empty subset (~1,216)",
    )
    parser.add_argument(
        "--no-cyclist-as-person", action="store_true", default=False,
        help="Do not map KAIST 'cyclist' labels to 'person'",
    )
    parser.add_argument(
        "--keep-heavy-occlusion", action="store_true", default=False,
        help="Keep KAIST person boxes with occlusion == 2",
    )
    parser.add_argument("--domain", choices=("ir", "rgb"), default="ir")
    parser.add_argument(
        "--model-key",
        "--model_key",
        dest="model_key",
        choices=(*MODEL_KEYS, *MODEL_KEY_GROUPS),
        default="student",
        help="Checkpoint weights to evaluate: student, ir_teacher, rgb_teacher, teachers, or all",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=0.001,
        help="Low threshold preserves candidates needed by COCO AP ranking",
    )
    parser.add_argument("--output", default=None, help="Optional metrics JSON path")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    evaluate(parse_args())
