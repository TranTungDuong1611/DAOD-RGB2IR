"""Kaggle-only orchestration around the canonical CLI and evaluator."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch


def make_training_args(settings):
    from example_flir import parse_args

    argv = ["--data_root", str(settings["data_root"]), "--output_dir", str(settings["output_dir"])]
    options = {
        "dataset": "--dataset",
        "annotation_root": "--annotation-root",
        "split_dir": "--split-dir",
        "total_iters": "--total_iters",
        "batch_size": "--batch_size",
        "eval_batch_size": "--eval_batch_size",
        "workers": "--workers",
        "weights": "--weights",
        "device": "--device",
        "teacher_mode": "--teacher-mode",
        "workflow": "--workflow",
        "eval_every": "--eval_every",
        "log_interval": "--log_interval",
        "intermediate_domain": "--intermediate-domain",
        "clahe_clip_limit": "--clahe-clip-limit",
        "clahe_tile_grid_size": "--clahe-tile-grid-size",
        "clahe_strength": "--clahe-strength",
        "bezier_prob": "--bezier-prob",
        "bezier_invert_prob": "--bezier-invert-prob",
        "domain_sampling": "--domain-sampling",
        "color_consistency_weight": "--color-consistency-weight",
        "gan_feature_consistency_weight": "--gan-feature-consistency-weight",
        "feature_consistency_stage5_scale": "--feature-consistency-stage5-scale",
        "color_consistency_levels": "--color-consistency-levels",
        "color_consistency_level_weights": "--color-consistency-level-weights",
        "color_consistency_assignment": "--color-consistency-assignment",
        "color_consistency_canonical_scale": "--color-consistency-canonical-scale",
        "color_consistency_grid_size": "--color-consistency-grid-size",
        "color_consistency_metric": "--color-consistency-metric",
        "blur_prob": "--blur-prob",
        "brightness_prob": "--brightness-prob",
        "contrast_prob": "--contrast-prob",
        "mic_prob": "--mic-prob",
        "mic_patch_size": "--mic-patch-size",
        "mic_mask_ratio": "--mic-mask-ratio",
        "gan_weights": "--gan-weights",
        "bridge_ratios": "--bridge-ratios",
        "bridge_phase_fractions": "--bridge-phase-fractions",
        "bridge_source_sup_weight": "--bridge-source-sup-weight",
        "bridge_saga_student_alphas": "--bridge-saga-student-alphas",
        "bridge_saga_teacher_alphas": "--bridge-saga-teacher-alphas",
        "bridge_saga_teachers": "--bridge-saga-teachers",
        "bridge_ir_real_rgb_weights": "--bridge-ir-real-rgb-weights",
        "bridge_inter_privileged_rgb_weights": "--bridge-inter-privileged-rgb-weights",
        "bridge_ir_gan_privileged_rgb_weights": "--bridge-ir-gan-privileged-rgb-weights",
        "resume": "--resume",
        "lr": "--lr",
        "lr_decay_start_fraction": "--lr-decay-start-fraction",
        "min_lr_ratio": "--min-lr-ratio",
        "min_sizes": "--min-sizes",
        "max_size": "--max_size",
        "center_sampling_radius": "--center_sampling_radius",
        "sup_box_loss_type": "--sup-box-loss-type",
        "kd_class_balance_share": "--kd-class-balance-share",
        "kd_class_min_hm_scales": "--kd-class-min-hm-scales",
        "rgb_rfs_threshold": "--rgb-rfs-threshold",
        "phase1_end": "--phase1-end",
        "phase2_end": "--phase2-end",
        "phase3_end": "--phase3-end",
        "phase2_rgb_ratio": "--phase2-rgb-ratio",
        "phase3_rgb_ratio": "--phase3-rgb-ratio",
        "phase4_rgb_ratio": "--phase4-rgb-ratio",
    }
    for key, flag in options.items():
        value = settings.get(key)
        if value is not None:
            argv.append(flag)
            if key == "bridge_ratios" and not isinstance(value, str):
                argv.append(",".join(":".join(str(weight) for weight in row) for row in value))
            elif isinstance(value, (tuple, list)):
                argv.extend(str(item) for item in value)
            else:
                argv.append(str(value))
    if settings.get("eval_pseudo_labels", False):
        argv.append("--eval-pseudo-labels")
    if settings.get("kaist_include_empty_val", False):
        argv.append("--kaist-include-empty-val")
    if settings.get("kaist_no_cyclist", False):
        argv.append("--kaist-no-cyclist")
    if settings.get("kaist_keep_heavy_occlusion", False):
        argv.append("--kaist-keep-heavy-occlusion")
    return parse_args(argv)


def make_eval_args(settings, checkpoint, output_path, *, domain="ir", model_key=None):
    from evaluate_coco import parse_args

    resolved_model_key = str(
        settings.get("eval_model_key", "all") if model_key is None else model_key
    )
    argv = [
        "--checkpoint", str(checkpoint),
        "--data-root", str(settings["data_root"]),
        "--domain", str(domain),
        "--model-key", resolved_model_key,
        "--batch-size", str(settings["eval_batch_size"]),
        "--workers", str(settings["workers"]),
        "--device", str(settings["device"]),
        "--output", str(output_path),
    ]
    dataset = settings.get("dataset")
    if dataset is not None:
        argv.extend(["--dataset", str(dataset)])
    if settings.get("annotation_root") is not None:
        argv.extend(["--annotation-root", str(settings["annotation_root"])])
    if settings.get("split_dir") is not None:
        argv.extend(["--split-dir", str(settings["split_dir"])])
    if settings.get("kaist_include_empty_val", False):
        argv.append("--include-empty-val")
    if settings.get("kaist_no_cyclist", False):
        argv.append("--no-cyclist-as-person")
    if settings.get("kaist_keep_heavy_occlusion", False):
        argv.append("--keep-heavy-occlusion")
    return parse_args(argv)


@contextmanager
def teacher_threshold_overrides(settings):
    """Apply notebook-only teacher (top_ratio, min_hm) schedules without modifying core code."""
    rgb_override = settings.get("rgb_teacher_thresholds") if settings else None
    ir_override = settings.get("ir_teacher_thresholds") if settings else None
    if rgb_override is None and ir_override is None:
        yield
        return

    from config import TeacherSchedule
    import example_flir

    original = example_flir.build_training_config

    def _override_schedule(base, override):
        if override is None:
            return base
        return TeacherSchedule(
            phase1=tuple(override.get("phase1", base.phase1)),
            phase2=tuple(override.get("phase2", base.phase2)),
            phase3=tuple(override.get("phase3", base.phase3)),
            phase4=tuple(override.get("phase4", base.phase4)),
        )

    def _wrapped_build_training_config(args):
        cfg = original(args)
        cfg.distill.rgb_teacher = _override_schedule(cfg.distill.rgb_teacher, rgb_override)
        cfg.distill.ir_teacher = _override_schedule(cfg.distill.ir_teacher, ir_override)
        return cfg

    example_flir.build_training_config = _wrapped_build_training_config
    try:
        yield
    finally:
        example_flir.build_training_config = original


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _kaggle_input_hints():
    kaggle_in = Path("/kaggle/input")
    if not kaggle_in.is_dir():
        return ""
    found = []
    for candidate in sorted(kaggle_in.rglob("*.pth"))[:20]:
        found.append(str(candidate))
    if not found:
        return ""
    return "\nDetected .pth paths under /kaggle/input:\n  - " + "\n  - ".join(found)


def _kaggle_dir_hints():
    kaggle_in = Path("/kaggle/input")
    if not kaggle_in.is_dir():
        return ""
    dirs = []
    for child in sorted(kaggle_in.iterdir()):
        if not child.is_dir():
            continue
        dirs.append(str(child))
        if child.name == "datasets":
            for owner in sorted(child.iterdir()):
                if owner.is_dir():
                    for ds in sorted(owner.iterdir()):
                        if ds.is_dir():
                            dirs.append(str(ds))
    if not dirs:
        return ""
    return "\nDetected dataset directories under /kaggle/input:\n  - " + "\n  - ".join(dirs[:25])


def validate_dataset(
    data_root,
    batch_size,
    *,
    dataset="flir",
    annotation_root=None,
    split_dir=None,
    kaist_eval_nonempty_only=True,
    kaist_include_cyclist=True,
    kaist_ignore_heavy_occlusion=True,
):
    from configs.data import DataConfig
    from data.dataloaders import (
        _make_ir_train_dataset,
        _make_ir_val_dataset,
        _make_rgb_dataset,
        disjoint_train_stems,
    )

    root = Path(data_root)
    data_cfg = DataConfig(
        root=str(root),
        dataset=dataset,
        annotation_root=annotation_root,
        split_dir=split_dir,
        kaist_eval_nonempty_only=kaist_eval_nonempty_only,
        kaist_include_cyclist=kaist_include_cyclist,
        kaist_ignore_heavy_occlusion=kaist_ignore_heavy_occlusion,
    )
    if data_cfg.dataset == "flir":
        for directory in ("JPEGImages", "Annotations"):
            if not (root / directory).is_dir():
                raise FileNotFoundError(
                    f"Missing {directory} at {root}; attach the FLIR dataset and check data_root"
                )
    elif not root.is_dir():
        raise FileNotFoundError(
            f"Missing KAIST data_root at {root}; attach adlteam/kaist-dataset and check data_root"
            + _kaggle_dir_hints()
        )
    if data_cfg.dataset == "kaist" and data_cfg.annotation_root is not None:
        ann_path = Path(data_cfg.annotation_root)
        if not ann_path.is_dir():
            raise FileNotFoundError(
                f"Missing KAIST annotation_root at {ann_path}; attach your kaist-paired dataset and check annotation_root"
                + _kaggle_dir_hints()
            )

    source_stems, target_stems = disjoint_train_stems(data_cfg)
    rgb = _make_rgb_dataset(data_cfg, split="train", stems=source_stems)
    ir = _make_ir_train_dataset(data_cfg, split="train", stems=target_stems)
    validation = _make_ir_val_dataset(data_cfg, split="validation")
    if len(rgb) < batch_size or len(ir) < batch_size or not len(validation):
        raise ValueError(
            f"Dataset too small/empty for drop_last training: "
            f"RGB={len(rgb)}, IR={len(ir)}, IR val={len(validation)}, batch={batch_size}"
        )
    if data_cfg.dataset == "flir":
        missing = [
            str(root / "Annotations" / f"{stem}.xml")
            for stem in rgb.stems
            if not (root / "Annotations" / f"{stem}.xml").is_file()
        ]
    else:
        missing = [
            stem
            for stem in rgb.stems
            if rgb.annotation_paths.get(stem) is None
            or not rgb.annotation_paths[stem].is_file()
        ]
    if missing:
        raise FileNotFoundError(f"Missing RGB source annotation(s), first: {missing[:5]}")
    return {"rgb_train": len(rgb), "ir_train": len(ir), "ir_validation": len(validation)}


def preflight(args, manifest=None):
    """Check dependencies, dataset, F-LSeSim generator, and initial FCOS weights."""
    from dataclasses import asdict

    import cv2
    from pycocotools.coco import COCO  # noqa: F401
    import torchvision
    from torchvision.ops import nms

    from example_flir import build_training_config
    from randommono_clahe_bezier import require_clahe
    from training.gan_bridge import is_valid_gan_checkpoint_path, load_gan_translator

    config = build_training_config(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. In Kaggle select Settings > Accelerator > GPU, then restart and Run All."
        )
    box = torch.tensor([[0.0, 0.0, 8.0, 8.0]], device=device)
    nms(box, torch.ones(1, device=device), 0.5)
    counts = validate_dataset(
        args.data_root,
        args.batch_size,
        dataset=config.data.dataset,
        annotation_root=config.data.annotation_root,
        split_dir=config.data.split_dir,
        kaist_eval_nonempty_only=config.data.kaist_eval_nonempty_only,
        kaist_include_cyclist=config.data.kaist_include_cyclist,
        kaist_ignore_heavy_occlusion=config.data.kaist_ignore_heavy_occlusion,
    )

    if config.workflow == "gan_bridge":
        if not is_valid_gan_checkpoint_path(config.gan_bridge.checkpoint):
            raise FileNotFoundError(
                f"Missing GAN/F-LSeSim bridge checkpoint: {config.gan_bridge.checkpoint}"
                + _kaggle_input_hints()
            )
        # Verify architecture compatibility before downloading weights or training.
        translator = load_gan_translator(config.gan_bridge.checkpoint, "cpu")
        del translator

    if (
        config.workflow in {"curriculum", "gan_bridge"}
        and config.intermediate_domain == "randommono_clahe_bezier"
        and config.randommono_clahe_bezier.clahe_clip_limit > 0.0
        and config.randommono_clahe_bezier.clahe_strength > 0.0
    ):
        clahe_factory = require_clahe()
        tile = config.randommono_clahe_bezier.clahe_tile_grid_size
        out = clahe_factory(
            clipLimit=float(config.randommono_clahe_bezier.clahe_clip_limit),
            tileGridSize=(tile, tile),
        ).apply(np.full((16, 16), 128, dtype=np.uint8))
        if out.shape != (16, 16):
            raise RuntimeError("OpenCV CLAHE capability check failed")

    # Resolve weights up front. Keep model factory initialization unchanged.
    try:
        if config.model.weights:
            from torchvision.models.detection import FCOS_ResNet50_FPN_Weights

            state = FCOS_ResNet50_FPN_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
            del state
        elif config.model.pretrained_backbone:
            from torchvision.models import ResNet50_Weights

            state = ResNet50_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
            del state
    except Exception as error:
        raise RuntimeError(
            "Pretrained weights could not be loaded. Enable Kaggle Internet for the first download "
            "or populate the torchvision cache. No random-initialization fallback was used."
        ) from error

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    effective = asdict(config)
    (output / "effective_config.json").write_text(
        json.dumps(effective, indent=2, default=lambda value: value.value if hasattr(value, "value") else str(value)),
        encoding="utf-8",
    )
    if manifest is not None:
        (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "opencv": cv2.__version__,
        "device": str(device),
        **counts,
    })
    print(
        f"Training: workflow={config.workflow} total_iters={config.total_iters} "
        f"batch={config.loader.train.batch_size} lr={config.optimizer.base_lr:g} "
        f"lr_cosine=(start={config.optimizer.cosine_decay_start_fraction:g}, "
        f"min_ratio={config.optimizer.min_lr_ratio:g}) intermediate={config.intermediate_domain} "
        f"fc=(inter={config.loss.color_consistency_weight:g}, "
        f"gan={config.loss.gan_feature_consistency_weight:g}, "
        f"stage5_scale={config.loss.feature_consistency_stage5_scale:g}, "
        f"assign={config.loss.color_consistency_assignment}, "
        f"s0={config.loss.color_consistency_canonical_scale:g}, "
        f"grid={config.loss.color_consistency_grid_size}, "
        f"metric={config.loss.color_consistency_metric}) "
        f"ir_real_rgb_weights={config.gan_bridge.ir_real_rgb_teacher_weights} "
        f"inter_priv_rgb={config.gan_bridge.inter_privileged_rgb_weights} "
        f"ir_gan_priv_rgb={config.gan_bridge.ir_gan_privileged_rgb_weights} "
        f"small_obj=(center_r={config.model.center_sampling_radius:g}, "
        f"box={config.loss.sup_box_loss_type}, "
        f"kd_cb={config.distill.class_balance_min_share:g}, "
        f"rfs_t={config.data.rgb_rfs_threshold:g}) outputs={output}"
    )
    rgb_t, ir_t = config.distill.rgb_teacher, config.distill.ir_teacher
    print(
        f"Teacher KD thresholds: "
        f"RGB[P2={rgb_t.phase2}, P3={rgb_t.phase3}, P4={rgb_t.phase4}] | "
        f"IR[P2={ir_t.phase2}, P3={ir_t.phase3}, P4={ir_t.phase4}]"
    )
    return config


def save_bridge_preview(args, *, count=2):
    """Preview disjoint source-train views; restore torch CPU RNG afterwards."""
    from data.dataloaders import _make_rgb_dataset, disjoint_train_stems
    from example_flir import build_training_config
    from randommono_clahe_bezier import RandomMonoCLAHEBezier
    from saga import SoftSAGA
    from training.gan_bridge import load_gan_translator

    config = build_training_config(args)
    source_stems, _ = disjoint_train_stems(config.data)
    dataset = _make_rgb_dataset(config.data, split="train", stems=source_stems)
    items = [dataset[i] for i in range(min(count, len(dataset)))]

    state = torch.random.get_rng_state()
    start = time.perf_counter()
    try:
        torch.random.default_generator.manual_seed(123)
        if config.workflow == "gan_bridge":
            col_labels = [
                "RGB source",
                f"Intermediate ({config.intermediate_domain}, a=0)",
                "GAN / F-LSeSim (ir_gan)",
            ]
            rgb_views = tuple(item[0].clone() for item in items)
            if config.intermediate_domain == "saga":
                saga = SoftSAGA()
                inter_views = tuple(saga.apply(item[0], item[1]["boxes"], 0.0) for item in items)
            else:
                (inter_views,) = RandomMonoCLAHEBezier(config.randommono_clahe_bezier).make_views(
                    tuple(item[0] for item in items), (0.0,),
                )
            preview_device = (
                torch.device(args.device)
                if args.device != "cuda" or torch.cuda.is_available()
                else torch.device("cpu")
            )
            translator = load_gan_translator(config.gan_bridge.checkpoint, preview_device)
            try:
                gan_views = tuple(
                    translator(item[0].unsqueeze(0).to(preview_device))[0].cpu()
                    for item in items
                )
            finally:
                del translator
                if preview_device.type == "cuda":
                    torch.cuda.empty_cache()
            views = (rgb_views, inter_views, gan_views)
        else:
            alphas = (1.0, 0.75, 0.5, 0.25, 0.0)
            col_labels = [f"alpha={alpha:g}" for alpha in alphas]
            if config.intermediate_domain == "saga":
                saga = SoftSAGA()
                views = tuple(
                    tuple(saga.apply(item[0], item[1]["boxes"], alpha) for item in items)
                    for alpha in alphas
                )
            else:
                views = RandomMonoCLAHEBezier(config.randommono_clahe_bezier).make_views(
                    tuple(item[0] for item in items), alphas,
                )
    finally:
        torch.random.set_rng_state(state)

    elapsed = time.perf_counter() - start
    width, height = 280, 224
    sheet = Image.new("RGB", (width * len(col_labels), (height + 26) * len(items)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, item in enumerate(items):
        for col, label in enumerate(col_labels):
            array = (views[col][row].permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
            tile = Image.fromarray(array).resize((width, height))
            sheet.paste(tile, (col * width, row * (height + 26) + 26))
            draw.text((col * width + 4, row * (height + 26) + 5), f"{label} | {item[2]}", fill="black")
    output = Path(args.output_dir) / "bridge_preview.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(f"Bridge preview generated in {elapsed / max(1, len(items)):.3f} s/image; saved to {output}")
    return output


def select_checkpoint(output_dir, override=None):
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"Requested evaluation checkpoint does not exist: {path}")
        return path
    for name in ("best_model.pth", "final_model.pth"):
        path = Path(output_dir) / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No best_model.pth or final_model.pth in {output_dir}; run training or set eval_checkpoint"
    )


def release_training_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
