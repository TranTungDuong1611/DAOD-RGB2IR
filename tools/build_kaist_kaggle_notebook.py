"""Build the standalone KAIST Kaggle training notebook from canonical Python modules.

Usage: python tools/build_kaist_kaggle_notebook.py
No Jupyter authoring dependency is needed. The resulting notebook embeds all
runtime project modules in memory, never cloning a repo or launching project .py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pprint
import sys
import textwrap

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.build_kaggle_notebook import (  # noqa: E402
    DEPENDENCY_SOURCE,
    LOADER_SOURCE,
    MODULE_SETUP_SOURCE,
    _cell,
    collect_sources,
)


def build_default_settings(project_root=None):
    """Derive KAIST Kaggle notebook defaults directly from canonical TrainingConfig."""
    root = str(Path(project_root) if project_root is not None else _REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from config import DataConfig, TrainingConfig

    defaults = TrainingConfig(data=DataConfig(dataset="kaist"))
    return {
        "dataset": "kaist",
        "data_root": "/kaggle/input/datasets/adlteam/kaist-dataset",
        "annotation_root": "/kaggle/input/datasets/phamduccuong05/kaist-annotations/kaist-paired",
        # Leave None to auto-read `splits/{trainval,test}.txt` from `annotation_root`
        "split_dir": None,
        "kaist_include_empty_val": not defaults.data.kaist_eval_nonempty_only,
        "kaist_no_cyclist": not defaults.data.kaist_include_cyclist,
        "kaist_keep_heavy_occlusion": not defaults.data.kaist_ignore_heavy_occlusion,
        "gan_weights": "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth",
        "output_dir": "/kaggle/working/output_kaist_flsesim_bridge_privileged_rgb_kd_11k",
        "total_iters": 11000,
        "bridge_phase_fractions": (0.13636, 0.31818, 0.54545, 0.81818, 1.0),
        "batch_size": defaults.loader.train.batch_size,
        "eval_batch_size": defaults.loader.eval.batch_size,
        "workers": 0,
        "device": defaults.device,
        "weights": defaults.model.weights,
        "workflow": "gan_bridge",
        "teacher_mode": defaults.teacher_mode,
        "intermediate_domain": defaults.intermediate_domain,
        "clahe_clip_limit": defaults.randommono_clahe_bezier.clahe_clip_limit,
        "clahe_tile_grid_size": defaults.randommono_clahe_bezier.clahe_tile_grid_size,
        "clahe_strength": defaults.randommono_clahe_bezier.clahe_strength,
        "bezier_prob": defaults.randommono_clahe_bezier.bezier_prob,
        "bezier_invert_prob": defaults.randommono_clahe_bezier.bezier_invert_prob,
        "color_consistency_weight": defaults.loss.color_consistency_weight,
        "gan_feature_consistency_weight": defaults.loss.gan_feature_consistency_weight,
        "feature_consistency_stage5_scale": defaults.loss.feature_consistency_stage5_scale,
        "color_consistency_levels": defaults.loss.color_consistency_levels,
        "color_consistency_level_weights": defaults.loss.color_consistency_level_weights,
        "color_consistency_assignment": defaults.loss.color_consistency_assignment,
        "color_consistency_canonical_scale": defaults.loss.color_consistency_canonical_scale,
        "color_consistency_grid_size": defaults.loss.color_consistency_grid_size,
        "color_consistency_metric": defaults.loss.color_consistency_metric,
        "bridge_ir_real_rgb_weights": defaults.gan_bridge.ir_real_rgb_teacher_weights,
        "bridge_inter_privileged_rgb_weights": defaults.gan_bridge.inter_privileged_rgb_weights,
        "bridge_ir_gan_privileged_rgb_weights": defaults.gan_bridge.ir_gan_privileged_rgb_weights,
        "center_sampling_radius": defaults.model.center_sampling_radius,
        "sup_box_loss_type": defaults.loss.sup_box_loss_type,
        "kd_class_balance_share": 0.0,
        "kd_class_min_hm_scales": defaults.distill.class_min_hm_scales,
        "rgb_rfs_threshold": 0.0,
        "blur_prob": defaults.aug.blur_prob,
        "brightness_prob": defaults.aug.brightness_prob,
        "contrast_prob": defaults.aug.contrast_prob,
        "mic_prob": defaults.aug.mic_prob,
        "mic_patch_size": defaults.aug.mic_patch_size,
        "mic_mask_ratio": defaults.aug.mic_mask_ratio,
        "rgb_teacher_thresholds": {
            "phase1": defaults.distill.rgb_teacher.phase1,
            "phase2": defaults.distill.rgb_teacher.phase2,
            "phase3": defaults.distill.rgb_teacher.phase3,
            "phase4": defaults.distill.rgb_teacher.phase4,
        },
        "ir_teacher_thresholds": {
            "phase1": defaults.distill.ir_teacher.phase1,
            "phase2": defaults.distill.ir_teacher.phase2,
            "phase3": defaults.distill.ir_teacher.phase3,
            "phase4": defaults.distill.ir_teacher.phase4,
        },
        "lr_decay_start_fraction": defaults.optimizer.cosine_decay_start_fraction,
        "min_lr_ratio": defaults.optimizer.min_lr_ratio,
        "eval_every": defaults.eval_period,
        "log_interval": defaults.log_interval,
        "eval_pseudo_labels": defaults.pseudo_label_eval.enabled,
        "resume": None,
        "eval_checkpoint": None,
        "eval_model_key": "all",
        "seed": 42,
    }


SETTINGS = build_default_settings()


def build_notebook(project_root, output_path=None):
    sources = collect_sources(project_root)
    manifest = {name: {k: v for k, v in item.items() if k != "source"} for name, item in sources.items()}
    cells = [
        _cell('''
        # KAIST (D3T Unpaired Protocol): F-LSeSim GAN Bridge + Privileged RGB KD + FPN Feature Consistency (11k)

        Attach three Kaggle inputs — **KAIST images** (`adlteam/kaist-dataset`),
        **AR-CNN KAIST-Paired annotations + splits** (`phamduccuong05/kaist-annotations`), and
        **F-LSeSim weights** (`phamduccuong05/flsesim-epoch-39`) — select **GPU**, enable **Internet**
        (for torchvision FCOS pretrained weights and `pycocotools`), then **Run All** in a fresh kernel.
        No git clone or external `.py` files needed.

        Branch: `feat/privileged-rgb-kd-kaist`.
        - **Dataset & D3T CVPR 2024 protocol (`dataset="kaist"`, 1 class: `person`):**
          - Strict **unpaired / disjoint** train split from `kaist-paired/splits/trainval.txt` (8,892 frames):
            first **4,446 RGB (`visible`)** frames (`set00–set02`) with AR-CNN `visible/*.txt` labels as source domain,
            subsequent **4,446 LWIR (`lwir`)** frames (`set02–set05`) **without labels** as target domain.
          - Label filtering matching D3T / AR-CNN: keeps `person` with `occlusion != 2`, maps `cyclist → person`, skips `people`/`person?`/`unpaired`.
          - Validation on `kaist-paired/splits/test.txt` (2,252 `lwir` frames on `set06–set11`): removes label-free frames by default (**1,216 frames / 3,242 boxes**, exact D3T Table 2 protocol; set `kaist_include_empty_val=True` to evaluate all 2,252 frames).
        - **5-stage `gan_bridge` (`rgb : intermediate : ir_gan : ir_real`, 11k schedule `1500 / 2000 / 2500 / 3000 / 2000`):**
          Stage 1 `10:0:0:0` → Stage 2 `5:3:2:0` → Stage 3 `3:3:3:1` → Stage 4 `2:2:4:2` → Stage 5 `2:1:3:4`.
          *(Set `workflow="curriculum"` to run without a GAN checkpoint using pure RandomMono/CLAHE/Bézier + FPN Feature Consistency.)*
        - **Privileged Cross-Domain RGB KD (0 extra forward passes):** convex blend `(1 - w) * KD(T_ir) + w * KD(T_rgb(RGB))` on `intermediate` Stages 3–5 (`w = (0, 0, 0.4, 0.3, 0.2)`) and `ir_gan` Stages 2–5 (`w = (0, 0.4, 0.3, 0.2, 0.1)`); Stage 2 `intermediate` uses 100% `T_rgb(RGB)`; EMA updates `T_ir` only.
        - **Dual-Teacher KD on `ir_real`:** both `T_ir` and `T_rgb` distill student on clean real IR using IR-domain thresholds with convex stage weights `T_rgb = (0, 0, 0.5, 0.4, 0.3)` / `T_ir = 1 - T_rgb`; EMA updates `T_ir` only.
        - **Pure intermediate domain (`α=0`):** `RandomMono → CLAHE (2.0, 8×8, s=0.5) → Random Bézier Dương (p=0.8, invert=0.0)`.
        - **FPN-Level Spatial Cosine Object Feature Consistency (Stages 2–4, `×0.5` in Stage 5):**
          canonical FPN level assignment (`s0=112`), `3×3` spatial grid ROIAlign, cosine distance (`intermediate → T_rgb(rgb)` `weight=0.5`, `ir_gan → T_rgb(rgb)` `weight=0.25`).
        - **Student augmentation:** per-image photometric (`blur=0.25, brightness=0.5, contrast=0.5`) + Small-Patch MIC (`p=0.8, patch=32, ratio=0.35`) on unlabeled `ir_real`.
        - **Training from scratch (`resume=None`), 11,000 iterations.** Final KAIST IR COCO evaluation runs `--model-key all` (`student`, `ir_teacher`, `rgb_teacher`) automatically on `best_model.pth` and `best_ir_teacher.pth`.
        ''', "intro", markdown=True),
        _cell(DEPENDENCY_SOURCE, "dependencies"),
        _cell('''
        ## Embedded canonical source
        Each `%%flir_module <name>` cell below contains visible, editable Python from
        this codebase (including `data.kaist` and `data.kaist_splits`). Run all module
        cells and the loader before training (or use Run All).
        ''', "source_intro", markdown=True),
    ]
    cells.append(_cell(
        "EXPECTED_SOURCE_MANIFEST = " + pprint.pformat(manifest, sort_dicts=False, width=100)
        + "\n\n" + textwrap.dedent(MODULE_SETUP_SOURCE).lstrip("\n"),
        "module_setup",
    ))
    for name, item in sources.items():
        if item["path"] is None:
            continue  # Empty namespace packages are registered in setup.
        cell = _cell(f"%%flir_module {name}\n" + item["source"], "source", name=name)
        cell["metadata"]["flir_module"] = name
        cells.append(cell)
    cells.extend([
        _cell(LOADER_SOURCE, "loader"),
        _cell('''
        ## Experiment settings (KAIST — 11k)
        Configured for your Kaggle input mounts:
        1. `data_root`: `/kaggle/input/datasets/adlteam/kaist-dataset`
        2. `annotation_root`: `/kaggle/input/datasets/phamduccuong05/kaist-annotations/kaist-paired` (reads `annotations/` and `splits/{trainval,test}.txt` automatically; `split_dir=None`)
        3. `gan_weights`: `/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth`

        `workers=0` is required for in-memory embedded modules. `batch_size=4` auto-scales LR to
        `0.004` (`0.016 * 4/16`). `eval_model_key="all"` evaluates `student`, `ir_teacher`, and
        `rgb_teacher` automatically after training. Set `resume` to continue an interrupted run.
        ''', "settings_intro", markdown=True),
        _cell("SETTINGS = " + pprint.pformat(SETTINGS, sort_dicts=False, width=95) + "\n", "settings"),
        _cell('''
        import example_flir
        import notebook_support

        train_args = notebook_support.make_training_args(SETTINGS)
        with notebook_support.teacher_threshold_overrides(SETTINGS):
            effective_config = notebook_support.preflight(train_args, SOURCE_MANIFEST)
            preview_path = notebook_support.save_bridge_preview(train_args)
        from IPython.display import display, Image as DisplayImage
        display(DisplayImage(filename=str(preview_path)))
        ''', "preflight"),
        _cell('''
        # Same entrypoint as `python example_flir.py --dataset kaist ...`, called directly.
        # Re-seed after the preview so visualization cannot alter training RNG.
        notebook_support.seed_everything(SETTINGS["seed"])
        with notebook_support.teacher_threshold_overrides(SETTINGS):
            example_flir.main(train_args)
        notebook_support.release_training_memory()
        print("Training completed. Checkpoints are in:", train_args.output_dir)
        ''', "train"),
        _cell('''
        ## Final KAIST IR COCO evaluation
        Evaluates `student`, `ir_teacher`, and `rgb_teacher` (`eval_model_key="all"`)
        on the KAIST IR validation set (`1,216` non-empty D3T frames by default, or all
        `2,252` frames if `kaist_include_empty_val=True`) with official COCO AP/AP50/AP75
        and `person` metrics for `best_model.pth` (or `final_model.pth`) and, when present,
        `best_ir_teacher.pth`.
        ''', "eval_intro", markdown=True),
        _cell('''
        import json
        from pathlib import Path
        import evaluate_coco

        notebook_support.release_training_memory()
        eval_model_key = str(SETTINGS.get("eval_model_key", "all"))
        eval_checkpoint = notebook_support.select_checkpoint(
            SETTINGS["output_dir"], SETTINGS.get("eval_checkpoint")
        )
        metrics_path = (
            Path(SETTINGS["output_dir"])
            / f"coco_kaist_ir_{eval_checkpoint.stem}_{eval_model_key}.json"
        )
        eval_args = notebook_support.make_eval_args(
            SETTINGS, eval_checkpoint, metrics_path, domain="ir", model_key=eval_model_key
        )
        coco_metrics = evaluate_coco.evaluate(eval_args)
        print("Evaluated checkpoint:", eval_checkpoint, "| model_key:", eval_model_key)
        print("Metrics saved:", metrics_path)
        print(json.dumps(coco_metrics, indent=2))

        best_ir_teacher_ckpt = Path(SETTINGS["output_dir"]) / "best_ir_teacher.pth"
        if (
            SETTINGS.get("eval_checkpoint") is None
            and best_ir_teacher_ckpt.is_file()
            and best_ir_teacher_ckpt.resolve() != eval_checkpoint.resolve()
        ):
            notebook_support.release_training_memory()
            teacher_metrics_path = (
                Path(SETTINGS["output_dir"])
                / f"coco_kaist_ir_{best_ir_teacher_ckpt.stem}_{eval_model_key}.json"
            )
            teacher_eval_args = notebook_support.make_eval_args(
                SETTINGS,
                best_ir_teacher_ckpt,
                teacher_metrics_path,
                domain="ir",
                model_key=eval_model_key,
            )
            best_ir_teacher_metrics = evaluate_coco.evaluate(teacher_eval_args)
            print()
            print("Evaluated checkpoint:", best_ir_teacher_ckpt, "| model_key:", eval_model_key)
            print("Metrics saved:", teacher_metrics_path)
            print(json.dumps(best_ir_teacher_metrics, indent=2))
        ''', "eval"),
    ])
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "flir_source_manifest": manifest,
            "flir_base_ref": "feat/privileged-rgb-kd-kaist",
            "dataset": "kaist",
        },
        "cells": cells,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return notebook


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "notebooks/kaist_flsesim_bridge_privileged_rgb_kd_11k.ipynb",
    )
    args = parser.parse_args()
    notebook = build_notebook(root, args.output)
    print(
        f"Wrote {args.output} ({len(notebook['cells'])} cells, "
        f"{len(notebook['metadata']['flir_source_manifest'])} modules)"
    )


if __name__ == "__main__":
    main()
