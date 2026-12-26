"""Build the standalone Kaggle training notebook from canonical Python modules.

Usage: python tools/build_kaggle_notebook.py
No Jupyter authoring dependency is needed. The resulting notebook embeds all
runtime project modules in memory, never cloning a repo or launching project .py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pprint
import sys
import textwrap


ROOT_MODULES = (
    "config",
    "randommono_clahe_bezier",
    "saga",
    "evaluator",
    "optimization",
    "scheduler",
    "trainer",
    "example_flir",
    "evaluate_coco",
    "notebook_support",
)
PACKAGES = ("configs", "data", "models", "loss", "training", "utils")

DEPENDENCY_SOURCE = r'''
# Keep the Kaggle CUDA torch/torchvision/cv2 stack intact. Install only missing
# optional packages (such as pycocotools) into a private runtime directory.
import importlib
import os
from pathlib import Path
import subprocess
import sys

DEPENDENCY_ROOT = Path("/kaggle/working/.flir_runtime_deps")
if not Path("/kaggle/working").is_dir():
    DEPENDENCY_ROOT = Path.cwd() / ".flir_runtime_deps"
if DEPENDENCY_ROOT.is_dir() and str(DEPENDENCY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPENDENCY_ROOT))

def ensure_notebook_dependencies():
    probes = {
        "opencv-python-headless": "import cv2; assert hasattr(cv2, 'createCLAHE')",
        "pycocotools==2.0.11": "from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval",
    }
    missing = []
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(DEPENDENCY_ROOT), env.get("PYTHONPATH", "")])
    for package, probe in probes.items():
        run = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
        if run.returncode:
            missing.append(package)
    if missing:
        DEPENDENCY_ROOT.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "--no-deps", "--only-binary=:all:", "--upgrade", "--target", str(DEPENDENCY_ROOT), *missing,
            ])
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                "Optional dependencies could not be installed. Enable Kaggle Internet "
                "or provide the required wheels in this private dependency directory, then restart and Run All."
            ) from error
        if str(DEPENDENCY_ROOT) not in sys.path:
            sys.path.insert(0, str(DEPENDENCY_ROOT))
        importlib.invalidate_caches()
    import cv2
    from pycocotools.coco import COCO  # noqa: F401
    if not hasattr(cv2, "createCLAHE"):
        raise RuntimeError("Active OpenCV installation is missing cv2.createCLAHE.")
    print("Dependencies ready. OpenCV:", cv2.__version__, "| CLAHE OK | torch/torchvision untouched.")

ensure_notebook_dependencies()
'''

LOADER_SOURCE = r'''
# Register the embedded source as real Python modules without project files.
import importlib.abc
import importlib.util
import linecache
import sys

class EmbeddedProjectFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    _flir_embedded_finder = True

    def __init__(self, sources):
        self.sources = sources

    def find_spec(self, fullname, path=None, target=None):
        item = self.sources.get(fullname)
        if item is None:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=item["is_package"])

    def create_module(self, spec):
        return None

    def get_source(self, fullname):
        return self.sources[fullname]["source"]

    def get_filename(self, fullname):
        item = self.sources[fullname]
        path = item["path"] or fullname.replace(".", "/") + "/__init__.py"
        return "/__flir_embedded__/" + path

    def exec_module(self, module):
        source = self.get_source(module.__name__)
        filename = self.get_filename(module.__name__)
        module.__file__ = filename
        module.__embedded_flir__ = True
        if self.sources[module.__name__]["is_package"]:
            module.__path__ = [filename.rsplit("/", 1)[0]]
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, "exec"), module.__dict__)


def install_embedded_project(sources):
    sys.meta_path[:] = [finder for finder in sys.meta_path if not getattr(finder, "_flir_embedded_finder", False)]
    for name in sorted(sources, key=len, reverse=True):
        sys.modules.pop(name, None)
    finder = EmbeddedProjectFinder(sources)
    sys.meta_path.insert(0, finder)
    return finder

missing_modules = sorted(set(EXPECTED_SOURCE_MANIFEST) - set(EMBEDDED_SOURCES))
if missing_modules:
    raise RuntimeError("Run all module cells before this loader cell. Missing: " + ", ".join(missing_modules))
install_embedded_project(EMBEDDED_SOURCES)
SOURCE_MANIFEST = {
    name: {key: value for key, value in item.items() if key != "source"}
    for name, item in EMBEDDED_SOURCES.items()
}
print("Loaded", len(EMBEDDED_SOURCES), "embedded project modules; no checkout is required.")
'''

def build_default_settings(project_root=None):
    """Derive Kaggle notebook defaults directly from the canonical TrainingConfig."""
    root = str(Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from config import TrainingConfig

    defaults = TrainingConfig()
    return {
        "data_root": "/kaggle/input/datasets/tungduong123qwe/flir-dataset/align",
        "gan_weights": "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth",
        "output_dir": "/kaggle/working/output_flsesim_bridge_gt_anchored_12k",
        "total_iters": defaults.total_iters,
        "bridge_phase_fractions": defaults.bridge_schedule.phase_fractions,
        "batch_size": defaults.loader.train.batch_size,
        "grad_accum_steps": defaults.grad_accum_steps,
        "eval_batch_size": defaults.loader.eval.batch_size,
        "workers": 0,
        "device": defaults.device,
        "weights": defaults.model.weights,
        "trainable_backbone_layers": defaults.model.trainable_backbone_layers,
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
        "bridge_rgb_teacher_update_mode": defaults.gan_bridge.rgb_teacher_update_mode,
        "bridge_rgb_teacher_lr_mult": defaults.gan_bridge.rgb_teacher_lr_mult,
        "bridge_rgb_teacher_self_ema_alpha": defaults.gan_bridge.rgb_teacher_self_ema_alpha,
        "center_sampling_radius": defaults.model.center_sampling_radius,
        "sup_box_loss_type": defaults.loss.sup_box_loss_type,
        "kd_class_balance_share": defaults.distill.class_balance_min_share,
        "kd_class_min_hm_scales": defaults.distill.class_min_hm_scales,
        "rgb_rfs_threshold": defaults.data.rgb_rfs_threshold,
        "blur_prob": defaults.aug.blur_prob,
        "brightness_prob": defaults.aug.brightness_prob,
        "contrast_prob": defaults.aug.contrast_prob,
        "strong_aug": defaults.aug.strong_aug,
        "strong_aug_erasing": defaults.aug.strong_aug_erasing,
        "strong_aug_stage1_only": defaults.aug.strong_aug_stage1_only,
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
        "backbone_lr_mult": defaults.optimizer.backbone_lr_mult,
        "eval_every": defaults.eval_period,
        "log_interval": defaults.log_interval,
        "eval_pseudo_labels": defaults.pseudo_label_eval.enabled,
        "resume": None,
        "eval_checkpoint": None,
        "eval_model_key": "all",
        "seed": 42,
    }


SETTINGS = build_default_settings()


def collect_sources(project_root):
    root = Path(project_root)
    sources = {}

    def add(name, path, is_package):
        source = path.read_text(encoding="utf-8") if path is not None else ""
        sources[name] = {
            "path": path.relative_to(root).as_posix() if path is not None else None,
            "is_package": is_package,
            "source": source,
            "sha256": hashlib.sha256(source.encode()).hexdigest(),
        }

    for name in ROOT_MODULES:
        add(name, root / f"{name}.py", False)
    for package in PACKAGES:
        folder = root / package
        for directory in sorted(
            [folder, *(p for p in folder.rglob("*") if p.is_dir() and "__pycache__" not in p.parts)]
        ):
            name = ".".join(directory.relative_to(root).parts)
            init = directory / "__init__.py"
            add(name, init if init.is_file() else None, True)
        for path in sorted(folder.rglob("*.py")):
            if path.name != "__init__.py" and "__pycache__" not in path.parts:
                add(".".join(path.relative_to(root).with_suffix("").parts), path, False)
    return dict(sorted(sources.items()))


def _cell(source, role, *, name="", markdown=False):
    # Embedded source must remain byte-for-byte identical, including blank-line whitespace.
    if role != "source":
        source = textwrap.dedent(source).lstrip("\n")
    cell = {
        "cell_type": "markdown" if markdown else "code",
        "id": hashlib.sha256((role + ":" + name).encode()).hexdigest()[:12],
        "metadata": {"flir_role": role},
        "source": source.splitlines(keepends=True),
    }
    if not markdown:
        cell.update(execution_count=None, outputs=[])
    return cell


MODULE_SETUP_SOURCE = r'''
# Register one notebook cell as one importable Python module.
# Module bodies stay visible/editable Python; no quoted source dictionaries.
import hashlib
from IPython.core.magic import register_cell_magic

EMBEDDED_SOURCES = {
    name: dict(item, source="") for name, item in EXPECTED_SOURCE_MANIFEST.items()
    if item["path"] is None
}

@register_cell_magic
def flir_module(line, cell):
    name = line.strip()
    if name not in EXPECTED_SOURCE_MANIFEST:
        raise ValueError(f"Unknown FLIR module: {name}")
    item = EXPECTED_SOURCE_MANIFEST[name]
    if cell.endswith("\n") and hashlib.sha256(cell[:-1].encode()).hexdigest() == item["sha256"]:
        cell = cell[:-1]
    filename = "/__flir_embedded__/" + (item["path"] or name.replace(".", "/") + "/__init__.py")
    compile(cell, filename, "exec")
    EMBEDDED_SOURCES[name] = dict(item, source=cell, sha256=hashlib.sha256(cell.encode()).hexdigest())

print("Module cells are ready. Run every %%flir_module cell, then the loader cell.")
'''


def build_notebook(project_root, output_path=None, *, settings_overrides=None):
    sources = collect_sources(project_root)
    manifest = {name: {k: v for k, v in item.items() if k != "source"} for name, item in sources.items()}
    effective_settings = dict(SETTINGS)
    if settings_overrides:
        effective_settings.update(settings_overrides)
    cells = [
        _cell('''
        # FLIR: F-LSeSim GAN Bridge + Privileged RGB KD + GT-Anchored Bridge Teacher (12k)

        Attach both Kaggle datasets — **FLIR aligned** (`tungduong123qwe/flir-dataset`)
        and **F-LSeSim weights** (`phamduccuong05/flsesim-epoch-39`) — select **GPU T4 x2**,
        enable **Internet** (for torchvision FCOS pretrained weights and `pycocotools`),
        then **Run All** in a fresh kernel. No git clone or external `.py` files needed.

        Branch: `feat/gt-anchored-bridge-teacher`.
        - **Dataset flow:** strict unpaired/disjoint FLIR split (~2,064 labeled RGB source with LVIS Repeat Factor Sampling `t=0.25`, ~2,065 unlabeled real IR target).
        - **5-stage `gan_bridge` (`rgb : intermediate : ir_gan : ir_real`, 12,000 iterations):**
          Stage 1 `10:0:0:0` (`1.5k`) → Stage 2 `5:3:2:0` (`2.0k`) → Stage 3 `3:3:3:1` (`3.5k`) → Stage 4 `2:2:4:2` (`3.0k`) → Stage 5 `2:1:3:4` (`2.0k`), ending at `1500 / 3500 / 7000 / 10000 / 12000`.
        - **GT-Anchored Source-Bridge Teacher (`bridge_rgb_teacher_update_mode="sgd_bridge"`, `lr_mult=0.5`, `self_ema_alpha=0.999`):**
          in Stage 1 (`0..1500`), `T_sup` (`rgb_teacher`) seeds from `student` at `step=750` and smooths via pure-RGB EMA; at Stage 2 (`step=1500`), `T_ir` initializes from `T_sup`, and from Stage 2–5 `T_sup` **stops receiving student EMA** and instead trains strictly via **100% supervised GT SGD** on all labeled bridge domains (`rgb`, `saga`, `ir_gan` — **0% `ir_real` pseudo-label drift!**) smoothed by its own internal self-EMA (`alpha=0.999`). Meanwhile `T_ir` receives EMA from `student` on `saga` (S3–S5), `ir_gan`, and `ir_real`. Toggle `"ema"` or `"sgd"` in `SETTINGS` anytime.
        - **Privileged Cross-Domain RGB KD (0 extra forward passes):** reuses `T_rgb(pure RGB)` predictions already computed for feature consistency via a convex blend `(1 - w) * KD(T_ir) + w * KD(T_rgb(RGB))` on `intermediate` Stages 3–5 (`w = (0, 0, 0.4, 0.3, 0.2)`) and `ir_gan` Stages 2–5 (`w = (0, 0.4, 0.3, 0.2, 0.1)`); Stage 2 `intermediate` uses 100% `T_rgb(RGB)`.
        - **Dual-Teacher KD on `ir_real`:** both `T_ir` and `T_rgb` distill student on clean real IR using IR-domain thresholds with convex stage weights `T_rgb = (0, 0, 0.5, 0.4, 0.3)` / `T_ir = 1 - T_rgb`; EMA updates `T_ir` only.
        - **Small-object & rare-class (`bicycle`) upgrades:** `center_sampling_radius=1.5`, supervised `GIoU` box loss, class-balanced KD top-K (`min_share=0.15`, `min_hm_scales=(0.9, 1.0, 0.75)`), and source-only RGB RFS (`t=0.25`).
        - **Pure intermediate domain (`α=0`):** `RandomMono → CLAHE (2.0, 8×8, s=0.5) → Random Bézier Dương (p=0.8, invert=0.0)`.
          At Stage 2, `T_rgb` sees pure RGB (`α=1`) and reuses 1 forward pass for both KD and feature consistency.
        - **FPN-Level Spatial Cosine Object Feature Consistency (Stages 2–4, `×0.5` in Stage 5):**
          canonical FPN level assignment (`s0=112`: P3 `<112`, P4 `[112,224)`, P5 `>=224` + active-level normalization), `3×3` spatial grid ROIAlign, and cosine distance (`intermediate → T_rgb(rgb)` `weight=0.5`, `ir_gan → T_rgb(rgb)` `weight=0.25`).
        - **Student augmentation:** Stage 1 (`PHASE1_RGB_WARMUP`) uses D3T-style `StrongAug` (`strong_aug=True, strong_aug_erasing=True, strong_aug_stage1_only=True`: ColorJitter + RandomGrayscale + Blur + 3× RandomErasing) to prevent RGB source overfitting; Stages 2–5 automatically revert to mild per-image photometric (`blur=0.25, brightness=0.5, contrast=0.5`) to keep `AP_large`/`AP75` box boundaries and ROIAlign Feature Consistency clean, plus Small-Patch MIC (`p=0.8, patch=32, ratio=0.35`) on unlabeled `ir_real`.
        - **Optimizer & LR schedule:** `base_lr=0.004` (`batch_size=4 × grad_accum_steps=1`), `backbone_lr_mult=1.0`, linear warmup (`1000` iters), flat plateau to `60%` (`7200`), then cosine decay to `min_lr_ratio=0.1` (`0.0004`) to stabilize Stage 4–5 convergence.
        - **Teacher KD thresholds (`(top_ratio, min_hm)`):**
          RGB `P2=(2.0%, 0.35) · P3=(4.0%, 0.25) · P4=(6.0%, 0.20)` | IR `P2=(0.5%, 0.50) · P3=(1.5%, 0.35) · P4=(3.0%, 0.25)`.
        - **Validation & Final COCO Eval:** during training (every `500` iters), evaluates `student` and `ir_teacher` on IR Val, **`rgb_teacher` (`T_sup`) on BOTH IR Val (S2–S5) and RGB Val (S1–S5)**, and `student` on RGB Val (S1–S2). At the end, runs official IR COCO eval (`--model-key all`) on `best_model.pth` & `best_ir_teacher.pth`, plus official RGB COCO eval for `rgb_teacher`.
        ''', "intro", markdown=True),
        _cell(DEPENDENCY_SOURCE, "dependencies"),
        _cell('''
        ## Embedded canonical source
        Each `%%flir_module <name>` cell below contains visible, editable Python from
        this codebase. Run all module cells and the loader before training (or use Run All).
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
        ## Experiment settings
        Defaults match `feat/privileged-rgb-kd` (12k schedule: `1.5k / 2.0k / 3.5k / 3.0k / 2.0k`,
        Stage-1-only `StrongAug`, `min_lr_ratio=0.1`, `backbone_lr_mult=1.0`, `grad_accum_steps=1`)
        plus the toggleable GT-Anchored Bridge Teacher (`bridge_rgb_teacher_update_mode="sgd_bridge"`,
        `bridge_rgb_teacher_lr_mult=0.5`, `bridge_rgb_teacher_self_ema_alpha=0.999`) with Kaggle
        FLIR and F-LSeSim weights (`flsesim_resume_latest.pth` or `best_net_G_A.pth`, including
        auto-unpacked Kaggle checkpoint directories). `workers=0` is required for in-memory
        embedded modules. `batch_size=4` with `grad_accum_steps=1` auto-scales LR to `0.004`
        (`0.016 * 4/16`). All upgrades remain cleanly toggleable via `strong_aug`,
        `strong_aug_erasing`, `strong_aug_stage1_only`, `grad_accum_steps`, `min_lr_ratio`,
        `backbone_lr_mult`, `trainable_backbone_layers`, `bridge_rgb_teacher_update_mode`, and
        `bridge_rgb_teacher_self_ema_alpha`. `eval_model_key="all"` evaluates `student`,
        `ir_teacher`, and `rgb_teacher` automatically after training. Set `resume` to continue an
        interrupted run, or keep `None` to train from scratch.
        ''', "settings_intro", markdown=True),
        _cell("SETTINGS = " + pprint.pformat(effective_settings, sort_dicts=False, width=95) + "\n", "settings"),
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
        # Same entrypoint as `python example_flir.py ...`, called directly.
        # Re-seed after the preview so visualization cannot alter training RNG.
        notebook_support.seed_everything(SETTINGS["seed"])
        with notebook_support.teacher_threshold_overrides(SETTINGS):
            example_flir.main(train_args)
        notebook_support.release_training_memory()
        print("Training completed. Checkpoints are in:", train_args.output_dir)
        ''', "train"),
        _cell('''
        ## Final IR COCO evaluation
        Evaluates `student`, `ir_teacher`, and `rgb_teacher` (`eval_model_key="all"`)
        on the FLIR IR validation set with official COCO AP/AP50/AP75 and per-class
        metrics for `best_model.pth` (or `final_model.pth`) and, when present,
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
            / f"coco_ir_{eval_checkpoint.stem}_{eval_model_key}.json"
        )
        eval_args = evaluate_coco.parse_args([
            "--checkpoint", str(eval_checkpoint),
            "--data-root", str(SETTINGS["data_root"]),
            "--domain", "ir",
            "--model-key", eval_model_key,
            "--batch-size", str(SETTINGS["eval_batch_size"]),
            "--workers", str(SETTINGS["workers"]),
            "--device", SETTINGS["device"],
            "--output", str(metrics_path),
        ])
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
                / f"coco_ir_{best_ir_teacher_ckpt.stem}_{eval_model_key}.json"
            )
            teacher_eval_args = evaluate_coco.parse_args([
                "--checkpoint", str(best_ir_teacher_ckpt),
                "--data-root", str(SETTINGS["data_root"]),
                "--domain", "ir",
                "--model-key", eval_model_key,
                "--batch-size", str(SETTINGS["eval_batch_size"]),
                "--workers", str(SETTINGS["workers"]),
                "--device", SETTINGS["device"],
                "--output", str(teacher_metrics_path),
            ])
            best_ir_teacher_metrics = evaluate_coco.evaluate(teacher_eval_args)
            print()
            print("Evaluated checkpoint:", best_ir_teacher_ckpt, "| model_key:", eval_model_key)
            print("Metrics saved:", teacher_metrics_path)
            print(json.dumps(best_ir_teacher_metrics, indent=2))
        ''', "eval"),
        _cell('''
        ## Final RGB COCO evaluation (RGB Teacher)
        Evaluates `rgb_teacher` on the FLIR RGB validation set with official COCO AP/AP50/AP75
        metrics on `best_ir_teacher.pth` (when present) and `final_model.pth`.
        ''', "eval_rgb_intro", markdown=True),
        _cell('''
        import json
        from pathlib import Path
        import evaluate_coco

        rgb_eval_ckpts = []
        if SETTINGS.get("eval_checkpoint") is not None:
            rgb_eval_ckpts.append(Path(SETTINGS["eval_checkpoint"]))
        else:
            for name in ("best_ir_teacher.pth", "final_model.pth"):
                candidate = Path(SETTINGS["output_dir"]) / name
                if candidate.is_file() and candidate.resolve() not in {p.resolve() for p in rgb_eval_ckpts}:
                    rgb_eval_ckpts.append(candidate)

        for ckpt in rgb_eval_ckpts:
            notebook_support.release_training_memory()
            rgb_metrics_path = Path(SETTINGS["output_dir"]) / f"coco_rgb_{ckpt.stem}_rgb_teacher.json"
            rgb_eval_args = evaluate_coco.parse_args([
                "--checkpoint", str(ckpt),
                "--data-root", str(SETTINGS["data_root"]),
                "--domain", "rgb",
                "--model-key", "rgb_teacher",
                "--batch-size", str(SETTINGS["eval_batch_size"]),
                "--workers", str(SETTINGS["workers"]),
                "--device", SETTINGS["device"],
                "--output", str(rgb_metrics_path),
            ])
            rgb_coco_metrics = evaluate_coco.evaluate(rgb_eval_args)
            print("Evaluated RGB checkpoint:", ckpt, "| model_key: rgb_teacher")
            print("Metrics saved:", rgb_metrics_path)
            print(json.dumps(rgb_coco_metrics, indent=2))
        ''', "eval_rgb_teacher"),
    ])
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "flir_source_manifest": manifest,
            "flir_base_ref": "feat/gt-anchored-bridge-teacher",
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
        default=root / "notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb",
    )
    args = parser.parse_args()
    notebook = build_notebook(root, args.output)
    print(
        f"Wrote {args.output} ({len(notebook['cells'])} cells, "
        f"{len(notebook['metadata']['flir_source_manifest'])} modules)"
    )


if __name__ == "__main__":
    main()
