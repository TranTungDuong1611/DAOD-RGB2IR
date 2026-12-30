"""Build the standalone Kaggle 4-Step Intermediate Domain Proof & Anti-Shock Suite notebook.

Usage: python tools/build_bridge_diagnostics_notebook.py
Embeds all canonical project modules (including the letterbox-fixed `randommono_srd` and
`bridge_diagnostics`) in memory so Kaggle runs cleanly from top to bottom with zero git clone.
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
    "randommono_srd",
    "saga",
    "evaluator",
    "optimization",
    "scheduler",
    "trainer",
    "example_flir",
    "evaluate_coco",
    "notebook_support",
    "bridge_diagnostics",
)
PACKAGES = ("configs", "data", "models", "loss", "training", "utils")

DEPENDENCY_SOURCE = r'''
# Keep Kaggle CUDA torch/torchvision/scipy/sklearn/matplotlib intact.
# Install only missing optional packages (pycocotools) into a private runtime directory.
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
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
            "--no-deps", "--only-binary=:all:", "--upgrade", "--target", str(DEPENDENCY_ROOT), *missing,
        ])
        if str(DEPENDENCY_ROOT) not in sys.path:
            sys.path.insert(0, str(DEPENDENCY_ROOT))
        importlib.invalidate_caches()
    import cv2
    import scipy
    import sklearn
    import matplotlib
    from pycocotools.coco import COCO  # noqa: F401
    print(
        f"Dependencies ready | cv2={cv2.__version__} | scipy={scipy.__version__} | "
        f"sklearn={sklearn.__version__} | matplotlib={matplotlib.__version__}"
    )

ensure_notebook_dependencies()
'''

MODULE_SETUP_SOURCE = r'''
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

LOADER_SOURCE = r'''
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
    sys.meta_path[:] = [f for f in sys.meta_path if not getattr(f, "_flir_embedded_finder", False)]
    for name in sorted(sources, key=len, reverse=True):
        sys.modules.pop(name, None)
    finder = EmbeddedProjectFinder(sources)
    sys.meta_path.insert(0, finder)
    return finder

missing_modules = sorted(set(EXPECTED_SOURCE_MANIFEST) - set(EMBEDDED_SOURCES))
if missing_modules:
    raise RuntimeError("Missing embedded modules: " + ", ".join(missing_modules))
install_embedded_project(EMBEDDED_SOURCES)
print("Loaded", len(EMBEDDED_SOURCES), "embedded project modules cleanly.")
'''

DEFAULT_DIAG_SETTINGS = {
    "data_root": "/kaggle/input/datasets/tungduong123qwe/flir-dataset/align",
    "gan_weights": "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth",
    "adapted_checkpoint": "/kaggle/input/datasets/phamduccuong05/flir-srd-best-ir-teacher/best_ir_teacher.pth",
    "output_dir": "/kaggle/working/bridge_proof_suite",
    "stage1_iters": 1500,
    "total_iters_schedule": 12000,
    "train_batch_size": 4,
    "eval_batch_size": 8,
    "workers": 0,
    "device": "cuda",
    "max_val_images": None,
    "shock_batches": 30,
    "n_night": 10,
    "n_day": 10,
    "n_bridge_gain": 10,
    "seed": 42,
}


def collect_sources(project_root: Path):
    root = Path(project_root)
    sources = {}

    def add(name: str, path: Path | None, is_package: bool):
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


def _cell(source: str, role: str, *, name: str = "", markdown: bool = False):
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


def build_diagnostics_notebook(project_root: Path, output_path: Path | None = None, *, settings_overrides=None):
    sources = collect_sources(project_root)
    manifest = {name: {k: v for k, v in item.items() if k != "source"} for name, item in sources.items()}
    effective_settings = dict(DEFAULT_DIAG_SETTINGS)
    if settings_overrides:
        effective_settings.update(settings_overrides)

    cells = [
        _cell('''
        # FLIR Intermediate Domain Proof & Anti-Shock Diagnostic Suite (All-in-One 4 Steps)

        Chứng minh định lượng & trực quan hiệu quả của hai miền trung gian **`RandomMono-SRD` (đã sửa lỗi viền đen)** và **`F-LSeSim IR_GAN`** trong bài toán **RGB → IR Domain Adaptive Object Detection (FCOS ResNet50-FPN)**:

        - **Bước 1:** Train chuẩn Stage-1 RGB (`1.500 iter`, `StrongAug`, `COCO pretrained`, lưu `stage1_rgb_1500.pth`) → chấm COCO + `TP/FP/FN` trên cả 4 miền (`RGB`, `SRD`, `IR_GAN`, `IR thật`) + xuất **30 ảnh BBox 4 cột** (10 đêm, 10 ngày, 10 hồi phục vật nhỏ/chênh lệch mạnh) + **10 ảnh Trước vs Sau** + **12 ảnh sạch + zoom + phổ 1D PSD**.
        - **Bước 2:** Đo độ tương đồng thuần trên ảnh (`1.013` cảnh `FLIR val`, không dùng detector): ma trận `4×4` **1D Radial PSD L1**, **Intensity EMD** (toàn ảnh + GT box), **ResNet-50 FID**, và độ bảo toàn hình học so với `RGB` (**Phase Correlation**, **Edge Orientation/IoU**, **SSIM** trên vật nhỏ).
        - **Bước 3:** Đo tương đồng đặc trưng **FPN (`P3–P5` `ROIAlign 3×3`)** so sánh **TRƯỚC (`@1500`)** vs **SAU (`best_ir_teacher`)**: **Paired Cosine**, **Linear CKA**, **Multi-Kernel MMD²**, **Proxy A-Distance (PAD)**, và hình **t-SNE + UMAP/PCA** (cả canonical lẫn từng tầng `P3/P4/P5`).
        - **Bước 4:** Đo **Sốc Nhãn Giả** (`Precision / Recall / F1` của `teacher @1500`) và **Sốc Gradient** (`grad_norm` & `cos(∇L_RGB, ∇L_step1501)` tách `backbone / FPN / head`) ngay tại vạch chuyển miền `1500 → 1501`.
        ''', "intro", markdown=True),
        _cell(DEPENDENCY_SOURCE, "dependencies"),
        _cell(
            "EXPECTED_SOURCE_MANIFEST = " + pprint.pformat(manifest, sort_dicts=False, width=100)
            + "\n\n" + textwrap.dedent(MODULE_SETUP_SOURCE).lstrip("\n"),
            "module_setup",
        ),
    ]

    for name, item in sources.items():
        if item["path"] is None:
            continue
        cell = _cell(f"%%flir_module {name}\n" + item["source"], "source", name=name)
        cell["metadata"]["flir_module"] = name
        cells.append(cell)

    cells.extend([
        _cell(LOADER_SOURCE, "loader"),
        _cell("SETTINGS = " + pprint.pformat(effective_settings, sort_dicts=False, width=95) + "\n", "settings"),
        _cell('''
        import logging
        from pathlib import Path
        import torch

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
            force=True,
        )

        from training.gan_bridge import is_valid_gan_checkpoint_path

        def _resolve_input_path(
            configured: str | None,
            *,
            patterns: tuple[str, ...],
            is_dir: bool = False,
            allow_gan_checkpoint: bool = False,
        ) -> str:
            def _matches(p: Path) -> bool:
                if allow_gan_checkpoint:
                    return is_valid_gan_checkpoint_path(p)
                return p.is_dir() if is_dir else p.is_file()

            if configured:
                p = Path(configured)
                if _matches(p):
                    return str(p)
                # Try classic /kaggle/input/<slug>/... mount layout too.
                alt = str(p).replace("/kaggle/input/datasets/tungduong123qwe/", "/kaggle/input/")
                alt = alt.replace("/kaggle/input/datasets/phamduccuong05/", "/kaggle/input/")
                if _matches(Path(alt)):
                    return alt
            kaggle_in = Path("/kaggle/input")
            if kaggle_in.is_dir():
                for pat in patterns:
                    for m in sorted(kaggle_in.rglob(pat)):
                        if _matches(m):
                            return str(m)
            raise FileNotFoundError(
                f"Could not locate required input (configured={configured!r}, patterns={patterns}). "
                f"Available under /kaggle/input: {[str(x) for x in sorted(kaggle_in.rglob('*'))[:40]] if kaggle_in.is_dir() else []}"
            )

        SETTINGS["data_root"] = _resolve_input_path(
            SETTINGS["data_root"], patterns=("align",), is_dir=True
        )
        SETTINGS["gan_weights"] = _resolve_input_path(
            SETTINGS["gan_weights"],
            patterns=("flsesim_resume_latest.pth", "*net_G_A*.pth", "*flsesim*.pth"),
            allow_gan_checkpoint=True,
        )
        SETTINGS["adapted_checkpoint"] = _resolve_input_path(
            SETTINGS["adapted_checkpoint"],
            patterns=("best_ir_teacher.pth", "*best_ir_teacher*.pth"),
            is_dir=False,
        )
        print("Resolved paths:")
        print("  data_root         :", SETTINGS["data_root"])
        print("  gan_weights       :", SETTINGS["gan_weights"])
        print("  adapted_checkpoint:", SETTINGS["adapted_checkpoint"])
        print("  CUDA available    :", torch.cuda.is_available(), "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        ''', "resolve_paths"),
        _cell('''
        import time
        import bridge_diagnostics

        t0 = time.perf_counter()
        report = bridge_diagnostics.run_full_bridge_proof_suite(
            data_root=SETTINGS["data_root"],
            gan_weights=SETTINGS["gan_weights"],
            output_dir=SETTINGS["output_dir"],
            adapted_checkpoint=SETTINGS["adapted_checkpoint"],
            stage1_iters=SETTINGS["stage1_iters"],
            total_iters_schedule=SETTINGS["total_iters_schedule"],
            train_batch_size=SETTINGS["train_batch_size"],
            eval_batch_size=SETTINGS["eval_batch_size"],
            workers=SETTINGS["workers"],
            device=SETTINGS["device"],
            max_val_images=SETTINGS["max_val_images"],
            shock_batches=SETTINGS["shock_batches"],
            n_night=SETTINGS["n_night"],
            n_day=SETTINGS["n_day"],
            n_bridge_gain=SETTINGS["n_bridge_gain"],
            seed=SETTINGS["seed"],
        )
        elapsed_min = (time.perf_counter() - t0) / 60.0
        print(f"\\n=== COMPLETE 4-STEP BRIDGE PROOF SUITE FINISHED IN {elapsed_min:.1f} MIN ===")
        ''', "run_suite"),
        _cell('''
        # Print concise executive summary tables directly to stdout.
        from bridge_diagnostics import DOMAINS, DOMAIN_LABELS

        print("\\n================ STEP 1: ZERO-SHOT STAIRCASE vs ADAPTED COCO ================")
        for tag, key in (("BEFORE (@1500 RGB-only)", "step1_detection_before"), ("AFTER (best_ir_teacher)", "step1_detection_after")):
            block = report.get(key)
            if not block:
                continue
            print(f"\\n--- {tag} ---")
            print(f"{'Domain':<22} {'AP':>6} {'AP50':>6} {'AP75':>6} {'AP_S':>6} {'person':>7} {'car':>7} {'bike':>7} | {'TP':>5} {'FN(Miss)':>8} {'FP':>5}")
            for d in DOMAINS:
                c = block["coco"][d]
                e = block["errors"][d]["overall"]
                print(
                    f"{DOMAIN_LABELS[d]:<22} {c['AP']*100:6.2f} {c['AP50']*100:6.2f} {c['AP75']*100:6.2f} "
                    f"{c['AP_small']*100:6.2f} {c['AP50/person']*100:7.2f} {c['AP50/car']*100:7.2f} "
                    f"{c['AP50/bicycle']*100:7.2f} | {e['tp']:5d} {e['fn']:8d} {e['fp']:5d}"
                )

        print("\\n================ STEP 2: MODEL-FREE IMAGE / SPECTRAL / GEOMETRY ================")
        mats = report["step2_image_spectral_geometry"]["matrices"]
        for mname in ("rpsd_global_l1", "intensity_emd_full", "intensity_emd_roi_all", "resnet50_fid"):
            m = mats[mname]
            print(
                f"{mname:<22} | RGB->IR={m['rgb']['ir_real']:.4f} | "
                f"SRD->IR={m['srd']['ir_real']:.4f} | GAN->IR={m['ir_gan']['ir_real']:.4f} | "
                f"RGB->SRD={m['rgb']['srd']:.4f} | SRD->GAN={m['srd']['ir_gan']:.4f}"
            )
        print("\\nGeometric Fidelity vs RGB:")
        for d, g in report["step2_image_spectral_geometry"]["geometric_fidelity_vs_rgb"].items():
            print(
                f"  {DOMAIN_LABELS[d]:<22}: phase_cos={g['phase_cos_img']:.4f} | "
                f"edge_orient_all={g['edge_orient_all']:.4f} | edge_orient_small={g['edge_orient_small']:.4f} | "
                f"edge_iou_small={g['edge_iou_small']:.4f} | ssim_small={g['ssim_small']:.4f}"
            )

        print("\\n================ STEP 3: FCOS FPN FEATURE ALIGNMENT (CANONICAL P3-P5) ================")
        for tag, key in (("BEFORE (@1500)", "step3_feature_space_before"), ("AFTER (best_ir_teacher)", "step3_feature_space_after")):
            st = report.get(key)
            if not st:
                continue
            lvl = st["by_level"]["canonical"]
            print(f"\\n--- {tag} (objects={st['num_objects']}) ---")
            for metric in ("paired_cosine", "linear_cka", "mmd2", "pad"):
                m = lvl[metric]
                print(
                    f"  {metric:<15} | RGB<->IR={m['rgb']['ir_real']:.4f} | "
                    f"RGB<->SRD={m['rgb']['srd']:.4f} | SRD<->GAN={m['srd']['ir_gan']:.4f} | "
                    f"GAN<->IR={m['ir_gan']['ir_real']:.4f} | SRD<->IR={m['srd']['ir_real']:.4f}"
                )

        print("\\n================ STEP 4: INSTANTANEOUS TRANSITION SHOCK (@1500 -> 1501) ================")
        s4 = report["step4_transition_shock"]
        print("Pseudo-label quality (teacher @1500, score>=0.35):")
        for d in DOMAINS:
            o = s4["pseudo_label_shock"][d]["box_pseudo_035"]["overall"]
            hm = s4["pseudo_label_shock"][d]["dense_hm_selector_p3"]
            print(
                f"  {DOMAIN_LABELS[d]:<22}: P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f} "
                f"| DenseHM fg_prec={hm['fg_precision']:.3f} gt_rec={hm['gt_covered_recall']:.3f}"
            )
        print("\\nGradient shock vs RGB reference (all params / backbone / head):")
        for cname, g in s4["gradient_shock"]["candidates"].items():
            print(
                f"  {cname:<24}: cos_all={g['all']['cos_mean']:+.3f} (neg={g['all']['negative_cos_frac']*100:4.0f}%) | "
                f"cos_bb={g['backbone']['cos_mean']:+.3f} | cos_head={g['head']['cos_mean']:+.3f} | "
                f"norm_ratio={g['all']['norm_ratio_mean']:.2f}x | b2b_cos={g['batch_to_batch_cosine']:+.3f}"
            )
        ''', "print_summary"),
        _cell('''
        # Display all core summary charts inline in the rendered Kaggle notebook.
        from IPython.display import display, Image as DisplayImage
        from pathlib import Path

        core_plots = [
            report["plots"].get("step1_staircase"),
            report["plots"]["step2"].get("heatmaps"),
            report["plots"]["step2"].get("rpsd_and_complementarity"),
            report["plots"]["step3"].get("feature_heatmaps"),
            report["plots"]["step3"].get("tsne_canonical"),
            report["plots"]["step3"].get("tsne_per_level"),
            report["plots"]["step3"].get("umap_or_pca_canonical"),
            report["plots"]["step3"].get("per_class_bars"),
            report["plots"].get("step4"),
            report["plots"]["visualizations"]["overviews"].get("detections_bridge_gain"),
            report["plots"]["visualizations"]["overviews"].get("detections_night"),
            report["plots"]["visualizations"]["overviews"].get("clean_domains"),
        ]
        for p in core_plots:
            if p and Path(p).is_file():
                print(">>>", Path(p).name)
                display(DisplayImage(filename=str(p)))
        ''', "display_charts"),
    ])

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "flir_source_manifest": manifest,
            "flir_base_ref": "feat/spectral-intermediate-domain",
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
        default=root / "notebooks/flir_intermediate_bridge_proof_suite.ipynb",
    )
    args = parser.parse_args()
    nb = build_diagnostics_notebook(root, args.output)
    print(
        f"Wrote {args.output} ({len(nb['cells'])} cells, "
        f"{len(nb['metadata']['flir_source_manifest'])} modules)"
    )


if __name__ == "__main__":
    main()
