"""Verification for the standalone KAIST Kaggle training notebook."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks/kaist_flsesim_bridge_privileged_rgb_kd_11k.ipynb"


def _cell_text(cell):
    return "".join(cell["source"])


class KAISTKaggleNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.build_kaist_kaggle_notebook import build_notebook

        cls.notebook = build_notebook(ROOT)

    def test_builder_is_deterministic_valid_and_matches_checked_in_notebook(self):
        from tools.build_kaist_kaggle_notebook import build_notebook

        rebuilt = build_notebook(ROOT)
        self.assertEqual(self.notebook, rebuilt)
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["nbformat_minor"], 5)
        self.assertEqual(self.notebook["metadata"]["dataset"], "kaist")

        ids = [cell["id"] for cell in self.notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))

        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                src = _cell_text(cell)
                if cell["metadata"].get("flir_role") == "source":
                    header, body = src.split("\n", 1)
                    self.assertTrue(header.startswith("%%flir_module "))
                    compile(body, header, "exec")
                else:
                    compile(src, cell["id"], "exec")

        self.assertTrue(NOTEBOOK_PATH.is_file())
        self.assertEqual(json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8")), self.notebook)

    def test_embedded_modules_include_kaist_and_match_canonical_files_verbatim(self):
        manifest = self.notebook["metadata"]["flir_source_manifest"]
        expected_modules = {
            "config",
            "data.kaist",
            "data.kaist_splits",
            "data.dataloaders",
            "example_flir",
            "evaluate_coco",
            "notebook_support",
            "training.bootstrap",
        }
        self.assertTrue(expected_modules.issubset(manifest))

        source_cells = {
            cell["metadata"]["flir_module"]: _cell_text(cell)
            for cell in self.notebook["cells"]
            if cell["metadata"].get("flir_role") == "source"
        }
        for name, item in manifest.items():
            if item["path"] is None:
                self.assertNotIn(name, source_cells)
                continue
            disk_source = (ROOT / item["path"]).read_text(encoding="utf-8")
            self.assertEqual(item["sha256"], hashlib.sha256(disk_source.encode()).hexdigest())
            self.assertEqual(source_cells[name], f"%%flir_module {name}\n" + disk_source)

    def test_settings_match_kaist_d3t_and_privileged_rgb_kd_defaults(self):
        from config import DataConfig, TrainingConfig
        from tools.build_kaist_kaggle_notebook import SETTINGS

        defaults = TrainingConfig(data=DataConfig(dataset="kaist"))
        self.assertEqual(SETTINGS["dataset"], "kaist")
        self.assertEqual(SETTINGS["data_root"], "/kaggle/input/datasets/adlteam/kaist-dataset")
        self.assertEqual(
            SETTINGS["annotation_root"],
            "/kaggle/input/datasets/phamduccuong05/kaist-annotations/kaist-paired",
        )
        self.assertEqual(
            SETTINGS["gan_weights"],
            "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth",
        )
        self.assertIsNone(SETTINGS["split_dir"])
        self.assertFalse(SETTINGS["kaist_include_empty_val"])
        self.assertFalse(SETTINGS["kaist_no_cyclist"])
        self.assertFalse(SETTINGS["kaist_keep_heavy_occlusion"])
        self.assertEqual(SETTINGS["workflow"], "gan_bridge")
        self.assertEqual(SETTINGS["total_iters"], 11000)
        self.assertEqual(
            SETTINGS["bridge_phase_fractions"],
            (0.13636, 0.31818, 0.54545, 0.81818, 1.0),
        )
        self.assertEqual(SETTINGS["batch_size"], 4)
        self.assertEqual(SETTINGS["workers"], 0)
        self.assertEqual(SETTINGS["kd_class_balance_share"], 0.0)
        self.assertEqual(SETTINGS["kd_class_min_hm_scales"], (1.0,))
        self.assertEqual(SETTINGS["rgb_rfs_threshold"], 0.0)
        self.assertEqual(SETTINGS["eval_model_key"], "all")
        self.assertEqual(
            SETTINGS["bridge_inter_privileged_rgb_weights"],
            defaults.gan_bridge.inter_privileged_rgb_weights,
        )
        self.assertEqual(
            SETTINGS["bridge_ir_gan_privileged_rgb_weights"],
            defaults.gan_bridge.ir_gan_privileged_rgb_weights,
        )

    def test_isolated_ipython_execution_builds_kaist_config_and_eval_args(self):
        code = f"""
import json
from pathlib import Path
from IPython.core.interactiveshell import InteractiveShell

nb = json.loads(Path({str(NOTEBOOK_PATH)!r}).read_text(encoding="utf-8"))
shell = InteractiveShell.instance()
roles = ("module_setup", "source", "loader", "settings")
for cell in nb["cells"]:
    if cell["metadata"].get("flir_role") in roles:
        result = shell.run_cell("".join(cell["source"]))
        assert result.error_in_exec is None, repr(result.error_in_exec)
        assert result.error_before_exec is None, repr(result.error_before_exec)

ns = shell.user_ns
import data.kaist
import data.kaist_splits
import example_flir
import notebook_support

assert getattr(data.kaist, "__embedded_flir__", False) is True
assert data.kaist_splits.__file__.startswith("/__flir_embedded__/")

train_args = notebook_support.make_training_args(ns["SETTINGS"])
with notebook_support.teacher_threshold_overrides(ns["SETTINGS"]):
    cfg = example_flir.build_training_config(train_args)

assert cfg.data.dataset == "kaist"
assert cfg.data.root == "/kaggle/input/datasets/adlteam/kaist-dataset"
assert cfg.data.annotation_root == "/kaggle/input/datasets/phamduccuong05/kaist-annotations/kaist-paired"
assert cfg.data.split_dir is None
assert cfg.data.kaist_eval_nonempty_only is True
assert cfg.data.kaist_include_cyclist is True
assert cfg.data.kaist_ignore_heavy_occlusion is True
assert cfg.model.num_classes == 1
assert cfg.model.class_names == ("person",)
assert cfg.distill.class_min_hm_scales == (1.0,)
assert cfg.distill.class_balance_min_share == 0.0
assert cfg.data.rgb_rfs_threshold == 0.0
assert cfg.workflow == "gan_bridge"
assert cfg.gan_bridge.checkpoint == "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth"
assert cfg.total_iters == 11000
assert cfg.bridge_schedule.phase_fractions == (0.13636, 0.31818, 0.54545, 0.81818, 1.0)
assert cfg.bridge_schedule.phase_ends(cfg.total_iters) == (1500, 3500, 6000, 9000, 11000)
assert cfg.optimizer.base_lr == 0.004

eval_args = notebook_support.make_eval_args(
    ns["SETTINGS"], "/tmp/best_model.pth", "/tmp/out.json"
)
assert eval_args.dataset == "kaist"
assert eval_args.data_root == "/kaggle/input/datasets/adlteam/kaist-dataset"
assert eval_args.annotation_root == "/kaggle/input/datasets/phamduccuong05/kaist-annotations/kaist-paired"
assert eval_args.split_dir is None
assert eval_args.include_empty_val is False
assert eval_args.no_cyclist_as_person is False
assert eval_args.keep_heavy_occlusion is False
assert eval_args.model_key == "all"
"""
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                part for part in env.get("PYTHONPATH", "").split(os.pathsep)
                if part and Path(part).resolve() != ROOT
            )
            run = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "-"],
                input=code,
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=90,
            )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_eval_cell_passes_kaist_dataset_and_annotation_root_for_both_checkpoints(self):
        import evaluate_coco
        import notebook_support

        eval_cells = [
            _cell_text(cell)
            for cell in self.notebook["cells"]
            if cell["metadata"].get("flir_role") == "eval"
        ]
        self.assertEqual(len(eval_cells), 1)
        eval_source = eval_cells[0]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            best_model = out_dir / "best_model.pth"
            best_ir_teacher = out_dir / "best_ir_teacher.pth"
            best_model.touch()
            best_ir_teacher.touch()

            recorded = []

            def fake_evaluate(args):
                recorded.append((
                    Path(args.checkpoint).name,
                    args.dataset,
                    args.annotation_root,
                    args.include_empty_val,
                    args.model_key,
                    Path(args.output).name,
                ))
                return {"student": {"AP50": 0.5}, "ir_teacher": {"AP50": 0.55}, "rgb_teacher": {"AP50": 0.3}}

            ns = {
                "SETTINGS": {
                    "dataset": "kaist",
                    "data_root": str(Path(tmp) / "kaist-dataset"),
                    "annotation_root": str(Path(tmp) / "kaist-paired"),
                    "split_dir": None,
                    "kaist_include_empty_val": False,
                    "kaist_no_cyclist": False,
                    "kaist_keep_heavy_occlusion": False,
                    "output_dir": str(out_dir),
                    "eval_batch_size": 4,
                    "workers": 0,
                    "device": "cpu",
                    "eval_checkpoint": None,
                    "eval_model_key": "all",
                },
                "notebook_support": notebook_support,
            }
            with mock.patch.object(evaluate_coco, "evaluate", side_effect=fake_evaluate):
                exec(compile(eval_source, "<kaist_eval_cell>", "exec"), ns)

            self.assertEqual(
                recorded,
                [
                    (
                        "best_model.pth",
                        "kaist",
                        str(Path(tmp) / "kaist-paired"),
                        False,
                        "all",
                        "coco_kaist_ir_best_model_all.json",
                    ),
                    (
                        "best_ir_teacher.pth",
                        "kaist",
                        str(Path(tmp) / "kaist-paired"),
                        False,
                        "all",
                        "coco_kaist_ir_best_ir_teacher_all.json",
                    ),
                ],
            )

    def test_save_bridge_preview_works_on_kaist_gan_bridge(self):
        from models.cyclegan_generator import CycleGANGenerator
        from notebook_support import make_training_args, save_bridge_preview
        from training.gan_bridge import FrozenGANTranslator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "kaist-dataset"
            ann_dir = root / "kaist-paired-ds"
            out_dir = root / "out"
            stems = [
                "set00/V000/I00001",
                "set00/V000/I00002",
                "set03/V000/I00001",
                "set03/V000/I00002",
            ]
            splits_dir = ann_dir / "kaist-paired" / "splits"
            splits_dir.mkdir(parents=True)
            (splits_dir / "trainval.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
            for stem in stems:
                s, v, f = stem.split("/")
                vis = img_dir / s / v / "visible"
                ir = img_dir / s / v / "lwir"
                vis.mkdir(parents=True, exist_ok=True)
                ir.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 24), color=(120, 80, 40)).save(vis / f"{f}.jpg")
                Image.new("L", (32, 24), color=100).save(ir / f"{f}.jpg")
                ann_vis = ann_dir / "kaist-paired" / "annotations" / s / v / "visible"
                ann_vis.mkdir(parents=True, exist_ok=True)
                (ann_vis / f"{f}.txt").write_text(
                    "% bbGt version=3\nperson 3 3 10 14 0 0 0 0 0 0 0\n",
                    encoding="utf-8",
                )

            ckpt = root / "flsesim_resume_latest.pth"
            torch.save({"epoch": 39, "netG": CycleGANGenerator(ngf=4).state_dict()}, ckpt)
            args = make_training_args({
                "dataset": "kaist",
                "data_root": str(img_dir),
                "annotation_root": str(ann_dir),
                "output_dir": str(out_dir),
                "device": "cpu",
                "workflow": "gan_bridge",
                "gan_weights": str(ckpt),
                "kd_class_balance_share": 0.0,
                "kd_class_min_hm_scales": (1.0,),
                "rgb_rfs_threshold": 0.0,
            })

            tiny_translator = FrozenGANTranslator(CycleGANGenerator(ngf=4))
            before = torch.random.get_rng_state().clone()
            with mock.patch("training.gan_bridge.load_gan_translator", return_value=tiny_translator):
                preview = save_bridge_preview(args, count=2)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertTrue(preview.is_file())
            with Image.open(preview) as image:
                self.assertEqual(image.size, (280 * 3, (224 + 26) * 2))


if __name__ == "__main__":
    unittest.main()
