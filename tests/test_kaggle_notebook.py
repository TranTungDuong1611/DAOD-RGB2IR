"""Verification for the standalone Kaggle training notebook and notebook_support."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb"


def _cell_text(cell):
    return "".join(cell["source"])


class KaggleNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.build_kaggle_notebook import build_notebook

        cls.notebook = build_notebook(ROOT)

    def test_builder_is_deterministic_valid_and_matches_checked_in_notebook(self):
        from tools.build_kaggle_notebook import build_notebook

        rebuilt = build_notebook(ROOT)
        self.assertEqual(self.notebook, rebuilt)
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["nbformat_minor"], 5)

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

    def test_embedded_modules_match_canonical_files_verbatim(self):
        manifest = self.notebook["metadata"]["flir_source_manifest"]
        expected_modules = {
            "config",
            "randommono_clahe_bezier",
            "randommono_srd",
            "configs.randommono_clahe_bezier",
            "configs.randommono_srd",
            "configs.saga",
            "configs.gan_bridge",
            "configs.distillation",
            "configs.loss",
            "training.gan_bridge",
            "training.step_policy",
            "training.loss_flow",
            "trainer",
            "example_flir",
            "evaluate_coco",
            "notebook_support",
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

    def test_settings_preserve_flir_flsesim_and_feature_consistency_defaults(self):
        from config import TrainingConfig
        from tools.build_kaggle_notebook import SETTINGS

        defaults = TrainingConfig()
        self.assertEqual(SETTINGS["data_root"], "/kaggle/input/datasets/tungduong123qwe/flir-dataset/align")
        self.assertEqual(
            SETTINGS["gan_weights"],
            "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth",
        )
        self.assertEqual(SETTINGS["workflow"], "gan_bridge")
        self.assertEqual(SETTINGS["teacher_mode"], defaults.teacher_mode)
        self.assertEqual(SETTINGS["intermediate_domain"], defaults.intermediate_domain)
        self.assertEqual(SETTINGS["intermediate_domain"], "randommono_srd")
        self.assertEqual(SETTINGS["clahe_clip_limit"], defaults.randommono_clahe_bezier.clahe_clip_limit)
        self.assertEqual(SETTINGS["clahe_tile_grid_size"], defaults.randommono_clahe_bezier.clahe_tile_grid_size)
        self.assertEqual(SETTINGS["clahe_strength"], defaults.randommono_clahe_bezier.clahe_strength)
        self.assertEqual(SETTINGS["bezier_prob"], defaults.randommono_clahe_bezier.bezier_prob)
        self.assertEqual(SETTINGS["bezier_invert_prob"], defaults.randommono_clahe_bezier.bezier_invert_prob)
        self.assertEqual(SETTINGS["srd_dirichlet_alpha"], defaults.randommono_srd.dirichlet_alpha)
        self.assertEqual(SETTINGS["srd_denoise"], defaults.randommono_srd.denoise_enabled)
        self.assertEqual(SETTINGS["srd_denoise_hh1_scale"], defaults.randommono_srd.denoise_hh1_scale)
        self.assertEqual(SETTINGS["srd_denoise_edge1_scale"], defaults.randommono_srd.denoise_edge1_scale)
        self.assertEqual(SETTINGS["srd_denoise_hh2_scale"], defaults.randommono_srd.denoise_hh2_scale)
        self.assertEqual(SETTINGS["srd_rpsd_num_bins"], defaults.randommono_srd.rpsd_num_bins)
        self.assertEqual(SETTINGS["srd_rpsd_gamma"], defaults.randommono_srd.rpsd_gamma)
        self.assertEqual(SETTINGS["srd_rpsd_jitter_scale"], defaults.randommono_srd.rpsd_jitter_scale)
        self.assertEqual(SETTINGS["srd_rpsd_g_min"], defaults.randommono_srd.rpsd_g_min)
        self.assertEqual(SETTINGS["srd_rpsd_g_max"], defaults.randommono_srd.rpsd_g_max)
        self.assertEqual(SETTINGS["srd_dc_blend"], defaults.randommono_srd.dc_blend)
        self.assertEqual(SETTINGS["srd_dc_gamma_min"], defaults.randommono_srd.dc_gamma_min)
        self.assertEqual(SETTINGS["srd_dc_gamma_max"], defaults.randommono_srd.dc_gamma_max)
        self.assertEqual(SETTINGS["srd_dde_strength"], defaults.randommono_srd.dde_strength)
        self.assertEqual(SETTINGS["srd_dde_gate_k"], defaults.randommono_srd.dde_gate_k)
        self.assertEqual(SETTINGS["srd_dde_saturation"], defaults.randommono_srd.dde_saturation)
        self.assertEqual(SETTINGS["srd_stats_max_samples"], defaults.randommono_srd.stats_max_samples)
        self.assertEqual(SETTINGS["srd_stats_seed"], defaults.randommono_srd.stats_seed)
        self.assertEqual(SETTINGS["color_consistency_weight"], defaults.loss.color_consistency_weight)
        self.assertEqual(SETTINGS["gan_feature_consistency_weight"], defaults.loss.gan_feature_consistency_weight)
        self.assertEqual(
            SETTINGS["feature_consistency_stage5_scale"],
            defaults.loss.feature_consistency_stage5_scale,
        )
        self.assertEqual(SETTINGS["color_consistency_levels"], defaults.loss.color_consistency_levels)
        self.assertEqual(SETTINGS["color_consistency_level_weights"], defaults.loss.color_consistency_level_weights)
        self.assertEqual(SETTINGS["color_consistency_assignment"], defaults.loss.color_consistency_assignment)
        self.assertEqual(
            SETTINGS["color_consistency_canonical_scale"],
            defaults.loss.color_consistency_canonical_scale,
        )
        self.assertEqual(SETTINGS["color_consistency_grid_size"], defaults.loss.color_consistency_grid_size)
        self.assertEqual(SETTINGS["color_consistency_metric"], defaults.loss.color_consistency_metric)
        self.assertEqual(
            SETTINGS["color_consistency_use_projector"],
            defaults.loss.color_consistency_use_projector,
        )
        self.assertEqual(
            SETTINGS["pretrained_rgb_teacher"],
            defaults.gan_bridge.pretrained_rgb_teacher,
        )
        self.assertEqual(
            SETTINGS["pretrained_rgb_teacher_key"],
            defaults.gan_bridge.pretrained_rgb_teacher_key,
        )
        self.assertEqual(
            SETTINGS["bridge_ir_real_rgb_weights"],
            defaults.gan_bridge.ir_real_rgb_teacher_weights,
        )
        self.assertEqual(
            SETTINGS["bridge_inter_privileged_rgb_weights"],
            defaults.gan_bridge.inter_privileged_rgb_weights,
        )
        self.assertEqual(
            SETTINGS["bridge_ir_gan_privileged_rgb_weights"],
            defaults.gan_bridge.ir_gan_privileged_rgb_weights,
        )
        self.assertEqual(SETTINGS["eval_model_key"], "all")
        self.assertEqual(SETTINGS["center_sampling_radius"], defaults.model.center_sampling_radius)
        self.assertEqual(SETTINGS["sup_box_loss_type"], defaults.loss.sup_box_loss_type)
        self.assertEqual(SETTINGS["kd_class_balance_share"], defaults.distill.class_balance_min_share)
        self.assertEqual(SETTINGS["kd_class_min_hm_scales"], defaults.distill.class_min_hm_scales)
        self.assertEqual(SETTINGS["rgb_rfs_threshold"], defaults.data.rgb_rfs_threshold)
        self.assertEqual(SETTINGS["blur_prob"], defaults.aug.blur_prob)
        self.assertEqual(SETTINGS["brightness_prob"], defaults.aug.brightness_prob)
        self.assertEqual(SETTINGS["contrast_prob"], defaults.aug.contrast_prob)
        self.assertEqual(SETTINGS["strong_aug"], defaults.aug.strong_aug)
        self.assertEqual(SETTINGS["strong_aug_erasing"], defaults.aug.strong_aug_erasing)
        self.assertEqual(SETTINGS["strong_aug_stage1_only"], defaults.aug.strong_aug_stage1_only)
        self.assertEqual(SETTINGS["mic_prob"], defaults.aug.mic_prob)
        self.assertEqual(SETTINGS["mic_patch_size"], defaults.aug.mic_patch_size)
        self.assertEqual(SETTINGS["mic_mask_ratio"], defaults.aug.mic_mask_ratio)
        self.assertEqual(SETTINGS["lr_decay_start_fraction"], defaults.optimizer.cosine_decay_start_fraction)
        self.assertEqual(SETTINGS["min_lr_ratio"], defaults.optimizer.min_lr_ratio)
        self.assertEqual(SETTINGS["backbone_lr_mult"], defaults.optimizer.backbone_lr_mult)
        self.assertEqual(SETTINGS["trainable_backbone_layers"], defaults.model.trainable_backbone_layers)
        self.assertEqual(SETTINGS["total_iters"], defaults.total_iters)
        self.assertEqual(SETTINGS["bridge_ratios"], defaults.bridge_schedule.phase_ratios)
        self.assertEqual(SETTINGS["bridge_phase_fractions"], defaults.bridge_schedule.phase_fractions)
        self.assertEqual(SETTINGS["batch_size"], defaults.loader.train.batch_size)
        self.assertEqual(SETTINGS["grad_accum_steps"], defaults.grad_accum_steps)
        self.assertEqual(SETTINGS["eval_batch_size"], defaults.loader.eval.batch_size)
        self.assertEqual(SETTINGS["eval_every"], defaults.eval_period)
        self.assertEqual(SETTINGS["log_interval"], defaults.log_interval)
        self.assertEqual(SETTINGS["workers"], 0)
        self.assertIsNone(SETTINGS["resume"])
        # Core codebase teacher thresholds remain untouched.
        self.assertEqual(defaults.distill.rgb_teacher.phase2, (0.020, 0.35))
        self.assertEqual(defaults.distill.rgb_teacher.phase3, (0.040, 0.25))
        self.assertEqual(defaults.distill.rgb_teacher.phase4, (0.060, 0.20))
        self.assertEqual(defaults.distill.ir_teacher.phase2, (0.005, 0.50))
        self.assertEqual(defaults.distill.ir_teacher.phase3, (0.015, 0.35))
        self.assertEqual(defaults.distill.ir_teacher.phase4, (0.015, 0.35))
        # Notebook teacher thresholds match canonical codebase defaults.
        self.assertEqual(SETTINGS["rgb_teacher_thresholds"]["phase2"], defaults.distill.rgb_teacher.phase2)
        self.assertEqual(SETTINGS["rgb_teacher_thresholds"]["phase3"], defaults.distill.rgb_teacher.phase3)
        self.assertEqual(SETTINGS["rgb_teacher_thresholds"]["phase4"], defaults.distill.rgb_teacher.phase4)
        self.assertEqual(SETTINGS["ir_teacher_thresholds"]["phase2"], defaults.distill.ir_teacher.phase2)
        self.assertEqual(SETTINGS["ir_teacher_thresholds"]["phase3"], defaults.distill.ir_teacher.phase3)
        self.assertEqual(SETTINGS["ir_teacher_thresholds"]["phase4"], defaults.distill.ir_teacher.phase4)

    def test_isolated_ipython_execution_without_checkout_loads_and_builds_config(self):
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
import config
import evaluate_coco
import example_flir
import notebook_support

assert getattr(config, "__embedded_flir__", False) is True
assert config.__file__.startswith("/__flir_embedded__/")

train_args = notebook_support.make_training_args(ns["SETTINGS"])
base_cfg = example_flir.build_training_config(train_args)
assert base_cfg.distill.rgb_teacher.phase2 == (0.020, 0.35)
assert base_cfg.distill.ir_teacher.phase2 == (0.005, 0.50)

with notebook_support.teacher_threshold_overrides(ns["SETTINGS"]):
    cfg = example_flir.build_training_config(train_args)

restored_cfg = example_flir.build_training_config(train_args)
assert restored_cfg.distill.rgb_teacher.phase2 == (0.020, 0.35)
assert cfg.workflow == "gan_bridge"
assert cfg.teacher_mode == "two_teacher"
assert cfg.intermediate_domain == "randommono_srd"
assert cfg.randommono_srd.dirichlet_alpha == 1.5
assert cfg.randommono_srd.denoise_enabled is True
assert cfg.randommono_srd.rpsd_num_bins == 48
assert cfg.randommono_srd.dc_blend == 0.55
assert cfg.randommono_srd.dde_strength == 0.55
assert cfg.gan_bridge.pretrained_rgb_teacher is None
assert cfg.gan_bridge.pretrained_rgb_teacher_key == "rgb_teacher"
assert cfg.loss.color_consistency_use_projector is False
assert cfg.gan_bridge.checkpoint == "/kaggle/input/datasets/phamduccuong05/flsesim-epoch-39/flsesim_resume_latest.pth"
assert cfg.gan_bridge.saga_student_alphas == (1.0, 0.0, 0.0, 0.0, 0.0)
assert cfg.gan_bridge.saga_teacher_alphas == (1.0, 1.0, 0.0, 0.0, 0.0)
assert cfg.gan_bridge.saga_teachers == ("none", "rgb", "ir", "ir", "ir")
assert cfg.gan_bridge.ir_real_rgb_teacher_weights == (0.0, 0.0, 0.5, 0.4, 0.3)
assert cfg.gan_bridge.inter_privileged_rgb_weights == (0.0, 0.0, 0.4, 0.3, 0.2)
assert cfg.gan_bridge.ir_gan_privileged_rgb_weights == (0.0, 0.4, 0.3, 0.2, 0.1)
assert ns["SETTINGS"]["eval_model_key"] == "all"
assert cfg.randommono_clahe_bezier.bezier_invert_prob == 0.0
assert cfg.loss.color_consistency_weight == 0.5
assert cfg.loss.gan_feature_consistency_weight == 0.25
assert cfg.loss.feature_consistency_stage5_scale == 0.5
assert cfg.loss.color_consistency_assignment == "fpn_canonical"
assert cfg.loss.color_consistency_canonical_scale == 112.0
assert cfg.loss.color_consistency_grid_size == 3
assert cfg.loss.color_consistency_metric == "cosine"
assert cfg.model.center_sampling_radius == 1.5
assert cfg.loss.sup_box_loss_type == "giou"
assert cfg.distill.class_balance_min_share == 0.15
assert cfg.distill.class_min_hm_scales == (0.9, 1.0, 0.75)
assert cfg.data.rgb_rfs_threshold == 0.25
assert cfg.bridge_schedule.phase_ratios == (
    (10, 0, 0, 0),
    (5, 3, 2, 0),
    (3, 0, 6, 1),
    (2, 0, 6, 2),
    (2, 0, 4, 4),
)
assert cfg.aug.blur_prob == 0.25
assert cfg.aug.brightness_prob == 0.5
assert cfg.aug.contrast_prob == 0.5
assert cfg.aug.strong_aug is True
assert cfg.aug.strong_aug_erasing is False
assert cfg.aug.strong_aug_stage1_only is True
assert cfg.aug.mic_prob == 0.8
assert cfg.aug.mic_patch_size == 32
assert cfg.aug.mic_mask_ratio == 0.35
assert cfg.optimizer.base_lr == 0.004
assert cfg.optimizer.cosine_decay_start_fraction == 0.6
assert cfg.optimizer.min_lr_ratio == 0.25
assert cfg.optimizer.backbone_lr_mult == 1.0
assert cfg.model.trainable_backbone_layers == 3
assert cfg.grad_accum_steps == 1
assert cfg.total_iters == 12000
assert cfg.bridge_schedule.phase_ends(cfg.total_iters) == (1500, 3500, 7000, 10000, 12000)
assert cfg.distill.rgb_teacher.phase2 == (0.020, 0.35)
assert cfg.distill.rgb_teacher.phase3 == (0.040, 0.25)
assert cfg.distill.rgb_teacher.phase4 == (0.060, 0.20)
assert cfg.distill.ir_teacher.phase2 == (0.005, 0.50)
assert cfg.distill.ir_teacher.phase3 == (0.015, 0.35)
assert cfg.distill.ir_teacher.phase4 == (0.015, 0.35)

custom_override = {{
    "rgb_teacher_thresholds": {{"phase2": (0.015, 0.40)}},
    "ir_teacher_thresholds": {{"phase4": (0.020, 0.30)}},
}}
with notebook_support.teacher_threshold_overrides(custom_override):
    overridden_cfg = example_flir.build_training_config(train_args)
assert overridden_cfg.distill.rgb_teacher.phase2 == (0.015, 0.40)
assert overridden_cfg.distill.ir_teacher.phase4 == (0.020, 0.30)
assert example_flir.build_training_config(train_args).distill.ir_teacher.phase4 == (0.015, 0.35)

eval_args = evaluate_coco.parse_args([
    "--checkpoint", "/tmp/best_model.pth",
    "--data-root", "/tmp/flir",
    "--domain", "ir",
    "--model-key", str(ns["SETTINGS"]["eval_model_key"]),
    "--batch-size", "4",
    "--workers", "0",
    "--device", "cpu",
])
assert eval_args.checkpoint == "/tmp/best_model.pth"
assert eval_args.domain == "ir"
assert eval_args.model_key == "all"

# Verify invalid edits to a %%flir_module cell fail cleanly without corrupting state.
registered = ns["EMBEDDED_SOURCES"]["config"]["source"]
try:
    shell.run_cell_magic("flir_module", "config", "def broken(")
except SyntaxError:
    pass
else:
    raise AssertionError("invalid Python accepted")
assert ns["EMBEDDED_SOURCES"]["config"]["source"] == registered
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

    def test_checkpoint_selection_and_disjoint_dataset_validation(self):
        from notebook_support import select_checkpoint, validate_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                select_checkpoint(tmp)
            final = root / "final_model.pth"
            final.touch()
            self.assertEqual(select_checkpoint(tmp), final)
            best = root / "best_model.pth"
            best.touch()
            self.assertEqual(select_checkpoint(tmp), best)
            self.assertEqual(select_checkpoint(tmp, str(final)), final)
            with self.assertRaises(FileNotFoundError):
                select_checkpoint(tmp, str(root / "absent.pth"))
            with self.assertRaisesRegex(FileNotFoundError, "JPEGImages"):
                validate_dataset(tmp, 4)

            (root / "JPEGImages").mkdir()
            (root / "Annotations").mkdir()
            train_stems = [f"FLIR_{i:05d}_PreviewData" for i in range(6)]
            val_stems = ["FLIR_00010_PreviewData"]
            (root / "align_train.txt").write_text("\n".join(train_stems) + "\n", encoding="utf-8")
            (root / "align_validation.txt").write_text("\n".join(val_stems) + "\n", encoding="utf-8")
            for stem in train_stems + val_stems:
                rgb_name = stem.replace("_PreviewData", "") + "_RGB.jpg"
                Image.new("RGB", (16, 16)).save(root / "JPEGImages" / rgb_name)
                Image.new("L", (16, 16)).save(root / "JPEGImages" / f"{stem}.jpeg")
                (root / "Annotations" / f"{stem}.xml").write_text("<annotation></annotation>", encoding="utf-8")
            # Remove XML from second half (unlabeled IR train) to prove only RGB half requires GT XML.
            for stem in train_stems[3:]:
                (root / "Annotations" / f"{stem}.xml").unlink()
            counts = validate_dataset(tmp, 3)
            self.assertEqual(counts, {"rgb_train": 3, "ir_train": 3, "ir_validation": 1})
            with self.assertRaisesRegex(ValueError, "drop_last"):
                validate_dataset(tmp, 4)

    def test_make_training_args_forwards_bridge_clahe_bezier_and_fc_overrides(self):
        from example_flir import build_training_config
        from notebook_support import make_training_args

        args = make_training_args({
            "data_root": "unused",
            "output_dir": "out",
            "workflow": "gan_bridge",
            "gan_weights": "/kaggle/input/flsesim/flsesim_resume_latest.pth",
            "intermediate_domain": "randommono_clahe_bezier",
            "clahe_clip_limit": 2.5,
            "clahe_tile_grid_size": 4,
            "clahe_strength": 0.4,
            "bezier_prob": 0.7,
            "bezier_invert_prob": 0.1,
            "color_consistency_weight": 2.5,
            "gan_feature_consistency_weight": 1.25,
            "feature_consistency_stage5_scale": 0.75,
            "color_consistency_levels": ("p3", "p4"),
            "color_consistency_level_weights": (2.0, 1.0),
            "color_consistency_assignment": "all",
            "color_consistency_canonical_scale": 128.0,
            "color_consistency_grid_size": 1,
            "color_consistency_metric": "l1",
            "center_sampling_radius": 2.0,
            "sup_box_loss_type": "iou",
            "kd_class_balance_share": 0.1,
            "kd_class_min_hm_scales": (0.95, 1.0, 0.8),
            "rgb_rfs_threshold": 0.15,
            "blur_prob": 0.15,
            "brightness_prob": 0.4,
            "contrast_prob": 0.45,
            "strong_aug": False,
            "strong_aug_erasing": False,
            "strong_aug_stage1_only": False,
            "mic_prob": 0.65,
            "mic_patch_size": 16,
            "mic_mask_ratio": 0.25,
            "grad_accum_steps": 2,
            "trainable_backbone_layers": 4,
            "lr_decay_start_fraction": 0.7,
            "min_lr_ratio": 0.2,
            "backbone_lr_mult": 0.25,
            "bridge_ratios": ((10, 0, 0, 0), (5, 3, 2, 0), (3, 3, 3, 1), (2, 2, 4, 2), (2, 1, 3, 4)),
            "bridge_phase_fractions": (0.1, 0.3, 0.5, 0.7, 1.0),
            "bridge_source_sup_weight": 0.75,
            "bridge_saga_student_alphas": (1.0, 0.0, 0.0, 0.0, 0.0),
            "bridge_saga_teacher_alphas": (1.0, 1.0, 0.0, 0.0, 0.0),
            "bridge_saga_teachers": ("none", "rgb", "ir", "ir", "ir"),
            "bridge_ir_real_rgb_weights": (0.0, 0.0, 0.45, 0.35, 0.25),
            "bridge_inter_privileged_rgb_weights": (0.0, 0.0, 0.35, 0.25, 0.15),
            "bridge_ir_gan_privileged_rgb_weights": (0.0, 0.3, 0.2, 0.1, 0.05),
        })
        cfg = build_training_config(args)
        self.assertEqual(cfg.workflow, "gan_bridge")
        self.assertEqual(cfg.gan_bridge.checkpoint, "/kaggle/input/flsesim/flsesim_resume_latest.pth")
        self.assertEqual(cfg.randommono_clahe_bezier.clahe_clip_limit, 2.5)
        self.assertEqual(cfg.randommono_clahe_bezier.clahe_tile_grid_size, 4)
        self.assertEqual(cfg.randommono_clahe_bezier.clahe_strength, 0.4)
        self.assertEqual(cfg.randommono_clahe_bezier.bezier_prob, 0.7)
        self.assertEqual(cfg.randommono_clahe_bezier.bezier_invert_prob, 0.1)
        self.assertEqual(cfg.loss.color_consistency_weight, 2.5)
        self.assertEqual(cfg.loss.gan_feature_consistency_weight, 1.25)
        self.assertEqual(cfg.loss.feature_consistency_stage5_scale, 0.75)
        self.assertEqual(cfg.loss.color_consistency_levels, ("p3", "p4"))
        self.assertEqual(cfg.loss.color_consistency_level_weights, (2.0, 1.0))
        self.assertEqual(cfg.loss.color_consistency_assignment, "all")
        self.assertEqual(cfg.loss.color_consistency_canonical_scale, 128.0)
        self.assertEqual(cfg.loss.color_consistency_grid_size, 1)
        self.assertEqual(cfg.loss.color_consistency_metric, "l1")
        self.assertEqual(cfg.model.center_sampling_radius, 2.0)
        self.assertEqual(cfg.loss.sup_box_loss_type, "iou")
        self.assertEqual(cfg.distill.class_balance_min_share, 0.1)
        self.assertEqual(cfg.distill.class_min_hm_scales, (0.95, 1.0, 0.8))
        self.assertEqual(cfg.data.rgb_rfs_threshold, 0.15)
        self.assertEqual(cfg.aug.blur_prob, 0.15)
        self.assertEqual(cfg.aug.brightness_prob, 0.4)
        self.assertEqual(cfg.aug.contrast_prob, 0.45)
        self.assertFalse(cfg.aug.strong_aug)
        self.assertFalse(cfg.aug.strong_aug_erasing)
        self.assertFalse(cfg.aug.strong_aug_stage1_only)
        self.assertEqual(cfg.aug.mic_prob, 0.65)
        self.assertEqual(cfg.aug.mic_patch_size, 16)
        self.assertEqual(cfg.aug.mic_mask_ratio, 0.25)
        self.assertEqual(cfg.grad_accum_steps, 2)
        self.assertEqual(cfg.model.trainable_backbone_layers, 4)
        self.assertEqual(cfg.optimizer.cosine_decay_start_fraction, 0.7)
        self.assertEqual(cfg.optimizer.min_lr_ratio, 0.2)
        self.assertEqual(cfg.optimizer.backbone_lr_mult, 0.25)
        self.assertAlmostEqual(cfg.optimizer.base_lr, 0.008, places=6)
        self.assertEqual(cfg.bridge_schedule.phase_fractions, (0.1, 0.3, 0.5, 0.7, 1.0))
        self.assertEqual(cfg.gan_bridge.source_sup_weight, 0.75)
        self.assertEqual(cfg.gan_bridge.ir_real_rgb_teacher_weights, (0.0, 0.0, 0.45, 0.35, 0.25))
        self.assertEqual(cfg.gan_bridge.inter_privileged_rgb_weights, (0.0, 0.0, 0.35, 0.25, 0.15))
        self.assertEqual(cfg.gan_bridge.ir_gan_privileged_rgb_weights, (0.0, 0.3, 0.2, 0.1, 0.05))

    def test_save_bridge_preview_renders_three_columns_and_restores_rng(self):
        from models.cyclegan_generator import CycleGANGenerator
        from notebook_support import make_training_args, save_bridge_preview
        from training.gan_bridge import FrozenGANTranslator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "flir"
            out_dir = root / "out"
            (data_dir / "JPEGImages").mkdir(parents=True)
            (data_dir / "Annotations").mkdir(parents=True)
            stems = [f"FLIR_{i:05d}_PreviewData" for i in range(4)]
            (data_dir / "align_train.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
            for stem in stems:
                rgb_name = stem.replace("_PreviewData", "") + "_RGB.jpg"
                Image.new("RGB", (32, 24), color=(120, 80, 40)).save(data_dir / "JPEGImages" / rgb_name)
                Image.new("L", (32, 24), color=100).save(data_dir / "JPEGImages" / f"{stem}.jpeg")
                (data_dir / "Annotations" / f"{stem}.xml").write_text(
                    "<annotation><object><name>car</name>"
                    "<bndbox><xmin>2</xmin><ymin>2</ymin><xmax>14</xmax><ymax>14</ymax></bndbox>"
                    "</object></annotation>",
                    encoding="utf-8",
                )
            ckpt = root / "flsesim_resume_latest.pth"
            torch.save({"epoch": 39, "netG": CycleGANGenerator(ngf=4).state_dict()}, ckpt)
            args = make_training_args({
                "data_root": str(data_dir),
                "output_dir": str(out_dir),
                "device": "cpu",
                "workflow": "gan_bridge",
                "gan_weights": str(ckpt),
            })

            tiny_translator = FrozenGANTranslator(CycleGANGenerator(ngf=4))
            before = torch.random.get_rng_state().clone()
            with mock.patch("training.gan_bridge.load_gan_translator", return_value=tiny_translator):
                preview = save_bridge_preview(args, count=2)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertTrue(preview.is_file())
            with Image.open(preview) as image:
                self.assertEqual(image.size, (280 * 3, (224 + 26) * 2))

    def test_preflight_rejects_missing_gan_checkpoint(self):
        from notebook_support import make_training_args, preflight

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "JPEGImages").mkdir()
            (root / "Annotations").mkdir()
            stems = [f"FLIR_{i:05d}_PreviewData" for i in range(4)]
            (root / "align_train.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
            (root / "align_validation.txt").write_text(stems[0] + "\n", encoding="utf-8")
            for stem in stems:
                rgb_name = stem.replace("_PreviewData", "") + "_RGB.jpg"
                Image.new("RGB", (16, 16)).save(root / "JPEGImages" / rgb_name)
                Image.new("L", (16, 16)).save(root / "JPEGImages" / f"{stem}.jpeg")
                (root / "Annotations" / f"{stem}.xml").write_text("<annotation></annotation>", encoding="utf-8")

            args = make_training_args({
                "data_root": str(root),
                "output_dir": str(root / "out"),
                "device": "cpu",
                "batch_size": 2,
                "workflow": "gan_bridge",
                "gan_weights": str(root / "missing_flsesim.pth"),
            })
            fake_coco_mod = types.ModuleType("pycocotools.coco")
            fake_coco_mod.COCO = object
            fake_pkg = types.ModuleType("pycocotools")
            fake_pkg.coco = fake_coco_mod
            with mock.patch.dict(sys.modules, {"pycocotools": fake_pkg, "pycocotools.coco": fake_coco_mod}):
                with self.assertRaisesRegex(FileNotFoundError, "Missing GAN/F-LSeSim bridge checkpoint"):
                    preflight(args)

    def test_eval_cell_runs_model_key_all_on_best_model_and_best_ir_teacher(self):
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
                recorded.append((Path(args.checkpoint).name, args.model_key, Path(args.output).name))
                return {"student": {"AP": 0.4}, "ir_teacher": {"AP": 0.42}, "rgb_teacher": {"AP": 0.3}}

            ns = {
                "SETTINGS": {
                    "output_dir": str(out_dir),
                    "data_root": str(Path(tmp) / "flir"),
                    "eval_batch_size": 4,
                    "workers": 0,
                    "device": "cpu",
                    "eval_checkpoint": None,
                    "eval_model_key": "all",
                },
                "notebook_support": notebook_support,
            }
            with mock.patch.object(evaluate_coco, "evaluate", side_effect=fake_evaluate):
                exec(compile(eval_source, "<eval_cell>", "exec"), ns)

            self.assertEqual(
                recorded,
                [
                    ("best_model.pth", "all", "coco_ir_best_model_all.json"),
                    ("best_ir_teacher.pth", "all", "coco_ir_best_ir_teacher_all.json"),
                ],
            )

            # Explicit eval_checkpoint evaluates only that checkpoint with eval_model_key.
            recorded.clear()
            ns["SETTINGS"]["eval_checkpoint"] = str(best_ir_teacher)
            with mock.patch.object(evaluate_coco, "evaluate", side_effect=fake_evaluate):
                exec(compile(eval_source, "<eval_cell>", "exec"), ns)

            self.assertEqual(
                recorded,
                [("best_ir_teacher.pth", "all", "coco_ir_best_ir_teacher_all.json")],
            )


if __name__ == "__main__":
    unittest.main()
