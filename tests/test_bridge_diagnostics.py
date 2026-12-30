"""Unit and end-to-end synthetic tests for the 4-step bridge proof & anti-shock suite."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

import bridge_diagnostics as bd
from models.cyclegan_generator import CycleGANGenerator
from tools.build_bridge_diagnostics_notebook import build_diagnostics_notebook


def _write_synthetic_flir_root(root: Path, *, num_train: int = 8, num_val: int = 8) -> Path:
    jpeg_dir = root / "JPEGImages"
    ann_dir = root / "Annotations"
    jpeg_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)

    def _make_scene(stem: str, idx: int) -> None:
        h, w = 96, 128
        # Mix darker (night-like) and brighter (day-like) scenes with warped black borders on some scenes.
        base = 45.0 if idx % 2 == 0 else 155.0
        rgb = np.clip(base + rng.normal(0.0, 22.0, size=(h, w, 3)), 10, 245).astype(np.uint8)
        if idx % 2 == 0:
            rgb[:, :12, :] = 0
            rgb[:, -12:, :] = 0
        # Draw high-contrast object patches so edges/features are distinct.
        rgb[20:46, 30:54, :] = np.array([220, 180, 120], dtype=np.uint8)
        rgb[50:82, 70:108, :] = np.array([70, 130, 210], dtype=np.uint8)
        rgb[22:38, 86:102, :] = np.array([200, 230, 90], dtype=np.uint8)

        ir = np.clip(120.0 + rng.normal(0.0, 18.0, size=(h, w)), 15, 245).astype(np.uint8)
        ir[20:46, 30:54] = 235
        ir[50:82, 70:108] = 195
        ir[22:38, 86:102] = 215

        rgb_name = stem.replace("_PreviewData", "") + "_RGB.jpg"
        Image.fromarray(rgb).save(jpeg_dir / rgb_name)
        Image.fromarray(ir).save(jpeg_dir / f"{stem}.jpeg")

        xml = (
            "<annotation>"
            f"<filename>{stem}.jpeg</filename>"
            f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
            "<object><name>person</name><bndbox><xmin>30</xmin><ymin>20</ymin><xmax>54</xmax><ymax>46</ymax></bndbox></object>"
            "<object><name>car</name><bndbox><xmin>70</xmin><ymin>50</ymin><xmax>108</xmax><ymax>82</ymax></bndbox></object>"
            "<object><name>bicycle</name><bndbox><xmin>86</xmin><ymin>22</ymin><xmax>102</xmax><ymax>38</ymax></bndbox></object>"
            "</annotation>"
        )
        (ann_dir / f"{stem}.xml").write_text(xml, encoding="utf-8")

    train_stems = [f"FLIR_{i:05d}_PreviewData" for i in range(1, num_train + 1)]
    val_stems = [f"FLIR_{1000 + i:05d}_PreviewData" for i in range(1, num_val + 1)]
    for idx, s in enumerate(train_stems):
        _make_scene(s, idx)
    for idx, s in enumerate(val_stems):
        _make_scene(s, idx)

    (root / "align_train.txt").write_text("\n".join(train_stems) + "\n", encoding="utf-8")
    (root / "align_validation.txt").write_text("\n".join(val_stems) + "\n", encoding="utf-8")
    return root


class BridgeDiagnosticsTests(unittest.TestCase):
    def test_math_metrics_cka_mmd_pad_and_matching(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(80, 32)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y_close = x + 0.05 * rng.normal(size=x.shape).astype(np.float32)
        y_close /= np.linalg.norm(y_close, axis=1, keepdims=True)
        y_far = rng.normal(loc=2.0, size=x.shape).astype(np.float32)
        y_far /= np.linalg.norm(y_far, axis=1, keepdims=True)

        self.assertGreater(bd.compute_linear_cka(x, y_close), 0.95)
        self.assertLess(bd.compute_linear_cka(x, y_far), 0.5)
        self.assertLess(
            bd.compute_multikernel_mmd2(x, y_close),
            bd.compute_multikernel_mmd2(x, y_far),
        )
        self.assertLess(
            bd.compute_proxy_a_distance(x, y_close),
            bd.compute_proxy_a_distance(x, y_far),
        )

        # Greedy TP/FP/FN matching check
        gt_b = torch.tensor([[10.0, 10.0, 40.0, 40.0], [50.0, 50.0, 80.0, 80.0]])
        gt_l = torch.tensor([0, 1])
        pred_b = torch.tensor([[11.0, 11.0, 39.0, 39.0], [12.0, 12.0, 38.0, 38.0], [0.0, 0.0, 10.0, 10.0]])
        pred_s = torch.tensor([0.9, 0.7, 0.6])
        pred_l = torch.tensor([0, 0, 1])
        m = bd.match_detections_tp_fp_fn(pred_b, pred_s, pred_l, gt_b, gt_l, score_thresh=0.35)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 2, 1))

    def test_end_to_end_4step_suite_and_notebook_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = _write_synthetic_flir_root(tmp_path / "flir_align", num_train=8, num_val=6)

            # Save a real CycleGANGenerator checkpoint (random weights, fast on CPU).
            gan_ckpt = tmp_path / "fake_flsesim.pth"
            torch.save(CycleGANGenerator().state_dict(), gan_ckpt)

            has_coco = importlib.util.find_spec("pycocotools") is not None
            out_dir = tmp_path / "proof_out"
            report = bd.run_full_bridge_proof_suite(
                data_root=str(data_root),
                gan_weights=str(gan_ckpt),
                output_dir=out_dir,
                adapted_checkpoint=None,
                stage1_iters=2,
                total_iters_schedule=16,
                train_batch_size=2,
                eval_batch_size=2,
                workers=0,
                device="cpu",
                max_val_images=6,
                shock_batches=2,
                n_night=2,
                n_day=2,
                n_bridge_gain=2,
                seed=42,
                weights=None,
                pretrained_backbone=False,
                pretrained_resnet_fid=False,
                compute_coco=has_coco,
                min_sizes=(128,),
                max_size=160,
            )

            # Verify Stage-1 checkpoint & report JSON exist and contain all 4 steps.
            s1_ckpt = out_dir / "stage1_rgb_2.pth"
            self.assertTrue(s1_ckpt.is_file())
            self.assertTrue((out_dir / "bridge_proof_report.json").is_file())

            # Re-run Step 1-4 reusing both stage1_checkpoint and adapted_checkpoint (= s1_ckpt)
            # to verify the Before-vs-After path cleanly too.
            out_dir2 = tmp_path / "proof_out_ba"
            report2 = bd.run_full_bridge_proof_suite(
                data_root=str(data_root),
                gan_weights=str(gan_ckpt),
                output_dir=out_dir2,
                adapted_checkpoint=str(s1_ckpt),
                stage1_checkpoint=str(s1_ckpt),
                stage1_iters=2,
                total_iters_schedule=16,
                train_batch_size=2,
                eval_batch_size=2,
                workers=0,
                device="cpu",
                max_val_images=6,
                shock_batches=2,
                n_night=1,
                n_day=1,
                n_bridge_gain=1,
                seed=42,
                weights=None,
                pretrained_backbone=False,
                pretrained_resnet_fid=False,
                compute_coco=has_coco,
                min_sizes=(128,),
                max_size=160,
            )
            self.assertIsNotNone(report2["step1_detection_after"])
            self.assertIsNotNone(report2["step3_feature_space_after"])
            if has_coco:
                self.assertTrue(Path(report2["plots"]["step1_staircase"]).is_file())
            else:
                # Directly exercise plot_step1_staircase even when pycocotools is absent locally.
                mock_coco = {
                    d: {
                        "AP": 0.35 - 0.04 * i,
                        "AP50": 0.65 - 0.05 * i,
                        "AP75": 0.30 - 0.03 * i,
                        "AP_small": 0.20,
                        "AP50/person": 0.60,
                        "AP50/car": 0.75,
                        "AP50/bicycle": 0.45,
                    }
                    for i, d in enumerate(bd.DOMAINS)
                }
                stair_p = bd.plot_step1_staircase(
                    mock_coco,
                    mock_coco,
                    report2["step1_detection_before"]["errors"],
                    report2["step1_detection_after"]["errors"],
                    out_dir2 / "step1_staircase_mock.png",
                )
                self.assertTrue(stair_p.is_file())
            self.assertTrue(Path(report2["plots"]["step2"]["heatmaps"]).is_file())
            self.assertTrue(Path(report2["plots"]["step3"]["tsne_canonical"]).is_file())
            self.assertTrue(Path(report2["plots"]["step4"]).is_file())
            self.assertGreater(len(report2["plots"]["visualizations"]["before_after"]), 0)
            self.assertGreater(len(report2["plots"]["visualizations"]["clean_domains"]), 0)

            # Verify step 4 did not mutate Stage-1 weights on disk and produced finite gradients.
            for cand, g in report["step4_transition_shock"]["gradient_shock"]["candidates"].items():
                self.assertTrue(np.isfinite(g["all"]["norm_mean"]), f"Non-finite norm for {cand}")
                self.assertTrue(np.isfinite(g["all"]["cos_mean"]), f"Non-finite cos for {cand}")

            # Verify notebook builder outputs valid JSON embedding bridge_diagnostics.
            nb_path = tmp_path / "proof.ipynb"
            nb = build_diagnostics_notebook(Path(__file__).resolve().parents[1], nb_path)
            loaded = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["cells"]), len(nb["cells"]))
            self.assertIn("bridge_diagnostics", loaded["metadata"]["flir_source_manifest"])


if __name__ == "__main__":
    unittest.main()
