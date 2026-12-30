"""Unit, flow, bootstrap, and checkpointing tests for the RandomMono-SRD bridge."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from config import (
    AugConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    RandomMonoSRDConfig,
    TrainingConfig,
)
from configs.randommono_srd import RandomMonoSRDConfig as DirectSRDConfig
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from randommono_srd import (
    RandomMonoSRD,
    TargetIRSpectralStats,
    apply_mad_wavelet_denoise,
    apply_noise_gated_dde,
    apply_rpsd_on_mono,
    compute_radial_log_amp,
    detect_letterbox_masks,
    estimate_mad_noise_hh1,
    fit_target_ir_spectral_stats_from_paths,
    fit_target_ir_spectral_stats_from_tensors,
    iswt2d,
    swt2d,
)
from training.data_flow import RouteDataFlow


def _make_synthetic_ir_stats(num_bins: int = 48) -> TargetIRSpectralStats:
    r = torch.linspace(0.0, 1.0, num_bins)
    # Realistic smooth IR spectral decay with moderate high-frequency floor.
    log_mean = -1.2 - 2.6 * r
    log_std = torch.full((num_bins,), 0.25)
    return TargetIRSpectralStats(
        rpsd_log_mean=log_mean,
        rpsd_log_std=log_std,
        img_mean_mu=0.54,
        img_mean_std=0.04,
        img_std_mu=0.25,
        img_std_std=0.04,
        num_images=16,
    )


class RandomMonoSRDConfigTests(unittest.TestCase):
    def test_defaults_and_direct_export(self):
        self.assertIs(RandomMonoSRDConfig, DirectSRDConfig)
        cfg = RandomMonoSRDConfig()
        self.assertEqual(cfg.dirichlet_alpha, 1.5)
        self.assertTrue(cfg.denoise_enabled)
        self.assertEqual(cfg.rpsd_num_bins, 48)
        self.assertEqual(cfg.rpsd_gamma, 0.85)
        self.assertEqual(cfg.dc_blend, 0.55)
        self.assertEqual(cfg.dde_strength, 0.55)

        train_cfg = TrainingConfig()
        self.assertEqual(train_cfg.intermediate_domain, "randommono_srd")
        self.assertEqual(train_cfg.randommono_srd, cfg)
        # Verify spectral-intermediate-domain E5_v2 training defaults.
        self.assertEqual(train_cfg.total_iters, 12000)
        self.assertTrue(train_cfg.aug.strong_aug)
        self.assertFalse(train_cfg.aug.strong_aug_erasing)
        self.assertTrue(train_cfg.aug.strong_aug_stage1_only)
        self.assertEqual(train_cfg.optimizer.min_lr_ratio, 0.25)
        self.assertEqual(train_cfg.optimizer.backbone_lr_mult, 1.0)
        self.assertEqual(train_cfg.grad_accum_steps, 1)
        self.assertEqual(
            train_cfg.bridge_schedule.phase_ratios,
            ((10, 0, 0, 0), (5, 3, 2, 0), (3, 0, 6, 1), (2, 0, 6, 2), (2, 0, 4, 4)),
        )

    def test_invalid_values_are_rejected(self):
        invalid_cases = (
            {"dirichlet_alpha": 0.0},
            {"dirichlet_alpha": -1.0},
            {"dirichlet_alpha": True},
            {"denoise_enabled": 1},
            {"denoise_hh1_scale": -0.1},
            {"rpsd_num_bins": 1},
            {"rpsd_num_bins": True},
            {"rpsd_gamma": -0.1},
            {"rpsd_gamma": 2.5},
            {"rpsd_g_min": 1.5, "rpsd_g_max": 1.0},
            {"dc_blend": 1.2},
            {"dc_gamma_min": 2.0, "dc_gamma_max": 1.0},
            {"dde_strength": -0.1},
            {"dde_gate_k": 0.0},
            {"dde_saturation": 0.0},
            {"stats_max_samples": -1},
            {"stats_seed": -1},
        )
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RandomMonoSRDConfig(**kwargs)

    def test_cli_switches_between_srd_clahe_and_saga_and_parses_srd_flags(self):
        default_cfg = build_training_config(parse_args(["--data_root", "synthetic"]))
        self.assertEqual(default_cfg.intermediate_domain, "randommono_srd")
        self.assertTrue(default_cfg.randommono_srd.denoise_enabled)

        ablation_args = parse_args([
            "--data_root", "synthetic",
            "--intermediate-domain", "randommono_srd",
            "--srd-dirichlet-alpha", "2.0",
            "--no-srd-denoise",
            "--srd-rpsd-num-bins", "32",
            "--srd-rpsd-gamma", "0.7",
            "--srd-dc-blend", "0.4",
            "--srd-dde-strength", "0.35",
            "--srd-stats-max-samples", "128",
            "--srd-stats-seed", "7",
        ])
        ablation_cfg = build_training_config(ablation_args)
        self.assertEqual(ablation_cfg.intermediate_domain, "randommono_srd")
        self.assertEqual(ablation_cfg.randommono_srd.dirichlet_alpha, 2.0)
        self.assertFalse(ablation_cfg.randommono_srd.denoise_enabled)
        self.assertEqual(ablation_cfg.randommono_srd.rpsd_num_bins, 32)
        self.assertEqual(ablation_cfg.randommono_srd.rpsd_gamma, 0.7)
        self.assertEqual(ablation_cfg.randommono_srd.dc_blend, 0.4)
        self.assertEqual(ablation_cfg.randommono_srd.dde_strength, 0.35)
        self.assertEqual(ablation_cfg.randommono_srd.stats_max_samples, 128)
        self.assertEqual(ablation_cfg.randommono_srd.stats_seed, 7)

        legacy_cfg = build_training_config(parse_args([
            "--data_root", "synthetic",
            "--intermediate-domain", "randommono_clahe_bezier",
        ]))
        self.assertEqual(legacy_cfg.intermediate_domain, "randommono_clahe_bezier")


class RandomMonoSRDCoreMathTests(unittest.TestCase):
    def test_swt2d_iswt2d_exact_zero_phase_reconstruction_for_even_odd_and_tiny_shapes(self):
        torch.manual_seed(0)
        for shape in ((2, 1, 64, 80), (1, 1, 65, 83), (1, 1, 8, 8), (1, 1, 4, 3), (1, 1, 1, 1)):
            with self.subTest(shape=shape):
                x = torch.rand(shape)
                ll, details, pad = swt2d(x, levels=2)
                rec = iswt2d(ll, details, pad)
                self.assertEqual(rec.shape, x.shape)
                self.assertLess((x - rec).abs().max().item(), 1e-5)

    def test_mad_wavelet_denoise_reduces_speckle_noise_while_preserving_step_edge(self):
        torch.manual_seed(12)
        clean = torch.full((1, 1, 64, 64), 0.12)
        clean[:, :, 16:48, 20:44] = 0.65
        noisy = (clean + 0.04 * torch.randn_like(clean)).clamp(0.0, 1.0)
        denoised = apply_mad_wavelet_denoise(noisy)

        noise_before = estimate_mad_noise_hh1(noisy).item()
        noise_after = estimate_mad_noise_hh1(denoised).item()
        self.assertLess(noise_after, noise_before * 0.5)
        # Step-edge jump across object boundary remains strong.
        edge_jump = (denoised[0, 0, 32, 32] - denoised[0, 0, 32, 8]).item()
        self.assertGreater(edge_jump, 0.45)

    def test_pre_fft_gamma_dc_avoids_night_gray_veil_and_rpsd_closes_spectral_gap(self):
        torch.manual_seed(5)
        # Dark nighttime synthetic scene: deep sky 0.03, road 0.12, bright object 0.72.
        dark = torch.full((1, 1, 64, 64), 0.03)
        dark[:, :, 32:, :] = 0.12
        dark[:, :, 24:48, 24:36] = 0.72
        stats = _make_synthetic_ir_stats(48)

        src_prof, _ = compute_radial_log_amp(dark, num_bins=48)
        out = apply_rpsd_on_mono(dark, stats, gamma=0.85, jitter_scale=0.0, dc_blend=0.55)
        out_prof, _ = compute_radial_log_amp(out, num_bins=48)

        # Dark night floor stays deep dark (no milky gray veil lifted to >0.15).
        self.assertLess(out.quantile(0.05).item(), 0.12)
        # Spectral L1 distance to target IR curve drops meaningfully.
        dist_before = (src_prof[0] - stats.rpsd_log_mean).abs().mean().item()
        dist_after = (out_prof[0] - stats.rpsd_log_mean).abs().mean().item()
        self.assertLess(dist_after, dist_before)

    def test_noise_gated_dde_boosts_edges_without_amplifying_subthreshold_noise(self):
        torch.manual_seed(21)
        base = torch.full((1, 1, 64, 64), 0.25)
        base[:, :, 20:44, 24:40] = 0.55
        noisy = (base + 0.008 * torch.randn_like(base)).clamp(0.0, 1.0)
        boosted = apply_noise_gated_dde(noisy, strength=0.55, gate_k=2.5, saturation=0.14)

        edge_before = (noisy[0, 0, 32, 24] - noisy[0, 0, 32, 23]).abs().item()
        edge_after = (boosted[0, 0, 32, 24] - boosted[0, 0, 32, 23]).abs().item()
        self.assertGreater(edge_after, edge_before)
        # Flat corner noise should barely move.
        bg_std_before = noisy[0, 0, :14, :14].std().item()
        bg_std_after = boosted[0, 0, :14, :14].std().item()
        self.assertLess(bg_std_after, bg_std_before * 1.15)

    def test_letterbox_masks_isolate_warped_black_borders_without_touching_interior_shadows(self):
        # 30% left/right black padding + an interior 8x8 pitch-black shadow inside the scene.
        img = torch.full((1, 3, 64, 100), 0.30)
        img[:, :, :, :15] = 0.0
        img[:, :, :, 85:] = 0.0
        img[:, :, 28:36, 46:54] = 0.0  # genuine interior shadow

        border_pad, interior_mask = detect_letterbox_masks(img)
        self.assertTrue(bool(border_pad[0, 0, :, :15].all()))
        self.assertTrue(bool(border_pad[0, 0, :, 85:].all()))
        # Interior dark shadow is NOT border-connected, so it must stay valid (not padding!).
        self.assertFalse(bool(border_pad[0, 0, 28:36, 46:54].any()))
        # Eroded interior excludes both padding and the 2px transition strip next to it.
        self.assertFalse(bool(interior_mask[0, 0, :, :17].any()))
        self.assertFalse(bool(interior_mask[0, 0, :, 83:].any()))
        self.assertTrue(bool(interior_mask[0, 0, :, 18:82].all()))

    def test_letterbox_night_image_preserves_true_mad_noise_and_avoids_overbright_sky(self):
        torch.manual_seed(99)
        # Noisy night scene with 30% left/right black warp padding (like FLIR_07748).
        scene = (0.28 + 0.03 * torch.randn(1, 3, 64, 100)).clamp(0.05, 0.95)
        padded = scene.clone()
        padded[:, :, :, :15] = 0.0
        padded[:, :, :, 85:] = 0.0

        border_pad, interior_mask = detect_letterbox_masks(padded)
        sigma_unmasked = estimate_mad_noise_hh1(padded[:, :1]).item()
        sigma_masked = estimate_mad_noise_hh1(padded[:, :1], valid_mask=interior_mask).item()
        sigma_true = estimate_mad_noise_hh1(scene[:, :1]).item()
        # Unmasked MAD severely underestimates noise due to 30% zero padding; masked MAD matches truth.
        self.assertLess(sigma_unmasked, sigma_true * 0.75)
        self.assertAlmostEqual(sigma_masked, sigma_true, delta=0.005)

        stats = _make_synthetic_ir_stats(48)
        bridge = RandomMonoSRD(stats=stats)
        torch.manual_seed(42)
        (out_padded,) = bridge.make_views(padded, (0.0,))
        # Black padding borders stay cleanly at 0.0 (zero gray bleed).
        self.assertEqual(out_padded[0, 0, :, :15].max().item(), 0.0)
        self.assertEqual(out_padded[0, 0, :, 85:].max().item(), 0.0)
        # Interior night sky is denoised cleanly and NOT over-lifted past 0.45.
        interior_mean = out_padded[0, 0, :, 20:80].mean().item()
        interior_mad = estimate_mad_noise_hh1(out_padded[:, :1], valid_mask=interior_mask).item()
        self.assertLess(interior_mean, 0.44)
        self.assertLess(interior_mad, sigma_true * 0.65)


class RandomMonoSRDBridgeAndIntegrationTests(unittest.TestCase):
    def test_alpha_one_is_exact_clone_without_consuming_rng(self):
        bridge = RandomMonoSRD(stats=_make_synthetic_ir_stats())
        images = torch.rand(2, 3, 24, 32)
        rng_before = torch.get_rng_state().clone()
        student, teacher = bridge.make_views(images, (1.0, 1.0))
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertTrue(torch.equal(student, images))
        self.assertTrue(torch.equal(teacher, images))
        self.assertIsNot(student, images)

    def test_make_views_monochrome_collinearity_determinism_and_container_preservation(self):
        stats = _make_synthetic_ir_stats()
        bridge = RandomMonoSRD(stats=stats)
        batch = torch.rand(2, 3, 32, 48, dtype=torch.float32)

        torch.manual_seed(77)
        v0, v25, v50, v100 = bridge.make_views(batch, (0.0, 0.25, 0.5, 1.0))
        self.assertEqual(v0.shape, batch.shape)
        self.assertEqual(v0.dtype, batch.dtype)
        self.assertTrue(bool(((v0 >= 0.0) & (v0 <= 1.0)).all()))
        torch.testing.assert_close(v0[:, 0], v0[:, 1])
        torch.testing.assert_close(v0[:, 0], v0[:, 2])
        torch.testing.assert_close(v25, 0.25 * batch + 0.75 * v0, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(v50, 0.50 * batch + 0.50 * v0, atol=1e-6, rtol=0.0)
        self.assertTrue(torch.equal(v100, batch))

        torch.manual_seed(77)
        v0_b, v25_b, v50_b, v100_b = bridge.make_views(batch, (0.0, 0.25, 0.5, 1.0))
        self.assertTrue(torch.equal(v0, v0_b))
        self.assertTrue(torch.equal(v25, v25_b))
        self.assertTrue(torch.equal(v50, v50_b))
        self.assertTrue(torch.equal(v100, v100_b))

        seq_in = [torch.rand(3, 17, 23, dtype=torch.float16), torch.rand(3, 21, 15, dtype=torch.float16)]
        (seq_out,) = bridge.make_views(seq_in, (0.0,))
        self.assertIsInstance(seq_out, tuple)
        for src, dst in zip(seq_in, seq_out):
            self.assertEqual(dst.shape, src.shape)
            self.assertEqual(dst.dtype, src.dtype)
            torch.testing.assert_close(dst[0], dst[1])

    def test_route_data_flow_has_zero_gt_box_shortcut_and_supports_switching_domains(self):
        image = torch.rand(1, 3, 24, 32)
        t_with_box = {"boxes": torch.tensor([[2.0, 2.0, 14.0, 14.0]]), "labels": torch.tensor([0])}
        t_empty = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}
        stats = _make_synthetic_ir_stats()

        for mode in ("randommono_srd", "randommono_clahe_bezier"):
            with self.subTest(mode=mode):
                cfg = TrainingConfig(
                    intermediate_domain=mode,
                    aug=AugConfig(hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0, strong_aug=False),
                )
                aug_a = StudentAugmentor(cfg)
                aug_b = StudentAugmentor(cfg)
                if mode == "randommono_srd":
                    aug_a.randommono_srd.set_target_stats(stats)
                    aug_b.randommono_srd.set_target_stats(stats)
                flow_a = RouteDataFlow([(image, [t_with_box], ("s",))], None, device="cpu", augmentor=aug_a)
                flow_b = RouteDataFlow([(image, [t_empty], ("s",))], None, device="cpu", augmentor=aug_b)
                torch.manual_seed(13)
                out_a = flow_a.prepare(source_domain="rgb", use_gt=True, student_alpha=0.0, teacher_alpha=1.0)
                torch.manual_seed(13)
                out_b = flow_b.prepare(source_domain="rgb", use_gt=True, student_alpha=0.0, teacher_alpha=1.0)
                self.assertTrue(torch.equal(out_a["student_images"], out_b["student_images"]))
                self.assertTrue(torch.equal(out_a["teacher_images"], out_b["teacher_images"]))

    def test_fit_target_stats_from_paths_and_tensors_and_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            tensors = []
            for idx in range(4):
                arr = np.clip(
                    np.linspace(20 + idx * 10, 220, 32 * 40, dtype=np.float32).reshape(32, 40),
                    0, 255,
                ).astype(np.uint8)
                p = root / f"ir_{idx}.jpeg"
                Image.fromarray(arr, mode="L").save(p)
                paths.append(p)
                tensors.append(torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0).repeat(3, 1, 1))

            stats_p = fit_target_ir_spectral_stats_from_paths(paths, num_bins=32, max_samples=3, seed=42)
            self.assertEqual(stats_p.num_bins, 32)
            self.assertEqual(stats_p.num_images, 3)

            stats_t = fit_target_ir_spectral_stats_from_tensors([torch.stack(tensors)], num_bins=32, max_samples=4)
            self.assertEqual(stats_t.num_bins, 32)
            self.assertEqual(stats_t.num_images, 4)

            # Verify weights_only=True checkpoint persistence round-trip.
            from test_curriculum_wrapper_integration import build_config, build_trainer

            cfg = build_config(output_dir=str(root / "ckpt_out"))
            trainer, _, _, _ = build_trainer(cfg)
            full_stats = _make_synthetic_ir_stats(48)
            trainer.data_flow.augmentor.randommono_srd.set_target_stats(full_stats)
            trainer.save_checkpoint("srd_run.pth")

            ckpt_path = root / "ckpt_out" / "srd_run.pth"
            payload = torch.load(ckpt_path, weights_only=True)
            self.assertEqual(set(payload["metadata"]), {"model"})
            self.assertIn("ir_spectral_stats", payload)

            resumed, _, _, _ = build_trainer(cfg)
            self.assertIsNone(resumed.data_flow.augmentor.randommono_srd.stats)
            resumed.load_checkpoint(str(ckpt_path))
            restored = resumed.data_flow.augmentor.randommono_srd.stats
            self.assertIsNotNone(restored)
            torch.testing.assert_close(restored.rpsd_log_mean, full_stats.rpsd_log_mean)
            torch.testing.assert_close(restored.rpsd_log_std, full_stats.rpsd_log_std)
            self.assertAlmostEqual(restored.img_mean_mu, full_stats.img_mean_mu, places=6)

    def test_bootstrap_fits_srd_stats_strictly_on_disjoint_unlabeled_ir_train(self):
        from models.cyclegan_generator import CycleGANGenerator
        from training.bootstrap import build_training
        from training.gan_bridge import FrozenGANTranslator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "JPEGImages").mkdir()
            (root / "Annotations").mkdir()
            train_stems = [f"FLIR_{i:05d}_PreviewData" for i in range(6)]
            val_stems = ["FLIR_00099_PreviewData"]
            (root / "align_train.txt").write_text("\n".join(train_stems) + "\n", encoding="utf-8")
            (root / "align_validation.txt").write_text("\n".join(val_stems) + "\n", encoding="utf-8")
            for idx, stem in enumerate(train_stems + val_stems):
                rgb_name = stem.replace("_PreviewData", "") + "_RGB.jpg"
                Image.new("RGB", (32, 32), color=(80, 120, 160)).save(root / "JPEGImages" / rgb_name)
                # Give second half (disjoint ir_train) distinct brightness (~0.60) vs val (~0.10).
                ir_val = 155 if stem in train_stems[3:] else 25
                Image.new("L", (32, 32), color=ir_val).save(root / "JPEGImages" / f"{stem}.jpeg")
                (root / "Annotations" / f"{stem}.xml").write_text(
                    "<annotation><object><name>car</name>"
                    "<bndbox><xmin>4</xmin><ymin>4</ymin><xmax>20</xmax><ymax>20</ymax></bndbox>"
                    "</object></annotation>",
                    encoding="utf-8",
                )
            # Remove XML from second half to prove unlabeled IR train requires no annotations.
            for stem in train_stems[3:]:
                (root / "Annotations" / f"{stem}.xml").unlink()

            ckpt = root / "gen.pth"
            torch.save({"epoch": 1, "netG": CycleGANGenerator(ngf=4).state_dict()}, ckpt)
            cfg = TrainingConfig(
                workflow="gan_bridge",
                intermediate_domain="randommono_srd",
                device="cpu",
                total_iters=10,
                output_dir=str(root / "out"),
                model=FCOSModelConfig(weights=None, pretrained_backbone=False),
                gan_bridge=GANBridgeConfig(checkpoint=str(ckpt)),
            )
            cfg.data.root = str(root)
            cfg.loader.train.batch_size = 2
            cfg.loader.train.num_workers = 0
            cfg.loader.eval.batch_size = 1
            cfg.loader.eval.num_workers = 0

            import logging
            with mock.patch(
                "training.bootstrap.load_gan_translator",
                return_value=FrozenGANTranslator(CycleGANGenerator(ngf=4)),
            ):
                trainer = build_training(cfg, logger=logging.getLogger("test_srd_bootstrap"))

            stats = trainer.data_flow.augmentor.randommono_srd.stats
            self.assertIsNotNone(stats)
            self.assertEqual(stats.num_images, 3)
            # Fitted strictly on disjoint ir_train (~155/255 = 0.608), NOT first half or val (25/255 = 0.098).
            self.assertAlmostEqual(stats.img_mean_mu, 155.0 / 255.0, places=2)


if __name__ == "__main__":
    unittest.main()
