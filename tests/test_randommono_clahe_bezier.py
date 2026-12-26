"""Unit and flow tests for the RandomMono + light CLAHE + Random Bezier bridge."""

import unittest

import numpy as np
import torch

import configs.data as data_configs
from configs.randommono_clahe_bezier import RandomMonoCLAHEBezierConfig as DirectDomainConfig
from configs.saga import SoftSAGAConfig as DirectSAGAConfig
from config import AugConfig, RandomMonoCLAHEBezierConfig, SoftSAGAConfig, TrainingConfig
from data.augmentations import StudentAugmentor
from example_flir import build_training_config, parse_args
from randommono_clahe_bezier import (
    RandomMonoCLAHEBezier,
    apply_lut,
    cubic_bezier_lut,
)
from training.data_flow import RouteDataFlow


class IntermediateDomainConfigTests(unittest.TestCase):
    def test_config_modules_separate_general_data_from_intermediate_domains(self):
        self.assertIs(RandomMonoCLAHEBezierConfig, DirectDomainConfig)
        self.assertIs(SoftSAGAConfig, DirectSAGAConfig)
        self.assertFalse(hasattr(data_configs, "SoftSAGAConfig"))
        self.assertFalse(hasattr(data_configs, "IntermediateDomainConfig"))
        self.assertFalse(hasattr(data_configs, "RandomMonoCLAHEBezierConfig"))
        self.assertEqual(
            set(data_configs.__all__),
            {"DataConfig", "TrainLoaderConfig", "EvalLoaderConfig", "DataLoaderConfig", "AugConfig"},
        )

    def test_defaults_and_valid_overrides(self):
        cfg = RandomMonoCLAHEBezierConfig()
        self.assertEqual(cfg.clahe_clip_limit, 2.0)
        self.assertEqual(cfg.clahe_tile_grid_size, 8)
        self.assertEqual(cfg.clahe_strength, 0.5)
        self.assertEqual(cfg.bezier_prob, 0.8)
        self.assertEqual(cfg.bezier_invert_prob, 0.0)

        train_cfg = TrainingConfig()
        self.assertEqual(train_cfg.intermediate_domain, "randommono_srd")
        self.assertEqual(train_cfg.randommono_clahe_bezier, cfg)

        clahe_train_cfg = TrainingConfig(intermediate_domain="randommono_clahe_bezier")
        self.assertEqual(clahe_train_cfg.intermediate_domain, "randommono_clahe_bezier")

        saga_train_cfg = TrainingConfig(intermediate_domain="saga")
        self.assertEqual(saga_train_cfg.intermediate_domain, "saga")

    def test_invalid_values_are_rejected(self):
        with self.assertRaises(ValueError):
            TrainingConfig(intermediate_domain="unknown")

        invalid_kwargs = (
            {"clahe_clip_limit": -0.1},
            {"clahe_clip_limit": float("nan")},
            {"clahe_clip_limit": True},
            {"clahe_tile_grid_size": 0},
            {"clahe_tile_grid_size": -4},
            {"clahe_tile_grid_size": True},
            {"clahe_tile_grid_size": 4.5},
            {"clahe_strength": -0.01},
            {"clahe_strength": 1.01},
            {"clahe_strength": float("inf")},
            {"clahe_strength": False},
            {"bezier_prob": -0.1},
            {"bezier_prob": 1.2},
            {"bezier_invert_prob": -0.1},
            {"bezier_invert_prob": 1.5},
        )
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RandomMonoCLAHEBezierConfig(**kwargs)

    def test_cli_parses_intermediate_domain_options(self):
        args = parse_args([
            "--data_root", "synthetic",
            "--intermediate-domain", "randommono_clahe_bezier",
            "--clahe-clip-limit", "1.5",
            "--clahe-tile-grid-size", "4",
            "--clahe-strength", "0.4",
            "--bezier-prob", "0.9",
            "--bezier-invert-prob", "0.25",
        ])
        config = build_training_config(args)
        self.assertEqual(config.intermediate_domain, "randommono_clahe_bezier")
        self.assertEqual(
            config.randommono_clahe_bezier,
            RandomMonoCLAHEBezierConfig(
                clahe_clip_limit=1.5,
                clahe_tile_grid_size=4,
                clahe_strength=0.4,
                bezier_prob=0.9,
                bezier_invert_prob=0.25,
            ),
        )


class CubicBezierLUTTests(unittest.TestCase):
    def test_positive_lut_is_strictly_increasing_with_exact_endpoints(self):
        for coords in (
            (0.15, 0.85, 0.85, 0.15),
            (0.2, 0.1, 0.8, 0.9),
            (0.9, 0.2, 0.1, 0.8),
        ):
            lut = cubic_bezier_lut(*coords, inverted=False)
            self.assertEqual(lut.shape, (256,))
            self.assertAlmostEqual(lut[0].item(), 0.0, places=6)
            self.assertAlmostEqual(lut[-1].item(), 1.0, places=6)
            self.assertTrue(bool((lut[1:] > lut[:-1]).all()))

    def test_inverted_lut_is_strictly_decreasing_with_exact_endpoints(self):
        for coords in (
            (0.15, 0.85, 0.85, 0.15),
            (0.2, 0.1, 0.8, 0.9),
            (0.9, 0.2, 0.1, 0.8),
        ):
            lut = cubic_bezier_lut(*coords, inverted=True)
            self.assertAlmostEqual(lut[0].item(), 1.0, places=6)
            self.assertAlmostEqual(lut[-1].item(), 0.0, places=6)
            self.assertTrue(bool((lut[1:] < lut[:-1]).all()))

    def test_apply_lut_interpolates_continuously(self):
        lut = torch.linspace(0.0, 1.0, 256)
        ramp = torch.linspace(0.0, 1.0, 1000).reshape(20, 50)
        mapped = apply_lut(ramp, lut)
        torch.testing.assert_close(mapped, ramp, atol=1e-6, rtol=0.0)

    def test_invalid_lut_arguments_raise(self):
        with self.assertRaises(ValueError):
            cubic_bezier_lut(0.0, 0.5, 0.5, 0.5)
        with self.assertRaises(ValueError):
            cubic_bezier_lut(0.5, 0.5, 0.5, 0.5, lut_size=1)


class RandomMonoCLAHEBezierTests(unittest.TestCase):
    def test_alpha_one_is_exact_identity_without_consuming_rng_or_clahe(self):
        calls = 0

        def fail_clahe(_):
            nonlocal calls
            calls += 1
            raise AssertionError("CLAHE must not run when all alphas are 1.0")

        bridge = RandomMonoCLAHEBezier(clahe_fn=fail_clahe)
        images = torch.rand(2, 3, 16, 16)
        rng_before = torch.get_rng_state().clone()
        student, teacher = bridge.make_views(images, (1.0, 1.0))
        self.assertEqual(calls, 0)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertTrue(torch.equal(student, images))
        self.assertTrue(torch.equal(teacher, images))
        self.assertIsNot(student, images)

    def test_alpha_zero_outputs_monochrome_and_preserves_container_and_dtype(self):
        torch.manual_seed(11)
        bridge = RandomMonoCLAHEBezier()
        batch = torch.rand(2, 3, 24, 32, dtype=torch.float32)
        (view,) = bridge.make_views(batch, (0.0,))
        self.assertEqual(view.shape, batch.shape)
        self.assertEqual(view.dtype, batch.dtype)
        self.assertTrue(bool(((view >= 0.0) & (view <= 1.0)).all()))
        torch.testing.assert_close(view[:, 0], view[:, 1])
        torch.testing.assert_close(view[:, 0], view[:, 2])

        seq_in = [torch.rand(3, 12, 16, dtype=torch.float16), torch.rand(3, 20, 10, dtype=torch.float16)]
        (seq_out,) = bridge.make_views(seq_in, (0.0,))
        self.assertIsInstance(seq_out, tuple)
        self.assertEqual(len(seq_out), 2)
        for src, dst in zip(seq_in, seq_out):
            self.assertEqual(dst.shape, src.shape)
            self.assertEqual(dst.dtype, src.dtype)
            torch.testing.assert_close(dst[0], dst[1])

    def test_real_opencv_clahe_lifts_dark_low_contrast_regions_without_blurring_edges(self):
        # Synthetic nighttime scene: dark cyclist silhouette (0.12) on dark background (0.04)
        # alongside a bright streetlamp (0.95).
        image = torch.full((1, 3, 64, 64), 0.04)
        image[:, :, 20:44, 16:28] = 0.12
        image[:, :, 4:10, 50:58] = 0.95
        cfg_no_clahe = RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=0.0, clahe_strength=0.0, bezier_prob=0.0,
        )
        cfg_clahe = RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=2.0, clahe_tile_grid_size=8, clahe_strength=0.5, bezier_prob=0.0,
        )
        torch.manual_seed(3)
        (plain,) = RandomMonoCLAHEBezier(cfg_no_clahe).make_views(image, (0.0,))
        torch.manual_seed(3)
        (enhanced,) = RandomMonoCLAHEBezier(cfg_clahe).make_views(image, (0.0,))

        plain_contrast = (plain[0, 0, 30, 22] - plain[0, 0, 30, 4]).item()
        clahe_contrast = (enhanced[0, 0, 30, 22] - enhanced[0, 0, 30, 4]).item()
        self.assertGreater(clahe_contrast, plain_contrast)
        self.assertTrue(torch.isfinite(enhanced).all())
        self.assertTrue(bool(((enhanced >= 0.0) & (enhanced <= 1.0)).all()))

    def test_clahe_disabled_when_clip_or_strength_is_zero(self):
        def fail_clahe(_):
            raise AssertionError("CLAHE must be skipped when disabled")

        image = torch.rand(1, 3, 16, 16)
        for cfg in (
            RandomMonoCLAHEBezierConfig(clahe_clip_limit=0.0, clahe_strength=0.5),
            RandomMonoCLAHEBezierConfig(clahe_clip_limit=2.0, clahe_strength=0.0),
        ):
            (out,) = RandomMonoCLAHEBezier(cfg, clahe_fn=fail_clahe).make_views(image, (0.0,))
            self.assertEqual(out.shape, image.shape)

    def test_inverted_bezier_preserves_contrast_at_alpha_half_and_keeps_alpha_high_positive(self):
        # Grayscale dark-object (0.15) on bright background (0.85): naive linear
        # alpha=0.5 blending with an inverted endpoint would cancel to flat ~0.5 gray.
        image = torch.full((1, 3, 32, 32), 0.85)
        image[:, :, 10:22, 10:22] = 0.15
        cfg = RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=0.0,
            clahe_strength=0.0,
            bezier_prob=1.0,
            bezier_invert_prob=1.0,
        )
        torch.manual_seed(42)
        view_0, view_25, view_50, view_75 = RandomMonoCLAHEBezier(cfg).make_views(
            image, (0.0, 0.25, 0.50, 0.75)
        )
        # At alpha <= 0.5: dark object is strictly brighter than bright background (inverted!),
        # and contrast is preserved instead of canceling out at alpha=0.50.
        for label, view in (("0.0", view_0), ("0.25", view_25), ("0.50", view_50)):
            with self.subTest(alpha=label):
                obj_val = view[0, 0, 16, 16].item()
                bg_val = view[0, 0, 2, 2].item()
                self.assertGreater(obj_val - bg_val, 0.25)

        # At alpha = 0.75 (near-RGB for RGB teacher): object remains darker than background.
        self.assertLess(view_75[0, 0, 16, 16].item(), view_75[0, 0, 2, 2].item())

    def test_shared_endpoint_collinearity_for_positive_views_and_determinism(self):
        image = torch.rand(2, 3, 16, 16)
        cfg = RandomMonoCLAHEBezierConfig(bezier_prob=1.0, bezier_invert_prob=0.0)
        torch.manual_seed(123)
        v0, v25, v50 = RandomMonoCLAHEBezier(cfg).make_views(image, (0.0, 0.25, 0.50))
        torch.testing.assert_close(v25, 0.25 * image + 0.75 * v0, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(v50, 0.50 * image + 0.50 * v0, atol=1e-6, rtol=0.0)

        torch.manual_seed(123)
        v0_b, v25_b, v50_b = RandomMonoCLAHEBezier(cfg).make_views(image, (0.0, 0.25, 0.50))
        self.assertTrue(torch.equal(v0, v0_b))
        self.assertTrue(torch.equal(v25, v25_b))
        self.assertTrue(torch.equal(v50, v50_b))

    def test_route_data_flow_is_invariant_to_gt_boxes_in_default_mode(self):
        image = torch.rand(1, 3, 24, 24)
        config = TrainingConfig(
            intermediate_domain="randommono_clahe_bezier",
            aug=AugConfig(hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0, strong_aug=False),
        )
        t_with_box = {"boxes": torch.tensor([[2.0, 2.0, 14.0, 14.0]]), "labels": torch.tensor([0])}
        t_empty = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}

        flow_a = RouteDataFlow([(image, [t_with_box], ("s",))], None, device="cpu", augmentor=StudentAugmentor(config))
        flow_b = RouteDataFlow([(image, [t_empty], ("s",))], None, device="cpu", augmentor=StudentAugmentor(config))

        torch.manual_seed(9)
        out_a = flow_a.prepare(source_domain="rgb", use_gt=True, student_alpha=0.25, teacher_alpha=0.50)
        torch.manual_seed(9)
        out_b = flow_b.prepare(source_domain="rgb", use_gt=True, student_alpha=0.25, teacher_alpha=0.50)
        self.assertTrue(torch.equal(out_a["student_images"], out_b["student_images"]))
        self.assertTrue(torch.equal(out_a["teacher_images"], out_b["teacher_images"]))

    def test_invalid_inputs_and_bad_clahe_outputs_are_rejected(self):
        bridge = RandomMonoCLAHEBezier()
        for bad_img in (
            torch.zeros(3, 8, 8),
            torch.zeros(1, 1, 8, 8),
            torch.zeros(0, 3, 8, 8),
            torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
            torch.full((1, 3, 8, 8), float("nan")),
            torch.full((1, 3, 8, 8), 1.5),
            torch.full((1, 3, 8, 8), -0.1),
        ):
            with self.subTest(shape=bad_img.shape, dtype=bad_img.dtype), self.assertRaises(ValueError):
                bridge.make_views(bad_img, (0.5,))
        for bad_alpha in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(alpha=bad_alpha), self.assertRaises(ValueError):
                bridge.make_views(torch.zeros(1, 3, 8, 8), (bad_alpha,))
        bad_clahe = RandomMonoCLAHEBezier(clahe_fn=lambda arr: np.full((2, 2), np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "CLAHE"):
            bad_clahe.make_views(torch.zeros(1, 3, 8, 8), (0.5,))


if __name__ == "__main__":
    unittest.main()
