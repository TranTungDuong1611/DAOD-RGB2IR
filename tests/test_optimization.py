import unittest

import torch
from torch import nn

from config import (
    CurriculumConfig,
    DataLoaderConfig,
    FCOSModelConfig,
    OptimizerConfig,
    TrainLoaderConfig,
    TrainingConfig,
)
from optimization import WarmupCosineLR, build_lr_scheduler, build_optimizer


class OptimizationTests(unittest.TestCase):
    def _config(self, total_iters=40, **optimizer_kwargs):
        return TrainingConfig(
            model=FCOSModelConfig(weights=None, pretrained_backbone=False),
            optimizer=OptimizerConfig(**optimizer_kwargs),
            curriculum=CurriculumConfig(
                phase1_end=10, phase2_end=20, phase3_end=30
            ),
            loader=DataLoaderConfig(train=TrainLoaderConfig(batch_size=4)),
            total_iters=total_iters,
            device="cpu",
        )

    def test_default_lr_scales_from_d3t_reference_batch(self):
        config = self._config()

        self.assertEqual(config.optimizer.base_lr, 0.004)
        self.assertEqual(config.optimizer.warmup_iters, 10)
        self.assertEqual(config.optimizer.cosine_decay_start_fraction, 0.6)
        self.assertEqual(config.optimizer.min_lr_ratio, 0.25)

    def test_optimizer_contains_every_trainable_parameter_once(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
        model[1].bias.requires_grad_(False)
        config = self._config(base_lr=0.002)

        optimizer = build_optimizer(model, config)

        optimized = [p for group in optimizer.param_groups for p in group["params"]]
        expected = [p for p in model.parameters() if p.requires_grad]
        self.assertEqual(len(optimized), len(expected))
        self.assertEqual({id(p) for p in optimized}, {id(p) for p in expected})
        self.assertEqual(optimizer.defaults["lr"], 0.002)

    def test_linear_warmup_flat_plateau_and_cosine_decay(self):
        parameter = nn.Parameter(torch.tensor(1.0))
        # total_iters=10, warmup=2, decay_start=6 (60%), min_lr_ratio=0.25.
        config = self._config(
            total_iters=10,
            base_lr=1.0,
            warmup_iters=2,
            warmup_factor=0.1,
            cosine_decay_start_fraction=0.6,
            min_lr_ratio=0.25,
        )
        optimizer = build_optimizer(nn.ParameterList([parameter]), config)
        scheduler = build_lr_scheduler(optimizer, config)
        self.assertIsInstance(scheduler, WarmupCosineLR)

        observed = [optimizer.param_groups[0]["lr"]]
        for _ in range(11):
            optimizer.step()
            scheduler.step()
            observed.append(optimizer.param_groups[0]["lr"])

        # Step 0..2: linear warmup 0.1 -> 0.55 -> 1.0
        self.assertAlmostEqual(observed[0], 0.1, places=6)
        self.assertAlmostEqual(observed[1], 0.55, places=6)
        self.assertAlmostEqual(observed[2], 1.0, places=6)
        # Step 2..6: flat plateau at 1.0
        for step in range(2, 7):
            self.assertAlmostEqual(observed[step], 1.0, places=6)
        # Step 8 (midpoint of [6, 10]): cos(pi/2)=0 -> 0.25 + 0.5 * 0.75 = 0.625
        self.assertAlmostEqual(observed[8], 0.625, places=6)
        # Step 10 (end) and 11 (clamped): min_lr_ratio = 0.25
        self.assertAlmostEqual(observed[10], 0.25, places=6)
        self.assertAlmostEqual(observed[11], 0.25, places=6)
        # Strictly decreasing across cosine decay span [6..10]
        self.assertGreater(observed[6], observed[7])
        self.assertGreater(observed[7], observed[8])
        self.assertGreater(observed[8], observed[9])
        self.assertGreater(observed[9], observed[10])

    def test_optimizer_config_rejects_invalid_cosine_settings(self):
        for kwargs in (
            {"cosine_decay_start_fraction": -0.1},
            {"cosine_decay_start_fraction": 1.1},
            {"min_lr_ratio": 0.0},
            {"min_lr_ratio": 1.2},
            {"min_lr_ratio": float("nan")},
            {"backbone_lr_mult": 0.0},
            {"backbone_lr_mult": -0.2},
            {"backbone_lr_mult": float("nan")},
            {"backbone_lr_mult": float("inf")},
            {"backbone_lr_mult": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OptimizerConfig(**kwargs)

    def test_backbone_lr_mult_splits_only_backbone_body_and_tracks_cosine_schedule(self):
        class _FakeBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Linear(2, 2)
                self.fpn = nn.Linear(2, 2)

        class _FakeDetector(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = _FakeBackbone()
                self.head = nn.Linear(2, 1)

        class _FakeWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = nn.Module()
                self.adapter.detector = _FakeDetector()

        model = _FakeWrapper()

        # Default backbone_lr_mult == 1.0 keeps a single param group.
        cfg_default = self._config(base_lr=0.004, backbone_lr_mult=1.0)
        opt_default = build_optimizer(model, cfg_default)
        self.assertEqual(len(opt_default.param_groups), 1)
        self.assertAlmostEqual(opt_default.param_groups[0]["lr"], 0.004, places=8)

        # Differential LR splits FPN+head (group 0) vs backbone.body (group 1).
        cfg_diff = self._config(
            total_iters=10,
            base_lr=1.0,
            warmup_iters=2,
            warmup_factor=0.1,
            cosine_decay_start_fraction=0.6,
            min_lr_ratio=0.25,
            backbone_lr_mult=0.25,
        )
        opt_diff = build_optimizer(model, cfg_diff)
        self.assertEqual(len(opt_diff.param_groups), 2)
        self.assertAlmostEqual(opt_diff.param_groups[0]["lr"], 1.0, places=8)
        self.assertAlmostEqual(opt_diff.param_groups[1]["lr"], 0.25, places=8)

        body_ids = {id(p) for p in model.adapter.detector.backbone.body.parameters()}
        other_ids = {
            id(p)
            for p in (
                *model.adapter.detector.backbone.fpn.parameters(),
                *model.adapter.detector.head.parameters(),
            )
        }
        self.assertEqual({id(p) for p in opt_diff.param_groups[0]["params"]}, other_ids)
        self.assertEqual({id(p) for p in opt_diff.param_groups[1]["params"]}, body_ids)

        scheduler = build_lr_scheduler(opt_diff, cfg_diff)
        for _ in range(10):
            self.assertAlmostEqual(
                opt_diff.param_groups[1]["lr"],
                0.25 * opt_diff.param_groups[0]["lr"],
                places=6,
            )
            opt_diff.step()
            scheduler.step()

        # Fully frozen backbone.body gracefully omits the empty group.
        for p in model.adapter.detector.backbone.body.parameters():
            p.requires_grad_(False)
        opt_frozen = build_optimizer(model, cfg_diff)
        self.assertEqual(len(opt_frozen.param_groups), 1)
        self.assertEqual({id(p) for p in opt_frozen.param_groups[0]["params"]}, other_ids)

    def test_scheduler_state_roundtrip_restores_iteration(self):
        config = self._config(
            total_iters=20,
            base_lr=1.0,
            warmup_iters=4,
            warmup_factor=0.1,
            cosine_decay_start_fraction=0.6,
            min_lr_ratio=0.25,
        )
        first_parameter = nn.Parameter(torch.tensor(1.0))
        first_optimizer = build_optimizer(
            nn.ParameterList([first_parameter]), config
        )
        first_scheduler = build_lr_scheduler(first_optimizer, config)
        for _ in range(15):
            first_optimizer.step()
            first_scheduler.step()

        different_config = self._config(
            total_iters=100,
            base_lr=1.0,
            warmup_iters=1,
            warmup_factor=1.0,
            cosine_decay_start_fraction=0.9,
            min_lr_ratio=0.5,
        )
        second_parameter = nn.Parameter(torch.tensor(1.0))
        second_optimizer = build_optimizer(
            nn.ParameterList([second_parameter]), different_config
        )
        second_scheduler = build_lr_scheduler(second_optimizer, different_config)
        second_optimizer.load_state_dict(first_optimizer.state_dict())
        second_scheduler.load_state_dict(first_scheduler.state_dict())

        self.assertEqual(second_scheduler.last_epoch, first_scheduler.last_epoch)
        self.assertAlmostEqual(
            second_optimizer.param_groups[0]["lr"],
            first_optimizer.param_groups[0]["lr"],
            places=6,
        )
        first_optimizer.step()
        first_scheduler.step()
        second_optimizer.step()
        second_scheduler.step()
        self.assertAlmostEqual(
            second_optimizer.param_groups[0]["lr"],
            first_optimizer.param_groups[0]["lr"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
