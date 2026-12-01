import sys
import unittest
from unittest import mock

import torch
from torch import nn

from example_flir import build_training_config, parse_args
from training.bootstrap import move_model_trio_to_device
from config import CurriculumConfig, FCOSModelConfig, Phase
from models.fcos_adapter import ClassificationInitMode


class EntrypointConfigTests(unittest.TestCase):
    def test_cli_and_direct_config_share_defaults_for_each_run_budget(self):
        from dataclasses import asdict
        from config import DataConfig, TrainingConfig

        for budget, boundaries in [(1, (1, 1, 1)), (4, (1, 2, 3)),
                                    (100, (20, 50, 80)), (10000, (2000, 5000, 8000))]:
            with self.subTest(budget=budget), mock.patch.object(sys, "argv", [
                "example_flir.py", "--data_root", "synthetic", "--total_iters", str(budget),
            ]):
                cli = build_training_config(parse_args())
                direct = TrainingConfig(total_iters=budget, data=DataConfig(root="synthetic"))
                self.assertEqual((direct.curriculum.phase1_end, direct.curriculum.phase2_end,
                                  direct.curriculum.phase3_end), boundaries)
                self.assertEqual(asdict(cli), asdict(direct))

    def test_cli_interleaved_mode_changes_the_effective_route_sequence(self):
        from scheduler import CurriculumScheduler

        with mock.patch.object(sys, "argv", [
            "example_flir.py", "--data_root", "synthetic", "--total_iters", "10",
            "--phase1-end", "0", "--phase2-end", "10", "--phase3-end", "10",
            "--domain-sampling", "interleaved",
        ]):
            config = build_training_config(parse_args())
        schedule = CurriculumScheduler(config)
        self.assertEqual(schedule.get_next_step(0), "p2_rgb_flow")
        self.assertEqual(schedule.get_next_step(1), "p2_ir_flow")

    def test_phase4_rgb_sampling_rejects_invalid_fractions(self):
        for ratio in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    CurriculumConfig(phase4_rgb_sampling_ratio=ratio)

    def test_phase4_rgb_sampling_defaults_to_twenty_percent(self):
        with mock.patch.object(
            sys, "argv", ["example_flir.py", "--data_root", "synthetic"]
        ):
            config = build_training_config(parse_args())
        self.assertEqual(getattr(config.curriculum, "phase4_rgb_sampling_ratio", None), 0.2)

    def test_cli_can_disable_phase4_rgb_sampling(self):
        with mock.patch.object(
            sys, "argv",
            ["example_flir.py", "--data_root", "synthetic", "--phase4-rgb-ratio", "0"],
        ):
            try:
                args = parse_args()
            except SystemExit:
                self.fail("The phase-4 RGB ratio option must be accepted by the CLI")
        config = build_training_config(args)
        self.assertEqual(config.curriculum.phase4_rgb_sampling_ratio, 0.0)

    def test_phase4_rgb_route_provides_supervision_without_teacher_updates(self):
        with mock.patch.object(
            sys, "argv", ["example_flir.py", "--data_root", "synthetic"]
        ):
            config = build_training_config(parse_args())

        route = config.mid_routing.get_routing("p4_rgb_supervised")
        self.assertTrue(route.use_gt)
        self.assertEqual(route.student_saga_level, "rgb")
        self.assertEqual(route.teacher_saga_level, "rgb")
        self.assertEqual(route.teacher_names, ())
        self.assertEqual(route.ema_target, "none")
        self.assertEqual(config.loss.get_phase_weights(Phase.PHASE4_IR_FOCUS), (1.0, 1.0))

    def test_default_resize_schedule_matches_d3t(self):
        with mock.patch.object(
            sys, "argv", ["example_flir.py", "--data_root", "synthetic"]
        ):
            config = build_training_config(parse_args())

        self.assertEqual(
            config.model.min_sizes,
            (640, 672, 704, 736, 768, 800),
        )
        self.assertEqual(config.model.max_size, 1333)

    def test_default_center_sampling_uses_fcos_v2_radius(self):
        with mock.patch.object(
            sys, "argv", ["example_flir.py", "--data_root", "synthetic"]
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.model.center_sampling_radius, 1.5)

    def test_default_hm_settings_match_d3t(self):
        with mock.patch.object(
            sys, "argv", ["example_flir.py", "--data_root", "synthetic"]
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.distill.hm_alpha, 0.5)
        self.assertEqual(config.distill.hm_beta, 0.5)
        self.assertEqual(config.distill.un_regular_alpha, 1.0)

    def test_cli_can_override_hm_settings(self):
        with mock.patch.object(
            sys,
            "argv",
            [
                "example_flir.py",
                "--data_root",
                "synthetic",
                "--hm-alpha",
                "0.25",
                "--hm-beta",
                "0.75",
                "--un-regular-alpha",
                "2.5",
            ],
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.distill.hm_alpha, 0.25)
        self.assertEqual(config.distill.hm_beta, 0.75)
        self.assertEqual(config.distill.un_regular_alpha, 2.5)

    def test_default_ema_start_matches_phase_two_start(self):
        with mock.patch.object(
            sys,
            "argv",
            [
                "example_flir.py",
                "--data_root",
                "synthetic",
                "--total_iters",
                "100",
            ],
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.curriculum.phase1_end, 20)
        self.assertEqual(config.ema.start_steps, config.curriculum.phase1_end)

    def test_explicit_ema_start_overrides_phase_boundary_default(self):
        with mock.patch.object(
            sys,
            "argv",
            [
                "example_flir.py",
                "--data_root",
                "synthetic",
                "--total_iters",
                "100",
                "--ema-start",
                "35",
            ],
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.ema.start_steps, 35)

    def test_cli_can_set_explicit_curriculum_phase_boundaries(self):
        with mock.patch.object(
            sys,
            "argv",
            [
                "example_flir.py",
                "--data_root",
                "synthetic",
                "--total_iters",
                "40000",
                "--phase1-end",
                "2000",
                "--phase2-end",
                "10000",
                "--phase3-end",
                "25000",
            ],
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.curriculum.phase1_end, 2000)
        self.assertEqual(config.curriculum.phase2_end, 10000)
        self.assertEqual(config.curriculum.phase3_end, 25000)
        self.assertEqual(config.ema.start_steps, 2000)

    def test_default_score_threshold_matches_d3t_fcos_evaluation(self):
        with mock.patch.object(
            sys, "argv", ["example_flir.py", "--data_root", "synthetic"]
        ):
            config = build_training_config(parse_args())

        self.assertEqual(config.model.score_thresh, 0.05)
        self.assertEqual(FCOSModelConfig().score_thresh, 0.05)

    def test_move_model_trio_accepts_a_missing_teacher(self):
        student = nn.Linear(1, 1)
        rgb_teacher = nn.Linear(1, 1)

        moved = move_model_trio_to_device(
            student, rgb_teacher, None, torch.device("cpu")
        )

        self.assertIs(moved[0], student)
        self.assertIs(moved[1], rgb_teacher)
        self.assertIsNone(moved[2])
        self.assertEqual(next(student.parameters()).device.type, "cpu")

    def test_cli_values_are_reflected_in_effective_config(self):
        argv = [
            "example_flir.py",
            "--data_root", "synthetic",
            "--output_dir", "run-output",
            "--total_iters", "17",
            "--batch_size", "2",
            "--eval_batch_size", "3",
            "--workers", "0",
            "--lr", "0.002",
            "--warmup-iters", "5",
            "--warmup-factor", "0.1",
            "--lr-decay-start-fraction", "0.7",
            "--min-lr-ratio", "0.2",
            "--min-sizes", "96", "112",
            "--max_size", "128",
            "--center_sampling_radius", "2.0",
            "--eval_every", "7",
            "--weights", "none",
            "--classification-init", "random_head",
            "--workflow", "rgb_baseline",
            "--teacher-mode", "rgb",
            "--device", "cpu",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        config = build_training_config(args)

        self.assertEqual(config.total_iters, 17)
        self.assertEqual(config.loader.train.batch_size, 2)
        self.assertEqual(config.loader.eval.batch_size, 3)
        self.assertEqual(config.loader.train.num_workers, 0)
        self.assertEqual(config.optimizer.base_lr, 0.002)
        self.assertEqual(config.optimizer.warmup_iters, 5)
        self.assertEqual(config.optimizer.warmup_factor, 0.1)
        self.assertEqual(config.optimizer.cosine_decay_start_fraction, 0.7)
        self.assertEqual(config.optimizer.min_lr_ratio, 0.2)
        self.assertEqual(config.eval_period, 7)
        self.assertEqual(config.model.min_sizes, (96, 112))
        self.assertEqual(config.model.max_size, 128)
        self.assertEqual(config.model.center_sampling_radius, 2.0)
        self.assertIsNone(config.model.weights)
        self.assertFalse(config.model.pretrained_backbone)
        self.assertEqual(
            config.model.classification_init_mode,
            ClassificationInitMode.RANDOM_HEAD,
        )
        self.assertEqual(config.workflow, "rgb_baseline")
        self.assertEqual(config.teacher_mode, "rgb")


if __name__ == "__main__":
    unittest.main()
