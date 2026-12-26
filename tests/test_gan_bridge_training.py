"""Exercise four-domain training, initialization, CLI and durable resume."""

from data.augmentations import StudentAugmentor
from training.data_flow import RouteDataFlow
from evaluator import TrainingEvaluator
from scheduler import BridgeDomainScheduler

import copy
from collections import Counter
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch.utils.data import DataLoader

import config as configs
from models.detector_wrapper import DetectorWrapper
from models.fcos_models import build_fcos_trio
from trainer import CurriculumDomainAdaptationTrainer
from test_curriculum_wrapper_integration import (
    TinyAdapter, TinyCriterion, RGBDataset, IRDataset, collate_rgb, collate_ir,
    StatefulLRScheduler,
)


def bridge_config(output_dir="outputs", **kwargs):
    total_iters = kwargs.pop("total_iters", 100)
    gan_bridge = kwargs.pop("gan_bridge", configs.GANBridgeConfig(checkpoint="fixture.pth"))
    bridge_schedule = kwargs.pop(
        "bridge_schedule",
        configs.BridgeScheduleConfig(phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0)),
    )
    aug = kwargs.pop(
        "aug",
        configs.AugConfig(hflip_prob=0, blur_prob=0, brightness_prob=0, contrast_prob=0, strong_aug=False),
    )
    return configs.TrainingConfig(
        model=configs.FCOSModelConfig(weights=None, pretrained_backbone=False),
        gan_bridge=gan_bridge,
        bridge_schedule=bridge_schedule,
        aug=aug,
        workflow="gan_bridge", total_iters=total_iters, device="cpu", output_dir=output_dir,
        **kwargs,
    )


def make_trainer(config, translator=None, *, pseudo_label_evaluator=None):
    from training.gan_bridge import FrozenGANTranslator
    from test_gan_bridge import FirstChannelGenerator

    if translator is None:
        translator = FrozenGANTranslator(FirstChannelGenerator())
    student = DetectorWrapper(TinyAdapter(), TinyCriterion())
    with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
        student, rgb_teacher, ir_teacher = build_fcos_trio(config)
    return CurriculumDomainAdaptationTrainer(
        student, rgb_teacher, ir_teacher, torch.optim.SGD(student.parameters(), lr=0.01, momentum=0.9), config,
        RouteDataFlow(
            DataLoader(RGBDataset(), batch_size=1, collate_fn=collate_rgb),
            DataLoader(IRDataset(), batch_size=1, collate_fn=collate_ir),
            device=config.device, augmentor=StudentAugmentor(config), gan_translator=translator,
        ),
        BridgeDomainScheduler(config.bridge_schedule, config.total_iters),
        evaluator=TrainingEvaluator(config, teachers={"rgb": rgb_teacher, "ir": ir_teacher},
                                    pseudo_label_evaluator=pseudo_label_evaluator),
    )


class BridgeTrainingTests(unittest.TestCase):
    def test_bridge_audits_keep_global_cadence_and_resume_progress(self):
        import json

        def evaluator():
            result = mock.Mock()
            result.evaluate.return_value = {
                "scope": "fixed_ir_validation", "images": 1, "metrics": {},
            }
            result.state_dict.return_value = {"fixed_sample_ids": ["fixture"]}
            return result

        with tempfile.TemporaryDirectory() as directory:
            config = bridge_config(directory, pseudo_label_eval=configs.PseudoLabelEvalConfig(
                enabled=True, interval=10,
            ))
            audit = evaluator()
            trainer = make_trainer(config, pseudo_label_evaluator=audit)
            for _ in range(25):
                trainer.train_one_iteration()
            self.assertEqual(trainer.evaluator.last_pseudo_label_eval_step, 21)
            self.assertEqual(audit.evaluate.call_count, 2)
            trainer.save_checkpoint("audited.pth")

            resumed_audit = evaluator()
            resumed = make_trainer(config, pseudo_label_evaluator=resumed_audit)
            resumed.load_checkpoint(str(Path(directory) / "audited.pth"))
            self.assertEqual(resumed.evaluator.last_pseudo_label_eval_step, 21)
            resumed_audit.load_state_dict.assert_called_once_with(audit.state_dict())
            for _ in range(5):
                resumed.train_one_iteration()
            self.assertEqual(resumed.evaluator.last_pseudo_label_eval_step, 30)
            self.assertEqual(resumed_audit.evaluate.call_count, 2)
            records = [json.loads(line) for line in (
                Path(directory) / "logs" / "pseudo_label_eval.jsonl"
            ).read_text().splitlines()]
            self.assertEqual([record["global_step"] for record in records], [21, 21, 30, 30])

    def test_failed_bridge_audit_keeps_completed_iteration_resumable(self):
        with tempfile.TemporaryDirectory() as directory:
            config = bridge_config(directory, pseudo_label_eval=configs.PseudoLabelEvalConfig(
                enabled=True, interval=10,
            ))
            audit = mock.Mock()
            audit.evaluate.side_effect = RuntimeError("audit failed")
            audit.state_dict.return_value = {"fixed_sample_ids": ["fixture"]}
            trainer = make_trainer(config, pseudo_label_evaluator=audit)
            for _ in range(20):
                trainer.train_one_iteration()
            with self.assertRaisesRegex(RuntimeError, "audit failed"):
                trainer.train_one_iteration()
            self.assertEqual(trainer.global_step, 21)
            self.assertEqual(trainer.scheduler.state_dict()["next_step"], 21)
            trainer.save_checkpoint("audit-failed.pth")
            resumed = make_trainer(config, pseudo_label_evaluator=mock.Mock())
            resumed.load_checkpoint(str(Path(directory) / "audit-failed.pth"))
            self.assertEqual(resumed.global_step, 21)

    def test_real_fcos_dense_distillation_runs_on_each_domain_with_shared_resize(self):
        from loss.detection_criterion import DetectionLossCriterion
        from test_fcos_adapter import build_adapter

        config = bridge_config()
        schedule = configs.TeacherSchedule(
            phase1=(1, 0), phase2=(1, 0), phase3=(1, 0), phase4=(1, 0)
        )
        config.distill = configs.DistillConfig(rgb_teacher=schedule, ir_teacher=copy.deepcopy(schedule))
        trainer = make_trainer(config)
        student = DetectorWrapper(build_adapter(min_size=(64, 96), max_size=128), DetectionLossCriterion())
        with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
            trainer.student, trainer.rgb_teacher, trainer.ir_teacher = build_fcos_trio(config)
        from models.fcos_models import build_rgb_teacher_online
        trainer.optimizer = torch.optim.SGD(student.parameters(), lr=0.001)
        trainer.rgb_teacher_sgd = build_rgb_teacher_online(trainer.student)
        trainer.rgb_teacher_sgd_initialized = False
        trainer.rgb_teacher_optimizer = torch.optim.SGD(
            [p for p in trainer.rgb_teacher_sgd.parameters() if p.requires_grad], lr=0.0005
        )
        # Jump to stage 3 via real scheduler state; the lifecycle flags represent
        # an already warmed student, allowing a short real-FCOS smoke test.
        for step in range(40):
            trainer.scheduler.get_next_domain(step)
        trainer.global_step = 40
        trainer.ema_initialized = True
        seen = set()
        for _ in range(10):
            item = trainer.train_one_iteration()
            seen.add(item["domain"])
            self.assertTrue(torch.isfinite(torch.tensor(item["total_loss"])))
            expected_kd_teacher = "rgb" if item["domain"] == "rgb" else "ir"
            self.assertGreater(item["kd_selected_count_" + expected_kd_teacher], 0)
            if item["domain"] == "ir_real":
                self.assertFalse(item["rgb_teacher_sgd"])
                self.assertEqual(item["ema_target"], "ir")
            else:
                self.assertTrue(item["rgb_teacher_sgd"])
                self.assertIn("rgb_teacher_sup_loss", item)
                expected_ema = "none" if item["domain"] == "rgb" else "ir"
                self.assertEqual(item["ema_target"], expected_ema)
            self.assertFalse(trainer.rgb_teacher.training)
            self.assertFalse(trainer.rgb_teacher_sgd.training)
            self.assertTrue(all(p.grad is None for p in trainer.rgb_teacher.parameters()))
            self.assertTrue(all(p.grad is None for p in trainer.rgb_teacher_sgd.parameters()))
        self.assertEqual(seen, {"rgb", "saga", "ir_gan", "ir_real"})
        self.assertEqual(trainer.rgb_teacher_sgd_updates, 9)
        self.assertEqual(trainer.rgb_teacher_self_ema_updates, 9)

    def test_failed_training_preserves_the_last_completed_checkpoint(self):
        from example_flir import main, parse_args

        for failure in (RuntimeError("forward failed"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as directory:
                config = bridge_config(directory)
                trainer = make_trainer(config)
                for _ in range(23):
                    trainer.train_one_iteration()
                trainer.save_checkpoint("completed.pth")
                with (
                    mock.patch.object(sys, "argv", ["example_flir.py", "--data_root", "fixture", "--resume", "completed.pth"]),
                    mock.patch("example_flir.build_training_config", return_value=config),
                    mock.patch("example_flir.build_training", return_value=trainer),
                    mock.patch("example_flir.configure_training_logging"),
                    mock.patch.object(trainer, "load_checkpoint"),
                    mock.patch.object(trainer.student, "raw", side_effect=failure),
                ):
                    if isinstance(failure, KeyboardInterrupt):
                        main(parse_args())
                    else:
                        with self.assertRaisesRegex(RuntimeError, "forward failed"):
                            main(parse_args())
                self.assertFalse((Path(directory) / "final_model.pth").exists())
                resumed = make_trainer(config)
                resumed.load_checkpoint(str(Path(directory) / "completed.pth"))
                self.assertEqual(resumed.global_step, 23)
                self.assertEqual(resumed.scheduler.state_dict()["next_step"], 23)
                self.assertIn(resumed.train_one_iteration()["domain"], {"rgb", "saga", "ir_gan", "ir_real"})

    def test_checkpoint_restores_teachers_optimizer_lr_and_next_domain_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            config = bridge_config(directory)
            trainer = make_trainer(config)
            trainer.lr_scheduler = StatefulLRScheduler()
            for _ in range(53):
                trainer.train_one_iteration()
            trainer.save_checkpoint("bridge.pth")
            expected_domains = [trainer.train_one_iteration()["domain"] for _ in range(47)]
            resumed = make_trainer(config)
            resumed.lr_scheduler = StatefulLRScheduler()
            resumed.load_checkpoint(str(Path(directory) / "bridge.pth"))
            self.assertEqual(resumed.global_step, 53)
            self.assertTrue(resumed.ema_initialized)
            self.assertEqual(resumed.lr_scheduler.steps, 53)
            self.assertIn("momentum_buffer", next(iter(resumed.optimizer.state.values())))
            checkpoint = torch.load(Path(directory) / "bridge.pth", weights_only=False)
            for key, model in (("student", resumed.student), ("rgb_teacher", resumed.rgb_teacher), ("ir_teacher", resumed.ir_teacher)):
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, checkpoint[key][name]))
            with mock.patch("models.fcos_models.initialize_teachers", side_effect=AssertionError("resumed teacher was reset")):
                self.assertEqual([resumed.train_one_iteration()["domain"] for _ in range(47)], expected_domains)

    def test_resume_accepts_changed_bridge_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            original = make_trainer(bridge_config(directory))
            for _ in range(23):
                original.train_one_iteration()
            original.save_checkpoint("bridge.pth")
            changed_configs = []
            for field, value in (
                ("source_sup_weight", 0.25),
                ("saga_student_alphas", (1, 0.5, 0.5, 0.5, 0.25)),
                ("saga_teachers", ("none", "ir", "ir", "ir", "ir")),
            ):
                config = bridge_config(directory)
                setattr(config.gan_bridge, field, value)
                changed_configs.append(config)
            for config in changed_configs:
                with self.subTest(settings=config.gan_bridge):
                    resumed = make_trainer(config)
                    resumed.load_checkpoint(str(Path(directory) / "bridge.pth"))
                    self.assertEqual(resumed.global_step, 23)
                    self.assertEqual(resumed.scheduler.state_dict(), original.scheduler.state_dict())
                    for name, value in resumed.student.state_dict().items():
                        self.assertTrue(torch.equal(value, original.student.state_dict()[name]))
                    self.assertEqual(resumed.train_one_iteration()["global_step"], 24)

    def test_resume_ignores_legacy_metadata_with_different_generator_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(bridge_config(directory))
            for _ in range(23):
                trainer.train_one_iteration()
            trainer.save_checkpoint("bridge.pth")
            path = Path(directory) / "bridge.pth"
            checkpoint = torch.load(path, weights_only=False)
            checkpoint["metadata"] = {
                "schema_version": 999, "num_classes": 99,
                "bridge": {"generator": {"sha256": "old-identity"}},
            }
            torch.save(checkpoint, path)
            different = make_trainer(bridge_config(directory))
            with torch.no_grad():
                different.data_flow.gan_translator.generator.scale.fill_(0.5)
            different.load_checkpoint(str(path))
            self.assertEqual(different.data_flow.gan_translator.generator.scale.item(), 0.5)
            self.assertEqual(different.global_step, 23)
            self.assertTrue(different.ema_initialized)
            self.assertEqual(different.scheduler.state_dict(), trainer.scheduler.state_dict())
            self.assertTrue(torch.equal(different.student.adapter.weight, trainer.student.adapter.weight))
            self.assertEqual(different.train_one_iteration()["global_step"], 24)

    def test_identical_generator_at_new_path_can_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(bridge_config(directory))
            trainer.train_one_iteration()
            trainer.save_checkpoint("bridge.pth")
            config = bridge_config(directory)
            config.gan_bridge.checkpoint = "moved-identical-weights.pth"
            moved = make_trainer(config)
            moved.load_checkpoint(str(Path(directory) / "bridge.pth"))
            self.assertEqual(moved.global_step, 1)

    def test_log_exposes_domain_stage_ratio_and_ema_target(self):
        trainer = make_trainer(bridge_config())
        for _ in range(25):
            item = trainer.train_one_iteration()
        with self.assertLogs("trainer", level="INFO") as captured:
            trainer._log(item)
        message = captured.output[0]
        self.assertIn("Stage: 2/5", message)
        self.assertIn(f"Domain: {item['domain']}", message)
        self.assertIn("Ratio: 5:3:2:0", message)
        self.assertIn(f"EMA: {item['ema_target']}", message)

    def test_all_five_stages_train_and_keep_gt_on_source_derived_domains(self):
        trainer = make_trainer(bridge_config(
            gan_bridge=configs.GANBridgeConfig(
                checkpoint="fixture.pth",
                rgb_teacher_update_mode="ema",
            )
        ))
        logs = []
        for iteration in range(100):
            before = trainer.student.adapter.weight.detach().clone()
            item = trainer.train_one_iteration()
            self.assertTrue(torch.isfinite(torch.tensor(item["total_loss"])))
            if iteration < 20:
                self.assertFalse(trainer.ema_initialized)
                expected_stage1_ema = "rgb" if iteration >= 10 else "none"
                self.assertEqual(item["ema_target"], expected_stage1_ema)
                self.assertEqual(item["teacher_names"], "none")
                self.assertFalse(any(key.startswith("loss_kd") for key in item))
            else:
                self.assertTrue(trainer.ema_initialized)
                expected_teacher = "rgb" if item["domain"] == "rgb" or (item["domain"] == "saga" and iteration < 40) else "ir"
                self.assertEqual(item["ema_target"], expected_teacher)
                self.assertTrue(any(key.endswith("_" + expected_teacher) and "loss_kd" in key for key in item))
            if item["domain"] == "ir_real":
                self.assertFalse(any(key.startswith("sup_") for key in item))
                self.assertEqual(item["source_domain"], "ir")
            else:
                self.assertGreater(item["sup_loss_cls"], 0)
                self.assertFalse(torch.equal(before, trainer.student.adapter.weight))
                self.assertEqual(item["source_domain"], "rgb")
            logs.append(item)
        expected = [(20, 0, 0, 0), (10, 6, 4, 0), (6, 6, 6, 2), (4, 4, 8, 4), (4, 2, 6, 8)]
        for stage in range(5):
            counts = Counter(item["domain"] for item in logs[stage * 20:(stage + 1) * 20])
            self.assertEqual(tuple(counts[d] for d in ("rgb", "saga", "ir_gan", "ir_real")), expected[stage])
        self.assertEqual(len(trainer.data_flow.gan_translator.generator.inputs), 24)
        self.assertTrue(all(parameter.grad is None for parameter in trainer.data_flow.gan_translator.parameters()))
        optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
        self.assertTrue(optimized.isdisjoint(id(p) for p in trainer.data_flow.gan_translator.parameters()))

    def test_phase_mapping_and_ema_start_follow_bridge_durations(self):
        config = bridge_config(bridge_schedule=configs.BridgeScheduleConfig(phase_fractions=(0.1, 0.3, 0.5, 0.7, 1.0)))
        self.assertEqual(config.ema.start_steps, 5)
        self.assertEqual(config.optimizer.warmup_iters, 10)
        self.assertEqual([config.get_phase(i) for i in (0, 10, 30, 50, 70, 100)], [
            configs.Phase.PHASE1_RGB_WARMUP, configs.Phase.PHASE2_TRANSITION,
            configs.Phase.PHASE3_ADAPTATION, configs.Phase.PHASE3_ADAPTATION,
            configs.Phase.PHASE4_IR_FOCUS, configs.Phase.PHASE4_IR_FOCUS,
        ])
        # Explicit ema.start_steps anywhere inside RGB warmup [0, warmup_end] is valid.
        explicit = bridge_config(ema=configs.EMAConfig(start_steps=20))
        self.assertEqual(explicit.ema.start_steps, 20)
        with self.assertRaises(ValueError):
            bridge_config(ema=configs.EMAConfig(start_steps=30))
        with self.assertRaises(ValueError):
            bridge_config(teacher_mode="rgb")

    def test_cli_sets_the_bridge_schedule_and_saga_policy(self):
        from example_flir import parse_args, build_training_config

        argv = ["example_flir.py", "--data_root", "synthetic", "--workflow", "gan_bridge",
                "--gan-weights", "G_A.pth", "--total_iters", "100",
                "--bridge-phase-fractions", "0.1", "0.3", "0.5", "0.7", "1",
                "--bridge-ratios", "10:0:0:0,5:3:2:0,3:3:3:1,2:2:4:2,1:1:2:6",
                "--bridge-source-sup-weight", "0.75",
                "--bridge-saga-student-alphas", "1", "0.8", "0.6", "0.4", "0.2"]
        with mock.patch.object(sys, "argv", argv):
            config = build_training_config(parse_args())
        self.assertEqual(config.gan_bridge.checkpoint, "G_A.pth")
        self.assertEqual(config.ema.start_steps, 5)
        self.assertEqual(config.gan_bridge.saga_student_alphas, (1, 0.8, 0.6, 0.4, 0.2))
        self.assertEqual(config.gan_bridge.source_sup_weight, 0.75)

    def test_cli_bridge_resumes_checkpoint_from_before_phase4_curriculum_merge(self):
        from example_flir import parse_args, build_training_config

        with tempfile.TemporaryDirectory() as directory:
            argv = ["example_flir.py", "--data_root", "synthetic",
                    "--workflow", "gan_bridge", "--gan-weights", "fixture.pth",
                    "--total_iters", "100", "--device", "cpu",
                    "--weights", "none", "--output_dir", directory]
            with mock.patch.object(sys, "argv", argv):
                config = build_training_config(parse_args())
            previous_config = copy.deepcopy(config)
            # GAN bridge has always overridden source GT weight in its final
            # stage; preserve its original serialized loss setting on resume.
            previous_config.loss.p4_sup_weight = 0.0
            original = make_trainer(previous_config)
            for _ in range(23):
                original.train_one_iteration()
            original.save_checkpoint("pre-merge.pth")
            resumed = make_trainer(config)
            resumed.load_checkpoint(str(Path(directory) / "pre-merge.pth"))
            self.assertEqual(resumed.global_step, 23)
            self.assertEqual(resumed.train_one_iteration()["domain"],
                             original.train_one_iteration()["domain"])

    def test_invalid_bridge_settings_fail_early(self):
        for kwargs in ({"source_sup_weight": 0}, {"saga_student_alphas": (1, 0.5)},
                       {"saga_teacher_alphas": (1, 0.5, float("nan"), 0.5, 0.5)},
                       {"saga_teachers": ("none", "rgb", "bad", "ir", "ir")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                configs.GANBridgeConfig(**kwargs)
        with self.assertRaises(ValueError):
            configs.TrainingConfig(workflow="gan_bridge")

    def test_bootstrap_injects_frozen_gan_without_adding_it_to_optimizer(self):
        from training.bootstrap import build_training
        from training.gan_bridge import FrozenGANTranslator
        from test_gan_bridge import FirstChannelGenerator

        config = bridge_config()
        student = DetectorWrapper(TinyAdapter(), TinyCriterion())
        loader = DataLoader(RGBDataset(), batch_size=1, collate_fn=collate_rgb)
        translator = FrozenGANTranslator(FirstChannelGenerator())
        with mock.patch("training.bootstrap.build_dataloaders", return_value=dict.fromkeys(
            ("rgb_train", "ir_train", "rgb_val", "ir_val"), loader
        )), mock.patch("models.fcos_models.build_fcos_model", return_value=student), mock.patch(
            "training.bootstrap.load_gan_translator", return_value=translator
        ):
            trainer = build_training(config, logger=logging.getLogger(__name__))
        self.assertIs(trainer.data_flow.gan_translator, translator)
        optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
        self.assertTrue(optimized.isdisjoint(id(p) for p in translator.parameters()))
        self.assertEqual(trainer.train_one_iteration()["global_step"], 1)

    def test_stage1_rgb_ema_seeds_ir_teacher_with_per_teacher_update_counters(self):
        config = bridge_config(
            total_iters=20,
            ema=configs.EMAConfig(alpha=0.9996),
        )
        self.assertEqual(config.ema.start_steps, 2)
        trainer = make_trainer(config)
        initial_ir_weight = trainer.ir_teacher.adapter.weight.detach().clone()

        # Steps 0..1: first half of Stage 1 -> no EMA, no teacher initialized.
        for _ in range(2):
            log = trainer.train_one_iteration()
            self.assertEqual(trainer.initialized_teachers, set())
            self.assertFalse(trainer.ema_initialized)
            self.assertEqual(trainer.ema_updates, {"rgb": 0, "ir": 0})
            self.assertEqual(log["ema_target"], "none")
            self.assertEqual(log["teacher_names"], "none")

        # Steps 2..3: second half of Stage 1 -> smooth rgb_teacher only, keep ir_teacher untouched.
        for expected_rgb_updates in (1, 2):
            log = trainer.train_one_iteration()
            self.assertEqual(trainer.initialized_teachers, {"rgb"})
            self.assertFalse(trainer.ema_initialized)
            self.assertEqual(trainer.ema_updates, {"rgb": expected_rgb_updates, "ir": 0})
            self.assertEqual(log["ema_target"], "rgb")
            self.assertEqual(log["teacher_names"], "none")
            self.assertFalse(any(k.startswith("loss_kd") for k in log))
            self.assertTrue(torch.equal(trainer.ir_teacher.adapter.weight, initial_ir_weight))

        # Smoothed rgb_teacher differs from raw student at end of Stage 1.
        smoothed_rgb = trainer.rgb_teacher.adapter.weight.detach().clone()
        raw_student = trainer.student.adapter.weight.detach().clone()
        self.assertFalse(torch.equal(smoothed_rgb, raw_student))

        # Step 4 (first step of Stage 2): ir_teacher copies smoothed rgb_teacher (not raw student).
        copied_ir = []

        def spy_init(source, teachers, *, names):
            from models.fcos_models import copy_student_to_teacher
            for name in names:
                copy_student_to_teacher(teachers[name], source)
                if name == "ir":
                    copied_ir.append(teachers["ir"].adapter.weight.detach().clone())

        with mock.patch("models.fcos_models.initialize_teachers", side_effect=spy_init):
            log4 = trainer.train_one_iteration()
        self.assertTrue(trainer.ema_initialized)
        self.assertEqual(trainer.initialized_teachers, {"rgb", "ir"})
        self.assertEqual(len(copied_ir), 1)
        torch.testing.assert_close(copied_ir[0], smoothed_rgb)
        self.assertFalse(torch.allclose(copied_ir[0], raw_student))

        # Run remaining Stage 2 steps and verify ir_teacher's counter started at 0 and advances per IR step.
        ir_steps_seen = 1 if log4["ema_target"] == "ir" else 0
        rgb_steps_seen = 2 + (1 if log4["ema_target"] == "rgb" else 0)
        for _ in range(3):
            item = trainer.train_one_iteration()
            if item["ema_target"] == "ir":
                ir_steps_seen += 1
            elif item["ema_target"] == "rgb":
                rgb_steps_seen += 1
        self.assertGreater(ir_steps_seen, 0)
        self.assertEqual(trainer.ema_updates, {"rgb": rgb_steps_seen, "ir": ir_steps_seen})

    def test_resume_mid_stage1_preserves_rgb_smoothing_and_seeds_ir_at_stage2(self):
        with tempfile.TemporaryDirectory() as directory:
            config = bridge_config(directory, total_iters=20, ema=configs.EMAConfig(alpha=0.9996))
            trainer = make_trainer(config)
            for _ in range(3):
                trainer.train_one_iteration()
            self.assertEqual(trainer.initialized_teachers, {"rgb"})
            self.assertEqual(trainer.ema_updates, {"rgb": 1, "ir": 0})
            trainer.save_checkpoint("mid_s1.pth")

            resumed = make_trainer(config)
            resumed.load_checkpoint(str(Path(directory) / "mid_s1.pth"))
            self.assertEqual(resumed.initialized_teachers, {"rgb"})
            self.assertFalse(resumed.ema_initialized)
            self.assertEqual(resumed.ema_updates, {"rgb": 1, "ir": 0})

            # Step 3 should NOT re-initialize rgb_teacher; step 4 initializes ir_teacher from rgb_teacher.
            log3 = resumed.train_one_iteration()
            self.assertEqual(log3["ema_target"], "rgb")
            self.assertEqual(resumed.ema_updates, {"rgb": 2, "ir": 0})
            self.assertFalse(resumed.ema_initialized)

            log4 = resumed.train_one_iteration()
            self.assertTrue(resumed.ema_initialized)
            self.assertEqual(resumed.initialized_teachers, {"rgb", "ir"})
            self.assertEqual(log4["bridge_stage"], 2)

    def test_ir_real_rgb_teacher_weights_validation_and_cli(self):
        from example_flir import build_training_config, parse_args

        for bad in (
            (0.0, 0.0, 0.5, 0.4),
            (0.0, 0.0, -0.1, 0.4, 0.3),
            (0.0, 0.0, 1.0, 0.4, 0.3),
            (0.0, 0.0, 1.2, 0.4, 0.3),
            (0.0, 0.0, float("nan"), 0.4, 0.3),
            (0.0, 0.0, float("inf"), 0.4, 0.3),
            (0.0, 0.0, True, 0.4, 0.3),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                configs.GANBridgeConfig(ir_real_rgb_teacher_weights=bad)

        argv = [
            "--data_root", "synthetic", "--workflow", "gan_bridge", "--gan-weights", "G_A.pth",
            "--bridge-ir-real-rgb-weights", "0", "0", "0.45", "0.35", "0.25",
        ]
        cfg = build_training_config(parse_args(argv))
        self.assertEqual(cfg.gan_bridge.ir_real_rgb_teacher_weights, (0.0, 0.0, 0.45, 0.35, 0.25))

    def test_dual_teacher_ir_real_exact_convex_loss_and_ir_only_ema(self):
        # Verify exact convex combination total_loss = (1 - w_rgb) * L_ir + w_rgb * L_rgb
        # across Stages 3, 4, 5, and confirm ONLY ir_teacher receives EMA updates.
        for stage_idx, expected_rgb_w in ((2, 0.5), (3, 0.4), (4, 0.3)):
            with self.subTest(stage=stage_idx + 1, rgb_w=expected_rgb_w):
                ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
                cfg = bridge_config(
                    total_iters=10,
                    bridge_schedule=configs.BridgeScheduleConfig(
                        phase_ratios=ratios,
                        phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
                    ),
                    ema=configs.EMAConfig(alpha=0.5, start_steps=2),
                )
                trainer = make_trainer(cfg)
                # Fast-forward scheduler to start of target stage and set distinct teacher weights.
                target_step = stage_idx * 2
                for step in range(target_step):
                    trainer.scheduler.get_next_domain(step)
                trainer.global_step = target_step
                trainer.initialized_teachers = {"rgb", "ir"}
                trainer.ema_updates = {"rgb": 5, "ir": 7}
                with torch.no_grad():
                    trainer.student.adapter.weight.fill_(1.0)
                    trainer.ir_teacher.adapter.weight.fill_(2.0)
                    trainer.rgb_teacher.adapter.weight.fill_(5.0)
                rgb_before = trainer.rgb_teacher.adapter.weight.detach().clone()
                ir_before = trainer.ir_teacher.adapter.weight.detach().clone()

                recorded_settings = []
                original_distill = trainer.student.distill_from_outputs

                def spy_distill(student_out, teacher_out, settings):
                    recorded_settings.append((settings.top_ratio, settings.min_hm))
                    return original_distill(student_out, teacher_out, settings)

                with (
                    mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as spy_raw,
                    mock.patch.object(trainer.student, "distill_from_outputs", side_effect=spy_distill),
                ):
                    logs = trainer.train_one_iteration()

                # Student forwards exactly once; both teachers distill with IR-domain thresholds.
                self.assertEqual(spy_raw.call_count, 1)
                expected_ir_thresh = (0.015, 0.35) if stage_idx < 4 else (0.030, 0.25)
                self.assertEqual(recorded_settings, [expected_ir_thresh, expected_ir_thresh])
                self.assertEqual(logs["domain"], "ir_real")
                self.assertEqual(logs["teacher_names"], "ir,rgb")
                self.assertEqual(logs["ema_target"], "ir")
                self.assertIn("loss_kd_cls_ir", logs)
                self.assertIn("loss_kd_cls_rgb", logs)
                # In the stub wrapper, loss_kd_cls_ir == (1 - 2)^2 = 1.0 and loss_kd_cls_rgb == (1 - 5)^2 = 16.0.
                # LossFlow weights KD logits by 4.0 and scales each teacher by (1 - w_rgb) and w_rgb.
                expected_ir_term = 4.0 * (1.0 - expected_rgb_w) * 1.0
                expected_rgb_term = 4.0 * expected_rgb_w * 16.0
                self.assertAlmostEqual(logs["loss_kd_cls_ir"], expected_ir_term, places=5)
                self.assertAlmostEqual(logs["loss_kd_cls_rgb"], expected_rgb_term, places=5)
                self.assertAlmostEqual(logs["total_loss"], expected_ir_term + expected_rgb_term, places=5)
                # Strictly IR teacher EMA only: rgb_teacher weights and counter stay untouched.
                self.assertTrue(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                self.assertFalse(torch.equal(trainer.ir_teacher.adapter.weight, ir_before))
                self.assertEqual(trainer.ema_updates, {"rgb": 5, "ir": 8})
                self.assertIsNone(trainer.rgb_teacher.adapter.weight.grad)
                self.assertIsNone(trainer.ir_teacher.adapter.weight.grad)

    def test_dual_teacher_ir_real_can_be_disabled_with_zero_rgb_weights(self):
        ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
        cfg = bridge_config(
            total_iters=10,
            gan_bridge=configs.GANBridgeConfig(
                checkpoint="fixture.pth",
                ir_real_rgb_teacher_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
            ),
            bridge_schedule=configs.BridgeScheduleConfig(
                phase_ratios=ratios,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
            ema=configs.EMAConfig(alpha=0.5, start_steps=2),
        )
        trainer = make_trainer(cfg)
        for step in range(8):
            trainer.scheduler.get_next_domain(step)
        trainer.global_step = 8
        trainer.initialized_teachers = {"rgb", "ir"}
        with torch.no_grad():
            trainer.student.adapter.weight.fill_(1.0)
            trainer.ir_teacher.adapter.weight.fill_(2.0)
            trainer.rgb_teacher.adapter.weight.fill_(5.0)
        logs = trainer.train_one_iteration()
        self.assertEqual(logs["teacher_names"], "ir")
        self.assertIn("loss_kd_cls_ir", logs)
        self.assertNotIn("loss_kd_cls_rgb", logs)
        self.assertAlmostEqual(logs["total_loss"], 4.0 * 1.0, places=5)

    def test_privileged_rgb_weights_validation_and_cli(self):
        from example_flir import build_training_config, parse_args

        for field in ("inter_privileged_rgb_weights", "ir_gan_privileged_rgb_weights"):
            for bad in (
                (0.0, 0.0, 0.4, 0.3),
                (0.0, 0.0, -0.1, 0.3, 0.2),
                (0.0, 0.0, 1.0, 0.3, 0.2),
                (0.0, 0.0, 1.2, 0.3, 0.2),
                (0.0, 0.0, float("nan"), 0.3, 0.2),
                (0.0, 0.0, float("inf"), 0.3, 0.2),
                (0.0, 0.0, True, 0.3, 0.2),
            ):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    configs.GANBridgeConfig(**{field: bad})

        argv = [
            "--data_root", "synthetic", "--workflow", "gan_bridge", "--gan-weights", "G_A.pth",
            "--bridge-inter-privileged-rgb-weights", "0", "0", "0.35", "0.25", "0.15",
            "--bridge-ir-gan-privileged-rgb-weights", "0", "0.3", "0.2", "0.1", "0.05",
        ]
        cfg = build_training_config(parse_args(argv))
        self.assertEqual(cfg.gan_bridge.inter_privileged_rgb_weights, (0.0, 0.0, 0.35, 0.25, 0.15))
        self.assertEqual(cfg.gan_bridge.ir_gan_privileged_rgb_weights, (0.0, 0.3, 0.2, 0.1, 0.05))

    def test_privileged_rgb_kd_exact_convex_loss_and_ir_only_ema(self):
        # Verify exact convex loss on saga (Stages 3..5) and ir_gan (Stages 2..5),
        # rgb_priv uses RGB thresholds on pure RGB reference images, and ONLY ir_teacher receives EMA.
        cases = (
            ("saga", 2, 0.4, 0.5, 1.0, (0.015, 0.35), (0.040, 0.25)),
            ("saga", 3, 0.3, 0.5, 1.0, (0.015, 0.35), (0.040, 0.25)),
            ("saga", 4, 0.2, 1.0, 1.0, (0.030, 0.25), (0.060, 0.20)),
            ("ir_gan", 1, 0.4, 1.0, 0.7, (0.005, 0.50), (0.020, 0.35)),
            ("ir_gan", 2, 0.3, 0.5, 1.0, (0.015, 0.35), (0.040, 0.25)),
            ("ir_gan", 3, 0.2, 0.5, 1.0, (0.015, 0.35), (0.040, 0.25)),
            ("ir_gan", 4, 0.1, 1.0, 1.0, (0.030, 0.25), (0.060, 0.20)),
        )
        for domain, stage_idx, expected_priv_w, sup_w, distill_w, ir_thresh, rgb_thresh in cases:
            with self.subTest(domain=domain, stage=stage_idx + 1, priv_w=expected_priv_w):
                row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
                cfg = bridge_config(
                    total_iters=10,
                    gan_bridge=configs.GANBridgeConfig(
                        checkpoint="fixture.pth",
                        rgb_teacher_update_mode="sgd",
                        rgb_teacher_self_ema_alpha=0.0,
                    ),
                    bridge_schedule=configs.BridgeScheduleConfig(
                        phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
                        phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
                    ),
                    ema=configs.EMAConfig(alpha=0.5, start_steps=2),
                )
                trainer = make_trainer(cfg)
                target_step = stage_idx * 2
                for step in range(target_step):
                    trainer.scheduler.get_next_domain(step)
                trainer.global_step = target_step
                trainer.initialized_teachers = {"rgb", "ir"}
                trainer.ema_updates = {"rgb": 5, "ir": 7}
                with torch.no_grad():
                    trainer.student.adapter.weight.fill_(1.0)
                    trainer.ir_teacher.adapter.weight.fill_(2.0)
                    trainer.rgb_teacher.adapter.weight.fill_(5.0)
                rgb_before = trainer.rgb_teacher.adapter.weight.detach().clone()
                ir_before = trainer.ir_teacher.adapter.weight.detach().clone()

                recorded_settings = []
                original_distill = trainer.student.distill_from_outputs

                def spy_distill(student_out, teacher_out, settings):
                    recorded_settings.append((settings.top_ratio, settings.min_hm))
                    return original_distill(student_out, teacher_out, settings)

                with (
                    mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as spy_raw,
                    mock.patch.object(trainer.student, "distill_from_outputs", side_effect=spy_distill),
                ):
                    logs = trainer.train_one_iteration()

                self.assertEqual(spy_raw.call_count, 1)
                self.assertEqual(recorded_settings, [ir_thresh, rgb_thresh])
                self.assertEqual(logs["domain"], domain)
                self.assertEqual(logs["teacher_names"], "ir,rgb_priv")
                self.assertAlmostEqual(logs["privileged_rgb_weight"], expected_priv_w, places=6)
                self.assertEqual(logs["ema_target"], "ir")
                self.assertIn("loss_kd_cls_ir", logs)
                self.assertIn("loss_kd_cls_rgb_priv", logs)
                # Stub losses: sup_cls = (1 - 0)^2 = 1.0, kd_cls_ir = (1 - 2)^2 = 1.0, kd_cls_rgb_priv = (1 - 5)^2 = 16.0.
                expected_sup_term = sup_w * 1.0
                expected_ir_term = distill_w * 4.0 * (1.0 - expected_priv_w) * 1.0
                expected_priv_term = distill_w * 4.0 * expected_priv_w * 16.0
                self.assertAlmostEqual(logs["sup_loss_cls"], expected_sup_term, places=5)
                self.assertAlmostEqual(logs["loss_kd_cls_ir"], expected_ir_term, places=5)
                self.assertAlmostEqual(logs["loss_kd_cls_rgb_priv"], expected_priv_term, places=5)
                self.assertAlmostEqual(
                    logs["total_loss"],
                    expected_sup_term + expected_ir_term + expected_priv_term,
                    places=5,
                )
                # Strictly IR teacher EMA only: rgb_teacher stays frozen and untouched.
                self.assertTrue(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                self.assertFalse(torch.equal(trainer.ir_teacher.adapter.weight, ir_before))
                self.assertEqual(trainer.ema_updates, {"rgb": 5, "ir": 8})
                self.assertIsNone(trainer.rgb_teacher.adapter.weight.grad)
                self.assertIsNone(trainer.ir_teacher.adapter.weight.grad)

    def test_privileged_rgb_kd_can_be_disabled_independently_per_domain(self):
        # Disable ir_gan privileged weights while keeping inter enabled.
        for domain, should_enable in (("saga", True), ("ir_gan", False)):
            with self.subTest(domain=domain):
                row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
                cfg = bridge_config(
                    total_iters=10,
                    gan_bridge=configs.GANBridgeConfig(
                        checkpoint="fixture.pth",
                        ir_gan_privileged_rgb_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
                    ),
                    bridge_schedule=configs.BridgeScheduleConfig(
                        phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
                        phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
                    ),
                )
                trainer = make_trainer(cfg)
                for step in range(4):
                    trainer.scheduler.get_next_domain(step)
                trainer.global_step = 4
                trainer.initialized_teachers = {"rgb", "ir"}
                logs = trainer.train_one_iteration()
                if should_enable:
                    self.assertEqual(logs["teacher_names"], "ir,rgb_priv")
                    self.assertIn("loss_kd_cls_rgb_priv", logs)
                else:
                    self.assertEqual(logs["teacher_names"], "ir")
                    self.assertNotIn("loss_kd_cls_rgb_priv", logs)

    def test_grad_accum_steps_averages_micro_batches_and_steps_once(self):
        with self.assertRaises(ValueError):
            bridge_config(grad_accum_steps=0)
        with self.assertRaises(ValueError):
            bridge_config(grad_accum_steps=True)

        cfg = bridge_config(
            total_iters=20,
            grad_accum_steps=3,
            ema=configs.EMAConfig(alpha=0.5, start_steps=0),
        )
        # Default batch_size=4 * grad_accum_steps=3 = 12 -> 0.016 * 12 / 16 = 0.012.
        self.assertAlmostEqual(cfg.optimizer.base_lr, 0.012, places=6)

        trainer = make_trainer(cfg)
        trainer.lr_scheduler = StatefulLRScheduler()
        with (
            mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as spy_raw,
            mock.patch.object(trainer.optimizer, "step", wraps=trainer.optimizer.step) as spy_step,
        ):
            logs = trainer.train_one_iteration()

        self.assertEqual(spy_raw.call_count, 3)
        self.assertEqual(spy_step.call_count, 1)
        self.assertEqual(trainer.lr_scheduler.steps, 1)
        self.assertEqual(trainer.ema_updates, {"rgb": 1, "ir": 0})
        self.assertEqual(logs["global_step"], 1)
        self.assertTrue(logs["did_step"] if "did_step" in logs else True)

        # Non-finite micro-batch aborts step cleanly and clears accumulated gradients.
        bad_trainer = make_trainer(cfg)
        bad_trainer.lr_scheduler = StatefulLRScheduler()
        call_idx = {"n": 0}
        orig_sup = bad_trainer.student.supervised_from_output

        from dataclasses import replace

        def fail_on_second(out, targets):
            call_idx["n"] += 1
            res = orig_sup(out, targets)
            if call_idx["n"] == 2:
                return replace(
                    res,
                    losses={k: v * float("nan") for k, v in res.losses.items()},
                )
            return res

        with (
            mock.patch.object(bad_trainer.student, "supervised_from_output", side_effect=fail_on_second),
            mock.patch.object(bad_trainer.optimizer, "step", wraps=bad_trainer.optimizer.step) as spy_bad_step,
        ):
            bad_trainer.train_one_iteration()

        self.assertEqual(spy_bad_step.call_count, 0)
        self.assertEqual(bad_trainer.lr_scheduler.steps, 0)
        self.assertIsNone(bad_trainer.student.adapter.weight.grad)

    def test_decoupled_sgd_rgb_teacher_trains_only_on_rgb_syncs_lr_and_resumes(self):
        from example_flir import build_training_config, parse_args
        from optimization import build_lr_scheduler

        for bad in (
            {"rgb_teacher_update_mode": "invalid"},
            {"rgb_teacher_lr_mult": 0.0},
            {"rgb_teacher_lr_mult": -0.5},
            {"rgb_teacher_lr_mult": float("nan")},
            {"rgb_teacher_lr_mult": True},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                configs.GANBridgeConfig(**bad)

        argv = [
            "--data_root", "synthetic", "--workflow", "gan_bridge", "--gan-weights", "G_A.pth",
            "--bridge-rgb-teacher-update-mode", "sgd",
            "--bridge-rgb-teacher-lr-mult", "0.25",
        ]
        cli_cfg = build_training_config(parse_args(argv))
        self.assertEqual(cli_cfg.gan_bridge.rgb_teacher_update_mode, "sgd")
        self.assertEqual(cli_cfg.gan_bridge.rgb_teacher_lr_mult, 0.25)

        with tempfile.TemporaryDirectory() as directory:
            cfg = bridge_config(
                directory,
                total_iters=100,
                gan_bridge=configs.GANBridgeConfig(
                    checkpoint="fixture.pth",
                    rgb_teacher_update_mode="sgd",
                    rgb_teacher_lr_mult=0.5,
                    rgb_teacher_self_ema_alpha=0.0,
                ),
            )
            trainer = make_trainer(cfg)
            trainer.lr_scheduler = build_lr_scheduler(trainer.optimizer, cfg)
            self.assertTrue(trainer.rgb_teacher.adapter.weight.requires_grad)
            self.assertFalse(trainer.ir_teacher.adapter.weight.requires_grad)
            self.assertIsNotNone(trainer.rgb_teacher_optimizer)

            # Stage 1 (steps 0..19): RGB EMA during 10..19, zero SGD updates.
            for _ in range(20):
                item = trainer.train_one_iteration()
                self.assertFalse(item["rgb_teacher_sgd"])
            self.assertEqual(trainer.ema_updates, {"rgb": 10, "ir": 0})
            self.assertEqual(trainer.rgb_teacher_sgd_updates, 0)

            # Stage 2..3 (steps 20..52): rgb_teacher updates ONLY on rgb steps via SGD
            # (never EMA), stays frozen on saga/ir_gan/ir_real, and mirrors student LR * 0.5.
            rgb_steps = 0
            for _ in range(33):
                ir_was_initialized = "ir" in trainer.initialized_teachers
                rgb_before = trainer.rgb_teacher.adapter.weight.detach().clone()
                ir_before = trainer.ir_teacher.adapter.weight.detach().clone()
                item = trainer.train_one_iteration()
                if item["domain"] == "rgb":
                    rgb_steps += 1
                    self.assertTrue(item["rgb_teacher_sgd"])
                    self.assertEqual(item["ema_target"], "none")
                    self.assertAlmostEqual(item["rgb_teacher_lr"], item["lr"] * 0.5, places=8)
                    self.assertGreater(item["rgb_teacher_sup_loss"], 0.0)
                    self.assertFalse(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                    if ir_was_initialized:
                        self.assertTrue(torch.equal(trainer.ir_teacher.adapter.weight, ir_before))
                    else:
                        # First step of Stage 2 initializes ir_teacher from pre-SGD smoothed rgb_teacher.
                        self.assertTrue(torch.equal(trainer.ir_teacher.adapter.weight, rgb_before))
                elif item["domain"] == "saga" and item["bridge_stage"] == 2:
                    self.assertFalse(item["rgb_teacher_sgd"])
                    self.assertEqual(item["ema_target"], "none")
                    self.assertTrue(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                    self.assertTrue(torch.equal(trainer.ir_teacher.adapter.weight, ir_before))
                else:
                    self.assertFalse(item["rgb_teacher_sgd"])
                    self.assertEqual(item["ema_target"], "ir")
                    self.assertTrue(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                    self.assertFalse(torch.equal(trainer.ir_teacher.adapter.weight, ir_before))
                self.assertIsNone(trainer.rgb_teacher.adapter.weight.grad)
                self.assertFalse(trainer.rgb_teacher.training)

            self.assertEqual(trainer.ema_updates["rgb"], 10)
            self.assertEqual(trainer.rgb_teacher_sgd_updates, rgb_steps)
            self.assertGreater(rgb_steps, 0)

            # Checkpoint saves and restores rgb_teacher_optimizer momentum + SGD counter.
            trainer.save_checkpoint("decoupled.pth")
            resumed = make_trainer(cfg)
            resumed.lr_scheduler = build_lr_scheduler(resumed.optimizer, cfg)
            resumed.load_checkpoint(str(Path(directory) / "decoupled.pth"))
            self.assertEqual(resumed.rgb_teacher_sgd_updates, rgb_steps)
            self.assertEqual(resumed.ema_updates["rgb"], 10)
            self.assertIn("momentum_buffer", next(iter(resumed.rgb_teacher_optimizer.state.values())))
            self.assertTrue(torch.equal(resumed.rgb_teacher.adapter.weight, trainer.rgb_teacher.adapter.weight))

    def test_strong_aug_stage1_only_runs_only_in_phase1_by_default(self):
        # Default strong_aug_stage1_only=True: Stage 1 uses apply_strong_aug, Stage 2+ uses apply_photometric_aug.
        cfg = bridge_config(
            total_iters=10,
            aug=configs.AugConfig(
                hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0,
                strong_aug=True,
            ),
        )
        self.assertTrue(cfg.aug.strong_aug_stage1_only)
        trainer = make_trainer(cfg)
        with (
            mock.patch.object(trainer.data_flow.augmentor, "apply_strong_aug", wraps=trainer.data_flow.augmentor.apply_strong_aug) as spy_strong,
            mock.patch.object(trainer.data_flow.augmentor, "apply_photometric_aug", wraps=trainer.data_flow.augmentor.apply_photometric_aug) as spy_photo,
        ):
            # Steps 0..1 are Stage 1 (PHASE1_RGB_WARMUP); steps 2..9 are Stages 2..5.
            for _ in range(10):
                trainer.train_one_iteration()
        self.assertEqual(spy_strong.call_count, 2)
        self.assertEqual(spy_photo.call_count, 8)

        # With strong_aug_stage1_only=False: all 10 steps use apply_strong_aug.
        cfg_all = bridge_config(
            total_iters=10,
            aug=configs.AugConfig(
                hflip_prob=0.0, blur_prob=0.0, brightness_prob=0.0, contrast_prob=0.0,
                strong_aug=True, strong_aug_stage1_only=False,
            ),
        )
        trainer_all = make_trainer(cfg_all)
        with (
            mock.patch.object(trainer_all.data_flow.augmentor, "apply_strong_aug", wraps=trainer_all.data_flow.augmentor.apply_strong_aug) as spy_strong_all,
            mock.patch.object(trainer_all.data_flow.augmentor, "apply_photometric_aug", wraps=trainer_all.data_flow.augmentor.apply_photometric_aug) as spy_photo_all,
        ):
            for _ in range(10):
                trainer_all.train_one_iteration()
        self.assertEqual(spy_strong_all.call_count, 10)
        self.assertEqual(spy_photo_all.call_count, 0)

    def test_gt_anchored_sgd_bridge_with_self_ema_trains_labeled_domains_skips_ir_real_and_resumes(self):
        from example_flir import build_training_config, parse_args
        from optimization import build_lr_scheduler

        for bad in (
            {"rgb_teacher_self_ema_alpha": -0.1},
            {"rgb_teacher_self_ema_alpha": 1.0},
            {"rgb_teacher_self_ema_alpha": 1.5},
            {"rgb_teacher_self_ema_alpha": float("nan")},
            {"rgb_teacher_self_ema_alpha": True},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                configs.GANBridgeConfig(**bad)

        argv = [
            "--data_root", "synthetic", "--workflow", "gan_bridge", "--gan-weights", "G_A.pth",
            "--bridge-rgb-teacher-update-mode", "sgd_bridge",
            "--bridge-rgb-teacher-lr-mult", "0.5",
            "--bridge-rgb-teacher-self-ema-alpha", "0.995",
        ]
        cli_cfg = build_training_config(parse_args(argv))
        self.assertEqual(cli_cfg.gan_bridge.rgb_teacher_update_mode, "sgd_bridge")
        self.assertEqual(cli_cfg.gan_bridge.rgb_teacher_lr_mult, 0.5)
        self.assertEqual(cli_cfg.gan_bridge.rgb_teacher_self_ema_alpha, 0.995)

        with tempfile.TemporaryDirectory() as directory:
            cfg = bridge_config(
                directory,
                total_iters=100,
                gan_bridge=configs.GANBridgeConfig(
                    checkpoint="fixture.pth",
                    rgb_teacher_update_mode="sgd_bridge",
                    rgb_teacher_lr_mult=0.5,
                    rgb_teacher_self_ema_alpha=0.999,
                ),
            )
            trainer = make_trainer(cfg)
            trainer.lr_scheduler = build_lr_scheduler(trainer.optimizer, cfg)
            # Shadow rgb_teacher stays frozen; online rgb_teacher_sgd holds trainable weights.
            self.assertFalse(trainer.rgb_teacher.adapter.weight.requires_grad)
            self.assertFalse(trainer.ir_teacher.adapter.weight.requires_grad)
            self.assertIsNotNone(trainer.rgb_teacher_sgd)
            self.assertTrue(trainer.rgb_teacher_sgd.adapter.weight.requires_grad)

            # Stage 1 (steps 0..19): RGB EMA only during 10..19; zero GT SGD or self-EMA updates.
            for _ in range(20):
                item = trainer.train_one_iteration()
                self.assertFalse(item["rgb_teacher_sgd"])
            self.assertEqual(trainer.ema_updates, {"rgb": 10, "ir": 0})
            self.assertEqual(trainer.rgb_teacher_sgd_updates, 0)
            self.assertEqual(trainer.rgb_teacher_self_ema_updates, 0)
            self.assertFalse(trainer.rgb_teacher_sgd_initialized)

            # Stages 2..3 (steps 20..59): rgb/saga/ir_gan update rgb_teacher_sgd + self-EMA into rgb_teacher;
            # ir_real leaves BOTH rgb_teacher and rgb_teacher_sgd byte-identical while updating ir_teacher EMA.
            labeled_steps = 0
            ir_real_steps = 0
            for _ in range(40):
                rgb_before = trainer.rgb_teacher.adapter.weight.detach().clone()
                sgd_before = trainer.rgb_teacher_sgd.adapter.weight.detach().clone()
                ir_before = trainer.ir_teacher.adapter.weight.detach().clone()
                item = trainer.train_one_iteration()
                if item["domain"] == "ir_real":
                    ir_real_steps += 1
                    self.assertFalse(item["rgb_teacher_sgd"])
                    self.assertEqual(item["ema_target"], "ir")
                    self.assertTrue(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                    self.assertTrue(torch.equal(trainer.rgb_teacher_sgd.adapter.weight, sgd_before))
                    self.assertFalse(torch.equal(trainer.ir_teacher.adapter.weight, ir_before))
                else:
                    labeled_steps += 1
                    self.assertTrue(item["rgb_teacher_sgd"])
                    self.assertNotEqual(item["ema_target"], "rgb")
                    self.assertAlmostEqual(item["rgb_teacher_lr"], item["lr"] * 0.5, places=8)
                    self.assertGreater(item["rgb_teacher_sup_loss"], 0.0)
                    self.assertFalse(torch.equal(trainer.rgb_teacher_sgd.adapter.weight, sgd_before))
                    self.assertFalse(torch.equal(trainer.rgb_teacher.adapter.weight, rgb_before))
                self.assertIsNone(trainer.rgb_teacher.adapter.weight.grad)
                self.assertIsNone(trainer.rgb_teacher_sgd.adapter.weight.grad)
                self.assertFalse(trainer.rgb_teacher.training)
                self.assertFalse(trainer.rgb_teacher_sgd.training)

            self.assertGreater(ir_real_steps, 0)
            self.assertEqual(labeled_steps + ir_real_steps, 40)
            # Stage-1 student->rgb EMA counter NEVER advances after Stage 1.
            self.assertEqual(trainer.ema_updates["rgb"], 10)
            self.assertEqual(trainer.rgb_teacher_sgd_updates, labeled_steps)
            self.assertEqual(trainer.rgb_teacher_self_ema_updates, labeled_steps)
            self.assertTrue(trainer.rgb_teacher_sgd_initialized)

            # Checkpoint round-trip preserves online model, optimizer momentum, and self-EMA counters.
            trainer.save_checkpoint("gt_anchored.pth")
            resumed = make_trainer(cfg)
            resumed.lr_scheduler = build_lr_scheduler(resumed.optimizer, cfg)
            resumed.load_checkpoint(str(Path(directory) / "gt_anchored.pth"))
            self.assertTrue(resumed.rgb_teacher_sgd_initialized)
            self.assertEqual(resumed.rgb_teacher_sgd_updates, labeled_steps)
            self.assertEqual(resumed.rgb_teacher_self_ema_updates, labeled_steps)
            self.assertTrue(torch.equal(resumed.rgb_teacher.adapter.weight, trainer.rgb_teacher.adapter.weight))
            self.assertTrue(torch.equal(resumed.rgb_teacher_sgd.adapter.weight, trainer.rgb_teacher_sgd.adapter.weight))
            self.assertIn("momentum_buffer", next(iter(resumed.rgb_teacher_optimizer.state.values())))


if __name__ == "__main__":
    unittest.main()
