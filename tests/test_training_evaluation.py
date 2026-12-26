"""Exercise trainer-owned best metrics through real evaluation and checkpoint files."""

import logging
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from torch.utils.data import DataLoader

from config import CurriculumConfig, Phase
from models.detector_wrapper import DetectorWrapper
from training.bootstrap import build_training
from test_curriculum_wrapper_integration import (
    IRDataset, RGBDataset, TinyAdapter, TinyCriterion, build_config, collate_ir, collate_rgb,
)


class EvaluationAdapter(TinyAdapter):
    def postprocess(self, output):
        level = self.weight.item()
        boxes = [[9., 9., 13., 13.]]
        scores = [.9]
        if level >= 2:
            boxes, scores = [[2., 2., 8., 8.]], [.8]
        elif level >= 1:
            boxes.append([2., 2., 8., 8.])
            scores.append(.8)
        return [{
            "boxes": self.weight.new_tensor(boxes),
            "scores": self.weight.new_tensor(scores),
            "labels": torch.zeros(len(boxes), dtype=torch.long, device=self.weight.device),
        } for _ in output.predictions]


def build_evaluation_trainer(directory):
    config = build_config(
        output_dir=str(directory), total_iters=1,
        curriculum=CurriculumConfig(phase1_end=10, phase2_end=20, phase3_end=30),
    )
    config.eval_period = 1
    student = DetectorWrapper(EvaluationAdapter(), TinyCriterion())
    with torch.no_grad():
        student.adapter.weight.fill_(3.)
    rgb = DataLoader(RGBDataset(), batch_size=1, collate_fn=collate_rgb)
    ir = DataLoader(IRDataset(), batch_size=1, collate_fn=collate_ir)
    loaders = {"rgb_train": rgb, "ir_train": ir, "rgb_val": rgb, "ir_val": rgb}
    with (
        mock.patch("training.bootstrap.build_dataloaders", return_value=loaders),
        mock.patch("models.fcos_models.build_fcos_model", return_value=student),
    ):
        return build_training(config, logger=logging.getLogger(__name__))


class TrainingEvaluationTests(unittest.TestCase):
    def test_internal_forward_type_error_is_not_retried(self):
        from evaluator import DetectionEvaluator, TrainingEvaluator

        class BrokenModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, images, sample_ids=None):
                self.calls += 1
                raise TypeError("broken forward implementation")

        model = BrokenModel()
        loader = DataLoader(RGBDataset(), batch_size=1, collate_fn=collate_rgb)
        evaluator = TrainingEvaluator(build_config(), evaluator=DetectionEvaluator(3), ir_val_loader=loader)
        with self.assertRaisesRegex(TypeError, "broken forward implementation"):
            evaluator.evaluate(model, 1, Phase.PHASE1_RGB_WARMUP)
        self.assertEqual(model.calls, 1)
        self.assertEqual(evaluator.history, [])

    def test_failed_phase_change_evaluation_is_due_again(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = build_evaluation_trainer(directory)
            evaluator = trainer.evaluator
            evaluator.eval_every_n = 100
            self.assertIsNone(evaluator.step(trainer.student, 1, Phase.PHASE1_RGB_WARMUP))
            original = evaluator.ir_val_loader
            class BrokenLoader:
                def __iter__(self):
                    raise RuntimeError("evaluation failed")
            evaluator.ir_val_loader = BrokenLoader()
            with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                evaluator.step(trainer.student, 2, Phase.PHASE2_TRANSITION)
            evaluator.ir_val_loader = original
            result = evaluator.step(trainer.student, 2, Phase.PHASE2_TRANSITION)
            self.assertIsNotNone(result)
            self.assertEqual(len(evaluator.history), 1)

    def test_validation_preserves_training_rng_and_child_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = build_evaluation_trainer(directory)
            trainer.student.add_module("fixed_dropout", torch.nn.Dropout().eval())
            torch.manual_seed(83)
            before = torch.get_rng_state().clone()
            trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(trainer.student.training)
            self.assertFalse(trainer.student.fixed_dropout.training)

    def test_scheduled_best_checkpoint_contains_completed_evaluation_and_current_best(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = build_evaluation_trainer(directory)
            trainer.train()
            payload = torch.load(Path(directory) / "best_model.pth", weights_only=False)

            self.assertEqual(payload["best_map"], 1.)
            self.assertEqual(payload["best_rgb_map"], 1.)
            state = payload["evaluation"]
            self.assertNotIn("best_ir_map", state)
            self.assertNotIn("best_rgb_map", state)
            self.assertEqual(state["last_phase"], Phase.PHASE1_RGB_WARMUP)
            self.assertEqual(len(state["history"]), 1)
            result = state["history"][0]
            self.assertEqual(result["rgb_mAP@0.5"], 1.)
            self.assertTrue(result["is_best_ir"])
            self.assertTrue(result["is_best_rgb"])
            self.assertEqual(result["global_step"], payload["global_step"])
            for name, value in trainer.student.state_dict().items():
                self.assertTrue(torch.equal(payload["student"][name], value))
            self.assertTrue(trainer.student.training)

    def test_only_strict_ir_improvement_replaces_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = build_evaluation_trainer(directory)
            for step, (level, best, saved_history) in enumerate(((1, .5, 1), (1, .5, 1), (0, .5, 1), (2, 1., 4))):
                with self.subTest(step=step):
                    trainer.global_step = step
                    with torch.no_grad():
                        trainer.student.adapter.weight.fill_(level)
                    result = trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
                    payload = torch.load(Path(directory) / "best_model.pth", weights_only=False)
                    self.assertEqual(trainer.best_map, best)
                    self.assertEqual(trainer.best_rgb_map, best)
                    self.assertEqual(payload["best_map"], best)
                    self.assertEqual(len(payload["evaluation"]["history"]), saved_history)
                    self.assertEqual(result.get("is_best_ir", False), step in (0, 3))
                    self.assertEqual(result.get("is_best_rgb", False), step in (0, 3))
                    self.assertTrue(trainer.student.training)

    def test_initial_zero_map_is_still_recorded_as_first_best(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = build_evaluation_trainer(directory)
            with torch.no_grad():
                trainer.student.adapter.weight.zero_()
            trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP, trigger_reason="initial")
            payload = torch.load(Path(directory) / "best_model.pth", weights_only=False)
            self.assertEqual(payload["best_map"], 0.)
            self.assertEqual(payload["evaluation"]["history"][0]["trigger"], "initial")

    def test_failed_rgb_evaluation_does_not_publish_partial_best(self):
        class FailingLoader:
            def __iter__(self):
                raise RuntimeError("RGB evaluation failed")

        with tempfile.TemporaryDirectory() as directory:
            trainer = build_evaluation_trainer(directory)
            trainer.evaluator.rgb_val_loader = FailingLoader()
            with self.assertRaisesRegex(RuntimeError, "RGB evaluation failed"):
                trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
            self.assertEqual(trainer.best_map, -1.)
            self.assertEqual(trainer.best_rgb_map, -1.)
            self.assertEqual(trainer.evaluator.history, [])
            self.assertFalse((Path(directory) / "best_model.pth").exists())
            self.assertTrue(trainer.student.training)

    def test_resume_preserves_best_metrics_and_evaluation_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = build_evaluation_trainer(root / "original")
            with torch.no_grad():
                original.student.adapter.weight.fill_(1.)
            original.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)

            resumed = build_evaluation_trainer(root / "resumed")
            resumed.load_checkpoint(str(root / "original" / "best_model.pth"))
            self.assertEqual(resumed.evaluator.history, original.evaluator.history)
            with torch.no_grad():
                resumed.student.adapter.weight.zero_()
            resumed.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
            self.assertEqual(resumed.best_map, .5)
            self.assertEqual(resumed.best_rgb_map, .5)
            self.assertFalse((root / "resumed" / "best_model.pth").exists())

    def test_legacy_checkpoint_merges_best_metrics_into_trainer(self):
        for old_best, expected in ((.1, .6), (.8, .8)):
            with self.subTest(old_best=old_best), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                original = build_evaluation_trainer(root / "original")
                original.save_checkpoint("legacy.pth")
                path = root / "original" / "legacy.pth"
                payload = torch.load(path, weights_only=False)
                payload["best_map"] = old_best
                payload.pop("best_rgb_map", None)
                evaluation = payload.pop("evaluation")
                payload["phase_evaluator"] = {"last_phase": evaluation["last_phase"],
                                              "history": evaluation["history"],
                                              "best_ir_map": .6, "best_rgb_map": .7}
                torch.save(payload, path)

                resumed = build_evaluation_trainer(root / "resumed")
                resumed.load_checkpoint(str(path))
                self.assertEqual(resumed.best_map, expected)
                self.assertEqual(resumed.best_rgb_map, .7)
                self.assertNotIn("best_ir_map", resumed.evaluator.state_dict())
                self.assertNotIn("best_rgb_map", resumed.evaluator.state_dict())
                with torch.no_grad():
                    resumed.student.adapter.weight.fill_(1.)
                result = resumed.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
                self.assertNotIn("is_best_ir", result)
                self.assertNotIn("is_best_rgb", result)
                self.assertFalse((root / "resumed" / "best_model.pth").exists())

    def test_ir_teacher_eval_and_separate_best_checkpoint_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = build_evaluation_trainer(root)
            # Stage 1 (ema_initialized=False): ir_teacher is NOT evaluated or saved.
            self.assertFalse(trainer.ema_initialized)
            r1 = trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
            self.assertNotIn("ir_teacher_mAP@0.5", r1)
            self.assertEqual(trainer.best_ir_teacher_map, -1.0)
            self.assertFalse((root / "best_ir_teacher.pth").exists())

            # Stage 2 (ema_initialized=True): evaluate both student and ir_teacher independently.
            trainer.ema_initialized = True
            with torch.no_grad():
                trainer.student.adapter.weight.fill_(0.0)     # student mAP = 0.0 (worse than 1.0)
                trainer.ir_teacher.adapter.weight.fill_(1.0)  # ir_teacher mAP = 0.5 (new best!)
            trainer.global_step = 5
            r2 = trainer.evaluate(current_phase=Phase.PHASE2_TRANSITION)
            self.assertEqual(r2["mAP@0.5"], 0.0)
            self.assertEqual(r2["ir_teacher_mAP@0.5"], 0.5)
            self.assertNotIn("is_best_ir", r2)
            self.assertTrue(r2["is_best_ir_teacher"])
            self.assertEqual(trainer.best_map, 1.0)
            self.assertEqual(trainer.best_ir_teacher_map, 0.5)
            self.assertTrue((root / "best_ir_teacher.pth").is_file())
            teacher_payload = torch.load(root / "best_ir_teacher.pth", weights_only=False)
            self.assertEqual(teacher_payload["global_step"], 5)
            self.assertEqual(teacher_payload["best_ir_teacher_map"], 0.5)
            # best_model.pth was NOT overwritten when only ir_teacher improved.
            student_payload = torch.load(root / "best_model.pth", weights_only=False)
            self.assertEqual(student_payload["global_step"], 0)

            # Equal or lower ir_teacher mAP does not overwrite best_ir_teacher.pth.
            trainer.global_step = 6
            r3 = trainer.evaluate(current_phase=Phase.PHASE2_TRANSITION)
            self.assertNotIn("is_best_ir_teacher", r3)
            self.assertEqual(
                torch.load(root / "best_ir_teacher.pth", weights_only=False)["global_step"], 5
            )

            # Resume preserves best_ir_teacher_map so worse scores do not overwrite it.
            resumed = build_evaluation_trainer(root / "resumed")
            resumed.load_checkpoint(str(root / "best_ir_teacher.pth"))
            self.assertEqual(resumed.best_ir_teacher_map, 0.5)
            with torch.no_grad():
                resumed.ir_teacher.adapter.weight.fill_(1.0)
            r4 = resumed.evaluate(current_phase=Phase.PHASE2_TRANSITION)
            self.assertNotIn("is_best_ir_teacher", r4)
            self.assertFalse((root / "resumed" / "best_ir_teacher.pth").exists())

    def test_rgb_teacher_evaluated_on_rgb_val_across_all_stages_once_initialized(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = build_evaluation_trainer(root)
            # Before rgb_teacher is initialized: rgb_teacher metrics are absent.
            r0 = trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
            self.assertNotIn("rgb_teacher_rgb_mAP@0.5", r0)
            self.assertNotIn("rgb_teacher_ir_mAP@0.5", r0)
            self.assertEqual(trainer.best_rgb_teacher_map, -1.0)
            self.assertEqual(trainer.best_rgb_teacher_ir_map, -1.0)

            # Mid Stage 1 once rgb_teacher is initialized (ir_teacher not yet):
            # rgb_teacher is evaluated on RGB val even before ema_initialized is True.
            trainer.initialized_teachers = {"rgb"}
            with torch.no_grad():
                trainer.student.adapter.weight.fill_(0.0)
                trainer.rgb_teacher.adapter.weight.fill_(1.0)
            trainer.global_step = 10
            r1 = trainer.evaluate(current_phase=Phase.PHASE1_RGB_WARMUP)
            self.assertEqual(r1["rgb_teacher_rgb_mAP@0.5"], 0.5)
            self.assertTrue(r1["is_best_rgb_teacher"])
            self.assertNotIn("ir_teacher_mAP@0.5", r1)
            self.assertNotIn("rgb_teacher_ir_mAP@0.5", r1)
            self.assertEqual(trainer.best_rgb_teacher_map, 0.5)

            # Stage 4 (PHASE4_IR_FOCUS): student RGB val is skipped, while rgb_teacher runs on BOTH IR and RGB val!
            trainer.initialized_teachers = {"rgb", "ir"}
            with torch.no_grad():
                trainer.rgb_teacher.adapter.weight.fill_(2.0)
            trainer.global_step = 30
            r4 = trainer.evaluate(current_phase=Phase.PHASE4_IR_FOCUS)
            self.assertNotIn("rgb_mAP@0.5", r4)
            self.assertEqual(r4["rgb_teacher_rgb_mAP@0.5"], 1.0)
            self.assertEqual(r4["rgb_teacher_ir_mAP@0.5"], 1.0)
            self.assertTrue(r4["is_best_rgb_teacher"])
            self.assertTrue(r4["is_best_rgb_teacher_ir"])
            self.assertEqual(trainer.best_rgb_teacher_map, 1.0)
            self.assertEqual(trainer.best_rgb_teacher_ir_map, 1.0)

            with self.assertLogs("evaluator", level="INFO") as captured:
                trainer.evaluator.print_history()
            self.assertTrue(any("rgb_teacher_rgb_mAP@0.5=1.0000" in line for line in captured.output))
            self.assertTrue(any("rgb_teacher_ir_mAP@0.5=1.0000" in line for line in captured.output))

            trainer.save_checkpoint("rgb_t_eval.pth")
            resumed = build_evaluation_trainer(root / "resumed")
            resumed.load_checkpoint(str(root / "rgb_t_eval.pth"))
            self.assertEqual(resumed.best_rgb_teacher_map, 1.0)
            self.assertEqual(resumed.best_rgb_teacher_ir_map, 1.0)


if __name__ == "__main__":
    unittest.main()
