import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import (
    AugConfig,
    CurriculumConfig,
    DataLoaderConfig,
    DistillConfig,
    EMAConfig,
    EvalLoaderConfig,
    FCOSModelConfig,
    LossConfig,
    TrainLoaderConfig,
    TrainingConfig,
    TeacherSchedule,
)
from models.detector_adapter import (
    AdapterOutput,
    CriterionResult,
    DetectorCriterion,
    DetectorAdapter,
    DistillationPair,
    DistillationSettings,
    Predictions,
    SupervisedBatch,
)
from models.detector_wrapper import DetectorWrapper
from data.augmentations import StudentAugmentor
from training.data_flow import RouteDataFlow
from evaluator import TrainingEvaluator
from scheduler import CurriculumScheduler
from trainer import CurriculumDomainAdaptationTrainer
from models.fcos_models import build_fcos_trio, copy_student_to_teacher, ema_update
from training.loss_flow import LossFlow


class TinyAdapter(DetectorAdapter):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.forward_calls = 0

    def forward(self, images, targets=None, sample_ids=None):
        self.forward_calls += 1
        predictions = tuple(
            Predictions(
                self.weight.expand(2, 3),
                self.weight.expand(2, 4),
                self.weight.expand(2),
            )
            for _ in images
        )
        return AdapterOutput(predictions, sample_ids=sample_ids)

    def prepare_supervised(self, output, targets):
        prepared = tuple(
            {
                "class_targets": torch.zeros_like(prediction.class_logits),
                "box_targets": torch.zeros_like(prediction.boxes),
                "quality_targets": torch.zeros_like(prediction.quality_logits),
                "foreground": torch.zeros_like(
                    prediction.quality_logits, dtype=torch.bool
                ),
            }
            for prediction in output.predictions
        )
        return SupervisedBatch(output.predictions, prepared)

    def prepare_distillation(self, student, teacher):
        if student.sample_ids != teacher.sample_ids:
            raise ValueError("sample IDs do not correspond")
        return DistillationPair(student.predictions, teacher.predictions)

    def postprocess(self, output):
        return []


class TinyCriterion(DetectorCriterion):
    def __init__(self):
        super().__init__()
        self.distill_calls = 0

    def supervised(self, batch):
        return CriterionResult({
            "loss_cls": sum(
                prediction.class_logits.square().mean()
                for prediction in batch.predictions
            )
        })

    def distillation(self, pair, settings):
        self.distill_calls += 1
        return CriterionResult(
            losses={
                "loss_kd_cls": sum(
                    (student.class_logits - teacher.class_logits)
                    .square()
                    .mean()
                    for student, teacher in zip(pair.student, pair.teacher)
                )
            },
            metrics={"kd_selected_count": torch.tensor(1.0)},
        )


class RGBDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (
            torch.full((3, 16, 16), 0.5 + index * 0.01),
            {
                "boxes": torch.tensor([[2.0, 2.0, 8.0, 8.0]]),
                "labels": torch.tensor([0]),
                "stem": f"rgb-{index}",
            },
            f"rgb-{index}",
        )


class IRDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return torch.full((3, 16, 16), 0.2), f"ir-{index}"


def collate_rgb(batch):
    return (
        torch.stack([item[0] for item in batch]),
        [item[1] for item in batch],
        tuple(item[2] for item in batch),
    )


def collate_ir(batch):
    return torch.stack([item[0] for item in batch]), tuple(item[1] for item in batch)


class StatefulLRScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = state["steps"]


def build_config(**kwargs):
    curriculum = kwargs.pop(
        "curriculum",
        CurriculumConfig(phase1_end=0, phase2_end=10, phase3_end=20),
    )
    return TrainingConfig(
        model=FCOSModelConfig(weights=None, pretrained_backbone=False),
        distill=DistillConfig(
            rgb_teacher=TeacherSchedule(
                phase1=(1.0, 0.0), phase2=(1.0, 0.0),
                phase3=(1.0, 0.0), phase4=(1.0, 0.0),
            ),
            ir_teacher=TeacherSchedule(
                phase1=(1.0, 0.0), phase2=(1.0, 0.0),
                phase3=(1.0, 0.0), phase4=(1.0, 0.0),
            ),
        ),
        ema=kwargs.pop("ema", EMAConfig(alpha=0.0, start_steps=2)),
        curriculum=curriculum,
        loss=LossConfig(
            p1_sup_weight=1.0, p1_distill_weight=0.0,
            p2_sup_weight=1.0, p2_distill_weight=1.0,
            p3_sup_weight=1.0, p3_distill_weight=1.0,
            p4_sup_weight=0.0, p4_distill_weight=1.0,
        ),
        loader=DataLoaderConfig(
            train=TrainLoaderConfig(batch_size=1, num_workers=0),
            eval=EvalLoaderConfig(batch_size=1, num_workers=0),
        ),
        aug=AugConfig(
            hflip_prob=0.0,
            blur_prob=0.0,
            brightness_prob=0.0,
            contrast_prob=0.0,
            strong_aug=False,
        ),
        total_iters=kwargs.pop("total_iters", 4),
        device="cpu",
        output_dir=kwargs.pop("output_dir", "outputs"),
        teacher_mode=kwargs.pop("teacher_mode", "two_teacher"),
    )


def build_trainer(config):
    student = DetectorWrapper(TinyAdapter(), TinyCriterion())
    with mock.patch("models.fcos_models.build_fcos_model", return_value=student):
        student, rgb_teacher, ir_teacher = build_fcos_trio(config)
    rgb_loader = DataLoader(RGBDataset(), batch_size=1, collate_fn=collate_rgb)
    ir_loader = DataLoader(IRDataset(), batch_size=1, collate_fn=collate_ir)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    trainer = CurriculumDomainAdaptationTrainer(
        student=student,
        rgb_teacher=rgb_teacher,
        ir_teacher=ir_teacher,
        optimizer=optimizer,
        config=config,
        data_flow=RouteDataFlow(rgb_loader, ir_loader, device="cpu", augmentor=StudentAugmentor(config)),
        scheduler=CurriculumScheduler(config),
        evaluator=TrainingEvaluator(config, teachers={"rgb": rgb_teacher, "ir": ir_teacher}),
    )
    return trainer, student, rgb_teacher, ir_teacher


class CurriculumIntegrationTests(unittest.TestCase):
    def test_interleaved_routes_train_and_resume_through_the_existing_trainer(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = build_config(
                output_dir=output_dir, total_iters=10,
                ema=EMAConfig(alpha=0.0, start_steps=0),
                curriculum=CurriculumConfig(
                    phase1_end=0, phase2_end=10, phase3_end=10,
                    phase2_rgb_sampling_ratio=0.7, sampling_mode="interleaved",
                ),
            )
            trainer, student, rgb_teacher, ir_teacher = build_trainer(config)
            initial_weight = student.adapter.weight.detach().clone()
            logs = [trainer.train_one_iteration() for _ in range(4)]
            self.assertEqual(
                [log["step_type"] for log in logs],
                ["p2_rgb_flow", "p2_ir_flow", "p2_rgb_flow", "p2_rgb_flow"],
            )
            self.assertFalse(torch.equal(student.adapter.weight, initial_weight))
            self.assertEqual(rgb_teacher.adapter.forward_calls, 3)
            self.assertEqual(ir_teacher.adapter.forward_calls, 1)
            trainer.save_checkpoint("interleaved.pth")
            resumed, _, _, _ = build_trainer(config)
            resumed.load_checkpoint(f"{output_dir}/interleaved.pth")
            self.assertEqual(
                [resumed.train_one_iteration()["step_type"] for _ in range(6)],
                ["p2_rgb_flow", "p2_ir_flow", "p2_rgb_flow", "p2_rgb_flow", "p2_ir_flow", "p2_rgb_flow"],
            )

    def _phase4_config(self, *, ratio=0.2, output_dir="outputs"):
        config = build_config(
            curriculum=CurriculumConfig(
                phase1_end=0, phase2_end=0, phase3_end=0,
                phase4_rgb_sampling_ratio=ratio,
            ),
            ema=EMAConfig(alpha=0.0, start_steps=0),
            total_iters=10, output_dir=output_dir,
        )
        # Supervised classification uses sup_weight_cls=1.0, independent of KD's weight_logits=4.0.
        config.loss = LossConfig(weight_logits=4.0)
        return config

    def test_phase4_rgb_step_uses_gt_without_kd_or_ema(self):
        trainer, student, rgb_teacher, ir_teacher = build_trainer(self._phase4_config())
        with mock.patch.object(student, "raw", wraps=student.raw) as student_raw:
            logs = trainer.train_one_iteration()

        self.assertEqual(logs["step_type"], "p4_rgb_supervised")
        self.assertEqual(student_raw.call_args.kwargs["sample_ids"], ("rgb-0",))
        self.assertEqual(student_raw.call_args.args[1][0]["stem"], "rgb-0")
        torch.testing.assert_close(
            student_raw.call_args.args[0], torch.full((1, 3, 16, 16), 0.5)
        )
        self.assertEqual(logs["sup_loss_cls"], 1.0)
        self.assertEqual(logs["total_loss"], 1.0)
        self.assertAlmostEqual(student.adapter.weight.item(), 0.8, places=6)
        self.assertEqual(student.criterion.distill_calls, 0)
        self.assertEqual(rgb_teacher.adapter.forward_calls, 0)
        self.assertEqual(ir_teacher.adapter.forward_calls, 0)
        self.assertEqual(rgb_teacher.adapter.weight.item(), 1.0)
        self.assertEqual(ir_teacher.adapter.weight.item(), 1.0)

    def test_phase4_ir_step_keeps_kd_and_updates_only_ir_teacher(self):
        trainer, student, rgb_teacher, ir_teacher = build_trainer(self._phase4_config())
        trainer.train_one_iteration()
        with mock.patch.object(student, "raw", wraps=student.raw) as student_raw:
            logs = trainer.train_one_iteration()

        self.assertEqual(logs["step_type"], "p4_ir_focus")
        self.assertEqual(student_raw.call_args.kwargs["sample_ids"], ("ir-0",))
        self.assertIsNone(student_raw.call_args.args[1])
        self.assertFalse(any(name.startswith("sup_") for name in logs))
        self.assertIn("loss_kd_cls_ir", logs)
        self.assertEqual(student.criterion.distill_calls, 1)
        self.assertEqual(ir_teacher.adapter.forward_calls, 1)
        # Step 1 (sup_weight_cls=1.0): 1.0 -> 0.8; Step 2 (KD weight_logits=4.0): 0.8 -> 0.96.
        self.assertAlmostEqual(student.adapter.weight.item(), 0.96, places=6)
        self.assertEqual(ir_teacher.adapter.weight.item(), student.adapter.weight.item())
        self.assertEqual(rgb_teacher.adapter.weight.item(), 1.0)

    def test_phase4_zero_rgb_ratio_runs_only_the_existing_ir_flow(self):
        trainer, student, rgb_teacher, ir_teacher = build_trainer(
            self._phase4_config(ratio=0.0)
        )
        logs = [trainer.train_one_iteration() for _ in range(5)]

        self.assertEqual([log["step_type"] for log in logs], ["p4_ir_focus"] * 5)
        self.assertTrue(all("loss_kd_cls_ir" in log for log in logs))
        self.assertTrue(all(not any(name.startswith("sup_") for name in log) for log in logs))
        self.assertEqual(student.criterion.distill_calls, 5)
        self.assertEqual(rgb_teacher.adapter.forward_calls, 0)
        self.assertEqual(ir_teacher.adapter.forward_calls, 5)

    def test_phase4_checkpoint_resumes_the_rgb_ir_cycle(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = self._phase4_config(output_dir=output_dir)
            trainer, _, _, _ = build_trainer(config)
            for _ in range(3):
                trainer.train_one_iteration()
            trainer.save_checkpoint("phase4.pth")
            resumed, _, _, _ = build_trainer(config)
            resumed.load_checkpoint(f"{output_dir}/phase4.pth")

            self.assertEqual(resumed.global_step, 3)
            self.assertTrue(resumed.ema_initialized)
            self.assertEqual(
                [resumed.train_one_iteration()["step_type"] for _ in range(3)],
                ["p4_ir_focus", "p4_ir_focus", "p4_rgb_supervised"],
            )

    def test_trainer_uses_one_resize_choice_for_student_and_teacher(self):
        config = build_config(
            teacher_mode="rgb",
            ema=EMAConfig(alpha=0.0, start_steps=0),
            curriculum=CurriculumConfig(
                phase1_end=0,
                phase2_end=10,
                phase3_end=20,
                phase2_rgb_sampling_ratio=1.0,
            ),
        )
        trainer, student, rgb_teacher, _ = build_trainer(config)

        with (
            mock.patch.object(
                student,
                "select_training_resize_short_edge",
                return_value=672,
            ) as choose,
            mock.patch.object(student, "raw", wraps=student.raw) as student_raw,
            mock.patch.object(
                rgb_teacher, "raw", wraps=rgb_teacher.raw
            ) as teacher_raw,
        ):
            trainer.train_one_iteration()

        choose.assert_called_once_with()
        self.assertEqual(student_raw.call_args.kwargs["resize_short_edge"], 672)
        self.assertEqual(teacher_raw.call_args.kwargs["resize_short_edge"], 672)

    def test_lr_scheduler_steps_and_resumes_with_checkpoint(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = build_config(output_dir=output_dir)
            trainer, _, _, _ = build_trainer(config)
            trainer.lr_scheduler = StatefulLRScheduler()

            logs = trainer.train_one_iteration()
            self.assertEqual(trainer.lr_scheduler.steps, 1)
            self.assertEqual(logs["lr"], trainer.optimizer.param_groups[0]["lr"])
            trainer.save_checkpoint("lr-state.pth")

            resumed, _, _, _ = build_trainer(config)
            resumed.lr_scheduler = StatefulLRScheduler()
            resumed.load_checkpoint(f"{output_dir}/lr-state.pth")

            self.assertEqual(resumed.lr_scheduler.steps, 1)

    def test_uhl_uses_its_dedicated_component_weight(self):
        class UHLCriterion(TinyCriterion):
            def distillation(self, pair, settings):
                result = super().distillation(pair, settings)
                return CriterionResult({"loss_kd_uhl": result.losses["loss_kd_cls"]}, {})

        loss_config = LossConfig(
            weight_logits=4.0,
            weight_deltas=3.0,
            weight_quality=2.0,
            weight_uhl=0.25,
        )

        flow = LossFlow(
            uhl=loss_config.weight_uhl, quality=loss_config.weight_quality,
            deltas=loss_config.weight_deltas, logits=loss_config.weight_logits,
        )
        student = DetectorWrapper(TinyAdapter(), UHLCriterion())
        teacher = DetectorWrapper(TinyAdapter(), TinyCriterion()).requires_grad_(False)
        with torch.no_grad():
            teacher.adapter.weight.fill_(3.0)
        images = torch.zeros(1, 3, 16, 16)
        flow.distill(
            student, student.raw(images, sample_ids=("sample",)),
            teacher.raw(images, sample_ids=("sample",)), None,
            teacher_name="ir", phase_weight=0.5,
        )

        # Raw squared error is 4, scaled by UHL weight .25 and phase weight .5.
        self.assertEqual(flow.total_loss.item(), 0.5)
        self.assertEqual(flow.logs["loss_kd_uhl_ir"], 0.5)
        flow.total_loss.backward()
        self.assertEqual(student.adapter.weight.grad.item(), -0.5)
        self.assertIsNone(teacher.adapter.weight.grad)

    def test_supervised_and_distill_use_independent_cls_weights(self):
        loss_config = LossConfig()
        self.assertEqual(loss_config.sup_weight_cls, 1.0)
        self.assertEqual(loss_config.sup_weight_box, 1.0)
        self.assertEqual(loss_config.sup_weight_quality, 1.0)
        self.assertEqual(loss_config.weight_logits, 4.0)

        flow = LossFlow(
            uhl=loss_config.weight_uhl,
            quality=loss_config.weight_quality,
            deltas=loss_config.weight_deltas,
            logits=loss_config.weight_logits,
            sup_cls=loss_config.sup_weight_cls,
            sup_box=loss_config.sup_weight_box,
            sup_quality=loss_config.sup_weight_quality,
        )
        student = DetectorWrapper(TinyAdapter(), TinyCriterion())
        teacher = DetectorWrapper(TinyAdapter(), TinyCriterion()).requires_grad_(False)
        with torch.no_grad():
            teacher.adapter.weight.fill_(2.0)
        images = torch.zeros(1, 3, 16, 16)
        targets = [{"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}]
        student_out = student.raw(images, targets, sample_ids=("sample",))
        teacher_out = teacher.raw(images, sample_ids=("sample",))

        flow.supervised(student, student_out, targets, phase_weight=1.0)
        flow.distill(
            student, student_out, teacher_out, None,
            teacher_name="rgb", phase_weight=1.0,
        )
        # Supervised loss_cls=1.0 * sup_cls(1.0) = 1.0; KD loss_kd_cls=(1-2)^2 * logits(4.0) = 4.0.
        self.assertEqual(flow.logs["sup_loss_cls"], 1.0)
        self.assertEqual(flow.logs["loss_kd_cls_rgb"], 4.0)
        self.assertEqual(flow.total_loss.item(), 5.0)

    def test_ema_copies_integral_buffers_and_interpolates_float_buffers(self):
        student = nn.BatchNorm1d(2)
        teacher = nn.BatchNorm1d(2)
        with torch.no_grad():
            student.running_mean.fill_(4.0)
            student.running_var.fill_(9.0)
            student.num_batches_tracked.fill_(7)
            teacher.running_mean.zero_()
            teacher.running_var.fill_(1.0)
            teacher.num_batches_tracked.zero_()
        copy_student_to_teacher(teacher, student)
        self.assertTrue(torch.equal(teacher.running_mean, student.running_mean))
        self.assertTrue(torch.equal(teacher.num_batches_tracked, student.num_batches_tracked))
        with torch.no_grad():
            student.running_mean.fill_(8.0)
            student.running_var.fill_(5.0)
            student.num_batches_tracked.fill_(11)
        ema_update(teacher, student, alpha=0.5)
        self.assertTrue(torch.allclose(teacher.running_mean, torch.full((2,), 6.0)))
        self.assertTrue(torch.allclose(teacher.running_var, torch.full((2,), 7.0)))
        self.assertTrue(torch.equal(teacher.num_batches_tracked, student.num_batches_tracked))

    def test_ema_start_kd_and_resume_lifecycle(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = build_config(output_dir=output_dir)
            trainer, student, rgb_teacher, ir_teacher = build_trainer(config)

            trainer.train_one_iteration()
            trainer.train_one_iteration()
            self.assertFalse(trainer.ema_initialized)
            self.assertEqual(rgb_teacher.adapter.forward_calls, 0)
            self.assertEqual(ir_teacher.adapter.forward_calls, 0)
            self.assertEqual(student.criterion.distill_calls, 0)

            student_before_ema_start = student.adapter.weight.item()
            trainer.train_one_iteration()
            self.assertTrue(trainer.ema_initialized)
            self.assertEqual(rgb_teacher.adapter.forward_calls, 1)
            self.assertEqual(ir_teacher.adapter.forward_calls, 0)
            self.assertEqual(student.criterion.distill_calls, 1)
            self.assertAlmostEqual(
                ir_teacher.adapter.weight.item(), student_before_ema_start
            )
            self.assertNotEqual(
                rgb_teacher.adapter.weight.item(),
                ir_teacher.adapter.weight.item(),
            )

            trainer.save_checkpoint("resume.pth")
            with mock.patch("models.fcos_models.copy_student_to_teacher") as hard_copy:
                trainer.load_checkpoint(
                    f"{output_dir}/resume.pth"
                )
                trainer.train_one_iteration()
                hard_copy.assert_not_called()

    def test_checkpoint_restores_phase_evaluator_state(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = build_config(output_dir=output_dir)
            trainer, _, _, _ = build_trainer(config)
            trainer.evaluator.history = [{"global_step": 3}]
            trainer.best_map = 0.61
            trainer.save_checkpoint("evaluator-state.pth")

            resumed, _, _, _ = build_trainer(config)
            resumed.load_checkpoint(f"{output_dir}/evaluator-state.pth")

            self.assertEqual(resumed.best_map, 0.61)
            self.assertEqual(
                resumed.evaluator.history, [{"global_step": 3}]
            )

    def test_missing_teacher_state_raises_from_pytorch_load_state_dict(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = build_config(output_dir=output_dir)
            trainer, _, _, _ = build_trainer(config)
            trainer.save_checkpoint("complete.pth")
            checkpoint_path = f"{output_dir}/complete.pth"
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            checkpoint["ir_teacher"] = None
            torch.save(checkpoint, checkpoint_path)

            resumed, _, _, _ = build_trainer(config)
            with self.assertRaises(TypeError):
                resumed.load_checkpoint(checkpoint_path)

    def test_trainer_can_run_with_only_the_selected_teacher(self):
        config = build_config(
            teacher_mode="rgb", ema=EMAConfig(alpha=0.0, start_steps=0)
        )
        trainer, _, rgb_teacher, _ = build_trainer(config)
        trainer.ir_teacher = None
        logs = trainer.train_one_iteration()
        self.assertTrue(trainer.ema_initialized)
        self.assertEqual(rgb_teacher.adapter.forward_calls, 1)
        self.assertIn("loss_kd_cls_rgb", logs)

    def test_p2_ir_route_keeps_rgb_ground_truth(self):
        config = build_config(curriculum=CurriculumConfig(
            phase1_end=0, phase2_end=10, phase3_end=20,
            phase2_rgb_sampling_ratio=0.0,
        ))
        trainer, _, _, _ = build_trainer(config)
        with mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as raw:
            logs = trainer.train_one_iteration()
        self.assertEqual(logs["step_type"], "p2_ir_flow")
        targets = raw.call_args.args[1]
        self.assertIsNotNone(targets)
        self.assertEqual(raw.call_args.kwargs["sample_ids"], ("rgb-0",))
        self.assertEqual(targets[0]["stem"], "rgb-0")
        self.assertGreater(logs["sup_loss_cls"], 0)

    def test_ir_route_uses_one_sample_for_both_views(self):
        config = build_config(
            curriculum=CurriculumConfig(
                phase1_end=0, phase2_end=0, phase3_end=20,
                phase3_rgb_sampling_ratio=0.0,
            ),
            ema=EMAConfig(alpha=0.0, start_steps=0),
        )
        trainer, _, _, _ = build_trainer(config)
        with (
            mock.patch.object(trainer.student, "raw", wraps=trainer.student.raw) as student_raw,
            mock.patch.object(trainer.ir_teacher, "raw", wraps=trainer.ir_teacher.raw) as teacher_raw,
        ):
            logs = trainer.train_one_iteration()
        self.assertEqual(logs["step_type"], "p3_ir_flow")
        self.assertEqual(student_raw.call_args.kwargs["sample_ids"], ("ir-0",))
        self.assertEqual(teacher_raw.call_args.kwargs["sample_ids"], ("ir-0",))
        self.assertTrue(torch.equal(student_raw.call_args.args[0], teacher_raw.call_args.args[0]))
        self.assertIsNone(student_raw.call_args.args[1])
        self.assertFalse(any(name.startswith("sup_") for name in logs))

    def test_positionwise_wrapper_rejects_different_sample_ids(self):
        student = DetectorWrapper(TinyAdapter(), TinyCriterion())
        teacher = DetectorWrapper(TinyAdapter(), TinyCriterion()).eval()
        student_output = student.raw(
            [torch.zeros(3, 8, 8)], sample_ids=("sample-a",)
        )
        teacher_output = teacher.raw(
            [torch.zeros(3, 8, 8)], sample_ids=("sample-b",)
        )
        with self.assertRaisesRegex(ValueError, "sample"):
            student.distill_from_outputs(student_output, teacher_output, DistillationSettings(1.0, 0.0))

    def test_every_scheduler_route_is_exactly_named(self):
        config = build_config(
            curriculum=CurriculumConfig(
                phase1_end=1,
                phase2_end=3,
                phase3_end=5,
                phase2_rgb_sampling_ratio=0.5,
                phase3_rgb_sampling_ratio=0.5,
            ),
            total_iters=6,
        )
        scheduler = CurriculumScheduler(config)
        self.assertEqual(scheduler.get_next_step(0), "p1_rgb_supervised")
        self.assertIn(scheduler.get_next_step(1), {"p2_rgb_flow", "p2_ir_flow"})
        self.assertIn(scheduler.get_next_step(2), {"p2_rgb_flow", "p2_ir_flow"})
        self.assertIn(scheduler.get_next_step(3), {"p3_rgb_flow", "p3_ir_flow"})
        self.assertIn(scheduler.get_next_step(4), {"p3_rgb_flow", "p3_ir_flow"})
        self.assertEqual(scheduler.get_next_step(5), "p4_rgb_supervised")


if __name__ == "__main__":
    unittest.main()
