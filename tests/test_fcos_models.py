import copy
import unittest
from unittest import mock

import torch

from config import FCOSModelConfig, TrainingConfig
from loss.detection_criterion import DetectionLossCriterion
from models.detector_wrapper import DetectorWrapper
from models import fcos_models
from models.fcos_models import (
    build_fcos_model,
    build_fcos_trio,
)
from models.fcos_adapter import ClassificationInitMode
from torchvision.models import VGG16_BN_Weights, VGG16_Weights, vgg16, vgg16_bn
from torchvision.models.detection import (
    FCOS_ResNet50_FPN_Weights,
    fcos_resnet50_fpn,
)
from torchvision.ops.misc import FrozenBatchNorm2d


def build_config(
    mode=ClassificationInitMode.COCO_TOWER, teacher_mode="two_teacher"
):
    return TrainingConfig(model=FCOSModelConfig(
        weights=None,
        pretrained_backbone=False,
        classification_init_mode=mode,
        min_sizes=(64, 96),
        max_size=128,
    ), device='cpu', teacher_mode=teacher_mode)


class TeacherLifecycleTests(unittest.TestCase):
    def test_initialize_selected_teacher_copies_parameters_and_buffers(self):
        student = torch.nn.BatchNorm1d(2)
        rgb, ir = copy.deepcopy(student), copy.deepcopy(student)
        with torch.no_grad():
            student.weight.fill_(3)
            student.running_mean.fill_(4)
            student.num_batches_tracked.fill_(7)
        fcos_models.initialize_teachers(student, {"rgb": rgb, "ir": ir}, names=("ir",))
        for name, value in student.state_dict().items():
            self.assertTrue(torch.equal(ir.state_dict()[name], value))
        self.assertTrue(torch.equal(rgb.weight, torch.ones(2)))
        self.assertEqual(rgb.num_batches_tracked.item(), 0)

    def test_ema_preserves_warmup_and_integer_buffer_behavior(self):
        for step, expected in ((0, 9.), (10, 4.5), (100, 1.)):
            with self.subTest(step=step):
                student = torch.nn.BatchNorm1d(2)
                teacher = copy.deepcopy(student).requires_grad_(False)
                with torch.no_grad():
                    student.weight.fill_(10)
                    student.running_mean.fill_(10)
                    student.num_batches_tracked.fill_(7)
                    teacher.weight.zero_()
                fcos_models.ema_update(teacher, student, alpha=.9, global_step=step)
                torch.testing.assert_close(teacher.weight, torch.full((2,), expected))
                torch.testing.assert_close(teacher.running_mean, torch.full((2,), expected))
                self.assertEqual(teacher.num_batches_tracked.item(), 7)
                self.assertIsNone(student.weight.grad)

    def test_ema_update_step_overrides_global_step_for_per_teacher_warmup(self):
        student = torch.nn.BatchNorm1d(2)
        teacher = copy.deepcopy(student).requires_grad_(False)
        with torch.no_grad():
            student.weight.fill_(10.0)
            teacher.weight.zero_()
        # Even when global_step is large, update_step=0 uses warmup alpha=1/10 -> 0.1*0 + 0.9*10 = 9.0.
        fcos_models.ema_update(teacher, student, alpha=0.9996, global_step=2000, update_step=0)
        torch.testing.assert_close(teacher.weight, torch.full((2,), 9.0))

    def test_teacher_forward_uses_eval_without_autograd_and_reuses_geometry(self):
        class Teacher(torch.nn.Module):
            def raw(self, images, **kwargs):
                self.seen = (self.training, kwargs)
                return images.square()

        teacher = fcos_models.get_teacher({"ir": Teacher()}, "ir")
        output = fcos_models.forward_teacher(
            teacher, torch.ones(1, requires_grad=True), sample_ids=("ir-1",), resize_short_edge=96,
        )
        self.assertFalse(output.requires_grad)
        self.assertEqual(teacher.seen, (False, {"sample_ids": ("ir-1",), "resize_short_edge": 96}))


class FactoryTests(unittest.TestCase):
    def test_factory_installs_adapter_and_criterion_without_downloads(self):
        config = build_config()
        sentinel = fcos_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=91,
            min_size=64, max_size=128,
        )
        wrapper = build_fcos_model(config, base_detector=sentinel)
        self.assertIsInstance(wrapper, DetectorWrapper)
        self.assertIs(wrapper.adapter.detector, sentinel)
        self.assertIsInstance(wrapper.criterion, DetectionLossCriterion)
        self.assertEqual(wrapper.adapter.class_names, ('person', 'car', 'bicycle'))

    def test_factory_honors_both_classification_modes(self):
        coco = build_fcos_model(build_config(ClassificationInitMode.COCO_TOWER),
                                     base_detector=fcos_resnet50_fpn(
                                         weights=None, weights_backbone=None, num_classes=91,
                                     ))
        random_head = build_fcos_model(build_config(ClassificationInitMode.RANDOM_HEAD),
                                            base_detector=fcos_resnet50_fpn(
                                                weights=None, weights_backbone=None, num_classes=91,
                                            ))
        self.assertEqual(coco.adapter.detector.head.classification_init_mode,
                         ClassificationInitMode.COCO_TOWER)
        self.assertEqual(random_head.adapter.detector.head.classification_init_mode,
                         ClassificationInitMode.RANDOM_HEAD)
        self.assertEqual(coco.adapter.detector.head.num_classes, 3)
        self.assertEqual(random_head.adapter.detector.head.num_classes, 3)

    def test_factory_forwards_trainable_backbone_layers(self):
        calls = {}

        def builder(**kwargs):
            calls.update(kwargs)
            return fcos_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=91,
                min_size=64, max_size=128,
            )

        config = build_config()
        config.model.trainable_backbone_layers = 2
        build_fcos_model(config, detector_builder=builder)
        self.assertEqual(calls['trainable_backbone_layers'], 2)
        self.assertIsNone(calls['weights'])
        self.assertEqual(calls['min_size'], (64, 96))
        self.assertEqual(calls['center_sampling_radius'], 1.5)

    def test_factory_configures_train_choice_and_eval_last_resize(self):
        wrapper = build_fcos_model(
            build_config(),
            base_detector=fcos_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                num_classes=91,
                min_size=64,
                max_size=128,
            ),
        )
        transform = wrapper.adapter.detector.transform
        image = torch.rand(3, 32, 32)

        transform.train()
        with mock.patch.object(transform, "torch_choice", return_value=64) as choice:
            train_image, _ = transform.resize(image)
        choice.assert_called_once_with((64, 96))
        self.assertEqual(train_image.shape[-2:], (64, 64))

        transform.eval()
        with mock.patch.object(
            transform,
            "torch_choice",
            side_effect=AssertionError("eval must use the final configured size"),
        ):
            eval_image, _ = transform.resize(image)
        self.assertEqual(eval_image.shape[-2:], (96, 96))

    def test_trio_deepcopies_complete_student_and_freezes_teachers(self):
        config = build_config()
        student, rgb_teacher, ir_teacher = build_fcos_trio(
            config,
            base_detector=fcos_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=91,
            ),
        )
        self.assertIsNot(student, rgb_teacher)
        self.assertIsNot(student, ir_teacher)
        self.assertEqual(student.state_dict().keys(), rgb_teacher.state_dict().keys())
        self.assertFalse(rgb_teacher.training)
        self.assertFalse(ir_teacher.training)
        self.assertTrue(all(not p.requires_grad for p in rgb_teacher.parameters()))
        self.assertTrue(all(not p.requires_grad for p in ir_teacher.parameters()))

    def test_factory_can_build_a_single_enabled_teacher(self):
        config = build_config(teacher_mode="rgb")
        student, rgb_teacher, ir_teacher = build_fcos_trio(
            config,
            base_detector=fcos_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=91,
            ),
        )
        self.assertIsNotNone(student)
        self.assertIsNotNone(rgb_teacher)
        self.assertIsNone(ir_teacher)
        self.assertFalse(rgb_teacher.training)

    def test_backbone_config_validation_and_weight_resolution(self):
        with self.assertRaises(ValueError):
            FCOSModelConfig(backbone="mobilenet")

        calls = {}

        def capture_builder(**kwargs):
            calls.clear()
            calls.update(kwargs)
            return fcos_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=91,
                min_size=64, max_size=128,
            )

        vgg_cfg = TrainingConfig(
            model=FCOSModelConfig(backbone="vgg16", weights="DEFAULT", min_sizes=(64,), max_size=128),
            device="cpu",
        )
        self.assertEqual(vgg_cfg.model.bbox_reg_mode, "exp_scale")
        build_fcos_model(vgg_cfg, detector_builder=capture_builder)
        self.assertIsNone(calls["weights"])
        self.assertEqual(calls["weights_backbone"], VGG16_Weights.IMAGENET1K_V1)

        vgg_bn_cfg = TrainingConfig(
            model=FCOSModelConfig(backbone="vgg16_bn", weights="DEFAULT", min_sizes=(64,), max_size=128),
            device="cpu",
        )
        self.assertEqual(vgg_bn_cfg.model.bbox_reg_mode, "exp_scale")
        build_fcos_model(vgg_bn_cfg, detector_builder=capture_builder)
        self.assertIsNone(calls["weights"])
        self.assertEqual(calls["weights_backbone"], VGG16_BN_Weights.IMAGENET1K_V1)

        res_cfg = TrainingConfig(
            model=FCOSModelConfig(backbone="resnet50", weights="DEFAULT", min_sizes=(64,), max_size=128),
            device="cpu",
        )
        self.assertEqual(res_cfg.model.bbox_reg_mode, "relu")
        build_fcos_model(res_cfg, detector_builder=capture_builder)
        self.assertEqual(calls["weights"], FCOS_ResNet50_FPN_Weights.DEFAULT)
        self.assertIsNone(calls["weights_backbone"])

    def test_vgg16_fpn_detector_builds_runs_forward_and_freezes_early_stages(self):
        cfg = TrainingConfig(
            model=FCOSModelConfig(
                backbone="vgg16",
                weights=None,
                pretrained_backbone=False,
                min_sizes=(64,),
                max_size=128,
            ),
            device="cpu",
        )
        wrapper = build_fcos_model(cfg)
        wrapper.train()
        images = [torch.rand(3, 64, 64)]
        targets = [{"boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]), "labels": torch.tensor([0])}]
        output = wrapper.raw(images, targets, sample_ids=("s0",), resize_short_edge=64)
        self.assertEqual(len(output.context.num_anchors_per_level), 5)
        self.assertEqual(output.context.num_anchors_per_level, (64, 16, 4, 1, 1))
        self.assertEqual([f.shape for f in output.context.features], [
            torch.Size([1, 256, 8, 8]),
            torch.Size([1, 256, 4, 4]),
            torch.Size([1, 256, 2, 2]),
        ])
        sup = wrapper.supervised_from_output(output, targets)
        self.assertTrue(all(torch.isfinite(loss) for loss in sup.losses.values()))
        # Verify autograd works cleanly with conv4_3 / conv5_3 / pool5 taps (no inplace ReLU error).
        sum(sup.losses.values()).backward()
        self.assertEqual(
            wrapper.adapter.detector.backbone.body.return_layers,
            {"22": "0", "29": "1", "30": "2"},
        )
        self.assertEqual(
            [block[0].in_channels for block in wrapper.adapter.detector.backbone.fpn.inner_blocks],
            [512, 512, 512],
        )

        # Verify stage freezing with pretrained ImageNet weights without downloading.
        with mock.patch("models.fcos_models.vgg16", return_value=vgg16(weights=None)):
            detector = fcos_models.fcos_vgg16_fpn(
                weights_backbone=VGG16_Weights.IMAGENET1K_V1,
                trainable_backbone_layers=3,
                min_size=64,
                max_size=128,
            )
        body = detector.backbone.body
        # First 2 stages (indices 0..9: conv1, conv2) frozen; stages 3..5 (10..30) trainable.
        self.assertFalse(body["0"].weight.requires_grad)
        self.assertFalse(body["7"].weight.requires_grad)
        self.assertTrue(body["10"].weight.requires_grad)
        self.assertTrue(body["28"].weight.requires_grad)

    def test_vgg16_bn_fpn_detector_freezes_bn_matches_eval_and_loads_in_evaluator(self):
        cfg = TrainingConfig(
            model=FCOSModelConfig(
                backbone="vgg16_bn",
                weights=None,
                pretrained_backbone=False,
                min_sizes=(64,),
                max_size=128,
            ),
            device="cpu",
        )
        wrapper = build_fcos_model(cfg)
        wrapper.train()
        images = [torch.rand(3, 64, 64)]
        targets = [{"boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]), "labels": torch.tensor([0])}]
        output = wrapper.raw(images, targets, sample_ids=("s0",), resize_short_edge=64)
        self.assertEqual(output.context.num_anchors_per_level, (64, 16, 4, 1, 1))
        self.assertEqual([f.shape for f in output.context.features], [
            torch.Size([1, 256, 8, 8]),
            torch.Size([1, 256, 4, 4]),
            torch.Size([1, 256, 2, 2]),
        ])
        sup = wrapper.supervised_from_output(output, targets)
        self.assertTrue(all(torch.isfinite(loss) for loss in sup.losses.values()))
        # Verify exp_scale produces strictly positive boxes (0% dead zero-area boxes) and Scale grads.
        decoded_wh = output.predictions[0].boxes[:, 2:] - output.predictions[0].boxes[:, :2]
        self.assertTrue(bool((decoded_wh > 0).all().item()))
        sum(sup.losses.values()).backward()
        scales = wrapper.adapter.detector.head.regression_head.scales
        self.assertIsNotNone(scales)
        self.assertEqual(len(scales), 5)
        self.assertTrue(any(s.scale.grad is not None and s.scale.grad.abs().item() > 0 for s in scales))
        self.assertEqual(
            wrapper.adapter.detector.backbone.body.return_layers,
            {"32": "0", "42": "1", "43": "2"},
        )

        # Verify pretrained vgg16_bn replaces all BatchNorm2d with FrozenBatchNorm2d
        # preserving exact eval-mode output and freezing stages 1..2.
        torch.manual_seed(0)
        ref_vgg = vgg16_bn(weights=None)
        with torch.no_grad():
            for module in ref_vgg.features:
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.weight.uniform_(0.5, 1.5)
                    module.bias.uniform_(-0.2, 0.2)
                    module.running_mean.uniform_(-0.5, 0.5)
                    module.running_var.uniform_(0.5, 2.0)
        ref_copy = copy.deepcopy(ref_vgg).eval()
        with mock.patch("models.fcos_models.vgg16_bn", return_value=ref_vgg):
            detector = fcos_models.fcos_vgg16_bn_fpn(
                weights_backbone=VGG16_BN_Weights.IMAGENET1K_V1,
                trainable_backbone_layers=3,
                min_size=64,
                max_size=128,
            )
        body = detector.backbone.body
        frozen_bns = [m for m in body.values() if isinstance(m, FrozenBatchNorm2d)]
        self.assertEqual(len(frozen_bns), 13)
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in body.values()))
        self.assertFalse(body["0"].weight.requires_grad)
        self.assertFalse(body["10"].weight.requires_grad)
        self.assertTrue(body["14"].weight.requires_grad)
        self.assertTrue(body["40"].weight.requires_grad)

        sample = torch.randn(1, 3, 64, 64)
        detector.train()
        with torch.no_grad():
            frozen_out = body(sample)["2"]
            ref_out = ref_copy.features(sample)
        torch.testing.assert_close(frozen_out, ref_out, atol=1e-5, rtol=1e-5)

        # Verify checkpoint saved from pretrained (FrozenBN) loads strictly into eval model (weights=None).
        trained_wrapper = build_fcos_model(cfg, base_detector=detector)
        eval_wrapper = build_fcos_model(cfg)
        eval_wrapper.load_state_dict(trained_wrapper.state_dict())

if __name__ == '__main__':
    unittest.main()
