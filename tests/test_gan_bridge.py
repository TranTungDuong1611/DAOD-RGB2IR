"""Image contracts for the frozen RGB-to-IR bridge."""

import copy
from pathlib import Path
import tempfile
import unittest
import zipfile

import torch
from torch import nn

from config import AugConfig, TrainingConfig
from data.augmentations import StudentAugmentor
from training.data_flow import RouteDataFlow


class FirstChannelGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.inputs = []

    def forward(self, images):
        self.inputs.append(images.detach().clone())
        return images[:, :1] * self.scale


class GANTranslationTests(unittest.TestCase):
    def test_translation_normalizes_pads_crops_and_freezes_without_input_gradient(self):
        from training.gan_bridge import FrozenGANTranslator

        generator = FirstChannelGenerator()
        translator = FrozenGANTranslator(generator)
        translator.train()
        images = torch.linspace(0, 1, 2 * 3 * 9 * 11).reshape(2, 3, 9, 11).requires_grad_()
        output = translator(images)
        self.assertEqual(output.shape, images.shape)
        self.assertTrue(torch.allclose(output[:, 0], images[:, 0]))
        self.assertTrue(torch.equal(output[:, 0], output[:, 2]))
        self.assertEqual(generator.inputs[0].shape, (1, 3, 12, 12))
        self.assertAlmostEqual(generator.inputs[0][0, 0, 0, 0].item(), -1)
        self.assertFalse(output.requires_grad)
        self.assertFalse(generator.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in generator.parameters()))
        self.assertEqual(output.device, images.device)

    def test_bad_input_and_output_contracts_are_rejected(self):
        from training.gan_bridge import FrozenGANTranslator

        translator = FrozenGANTranslator(FirstChannelGenerator())
        for images in (torch.zeros(3, 8, 8), torch.zeros(1, 1, 8, 8),
                       torch.zeros(0, 3, 8, 8), torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
                       torch.full((1, 3, 8, 8), float("nan")), torch.full((1, 3, 8, 8), 2.0)):
            with self.subTest(shape=images.shape), self.assertRaises(ValueError):
                translator(images)
        with self.assertRaisesRegex(ValueError, "output"):
            FrozenGANTranslator(nn.Identity())(torch.zeros(1, 3, 8, 8))

    def test_generator_has_reference_state_keys_and_odd_shape_translation(self):
        from models.cyclegan_generator import CycleGANGenerator
        from training.gan_bridge import FrozenGANTranslator

        generator = CycleGANGenerator(ngf=4)
        state = generator.state_dict()
        self.assertEqual(state["model.1.weight"].shape, (4, 3, 7, 7))
        self.assertEqual(state["model.10.conv_block.1.weight"].shape, (16, 16, 3, 3))
        self.assertEqual(state["model.18.conv_block.5.weight"].shape, (16, 16, 3, 3))
        self.assertEqual(state["model.26.weight"].shape, (1, 4, 7, 7))
        self.assertNotIn("model.2.running_mean", state)
        output = FrozenGANTranslator(generator)(torch.rand(1, 3, 17, 19))
        self.assertEqual(output.shape, (1, 3, 17, 19))
        self.assertTrue(bool(((output >= 0) & (output <= 1)).all()))

    def test_checkpoint_load_preserves_weights_rng_and_translation_at_any_path(self):
        from models.cyclegan_generator import CycleGANGenerator
        from training.gan_bridge import load_gan_translator

        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "G_A.pth", Path(directory) / "copy.pth"
            source = CycleGANGenerator(ngf=4)
            torch.save(source.state_dict(), first)
            second.write_bytes(first.read_bytes())
            rng = torch.random.get_rng_state().clone()
            def factory():
                return CycleGANGenerator(ngf=4)

            loaded = load_gan_translator(str(first), "cpu", generator_factory=factory)
            moved = load_gan_translator(str(second), "cpu", generator_factory=factory)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.generator.state_dict()[name]))
            images = torch.rand(1, 3, 17, 19)
            self.assertTrue(torch.equal(loaded(images), moved(images)))
            self.assertFalse(loaded.training)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            broken = copy.deepcopy(source.state_dict())
            broken.pop("model.1.weight")
            torch.save(broken, first)
            with self.assertRaisesRegex(ValueError, "checkpoint|architecture"):
                load_gan_translator(str(first), "cpu", generator_factory=factory)
            with self.assertRaises(FileNotFoundError):
                load_gan_translator(str(Path(directory) / "missing.pth"), "cpu")

    def test_load_flsesim_resume_checkpoint_and_module_prefix(self):
        from models.cyclegan_generator import CycleGANGenerator
        from training.gan_bridge import is_valid_gan_checkpoint_path, load_gan_translator

        with tempfile.TemporaryDirectory() as directory:
            resume_path = Path(directory) / "flsesim_resume_latest.pth"
            source = CycleGANGenerator(ngf=4)
            prefixed = {f"module.{name}": tensor for name, tensor in source.state_dict().items()}
            payload = {
                "epoch": 39,
                "netG": prefixed,
                "source_dir": Path(directory),
            }
            torch.save(payload, resume_path)
            self.assertTrue(is_valid_gan_checkpoint_path(resume_path))
            rng = torch.random.get_rng_state().clone()

            loaded = load_gan_translator(
                str(resume_path), "cpu", generator_factory=lambda: CycleGANGenerator(ngf=4)
            )
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.generator.state_dict()[name]))

    def test_load_kaggle_unpacked_checkpoint_directory_and_nested_file(self):
        from models.cyclegan_generator import CycleGANGenerator
        from training.gan_bridge import is_valid_gan_checkpoint_path, load_gan_translator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = CycleGANGenerator(ngf=4)
            packed = root / "packed_resume.pth"
            torch.save({"epoch": 39, "netG": source.state_dict()}, packed)

            # Simulate Kaggle auto-unpacking flsesim_resume_latest.pth into a directory.
            unpacked_dir = root / "flsesim_resume_latest.pth"
            unpacked_dir.mkdir()
            with zipfile.ZipFile(packed, "r") as archive:
                archive.extractall(unpacked_dir)

            self.assertTrue(is_valid_gan_checkpoint_path(unpacked_dir))
            loaded = load_gan_translator(
                str(unpacked_dir), "cpu", generator_factory=lambda: CycleGANGenerator(ngf=4)
            )
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.generator.state_dict()[name]))

            # Simulate a directory containing a nested .pth file.
            nested_dir = root / "nested_weights"
            nested_dir.mkdir()
            (nested_dir / "best_net_G_A.pth").write_bytes(packed.read_bytes())
            self.assertTrue(is_valid_gan_checkpoint_path(nested_dir))
            nested_loaded = load_gan_translator(
                str(nested_dir), "cpu", generator_factory=lambda: CycleGANGenerator(ngf=4)
            )
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, nested_loaded.generator.state_dict()[name]))

            # Empty directory is rejected.
            empty_dir = root / "empty"
            empty_dir.mkdir()
            self.assertFalse(is_valid_gan_checkpoint_path(empty_dir))
            with self.assertRaises(FileNotFoundError):
                load_gan_translator(str(empty_dir), "cpu", generator_factory=lambda: CycleGANGenerator(ngf=4))


class BridgeDataFlowTests(unittest.TestCase):
    def build_flow(self, flip=0.0, *, intermediate_domain="randommono_clahe_bezier"):
        self.images = torch.zeros(1, 3, 8, 8)
        self.images[:, 0] = 1.0
        self.target = {"boxes": torch.tensor([[1., 2., 4., 6.]]), "labels": torch.tensor([0]), "stem": "source"}
        config = TrainingConfig(
            aug=AugConfig(hflip_prob=flip, blur_prob=0, brightness_prob=0, contrast_prob=0, strong_aug=False),
            intermediate_domain=intermediate_domain,
        )
        self.generator = FirstChannelGenerator()
        from training.gan_bridge import FrozenGANTranslator
        return RouteDataFlow(
            [(self.images, [self.target], ("source",))],
            [(torch.full_like(self.images, 0.2), ("target",))],
            device="cpu", augmentor=StudentAugmentor(config),
            gan_translator=FrozenGANTranslator(self.generator),
        )

    def prepare(self, flow, domain, alpha=0.5):
        return flow.prepare(
            source_domain="ir" if domain == "ir_real" else "rgb", use_gt=domain != "ir_real",
            student_alpha=alpha, teacher_alpha=alpha, appearance_domain=domain,
        )

    def test_rgb_batch_requires_explicit_sample_ids(self):
        prepared = self.build_flow()
        flow = RouteDataFlow(
            [(self.images, [self.target])], None,
            device="cpu", augmentor=prepared.augmentor,
        )
        with self.assertRaises(ValueError):
            self.prepare(flow, "rgb")

    def test_ir_batch_rejects_extra_fields(self):
        prepared = self.build_flow()
        flow = RouteDataFlow(
            [], [(self.images, ("target",), [self.target])],
            device="cpu", augmentor=prepared.augmentor,
        )
        with self.assertRaises(ValueError):
            self.prepare(flow, "ir_real")

    def test_each_appearance_selects_the_correct_source_and_gt(self):
        flow = self.build_flow(intermediate_domain="saga")
        rgb = self.prepare(flow, "rgb")
        saga = self.prepare(flow, "saga")
        gan = self.prepare(flow, "ir_gan")
        ir = self.prepare(flow, "ir_real")
        self.assertTrue(torch.equal(rgb["teacher_images"], self.images))
        self.assertTrue(torch.equal(saga["teacher_images"][0, :, 0, 0], self.images[0, :, 0, 0]))
        self.assertTrue(torch.allclose(saga["teacher_images"][0, :, 3, 2], torch.tensor([0.6495, 0.1495, 0.1495])))
        self.assertTrue(torch.equal(gan["teacher_images"], torch.ones_like(self.images)))
        self.assertEqual(len(self.generator.inputs), 1)
        self.assertTrue(torch.equal(self.generator.inputs[0], self.images * 2 - 1))
        for batch in (rgb, saga, gan):
            self.assertEqual(batch["sample_ids"], ("source",))
            self.assertTrue(torch.equal(batch["targets"][0]["boxes"], self.target["boxes"]))
        self.assertIsNone(ir["targets"])
        self.assertEqual(ir["sample_ids"], ("target",))

    def test_default_intermediate_domain_transforms_full_image_without_gt_box_shortcut(self):
        torch.manual_seed(7)
        flow = self.build_flow()
        batch = self.prepare(flow, "saga", alpha=0.25)
        self.assertEqual(batch["sample_ids"], ("source",))
        self.assertTrue(torch.equal(batch["targets"][0]["boxes"], self.target["boxes"]))
        self.assertTrue(torch.isfinite(batch["teacher_images"]).all())
        self.assertTrue(bool(((batch["teacher_images"] >= 0) & (batch["teacher_images"] <= 1)).all()))
        # Unlike SAGA, background pixels outside the GT box are transformed identically to object pixels.
        self.assertTrue(
            torch.allclose(batch["teacher_images"][0, :, 0, 0], batch["teacher_images"][0, :, 3, 2])
        )
        self.assertFalse(torch.allclose(batch["teacher_images"][0, :, 0, 0], self.images[0, :, 0, 0]))

    def test_shared_flip_keeps_gan_views_boxes_and_identity_aligned(self):
        flow = self.build_flow(flip=1.0)
        batch = self.prepare(flow, "ir_gan")
        self.assertTrue(torch.equal(batch["targets"][0]["boxes"], torch.tensor([[4., 2., 7., 6.]])))
        self.assertTrue(torch.equal(batch["student_images"], batch["teacher_images"]))
        self.assertEqual(batch["sample_ids"], ("source",))

    def test_empty_gt_keeps_saga_images_unchanged(self):
        flow = self.build_flow(intermediate_domain="saga")
        self.target["boxes"] = torch.empty(0, 4)
        self.target["labels"] = torch.empty(0, dtype=torch.long)
        self.assertTrue(torch.equal(self.prepare(flow, "saga")["teacher_images"], self.images))


if __name__ == "__main__":
    unittest.main()
