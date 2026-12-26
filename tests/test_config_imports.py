"""Keep configuration usable without importing detector implementations."""

from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


class ConfigImportTests(unittest.TestCase):
    def run_isolated(self, code):
        result = subprocess.run(
            [sys.executable, "-B", "-c", textwrap.dedent(code)],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_configuration_can_be_built_without_torch_or_models(self):
        self.run_isolated("""
            import importlib.abc
            import sys

            class BlockDetectorPackages(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'torch', 'torchvision', 'models'}:
                        raise ImportError('configuration imported detector package: ' + fullname)

            sys.meta_path.insert(0, BlockDetectorPackages())
            from config import BridgeScheduleConfig, GANBridgeConfig, LossConfig, Phase, TrainingConfig
            from configs.loss import LossConfig as DirectLossConfig
            assert LossConfig is DirectLossConfig
            default_12k = TrainingConfig(
                workflow='gan_bridge',
                gan_bridge=GANBridgeConfig(checkpoint='G_A.pth'),
            )
            assert default_12k.total_iters == 12000
            assert default_12k.bridge_schedule.phase_ends(default_12k.total_iters) == (1500, 3500, 7000, 10000, 12000)
            assert default_12k.ema.start_steps == 750
            assert default_12k.gan_bridge.rgb_teacher_update_mode == 'sgd_bridge'
            assert default_12k.gan_bridge.rgb_teacher_lr_mult == 0.5
            assert default_12k.gan_bridge.rgb_teacher_self_ema_alpha == 0.999
            config = TrainingConfig(
                workflow='gan_bridge', total_iters=100,
                bridge_schedule=BridgeScheduleConfig(phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0)),
                gan_bridge=GANBridgeConfig(checkpoint='G_A.pth'),
            )
            assert config.ema.start_steps == 10
            assert config.get_phase(20) is Phase.PHASE2_TRANSITION
            assert not any(name in sys.modules for name in ('torch', 'torchvision', 'models'))
        """)

    def test_legacy_adapter_enum_and_config_enum_are_identical_in_both_import_orders(self):
        for first_import in (
            "import config",
            "import models.fcos_adapter",
        ):
            with self.subTest(first_import=first_import):
                self.run_isolated(first_import + "\n" + textwrap.dedent("""
                    from config import ClassificationInitMode, FCOSModelConfig
                    from models.fcos_adapter import ClassificationInitMode as AdapterMode
                    assert ClassificationInitMode is AdapterMode
                    config = FCOSModelConfig(classification_init_mode=AdapterMode.RANDOM_HEAD)
                    assert config.classification_init_mode is AdapterMode.RANDOM_HEAD
                """))


if __name__ == "__main__":
    unittest.main()
