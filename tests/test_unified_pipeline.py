"""End-to-end integration tests for the unified SRD + E5_v2 + D1 + Clean RGB Oracle + FC Projector pipeline."""

from __future__ import annotations

from collections import Counter
import logging
from pathlib import Path
import tempfile
from unittest import mock

import pytest
import torch
from torch.utils.data import DataLoader

from config import (
    AugConfig,
    BridgeScheduleConfig,
    DataLoaderConfig,
    EMAConfig,
    EvalLoaderConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    LossConfig,
    RandomMonoSRDConfig,
    TrainLoaderConfig,
    TrainingConfig,
)
import example_flir
from models.fcos_models import build_fcos_model
import notebook_support
from test_clean_rgb_oracle_kd import (
    _DummyIRDataset,
    _DummyRGBDataset,
    _IdentityGAN,
    _assert_state_equal,
    _collate_ir,
    _collate_rgb,
    _snapshot_state,
    _tiny_fcos_builder,
    _wrap_raw_counter,
)
from training.bootstrap import build_training


def _make_unified_tiny_config(
    *,
    output_dir: str,
    pretrained_rgb_teacher: str,
    total_iters: int = 50,
    use_projector: bool = True,
) -> TrainingConfig:
    return TrainingConfig(
        model=FCOSModelConfig(
            weights=None,
            pretrained_backbone=False,
            min_sizes=(128,),
            max_size=256,
        ),
        loader=DataLoaderConfig(
            train=TrainLoaderConfig(batch_size=2, num_workers=0, shuffle=False),
            eval=EvalLoaderConfig(batch_size=2, num_workers=0),
        ),
        aug=AugConfig(
            hflip_prob=0.0,
            blur_prob=0.0,
            brightness_prob=0.0,
            contrast_prob=0.0,
            strong_aug=False,
            mic_prob=0.0,
        ),
        loss=LossConfig(
            color_consistency_weight=0.5,
            gan_feature_consistency_weight=0.25,
            color_consistency_use_projector=use_projector,
        ),
        bridge_schedule=BridgeScheduleConfig(
            # Uses default E5_v2 Stage-2-Only SRD ratios; equal 10-step stages for exact count checks.
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
        gan_bridge=GANBridgeConfig(
            checkpoint="dummy_gan.pth",
            pretrained_rgb_teacher=pretrained_rgb_teacher,
            pretrained_rgb_teacher_key="rgb_teacher",
        ),
        randommono_srd=RandomMonoSRDConfig(rpsd_num_bins=16, stats_max_samples=8),
        ema=EMAConfig(alpha=0.99, start_steps=5),
        workflow="gan_bridge",
        teacher_mode="two_teacher",
        intermediate_domain="randommono_srd",
        total_iters=total_iters,
        device="cpu",
        output_dir=output_dir,
    )


def _save_tiny_clean_rgb_checkpoint(cfg: TrainingConfig, ckpt_path: Path) -> dict[str, torch.Tensor]:
    model = build_fcos_model(cfg, detector_builder=_tiny_fcos_builder)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)
    state = _snapshot_state(model)
    torch.save(
        {
            "metadata": {
                "model": {
                    **vars(cfg.model),
                    "classification_init_mode": cfg.model.classification_init_mode.value,
                }
            },
            "student": state,
            "rgb_teacher": state,
            "ir_teacher": None,
        },
        ckpt_path,
    )
    return state


def test_unified_defaults_combine_srd_e5v2_d1_and_clean_rgb_oracle():
    cfg = TrainingConfig()

    # RandomMono-SRD spectral intermediate domain defaults
    assert cfg.intermediate_domain == "randommono_srd"
    assert cfg.randommono_srd.dirichlet_alpha == 1.5
    assert cfg.randommono_srd.denoise_enabled is True
    assert cfg.randommono_srd.rpsd_num_bins == 48
    assert cfg.randommono_srd.dc_blend == 0.55
    assert cfg.randommono_srd.dde_strength == 0.55

    # E5_v2 Stage-2-Only SRD 5-stage curriculum ratios
    assert cfg.bridge_schedule.phase_ratios == (
        (10, 0, 0, 0),
        (5, 3, 2, 0),
        (3, 0, 6, 1),
        (2, 0, 6, 2),
        (2, 0, 4, 4),
    )

    # D1 Stage-5 lock + LR floor + Stage-1-only StrongAug without erasing
    assert cfg.distill.ir_teacher.phase3 == (0.015, 0.35)
    assert cfg.distill.ir_teacher.phase4 == (0.015, 0.35)
    assert cfg.optimizer.min_lr_ratio == 0.25
    assert cfg.aug.strong_aug is True
    assert cfg.aug.strong_aug_erasing is False
    assert cfg.aug.strong_aug_stage1_only is True

    # Frozen Clean RGB Oracle + FC Projector opt-in defaults
    assert cfg.gan_bridge.pretrained_rgb_teacher is None
    assert cfg.gan_bridge.pretrained_rgb_teacher_key == "rgb_teacher"
    assert cfg.loss.color_consistency_use_projector is False

    # CLI & notebook_support forward both SRD and Clean RGB Oracle / FC Projector knobs together
    cli_cfg = example_flir.build_training_config(
        example_flir.parse_args([
            "--data_root", "unused",
            "--workflow", "gan_bridge",
            "--gan-weights", "gan.pth",
            "--intermediate-domain", "randommono_srd",
            "--no-srd-denoise",
            "--srd-rpsd-num-bins", "32",
            "--pretrained-rgb-teacher", "weights/best_rgb_teacher.pth",
            "--fc-use-projector",
        ])
    )
    assert cli_cfg.intermediate_domain == "randommono_srd"
    assert cli_cfg.randommono_srd.denoise_enabled is False
    assert cli_cfg.randommono_srd.rpsd_num_bins == 32
    assert cli_cfg.gan_bridge.pretrained_rgb_teacher == "weights/best_rgb_teacher.pth"
    assert cli_cfg.loss.color_consistency_use_projector is True
    assert cli_cfg.distill.ir_teacher.phase4 == (0.015, 0.35)

    nb_cfg = example_flir.build_training_config(
        notebook_support.make_training_args({
            "data_root": "unused",
            "output_dir": "out",
            "workflow": "gan_bridge",
            "gan_weights": "gan.pth",
            "intermediate_domain": "randommono_srd",
            "srd_denoise": False,
            "srd_rpsd_num_bins": 32,
            "pretrained_rgb_teacher": "weights/best_rgb_teacher.pth",
            "pretrained_rgb_teacher_key": "rgb_teacher",
            "color_consistency_use_projector": True,
        })
    )
    assert nb_cfg.intermediate_domain == "randommono_srd"
    assert nb_cfg.randommono_srd.denoise_enabled is False
    assert nb_cfg.randommono_srd.rpsd_num_bins == 32
    assert nb_cfg.gan_bridge.pretrained_rgb_teacher == "weights/best_rgb_teacher.pth"
    assert nb_cfg.loss.color_consistency_use_projector is True


def test_unified_end_to_end_five_stage_training_and_checkpoint_roundtrip():
    """Run bootstrap -> 5-stage E5_v2 SRD + Clean RGB Oracle + FC Projector + D1 lock -> save/resume."""
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_rgb = Path(tmp) / "best_rgb_teacher.pth"
        cfg = _make_unified_tiny_config(
            output_dir=tmp,
            pretrained_rgb_teacher=str(ckpt_rgb),
            total_iters=50,
            use_projector=True,
        )
        expected_clean_state = _save_tiny_clean_rgb_checkpoint(cfg, ckpt_rgb)

        rgb_loader = DataLoader(_DummyRGBDataset(), batch_size=2, collate_fn=_collate_rgb)
        ir_loader = DataLoader(_DummyIRDataset(), batch_size=2, collate_fn=_collate_ir)
        loaders = {
            "rgb_train": rgb_loader,
            "ir_train": ir_loader,
            "rgb_val": rgb_loader,
            "ir_val": ir_loader,
        }

        def build_unified_trainer():
            with (
                mock.patch("training.bootstrap.build_dataloaders", return_value=loaders),
                mock.patch("training.bootstrap.load_gan_translator", return_value=_IdentityGAN()),
                mock.patch(
                    "models.fcos_models.build_fcos_model",
                    side_effect=lambda c, **kw: build_fcos_model(c, detector_builder=_tiny_fcos_builder),
                ),
            ):
                return build_training(cfg, logger=logging.getLogger(__name__))

        trainer = build_unified_trainer()

        # Verify bootstrap fitted RandomMono-SRD stats from disjoint ir_train, loaded frozen clean_rgb,
        # and created fc_projector without polluting student.state_dict().
        srd = trainer.data_flow.augmentor.randommono_srd
        assert srd.stats is not None
        assert srd.stats.num_bins == 16
        assert srd.stats.num_images == 8
        assert trainer.clean_rgb_teacher is not None
        assert trainer.clean_rgb_teacher.training is False
        assert trainer.fc_projector is not None
        assert not any("projections" in key for key in trainer.student.state_dict())
        _assert_state_equal(expected_clean_state, trainer.clean_rgb_teacher)

        proj_initial = _snapshot_state(trainer.fc_projector)
        slow_calls = _wrap_raw_counter(trainer.rgb_teacher)
        ir_calls = _wrap_raw_counter(trainer.ir_teacher)
        clean_calls = _wrap_raw_counter(trainer.clean_rgb_teacher)

        stage5_ir_real_thresholds: list[tuple[float, float]] = []
        orig_distill = trainer.student.distill_from_outputs

        def spy_distill(student_out, teacher_out, settings):
            if trainer.global_step >= 40:
                stage5_ir_real_thresholds.append((settings.top_ratio, settings.min_hm))
            return orig_distill(student_out, teacher_out, settings)

        logs: list[dict] = []
        route_clean_calls: Counter = Counter()
        route_slow_calls: Counter = Counter()

        with mock.patch.object(trainer.student, "distill_from_outputs", side_effect=spy_distill):
            for _ in range(50):
                s0, i0, c0 = slow_calls[0], ir_calls[0], clean_calls[0]
                item = trainer.train_one_iteration()
                assert torch.isfinite(torch.tensor(item["total_loss"]))
                ds, di, dc = slow_calls[0] - s0, ir_calls[0] - i0, clean_calls[0] - c0
                domain = item["domain"]
                route_clean_calls[domain] += dc
                route_slow_calls[domain] += ds
                if item["bridge_stage"] >= 2 and domain in {"saga", "ir_gan"}:
                    assert dc == 1, f"Expected 1 shared clean_rgb forward on {domain}, got {dc}"
                    assert ds == 0, f"Expected 0 teacher_slow forwards on {domain}, got {ds}"
                    assert "loss_color_consistency" in item
                if domain == "ir_real":
                    assert dc == 0, "Frozen clean_rgb_teacher must NEVER run on unlabeled ir_real"
                    assert ds == 1 and di == 1
                    assert "loss_color_consistency" not in item
                logs.append(item)

        # Verify exact E5_v2 Stage-2-Only SRD counts across all 5 stages
        expected_stage_counts = [
            (10, 0, 0, 0),  # Stage 1: RGB warmup
            (5, 3, 2, 0),   # Stage 2: SRD anti-shock buffer + early GAN
            (3, 0, 6, 1),   # Stage 3: SRD=0, GAN=60%, IR_real=10%
            (2, 0, 6, 2),   # Stage 4: SRD=0, GAN=60%, IR_real=20%
            (2, 0, 4, 4),   # Stage 5: SRD=0, GAN=40%, IR_real=40%
        ]
        for stage in range(5):
            counts = Counter(item["domain"] for item in logs[stage * 10 : (stage + 1) * 10])
            actual = tuple(counts[d] for d in ("rgb", "saga", "ir_gan", "ir_real"))
            assert actual == expected_stage_counts[stage], f"Stage {stage + 1} mismatch: {actual}"

        # Confirm clean_rgb_teacher ran 0 times on rgb & ir_real, and stayed bit-for-bit frozen
        assert route_clean_calls["rgb"] == 0
        assert route_clean_calls["ir_real"] == 0
        assert route_clean_calls["saga"] == 3
        assert route_clean_calls["ir_gan"] == 18
        _assert_state_equal(expected_clean_state, trainer.clean_rgb_teacher)

        # Confirm D1 Stage-5 lock (0.015, 0.35) was active in Stage 5 for ir_teacher / ir_real
        assert (0.015, 0.35) in stage5_ir_real_thresholds
        assert (0.030, 0.25) not in stage5_ir_real_thresholds

        # Confirm FC projector actually learned during training
        max_proj_delta = max(
            (proj_initial[k] - trainer.fc_projector.state_dict()[k]).abs().max().item()
            for k in proj_initial
        )
        assert max_proj_delta > 0.0

        # Save unified checkpoint and verify BOTH ir_spectral_stats AND fc_projector round-trip cleanly
        trainer.save_checkpoint("unified.pth")
        ckpt_path = Path(tmp) / "unified.pth"
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert raw["ir_spectral_stats"] is not None
        assert raw["fc_projector"] is not None
        assert raw["clean_rgb_teacher_source"] == str(ckpt_rgb)

        saved_proj = _snapshot_state(trainer.fc_projector)
        saved_srd = srd.state_dict()

        resumed = build_unified_trainer()
        with torch.no_grad():
            for p in resumed.fc_projector.parameters():
                p.zero_()
        resumed.data_flow.augmentor.randommono_srd.set_target_stats(None)
        resumed.load_checkpoint(str(ckpt_path))

        assert resumed.global_step == 50
        _assert_state_equal(saved_proj, resumed.fc_projector)
        restored_srd_obj = resumed.data_flow.augmentor.randommono_srd
        assert restored_srd_obj.stats is not None
        assert restored_srd_obj.stats.num_bins == 16
        restored_srd = restored_srd_obj.state_dict()
        assert restored_srd["num_images"] == saved_srd["num_images"]
        assert restored_srd["img_mean_mu"] == pytest.approx(saved_srd["img_mean_mu"])
        assert torch.equal(restored_srd["rpsd_log_mean"], saved_srd["rpsd_log_mean"])
        assert torch.equal(restored_srd["rpsd_log_std"], saved_srd["rpsd_log_std"])


def test_cli_and_notebook_seed_flag_and_reproducibility():
    import random
    import numpy as np

    default_args = example_flir.parse_args(["--data_root", "unused"])
    assert default_args.seed is None

    seeded_args = example_flir.parse_args(["--data_root", "unused", "--seed", "42"])
    assert seeded_args.seed == 42

    nb_args = notebook_support.make_training_args({
        "data_root": "unused",
        "output_dir": "out",
        "seed": 42,
    })
    assert nb_args.seed == 42

    example_flir.seed_everything(42)
    sample_a = (random.random(), float(np.random.rand()), torch.rand(4))
    example_flir.seed_everything(42)
    sample_b = (random.random(), float(np.random.rand()), torch.rand(4))
    assert sample_a[0] == sample_b[0]
    assert sample_a[1] == sample_b[1]
    assert torch.equal(sample_a[2], sample_b[2])

