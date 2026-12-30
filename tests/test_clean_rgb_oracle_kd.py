"""Unit and integration tests for D1 locked Phase-4, Frozen Clean RGB Oracle, and FC 1x1 Conv Projector."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FCOS
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from config import (
    AugConfig,
    BridgeScheduleConfig,
    DataLoaderConfig,
    DistillConfig,
    EMAConfig,
    EvalLoaderConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    LossConfig,
    OptimizerConfig,
    Phase,
    TrainLoaderConfig,
    TrainingConfig,
)
from data.augmentations import StudentAugmentor
import example_flir
from loss.detection_criterion import DetectionLossCriterion
from models.detector_adapter import ObjectFeaturePair
from models.fcos_models import (
    FeatureConsistencyProjector,
    build_fc_projector,
    build_fcos_model,
    build_fcos_trio,
    load_frozen_rgb_teacher,
)
import notebook_support
from optimization import build_optimizer
from scheduler import BridgeDomainScheduler
from trainer import CurriculumDomainAdaptationTrainer
from training.data_flow import RouteDataFlow


class _TinyBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU())
        self.layer3 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU())
        self.layer5 = nn.Sequential(nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU())


def _tiny_fcos_builder(**kwargs) -> FCOS:
    body = _TinyBody()
    backbone = BackboneWithFPN(
        body,
        return_layers={"layer3": "0", "layer4": "1", "layer5": "2"},
        in_channels_list=[32, 32, 32],
        out_channels=32,
        extra_blocks=LastLevelP6P7(32, 32),
    )
    return FCOS(
        backbone,
        num_classes=kwargs.get("num_classes", 3),
        min_size=kwargs.get("min_size", (128,)),
        max_size=kwargs.get("max_size", 256),
        center_sampling_radius=kwargs.get("center_sampling_radius", 1.5),
        score_thresh=kwargs.get("score_thresh", 0.05),
        nms_thresh=kwargs.get("nms_thresh", 0.6),
        topk_candidates=kwargs.get("topk_candidates", 100),
        detections_per_img=kwargs.get("detections_per_img", 20),
    )


class _DummyRGBDataset(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, idx: int):
        img = torch.full((3, 128, 128), 0.2 + 0.05 * (idx % 5), dtype=torch.float32)
        target = {
            "boxes": torch.tensor([[16.0, 16.0, 56.0, 56.0], [64.0, 48.0, 112.0, 112.0]]),
            "labels": torch.tensor([0, 1], dtype=torch.int64),
        }
        return img, target, f"FLIR_{idx:05d}_PreviewData"


class _DummyIRDataset(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, idx: int):
        img = torch.full((3, 128, 128), 0.5 + 0.03 * (idx % 5), dtype=torch.float32)
        return img, f"FLIR_{100 + idx:05d}_PreviewData"


def _collate_rgb(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], tuple(b[2] for b in batch)


def _collate_ir(batch):
    return torch.stack([b[0] for b in batch]), tuple(b[1] for b in batch)


class _IdentityGAN:
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        gray = images.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)
        return gray.clamp(0.0, 1.0)


def _make_tiny_config(
    *,
    phase_ratios,
    total_iters: int = 10,
    phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
    color_consistency_weight: float = 0.5,
    gan_feature_consistency_weight: float = 0.25,
    color_consistency_use_projector: bool = False,
    output_dir: str = "./tmp_out",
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
            color_consistency_weight=color_consistency_weight,
            gan_feature_consistency_weight=gan_feature_consistency_weight,
            color_consistency_use_projector=color_consistency_use_projector,
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=phase_ratios,
            phase_fractions=phase_fractions,
        ),
        gan_bridge=GANBridgeConfig(checkpoint="dummy_gan.pth"),
        intermediate_domain="saga",
        ema=EMAConfig(alpha=0.99, start_steps=1),
        workflow="gan_bridge",
        teacher_mode="two_teacher",
        total_iters=total_iters,
        device="cpu",
        output_dir=output_dir,
    )


def _snapshot_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _assert_state_equal(before: dict[str, torch.Tensor], module: nn.Module) -> None:
    after = module.state_dict()
    assert set(before.keys()) == set(after.keys())
    for k in before:
        assert torch.equal(before[k], after[k]), f"Parameter/buffer '{k}' changed unexpectedly!"


# ---------------------------------------------------------------------------
# 1. D1 defaults, config validation, and CLI wiring
# ---------------------------------------------------------------------------

def test_branch_defaults_match_d1_and_clean_rgb_decisions():
    cfg = TrainingConfig()
    assert cfg.distill.ir_teacher.phase3 == (0.015, 0.35)
    assert cfg.distill.ir_teacher.phase4 == (0.015, 0.35)
    assert cfg.optimizer.min_lr_ratio == 0.25
    assert cfg.aug.strong_aug is True
    assert cfg.aug.strong_aug_erasing is False
    assert cfg.aug.strong_aug_stage1_only is True
    assert cfg.gan_bridge.pretrained_rgb_teacher is None
    assert cfg.gan_bridge.pretrained_rgb_teacher_key == "rgb_teacher"
    assert cfg.loss.color_consistency_use_projector is False


def test_cli_and_notebook_support_forward_clean_rgb_oracle_and_projector_flags():
    args = example_flir.parse_args([
        "--data_root", "unused",
        "--workflow", "gan_bridge",
        "--gan-weights", "gan.pth",
        "--pretrained-rgb-teacher", "weights/best_rgb_teacher.pth",
        "--pretrained-rgb-teacher-key", "student",
        "--fc-use-projector",
        "--ir-phase4-top-ratio", "0.02",
        "--ir-phase4-min-hm", "0.30",
    ])
    cfg = example_flir.build_training_config(args)
    assert cfg.gan_bridge.pretrained_rgb_teacher == "weights/best_rgb_teacher.pth"
    assert cfg.gan_bridge.pretrained_rgb_teacher_key == "student"
    assert cfg.loss.color_consistency_use_projector is True
    assert cfg.distill.ir_teacher.phase4 == (0.02, 0.30)

    nb_args = notebook_support.make_training_args({
        "data_root": "unused",
        "output_dir": "out",
        "workflow": "gan_bridge",
        "gan_weights": "gan.pth",
        "pretrained_rgb_teacher": "weights/clean.pth",
        "pretrained_rgb_teacher_key": "rgb_teacher",
        "color_consistency_use_projector": True,
        "ir_phase4_top_ratio": 0.015,
        "ir_phase4_min_hm": 0.35,
    })
    nb_cfg = example_flir.build_training_config(nb_args)
    assert nb_cfg.gan_bridge.pretrained_rgb_teacher == "weights/clean.pth"
    assert nb_cfg.gan_bridge.pretrained_rgb_teacher_key == "rgb_teacher"
    assert nb_cfg.loss.color_consistency_use_projector is True
    assert nb_cfg.distill.ir_teacher.phase4 == (0.015, 0.35)


def test_config_rejects_invalid_pretrained_rgb_teacher_and_projector_settings():
    with pytest.raises(ValueError, match="pretrained_rgb_teacher"):
        GANBridgeConfig(pretrained_rgb_teacher="   ")
    with pytest.raises(ValueError, match="pretrained_rgb_teacher_key"):
        GANBridgeConfig(pretrained_rgb_teacher_key="ir_teacher")
    with pytest.raises(ValueError, match="color_consistency_use_projector"):
        LossConfig(color_consistency_use_projector="yes")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. FeatureConsistencyProjector identity init, gradients, and optimizer
# ---------------------------------------------------------------------------

def test_fc_projector_identity_init_matches_direct_fc_and_receives_gradients():
    torch.manual_seed(0)
    criterion = DetectionLossCriterion()
    proj = build_fc_projector(("p3", "p4", "p5"), channels=16)
    s_feats = tuple(torch.randn(2, 16, s, s, requires_grad=True) for s in (16, 8, 4))
    t_feats = tuple(torch.randn(2, 16, s, s) for s in (16, 8, 4))
    targets = (
        {"boxes": torch.tensor([[8.0, 8.0, 48.0, 48.0], [10.0, 10.0, 110.0, 110.0]])},
        {"boxes": torch.tensor([[16.0, 16.0, 72.0, 72.0]])},
    )
    pair_direct = ObjectFeaturePair(
        student=tuple(f.detach().clone().requires_grad_(True) for f in s_feats),
        teacher=t_feats,
        targets=targets,
        spatial_scales=(1 / 8, 1 / 16, 1 / 32),
        levels=("p3", "p4", "p5"),
    )
    pair_proj = ObjectFeaturePair(
        student=s_feats,
        teacher=t_feats,
        targets=targets,
        spatial_scales=(1 / 8, 1 / 16, 1 / 32),
        levels=("p3", "p4", "p5"),
    )

    res_direct = criterion.color_consistency(pair_direct, level_weights=(1.0, 1.0, 1.0))
    res_proj = criterion.color_consistency(
        pair_proj, level_weights=(1.0, 1.0, 1.0), projector=proj
    )

    assert torch.allclose(
        res_direct.losses["loss_color_consistency"],
        res_proj.losses["loss_color_consistency"],
        atol=1e-6,
    )

    res_proj.losses["loss_color_consistency"].backward()
    assert any(f.grad is not None and f.grad.abs().sum() > 0 for f in s_feats)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in proj.parameters()
    )


def test_build_optimizer_includes_fc_projector_at_base_lr_without_polluting_student():
    cfg = TrainingConfig(
        model=FCOSModelConfig(weights=None, pretrained_backbone=False, min_sizes=(128,), max_size=256),
        optimizer=OptimizerConfig(base_lr=0.004, backbone_lr_mult=0.25),
    )
    student = build_fcos_model(cfg, detector_builder=_tiny_fcos_builder)
    proj = build_fc_projector(("p3", "p4", "p5"), channels=32)

    assert not any("projections" in key for key in student.state_dict())

    opt = build_optimizer(student, cfg, extra_modules=(proj,))
    base_group = next(g for g in opt.param_groups if abs(g["lr"] - 0.004) < 1e-12)
    base_ids = {id(p) for p in base_group["params"]}
    for p in proj.parameters():
        assert id(p) in base_ids


# ---------------------------------------------------------------------------
# 3. load_frozen_rgb_teacher strict reload & metadata validation
# ---------------------------------------------------------------------------

def test_load_frozen_rgb_teacher_strict_reload_and_validation():
    cfg = TrainingConfig(
        model=FCOSModelConfig(weights=None, pretrained_backbone=False, min_sizes=(128,), max_size=256),
        device="cpu",
    )
    source_model = build_fcos_model(cfg, detector_builder=_tiny_fcos_builder)
    with torch.no_grad():
        for p in source_model.parameters():
            p.add_(0.123)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "best_rgb_teacher.pth"
        torch.save(
            {
                "metadata": {
                    "model": {
                        **vars(cfg.model),
                        "classification_init_mode": cfg.model.classification_init_mode.value,
                    }
                },
                "student": source_model.state_dict(),
                "rgb_teacher": source_model.state_dict(),
                "ir_teacher": None,
            },
            ckpt_path,
        )

        loaded = load_frozen_rgb_teacher(
            str(ckpt_path),
            cfg,
            torch.device("cpu"),
            model_key="rgb_teacher",
            detector_builder=_tiny_fcos_builder,
        )
        assert loaded.training is False
        assert all(not p.requires_grad for p in loaded.parameters())
        _assert_state_equal(_snapshot_state(source_model), loaded)

        with pytest.raises(FileNotFoundError):
            load_frozen_rgb_teacher(str(Path(tmp) / "missing.pth"), cfg, torch.device("cpu"))
        with pytest.raises(ValueError, match="ir_teacher"):
            load_frozen_rgb_teacher(
                str(ckpt_path), cfg, torch.device("cpu"),
                model_key="ir_teacher", detector_builder=_tiny_fcos_builder,
            )

        bad_meta_path = Path(tmp) / "bad_meta.pth"
        torch.save(
            {
                "metadata": {"model": {"classification_init_mode": "zero_bias"}},
                "rgb_teacher": source_model.state_dict(),
            },
            bad_meta_path,
        )
        with pytest.raises(ValueError, match="classification_init_mode"):
            load_frozen_rgb_teacher(
                str(bad_meta_path), cfg, torch.device("cpu"),
                model_key="rgb_teacher", detector_builder=_tiny_fcos_builder,
            )


# ---------------------------------------------------------------------------
# 4. 3-Role Routing & 0-Extra-Forward Contract across all 5 bridge domains
# ---------------------------------------------------------------------------

def _wrap_raw_counter(model: nn.Module) -> list[int]:
    calls = [0]
    orig_raw = model.raw

    def counted_raw(*args, **kwargs):
        calls[0] += 1
        return orig_raw(*args, **kwargs)

    model.raw = counted_raw  # type: ignore[method-assign]
    return calls


@pytest.mark.parametrize("fc_enabled", [False, True])
def test_three_role_routing_and_zero_extra_forwards(fc_enabled: bool):
    """Verify exact forward counts and EMA targets across rgb, saga, ir_gan, and ir_real."""
    # Stage 1 (steps 0-1): rgb warmup (ema_start=1 seeds slow teacher at step 1)
    # Stage 2 (steps 2-4): rgb, saga, ir_gan (ratio 1:1:1:0)
    # Stage 3 (steps 5-8): rgb, saga, ir_gan, ir_real (ratio 1:1:1:1)
    # Stage 4 (step 9): ir_real
    cfg = _make_tiny_config(
        phase_ratios=(
            (1, 0, 0, 0),
            (1, 1, 1, 0),
            (1, 1, 1, 1),
            (0, 0, 0, 1),
            (0, 0, 0, 1),
        ),
        total_iters=10,
        phase_fractions=(0.2, 0.5, 0.9, 0.95, 1.0),
        color_consistency_weight=0.5 if fc_enabled else 0.0,
        gan_feature_consistency_weight=0.25 if fc_enabled else 0.0,
        color_consistency_use_projector=fc_enabled,
    )
    student, rgb_slow, ir_fast = build_fcos_trio(cfg, detector_builder=_tiny_fcos_builder)
    clean_rgb = copy.deepcopy(student).eval()
    for p in clean_rgb.parameters():
        p.requires_grad = False
    clean_before = _snapshot_state(clean_rgb)

    fc_proj = build_fc_projector(("p3", "p4", "p5"), channels=32) if fc_enabled else None
    proj_before = _snapshot_state(fc_proj) if fc_proj is not None else None

    opt = build_optimizer(student, cfg, extra_modules=(fc_proj,) if fc_proj is not None else ())
    rgb_loader = DataLoader(_DummyRGBDataset(), batch_size=2, collate_fn=_collate_rgb)
    ir_loader = DataLoader(_DummyIRDataset(), batch_size=2, collate_fn=_collate_ir)
    data_flow = RouteDataFlow(
        rgb_loader, ir_loader, device="cpu",
        augmentor=StudentAugmentor(cfg), gan_translator=_IdentityGAN(),
    )
    trainer = CurriculumDomainAdaptationTrainer(
        student=student,
        rgb_teacher=rgb_slow,
        ir_teacher=ir_fast,
        optimizer=opt,
        config=cfg,
        data_flow=data_flow,
        scheduler=BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters),
        clean_rgb_teacher=clean_rgb,
        fc_projector=fc_proj,
    )

    slow_calls = _wrap_raw_counter(rgb_slow)
    ir_calls = _wrap_raw_counter(ir_fast)
    clean_calls = _wrap_raw_counter(clean_rgb)

    observed_routes = {}
    for _ in range(9):
        s0, i0, c0 = slow_calls[0], ir_calls[0], clean_calls[0]
        ema_slow_before = trainer.ema_updates["rgb"]
        ema_ir_before = trainer.ema_updates["ir"]
        logs = trainer.train_one_iteration()
        ds, di, dc = slow_calls[0] - s0, ir_calls[0] - i0, clean_calls[0] - c0
        d_ema_s = trainer.ema_updates["rgb"] - ema_slow_before
        d_ema_i = trainer.ema_updates["ir"] - ema_ir_before
        key = (logs["bridge_stage"], logs["domain"])
        observed_routes[key] = (ds, di, dc, d_ema_s, d_ema_i, "loss_color_consistency" in logs)

    # Stage 2:
    # - rgb: teacher_slow 1x, clean 0x, ir 0x; EMA -> teacher_slow
    assert observed_routes[(2, "rgb")] == (1, 0, 0, 1, 0, False)
    # - saga: clean_rgb 1x (reused for KD + FC!), teacher_slow 0x, ir 0x; EMA -> teacher_slow
    assert observed_routes[(2, "saga")] == (0, 0, 1, 1, 0, fc_enabled)
    # - ir_gan: ir 1x, clean_rgb 1x (shared Priv KD + FC!), teacher_slow 0x; EMA -> teacher_ir
    assert observed_routes[(2, "ir_gan")] == (0, 1, 1, 0, 1, fc_enabled)

    # Stage 3:
    # - rgb: teacher_slow 1x, clean 0x, ir 0x; EMA -> teacher_slow
    assert observed_routes[(3, "rgb")] == (1, 0, 0, 1, 0, False)
    # - saga: ir 1x, clean_rgb 1x (shared Priv KD + FC!), teacher_slow 0x; EMA -> teacher_ir
    assert observed_routes[(3, "saga")] == (0, 1, 1, 0, 1, fc_enabled)
    # - ir_gan: ir 1x, clean_rgb 1x (shared Priv KD + FC!), teacher_slow 0x; EMA -> teacher_ir
    assert observed_routes[(3, "ir_gan")] == (0, 1, 1, 0, 1, fc_enabled)
    # - ir_real: ir 1x + teacher_slow 1x, clean_rgb 0x (NEVER runs on ir_real!); EMA -> teacher_ir
    assert observed_routes[(3, "ir_real")] == (1, 1, 0, 0, 1, False)

    # Frozen clean RGB teacher must remain bit-for-bit unchanged after training
    _assert_state_equal(clean_before, clean_rgb)
    assert clean_rgb.training is False

    # Projector updates when FC is enabled
    if fc_enabled:
        assert fc_proj is not None and proj_before is not None
        max_proj_delta = max(
            (proj_before[k] - fc_proj.state_dict()[k]).abs().max().item()
            for k in proj_before
        )
        assert max_proj_delta > 0.0, "FC projector weights should update when FC is enabled"


# ---------------------------------------------------------------------------
# 5. Checkpoint save / resume for FC projector
# ---------------------------------------------------------------------------

def test_checkpoint_saves_and_restores_fc_projector_strictly():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _make_tiny_config(
            phase_ratios=(
                (1, 0, 0, 0),
                (0, 1, 0, 0),
                (0, 0, 1, 0),
                (0, 0, 1, 0),
                (0, 0, 0, 1),
            ),
            total_iters=5,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            color_consistency_use_projector=True,
            output_dir=tmp,
        )

        def make_trainer():
            student, rgb_slow, ir_fast = build_fcos_trio(cfg, detector_builder=_tiny_fcos_builder)
            clean_rgb = copy.deepcopy(student).eval()
            for p in clean_rgb.parameters():
                p.requires_grad = False
            proj = build_fc_projector(("p3", "p4", "p5"), channels=32)
            opt = build_optimizer(student, cfg, extra_modules=(proj,))
            rgb_loader = DataLoader(_DummyRGBDataset(), batch_size=2, collate_fn=_collate_rgb)
            ir_loader = DataLoader(_DummyIRDataset(), batch_size=2, collate_fn=_collate_ir)
            return CurriculumDomainAdaptationTrainer(
                student=student,
                rgb_teacher=rgb_slow,
                ir_teacher=ir_fast,
                optimizer=opt,
                config=cfg,
                data_flow=RouteDataFlow(
                    rgb_loader, ir_loader, device="cpu",
                    augmentor=StudentAugmentor(cfg), gan_translator=_IdentityGAN(),
                ),
                scheduler=BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters),
                clean_rgb_teacher=clean_rgb,
                fc_projector=proj,
            )

        trainer1 = make_trainer()
        for _ in range(3):
            trainer1.train_one_iteration()
        trainer1.save_checkpoint("ckpt_proj.pth")
        saved_proj = _snapshot_state(trainer1.fc_projector)

        # Resume into fresh trainer with perturbed projector -> must restore bit-for-bit
        trainer2 = make_trainer()
        with torch.no_grad():
            for p in trainer2.fc_projector.parameters():
                p.zero_()
        trainer2.load_checkpoint(str(Path(tmp) / "ckpt_proj.pth"))
        _assert_state_equal(saved_proj, trainer2.fc_projector)
        assert trainer2.global_step == 3

        # Loading a checkpoint missing fc_projector when fc_projector is enabled must fail loudly
        no_proj_path = Path(tmp) / "ckpt_no_proj.pth"
        raw = torch.load(Path(tmp) / "ckpt_proj.pth", map_location="cpu", weights_only=False)
        raw["fc_projector"] = None
        torch.save(raw, no_proj_path)
        with pytest.raises(ValueError, match="fc_projector"):
            trainer2.load_checkpoint(str(no_proj_path))
