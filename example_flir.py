"""Command-line entrypoint for FLIR RGB baseline and D3T curriculum training."""

import argparse
import logging
import random

import numpy as np
import torch

from config import (
    AugConfig,
    BridgeScheduleConfig,
    CurriculumConfig,
    DataConfig,
    DataLoaderConfig,
    DistillConfig,
    EMAConfig,
    EvalLoaderConfig,
    FCOSModelConfig,
    GANBridgeConfig,
    LossConfig,
    OptimizerConfig,
    Phase,
    PseudoLabelEvalConfig,
    RandomMonoCLAHEBezierConfig,
    RandomMonoSRDConfig,
    TeacherSchedule,
    TrainLoaderConfig,
    TrainingConfig,
)
from data import FLIR_CLASSES, NUM_CLASSES
from models.fcos_adapter import ClassificationInitMode
from training.bootstrap import build_training
from training.observability import configure_training_logging


logger = logging.getLogger(__name__)


def build_training_config(args) -> TrainingConfig:
    """Map every training-relevant CLI argument into one effective config."""

    # Resolve iteration boundaries and weight identifiers before building the
    # effective configuration consumed by bootstrap and checkpoint metadata.
    total_iters = int(args.total_iters)
    if args.workflow == "gan_bridge" and any(
        value is not None for value in (args.phase1_end, args.phase2_end, args.phase3_end)
    ):
        raise ValueError("gan_bridge uses --bridge-phase-fractions, not legacy --phaseN-end flags")
    if args.phase3_end is not None and args.phase3_end > total_iters:
        raise ValueError("phase3_end must not exceed total_iters")
    # Collect phase boundaries and route proportions for the curriculum scheduler.
    curriculum = CurriculumConfig(
        phase1_end=args.phase1_end,
        phase2_end=args.phase2_end,
        phase3_end=args.phase3_end,
        phase2_rgb_sampling_ratio=args.phase2_rgb_ratio,
        phase3_rgb_sampling_ratio=args.phase3_rgb_ratio,
        sampling_mode=args.domain_sampling,
        phase4_rgb_sampling_ratio=args.phase4_rgb_ratio,
    )

    default_ir_schedule = DistillConfig().ir_teacher
    return TrainingConfig(
        # Preserve baseline detector construction, transform, and inference settings.
        model=FCOSModelConfig(
            num_classes=NUM_CLASSES,
            class_names=tuple(FLIR_CLASSES),
            weights=args.weights,
            classification_init_mode=ClassificationInitMode(
                args.classification_init
            ),
            pretrained_backbone=args.pretrained_backbone,
            trainable_backbone_layers=args.trainable_backbone_layers,
            min_sizes=tuple(args.min_sizes),
            max_size=args.max_size,
            center_sampling_radius=args.center_sampling_radius,
            score_thresh=args.score_thresh,
            nms_thresh=args.nms_thresh,
            topk_candidates=args.topk_candidates,
            detections_per_img=args.detections_per_img,
        ),
        # Teacher-specific KD selection schedules and shared distillation settings.
        distill=DistillConfig(
            ir_teacher=TeacherSchedule(
                phase1=default_ir_schedule.phase1,
                phase2=default_ir_schedule.phase2,
                phase3=default_ir_schedule.phase3,
                phase4=(args.ir_phase4_top_ratio, args.ir_phase4_min_hm),
            ),
            hm_alpha=args.hm_alpha,
            hm_beta=args.hm_beta,
            un_regular_alpha=args.un_regular_alpha,
            class_balance_min_share=args.kd_class_balance_share,
            class_min_hm_scales=tuple(args.kd_class_min_hm_scales),
        ),
        curriculum=curriculum,
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=args.bridge_ratios,
            phase_fractions=tuple(args.bridge_phase_fractions),
        ),
        gan_bridge=GANBridgeConfig(
            checkpoint=args.gan_weights,
            pretrained_rgb_teacher=args.pretrained_rgb_teacher,
            pretrained_rgb_teacher_key=args.pretrained_rgb_teacher_key,
            source_sup_weight=args.bridge_source_sup_weight,
            saga_student_alphas=tuple(args.bridge_saga_student_alphas),
            saga_teacher_alphas=tuple(args.bridge_saga_teacher_alphas),
            saga_teachers=tuple(args.bridge_saga_teachers),
            ir_real_rgb_teacher_weights=tuple(args.bridge_ir_real_rgb_weights),
            inter_privileged_rgb_weights=tuple(args.bridge_inter_privileged_rgb_weights),
            ir_gan_privileged_rgb_weights=tuple(args.bridge_ir_gan_privileged_rgb_weights),
        ),
        optimizer=OptimizerConfig(
            base_lr=args.lr,
            warmup_iters=args.warmup_iters,
            warmup_factor=args.warmup_factor,
            cosine_decay_start_fraction=args.lr_decay_start_fraction,
            min_lr_ratio=args.min_lr_ratio,
            backbone_lr_mult=args.backbone_lr_mult,
        ),
        ema=EMAConfig(alpha=args.ema_alpha, start_steps=args.ema_start),
        loss=LossConfig(
            sup_box_loss_type=args.sup_box_loss_type,
            color_consistency_weight=args.color_consistency_weight,
            gan_feature_consistency_weight=args.gan_feature_consistency_weight,
            feature_consistency_stage5_scale=args.feature_consistency_stage5_scale,
            color_consistency_levels=tuple(args.color_consistency_levels),
            color_consistency_level_weights=tuple(args.color_consistency_level_weights),
            color_consistency_assignment=args.color_consistency_assignment,
            color_consistency_canonical_scale=args.color_consistency_canonical_scale,
            color_consistency_grid_size=args.color_consistency_grid_size,
            color_consistency_metric=args.color_consistency_metric,
            color_consistency_use_projector=args.color_consistency_use_projector,
        ),
        randommono_clahe_bezier=RandomMonoCLAHEBezierConfig(
            clahe_clip_limit=args.clahe_clip_limit,
            clahe_tile_grid_size=args.clahe_tile_grid_size,
            clahe_strength=args.clahe_strength,
            bezier_prob=args.bezier_prob,
            bezier_invert_prob=args.bezier_invert_prob,
        ),
        randommono_srd=RandomMonoSRDConfig(
            dirichlet_alpha=args.srd_dirichlet_alpha,
            denoise_enabled=args.srd_denoise,
            denoise_hh1_scale=args.srd_denoise_hh1_scale,
            denoise_edge1_scale=args.srd_denoise_edge1_scale,
            denoise_hh2_scale=args.srd_denoise_hh2_scale,
            rpsd_num_bins=args.srd_rpsd_num_bins,
            rpsd_gamma=args.srd_rpsd_gamma,
            rpsd_jitter_scale=args.srd_rpsd_jitter_scale,
            rpsd_g_min=args.srd_rpsd_g_min,
            rpsd_g_max=args.srd_rpsd_g_max,
            dc_blend=args.srd_dc_blend,
            dc_gamma_min=args.srd_dc_gamma_min,
            dc_gamma_max=args.srd_dc_gamma_max,
            dde_strength=args.srd_dde_strength,
            dde_gate_k=args.srd_dde_gate_k,
            dde_saturation=args.srd_dde_saturation,
            stats_max_samples=args.srd_stats_max_samples,
            stats_seed=args.srd_stats_seed,
        ),
        aug=AugConfig(
            hflip_prob=args.hflip_prob,
            blur_prob=args.blur_prob,
            brightness_prob=args.brightness_prob,
            contrast_prob=args.contrast_prob,
            strong_aug=args.strong_aug,
            strong_aug_erasing=args.strong_aug_erasing,
            strong_aug_stage1_only=args.strong_aug_stage1_only,
            mic_prob=args.mic_prob,
            mic_patch_size=args.mic_patch_size,
            mic_mask_ratio=args.mic_mask_ratio,
        ),
        # Dataset location and loader settings used by bootstrap's factories.
        data=DataConfig(
            root=args.data_root,
            rgb_rfs_threshold=args.rgb_rfs_threshold,
        ),
        loader=DataLoaderConfig(
            train=TrainLoaderConfig(
                batch_size=args.batch_size,
                num_workers=args.workers,
            ),
            eval=EvalLoaderConfig(
                batch_size=args.eval_batch_size,
                num_workers=args.workers,
            ),
        ),
        # Run lifecycle, output, workflow, and monitoring cadence settings.
        total_iters=total_iters,
        grad_accum_steps=args.grad_accum_steps,
        output_dir=args.output_dir,
        device=args.device,
        workflow=args.workflow,
        teacher_mode=args.teacher_mode,
        intermediate_domain=args.intermediate_domain,
        log_interval=args.log_interval,
        eval_period=args.eval_every,
        pseudo_label_eval=PseudoLabelEvalConfig(
            enabled=args.eval_pseudo_labels,
            interval=args.pseudo_label_eval_interval,
            iou_threshold=args.pseudo_label_iou_threshold,
            sample_size=args.pseudo_label_eval_samples,
            subset_seed=args.pseudo_label_eval_seed,
        ),
    )


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(args) -> None:
    # Configure the experiment's existing log destinations before constructing
    # the dependencies that emit setup and progress messages.
    config = build_training_config(args)
    log_path = configure_training_logging(config.output_dir)
    logger.info("Training log -> %s", log_path)
    seed = getattr(args, "seed", None)
    if seed is not None:
        seed_everything(int(seed))
        logger.info("Random seed fixed -> %d", int(seed))
    device = torch.device(config.device)
    logger.info(
        "FLIR D3T: workflow=%s teacher_mode=%s mode=%s weights=%s device=%s total_iters=%d "
        "batch=%dx%d lr=%g min_lr_ratio=%g backbone_lr_mult=%g trainable_layers=%d "
        "strong_aug=%s(erasing=%s,stage1_only=%s) ir_p4=%s fc=(inter=%g,gan=%g,proj=%s) clean_rgb_teacher=%s",
        config.workflow,
        config.teacher_mode,
        config.model.classification_init_mode.value,
        config.model.weights or "none",
        device,
        config.total_iters,
        config.loader.train.batch_size,
        config.grad_accum_steps,
        config.optimizer.base_lr,
        config.optimizer.min_lr_ratio,
        config.optimizer.backbone_lr_mult,
        config.model.trainable_backbone_layers,
        config.aug.strong_aug,
        config.aug.strong_aug_erasing,
        config.aug.strong_aug_stage1_only,
        config.distill.ir_teacher.phase4,
        config.loss.color_consistency_weight,
        config.loss.gan_feature_consistency_weight,
        config.loss.color_consistency_use_projector,
        config.gan_bridge.pretrained_rgb_teacher or "none",
    )
    domain_cfg = (
        config.soft_saga
        if config.intermediate_domain == "saga"
        else (
            config.randommono_srd
            if config.intermediate_domain == "randommono_srd"
            else config.randommono_clahe_bezier
        )
    )
    logger.info(
        "Intermediate domain: %s (%s)",
        config.intermediate_domain,
        domain_cfg,
    )
    if (
        config.workflow in {"curriculum", "gan_bridge"}
        and config.intermediate_domain == "randommono_clahe_bezier"
        and config.randommono_clahe_bezier.clahe_clip_limit > 0.0
        and config.randommono_clahe_bezier.clahe_strength > 0.0
    ):
        from randommono_clahe_bezier import require_clahe
        require_clahe()

    # Bootstrap wires dependencies; this entrypoint retains the sequence of
    # resume/initial evaluation, training, interruption handling, and final save.
    trainer = build_training(config, logger=logger)
    evaluator = trainer.evaluator

    # Resume saved progress or evaluate the initial model using the original
    # mutually exclusive paths and initial phase label.
    if args.resume:
        trainer.load_checkpoint(args.resume)
    else:
        logger.info("Running initial IR evaluation")
        trainer.evaluate(
            current_phase=Phase.PHASE1_RGB_WARMUP,
            trigger_reason="initial",
        )

    # An interrupted iteration can leave partial runtime state. Resume the last
    # completed checkpoint instead of publishing that state as a final model.
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted; resume from the last completed checkpoint")
    else:
        trainer.save_checkpoint("final_model.pth")
    finally:
        evaluator.print_history()


def _bridge_ratios(value):
    try:
        ratios = tuple(tuple(float(weight) for weight in row.split(":")) for row in value.split(","))
        BridgeScheduleConfig(phase_ratios=ratios)
        return ratios
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def parse_args(argv=None):
    defaults = TrainingConfig()
    # Declare launch options here; build_training_config translates them into
    # one effective configuration before any training dependency is assembled.
    parser = argparse.ArgumentParser(
        description="Curriculum D3T training for aligned FLIR RGB/IR data"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--intermediate-domain",
        choices=("randommono_srd", "randommono_clahe_bezier", "saga"),
        default=defaults.intermediate_domain,
    )
    parser.add_argument(
        "--clahe-clip-limit",
        type=float,
        default=defaults.randommono_clahe_bezier.clahe_clip_limit,
    )
    parser.add_argument(
        "--clahe-tile-grid-size",
        type=int,
        default=defaults.randommono_clahe_bezier.clahe_tile_grid_size,
    )
    parser.add_argument(
        "--clahe-strength",
        type=float,
        default=defaults.randommono_clahe_bezier.clahe_strength,
    )
    parser.add_argument(
        "--bezier-prob",
        type=float,
        default=defaults.randommono_clahe_bezier.bezier_prob,
    )
    parser.add_argument(
        "--bezier-invert-prob",
        type=float,
        default=defaults.randommono_clahe_bezier.bezier_invert_prob,
    )
    parser.add_argument(
        "--srd-dirichlet-alpha",
        type=float,
        default=defaults.randommono_srd.dirichlet_alpha,
    )
    parser.add_argument(
        "--srd-denoise",
        dest="srd_denoise",
        action="store_true",
        help="Enable MAD adaptive wavelet denoising inside RandomMono-SRD",
    )
    parser.add_argument(
        "--no-srd-denoise",
        dest="srd_denoise",
        action="store_false",
        help="Disable MAD adaptive wavelet denoising inside RandomMono-SRD (ablation)",
    )
    parser.set_defaults(srd_denoise=defaults.randommono_srd.denoise_enabled)
    parser.add_argument(
        "--srd-denoise-hh1-scale",
        type=float,
        default=defaults.randommono_srd.denoise_hh1_scale,
    )
    parser.add_argument(
        "--srd-denoise-edge1-scale",
        type=float,
        default=defaults.randommono_srd.denoise_edge1_scale,
    )
    parser.add_argument(
        "--srd-denoise-hh2-scale",
        type=float,
        default=defaults.randommono_srd.denoise_hh2_scale,
    )
    parser.add_argument(
        "--srd-rpsd-num-bins",
        type=int,
        default=defaults.randommono_srd.rpsd_num_bins,
    )
    parser.add_argument(
        "--srd-rpsd-gamma",
        type=float,
        default=defaults.randommono_srd.rpsd_gamma,
    )
    parser.add_argument(
        "--srd-rpsd-jitter-scale",
        type=float,
        default=defaults.randommono_srd.rpsd_jitter_scale,
    )
    parser.add_argument(
        "--srd-rpsd-g-min",
        type=float,
        default=defaults.randommono_srd.rpsd_g_min,
    )
    parser.add_argument(
        "--srd-rpsd-g-max",
        type=float,
        default=defaults.randommono_srd.rpsd_g_max,
    )
    parser.add_argument(
        "--srd-dc-blend",
        type=float,
        default=defaults.randommono_srd.dc_blend,
    )
    parser.add_argument(
        "--srd-dc-gamma-min",
        type=float,
        default=defaults.randommono_srd.dc_gamma_min,
    )
    parser.add_argument(
        "--srd-dc-gamma-max",
        type=float,
        default=defaults.randommono_srd.dc_gamma_max,
    )
    parser.add_argument(
        "--srd-dde-strength",
        type=float,
        default=defaults.randommono_srd.dde_strength,
    )
    parser.add_argument(
        "--srd-dde-gate-k",
        type=float,
        default=defaults.randommono_srd.dde_gate_k,
    )
    parser.add_argument(
        "--srd-dde-saturation",
        type=float,
        default=defaults.randommono_srd.dde_saturation,
    )
    parser.add_argument(
        "--srd-stats-max-samples",
        type=int,
        default=defaults.randommono_srd.stats_max_samples,
    )
    parser.add_argument(
        "--srd-stats-seed",
        type=int,
        default=defaults.randommono_srd.stats_seed,
    )
    parser.add_argument("--output_dir", default=defaults.output_dir)
    parser.add_argument("--total_iters", type=int, default=defaults.total_iters)
    parser.add_argument(
        "--phase1-end", "--phase1_end", dest="phase1_end", type=int, default=None
    )
    parser.add_argument(
        "--phase2-end", "--phase2_end", dest="phase2_end", type=int, default=None
    )
    parser.add_argument(
        "--phase3-end", "--phase3_end", dest="phase3_end", type=int, default=None
    )
    parser.add_argument("--batch_size", type=int, default=defaults.loader.train.batch_size)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=defaults.grad_accum_steps,
        help="Micro-batches accumulated per optimizer/EMA step (effective batch = batch_size * grad_accum_steps)",
    )
    parser.add_argument("--eval_batch_size", type=int, default=defaults.loader.eval.batch_size)
    parser.add_argument("--workers", type=int, default=defaults.loader.train.num_workers)
    parser.add_argument(
        "--lr",
        type=float,
        default=OptimizerConfig.base_lr,
        help="Actual LR; defaults to D3T's 0.016 scaled from batch 16",
    )
    parser.add_argument("--warmup-iters", type=int, default=OptimizerConfig.warmup_iters)
    parser.add_argument("--warmup-factor", type=float, default=defaults.optimizer.warmup_factor)
    parser.add_argument(
        "--lr-decay-start-fraction",
        type=float,
        default=defaults.optimizer.cosine_decay_start_fraction,
        help="Run fraction at which cosine LR decay starts (flat plateau before this point)",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=defaults.optimizer.min_lr_ratio,
        help="Final cosine LR floor as a fraction of base_lr",
    )
    parser.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=defaults.optimizer.backbone_lr_mult,
        help="LR multiplier applied to backbone.body parameters (1.0 disables differential LR)",
    )
    parser.add_argument(
        "--min-sizes",
        type=int,
        nargs="+",
        default=defaults.model.min_sizes,
        help="Training short-edge choices; evaluation uses the final value",
    )
    parser.add_argument("--max_size", type=int, default=defaults.model.max_size)
    parser.add_argument("--center_sampling_radius", type=float, default=defaults.model.center_sampling_radius)
    parser.add_argument("--score_thresh", type=float, default=defaults.model.score_thresh)
    parser.add_argument("--nms_thresh", type=float, default=defaults.model.nms_thresh)
    parser.add_argument("--topk_candidates", type=int, default=defaults.model.topk_candidates)
    parser.add_argument("--detections_per_img", type=int, default=defaults.model.detections_per_img)
    parser.add_argument("--trainable_backbone_layers", type=int, default=defaults.model.trainable_backbone_layers)
    parser.add_argument(
        "--weights",
        choices=("DEFAULT", "none"),
        default=defaults.model.weights,
        help="Torchvision FCOS COCO weights or none",
    )
    parser.add_argument(
        "--pretrained-backbone",
        dest="pretrained_backbone",
        action="store_true",
    )
    parser.add_argument(
        "--no-pretrained-backbone",
        dest="pretrained_backbone",
        action="store_false",
    )
    parser.set_defaults(pretrained_backbone=None)
    parser.add_argument(
        "--classification-init",
        dest="classification_init",
        choices=[mode.value for mode in ClassificationInitMode],
        default=defaults.model.classification_init_mode.value,
    )
    parser.add_argument(
        "--workflow",
        choices=("curriculum", "rgb_baseline", "gan_bridge"),
        default=defaults.workflow,
    )
    parser.add_argument(
        "--teacher-mode",
        choices=("rgb", "ir", "two_teacher"),
        default=defaults.teacher_mode,
        help="Enable one teacher for staged smoke/ablation or both for curriculum",
    )
    parser.add_argument("--phase2-rgb-ratio", type=float, default=defaults.curriculum.phase2_rgb_sampling_ratio)
    parser.add_argument("--phase3-rgb-ratio", type=float, default=defaults.curriculum.phase3_rgb_sampling_ratio)
    parser.add_argument(
        "--domain-sampling", choices=("grouped", "interleaved"), default=defaults.curriculum.sampling_mode,
        help="Group existing curriculum routes in short cycles or spread them per iteration",
    )
    parser.add_argument("--gan-weights", default=defaults.gan_bridge.checkpoint, help="Pretrained RGB(3)->IR(1) CycleGAN G_A checkpoint")
    parser.add_argument(
        "--pretrained-rgb-teacher",
        default=defaults.gan_bridge.pretrained_rgb_teacher,
        help="Optional frozen pretrained RGB teacher checkpoint used for privileged RGB KD and feature consistency on saga/ir_gan",
    )
    parser.add_argument(
        "--pretrained-rgb-teacher-key",
        choices=("rgb_teacher", "student"),
        default=defaults.gan_bridge.pretrained_rgb_teacher_key,
        help="Checkpoint state_dict key to load for --pretrained-rgb-teacher ('rgb_teacher' or 'student')",
    )
    parser.add_argument("--bridge-ratios", type=_bridge_ratios, default=defaults.bridge_schedule.phase_ratios)
    parser.add_argument("--bridge-phase-fractions", type=float, nargs=5, default=defaults.bridge_schedule.phase_fractions)
    parser.add_argument("--bridge-source-sup-weight", type=float, default=defaults.gan_bridge.source_sup_weight)
    parser.add_argument("--bridge-saga-student-alphas", type=float, nargs=5, default=defaults.gan_bridge.saga_student_alphas)
    parser.add_argument("--bridge-saga-teacher-alphas", type=float, nargs=5, default=defaults.gan_bridge.saga_teacher_alphas)
    parser.add_argument("--bridge-saga-teachers", choices=("none", "rgb", "ir"), nargs=5,
                        default=defaults.gan_bridge.saga_teachers)
    parser.add_argument(
        "--bridge-ir-real-rgb-weights", type=float, nargs=5,
        default=defaults.gan_bridge.ir_real_rgb_teacher_weights,
        help="RGB teacher KD weight share on unlabeled ir_real per stage (0 disables; IR gets 1-w)",
    )
    parser.add_argument(
        "--bridge-inter-privileged-rgb-weights", type=float, nargs=5,
        default=defaults.gan_bridge.inter_privileged_rgb_weights,
        help="Privileged RGB teacher KD convex share on intermediate views per stage (0 disables; IR gets 1-w)",
    )
    parser.add_argument(
        "--bridge-ir-gan-privileged-rgb-weights", type=float, nargs=5,
        default=defaults.gan_bridge.ir_gan_privileged_rgb_weights,
        help="Privileged RGB teacher KD convex share on ir_gan views per stage (0 disables; IR gets 1-w)",
    )
    parser.add_argument(
        "--phase4-rgb-ratio", type=float, default=defaults.curriculum.phase4_rgb_sampling_ratio,
        help="Fraction of phase-4 steps using supervised RGB; use 0 for IR-only",
    )
    parser.add_argument(
        "--ir-phase4-top-ratio",
        type=float,
        default=defaults.distill.ir_teacher.phase4[0],
        help="Top-K selection ratio for IR teacher in Stage 5 / Phase 4 (default 0.015 locks Phase 4 to Phase 3)",
    )
    parser.add_argument(
        "--ir-phase4-min-hm",
        type=float,
        default=defaults.distill.ir_teacher.phase4[1],
        help="Minimum Harmony Measure threshold for IR teacher in Stage 5 / Phase 4 (default 0.35 locks Phase 4 to Phase 3)",
    )
    parser.add_argument("--hm-alpha", type=float, default=defaults.distill.hm_alpha)
    parser.add_argument(
        "--sup-box-loss-type", choices=("iou", "giou"),
        default=defaults.loss.sup_box_loss_type,
        help="Box regression loss for supervised GT steps ('giou' or 'iou')",
    )
    parser.add_argument(
        "--kd-class-balance-share", type=float,
        default=defaults.distill.class_balance_min_share,
        help="Minimum per-class top-K share reserved in KD selection (0 disables)",
    )
    parser.add_argument(
        "--kd-class-min-hm-scales", type=float, nargs="+",
        default=defaults.distill.class_min_hm_scales,
        help="Per-class multipliers on min_hm for (person, car, bicycle) KD selection",
    )
    parser.add_argument(
        "--rgb-rfs-threshold", type=float,
        default=defaults.data.rgb_rfs_threshold,
        help="LVIS Repeat Factor Sampling threshold for labeled RGB source loader (0 disables)",
    )
    parser.add_argument(
        "--color-consistency-weight", type=float, default=defaults.loss.color_consistency_weight,
        help="Object feature consistency weight on intermediate views; 0 disables it",
    )
    parser.add_argument(
        "--gan-feature-consistency-weight", type=float, default=defaults.loss.gan_feature_consistency_weight,
        help="Object feature consistency weight on ir_gan views toward RGB teacher; 0 disables it",
    )
    parser.add_argument(
        "--feature-consistency-stage5-scale", type=float,
        default=defaults.loss.feature_consistency_stage5_scale,
        help="Scale factor for Stage 5 feature consistency weights (0 disables it, 0.5 halves it)",
    )
    parser.add_argument(
        "--color-consistency-levels", choices=("p3", "p4", "p5"), nargs="+",
        default=defaults.loss.color_consistency_levels,
    )
    parser.add_argument(
        "--color-consistency-level-weights", type=float, nargs="+",
        default=defaults.loss.color_consistency_level_weights,
    )
    parser.add_argument(
        "--color-consistency-assignment", choices=("fpn_canonical", "all"),
        default=defaults.loss.color_consistency_assignment,
        help="Assign each GT box to its canonical FPN level ('fpn_canonical') or to all levels ('all')",
    )
    parser.add_argument(
        "--color-consistency-canonical-scale", type=float,
        default=defaults.loss.color_consistency_canonical_scale,
        help="Canonical box scale sqrt(w*h) mapped to P4 in fpn_canonical mode (P3<s, P4:[s,2s), P5>=2s)",
    )
    parser.add_argument(
        "--color-consistency-grid-size", type=int,
        default=defaults.loss.color_consistency_grid_size,
        help="ROIAlign spatial grid size G for feature consistency (1=global vector, 3=3x3 spatial grid)",
    )
    parser.add_argument(
        "--color-consistency-metric", choices=("cosine", "l1"),
        default=defaults.loss.color_consistency_metric,
        help="Distance metric on L2-normalized ROI features ('cosine' or 'l1')",
    )
    parser.add_argument(
        "--fc-use-projector",
        dest="color_consistency_use_projector",
        action="store_true",
        help="Enable identity-initialized per-level 1x1 Conv projector on student ROIs for feature consistency (discarded at inference)",
    )
    parser.add_argument(
        "--no-fc-use-projector",
        dest="color_consistency_use_projector",
        action="store_false",
        help="Disable feature consistency 1x1 Conv projector and align student/teacher ROIs directly",
    )
    parser.set_defaults(color_consistency_use_projector=defaults.loss.color_consistency_use_projector)
    parser.add_argument("--hm-beta", type=float, default=defaults.distill.hm_beta)
    parser.add_argument("--un-regular-alpha", type=float, default=defaults.distill.un_regular_alpha)
    parser.add_argument("--ema-alpha", type=float, default=defaults.ema.alpha)
    parser.add_argument(
        "--ema-start",
        type=int,
        default=EMAConfig.start_steps,
        help="EMA initialization step; defaults to the start of phase 2",
    )
    parser.add_argument("--hflip-prob", type=float, default=defaults.aug.hflip_prob)
    parser.add_argument("--blur-prob", type=float, default=defaults.aug.blur_prob)
    parser.add_argument("--brightness-prob", type=float, default=defaults.aug.brightness_prob)
    parser.add_argument("--contrast-prob", type=float, default=defaults.aug.contrast_prob)
    parser.add_argument(
        "--strong-aug",
        dest="strong_aug",
        action="store_true",
        help="Use D3T-style strong augmentation (ColorJitter + RandomGrayscale + Blur + 3x RandomErasing)",
    )
    parser.add_argument(
        "--no-strong-aug",
        dest="strong_aug",
        action="store_false",
        help="Disable D3T-style strong augmentation and use basic photometric augmentation",
    )
    parser.set_defaults(strong_aug=defaults.aug.strong_aug)
    parser.add_argument(
        "--strong-aug-erasing",
        dest="strong_aug_erasing",
        action="store_true",
        help="Enable 3-stage RandomErasing inside --strong-aug (skipped on ir_real when MIC is active)",
    )
    parser.add_argument(
        "--no-strong-aug-erasing",
        dest="strong_aug_erasing",
        action="store_false",
        help="Keep only strong ColorJitter + RandomGrayscale + Blur when --strong-aug is enabled",
    )
    parser.set_defaults(strong_aug_erasing=defaults.aug.strong_aug_erasing)
    parser.add_argument(
        "--strong-aug-stage1-only",
        dest="strong_aug_stage1_only",
        action="store_true",
        help="Restrict --strong-aug to Stage 1 (RGB warmup) and revert to mild photometric aug in Stages 2-5",
    )
    parser.add_argument(
        "--no-strong-aug-stage1-only",
        "--strong-aug-all-stages",
        dest="strong_aug_stage1_only",
        action="store_false",
        help="Apply --strong-aug across all stages instead of Stage 1 only",
    )
    parser.set_defaults(strong_aug_stage1_only=defaults.aug.strong_aug_stage1_only)
    parser.add_argument(
        "--mic-prob", type=float, default=defaults.aug.mic_prob,
        help="Probability of applying Small-Patch MIC to each unlabeled ir_real student image",
    )
    parser.add_argument(
        "--mic-patch-size", type=int, default=defaults.aug.mic_patch_size,
        help="Square patch size in pixels for Small-Patch MIC on ir_real",
    )
    parser.add_argument(
        "--mic-mask-ratio", type=float, default=defaults.aug.mic_mask_ratio,
        help="Fraction of patches masked per image during Small-Patch MIC",
    )
    parser.add_argument("--eval_every", type=int, default=defaults.eval_period)
    # Audit labels are independent of supervised targets and student validation.
    parser.add_argument("--eval-pseudo-labels", action="store_true", default=defaults.pseudo_label_eval.enabled,
                        help="Compare selected KD rows with IR GT; never train on IR GT")
    parser.add_argument("--pseudo-label-eval-interval", type=int, default=defaults.pseudo_label_eval.interval,
                        help="Global iteration interval after EMA teachers are initialized")
    parser.add_argument("--pseudo-label-iou-threshold", type=float, default=defaults.pseudo_label_eval.iou_threshold)
    parser.add_argument("--pseudo-label-eval-samples", type=int, default=defaults.pseudo_label_eval.sample_size,
                        help="Maximum labeled IR validation images in each periodic teacher audit")
    parser.add_argument("--pseudo-label-eval-seed", type=int, default=defaults.pseudo_label_eval.subset_seed,
                        help="Local seed for reproducible fixed IR validation image selection")
    parser.add_argument("--log_interval", type=int, default=defaults.log_interval)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional global random seed for Python, NumPy, and PyTorch (e.g. 42 to match Kaggle runs)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
