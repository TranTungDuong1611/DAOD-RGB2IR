"""Assemble training dependencies while the entrypoint owns the run lifecycle."""

import logging

import torch
from torch.utils.data import Subset

from config import TrainingConfig
from data import FLIR_CLASSES, NUM_CLASSES, build_dataloaders
from data.augmentations import StudentAugmentor
from data.datasets import FLIRIRDataset
from data.dataloaders import build_loader, ir_collate
from data.ir_annotations import IRAnnotationReader
from evaluator import DetectionEvaluator, TrainingEvaluator, PseudoLabelEvaluator, select_fixed_ir_subset
from models.fcos_models import (
    build_fc_projector,
    build_fcos_trio,
    load_frozen_rgb_teacher,
)
from optimization import build_lr_scheduler, build_optimizer
from randommono_srd import (
    fit_target_ir_spectral_stats_from_paths,
    fit_target_ir_spectral_stats_from_tensors,
)
from scheduler import BridgeDomainScheduler, CurriculumScheduler
from training.data_flow import RouteDataFlow
from trainer import CurriculumDomainAdaptationTrainer
from training.gan_bridge import load_gan_translator


def move_model_trio_to_device(student, rgb_teacher, ir_teacher, device):
    """Move the student and whichever teachers are enabled to one device."""

    student = student.to(device)
    if rgb_teacher is not None:
        rgb_teacher = rgb_teacher.to(device)
    if ir_teacher is not None:
        ir_teacher = ir_teacher.to(device)
    return student, rgb_teacher, ir_teacher


def build_pseudo_label_evaluator(config, *, logger):
    """Resolve audit policy once and assemble dedicated, deterministic IR loaders."""
    audit = config.pseudo_label_eval
    if not audit.enabled or config.workflow == "rgb_baseline":
        return None
    dataset = FLIRIRDataset(config.data.root, split="validation")
    reader = IRAnnotationReader(config.data.root)
    indices = select_fixed_ir_subset(
        dataset.ir_paths, reader, sample_size=audit.sample_size, seed=audit.subset_seed,
    )
    # Each loader owns a generator so iterator/worker seeding never consumes
    # the global RNG used by training. Retain the final incomplete batch.
    def loader(data):
        return build_loader(
            data, config.loader.eval, collate_fn=ir_collate, device=config.device,
            shuffle=False, drop_last=False,
            generator=torch.Generator().manual_seed(audit.subset_seed),
        )
    logger.info("Pseudo-label IR validation: fixed_images=%d full_images=%d batch_size=%d seed=%d",
                len(indices), len(dataset), config.loader.eval.batch_size, audit.subset_seed)
    return PseudoLabelEvaluator(
        fixed_loader=loader(Subset(dataset, indices)), full_loader=loader(dataset),
        reader=reader, device=torch.device(config.device),
        fixed_sample_ids=tuple(dataset.ir_paths[i].stem for i in indices),
    )


def build_training(
    config: TrainingConfig, *, logger: logging.Logger
) -> CurriculumDomainAdaptationTrainer:
    """Prepare models, data, optimizers and evaluators before handing off to training."""
    # Data assembly: create all source/target training and validation loaders
    # from the effective config, then expose their sizes in the existing log.
    device = torch.device(config.device)
    gan_translator = None
    if config.workflow == "gan_bridge":
        gan_translator = load_gan_translator(config.gan_bridge.checkpoint, device)
        logger.info(
            "GAN bridge: domains=rgb:saga:ir_gan:ir_real ratios=%s fractions=%s generator=%s",
            config.bridge_schedule.phase_ratios, config.bridge_schedule.phase_fractions,
            config.gan_bridge.checkpoint,
        )
    loaders = build_dataloaders(config)
    rgb_train_loader = loaders["rgb_train"]
    ir_train_loader = loaders["ir_train"]
    rgb_val_loader = loaders["rgb_val"]
    ir_val_loader = loaders["ir_val"]
    logger.info(
        "RGB train=%d, IR train=%d, RGB val=%d, IR val=%d",
        len(rgb_train_loader.dataset),
        len(ir_train_loader.dataset),
        len(rgb_val_loader.dataset),
        len(ir_val_loader.dataset),
    )

    # The factory freezes teachers; bootstrap places every model before binding
    # optimization state. The trainer receives these dependencies ready to run.
    student, rgb_teacher, ir_teacher = move_model_trio_to_device(
        *build_fcos_trio(config),
        device,
    )
    clean_rgb_teacher = None
    if config.gan_bridge.pretrained_rgb_teacher:
        if config.workflow != "gan_bridge":
            raise ValueError(
                "--pretrained-rgb-teacher is only supported for workflow='gan_bridge'"
            )
        clean_rgb_teacher = load_frozen_rgb_teacher(
            config.gan_bridge.pretrained_rgb_teacher,
            config,
            device,
            model_key=config.gan_bridge.pretrained_rgb_teacher_key,
        )
        logger.info(
            "Frozen clean RGB teacher loaded -> %s (key=%s)",
            config.gan_bridge.pretrained_rgb_teacher,
            config.gan_bridge.pretrained_rgb_teacher_key,
        )
    fc_projector = None
    if config.loss.color_consistency_use_projector and config.workflow != "rgb_baseline":
        adapter = getattr(student, "adapter", None)
        detector = getattr(adapter, "detector", None) or getattr(adapter, "model", None)
        backbone = getattr(detector, "backbone", None)
        out_channels = int(getattr(backbone, "out_channels", 256))
        fc_projector = build_fc_projector(
            config.loss.color_consistency_levels,
            channels=out_channels,
        ).to(device)
        logger.info(
            "Feature consistency 1x1 Conv projector enabled: levels=%s channels=%d init=identity",
            config.loss.color_consistency_levels,
            out_channels,
        )
    optimizer = build_optimizer(
        student,
        config,
        extra_modules=(fc_projector,) if fc_projector is not None else (),
    )
    lr_scheduler = build_lr_scheduler(optimizer, config)

    # Evaluation assembly: pair the existing AP50 metric implementation with
    # domain loaders, evaluation cadence, and history tracking.
    evaluator = DetectionEvaluator(
        num_classes=NUM_CLASSES,
        class_names=list(FLIR_CLASSES),
        iou_thresholds=config.eval_iou_thresholds, interp=config.eval_interp,
    )
    training_evaluator = TrainingEvaluator(
        config, evaluator=evaluator,
        teachers={"rgb": rgb_teacher, "ir": ir_teacher},
        pseudo_label_evaluator=build_pseudo_label_evaluator(config, logger=logger),
        ir_val_loader=ir_val_loader,
        rgb_val_loader=rgb_val_loader,
    )
    # Wire the assembled dependencies into the orchestrator. Run lifecycle
    # decisions such as resume, initial evaluation, and final save stay outside.
    augmentor = StudentAugmentor(config)
    if (
        config.workflow in {"curriculum", "gan_bridge"}
        and config.intermediate_domain == "randommono_srd"
    ):
        srd_cfg = config.randommono_srd
        ir_paths = getattr(ir_train_loader.dataset, "ir_paths", None)
        if ir_paths:
            ir_stats = fit_target_ir_spectral_stats_from_paths(
                ir_paths,
                num_bins=srd_cfg.rpsd_num_bins,
                max_samples=srd_cfg.stats_max_samples,
                seed=srd_cfg.stats_seed,
                device=device,
            )
        else:
            ir_stats = fit_target_ir_spectral_stats_from_tensors(
                ir_train_loader,
                num_bins=srd_cfg.rpsd_num_bins,
                max_samples=srd_cfg.stats_max_samples,
                device=device,
            )
        augmentor.randommono_srd.set_target_stats(ir_stats)
        logger.info(
            "RandomMono-SRD target IR stats (disjoint unlabeled ir_train): "
            "n=%d bins=%d mean=%.3f±%.3f std=%.3f±%.3f",
            ir_stats.num_images,
            ir_stats.num_bins,
            ir_stats.img_mean_mu,
            ir_stats.img_mean_std,
            ir_stats.img_std_mu,
            ir_stats.img_std_std,
        )
    data_flow = RouteDataFlow(
        rgb_train_loader, ir_train_loader, device=device,
        augmentor=augmentor, gan_translator=gan_translator,
    )
    scheduler = (
        BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
        if config.workflow == "gan_bridge" else CurriculumScheduler(config)
    )
    trainer = CurriculumDomainAdaptationTrainer(
        student=student,
        rgb_teacher=rgb_teacher,
        ir_teacher=ir_teacher,
        optimizer=optimizer,
        config=config,
        data_flow=data_flow,
        scheduler=scheduler,
        evaluator=training_evaluator,
        lr_scheduler=lr_scheduler,
        clean_rgb_teacher=clean_rgb_teacher,
        fc_projector=fc_projector,
    )

    # Return a ready-to-run object without starting training during assembly.
    return trainer
