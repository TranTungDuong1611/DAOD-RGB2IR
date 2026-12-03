"""Resolve iteration policy; the trainer owns execution and scheduler state."""

from dataclasses import dataclass

from config import Phase, StepRouting, TrainingConfig
from models.detector_adapter import DistillationSettings
from scheduler import BridgeDomainScheduler, CurriculumScheduler


@dataclass(frozen=True)
class StepPlan:
    """Resolved data, loss and teacher decisions for one zero-based iteration."""

    step_name: str
    phase: Phase
    source_domain: str
    use_gt: bool
    student_alpha: float | None
    teacher_alpha: float | None
    supervised_weight: float
    distill_weight: float
    teacher_names: tuple[str, ...]
    distillation: tuple[tuple[str, DistillationSettings], ...]
    initialize_teacher_names: tuple[str, ...]
    ema_target: str | None
    initialize_teacher_source: str = "student"
    appearance_domain: str | None = None
    bridge_stage: int | None = None
    domain_ratio: tuple[float, ...] | None = None
    feature_consistency_weight: float = 0.0
    feature_consistency_teacher: str | None = None
    teacher_distill_weights: tuple[float, ...] = ()
    privileged_rgb_distillation: DistillationSettings | None = None
    privileged_rgb_distill_weight: float = 0.0
    student_neck_domain: str = "rgb"
    teacher_neck_domains: tuple[str, ...] = ()
    initialize_ir_neck: bool = False

    @property
    def color_consistency(self) -> bool:
        return self.feature_consistency_weight > 0.0

    def log_metadata(
        self,
        *,
        did_step: bool,
        ema_initialized: bool,
        initialized_teachers=None,
    ) -> dict:
        """Keep bridge diagnostics aligned with the decisions actually executed."""
        if self.bridge_stage is None:
            return {}
        ready_teachers = (
            set(initialized_teachers)
            if initialized_teachers is not None
            else ({"rgb", "ir"} if ema_initialized else set())
        )
        ema_active = (
            did_step
            and self.ema_target is not None
            and self.ema_target in ready_teachers
        )
        active_teacher_names = self.teacher_names
        if self.privileged_rgb_distill_weight > 0.0 and self.privileged_rgb_distillation is not None:
            active_teacher_names = (*active_teacher_names, "rgb_priv")
        metadata = {
            "domain": self.appearance_domain,
            "source_domain": self.source_domain,
            "bridge_stage": self.bridge_stage + 1,
            "domain_ratio": self.domain_ratio,
            "teacher_names": (
                ",".join(active_teacher_names)
                if ema_initialized and active_teacher_names
                else "none"
            ),
            "ema_target": self.ema_target if ema_active else "none",
            "supervised_weight": self.supervised_weight if self.use_gt else 0.0,
            "distill_weight": self.distill_weight,
            "feature_consistency_weight": self.feature_consistency_weight,
            "privileged_rgb_weight": self.privileged_rgb_distill_weight,
            "student_neck_domain": self.student_neck_domain,
        }
        if self.appearance_domain == "saga":
            metadata["saga_student_alpha"] = self.student_alpha
            metadata["saga_teacher_alpha"] = self.teacher_alpha
        return metadata


def configured_teacher_names(config: TrainingConfig) -> tuple[str, ...]:
    """Use the same teacher-mode selection for initialization, KD and audits."""
    return ("rgb", "ir") if config.teacher_mode == "two_teacher" else (config.teacher_mode,)


def distillation_settings(config: TrainingConfig, teacher_name: str, phase: Phase):
    """Resolve teacher thresholds consistently for training and observation."""
    schedule = getattr(config.distill, f"{teacher_name}_teacher")
    top_ratio, min_hm = schedule.get_params(phase)
    return DistillationSettings(
        top_ratio=top_ratio,
        min_hm=min_hm,
        hm_alpha=config.distill.hm_alpha,
        hm_beta=config.distill.hm_beta,
        uncertainty_alpha=config.distill.un_regular_alpha,
        class_balance_min_share=config.distill.class_balance_min_share,
        class_min_hm_scales=config.distill.class_min_hm_scales,
    )


def bridge_route(config: TrainingConfig, stage: int, domain: str) -> StepRouting:
    if domain not in {"rgb", "saga", "ir_gan", "ir_real"}:
        raise ValueError(f"unknown bridge domain: {domain}")
    if stage == 0:
        if domain != "rgb":
            raise ValueError("bridge warmup is RGB-only")
        return StepRouting(use_gt=True)
    if domain == "ir_real":
        rgb_weight = config.gan_bridge.ir_real_rgb_teacher_weights[stage]
        teachers = ("ir", "rgb") if rgb_weight > 0.0 else ("ir",)
        return StepRouting(ema_target="ir", use_gt=False, teacher_names=teachers)
    teacher = "rgb" if domain == "rgb" else "ir"
    if domain == "saga":
        teacher = config.gan_bridge.saga_teachers[stage]
    return StepRouting(ema_target=teacher, use_gt=True, teacher_names=(teacher,))


def resolve_step(
    config: TrainingConfig,
    scheduler: BridgeDomainScheduler | CurriculumScheduler,
    global_step: int,
    *,
    ema_initialized: bool,
    initialized_teachers=None,
    ir_neck_initialized: bool = True,
) -> StepPlan:
    """Select one route and resolve its policy without touching training objects.

    Route selection advances the supplied scheduler once (except for the fixed
    RGB baseline). The trainer retains ownership of checkpointing and rollback.
    Resolving a plan does not consume RNG or initialize/update any teacher.
    """
    stage = None
    domain = None
    domain_ratio = None
    if config.workflow == "gan_bridge":
        domain = scheduler.get_next_domain(global_step)
        stage = config.bridge_schedule.stage_for_step(global_step, config.total_iters)
        step_name = f"bridge_{domain}"
        route = bridge_route(config, stage, domain)
        source = "ir" if domain == "ir_real" else "rgb"
        student_alpha = config.gan_bridge.saga_student_alphas[stage] if domain == "saga" else None
        teacher_alpha = config.gan_bridge.saga_teacher_alphas[stage] if domain == "saga" else None
        domain_ratio = config.bridge_schedule.phase_ratios[stage]
    else:
        step_name = (
            "p1_rgb_supervised" if config.workflow == "rgb_baseline"
            else scheduler.get_next_step(global_step)
        )
        route = config.mid_routing.get_routing(step_name)
        source = scheduler.get_source_domain(step_name)
        alphas = {
            "rgb": 1.0,
            "weak": config.soft_saga.alpha_near_rgb,
            "mid": config.soft_saga.alpha_intermediate,
            "high": config.soft_saga.alpha_near_ir,
            "ir": 0.0,
        }
        student_alpha = alphas[route.student_saga_level] if source == "rgb" else None
        teacher_alpha = alphas[route.teacher_saga_level] if source == "rgb" else None

    phase = config.get_phase(global_step)
    supervised_weight, distill_weight = config.loss.get_phase_weights(phase)
    if config.workflow == "rgb_baseline":
        supervised_weight, distill_weight = 1.0, 0.0
    elif stage == 4 and route.use_gt:
        supervised_weight = config.gan_bridge.source_sup_weight

    configured_names = configured_teacher_names(config)
    teacher_names = tuple(name for name in route.teacher_names if name in configured_names)
    ready_before = (
        set(initialized_teachers)
        if initialized_teachers is not None
        else (set(configured_names) if ema_initialized else set())
    )
    initialize_names: tuple[str, ...] = ()
    initialize_source = "student"
    if config.workflow == "gan_bridge":
        if stage == 0:
            # Second half of Stage 1: seed rgb_teacher from student and smooth it via EMA (no KD/FC).
            if global_step >= config.ema.start_steps and "rgb" not in ready_before:
                initialize_names = ("rgb",)
                initialize_source = "student"
        else:
            missing = tuple(name for name in configured_names if name not in ready_before)
            if missing:
                initialize_names = missing
                # When Stage 1 already smoothed rgb_teacher, seed ir_teacher from it.
                initialize_source = "rgb" if missing == ("ir",) and "rgb" in ready_before else "student"
    elif (
        config.workflow != "rgb_baseline"
        and not ready_before.issuperset(configured_names)
        and global_step >= config.ema.start_steps
    ):
        initialize_names = tuple(name for name in configured_names if name not in ready_before)

    ready_after = ready_before | set(initialize_names)
    teachers_ready = bool(configured_names) and ready_after.issuperset(configured_names)
    privileged_rgb_distillation = None
    privileged_rgb_distill_weight = 0.0
    if config.workflow != "rgb_baseline" and teachers_ready and distill_weight > 0:
        # On unlabeled real IR images, both teachers use IR-domain KD thresholds
        # so rgb_teacher does not select noisy low-HM background rows.
        use_ir_thresholds = config.workflow == "gan_bridge" and domain == "ir_real"
        distillation = tuple(
            (
                name,
                distillation_settings(config, "ir" if use_ir_thresholds else name, phase),
            )
            for name in teacher_names
        )
        if use_ir_thresholds and teacher_names == ("ir", "rgb"):
            rgb_weight = float(config.gan_bridge.ir_real_rgb_teacher_weights[stage])
            teacher_distill_weights = (1.0 - rgb_weight, rgb_weight)
        elif (
            config.workflow == "gan_bridge"
            and "rgb" in configured_names
            and teacher_names == ("ir",)
            and domain in {"saga", "ir_gan"}
        ):
            priv_schedule = (
                config.gan_bridge.inter_privileged_rgb_weights
                if domain == "saga"
                else config.gan_bridge.ir_gan_privileged_rgb_weights
            )
            priv_weight = float(priv_schedule[stage])
            if priv_weight > 0.0:
                teacher_distill_weights = (1.0 - priv_weight,)
                privileged_rgb_distillation = distillation_settings(config, "rgb", phase)
                privileged_rgb_distill_weight = priv_weight
            else:
                teacher_distill_weights = (1.0,)
        else:
            teacher_distill_weights = (1.0,) * len(distillation)
    else:
        distillation = ()
        teacher_distill_weights = ()
    feature_consistency_weight = 0.0
    feature_consistency_teacher = None
    if config.workflow != "rgb_baseline" and teachers_ready:
        if "rgb" in configured_names and source == "rgb" and route.use_gt:
            if config.workflow == "gan_bridge":
                stage_scale = 1.0 if stage < 4 else config.loss.feature_consistency_stage5_scale
                if stage_scale > 0.0:
                    if domain == "saga" and student_alpha is not None and student_alpha < 1.0:
                        feature_consistency_weight = config.loss.color_consistency_weight * stage_scale
                    elif domain == "ir_gan":
                        feature_consistency_weight = config.loss.gan_feature_consistency_weight * stage_scale
            elif student_alpha is not None and student_alpha < 1.0:
                feature_consistency_weight = config.loss.color_consistency_weight
            if feature_consistency_weight > 0.0:
                feature_consistency_teacher = "rgb"
        elif (
            config.workflow == "gan_bridge"
            and domain == "ir_real"
            and "ir" in configured_names
            and config.loss.ir_real_feature_consistency_weight > 0.0
        ):
            feature_consistency_weight = config.loss.ir_real_feature_consistency_weight
            feature_consistency_teacher = "ir"

    if config.workflow == "gan_bridge" and stage == 0:
        ema_target = "rgb" if "rgb" in ready_after else None
    else:
        ema_target = route.ema_target if teachers_ready and route.ema_target in teacher_names else None

    if config.workflow == "gan_bridge":
        if stage == 0 or domain == "rgb":
            student_neck_domain = "rgb"
            teacher_neck_domains = tuple("rgb" for _ in distillation)
        elif domain == "saga":
            student_neck_domain = "ir"
            teacher_neck_domains = tuple(
                "rgb" if name == "rgb" and teacher_alpha == 1.0 else "ir"
                for name, _ in distillation
            )
        elif domain == "ir_gan":
            student_neck_domain = "ir"
            teacher_neck_domains = tuple("ir" for _ in distillation)
        else:
            # ir_real: student and ir_teacher use IR neck; rgb_teacher keeps RGB anchor neck.
            student_neck_domain = "ir"
            teacher_neck_domains = tuple(
                "ir" if name == "ir" else "rgb" for name, _ in distillation
            )
        initialize_ir_neck = bool(
            config.model.domain_neck_enabled
            and not ir_neck_initialized
            and stage >= 1
        )
    else:
        student_neck_domain = "ir" if source == "ir" else "rgb"
        teacher_neck_domains = tuple(student_neck_domain for _ in distillation)
        initialize_ir_neck = bool(
            config.workflow == "curriculum"
            and config.model.domain_neck_enabled
            and not ir_neck_initialized
            and phase is not Phase.PHASE1_RGB_WARMUP
        )

    return StepPlan(
        step_name=step_name,
        phase=phase,
        source_domain=source,
        use_gt=route.use_gt,
        student_alpha=student_alpha,
        teacher_alpha=teacher_alpha,
        supervised_weight=supervised_weight,
        distill_weight=distill_weight,
        teacher_names=teacher_names,
        distillation=distillation,
        initialize_teacher_names=initialize_names,
        ema_target=ema_target,
        initialize_teacher_source=initialize_source,
        appearance_domain=domain,
        bridge_stage=stage,
        domain_ratio=domain_ratio,
        feature_consistency_weight=feature_consistency_weight,
        feature_consistency_teacher=feature_consistency_teacher,
        teacher_distill_weights=teacher_distill_weights,
        privileged_rgb_distillation=privileged_rgb_distillation,
        privileged_rgb_distill_weight=privileged_rgb_distill_weight,
        student_neck_domain=student_neck_domain,
        teacher_neck_domains=teacher_neck_domains,
        initialize_ir_neck=initialize_ir_neck,
    )
