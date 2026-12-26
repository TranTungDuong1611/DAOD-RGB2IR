"""Step decisions stay consistent across data, losses, teachers and resume."""

import pytest
import torch

from config import (
    BridgeScheduleConfig, CurriculumConfig, EMAConfig, GANBridgeConfig,
    Phase, TrainingConfig, LossConfig, SoftSAGAConfig,
)
from scheduler import BridgeDomainScheduler, CurriculumScheduler
from training import step_policy as policy


@pytest.mark.parametrize(
    "step,ratio,route,phase,source,use_gt,alphas,teacher,weights",
    [
        (0, 1, "p1_rgb_supervised", Phase.PHASE1_RGB_WARMUP, "rgb", True, (1, 1), None, (1, 0)),
        (2, 1, "p2_rgb_flow", Phase.PHASE2_TRANSITION, "rgb", True, (.7, 1), "rgb", (1, .3)),
        (2, 0, "p2_ir_flow", Phase.PHASE2_TRANSITION, "rgb", True, (.25, .5), "ir", (1, .3)),
        (4, 1, "p3_rgb_flow", Phase.PHASE3_ADAPTATION, "rgb", True, (.5, .7), "rgb", (.8, 1)),
        (4, 0, "p3_ir_flow", Phase.PHASE3_ADAPTATION, "ir", False, (None, None), "ir", (.8, 1)),
        (6, 1, "p4_rgb_supervised", Phase.PHASE4_IR_FOCUS, "rgb", True, (1, 1), None, (1, 1)),
        (6, 0, "p4_ir_focus", Phase.PHASE4_IR_FOCUS, "ir", False, (None, None), "ir", (1, 1)),
    ],
)
def test_curriculum_resolves_physical_source_and_teacher_policy(
    step, ratio, route, phase, source, use_gt, alphas, teacher, weights,
):
    config = TrainingConfig(loss=LossConfig(p2_distill_weight=.3, p3_sup_weight=.8),
                            soft_saga=SoftSAGAConfig(alpha_near_rgb=.7), curriculum=CurriculumConfig(
        phase1_end=2, phase2_end=4, phase3_end=6,
        phase2_rgb_sampling_ratio=ratio, phase3_rgb_sampling_ratio=ratio,
        phase4_rgb_sampling_ratio=ratio,
    ))
    plan = policy.resolve_step(config, CurriculumScheduler(config), step, ema_initialized=True)

    assert (plan.step_name, plan.phase) == (route, phase)
    assert (plan.source_domain, plan.use_gt) == (source, use_gt)
    assert (plan.student_alpha, plan.teacher_alpha) == alphas
    assert (plan.supervised_weight, plan.distill_weight) == weights
    assert plan.ema_target == teacher
    assert tuple(name for name, _ in plan.distillation) == (() if teacher is None else (teacher,))
    assert plan.initialize_teacher_names == ()
    assert plan.log_metadata(did_step=True, ema_initialized=True) == {}


def test_baseline_remains_supervised_after_the_curriculum_warmup():
    config = TrainingConfig(workflow="rgb_baseline", total_iters=10000, ema=EMAConfig(start_steps=0))
    plan = policy.resolve_step(config, CurriculumScheduler(config), 9000, ema_initialized=False)

    assert plan.phase is Phase.PHASE4_IR_FOCUS
    assert plan.step_name == "p1_rgb_supervised"
    assert (plan.source_domain, plan.use_gt) == ("rgb", True)
    assert (plan.student_alpha, plan.teacher_alpha) == (1, 1)
    assert (plan.supervised_weight, plan.distill_weight) == (1, 0)
    assert plan.distillation == ()
    assert plan.initialize_teacher_names == ()
    assert plan.ema_target is None


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
@pytest.mark.parametrize("domain", ["rgb", "saga", "ir_gan", "ir_real"])
def test_bridge_resolves_each_domain_at_each_adaptation_stage(stage, domain):
    ratio = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    config = TrainingConfig(
        workflow="gan_bridge", total_iters=10,
        loss=LossConfig(p2_distill_weight=.3, p3_sup_weight=.8),
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            source_sup_weight=.65,
            rgb_teacher_update_mode="ema",
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=((1, 0, 0, 0),) + (ratio,) * 4,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    for step in range(stage * 2):
        scheduler.get_next_domain(step)
    plan = policy.resolve_step(config, scheduler, stage * 2, ema_initialized=True)

    teacher = "rgb" if domain == "rgb" or (domain == "saga" and stage == 1) else "ir"
    expected_teachers = (
        ("ir", "rgb")
        if domain == "ir_real" and config.gan_bridge.ir_real_rgb_teacher_weights[stage] > 0.0
        else (teacher,)
    )
    expected_priv_w = 0.0
    if expected_teachers == ("ir",) and domain in {"saga", "ir_gan"}:
        schedule = (
            config.gan_bridge.inter_privileged_rgb_weights
            if domain == "saga"
            else config.gan_bridge.ir_gan_privileged_rgb_weights
        )
        expected_priv_w = schedule[stage]
    assert plan.step_name == f"bridge_{domain}"
    assert plan.source_domain == ("ir" if domain == "ir_real" else "rgb")
    assert plan.appearance_domain == domain
    assert plan.use_gt is (domain != "ir_real")
    assert plan.ema_target == teacher
    assert tuple(name for name, _ in plan.distillation) == expected_teachers
    if expected_teachers == ("ir", "rgb"):
        rgb_w = config.gan_bridge.ir_real_rgb_teacher_weights[stage]
        assert plan.teacher_distill_weights == pytest.approx((1.0 - rgb_w, rgb_w))
        assert plan.privileged_rgb_distill_weight == 0.0
        assert plan.privileged_rgb_distillation is None
    elif expected_priv_w > 0.0:
        assert plan.teacher_distill_weights == pytest.approx((1.0 - expected_priv_w,))
        assert plan.privileged_rgb_distill_weight == pytest.approx(expected_priv_w)
        assert plan.privileged_rgb_distillation is not None
    else:
        assert plan.teacher_distill_weights == (1.0,)
        assert plan.privileged_rgb_distill_weight == 0.0
        assert plan.privileged_rgb_distillation is None
    assert scheduler.state_dict()["next_step"] == stage * 2 + 1
    if domain == "saga":
        assert plan.student_alpha == (1, 0, 0, 0, 0)[stage]
        assert plan.teacher_alpha == (1, 1, 0, 0, 0)[stage]
    else:
        assert (plan.student_alpha, plan.teacher_alpha) == (None, None)
    stage_scale = 1.0 if stage < 4 else config.loss.feature_consistency_stage5_scale
    expected_fc_weight = 0.0
    if domain == "saga":
        expected_fc_weight = config.loss.color_consistency_weight * stage_scale
    elif domain == "ir_gan":
        expected_fc_weight = config.loss.gan_feature_consistency_weight * stage_scale
    assert plan.feature_consistency_weight == expected_fc_weight
    assert plan.supervised_weight == (
        .65 if stage == 4 and domain != "ir_real" else (1, 1, .8, .8, 1)[stage]
    )
    assert plan.distill_weight == (0, .3, 1, 1, 1)[stage]
    expected_thresholds = {
        "rgb": ((.02, .35), (.04, .25), (.04, .25), (.06, .20)),
        "ir": ((.005, .50), (.015, .35), (.015, .35), (.030, .25)),
    }
    for name, settings in plan.distillation:
        threshold_domain = "ir" if domain == "ir_real" else name
        assert (settings.top_ratio, settings.min_hm) == expected_thresholds[threshold_domain][stage - 1]
    if expected_priv_w > 0.0:
        assert (
            plan.privileged_rgb_distillation.top_ratio,
            plan.privileged_rgb_distillation.min_hm,
        ) == expected_thresholds["rgb"][stage - 1]
    metadata = plan.log_metadata(did_step=True, ema_initialized=True)
    expected_meta_teachers = (
        (*expected_teachers, "rgb_priv") if expected_priv_w > 0.0 else expected_teachers
    )
    assert metadata["domain_ratio"] == ratio
    assert metadata["bridge_stage"] == stage + 1
    assert metadata["teacher_names"] == ",".join(expected_meta_teachers)
    assert metadata["privileged_rgb_weight"] == pytest.approx(expected_priv_w)
    assert metadata["ema_target"] == teacher
    assert metadata["supervised_weight"] == (plan.supervised_weight if plan.use_gt else 0)
    assert plan.log_metadata(did_step=False, ema_initialized=True)["ema_target"] == "none"


@pytest.mark.parametrize("step,initialized,names", [
    (1, False, ()), (2, False, ("rgb", "ir")), (2, True, ()),
])
def test_teacher_initialization_obeys_start_step_and_resume(step, initialized, names):
    config = TrainingConfig(
        curriculum=CurriculumConfig(phase1_end=2, phase2_end=4, phase3_end=6),
    )
    plan = policy.resolve_step(config, CurriculumScheduler(config), step, ema_initialized=initialized)
    assert plan.initialize_teacher_names == names
    assert tuple(name for name, _ in plan.distillation) == (() if step == 1 else ("rgb",))


def test_disabled_teacher_cannot_receive_distillation_or_ema():
    config = TrainingConfig(
        teacher_mode="rgb", ema=EMAConfig(start_steps=0),
        curriculum=CurriculumConfig(
            phase1_end=0, phase2_end=10, phase3_end=20, phase2_rgb_sampling_ratio=0,
        ),
    )
    plan = policy.resolve_step(config, CurriculumScheduler(config), 0, ema_initialized=False)
    assert plan.initialize_teacher_names == ("rgb",)
    assert plan.source_domain == "rgb"
    assert plan.use_gt
    assert plan.distillation == ()
    assert plan.ema_target is None


def test_policy_uses_restored_scheduler_without_consuming_training_rng():
    config = TrainingConfig(
        workflow="gan_bridge", total_iters=100,
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    for step in range(53):
        policy.resolve_step(config, scheduler, step, ema_initialized=step >= 20)
    resumed = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    resumed.load_state_dict(scheduler.state_dict())
    rng = torch.random.get_rng_state().clone()
    expected = [policy.resolve_step(config, scheduler, step, ema_initialized=True) for step in range(53, 100)]
    actual = [policy.resolve_step(config, resumed, step, ema_initialized=True) for step in range(53, 100)]
    assert actual == expected
    assert torch.equal(rng, torch.random.get_rng_state())


def test_bridge_stage1_smooths_rgb_teacher_then_seeds_ir_teacher_at_stage2():
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=20,
        bridge_schedule=BridgeScheduleConfig(phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0)),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    assert config.ema.start_steps == 2
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)

    # First half of Stage 1 (steps 0..1): no teacher initialized, no EMA/KD/FC.
    for step in (0, 1):
        plan = policy.resolve_step(config, scheduler, step, ema_initialized=False, initialized_teachers=())
        assert plan.initialize_teacher_names == ()
        assert plan.ema_target is None
        assert plan.distillation == ()
        assert plan.feature_consistency_weight == 0.0

    # Step 2 (ema.start_steps): initialize rgb from student, smooth rgb via EMA, keep KD/FC off.
    plan2 = policy.resolve_step(config, scheduler, 2, ema_initialized=False, initialized_teachers=())
    assert plan2.initialize_teacher_names == ("rgb",)
    assert plan2.initialize_teacher_source == "student"
    assert plan2.ema_target == "rgb"
    assert plan2.distillation == ()
    assert plan2.feature_consistency_weight == 0.0
    meta2 = plan2.log_metadata(did_step=True, ema_initialized=False, initialized_teachers={"rgb"})
    assert meta2["teacher_names"] == "none"
    assert meta2["ema_target"] == "rgb"

    # Step 3 (still Stage 1): rgb already initialized, continue smoothing rgb without KD/FC.
    plan3 = policy.resolve_step(config, scheduler, 3, ema_initialized=False, initialized_teachers=("rgb",))
    assert plan3.initialize_teacher_names == ()
    assert plan3.ema_target == "rgb"
    assert plan3.distillation == ()
    assert plan3.feature_consistency_weight == 0.0

    # Step 4 (Stage 2 start): initialize ir from smoothed rgb teacher, activate KD;
    # in default sgd_bridge mode, labeled source steps use supervised GT SGD (never student EMA into rgb).
    plan4 = policy.resolve_step(config, scheduler, 4, ema_initialized=False, initialized_teachers=("rgb",))
    assert plan4.initialize_teacher_names == ("ir",)
    assert plan4.initialize_teacher_source == "rgb"
    assert len(plan4.distillation) == 1
    assert plan4.ema_target != "rgb"
    assert plan4.rgb_teacher_sgd is (plan4.appearance_domain in {"rgb", "saga", "ir_gan"})


def test_bridge_explicit_ema_start_at_warmup_end_initializes_both_from_student():
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=20,
        ema=EMAConfig(start_steps=4),
        bridge_schedule=BridgeScheduleConfig(phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0)),
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    for step in range(4):
        plan = policy.resolve_step(config, scheduler, step, ema_initialized=False, initialized_teachers=())
        assert plan.initialize_teacher_names == ()
        assert plan.ema_target is None
    plan4 = policy.resolve_step(config, scheduler, 4, ema_initialized=False, initialized_teachers=())
    assert plan4.initialize_teacher_names == ("rgb", "ir")
    assert plan4.initialize_teacher_source == "student"


def test_bridge_ir_real_dual_teacher_weights_thresholds_disable_and_single_teacher_fallback():
    ratios = ((1, 0, 0, 0),) + ((0, 0, 0, 1),) * 4
    # Default convex weights across Stages 3, 4, 5: (0.5/0.5), (0.6/0.4), (0.7/0.3).
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=ratios,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    expected_by_stage = {
        2: ((0.5, 0.5), (0.015, 0.35)),
        3: ((0.6, 0.4), (0.015, 0.35)),
        4: ((0.7, 0.3), (0.030, 0.25)),
    }
    for stage, (expected_weights, expected_ir_thresh) in expected_by_stage.items():
        scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
        for step in range(stage * 2):
            scheduler.get_next_domain(step)
        plan = policy.resolve_step(config, scheduler, stage * 2, ema_initialized=True)
        assert tuple(name for name, _ in plan.distillation) == ("ir", "rgb")
        assert plan.teacher_distill_weights == pytest.approx(expected_weights)
        assert sum(plan.teacher_distill_weights) == pytest.approx(1.0)
        assert plan.ema_target == "ir"
        # Both IR and RGB teachers must use IR-domain thresholds on ir_real.
        for _, settings in plan.distillation:
            assert (settings.top_ratio, settings.min_hm) == expected_ir_thresh

    # Zero RGB weights cleanly disables dual-teacher KD on ir_real.
    disabled_cfg = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            ir_real_rgb_teacher_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=ratios,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    scheduler = BridgeDomainScheduler(disabled_cfg.bridge_schedule, disabled_cfg.total_iters)
    for step in range(8):
        scheduler.get_next_domain(step)
    plan_disabled = policy.resolve_step(disabled_cfg, scheduler, 8, ema_initialized=True)
    assert tuple(name for name, _ in plan_disabled.distillation) == ("ir",)
    assert plan_disabled.teacher_distill_weights == (1.0,)
    assert plan_disabled.ema_target == "ir"

    # Single-teacher fallback (teacher_mode="ir") keeps weight 1.0 for IR only.
    single_cfg = TrainingConfig(
        workflow="curriculum",
        teacher_mode="ir",
        total_iters=10,
    )
    single_cfg.workflow = "gan_bridge"
    single_cfg.gan_bridge = GANBridgeConfig(checkpoint="fixture.pth")
    single_cfg.bridge_schedule = BridgeScheduleConfig(
        phase_ratios=ratios,
        phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
    )
    scheduler = BridgeDomainScheduler(single_cfg.bridge_schedule, single_cfg.total_iters)
    for step in range(8):
        scheduler.get_next_domain(step)
    plan_single = policy.resolve_step(single_cfg, scheduler, 8, ema_initialized=True)
    assert tuple(name for name, _ in plan_single.distillation) == ("ir",)
    assert plan_single.teacher_distill_weights == (1.0,)
    assert plan_single.ema_target == "ir"


def test_bridge_privileged_rgb_kd_policy_stages_stage2_guard_and_disable():
    # Stage 2 intermediate uses rgb_teacher(RGB) as primary teacher -> never double-distill
    # even when a non-zero inter_privileged_rgb_weights[1] is supplied.
    saga_ratios = ((1, 0, 0, 0),) + ((0, 1, 0, 0),) * 4
    cfg_guard = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            inter_privileged_rgb_weights=(0.0, 0.5, 0.4, 0.3, 0.2),
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=saga_ratios,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    sched_s2 = BridgeDomainScheduler(cfg_guard.bridge_schedule, cfg_guard.total_iters)
    for step in range(2):
        sched_s2.get_next_domain(step)
    plan_s2 = policy.resolve_step(cfg_guard, sched_s2, 2, ema_initialized=True)
    assert tuple(name for name, _ in plan_s2.distillation) == ("rgb",)
    assert plan_s2.teacher_distill_weights == (1.0,)
    assert plan_s2.privileged_rgb_distill_weight == 0.0
    assert plan_s2.privileged_rgb_distillation is None
    assert plan_s2.ema_target is None
    assert plan_s2.rgb_teacher_sgd is True

    # Stages 3..5 inter & Stages 2..5 ir_gan apply convex split with RGB thresholds on rgb_priv
    # and retain class-balanced KD settings on both branches.
    expected_rgb_thresh = {1: (0.020, 0.35), 2: (0.040, 0.25), 3: (0.040, 0.25), 4: (0.060, 0.20)}
    expected_ir_thresh = {1: (0.005, 0.50), 2: (0.015, 0.35), 3: (0.015, 0.35), 4: (0.030, 0.25)}
    for domain, expected_weights in (
        ("saga", {2: 0.4, 3: 0.3, 4: 0.2}),
        ("ir_gan", {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}),
    ):
        row = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
        cfg = TrainingConfig(
            workflow="gan_bridge",
            total_iters=10,
            gan_bridge=GANBridgeConfig(checkpoint="fixture.pth"),
            bridge_schedule=BridgeScheduleConfig(
                phase_ratios=((1, 0, 0, 0),) + (row,) * 4,
                phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
            ),
        )
        for stage, w_priv in expected_weights.items():
            sched = BridgeDomainScheduler(cfg.bridge_schedule, cfg.total_iters)
            for step in range(stage * 2):
                sched.get_next_domain(step)
            plan = policy.resolve_step(cfg, sched, stage * 2, ema_initialized=True)
            assert tuple(name for name, _ in plan.distillation) == ("ir",)
            assert plan.teacher_distill_weights == pytest.approx((1.0 - w_priv,))
            assert plan.privileged_rgb_distill_weight == pytest.approx(w_priv)
            assert plan.teacher_distill_weights[0] + plan.privileged_rgb_distill_weight == pytest.approx(1.0)
            ir_settings = plan.distillation[0][1]
            rgb_priv_settings = plan.privileged_rgb_distillation
            assert (ir_settings.top_ratio, ir_settings.min_hm) == expected_ir_thresh[stage]
            assert (rgb_priv_settings.top_ratio, rgb_priv_settings.min_hm) == expected_rgb_thresh[stage]
            assert rgb_priv_settings.class_balance_min_share == 0.15
            assert rgb_priv_settings.class_min_hm_scales == (0.9, 1.0, 0.75)
            assert plan.ema_target == "ir"
            meta = plan.log_metadata(did_step=True, ema_initialized=True)
            assert meta["teacher_names"] == "ir,rgb_priv"
            assert meta["privileged_rgb_weight"] == pytest.approx(w_priv)

    # Zeroing privileged weights cleanly reverts to pure single-teacher IR KD.
    disabled = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            inter_privileged_rgb_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
            ir_gan_privileged_rgb_weights=(0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=saga_ratios,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    sched_off = BridgeDomainScheduler(disabled.bridge_schedule, disabled.total_iters)
    for step in range(6):
        sched_off.get_next_domain(step)
    plan_off = policy.resolve_step(disabled, sched_off, 6, ema_initialized=True)
    assert plan_off.teacher_distill_weights == (1.0,)
    assert plan_off.privileged_rgb_distill_weight == 0.0
    assert plan_off.privileged_rgb_distillation is None
    assert plan_off.log_metadata(did_step=True, ema_initialized=True)["teacher_names"] == "ir"


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
@pytest.mark.parametrize("domain", ["rgb", "saga", "ir_gan", "ir_real"])
def test_decoupled_sgd_rgb_teacher_policy_never_emas_rgb_and_only_sgds_on_rgb(stage, domain):
    ratio = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            rgb_teacher_update_mode="sgd",
            rgb_teacher_lr_mult=0.5,
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=((1, 0, 0, 0),) + (ratio,) * 4,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    for step in range(stage * 2):
        scheduler.get_next_domain(step)
    plan = policy.resolve_step(config, scheduler, stage * 2, ema_initialized=True)
    if domain == "rgb":
        assert plan.ema_target is None
        assert plan.rgb_teacher_sgd is True
    elif domain == "saga" and stage == 1:
        assert plan.ema_target is None
        assert plan.rgb_teacher_sgd is False
    else:
        assert plan.ema_target == "ir"
        assert plan.rgb_teacher_sgd is False
    meta = plan.log_metadata(did_step=True, ema_initialized=True)
    assert meta["rgb_teacher_sgd"] is (domain == "rgb")
    assert plan.log_metadata(
        did_step=True, ema_initialized=True, did_rgb_teacher_step=False
    )["rgb_teacher_sgd"] is False


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
@pytest.mark.parametrize("domain", ["rgb", "saga", "ir_gan", "ir_real"])
def test_gt_anchored_sgd_bridge_policy_sgds_on_all_labeled_domains_never_ir_real(stage, domain):
    ratio = tuple(int(name == domain) for name in ("rgb", "saga", "ir_gan", "ir_real"))
    config = TrainingConfig(
        workflow="gan_bridge",
        total_iters=10,
        gan_bridge=GANBridgeConfig(
            checkpoint="fixture.pth",
            rgb_teacher_update_mode="sgd_bridge",
            rgb_teacher_lr_mult=0.5,
            rgb_teacher_self_ema_alpha=0.999,
        ),
        bridge_schedule=BridgeScheduleConfig(
            phase_ratios=((1, 0, 0, 0),) + (ratio,) * 4,
            phase_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        ),
    )
    scheduler = BridgeDomainScheduler(config.bridge_schedule, config.total_iters)
    for step in range(stage * 2):
        scheduler.get_next_domain(step)
    plan = policy.resolve_step(config, scheduler, stage * 2, ema_initialized=True)
    assert plan.ema_target != "rgb"
    if domain == "ir_real":
        assert plan.rgb_teacher_sgd is False
        assert plan.ema_target == "ir"
    elif domain == "rgb" or (domain == "saga" and stage == 1):
        assert plan.rgb_teacher_sgd is True
        assert plan.ema_target is None
    else:
        # Stages 3..5 saga and Stages 2..5 ir_gan: BOTH ir_teacher EMA and T_sup GT SGD run independently.
        assert plan.rgb_teacher_sgd is True
        assert plan.ema_target == "ir"
