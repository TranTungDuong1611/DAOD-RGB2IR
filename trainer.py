"""Training orchestration for RGB baseline and dual-teacher D3T routes."""

from collections import defaultdict
import logging
import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer

from config import TrainingConfig
from models import fcos_models
from training import checkpointing
from training.data_flow import RouteDataFlow
from training.loss_flow import LossFlow
from training.observability import log_iteration
from training.step_policy import configured_teacher_names, resolve_step

logger = logging.getLogger(__name__)


class CurriculumDomainAdaptationTrainer:
    """Execute step plans and own training progress, updates and persistence."""

    def __init__(
        self,
        student: nn.Module,
        rgb_teacher: Optional[nn.Module],
        ir_teacher: Optional[nn.Module],
        optimizer: Optimizer,
        config: TrainingConfig,
        data_flow: RouteDataFlow,
        scheduler: Any,
        evaluator: Any = None,
        lr_scheduler: Any = None,
    ) -> None:
        """Receive prepared models and an optimizer bound after device placement."""
        self.student = student
        self.rgb_teacher = rgb_teacher
        self.ir_teacher = ir_teacher
        self.optimizer = optimizer
        self.config = config
        self.device = torch.device(config.device)
        self.evaluator = evaluator
        self.lr_scheduler = lr_scheduler
        self.data_flow = data_flow
        self.scheduler = scheduler
        self.global_step = 0
        # A negative sentinel preserves the first-evaluation behavior, including
        # a first measured mAP of zero. Best metrics belong only to this trainer.
        self.best_map = -1.0
        self.best_rgb_map = -1.0
        self.best_ir_teacher_map = -1.0
        self.loss_history = defaultdict(list)
        self.initialized_teachers: set[str] = set()
        self.ema_updates: Dict[str, int] = {"rgb": 0, "ir": 0}

    @property
    def ema_initialized(self) -> bool:
        configured = configured_teacher_names(self.config)
        return bool(configured) and set(configured).issubset(self.initialized_teachers)

    @ema_initialized.setter
    def ema_initialized(self, value: bool) -> None:
        if value:
            self.initialized_teachers = set(configured_teacher_names(self.config))
        else:
            self.initialized_teachers = set()

    def _teacher_models(self):
        # References stay on the trainer so checkpoint keys and ownership are unchanged.
        return {"rgb": self.rgb_teacher, "ir": self.ir_teacher}

    def _teacher_for_name(self, name: str) -> nn.Module:
        return fcos_models.get_teacher(self._teacher_models(), name)

    def train_one_iteration(self) -> Dict[str, Any]:
        self.student.train()
        plan = resolve_step(
            self.config, self.scheduler, self.global_step,
            ema_initialized=self.ema_initialized,
            initialized_teachers=self.initialized_teachers,
        )

        # Data preparation: obtain one source batch with aligned student/teacher
        # views, optional GT, and explicit sample identity.
        data = self.data_flow.prepare(
            source_domain=plan.source_domain,
            appearance_domain=plan.appearance_domain,
            use_gt=plan.use_gt,
            student_alpha=plan.student_alpha,
            teacher_alpha=plan.teacher_alpha,
        )
        targets = data["targets"]
        sample_ids = data["sample_ids"]
        iteration_lr = float(self.optimizer.param_groups[0]["lr"])
        self.optimizer.zero_grad(set_to_none=True)

        # Establish teacher references before any forward that can consume them.
        if plan.initialize_teacher_names:
            source_model = (
                self.student
                if plan.initialize_teacher_source == "student"
                else self._teacher_for_name(plan.initialize_teacher_source)
            )
            fcos_models.initialize_teachers(
                source_model, self._teacher_models(), names=plan.initialize_teacher_names,
            )
            self.initialized_teachers.update(plan.initialize_teacher_names)
            for name in plan.initialize_teacher_names:
                self.ema_updates[name] = 0

        # Student forward: choose resize once and reuse this raw output for
        # every applicable loss, avoiding a second student forward for KD.
        resize_short_edge = self.student.select_training_resize_short_edge()
        student_raw_kwargs = {
            "sample_ids": sample_ids,
        }
        if resize_short_edge is not None:
            student_raw_kwargs["resize_short_edge"] = resize_short_edge
        student_output = self.student.raw(
            data["student_images"], targets, **student_raw_kwargs
        )
        # Each iteration gets a fresh accumulator; the plan supplies phase weights.
        losses = LossFlow(
            uhl=self.config.loss.weight_uhl,
            quality=self.config.loss.weight_quality,
            deltas=self.config.loss.weight_deltas,
            logits=self.config.loss.weight_logits,
            sup_cls=self.config.loss.sup_weight_cls,
            sup_box=self.config.loss.sup_weight_box,
            sup_quality=self.config.loss.sup_weight_quality,
        )
        # Supervised contribution: use transformed GT only when this route and
        # the effective phase weight request it.
        if targets is not None and plan.use_gt and plan.supervised_weight > 0:
            losses.supervised(
                self.student, student_output, targets, phase_weight=plan.supervised_weight,
            )

        # Distillation contribution: use only enabled, initialized references.
        # Each teacher consumes the paired view with the student's resize.
        use_feature_consistency = plan.feature_consistency_weight > 0 and callable(
            getattr(self.student.adapter, "prepare_color_consistency", None)
        )
        use_privileged_kd = (
            plan.privileged_rgb_distillation is not None
            and plan.privileged_rgb_distill_weight > 0.0
            and plan.distill_weight > 0.0
        )
        rgb_reference_output = None
        teacher_outputs = []
        selected_masks_list = []
        hm_sums = []
        teacher_weights = plan.teacher_distill_weights or (1.0,) * len(plan.distillation)
        if len(teacher_weights) != len(plan.distillation):
            raise ValueError("teacher_distill_weights must match distillation entries")
        can_consensus = (
            plan.use_consensus_distill
            and len(plan.distillation) >= 2
            and callable(getattr(self.student, "distill_consensus_from_outputs", None))
            and callable(
                getattr(
                    getattr(self.student, "criterion", None),
                    "consensus_distillation",
                    None,
                )
            )
        )
        if can_consensus:
            for teacher_name, _ in plan.distillation:
                teacher = self._teacher_for_name(teacher_name)
                teacher_outputs.append(
                    fcos_models.forward_teacher(
                        teacher,
                        data["teacher_images"],
                        sample_ids=sample_ids,
                        resize_short_edge=resize_short_edge,
                    )
                )
            consensus_result = losses.distill_consensus(
                self.student,
                student_output,
                teacher_outputs,
                teacher_weights,
                plan.distillation[0][1],
                teacher_name="consensus",
                phase_weight=plan.distill_weight,
            )
            selected_masks_list = [consensus_result.selected_masks] * len(teacher_outputs)
            if consensus_result is not None and "kd_hm_sum" in consensus_result.metrics:
                hm_sums.append(float(consensus_result.metrics["kd_hm_sum"].detach().item()))
        else:
            for (teacher_name, settings), teacher_weight in zip(plan.distillation, teacher_weights):
                teacher = self._teacher_for_name(teacher_name)
                teacher_output = fcos_models.forward_teacher(
                    teacher,
                    data["teacher_images"],
                    sample_ids=sample_ids,
                    resize_short_edge=resize_short_edge,
                )
                if (use_feature_consistency or use_privileged_kd) and teacher_name == "rgb" and plan.teacher_alpha == 1.0:
                    rgb_reference_output = teacher_output
                distill_result = losses.distill(
                    self.student,
                    student_output,
                    teacher_output,
                    settings,
                    teacher_name=teacher_name,
                    phase_weight=plan.distill_weight * teacher_weight,
                )
                teacher_outputs.append(teacher_output)
                selected_masks_list.append(distill_result.selected_masks)
                if distill_result is not None and "kd_hm_sum" in distill_result.metrics:
                    hm_sums.append(float(distill_result.metrics["kd_hm_sum"].detach().item()))

        # Gentle Confident-Background Negative Mining on unlabeled ir_real:
        # reuses the raw ir_teacher & rgb_teacher outputs (0 extra forwards) and
        # only penalizes clear student FPs where every active teacher agrees on background.
        if (
            plan.bg_neg_mining_weight > 0.0
            and teacher_outputs
            and callable(getattr(self.student, "background_mining_from_outputs", None))
            and callable(
                getattr(
                    getattr(self.student, "criterion", None),
                    "confident_background_mining",
                    None,
                )
            )
        ):
            hm_denominator = max(hm_sums) if hm_sums else 1.0
            losses.background_mining(
                self.student,
                student_output,
                teacher_outputs,
                selected_masks_list,
                weight=plan.distill_weight * plan.bg_neg_mining_weight,
                teacher_thresh=self.config.loss.ir_real_bg_teacher_thresh,
                student_thresh=self.config.loss.ir_real_bg_student_thresh,
                max_ratio=self.config.loss.ir_real_bg_max_ratio,
                hm_denominator=hm_denominator,
            )
        teacher_outputs.clear()
        selected_masks_list.clear()

        # The reference is pure RGB from the same source geometry. When RGB
        # teacher already forwarded pure RGB (e.g. Stage 2 intermediate), reuse
        # it; otherwise run one frozen reference pass and share it between
        # privileged RGB KD and cross-domain feature consistency.
        if use_feature_consistency or use_privileged_kd:
            if rgb_reference_output is None:
                rgb_reference_output = fcos_models.forward_teacher(
                    self._teacher_for_name("rgb"),
                    data["rgb_reference_images"],
                    sample_ids=sample_ids,
                    resize_short_edge=resize_short_edge,
                )
            if use_privileged_kd:
                losses.distill(
                    self.student,
                    student_output,
                    rgb_reference_output,
                    plan.privileged_rgb_distillation,
                    teacher_name="rgb_priv",
                    phase_weight=plan.distill_weight * plan.privileged_rgb_distill_weight,
                )
            if use_feature_consistency:
                losses.color_consistency(
                    self.student,
                    student_output,
                    rgb_reference_output,
                    weight=plan.feature_consistency_weight,
                    levels=self.config.loss.color_consistency_levels,
                    level_weights=self.config.loss.color_consistency_level_weights,
                    assignment=self.config.loss.color_consistency_assignment,
                    canonical_scale=self.config.loss.color_consistency_canonical_scale,
                    grid_size=self.config.loss.color_consistency_grid_size,
                    metric=self.config.loss.color_consistency_metric,
                )
        rgb_reference_output = None

        # Preserve the existing optimizer eligibility rule, including a scalar
        # fallback when this route produced no differentiable contributions.
        total_loss = losses.total_loss
        logs = losses.logs

        if total_loss is None:
            total_loss = torch.zeros((), device=self.device)
        did_step = False
        # Student update: backward, clipping, optimizer, and LR scheduling stay
        # together and keep their original order within a successful step.
        if total_loss.requires_grad and bool(torch.isfinite(total_loss).item()):
            total_loss.backward()
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), self.config.grad_clip
                )
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            did_step = True

        # Teacher update: follow an eligible student update with EMA only for
        # the teacher targeted by this route and enabled by the experiment.
        if did_step and plan.ema_target is not None:
            ema_step = self.ema_updates.get(plan.ema_target, 0)
            fcos_models.ema_update(
                self._teacher_for_name(plan.ema_target),
                self.student,
                alpha=self.config.ema.alpha,
                update_step=ema_step,
            )
            self.ema_updates[plan.ema_target] = ema_step + 1

        # Observation and progress: collect detached values after updates, then
        # advance the global step once and return the existing metric payload.
        logs["total_loss"] = float(total_loss.detach().item())
        logs["step_type"] = plan.step_name
        logs["phase"] = plan.phase.name
        logs["ema_initialized"] = float(self.ema_initialized)
        logs["lr"] = iteration_lr
        logs.update(plan.log_metadata(
            did_step=did_step,
            ema_initialized=self.ema_initialized,
            initialized_teachers=self.initialized_teachers,
        ))
        self.loss_history[plan.step_name].append(logs["total_loss"])
        self.global_step += 1
        logs["global_step"] = self.global_step
        if self.evaluator is not None:
            records = self.evaluator.audit(
                self.global_step, plan.phase, ema_initialized=self.ema_initialized,
            )
            if records:
                logs["pseudo_label_evaluations"] = records
        return logs

    def evaluate(self, *, current_phase=None, trigger_reason: str = "manual") -> Optional[Dict[str, Any]]:
        """Complete evaluation, update best metrics, then persist IR improvements."""
        if self.evaluator is None:
            return None
        if current_phase is None:
            current_phase = self.config.get_phase(self.global_step)
        ir_teacher = self.ir_teacher if self.ema_initialized else None
        if trigger_reason == "scheduled":
            results = self.evaluator.step(
                self.student, self.global_step, current_phase, ir_teacher=ir_teacher,
            )
        else:
            results = self.evaluator.evaluate(
                self.student,
                self.global_step,
                current_phase,
                trigger_reason=trigger_reason,
                ir_teacher=ir_teacher,
            )
        if results is None:
            return None

        ir_map = results.get("mAP@0.5")
        is_best_ir = ir_map is not None and ir_map > self.best_map
        if is_best_ir:
            self.best_map = ir_map
            results["is_best_ir"] = True
        rgb_map = results.get("rgb_mAP@0.5")
        if rgb_map is not None and rgb_map > self.best_rgb_map:
            self.best_rgb_map = rgb_map
            results["is_best_rgb"] = True
        ir_teacher_map = results.get("ir_teacher_mAP@0.5")
        is_best_ir_teacher = (
            ir_teacher_map is not None and ir_teacher_map > self.best_ir_teacher_map
        )
        if is_best_ir_teacher:
            self.best_ir_teacher_map = ir_teacher_map
            results["is_best_ir_teacher"] = True
        if is_best_ir:
            self.save_checkpoint("best_model.pth")
            logger.info("New best IR mAP@0.5 saved: %.4f", self.best_map)
        if is_best_ir_teacher:
            self.save_checkpoint("best_ir_teacher.pth")
            logger.info("New best IR Teacher mAP@0.5 saved: %.4f", self.best_ir_teacher_map)
        return results

    def train(self) -> None:
        logger.info(
            "Starting training: total_iters=%s starting_from_step=%s workflow=%s",
            self.config.total_iters,
            self.global_step,
            self.config.workflow,
        )
        for _ in range(self.global_step, self.config.total_iters):
            # Execute one iteration before applying the existing log, validation,
            # and checkpoint cadence to the resulting global step.
            started = time.time()
            logs = self.train_one_iteration()
            if self.global_step % self.config.log_interval == 0:
                logs["iter_time"] = time.time() - started
                self._log(logs)
            # Initial/manual and scheduled validation share the same best/save
            # ordering. Domain metrics and history finish before checkpointing.
            self.evaluate(trigger_reason="scheduled")
            # Preserve the current periodic snapshot cadence alongside the
            # separately triggered best-model and final-model saves.
            if self.global_step > 0 and self.global_step % self.config.checkpoint_period == 0:
                self.save_checkpoint(f"checkpoint_{self.global_step:06d}.pth")

        if self.evaluator is not None:
            self.evaluator.audit(
                self.global_step, self.config.get_phase(max(0, self.global_step - 1)),
                ema_initialized=self.ema_initialized, final=True,
            )

    def save_checkpoint(self, filename: str) -> None:
        checkpointing.save_checkpoint(self, filename)

    def load_checkpoint(self, path: str) -> None:
        checkpointing.load_checkpoint(self, path)

    def _log(self, log: Dict[str, Any]) -> None:
        log_iteration(log, self.global_step, logger=logger)
