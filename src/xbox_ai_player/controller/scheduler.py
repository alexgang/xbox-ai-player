"""60Hz non-blocking preemptive action scheduler for real-time action games."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass

from xbox_ai_player.controller.safety import SafetyGuard
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState
from xbox_ai_player.metrics import (
    PerformanceMonitor,
    PipelineContext,
    PipelineTimelineRecord,
)

logger = logging.getLogger(__name__)


@dataclass
class _ActiveStep:
    """Currently executing action slice, with its own decision lifetime."""

    action: ActionStep
    start_ts: float
    end_ts: float
    decision_deadline_ts: float | None
    plan_id: int
    pipeline: PipelineContext | None = None


@dataclass
class _PendingPlan:
    """Queued future actions from one decision, with the decision's own lifetime."""

    actions: deque[ActionStep]
    created_ts: float
    decision_deadline_ts: float | None
    plan_id: int
    pipeline: PipelineContext | None = None


class PreemptiveActionScheduler:
    """Executes timed ActionPlans at high frequency without blocking VLM inference.

    - Runs at `tick_hz` (default 60Hz) so movement & combos stay fluid while Gemini thinks.
    - Supports `plan.urgent=True` to immediately preempt the active step (e.g., dodge/parry).
    - Keeps recent action history so Gemini knows what it just executed.
    - The active step and the pending future plan keep independent decision
      deadlines: a new plan can replace future actions but never extends the
      lifetime of an already-running step.
    """

    def __init__(
        self,
        controller: SafetyGuard,
        *,
        tick_hz: float = 60.0,
        decision_timeout_s: float | None = None,
        clock: callable = time.perf_counter,
        monitor: PerformanceMonitor | None = None,
    ) -> None:
        self._controller = controller
        self._tick_interval = 1.0 / max(1.0, tick_hz)
        self._decision_timeout_s = decision_timeout_s
        self._clock = clock
        self._monitor = monitor

        self._active_step: _ActiveStep | None = None
        self._pending: _PendingPlan | None = None
        self._next_plan_id: int = 0
        self._expired_plan_count: int = 0
        self._incorrect_expiration_count: int = 0
        self._current_tactic: str = "idle"
        self._recent_notes: deque[str] = deque(maxlen=8)
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    @property
    def expired_plan_count(self) -> int:
        return self._expired_plan_count

    @property
    def incorrect_expiration_count(self) -> int:
        """Expirations that were incorrectly counted (target: 0)."""
        return self._incorrect_expiration_count

    @property
    def current_tactic(self) -> str:
        return self._current_tactic

    @property
    def recent_actions_summary(self) -> list[str]:
        return list(self._recent_notes)

    @property
    def queue_length(self) -> int:
        pending_actions = len(self._pending.actions) if self._pending is not None else 0
        return pending_actions + (1 if self._active_step is not None else 0)

    @property
    def active_step_decision_deadline_ts(self) -> float | None:
        return self._active_step.decision_deadline_ts if self._active_step is not None else None

    @property
    def pending_plan_decision_deadline_ts(self) -> float | None:
        return self._pending.decision_deadline_ts if self._pending is not None else None

    def _clear_plan_state_locked(self) -> None:
        self._active_step = None
        self._pending = None

    def _record_expiration(
        self,
        *,
        deadline: float | None,
        now: float,
        unfinished: bool,
    ) -> None:
        """Count an expiry only when the deadline truly passed on unfinished work.

        Any other call is an incorrect expiration (invariant violation) and is
        tracked in ``incorrect_expiration_count`` instead of ``expired_plan_count``.
        """
        if deadline is None or now < deadline or not unfinished:
            self._incorrect_expiration_count += 1
            return
        self._expired_plan_count += 1

    async def submit_plan(
        self,
        plan: ActionPlan,
        *,
        max_age_s: float | None = None,
        observed_ts: float | None = None,
        pipeline: PipelineContext | None = None,
    ) -> bool:
        """Submit a newly generated ActionPlan from Gemini or a local bot.

        Urgent plans immediately preempt the active step. Non-urgent plans replace
        queued future steps while letting the active step finish under its own
        original decision deadline.

        The decision deadline is anchored to the original observation time
        (``observed_ts`` / ``plan.observed_at`` + ttl) when supplied, so a
        decision that arrives late / is already stale is dropped before execution.

        Returns True if the plan was accepted, False if dropped (E-STOP latched
        or observation already expired).
        """
        async with self._lock:
            if self._controller.estop_active:
                self._clear_plan_state_locked()
                return False

            now = self._clock()
            ttl = max_age_s if max_age_s is not None else self._decision_timeout_s
            observed = observed_ts if observed_ts is not None else plan.observed_at
            base_ts = observed if observed is not None else now
            deadline = base_ts + ttl if (ttl is not None and ttl > 0) else None

            if deadline is not None and now >= deadline:
                # Observation already stale at submission: discard without executing
                # and without touching or extending any currently active step.
                self._record_expiration(deadline=deadline, now=now, unfinished=True)
                return False

            self._current_tactic = plan.tactic or self._current_tactic
            steps = deque(plan.actions)
            if plan.urgent or self._active_step is None:
                # Preempt (or nothing running): drop active step and stale future tail.
                self._clear_plan_state_locked()
            # else: non-urgent while a step is active -> keep active step and its
            # deadline; only the pending future actions below are replaced.

            if steps:
                self._next_plan_id += 1
                self._pending = _PendingPlan(
                    actions=steps,
                    created_ts=now,
                    decision_deadline_ts=deadline,
                    plan_id=self._next_plan_id,
                    pipeline=pipeline,
                )
            else:
                self._pending = None

            if plan.urgent:
                await self._advance_locked(now)
            return True

    async def clear_and_neutralize(self) -> None:
        """Drop all queued actions and immediately center the controller."""
        async with self._lock:
            self._clear_plan_state_locked()
            await self._controller.reset()

    async def start(self) -> None:
        """Start the background 60Hz scheduler loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="action-scheduler")

    async def stop(self) -> None:
        """Stop the scheduler loop and safely release all controller inputs."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self.clear_and_neutralize()

    async def step_once(self) -> None:
        """Execute one scheduler tick (exposed for deterministic unit testing)."""
        async with self._lock:
            await self._advance_locked(self._clock())

    async def _advance_locked(self, now: float) -> None:
        if self._controller.estop_active:
            self._clear_plan_state_locked()
            if not self._controller.last_applied_state.is_neutral():
                await self._controller.reset()
            return

        # 1) Active step lifetime (independent from any newer pending plan).
        if self._active_step is not None:
            active = self._active_step
            deadline = active.decision_deadline_ts
            if deadline is not None and now >= deadline:
                # Only count expiry when an unfinished action is actually discarded.
                if now < active.end_ts:
                    self._record_expiration(deadline=deadline, now=now, unfinished=True)
                    # Remaining queued actions of the same stale decision are dropped
                    # together with it (counted once, not per action).
                    if self._pending is not None and self._pending.plan_id == active.plan_id:
                        self._pending = None
                self._active_step = None
            elif now >= active.end_ts:
                # Normal completion: never counted as expired.
                self._active_step = None

        # 2) Pending plan lifetime (only counts if it still holds unfinished actions).
        if self._pending is not None:
            p_deadline = self._pending.decision_deadline_ts
            if p_deadline is not None and now >= p_deadline:
                if self._pending.actions:
                    self._record_expiration(deadline=p_deadline, now=now, unfinished=True)
                self._pending = None

        # 3) Start the next pending action if the active slot is free.
        if self._active_step is None and self._pending is not None and self._pending.actions:
            pending = self._pending
            next_step = pending.actions.popleft()
            pipeline = pending.pipeline
            active = _ActiveStep(
                action=next_step,
                start_ts=now,
                end_ts=now + (next_step.duration_ms / 1000.0),
                decision_deadline_ts=pending.decision_deadline_ts,
                plan_id=pending.plan_id,
                pipeline=pipeline,
            )
            self._active_step = active
            if not pending.actions:
                self._pending = None
            label = next_step.note or self._format_step_label(next_step)
            self._recent_notes.append(label)
            dispatched = await self._dispatch_state(
                next_step.to_gamepad_state(),
                pipeline=pipeline,
                deadline=active.decision_deadline_ts,
            )
            if not dispatched:
                # Defensive path: deadline elapsed right before dispatch. Never
                # dispatch a stale action; drop queues and confirm neutral.
                self._clear_plan_state_locked()
                if not self._controller.last_applied_state.is_neutral():
                    await self._controller.reset()
            return

        if self._active_step is not None:
            # Re-apply active state to keep watchdog alive while executing a valid step
            applied = await self._dispatch_state(
                self._active_step.action.to_gamepad_state(),
                deadline=self._active_step.decision_deadline_ts,
            )
            if not applied:
                self._clear_plan_state_locked()
                if not self._controller.last_applied_state.is_neutral():
                    await self._controller.reset()
            return

        # Queue empty and no active step -> ensure neutral + watchdog check
        if not self._controller.last_applied_state.is_neutral():
            await self._controller.reset()
        else:
            await self._controller.check_watchdog()

    async def _dispatch_state(
        self,
        state: GamepadState,
        *,
        pipeline: PipelineContext | None = None,
        deadline: float | None = None,
    ) -> bool:
        """Dispatch a GamepadState and optionally emit a T0-T5 timeline record.

        Returns False when the step's decision deadline has already elapsed at
        dispatch time (stale actions are suppressed before touching the controller).
        """
        t4 = self._clock()
        if deadline is not None and t4 >= deadline:
            self._record_expiration(deadline=deadline, now=t4, unfinished=True)
            if pipeline is not None and self._monitor is not None:
                self._monitor.record_timeline(
                    PipelineTimelineRecord(
                        frame_id=pipeline.frame_id,
                        decision_id=pipeline.decision_id,
                        control_generation=pipeline.control_generation,
                        session_generation=pipeline.session_generation,
                        capture_ms=pipeline.capture_ms,
                        vision_ms=pipeline.vision_ms,
                        decision_ms=pipeline.decision_ms,
                        scheduler_wait_ms=round(max(0.0, (t4 - pipeline.t3_ts) * 1000.0), 3),
                        controller_dispatch_ms=0.0,
                        observation_age_ms=round(max(0.0, (t4 - pipeline.t0_ts) * 1000.0), 3),
                        action_applied=False,
                        t0_ts=pipeline.t0_ts,
                        t1_ts=pipeline.t1_ts,
                        t2_ts=pipeline.t2_ts,
                        t3_ts=pipeline.t3_ts,
                        t4_ts=t4,
                        t5_ts=None,
                        drop_reason="deadline_passed_before_dispatch",
                    )
                )
            return False

        await self._controller.set_state(state)
        t5 = self._clock()
        dispatch_ms = max(0.0, (t5 - t4) * 1000.0)
        if self._monitor is not None:
            self._monitor.record_sample("controller_dispatch_latency_ms", dispatch_ms)
            if pipeline is not None:
                self._monitor.record_timeline(
                    PipelineTimelineRecord(
                        frame_id=pipeline.frame_id,
                        decision_id=pipeline.decision_id,
                        control_generation=pipeline.control_generation,
                        session_generation=pipeline.session_generation,
                        capture_ms=pipeline.capture_ms,
                        vision_ms=pipeline.vision_ms,
                        decision_ms=pipeline.decision_ms,
                        scheduler_wait_ms=round(max(0.0, (t4 - pipeline.t3_ts) * 1000.0), 3),
                        controller_dispatch_ms=round(dispatch_ms, 3),
                        observation_age_ms=round(max(0.0, (t5 - pipeline.t0_ts) * 1000.0), 3),
                        action_applied=True,
                        t0_ts=pipeline.t0_ts,
                        t1_ts=pipeline.t1_ts,
                        t2_ts=pipeline.t2_ts,
                        t3_ts=pipeline.t3_ts,
                        t4_ts=t4,
                        t5_ts=t5,
                    )
                )
        return True

    async def _run_loop(self) -> None:
        last_tick_start: float | None = None
        while self._running:
            tick_start = self._clock()
            if last_tick_start is not None and self._monitor is not None:
                actual_interval = tick_start - last_tick_start
                jitter_ms = abs(actual_interval - self._tick_interval) * 1000.0
                self._monitor.record_sample("scheduler_jitter_ms", jitter_ms)
            last_tick_start = tick_start
            try:
                await self.step_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Scheduler tick failed; forcing neutralization: %s: %s", type(exc).__name__, exc)
                # Never leave buttons stuck on an unexpected error
                try:
                    await self._controller.reset()
                except Exception as reset_exc:
                    logger.warning(
                        "Scheduler emergency reset failed: %s: %s",
                        type(reset_exc).__name__,
                        reset_exc,
                    )
            elapsed = self._clock() - tick_start
            sleep_s = max(0.001, self._tick_interval - elapsed)
            await asyncio.sleep(sleep_s)

    @staticmethod
    def _format_step_label(step: ActionStep) -> str:
        parts: list[str] = []
        if abs(step.lx) > 0.15 or abs(step.ly) > 0.15:
            parts.append(f"move({step.lx:+.1f},{step.ly:+.1f})")
        if abs(step.rx) > 0.15 or abs(step.ry) > 0.15:
            parts.append(f"cam({step.rx:+.1f},{step.ry:+.1f})")
        if step.lt > 0.15:
            parts.append(f"LT({step.lt:.1f})")
        if step.rt > 0.15:
            parts.append(f"RT({step.rt:.1f})")
        if step.buttons:
            parts.append("+".join(step.buttons))
        desc = " ".join(parts) if parts else "wait"
        return f"{desc} {step.duration_ms}ms"
