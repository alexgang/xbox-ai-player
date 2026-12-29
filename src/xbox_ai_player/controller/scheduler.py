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
    - Controller write failures and fallback neutralization failures clear the
      invalid queue, record the fault, and (after repeated consecutive failures)
      exit the background task safely with ``running`` synchronized so a fresh
      ``start()`` can restart without replaying the old plan.
    """

    def __init__(
        self,
        controller: SafetyGuard,
        *,
        tick_hz: float = 60.0,
        decision_timeout_s: float | None = None,
        clock: callable = time.perf_counter,
        monitor: PerformanceMonitor | None = None,
        max_consecutive_failures: int = 3,
    ) -> None:
        self._controller = controller
        self._tick_interval = 1.0 / max(1.0, tick_hz)
        self._decision_timeout_s = decision_timeout_s
        self._clock = clock
        self._monitor = monitor
        self._max_consecutive_failures = max(1, int(max_consecutive_failures))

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
        self._consecutive_dispatch_failures: int = 0
        self._consecutive_neutralize_failures: int = 0
        self._dispatch_failure_count: int = 0
        self._dispatch_drop_count: int = 0
        self._neutralize_failure_count: int = 0
        self._fault_count: int = 0
        self._last_fault: str | None = None
        self._exit_count: int = 0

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

    @property
    def running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    @property
    def consecutive_failures(self) -> int:
        return max(
            self._consecutive_dispatch_failures,
            self._consecutive_neutralize_failures,
        )

    @property
    def dispatch_failure_count(self) -> int:
        return self._dispatch_failure_count

    @property
    def neutralize_failure_count(self) -> int:
        return self._neutralize_failure_count

    @property
    def fault_count(self) -> int:
        return self._fault_count

    @property
    def last_fault(self) -> str | None:
        return self._last_fault

    @property
    def exit_count(self) -> int:
        return self._exit_count

    def _clear_plan_state_locked(self) -> None:
        self._active_step = None
        self._pending = None

    def _record_fault(self, context: str, exc: BaseException) -> None:
        self._fault_count += 1
        self._last_fault = f"{context}: {type(exc).__name__}: {exc}"
        logger.warning("Scheduler fault (%s): %s", context, self._last_fault)

    async def _safe_reset(self) -> bool:
        """Fallback neutralization with fault accounting (never raises)."""
        try:
            await self._controller.reset()
        except Exception as exc:
            self._consecutive_neutralize_failures += 1
            self._neutralize_failure_count += 1
            self._record_fault("neutralize", exc)
            if self._monitor is not None:
                self._monitor.increment_counter("neutralize_failure_count")
            return False
        self._consecutive_neutralize_failures = 0
        return True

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

        Returns True if the plan was accepted, False if dropped (E-STOP latched,
        observation already expired, or controller write failed).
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
                drops_before = self._dispatch_drop_count
                await self._advance_locked(now)
                # A failed/gated urgent dispatch clears the queue; report rejection.
                if self._dispatch_drop_count > drops_before:
                    return False
            return True

    async def clear_and_neutralize(self) -> None:
        """Drop all queued actions and immediately center the controller."""
        async with self._lock:
            self._clear_plan_state_locked()
            await self._controller.reset()

    async def start(self) -> None:
        """Start the background 60Hz scheduler loop (safe restart after task exit)."""
        if self._running and self._task is not None and not self._task.done():
            return
        # Synchronize a dead/stale running flag before restarting.
        self._running = False
        self._task = None
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="action-scheduler")

    async def stop(self) -> None:
        """Stop the scheduler loop and safely release all controller inputs."""
        self._running = False
        task = self._task
        if task is not None:
            task.cancel()
            try:
                await task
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
            if not self._controller.is_confirmed_neutral:
                await self._safe_reset()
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
                # Normal completion: never counted as expired; its deadline is cleared
                # together with the step object.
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
                # Defensive path: deadline elapsed right before dispatch or write
                # failed. Never dispatch stale/failed actions; drop queues and
                # confirm neutralization.
                self._clear_plan_state_locked()
                if not self._controller.is_confirmed_neutral:
                    await self._safe_reset()
            return

        if self._active_step is not None:
            # Re-apply active state to keep watchdog alive while executing a valid step
            applied = await self._dispatch_state(
                self._active_step.action.to_gamepad_state(),
                deadline=self._active_step.decision_deadline_ts,
            )
            if not applied:
                self._clear_plan_state_locked()
                if not self._controller.is_confirmed_neutral:
                    await self._safe_reset()
            return

        # Queue empty and no active step -> ensure neutral + watchdog check
        if not self._controller.is_confirmed_neutral:
            await self._safe_reset()
        else:
            try:
                fired = await self._controller.check_watchdog()
            except Exception as exc:
                self._consecutive_neutralize_failures += 1
                self._neutralize_failure_count += 1
                self._record_fault("watchdog_reset", exc)
                if self._monitor is not None:
                    self._monitor.increment_counter("neutralize_failure_count")
            else:
                if fired:
                    self._consecutive_neutralize_failures = 0
                    if self._monitor is not None:
                        self._monitor.increment_counter("watchdog_trigger_count")

    async def _dispatch_state(
        self,
        state: GamepadState,
        *,
        pipeline: PipelineContext | None = None,
        deadline: float | None = None,
    ) -> bool:
        """Dispatch a GamepadState and optionally emit a T0-T5 timeline record.

        Returns False when the step's decision deadline has already elapsed at
        dispatch time (stale actions are suppressed before touching the controller)
        or when the controller write failed (state marked UNKNOWN, queue cleared).
        """
        t4 = self._clock()
        if deadline is not None and t4 >= deadline:
            self._record_expiration(deadline=deadline, now=t4, unfinished=True)
            if pipeline is not None and self._monitor is not None:
                observation_age = round(max(0.0, (t4 - pipeline.t0_ts) * 1000.0), 3)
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
                        observation_age_ms=observation_age,
                        action_applied=False,
                        t0_ts=pipeline.t0_ts,
                        t1_ts=pipeline.t1_ts,
                        t2_ts=pipeline.t2_ts,
                        t3_ts=pipeline.t3_ts,
                        t4_ts=t4,
                        t5_ts=None,
                        drop_reason="deadline_passed_before_dispatch",
                        ocr_ms=round(float(getattr(pipeline, "ocr_ms", 0.0) or 0.0), 3),
                        browser_apply_ms=0.0,
                        frame_age_ms=observation_age,
                    )
                )
            return False

        try:
            await self._controller.set_state(state)
        except Exception as exc:
            self._consecutive_dispatch_failures += 1
            self._dispatch_failure_count += 1
            self._dispatch_drop_count += 1
            self._record_fault("dispatch", exc)
            self._clear_plan_state_locked()
            if pipeline is not None and self._monitor is not None:
                observation_age = round(max(0.0, (self._clock() - pipeline.t0_ts) * 1000.0), 3)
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
                        observation_age_ms=observation_age,
                        action_applied=False,
                        t0_ts=pipeline.t0_ts,
                        t1_ts=pipeline.t1_ts,
                        t2_ts=pipeline.t2_ts,
                        t3_ts=pipeline.t3_ts,
                        t4_ts=t4,
                        t5_ts=None,
                        drop_reason=f"dispatch_failed:{type(exc).__name__}",
                        ocr_ms=round(float(getattr(pipeline, "ocr_ms", 0.0) or 0.0), 3),
                        browser_apply_ms=0.0,
                        frame_age_ms=observation_age,
                    )
                )
            return False

        if getattr(self._controller, "last_write_neutralized", False):
            # E-STOP/pause latched while the write was in flight and SafetyGuard
            # already re-neutralized: never count this stale action as applied.
            self._consecutive_dispatch_failures = 0
            self._dispatch_drop_count += 1
            self._clear_plan_state_locked()
            if pipeline is not None and self._monitor is not None:
                observation_age = round(
                    max(0.0, (self._clock() - pipeline.t0_ts) * 1000.0), 3
                )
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
                        observation_age_ms=observation_age,
                        action_applied=False,
                        t0_ts=pipeline.t0_ts,
                        t1_ts=pipeline.t1_ts,
                        t2_ts=pipeline.t2_ts,
                        t3_ts=pipeline.t3_ts,
                        t4_ts=t4,
                        t5_ts=None,
                        drop_reason="gated_during_dispatch",
                        ocr_ms=round(float(getattr(pipeline, "ocr_ms", 0.0) or 0.0), 3),
                        browser_apply_ms=0.0,
                        frame_age_ms=observation_age,
                    )
                )
            return False

        self._consecutive_dispatch_failures = 0
        t5 = self._clock()
        dispatch_ms = max(0.0, (t5 - t4) * 1000.0)
        browser_apply_ms = float(getattr(self._controller, "last_io_latency_ms", dispatch_ms))
        if self._monitor is not None:
            self._monitor.record_sample("controller_dispatch_latency_ms", dispatch_ms)
            self._monitor.record_sample("browser_apply_latency_ms", browser_apply_ms)
            if pipeline is not None:
                observation_age = round(max(0.0, (t5 - pipeline.t0_ts) * 1000.0), 3)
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
                        observation_age_ms=observation_age,
                        action_applied=True,
                        t0_ts=pipeline.t0_ts,
                        t1_ts=pipeline.t1_ts,
                        t2_ts=pipeline.t2_ts,
                        t3_ts=pipeline.t3_ts,
                        t4_ts=t4,
                        t5_ts=t5,
                        ocr_ms=round(float(getattr(pipeline, "ocr_ms", 0.0) or 0.0), 3),
                        browser_apply_ms=round(browser_apply_ms, 3),
                        frame_age_ms=observation_age,
                    )
                )
        return True

    async def _run_loop(self) -> None:
        last_tick_start: float | None = None
        try:
            while self._running:
                tick_start = self._clock()
                if last_tick_start is not None and self._monitor is not None:
                    actual_interval = tick_start - last_tick_start
                    if actual_interval > 1e-6:
                        self._monitor.record_sample("scheduler_tick_hz", 1.0 / actual_interval)
                        jitter_ms = abs(actual_interval - self._tick_interval) * 1000.0
                        self._monitor.record_sample("scheduler_jitter_ms", jitter_ms)
                last_tick_start = tick_start
                try:
                    await self.step_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._record_fault("tick", exc)
                    self._clear_plan_state_locked()
                    try:
                        await self._safe_reset()
                    except Exception:
                        pass
                # Consecutive controller write / fallback neutralization failures:
                # exit the loop safely so the running flag is synchronized and a
                # fresh start() is possible without replaying old actions.
                if self._max_consecutive_failures and (
                    max(
                        self._consecutive_dispatch_failures,
                        self._consecutive_neutralize_failures,
                    )
                    >= self._max_consecutive_failures
                ):
                    self._record_fault(
                        "scheduler_exit",
                        RuntimeError(
                            "consecutive controller failures reached threshold: "
                            f"{self._last_fault or 'unknown'}"
                        ),
                    )
                    break
                elapsed = self._clock() - tick_start
                sleep_s = max(0.001, self._tick_interval - elapsed)
                scheduled_wake = tick_start + self._tick_interval
                await asyncio.sleep(sleep_s)
                if self._monitor is not None:
                    lag_ms = max(0.0, (self._clock() - scheduled_wake) * 1000.0)
                    self._monitor.record_sample("event_loop_lag_ms", lag_ms)
        finally:
            self._running = False
            self._clear_plan_state_locked()
            self._exit_count += 1
            if self._monitor is not None:
                self._monitor.increment_counter("scheduler_exit_count")
            if self._task is asyncio.current_task():
                self._task = None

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
