"""60Hz non-blocking preemptive action scheduler for real-time action games."""

from __future__ import annotations

import asyncio
import time
from collections import deque

from xbox_ai_player.controller.safety import SafetyGuard
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState


class PreemptiveActionScheduler:
    """Executes timed ActionPlans at high frequency without blocking VLM inference.

    - Runs at `tick_hz` (default 60Hz) so movement & combos stay fluid while Gemini thinks.
    - Supports `plan.urgent=True` to immediately preempt the active step (e.g., dodge/parry).
    - Keeps recent action history so Gemini knows what it just executed.
    """

    def __init__(
        self,
        controller: SafetyGuard,
        *,
        tick_hz: float = 60.0,
        decision_timeout_s: float | None = None,
        clock: callable = time.monotonic,
    ) -> None:
        self._controller = controller
        self._tick_interval = 1.0 / max(1.0, tick_hz)
        self._decision_timeout_s = decision_timeout_s
        self._clock = clock

        self._queue: deque[ActionStep] = deque()
        self._active_step: ActionStep | None = None
        self._active_step_end_ts: float = 0.0
        self._active_plan_deadline_ts: float | None = None
        self._expired_plan_count: int = 0
        self._current_tactic: str = "idle"
        self._recent_notes: deque[str] = deque(maxlen=8)
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    @property
    def expired_plan_count(self) -> int:
        return self._expired_plan_count

    @property
    def current_tactic(self) -> str:
        return self._current_tactic

    @property
    def recent_actions_summary(self) -> list[str]:
        return list(self._recent_notes)

    @property
    def queue_length(self) -> int:
        return len(self._queue) + (1 if self._active_step is not None else 0)

    async def submit_plan(self, plan: ActionPlan, *, max_age_s: float | None = None) -> None:
        """Submit a newly generated ActionPlan from Gemini or a local bot.

        Urgent plans immediately preempt the active step. Non-urgent plans replace
        queued future steps while letting a nearly-finished active step complete cleanly.
        """
        async with self._lock:
            if self._controller.estop_active:
                self._queue.clear()
                self._active_step = None
                self._active_step_end_ts = 0.0
                self._active_plan_deadline_ts = None
                return
            self._current_tactic = plan.tactic or self._current_tactic
            if plan.urgent or self._active_step is None:
                self._queue.clear()
                self._active_step = None
                self._active_step_end_ts = 0.0
            else:
                # Replace stale queued tail with fresher decisions
                self._queue.clear()

            ttl = max_age_s if max_age_s is not None else self._decision_timeout_s
            self._active_plan_deadline_ts = (
                self._clock() + ttl if (ttl is not None and ttl > 0) else None
            )

            for step in plan.actions:
                self._queue.append(step)

            if plan.urgent:
                await self._advance_locked(self._clock())

    async def clear_and_neutralize(self) -> None:
        """Drop all queued actions and immediately center the controller."""
        async with self._lock:
            self._queue.clear()
            self._active_step = None
            self._active_step_end_ts = 0.0
            self._active_plan_deadline_ts = None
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
            self._queue.clear()
            self._active_step = None
            self._active_step_end_ts = 0.0
            self._active_plan_deadline_ts = None
            if not self._controller.last_applied_state.is_neutral():
                await self._controller.reset()
            return

        if (
            self._active_plan_deadline_ts is not None
            and now >= self._active_plan_deadline_ts
        ):
            self._queue.clear()
            self._active_step = None
            self._active_step_end_ts = 0.0
            self._active_plan_deadline_ts = None
            self._expired_plan_count += 1
            if not self._controller.last_applied_state.is_neutral():
                await self._controller.reset()
            return

        # Check if current step finished
        if self._active_step is not None and now >= self._active_step_end_ts:
            self._active_step = None

        # Pop next step if available
        if self._active_step is None and self._queue:
            next_step = self._queue.popleft()
            self._active_step = next_step
            self._active_step_end_ts = now + (next_step.duration_ms / 1000.0)
            label = next_step.note or self._format_step_label(next_step)
            self._recent_notes.append(label)
            await self._controller.set_state(next_step.to_gamepad_state())
            return

        if self._active_step is not None:
            # Re-apply active state to keep watchdog alive while executing a valid step
            await self._controller.set_state(self._active_step.to_gamepad_state())
            return

        # Queue empty and no active step -> ensure neutral + watchdog check
        if not self._controller.last_applied_state.is_neutral():
            await self._controller.reset()
        else:
            await self._controller.check_watchdog()

    async def _run_loop(self) -> None:
        while self._running:
            tick_start = self._clock()
            try:
                await self.step_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Never leave buttons stuck on an unexpected error
                await self._controller.reset()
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
