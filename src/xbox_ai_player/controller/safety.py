"""Abstract controller backend and safety guard (button filter, watchdog, e-stop)."""

from __future__ import annotations

import abc
import asyncio
import time
from enum import Enum
from typing import Callable

from xbox_ai_player.controller.types import GamepadState


class ControllerBackend(abc.ABC):
    """Interface implemented by virtual browser, ViGEm, or hardware controllers."""

    @abc.abstractmethod
    async def set_state(self, state: GamepadState) -> None:
        """Apply a complete gamepad state snapshot."""

    @abc.abstractmethod
    async def reset(self) -> None:
        """Immediately release all buttons and center all sticks/triggers."""

    async def set_overlay(self, info: dict[str, str]) -> None:
        """Optional hook to update an on-screen HUD overlay."""
        return None


class ControllerCommunicationError(RuntimeError):
    """Raised when a controller write fails or times out; applied state is UNKNOWN."""


class DispatchOutcome(str, Enum):
    """Explicit outcome of a single ``SafetyGuard.set_state`` call.

    - ``APPLIED``: backend write succeeded within deadline and was not gated.
    - ``SKIPPED``: no backend write was performed (E-STOP/pause gate already
      neutral, or deadline elapsed while waiting for the I/O lock).
    - ``NEUTRALIZED``: an action was rejected or expired, and the controller was
      re-neutralized (gated before write while non-neutral, or a write/gate/deadline
      race occurred and a follow-up reset confirmed neutral).
    """

    APPLIED = "applied"
    SKIPPED = "skipped"
    NEUTRALIZED = "neutralized"


class SafetyGuard(ControllerBackend):
    """Safety wrapper enforcing Guide-button lock, deadman watchdog, and emergency stop.

    Reliability contract:
    - ``last_applied_state`` is only updated AFTER the backend reports success. A
      communication anomaly marks the applied state as UNKNOWN instead of falsely
      claiming neutral, so a later reset can never be skipped.
    - All backend writes are serialized behind an internal I/O lock with a bounded
      timeout (``io_timeout_s``). If E-STOP / pause becomes latched while a write
      is in flight, the guard immediately re-neutralizes so a late command cannot
      override the reset.
    - Neutralization retries a limited number of times with capped exponential
      backoff (``comm_retry_attempts`` / ``comm_retry_base_delay_s`` /
      ``comm_retry_max_delay_s``) and never clears E-STOP on failure.
    """

    def __init__(
        self,
        backend: ControllerBackend,
        *,
        allow_guide_button: bool = False,
        watchdog_timeout_s: float = 1.6,
        clock: callable = time.monotonic,
        io_timeout_s: float = 2.0,
        comm_retry_attempts: int = 2,
        comm_retry_base_delay_s: float = 0.05,
        comm_retry_max_delay_s: float = 0.4,
    ) -> None:
        self._backend = backend
        self.allow_guide_button = allow_guide_button
        self.watchdog_timeout_s = watchdog_timeout_s
        self._clock = clock
        self.io_timeout_s = max(0.05, float(io_timeout_s))
        self.comm_retry_attempts = max(0, int(comm_retry_attempts))
        self.comm_retry_base_delay_s = max(0.0, float(comm_retry_base_delay_s))
        self.comm_retry_max_delay_s = max(
            self.comm_retry_base_delay_s, float(comm_retry_max_delay_s)
        )
        self._estop_active = False
        self._paused = False
        self._last_command_ts: float = self._clock()
        self._last_applied_state: GamepadState = GamepadState()
        self._state_known: bool = True
        self._io_lock = asyncio.Lock()
        self._last_io_latency_ms: float = 0.0
        self._communication_failures: int = 0
        self._watchdog_trigger_count: int = 0
        self._last_write_neutralized: bool = False
        self._last_write_outcome: DispatchOutcome = DispatchOutcome.SKIPPED
        self._last_write_reason: str = "no_write"

    @property
    def estop_active(self) -> bool:
        return self._estop_active

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def last_applied_state(self) -> GamepadState:
        return self._last_applied_state

    @property
    def applied_state_unknown(self) -> bool:
        """True when the last backend write failed/was interrupted and state is UNKNOWN."""
        return not self._state_known

    @property
    def is_confirmed_neutral(self) -> bool:
        """True only when the controller state is known AND confirmed neutral."""
        return self._state_known and self._last_applied_state.is_neutral()

    @property
    def last_io_latency_ms(self) -> float:
        """Duration of the last successful backend I/O call (browser apply time)."""
        return self._last_io_latency_ms

    @property
    def communication_failure_count(self) -> int:
        return self._communication_failures

    @property
    def watchdog_trigger_count(self) -> int:
        return self._watchdog_trigger_count

    @property
    def last_write_neutralized(self) -> bool:
        """True when the latest set_state was neutralized because E-STOP/pause latched in flight."""
        return self._last_write_neutralized

    @property
    def last_write_outcome(self) -> DispatchOutcome:
        """Explicit outcome of the most recent ``set_state`` call."""
        return self._last_write_outcome

    @property
    def last_write_reason(self) -> str:
        """Machine-readable reason associated with ``last_write_outcome``."""
        return self._last_write_reason

    def _finish_write_outcome(self, outcome: DispatchOutcome, reason: str) -> DispatchOutcome:
        self._last_write_outcome = outcome
        self._last_write_reason = reason
        return outcome

    def sanitize(self, state: GamepadState) -> GamepadState:
        """Filter disallowed system buttons and ensure all analog channels are clamped."""
        buttons = list(state.buttons)
        if not self.allow_guide_button:
            buttons = [b for b in buttons if b != "GUIDE"]
        return GamepadState(
            lx=state.lx,
            ly=state.ly,
            rx=state.rx,
            ry=state.ry,
            lt=state.lt,
            rt=state.rt,
            buttons=buttons,
        )

    def _mark_unknown(self) -> None:
        self._state_known = False

    async def _call_backend(self, operation: str, coro_factory):
        started = self._clock()
        try:
            result = await asyncio.wait_for(coro_factory(), timeout=self.io_timeout_s)
        except asyncio.TimeoutError as exc:
            self._mark_unknown()
            self._communication_failures += 1
            raise ControllerCommunicationError(
                f"controller {operation} timed out after {self.io_timeout_s:.2f}s"
            ) from exc
        except asyncio.CancelledError:
            # Cancellation mid-write leaves the actual controller state unknown.
            self._mark_unknown()
            raise
        except Exception:
            self._mark_unknown()
            self._communication_failures += 1
            raise
        self._last_io_latency_ms = max(0.0, (self._clock() - started) * 1000.0)
        return result

    async def _reset_locked(self) -> None:
        """Neutralize with limited capped exponential backoff retries (holds _io_lock)."""
        neutral = GamepadState()
        attempts = 1 + self.comm_retry_attempts
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                await self._call_backend("reset", self._backend.reset)
            except Exception as exc:
                last_exc = exc
                self._mark_unknown()
                if attempt + 1 < attempts:
                    delay = min(
                        self.comm_retry_max_delay_s,
                        self.comm_retry_base_delay_s * (2**attempt),
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    else:
                        await asyncio.sleep(0)
                continue
            self._last_applied_state = neutral
            self._state_known = True
            self._last_command_ts = self._clock()
            return
        assert last_exc is not None
        raise last_exc

    async def set_state(
        self,
        state: GamepadState,
        *,
        deadline_ts: float | None = None,
        deadline_clock: Callable[[], float] | None = None,
    ) -> DispatchOutcome:
        """Apply a state subject to gate and optional decision-deadline checks.

        The deadline is re-checked AFTER acquiring ``_io_lock`` and BEFORE any
        backend write, and again after the backend confirms a write. A step whose
        deadline elapsed while waiting for the lock is never written; a backend
        acknowledgement that arrives after the deadline is neutralized and never
        recorded as applied.
        """
        self._last_write_neutralized = False
        deadline_now = deadline_clock or self._clock
        async with self._io_lock:
            if self._estop_active or self._paused:
                gate_reason = "estop_latched" if self._estop_active else "paused"
                if not self.is_confirmed_neutral:
                    await self._reset_locked()
                    self._last_write_neutralized = True
                    return self._finish_write_outcome(
                        DispatchOutcome.NEUTRALIZED, f"{gate_reason}_neutralized"
                    )
                return self._finish_write_outcome(DispatchOutcome.SKIPPED, gate_reason)

            if deadline_ts is not None and deadline_now() >= deadline_ts:
                # Re-checked under the I/O lock: an expired action must never be written.
                return self._finish_write_outcome(
                    DispatchOutcome.SKIPPED, "deadline_passed_after_lock"
                )

            safe_state = self.sanitize(state)
            self._last_command_ts = self._clock()
            try:
                await self._call_backend(
                    "set_state", lambda: self._backend.set_state(safe_state)
                )
            except Exception:
                # Never claim the state was applied when the write did not succeed;
                # _call_backend already marked the state UNKNOWN.
                self._last_write_outcome = DispatchOutcome.SKIPPED
                self._last_write_reason = "write_failed"
                raise

            # Late-write guard: if E-STOP / pause was latched or the decision
            # deadline elapsed while the write was in flight, immediately
            # neutralize so a stale command cannot persist or count as applied.
            gate_after = self._estop_active or self._paused
            deadline_expired = deadline_ts is not None and deadline_now() >= deadline_ts
            if gate_after or deadline_expired:
                await self._reset_locked()
                self._last_write_neutralized = True
                if self._estop_active:
                    reason = "estop_latched_during_write"
                elif self._paused:
                    reason = "paused_during_write"
                else:
                    reason = "deadline_passed_during_write"
                return self._finish_write_outcome(DispatchOutcome.NEUTRALIZED, reason)

            self._last_applied_state = safe_state
            self._state_known = True
            return self._finish_write_outcome(DispatchOutcome.APPLIED, "applied")

    async def reset(self) -> None:
        async with self._io_lock:
            await self._reset_locked()

    async def set_overlay(self, info: dict[str, str]) -> None:
        await self._backend.set_overlay(info)

    def latch_estop(self) -> None:
        """Synchronously latch E-STOP (pure state flip, no I/O) so a slow backend cannot delay it."""
        self._estop_active = True

    async def trigger_estop(self) -> None:
        """Activate emergency stop and immediately release all controller inputs."""
        self._estop_active = True
        try:
            await self.reset()
        except Exception:
            # Fail-closed: E-STOP stays latched and state is UNKNOWN.
            self._estop_active = True
            raise

    def clear_estop(self) -> None:
        """Resume allowing commands after emergency stop."""
        self._estop_active = False
        self._last_command_ts = self._clock()

    async def set_paused(self, paused: bool) -> None:
        """Pause or resume AI output; pausing immediately centers the controller."""
        self._paused = paused
        if paused:
            try:
                await self.reset()
            except Exception:
                # Pause stays active and applied state is UNKNOWN (never falsely neutral).
                self._paused = True
                raise
        else:
            self._last_command_ts = self._clock()

    async def check_watchdog(self) -> bool:
        """Neutralize controller if non-neutral inputs exceed watchdog_timeout_s.

        Returns True if the watchdog fired and reset the controller.
        """
        if self.is_confirmed_neutral:
            return False
        elapsed = self._clock() - self._last_command_ts
        if elapsed >= self.watchdog_timeout_s:
            self._watchdog_trigger_count += 1
            await self.reset()
            return True
        return False
