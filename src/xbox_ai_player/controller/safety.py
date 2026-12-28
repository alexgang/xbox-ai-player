"""Abstract controller backend and safety guard (button filter, watchdog, e-stop)."""

from __future__ import annotations

import abc
import time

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


class SafetyGuard(ControllerBackend):
    """Safety wrapper enforcing Guide-button lock, deadman watchdog, and emergency stop."""

    def __init__(
        self,
        backend: ControllerBackend,
        *,
        allow_guide_button: bool = False,
        watchdog_timeout_s: float = 1.6,
        clock: callable = time.monotonic,
    ) -> None:
        self._backend = backend
        self.allow_guide_button = allow_guide_button
        self.watchdog_timeout_s = watchdog_timeout_s
        self._clock = clock
        self._estop_active = False
        self._paused = False
        self._last_command_ts: float = self._clock()
        self._last_applied_state: GamepadState = GamepadState()

    @property
    def estop_active(self) -> bool:
        return self._estop_active

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def last_applied_state(self) -> GamepadState:
        return self._last_applied_state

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

    async def set_state(self, state: GamepadState) -> None:
        if self._estop_active or self._paused:
            if not self._last_applied_state.is_neutral():
                await self.reset()
            return

        safe_state = self.sanitize(state)
        self._last_command_ts = self._clock()
        self._last_applied_state = safe_state
        await self._backend.set_state(safe_state)

    async def reset(self) -> None:
        neutral = GamepadState()
        # Fail-closed: only record the neutral state after the backend (and in the
        # browser backend, the in-page state readback) confirmed neutralization.
        await self._backend.reset()
        self._last_applied_state = neutral
        self._last_command_ts = self._clock()

    async def set_overlay(self, info: dict[str, str]) -> None:
        await self._backend.set_overlay(info)

    def latch_estop(self) -> None:
        """Synchronously latch E-STOP (pure state flip, no I/O) so a slow backend cannot delay it."""
        self._estop_active = True

    async def trigger_estop(self) -> None:
        """Activate emergency stop and immediately release all controller inputs."""
        self._estop_active = True
        await self.reset()

    def clear_estop(self) -> None:
        """Resume allowing commands after emergency stop."""
        self._estop_active = False
        self._last_command_ts = self._clock()

    async def set_paused(self, paused: bool) -> None:
        """Pause or resume AI output; pausing immediately centers the controller."""
        self._paused = paused
        if paused:
            await self.reset()
        else:
            self._last_command_ts = self._clock()

    async def check_watchdog(self) -> bool:
        """Neutralize controller if non-neutral inputs exceed watchdog_timeout_s.

        Returns True if the watchdog fired and reset the controller.
        """
        if self._last_applied_state.is_neutral():
            return False
        elapsed = self._clock() - self._last_command_ts
        if elapsed >= self.watchdog_timeout_s:
            await self.reset()
            return True
        return False
