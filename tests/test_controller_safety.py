"""Unit tests for GamepadState W3C mapping and SafetyGuard."""

from __future__ import annotations

import pytest

from xbox_ai_player.controller.safety import ControllerBackend, SafetyGuard
from xbox_ai_player.controller.types import ActionStep, GamepadState


class MemoryBackend(ControllerBackend):
    def __init__(self) -> None:
        self.states: list[GamepadState] = []
        self.reset_count: int = 0
        self.last_overlay: dict[str, str] = {}

    async def set_state(self, state: GamepadState) -> None:
        self.states.append(state)

    async def reset(self) -> None:
        self.reset_count += 1
        self.states.append(GamepadState())

    async def set_overlay(self, info: dict[str, str]) -> None:
        self.last_overlay = dict(info)


def test_gamepad_state_w3c_mapping_and_y_inversion() -> None:
    state = GamepadState(
        lx=1.5,          # clamped to +1.0
        ly=1.0,          # UP in AI coordinates -> -1.0 in W3C
        rx=-0.5,
        ry=-0.75,        # DOWN in AI coordinates -> +0.75 in W3C
        lt=0.8,
        rt=0.05,         # below pressed threshold (0.1), above touched (0.01)
        buttons=["a", "start", "r3", "dpad-up", "A"],
    )
    payload = state.to_w3c_payload()
    assert payload["axes"] == [1.0, -1.0, -0.5, 0.75]

    buttons = payload["buttons"]
    assert len(buttons) == 17
    assert buttons[0]["pressed"] is True       # A
    assert buttons[9]["pressed"] is True       # START -> MENU
    assert buttons[11]["pressed"] is True      # R3 -> RS
    assert buttons[12]["pressed"] is True      # DPAD_UP
    assert buttons[6] == {"pressed": True, "touched": True, "value": 0.8}
    assert buttons[7] == {"pressed": False, "touched": True, "value": 0.05}


def test_action_step_duration_and_clamping() -> None:
    short = ActionStep(duration_ms=5, lx=-9.0, rt=5.0)
    assert short.duration_ms == 40
    assert short.lx == -1.0
    assert short.rt == 1.0

    long_step = ActionStep(duration_ms=99999)
    assert long_step.duration_ms == 1500


@pytest.mark.asyncio
async def test_safety_guard_blocks_guide_and_enforces_watchdog() -> None:
    now = 100.0
    backend = MemoryBackend()
    guard = SafetyGuard(
        backend,
        allow_guide_button=False,
        watchdog_timeout_s=1.0,
        clock=lambda: now,
    )

    await guard.set_state(GamepadState(lx=0.7, buttons=["A", "GUIDE", "XBOX"]))
    assert backend.states[-1].buttons == ["A"]
    assert backend.states[-1].lx == 0.7

    # Before timeout -> watchdog should not fire
    now = 100.5
    assert await guard.check_watchdog() is False
    assert backend.reset_count == 0

    # After timeout -> watchdog neutralizes controller
    now = 101.2
    assert await guard.check_watchdog() is True
    assert backend.reset_count == 1
    assert guard.last_applied_state.is_neutral()


@pytest.mark.asyncio
async def test_safety_guard_estop_and_pause() -> None:
    backend = MemoryBackend()
    guard = SafetyGuard(backend)

    await guard.set_state(GamepadState(ly=1.0, buttons=["B"]))
    assert not guard.last_applied_state.is_neutral()

    await guard.set_paused(True)
    assert guard.last_applied_state.is_neutral()
    prev_len = len(backend.states)
    await guard.set_state(GamepadState(ly=1.0, buttons=["X"]))
    assert len(backend.states) == prev_len  # ignored while paused

    await guard.set_paused(False)
    await guard.set_state(GamepadState(ly=0.5))
    assert backend.states[-1].ly == 0.5

    await guard.trigger_estop()
    assert guard.estop_active is True
    assert guard.last_applied_state.is_neutral()
    prev_len = len(backend.states)
    await guard.set_state(GamepadState(lx=1.0))
    assert len(backend.states) == prev_len
