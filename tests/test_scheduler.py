"""Unit tests for PreemptiveActionScheduler."""

from __future__ import annotations

import pytest

from xbox_ai_player.controller.safety import ControllerBackend, SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState


class RecordingBackend(ControllerBackend):
    def __init__(self) -> None:
        self.history: list[GamepadState] = []

    async def set_state(self, state: GamepadState) -> None:
        self.history.append(state)

    async def reset(self) -> None:
        self.history.append(GamepadState())


@pytest.mark.asyncio
async def test_scheduler_executes_sequence_and_neutralizes_when_done() -> None:
    now = 10.0
    backend = RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now)
    scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0, clock=lambda: now)

    plan = ActionPlan(
        tactic="move-and-attack",
        urgent=False,
        actions=[
            ActionStep(lx=1.0, duration_ms=200, note="run right"),
            ActionStep(buttons=["X"], duration_ms=100, note="slash"),
        ],
    )
    await scheduler.submit_plan(plan)

    # Tick 1 at t=10.0 -> step 1 starts
    await scheduler.step_once()
    assert backend.history[-1].lx == 1.0
    assert scheduler.recent_actions_summary == ["run right"]

    # Still within step 1 at t=10.15
    now = 10.15
    await scheduler.step_once()
    assert backend.history[-1].lx == 1.0

    # Step 1 ends at t=10.21 -> step 2 starts
    now = 10.21
    await scheduler.step_once()
    assert backend.history[-1].buttons == ["X"]
    assert backend.history[-1].lx == 0.0

    # Step 2 ends at t=10.35 -> returns to neutral
    now = 10.35
    await scheduler.step_once()
    assert backend.history[-1].is_neutral()


@pytest.mark.asyncio
async def test_scheduler_urgent_plan_preempts_immediately() -> None:
    now = 50.0
    backend = RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now)
    scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0, clock=lambda: now)

    normal_plan = ActionPlan(
        tactic="walk",
        urgent=False,
        actions=[ActionStep(ly=1.0, duration_ms=1000, note="walk forward")],
    )
    await scheduler.submit_plan(normal_plan)
    await scheduler.step_once()
    assert backend.history[-1].ly == 1.0

    # 100ms later, urgent dodge arrives -> must preempt immediately without waiting 900ms!
    now = 50.1
    urgent_dodge = ActionPlan(
        tactic="urgent-dodge",
        urgent=True,
        actions=[ActionStep(lx=-1.0, buttons=["B"], duration_ms=150, note="dodge left")],
    )
    await scheduler.submit_plan(urgent_dodge)
    assert backend.history[-1].lx == -1.0
    assert backend.history[-1].buttons == ["B"]
    assert scheduler.current_tactic == "urgent-dodge"
