"""Phase 2.0A reliability regression tests.

Covers:
1. P0-01 Neutralization state verification (gamepad object missing / reset not actually neutral).
2. P0-02 E-STOP logical latch decoupled from blocked controller I/O.
3. P1-01 Cleanup failure keeps E-STOP latched and preserves the recovery error.
4. P1-02 Pause/Resume race during manual tap does not override concurrent resume.
5. P1-03 New plan does not extend the active step's decision deadline.
6. P2-01 Normally completed plans are not counted as expired.
7. Stale observations are rejected before execution.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from xbox_ai_player.capture.browser_capture import BrowserStreamSession
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import ControllerBackend, SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState
from xbox_ai_player.controller.web_gamepad import (
    GamepadControlError,
    GamepadVerificationError,
    WebGamepadBackend,
)
from xbox_ai_player.web.manager import NasServiceManager, NeutralizationError


class _RecordingBackend(ControllerBackend):
    def __init__(self) -> None:
        self.states: list[GamepadState] = []
        self.reset_count = 0
        self.overlays: list[dict[str, str]] = []
        self.non_neutral_event = asyncio.Event()

    async def set_state(self, state: GamepadState) -> None:
        self.states.append(state)
        if not state.is_neutral():
            self.non_neutral_event.set()

    async def reset(self) -> None:
        self.reset_count += 1
        self.states.append(GamepadState())

    async def set_overlay(self, info: dict[str, str]) -> None:
        self.overlays.append(dict(info))

    @property
    def non_neutral_states(self) -> list[GamepadState]:
        return [s for s in self.states if not s.is_neutral()]


class _BlockingWriteBackend(_RecordingBackend):
    """Simulates a controller backend whose write path stalls on slow I/O."""

    def __init__(self) -> None:
        super().__init__()
        self.write_started = asyncio.Event()

    async def set_state(self, state: GamepadState) -> None:
        if not state.is_neutral():
            self.write_started.set()
            await asyncio.sleep(30.0)
        await super().set_state(state)


class _FakePage:
    def __init__(self, *, closed: bool = False) -> None:
        self._closed = closed

    def is_closed(self) -> bool:
        return self._closed

    async def evaluate(self, _script: str, _arg: Any = None) -> Any:
        return None


class _FakeSession:
    def __init__(self, _config: AppConfig) -> None:
        self._page: _FakePage | None = None
        self.close_calls = 0

    @property
    def page(self) -> _FakePage:
        if self._page is None:
            raise RuntimeError("BrowserStreamSession has not been started yet.")
        return self._page

    @property
    def is_connected(self) -> bool:
        return self._page is not None and not self._page.is_closed()

    async def close(self) -> None:
        self.close_calls += 1
        self._page = None


class _CloseFailingSession(_FakeSession):
    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self.fail_close = True

    async def close(self) -> None:
        self.close_calls += 1
        if self.fail_close:
            raise OSError("browser context close failed")
        self._page = None


def _attach_manager(
    tmp_path: Path,
    backend: ControllerBackend,
    *,
    session: _FakeSession | None = None,
    page: _FakePage | None = None,
    **manager_kwargs: Any,
) -> tuple[NasServiceManager, _FakeSession]:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path, **manager_kwargs)
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0)
    if session is None:
        session = _FakeSession(cfg)
    session._page = page if page is not None else _FakePage()
    manager._session = session  # type: ignore[assignment]
    manager._backend = backend  # type: ignore[assignment]
    manager._safety = safety
    manager._scheduler = scheduler
    return manager, session


# ---------------------------------------------------------------------------
# P0-01: browser-side neutralization must be verified, not assumed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reset_fails_when_gamepad_object_missing(tmp_path: Path) -> None:
    cfg = AppConfig(
        browser_channel="chromium",
        profile_dir=tmp_path / "profile",
        headless=True,
        show_overlay_hud=False,
    )
    session = BrowserStreamSession(cfg)
    page = await session.start(url="about:blank")
    try:
        backend = WebGamepadBackend(page)
        safety = SafetyGuard(backend)
        await safety.set_state(GamepadState(lx=1.0, buttons=["A"]))
        assert not safety.last_applied_state.is_neutral()

        # Remove the injected virtual gamepad object from the page
        await page.evaluate("() => { window.__AI_GAMEPAD__ = undefined; }")

        with pytest.raises(GamepadControlError) as excinfo:
            await safety.reset()
        assert "not executed" in str(excinfo.value)
        assert "missing" in str(excinfo.value)
        # Fail-closed: SafetyGuard must NOT claim neutral state when unverified
        assert safety.last_applied_state.lx == 1.0
        assert safety.last_applied_state.buttons == ["A"]
    finally:
        await session.close()

    # A page that returns no state at all is also treated as unverified (never success)
    with pytest.raises(GamepadVerificationError):
        await WebGamepadBackend(_FakePage()).reset()


@pytest.mark.asyncio
async def test_reset_verifies_actual_neutral_state(tmp_path: Path) -> None:
    cfg = AppConfig(
        browser_channel="chromium",
        profile_dir=tmp_path / "profile",
        headless=True,
        show_overlay_hud=False,
    )
    session = BrowserStreamSession(cfg)
    page = await session.start(url="about:blank")
    try:
        backend = WebGamepadBackend(page)
        await backend.set_state(GamepadState(lx=0.9, ly=-0.4, rt=0.7, buttons=["A", "B"]))

        # Simulate a reset() command that "succeeds" (no exception) without actually neutralizing
        await page.evaluate(
            "() => { window.__AI_GAMEPAD_ORIG_RESET__ = window.__AI_GAMEPAD__.reset; "
            "window.__AI_GAMEPAD__.reset = () => {}; }"
        )
        with pytest.raises(GamepadVerificationError) as excinfo:
            await backend.reset()
        assert "unverified" in str(excinfo.value)
        still_live = await backend.read_state()
        assert still_live is not None
        assert still_live["axes"] != [0.0, 0.0, 0.0, 0.0]
        assert still_live["buttons"][0]["pressed"] is True

        # Real reset must confirm all axes centered and all buttons released
        await page.evaluate(
            "() => { window.__AI_GAMEPAD__.reset = window.__AI_GAMEPAD_ORIG_RESET__; }"
        )
        await backend.reset()
        neutral = await backend.read_state()
        assert neutral is not None
        assert neutral["axes"] == [0.0, 0.0, 0.0, 0.0]
        assert all(
            not b["pressed"] and not b["touched"] and b["value"] == 0.0
            for b in neutral["buttons"]
        )
        assert neutral["isNeutral"] is True
    finally:
        await session.close()


# ---------------------------------------------------------------------------
# P0-02: E-STOP latch must not wait behind ordinary control I/O
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_estop_latches_while_backend_write_blocked(tmp_path: Path) -> None:
    backend = _BlockingWriteBackend()
    manager, _session = _attach_manager(
        tmp_path,
        backend,
        estop_neutralize_timeout_s=0.5,
        in_flight_cancel_timeout_s=0.3,
    )

    # A normal control request is blocked inside the slow backend write while holding _control_lock
    tap_task = asyncio.create_task(manager.manual_tap("A", duration_ms=80))
    await asyncio.wait_for(backend.write_started.wait(), timeout=1.0)
    assert manager._control_lock.locked()

    estop_task = asyncio.create_task(manager.stop_bot(estop=True))
    await asyncio.sleep(0)
    # Logical latch must already be active even though controller I/O is still blocked
    assert manager.estop_active is True
    assert manager.get_status()["control_state"] == "E-STOP"

    st = await asyncio.wait_for(estop_task, timeout=2.0)
    assert st["estop"] is True
    assert st["control_state"] == "E-STOP"
    assert st["neutralization_confirmed"] is True
    assert st["estop_latch_latency_ms"] >= 0.0
    assert st["estop_neutralize_latency_ms"] >= 0.0
    assert st["last_error"] is None

    # In-flight old control task was cancelled and never applied a non-neutral state
    with pytest.raises(asyncio.CancelledError):
        await tap_task
    assert backend.reset_count >= 1
    assert backend.non_neutral_states == []


# ---------------------------------------------------------------------------
# P1-01: cleanup failure must keep E-STOP latched and preserve recovery error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_estop_reset_keeps_latched_on_cleanup_failure(tmp_path: Path) -> None:
    backend = _RecordingBackend()
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    session = _CloseFailingSession(cfg)
    manager, _session = _attach_manager(
        tmp_path,
        backend,
        session=session,
        page=_FakePage(closed=True),
    )
    assert manager.browser_connected is False

    st_estop = await manager.stop_bot(estop=True)
    assert st_estop["estop"] is True

    # Session close fails during recovery cleanup -> reset MUST keep latch and raise
    with pytest.raises(NeutralizationError) as excinfo:
        await manager.reset_estop()
    assert "cleanup failed" in str(excinfo.value)
    assert "browser context close failed" in str(excinfo.value)

    status = manager.get_status()
    assert status["estop"] is True
    assert status["neutralization_confirmed"] is False
    assert "session_close" in (status["last_error"] or "")
    assert "OSError" in (status["last_error"] or "")

    # Error must stay visible while recovery keeps failing
    with pytest.raises(NeutralizationError):
        await manager.reset_estop()
    assert manager.estop_active is True
    assert "session_close" in (manager.get_status()["last_error"] or "")

    # Once browser close succeeds, explicit reset confirms neutralization and unlocks
    session.fail_close = False
    st_ok = await manager.reset_estop()
    assert st_ok["estop"] is False
    assert st_ok["neutralization_confirmed"] is True
    assert st_ok["last_error"] is None


# ---------------------------------------------------------------------------
# P1-02: manual tap while paused must not override a concurrent Resume
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manual_tap_does_not_override_concurrent_resume(tmp_path: Path) -> None:
    backend = _RecordingBackend()
    manager, _session = _attach_manager(tmp_path, backend)

    await manager.set_paused(True)
    assert manager.get_status()["paused"] is True
    assert manager._safety is not None and manager._safety.paused is True

    tap_task = asyncio.create_task(manager.manual_tap("A", duration_ms=120))
    await asyncio.wait_for(backend.non_neutral_event.wait(), timeout=1.0)

    # User clicks Resume while the tap is still in its hold window
    st_resume = await manager.set_paused(False)
    assert st_resume["paused"] is False

    res = await asyncio.wait_for(tap_task, timeout=2.0)
    assert res == {"ok": True, "button": "A"}

    # Tap completion must NOT re-pause the controller over the user's Resume
    assert manager._comms.paused is False
    assert manager._safety is not None and manager._safety.paused is False
    status = manager.get_status()
    assert status["paused"] is False
    assert status["control_state"] == "STOPPED"


# ---------------------------------------------------------------------------
# P1-03 / P2-01 / stale observations: scheduler deadlines & expiry accounting
# ---------------------------------------------------------------------------


def _make_clocked_scheduler(now_box: list[float], *, ttl: float | None) -> tuple[
    PreemptiveActionScheduler, _RecordingBackend, SafetyGuard
]:
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=ttl,
        clock=lambda: now_box[0],
    )
    return scheduler, backend, safety


@pytest.mark.asyncio
async def test_new_plan_does_not_extend_active_step_deadline() -> None:
    now_box = [10.0]
    scheduler, backend, _safety = _make_clocked_scheduler(now_box, ttl=0.3)

    plan_a = ActionPlan(
        tactic="plan-a",
        urgent=True,
        actions=[ActionStep(lx=1.0, duration_ms=1000, note="right")],
    )
    await scheduler.submit_plan(plan_a)
    assert backend.states[-1].lx == 1.0
    assert scheduler.active_step_decision_deadline_ts == pytest.approx(10.3)

    now_box[0] = 10.25
    await scheduler.step_once()
    assert backend.states[-1].lx == 1.0

    # Non-urgent Plan B arrives at 250ms; it replaces future actions only
    plan_b = ActionPlan(
        tactic="plan-b",
        urgent=False,
        actions=[ActionStep(lx=-1.0, duration_ms=100, note="left")],
    )
    await scheduler.submit_plan(plan_b)
    # Plan A's active step keeps its own 300ms deadline (NOT 10.25 + 0.3 = 10.55)
    assert scheduler.active_step_decision_deadline_ts == pytest.approx(10.3)

    # At 350ms Plan A's original deadline has passed -> lx must no longer be 1.0
    now_box[0] = 10.35
    await scheduler.step_once()
    assert backend.states[-1].lx != 1.0
    assert scheduler.expired_plan_count == 1
    # Plan B is still within its own deadline (10.55) and now runs
    assert backend.states[-1].lx == -1.0


@pytest.mark.asyncio
async def test_completed_plan_not_counted_as_expired() -> None:
    now_box = [20.0]
    scheduler, backend, _safety = _make_clocked_scheduler(now_box, ttl=0.3)

    await scheduler.submit_plan(
        ActionPlan(
            tactic="quick-tap",
            urgent=False,
            actions=[ActionStep(lx=1.0, duration_ms=100, note="tap")],
        )
    )
    await scheduler.step_once()  # t=20.0 starts step (ends at 20.1)
    assert backend.states[-1].lx == 1.0

    now_box[0] = 20.15
    await scheduler.step_once()  # completes normally -> idle -> neutral
    assert backend.states[-1].is_neutral()

    # Idle ticks past the old decision deadline must NOT count as an expired plan
    now_box[0] = 20.5
    await scheduler.step_once()
    now_box[0] = 20.9
    await scheduler.step_once()

    assert scheduler.expired_plan_count == 0
    assert scheduler.queue_length == 0
    assert backend.states[-1].is_neutral()


@pytest.mark.asyncio
async def test_stale_observation_rejected_before_execution() -> None:
    now_box = [30.0]
    scheduler, backend, _safety = _make_clocked_scheduler(now_box, ttl=0.3)

    # Decision carries an observation timestamp already older than ttl at submission time
    stale_plan = ActionPlan(
        tactic="stale-observed",
        urgent=True,
        actions=[ActionStep(lx=1.0, buttons=["A"], duration_ms=200)],
        observed_at=29.0,
    )
    accepted = await scheduler.submit_plan(stale_plan)
    assert accepted is False
    assert scheduler.queue_length == 0
    assert scheduler.expired_plan_count == 1
    await scheduler.step_once()
    assert backend.states == []

    # Same protection via explicit observed_ts argument (async decision pipeline)
    accepted2 = await scheduler.submit_plan(
        ActionPlan(
            tactic="stale-explicit",
            urgent=True,
            actions=[ActionStep(lx=-1.0, duration_ms=200)],
        ),
        observed_ts=29.5,
    )
    assert accepted2 is False
    await scheduler.step_once()
    assert backend.states == []
    assert scheduler.expired_plan_count == 2

    # A fresh observation within ttl executes normally
    accepted3 = await scheduler.submit_plan(
        ActionPlan(
            tactic="fresh-observed",
            urgent=True,
            actions=[ActionStep(lx=-1.0, duration_ms=100)],
        ),
        observed_ts=29.9,
    )
    assert accepted3 is True
    assert backend.states[-1].lx == -1.0
