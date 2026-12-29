"""Phase 2.0A/2.0B audit gap regression tests (review email 2026-12-29).

Covers the gaps found while auditing commit 422793f against the 8-item Phase
2.0A checklist and the Phase 2.0B metric requirements:
1. SafetyGuard applied-state success ordering, UNKNOWN state, limited backoff
   retries, serialized I/O with timeout, and late-write neutralization.
2. Scheduler write/neutralization failure handling, fault recording, safe loop
   exit + restart without replaying old plans.
3. WebGamepad reset verification of connected object/axes/buttons + HTTP 503.
4. Manager synchronous generation invalidation during blocked control I/O.
5. Pause/Resume/Start generation bumps, pre-pause decisions invalidated after
   resume, overlapping Pause/Resume click convergence.
6. Cleanup failure preserving errors and keeping E-STOP latched when both old
   session invalidation and neutralization cannot be confirmed.
7. Independent active/pending deadlines and normal completion cleanup.
8. Phase 2.0B new metrics/counters/KPIs, clock source, summary CSV, event-loop
   lag, watchdog triggers, scheduler exit, OCR cache false hits.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from xbox_ai_player.bots import brotato_ocr as brotato_ocr_mod
from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot
from xbox_ai_player.bots.brotato_ocr import BrotatoOcrReader
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import (
    ControllerBackend,
    ControllerCommunicationError,
    SafetyGuard,
)
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState
from xbox_ai_player.controller.web_gamepad import (
    GamepadVerificationError,
    WebGamepadBackend,
)
from xbox_ai_player.metrics import (
    COUNTER_METRICS,
    KPI_SPECS,
    TIMELINE_CSV_FIELDS,
    TIMING_METRICS,
    PerformanceMonitor,
    PipelineContext,
    PipelineTimelineRecord,
)
from xbox_ai_player.web.manager import NasServiceManager, NeutralizationError
from xbox_ai_player.web.server import create_app


class _RecordingBackend(ControllerBackend):
    def __init__(self) -> None:
        self.states: list[GamepadState] = []
        self.reset_count = 0
        self.overlays: list[dict[str, str]] = []

    async def set_state(self, state: GamepadState) -> None:
        self.states.append(state)

    async def reset(self) -> None:
        self.reset_count += 1
        self.states.append(GamepadState())

    async def set_overlay(self, info: dict[str, str]) -> None:
        self.overlays.append(dict(info))

    @property
    def non_neutral_states(self) -> list[GamepadState]:
        return [s for s in self.states if not s.is_neutral()]


class _FakePage:
    def __init__(self, *, closed: bool = False, reset_result: Any = None) -> None:
        self._closed = closed
        self._reset_result = reset_result

    def is_closed(self) -> bool:
        return self._closed

    async def evaluate(self, script: str, arg: Any = None) -> Any:
        if "pad.setState(payload)" in script or "pad.connect()" in script or "pad.heartbeat()" in script:
            return True
        if "pad.reset()" in script and "getState" in script:
            return self._reset_result
        if "setOverlay" in script or "getState()" in script:
            return None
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
    safety_kwargs: dict[str, Any] | None = None,
    manager_kwargs: dict[str, Any] | None = None,
) -> tuple[NasServiceManager, _FakeSession, PreemptiveActionScheduler]:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(
        cfg, vnc_port=0, custom_bots_dir=tmp_path, **(manager_kwargs or {})
    )
    safety = SafetyGuard(backend, **(safety_kwargs or {}))
    scheduler = PreemptiveActionScheduler(
        safety, tick_hz=60.0, monitor=manager._metrics
    )
    if session is None:
        session = _FakeSession(cfg)
    session._page = page if page is not None else _FakePage()
    manager._session = session  # type: ignore[assignment]
    manager._backend = backend  # type: ignore[assignment]
    manager._safety = safety
    manager._scheduler = scheduler
    return manager, session, scheduler


# ---------------------------------------------------------------------------
# 1. SafetyGuard: success-ordered applied state, UNKNOWN, retry, serialized I/O
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_safety_set_state_failure_marks_unknown_and_never_skips_reset() -> None:
    class _FailWriteBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.fail = True

        async def set_state(self, state: GamepadState) -> None:
            if self.fail:
                raise RuntimeError("controller pipe broken")
            await super().set_state(state)

    backend = _FailWriteBackend()
    safety = SafetyGuard(backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0)
    with pytest.raises(RuntimeError, match="controller pipe broken"):
        await safety.set_state(GamepadState(lx=1.0, buttons=["A"]))

    # Failed write must NOT be recorded as applied, and state is UNKNOWN.
    assert safety.last_applied_state.is_neutral()
    assert safety.applied_state_unknown is True
    assert safety.is_confirmed_neutral is False
    assert backend.reset_count == 0

    # Even though the cached state looks neutral, UNKNOWN must force a reset
    # instead of falsely skipping neutralization.
    safety.latch_estop()
    await safety.set_state(GamepadState(lx=0.5))
    assert backend.reset_count == 1
    assert safety.applied_state_unknown is False
    assert safety.is_confirmed_neutral is True


@pytest.mark.asyncio
async def test_safety_neutralize_unknown_state_and_limited_backoff_retry() -> None:
    class _FlakyResetBackend(_RecordingBackend):
        def __init__(self, fail_times: int) -> None:
            super().__init__()
            self.fail_times = fail_times
            self.reset_calls = 0

        async def reset(self) -> None:
            self.reset_calls += 1
            if self.reset_calls <= self.fail_times:
                raise OSError("reset io error")
            await super().reset()

    # Transient failures recover after bounded retries; E-STOP stays latched.
    backend = _FlakyResetBackend(fail_times=2)
    safety = SafetyGuard(
        backend,
        comm_retry_attempts=2,
        comm_retry_base_delay_s=0.001,
        comm_retry_max_delay_s=0.002,
    )
    await safety.trigger_estop()
    assert backend.reset_calls == 3
    assert safety.estop_active is True
    assert safety.is_confirmed_neutral is True
    assert safety.applied_state_unknown is False

    # Persistent failures stop after 1 + comm_retry_attempts attempts, keep
    # E-STOP latched and leave the state explicitly UNKNOWN.
    backend2 = _FlakyResetBackend(fail_times=99)
    safety2 = SafetyGuard(
        backend2,
        comm_retry_attempts=2,
        comm_retry_base_delay_s=0.0,
        comm_retry_max_delay_s=0.0,
    )
    with pytest.raises(OSError, match="reset io error"):
        await safety2.trigger_estop()
    assert backend2.reset_calls == 3
    assert safety2.estop_active is True
    assert safety2.applied_state_unknown is True
    assert safety2.is_confirmed_neutral is False


@pytest.mark.asyncio
async def test_safety_io_timeout_marks_unknown_and_serializes_backend_writes() -> None:
    class _HangingBackend(_RecordingBackend):
        async def set_state(self, state: GamepadState) -> None:
            await asyncio.sleep(5.0)

    backend = _HangingBackend()
    safety = SafetyGuard(
        backend, io_timeout_s=0.05, comm_retry_attempts=0, comm_retry_base_delay_s=0.0
    )
    started = asyncio.get_running_loop().time()
    with pytest.raises(ControllerCommunicationError, match="timed out"):
        await safety.set_state(GamepadState(lx=1.0))
    assert asyncio.get_running_loop().time() - started < 1.0
    assert safety.applied_state_unknown is True
    assert safety.is_confirmed_neutral is False
    assert backend.non_neutral_states == []

    class _OrderedBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[str] = []
            self.write_started = asyncio.Event()
            self.gate = asyncio.Event()

        async def set_state(self, state: GamepadState) -> None:
            self.events.append("write_start")
            self.write_started.set()
            await self.gate.wait()
            self.events.append("write_end")
            await super().set_state(state)

        async def reset(self) -> None:
            self.events.append("reset_start")
            await asyncio.sleep(0)
            self.events.append("reset_end")
            await super().reset()

    ordered = _OrderedBackend()
    safety2 = SafetyGuard(ordered)
    write_task = asyncio.create_task(safety2.set_state(GamepadState(lx=1.0)))
    await asyncio.wait_for(ordered.write_started.wait(), timeout=1.0)
    reset_task = asyncio.create_task(safety2.reset())
    await asyncio.sleep(0)
    # reset must wait behind the in-flight backend write (serialized I/O).
    assert ordered.events == ["write_start"]
    ordered.gate.set()
    await write_task
    await reset_task
    assert ordered.events == ["write_start", "write_end", "reset_start", "reset_end"]
    assert safety2.is_confirmed_neutral is True


@pytest.mark.asyncio
async def test_safety_late_write_after_estop_latch_is_immediately_neutralized() -> None:
    class _GatedWriteBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.write_started = asyncio.Event()
            self.gate = asyncio.Event()

        async def set_state(self, state: GamepadState) -> None:
            self.write_started.set()
            await self.gate.wait()
            await super().set_state(state)

    backend = _GatedWriteBackend()
    safety = SafetyGuard(backend)
    write_task = asyncio.create_task(safety.set_state(GamepadState(lx=1.0, buttons=["A"])))
    await asyncio.wait_for(backend.write_started.wait(), timeout=1.0)
    # E-STOP latches while the old write is still in flight.
    safety.latch_estop()
    backend.gate.set()
    await write_task
    # Late write completed after latch -> guard must immediately re-neutralize.
    assert backend.reset_count >= 1
    assert backend.states[-1].is_neutral()
    assert safety.is_confirmed_neutral is True
    assert safety.estop_active is True


@pytest.mark.asyncio
async def test_scheduler_write_gated_by_late_estop_is_not_counted_as_applied() -> None:
    class _GatedWriteBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.write_started = asyncio.Event()
            self.gate = asyncio.Event()

        async def set_state(self, state: GamepadState) -> None:
            if not state.is_neutral():
                self.write_started.set()
                await self.gate.wait()
            await super().set_state(state)

    backend = _GatedWriteBackend()
    monitor = PerformanceMonitor()
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(
        safety, decision_timeout_s=1.0, monitor=monitor
    )
    pipeline = PipelineContext(
        frame_id=3,
        decision_id=4,
        control_generation=1,
        session_generation=1,
        t0_ts=safety._clock() - 0.01,
        t1_ts=safety._clock() - 0.009,
        t2_ts=safety._clock() - 0.008,
        t3_ts=safety._clock() - 0.001,
        capture_ms=1.0,
        vision_ms=2.0,
        decision_ms=1.0,
    )
    submit_task = asyncio.create_task(
        scheduler.submit_plan(
            ActionPlan(
                tactic="gated",
                urgent=True,
                actions=[ActionStep(lx=1.0, duration_ms=100)],
            ),
            pipeline=pipeline,
        )
    )
    await asyncio.wait_for(backend.write_started.wait(), timeout=1.0)
    safety.latch_estop()
    backend.gate.set()
    accepted = await asyncio.wait_for(submit_task, timeout=2.0)
    assert accepted is False
    assert scheduler.queue_length == 0
    records = monitor.timeline_records()
    assert records[-1]["action_applied"] is False
    assert records[-1]["drop_reason"] == "gated_during_dispatch"
    assert backend.reset_count >= 1
    assert backend.states[-1].is_neutral()
    assert safety.is_confirmed_neutral is True


# ---------------------------------------------------------------------------
# 2. Scheduler: write/fallback-neutralize failures, fault record, safe restart
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_write_failure_clears_plan_and_records_fault() -> None:
    class _FaultBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.fail_set = True

        async def set_state(self, state: GamepadState) -> None:
            if self.fail_set and not state.is_neutral():
                raise RuntimeError("dispatch write failed")
            await super().set_state(state)

    backend = _FaultBackend()
    monitor = PerformanceMonitor()
    safety = SafetyGuard(
        backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0
    )
    scheduler = PreemptiveActionScheduler(
        safety, decision_timeout_s=1.0, monitor=monitor
    )
    pipeline = PipelineContext(
        frame_id=1,
        decision_id=2,
        control_generation=1,
        session_generation=1,
        t0_ts=safety._clock() - 0.01,
        t1_ts=safety._clock() - 0.009,
        t2_ts=safety._clock() - 0.008,
        t3_ts=safety._clock() - 0.001,
        capture_ms=1.0,
        vision_ms=2.0,
        decision_ms=1.0,
        ocr_ms=3.5,
    )
    accepted = await scheduler.submit_plan(
        ActionPlan(
            tactic="failing",
            urgent=True,
            actions=[ActionStep(lx=1.0, duration_ms=100)],
        ),
        pipeline=pipeline,
    )
    assert accepted is False
    assert scheduler.queue_length == 0
    assert scheduler.active_step_decision_deadline_ts is None
    assert scheduler.dispatch_failure_count == 1
    assert scheduler.fault_count >= 1
    assert "dispatch" in (scheduler.last_fault or "")
    assert "dispatch write failed" in (scheduler.last_fault or "")
    assert backend.non_neutral_states == []
    assert backend.reset_count >= 1

    records = monitor.timeline_records()
    assert len(records) == 1
    assert records[0]["action_applied"] is False
    assert records[0]["drop_reason"].startswith("dispatch_failed:")
    assert records[0]["ocr_ms"] == pytest.approx(3.5)

    # Backend recovery allows a fresh plan to execute normally.
    backend.fail_set = False
    ok = await scheduler.submit_plan(
        ActionPlan(
            tactic="recovered",
            urgent=True,
            actions=[ActionStep(lx=-0.5, duration_ms=100)],
        )
    )
    assert ok is True
    assert backend.states[-1].lx == -0.5


@pytest.mark.asyncio
async def test_scheduler_loop_exits_on_repeated_failures_and_restarts_cleanly() -> None:
    class _BothFailBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.fail_set = True
            self.fail_reset = True

        async def set_state(self, state: GamepadState) -> None:
            if self.fail_set and not state.is_neutral():
                raise RuntimeError("set_state broken")
            await super().set_state(state)

        async def reset(self) -> None:
            if self.fail_reset:
                raise OSError("reset broken")
            await super().reset()

    backend = _BothFailBackend()
    monitor = PerformanceMonitor()
    safety = SafetyGuard(backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0)
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=100.0,
        decision_timeout_s=5.0,
        monitor=monitor,
        max_consecutive_failures=2,
    )
    await scheduler.start()
    try:
        accepted = await scheduler.submit_plan(
            ActionPlan(
                tactic="doomed",
                urgent=True,
                actions=[ActionStep(lx=0.9, duration_ms=500)],
            )
        )
        assert accepted is False
        assert scheduler.queue_length == 0

        deadline = asyncio.get_running_loop().time() + 1.5
        while scheduler.running and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        assert scheduler.running is False
        assert scheduler.exit_count == 1
        assert scheduler.queue_length == 0
        assert scheduler.last_fault is not None
        assert "scheduler_exit" in scheduler.last_fault
        assert scheduler.neutralize_failure_count >= 2
        snap = monitor.snapshot()
        assert snap["counters"]["scheduler_exit_count"] >= 1
        assert snap["counters"]["neutralize_failure_count"] >= 2
        assert backend.non_neutral_states == []

        # Safe restart: running flag synchronized, old plan is NOT replayed.
        backend.fail_set = False
        backend.fail_reset = False
        await scheduler.start()
        await asyncio.sleep(0.05)
        assert scheduler.running is True
        assert backend.non_neutral_states == []
        assert scheduler.queue_length == 0

        fresh = await scheduler.submit_plan(
            ActionPlan(
                tactic="fresh",
                urgent=True,
                actions=[ActionStep(lx=-0.75, duration_ms=100)],
            )
        )
        assert fresh is True
        assert backend.non_neutral_states[-1].lx == -0.75
    finally:
        await scheduler.stop()
    assert scheduler.running is False
    assert scheduler.exit_count >= 2


# ---------------------------------------------------------------------------
# 3. WebGamepad reset verification: object/connected/axes/buttons + 503 reason
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reset_rejects_disconnected_gamepad_and_manager_returns_503(tmp_path: Path) -> None:
    disconnected_result = {
        "executed": True,
        # Even if a page claims verified=True, Python independently requires connected=True.
        "verified": True,
        "object_present": True,
        "axes": [0.0, 0.0, 0.0, 0.0],
        "axes_neutral": True,
        "buttons_neutral": True,
        "pressed_buttons": [],
        "nonzero_buttons": [],
        "connected": False,
    }
    page = _FakePage(reset_result=disconnected_result)
    backend = WebGamepadBackend(page)
    with pytest.raises(GamepadVerificationError) as excinfo:
        await backend.reset()
    msg = str(excinfo.value)
    assert "unverified" in msg
    assert "connected=False" in msg

    cfg = AppConfig(
        profile_dir=tmp_path / "profile",
        headless=True,
        browser_channel="chromium",
        show_overlay_hud=False,
    )
    manager = NasServiceManager(
        cfg,
        vnc_port=0,
        custom_bots_dir=tmp_path,
        estop_neutralize_timeout_s=0.5,
    )
    safety = SafetyGuard(backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0)
    scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0)
    session = _FakeSession(cfg)
    session._page = page
    manager._session = session  # type: ignore[assignment]
    manager._backend = backend  # type: ignore[assignment]
    manager._safety = safety
    manager._scheduler = scheduler

    st = await manager.stop_bot(estop=True)
    assert st["estop"] is True
    assert st["neutralization_confirmed"] is False

    app = create_app(manager, auto_open_browser=False)
    with TestClient(app) as client:
        r_503 = client.post("/api/estop/reset")
        assert r_503.status_code == 503
        detail = r_503.json()["detail"]
        assert "unverified" in detail
        assert "connected=False" in detail
        st_api = client.get("/api/status").json()
        assert st_api["estop"] is True
        assert st_api["neutralization_confirmed"] is False


# ---------------------------------------------------------------------------
# 4. Manager: generation invalidation without waiting for control I/O
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_normal_stop_invalidates_generation_while_write_blocked(tmp_path: Path) -> None:
    class _BlockingWriteBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.write_started = asyncio.Event()

        async def set_state(self, state: GamepadState) -> None:
            if not state.is_neutral():
                self.write_started.set()
                await asyncio.sleep(30.0)
            await super().set_state(state)

    backend = _BlockingWriteBackend()
    manager, _session, _scheduler = _attach_manager(
        tmp_path,
        backend,
        manager_kwargs={
            "estop_neutralize_timeout_s": 0.5,
            "in_flight_cancel_timeout_s": 0.3,
        },
    )
    tap_task = asyncio.create_task(manager.manual_tap("A", duration_ms=80))
    await asyncio.wait_for(backend.write_started.wait(), timeout=1.0)
    assert manager._control_lock.locked()
    old_gen = manager._control_generation

    stop_task = asyncio.create_task(manager.stop_bot(estop=False))
    await asyncio.sleep(0)
    # Generation invalidation must be synchronous (not waiting for control I/O).
    assert manager._control_generation > old_gen
    assert manager.bot_running is False
    stop_status = await asyncio.wait_for(stop_task, timeout=2.0)
    assert stop_status["estop"] is False
    assert stop_status["neutralization_confirmed"] is True
    with pytest.raises(asyncio.CancelledError):
        await tap_task
    assert backend.reset_count >= 1
    assert backend.non_neutral_states == []


@pytest.mark.asyncio
async def test_late_cancelled_old_write_is_neutralized_after_estop(tmp_path: Path) -> None:
    class _LateApplyBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.write_started = asyncio.Event()
            self.events: list[str] = []

        async def set_state(self, state: GamepadState) -> None:
            if state.is_neutral():
                await super().set_state(state)
                return
            self.events.append("write_start")
            self.write_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                # Simulate an old instruction landing late during cancellation.
                self.events.append("late_apply")
                await super().set_state(state)
                raise

        async def reset(self) -> None:
            self.events.append("reset")
            await super().reset()

    backend = _LateApplyBackend()
    manager, _session, _scheduler = _attach_manager(
        tmp_path,
        backend,
        manager_kwargs={
            "estop_neutralize_timeout_s": 0.5,
            "in_flight_cancel_timeout_s": 0.3,
        },
    )
    tap_task = asyncio.create_task(manager.manual_tap("A", duration_ms=80))
    await asyncio.wait_for(backend.write_started.wait(), timeout=1.0)
    st = await manager.stop_bot(estop=True)
    assert st["estop"] is True
    assert st["neutralization_confirmed"] is True
    with pytest.raises(asyncio.CancelledError):
        await tap_task
    # The late old write happened while cancelling, and the reset MUST come after it.
    assert "late_apply" in backend.events
    assert backend.events[-1] == "reset"
    assert backend.states[-1].is_neutral()
    assert manager._safety is not None and manager._safety.is_confirmed_neutral


# ---------------------------------------------------------------------------
# 5. Pause / Resume / Start generation, pre-pause decision invalidation, overlap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pause_and_resume_advance_generation_and_invalidate_pre_pause_decision(
    tmp_path: Path,
) -> None:
    backend = _RecordingBackend()
    manager, _session, _scheduler = _attach_manager(tmp_path, backend)
    old_gen = manager._control_generation
    sess_gen = manager._session_generation

    st_pause = await manager.set_paused(True)
    gen_after_pause = st_pause["control_generation"]
    assert gen_after_pause > old_gen
    assert st_pause["paused"] is True

    st_resume = await manager.set_paused(False)
    assert st_resume["control_generation"] > gen_after_pause
    assert st_resume["paused"] is False

    # A decision produced before Pause must be rejected after Resume.
    accepted = await manager.submit_decision(
        ActionPlan(
            tactic="pre-pause",
            urgent=True,
            actions=[ActionStep(lx=1.0, duration_ms=200)],
        ),
        expected_generation=old_gen,
        expected_session_generation=sess_gen,
    )
    assert accepted is False
    assert manager.get_status()["stale_decision_drops"] == 1
    assert backend.non_neutral_states == []


@pytest.mark.asyncio
async def test_start_advances_generation_and_invalidates_prior_decision(tmp_path: Path) -> None:
    backend = _RecordingBackend()
    manager, _session, _scheduler = _attach_manager(tmp_path, backend)
    old_gen = manager._control_generation
    sess_gen = manager._session_generation
    try:
        st = await manager.start_bot(loop_hz=10.0)
        assert st["control_generation"] > old_gen
        assert st["bot_running"] is True

        accepted = await manager.submit_decision(
            ActionPlan(
                tactic="pre-start",
                urgent=True,
                actions=[ActionStep(lx=1.0, duration_ms=200)],
            ),
            expected_generation=old_gen,
            expected_session_generation=sess_gen,
        )
        assert accepted is False
        assert backend.non_neutral_states == []
    finally:
        await manager.stop_bot(estop=False)


@pytest.mark.asyncio
async def test_overlapping_pause_resume_clicks_converge_to_latest_intent(tmp_path: Path) -> None:
    class _SlowResetBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.reset_entered = asyncio.Event()
            self.gate = asyncio.Event()
            self.block_first = True

        async def reset(self) -> None:
            if self.block_first:
                self.block_first = False
                self.reset_entered.set()
                await self.gate.wait()
            await super().reset()

    backend = _SlowResetBackend()
    manager, _session, _scheduler = _attach_manager(
        tmp_path,
        backend,
        safety_kwargs={"comm_retry_attempts": 0, "comm_retry_base_delay_s": 0.0},
    )
    pause1 = asyncio.create_task(manager.set_paused(True))
    await asyncio.wait_for(backend.reset_entered.wait(), timeout=1.0)
    resume = asyncio.create_task(manager.set_paused(False))
    await asyncio.sleep(0)
    pause2 = asyncio.create_task(manager.set_paused(True))
    await asyncio.sleep(0)
    backend.gate.set()
    await asyncio.wait_for(asyncio.gather(pause1, resume, pause2), timeout=2.0)

    # Latest click is Pause -> intermediate Resume must not win the race.
    status = manager.get_status()
    assert status["paused"] is True
    assert status["control_state"] == "PAUSED"
    assert manager._safety is not None and manager._safety.paused is True
    # Only the applied intents (pause1 and latest pause2) bumped pause_epoch.
    assert status["pause_epoch"] == 2


# ---------------------------------------------------------------------------
# 6. Cleanup + neutralization both unconfirmed -> latch stays + errors kept
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_estop_reset_keeps_latched_when_cleanup_and_neutralize_both_fail(
    tmp_path: Path,
) -> None:
    class _FailResetBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.fail_reset = True

        async def reset(self) -> None:
            if self.fail_reset:
                raise RuntimeError("backend reset io error")
            await super().reset()

    backend = _FailResetBackend()
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    session = _CloseFailingSession(cfg)
    manager, _session, _scheduler = _attach_manager(
        tmp_path,
        backend,
        session=session,
        page=_FakePage(closed=True),
        safety_kwargs={"comm_retry_attempts": 0, "comm_retry_base_delay_s": 0.0},
    )
    assert manager.browser_connected is False
    st = await manager.stop_bot(estop=True)
    assert st["estop"] is True
    assert st["neutralization_confirmed"] is False

    with pytest.raises(NeutralizationError) as excinfo:
        await manager.reset_estop()
    msg = str(excinfo.value)
    assert "cleanup failed" in msg
    assert "scheduler_stop" in msg and "session_close" in msg
    status = manager.get_status()
    assert status["estop"] is True
    assert status["neutralization_confirmed"] is False
    assert "session_close" in (status["last_error"] or "")
    assert "OSError" in (status["last_error"] or "")

    # Repeated reset keeps latch and preserves the failure details.
    with pytest.raises(NeutralizationError):
        await manager.reset_estop()
    assert manager.estop_active is True
    assert "session_close" in (manager.get_status()["last_error"] or "")

    # Recovery: both session close and controller reset succeed -> unlock allowed.
    backend.fail_reset = False
    session.fail_close = False
    st_ok = await manager.reset_estop()
    assert st_ok["estop"] is False
    assert st_ok["neutralization_confirmed"] is True


# ---------------------------------------------------------------------------
# 7/8. Independent deadlines & normal completion cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_normal_completion_clears_active_deadline_without_counting() -> None:
    now_box = [10.0]
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=0.3,
        clock=lambda: now_box[0],
    )
    await scheduler.submit_plan(
        ActionPlan(
            tactic="short",
            urgent=True,
            actions=[ActionStep(lx=0.5, duration_ms=100)],
        )
    )
    assert scheduler.active_step_decision_deadline_ts == pytest.approx(10.3)
    now_box[0] = 10.15
    await scheduler.step_once()
    assert scheduler.active_step_decision_deadline_ts is None
    assert scheduler.pending_plan_decision_deadline_ts is None
    assert scheduler.expired_plan_count == 0
    assert scheduler.incorrect_expiration_count == 0
    assert backend.states[-1].is_neutral()


# ---------------------------------------------------------------------------
# Phase 2.0B: new metrics, counters, KPIs, clock source, summary CSV, OCR cache
# ---------------------------------------------------------------------------


def test_new_metrics_counters_kpis_summary_csv_and_clock_sources() -> None:
    for name in (
        "event_loop_lag_ms",
        "frame_age_ms",
        "bot_loop_hz",
        "scheduler_tick_hz",
        "browser_apply_latency_ms",
    ):
        assert name in TIMING_METRICS
    for name in (
        "ocr_cache_false_hit_count",
        "neutralize_failure_count",
        "scheduler_exit_count",
        "watchdog_trigger_count",
    ):
        assert name in COUNTER_METRICS

    monitor = PerformanceMonitor()
    for value in (10.0, 12.0, 14.0, 16.0):
        monitor.record_sample("event_loop_lag_ms", value)
    monitor.record_sample("bot_loop_hz", 25.0)
    monitor.record_sample("scheduler_tick_hz", 60.0)
    snap = monitor.snapshot()
    assert "monotonic" in snap["clock_sources"]
    assert "wall" in snap["clock_sources"]
    for name in TIMING_METRICS:
        for stat in ("avg", "p50", "p95", "p99"):
            assert stat in snap["metrics"][name]
    assert snap["metrics"]["event_loop_lag_ms"]["p50"] == pytest.approx(13.0)
    assert snap["counters"]["watchdog_trigger_count"] == 0

    kpi_specs = {spec["key"]: spec for spec in KPI_SPECS}
    assert kpi_specs["bot_loop_hz"]["metric"] == "bot_loop_hz"
    assert kpi_specs["bot_loop_hz"]["target"] == 25.0
    assert kpi_specs["bot_loop_hz"]["op"] == ">="
    assert kpi_specs["scheduler_tick_hz"]["metric"] == "scheduler_tick_hz"
    assert kpi_specs["scheduler_tick_hz"]["target"] == 60.0
    assert kpi_specs["scheduler_tick_hz"]["op"] == ">="
    assert snap["kpis"]["bot_loop_hz"]["status"] == "pass"
    assert snap["kpis"]["scheduler_tick_hz"]["status"] == "pass"

    summary = monitor.summary_csv()
    lines = summary.strip().splitlines()
    header = lines[0].split(",")
    for col in ("metric", "count", "avg", "p50", "p95", "p99"):
        assert col in header
    row = dict(zip(header, next(line for line in lines[1:] if line.startswith("event_loop_lag_ms,")).split(",")))
    assert row["p50"] == "13.0"
    assert row["p95"] == "15.7"


@pytest.mark.asyncio
async def test_timeline_includes_ocr_browser_apply_frame_age_clock_source_and_summary_endpoint(
    tmp_path: Path,
) -> None:
    now_box = [10.0]
    monitor = PerformanceMonitor()
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=0.5,
        clock=lambda: now_box[0],
        monitor=monitor,
    )
    pipeline = PipelineContext(
        frame_id=7,
        decision_id=8,
        control_generation=1,
        session_generation=1,
        t0_ts=9.95,
        t1_ts=9.96,
        t2_ts=9.97,
        t3_ts=10.0,
        capture_ms=10.0,
        vision_ms=15.0,
        decision_ms=4.0,
        ocr_ms=6.25,
    )
    await scheduler.submit_plan(
        ActionPlan(
            tactic="metrics",
            urgent=True,
            actions=[ActionStep(lx=0.5, duration_ms=100)],
        ),
        pipeline=pipeline,
    )
    rec = monitor.timeline_records()[0]
    assert rec["ocr_ms"] == pytest.approx(6.25)
    assert rec["browser_apply_ms"] >= 0.0
    assert rec["frame_age_ms"] == pytest.approx(rec["observation_age_ms"])
    assert rec["clock_source"] == "monotonic_perf_counter"
    for col in ("ocr_ms", "browser_apply_ms", "frame_age_ms", "clock_source"):
        assert col in TIMELINE_CSV_FIELDS
    csv_text = monitor.timeline_csv()
    assert "clock_source" in csv_text.splitlines()[0].split(",")

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    manager._metrics.record_timeline(
        PipelineTimelineRecord(
            frame_id=1,
            decision_id=2,
            control_generation=1,
            session_generation=1,
            capture_ms=5.0,
            vision_ms=6.0,
            decision_ms=2.0,
            scheduler_wait_ms=1.0,
            controller_dispatch_ms=1.0,
            observation_age_ms=15.0,
            action_applied=True,
            ocr_ms=3.0,
            browser_apply_ms=0.9,
            frame_age_ms=15.0,
        )
    )
    manager._metrics.record_sample("event_loop_lag_ms", 4.0)
    app = create_app(manager, auto_open_browser=False)
    with TestClient(app) as client:
        r_summary = client.get("/api/metrics/export/summary.csv")
        assert r_summary.status_code == 200
        assert "text/csv" in r_summary.headers["content-type"]
        assert ".csv" in r_summary.headers["content-disposition"]
        header = r_summary.text.strip().splitlines()[0].split(",")
        for col in ("metric", "p50", "p95", "p99"):
            assert col in header
        assert "event_loop_lag_ms" in r_summary.text

        r_json = client.get("/api/metrics/export/json")
        exported = __import__("json").loads(r_json.text)
        assert exported["snapshot"]["clock_sources"]
        assert exported["timeline"][0]["ocr_ms"] == pytest.approx(3.0)
        assert exported["timeline"][0]["browser_apply_ms"] == pytest.approx(0.9)
        assert "导出指标 CSV" in client.get("/").text


@pytest.mark.asyncio
async def test_scheduler_loop_records_event_loop_lag_tick_hz_and_exit_count() -> None:
    monitor = PerformanceMonitor()
    backend = _RecordingBackend()
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=100.0,
        decision_timeout_s=5.0,
        monitor=monitor,
    )
    await scheduler.start()
    try:
        await asyncio.sleep(0.12)
    finally:
        await scheduler.stop()
    snap = monitor.snapshot()
    assert snap["metrics"]["event_loop_lag_ms"]["count"] >= 1
    assert snap["metrics"]["scheduler_tick_hz"]["count"] >= 1
    assert snap["metrics"]["scheduler_tick_hz"]["p50"] > 0.0
    assert snap["counters"]["scheduler_exit_count"] >= 1
    assert scheduler.exit_count >= 1


@pytest.mark.asyncio
async def test_watchdog_trigger_and_neutralize_failure_counters(tmp_path: Path) -> None:
    now_box = [10.0]
    backend = _RecordingBackend()
    safety = SafetyGuard(
        backend,
        watchdog_timeout_s=1.6,
        clock=lambda: now_box[0],
        comm_retry_attempts=0,
        comm_retry_base_delay_s=0.0,
    )
    manager, _session, _scheduler = _attach_manager(
        tmp_path,
        backend,
        safety_kwargs={
            "watchdog_timeout_s": 1.6,
            "clock": lambda: now_box[0],
            "comm_retry_attempts": 0,
            "comm_retry_base_delay_s": 0.0,
        },
    )
    manager_safety = manager._safety
    assert manager_safety is not None
    await manager_safety.set_state(GamepadState(lx=1.0))
    now_box[0] = 12.0
    fired = await manager_safety.check_watchdog()
    assert fired is True
    assert manager_safety.watchdog_trigger_count == 1
    assert manager.get_metrics_snapshot()["counters"]["watchdog_trigger_count"] == 1

    class _ResetFailBackend(_RecordingBackend):
        async def reset(self) -> None:
            raise OSError("neutralize failure")

    backend2 = _ResetFailBackend()
    safety2 = SafetyGuard(
        backend2,
        clock=lambda: now_box[0],
        comm_retry_attempts=0,
        comm_retry_base_delay_s=0.0,
    )
    monitor2 = PerformanceMonitor()
    scheduler2 = PreemptiveActionScheduler(
        safety2,
        clock=lambda: now_box[0],
        decision_timeout_s=None,
        monitor=monitor2,
    )
    await safety2.set_state(GamepadState(lx=1.0))
    await scheduler2.step_once()
    snap2 = monitor2.snapshot()
    assert snap2["counters"]["neutralize_failure_count"] >= 1
    assert scheduler2.neutralize_failure_count >= 1
    assert "neutralize" in (scheduler2.last_fault or "")
    assert "neutralize failure" in (scheduler2.last_fault or "")


def test_ocr_cache_false_hit_detected_and_exposed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _stripe_frame(start: int, end: int) -> np.ndarray:
        arr = np.full((90, 160, 3), (20, 20, 24), dtype=np.uint8)
        for y in range(90):
            if y % 10 == 0:
                continue  # keep the coarse 16x9 signature untouched
            for block in range(0, 160, 10):
                lo = block + start
                hi = min(160, block + end)
                arr[y, lo:hi] = (235, 235, 235)
        return arr

    calls: list[int] = []

    def _fake_engine(_bgr: np.ndarray) -> tuple[list[Any], float]:
        calls.append(1)
        return [], 0.0

    reader = BrotatoOcrReader()
    reader._engine = _fake_engine
    monkeypatch.setattr(brotato_ocr_mod, "RapidOCR", object)

    frame1 = _stripe_frame(3, 7)
    frame2 = _stripe_frame(7, 10)
    reader.read_frame(frame1)
    assert len(calls) == 1
    assert reader.cache_false_hits == 0

    # Coarse signature matches frame1, but fine signature differs -> false hit.
    reader.read_frame(frame2)
    assert reader.cache_false_hits == 1
    assert len(calls) == 2
    assert reader.inference_calls == 2

    # Identical frame2 now hits the cache for real without a new inference.
    reader.read_frame(frame2)
    assert reader.cache_false_hits == 1
    assert reader.cache_hits == 1
    assert len(calls) == 2

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(enable_ocr=False))
    bot._ocr = reader
    manager._bot = bot
    snap = manager.get_metrics_snapshot()
    assert snap["counters"]["ocr_cache_false_hit_count"] == 1


@pytest.mark.asyncio
async def test_bot_loop_records_bot_hz_frame_age_and_browser_apply_metrics(tmp_path: Path) -> None:
    import contextlib
    import io
    import time

    from PIL import Image

    from xbox_ai_player.capture.browser_capture import CapturedFrame

    cfg = AppConfig(
        profile_dir=tmp_path / "profile",
        headless=True,
        browser_channel="chromium",
        control_tick_hz=60.0,
        watchdog_timeout_s=2.0,
    )
    manager = NasServiceManager(
        cfg, vnc_port=0, custom_bots_dir=tmp_path, default_loop_hz=25.0
    )
    backend = _RecordingBackend()
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=2.0,
        monitor=manager._metrics,
    )
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr[:, :80] = (5, 5, 5)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    jpeg = buf.getvalue()

    class _FakeCapturer:
        async def capture(self, *, coop_layout: str | None = None) -> CapturedFrame:
            return CapturedFrame(
                full_jpeg=jpeg,
                ai_crop_jpeg=None,
                timestamp=time.perf_counter(),
                width=320,
                height=180,
                source="video_canvas",
            )

    class _FakeConnSession:
        is_connected = True

    manager._session = _FakeConnSession()  # type: ignore[assignment]
    manager._safety = safety
    manager._scheduler = scheduler
    manager._capturer = _FakeCapturer()  # type: ignore[assignment]
    manager._bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(
            player_color="solo",
            render_debug_overlay=False,
            enable_ocr=False,
            kite_swirl=0.0,
            stick_smoothing=1.0,
        )
    )
    manager._running_bot = True
    await scheduler.start()
    loop_task = asyncio.create_task(manager._bot_loop(loop_hz=25.0))
    try:
        await asyncio.sleep(0.3)
    finally:
        manager._running_bot = False
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(loop_task, timeout=1.0)
        await scheduler.stop()

    snap = manager.get_metrics_snapshot()
    assert snap["metrics"]["bot_loop_hz"]["count"] >= 1
    assert snap["metrics"]["frame_age_ms"]["count"] >= 1
    assert snap["metrics"]["browser_apply_latency_ms"]["count"] >= 1
    assert snap["metrics"]["event_loop_lag_ms"]["count"] >= 1
    assert snap["counters"]["scheduler_exit_count"] >= 1
    status = manager.get_status()
    assert status["scheduler_running"] is False
    assert "scheduler_last_fault" in status
    assert "safety_state_unknown" in status
