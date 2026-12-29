"""Reviewer follow-up regressions (2026-12-29 second review group).

Covers:
1. Scheduler/SafetyGuard deadline & write-commit races: deadline re-checked
   under the I/O lock before writing, gated skip/neutralize outcomes, and late
   backend acknowledgement after deadline never counted as applied.
2. Explicit APPLIED / SKIPPED / NEUTRALIZED outcomes for pause/E-STOP paths.
3. controller_dispatch_latency_ms sampled exactly once per successful write.
4. Metric/document semantics: T0 = Python capture request initiation,
   watchdog Python vs JS (JS unknown/null when not collected), OCR cache false
   hit labeled heuristic estimate, E-STOP latch latency sample count n.
5. E-STOP latch latency under simulated slow OCR (thread and blocked event loop).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import (
    ControllerBackend,
    DispatchOutcome,
    SafetyGuard,
)
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState
from xbox_ai_player.metrics import (
    COUNTER_METRICS,
    LOCAL_PIPELINE_NOTE,
    PerformanceMonitor,
    PipelineContext,
    PipelineTimelineRecord,
)
from xbox_ai_player.web.manager import NasServiceManager
from xbox_ai_player.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


class _RecordingBackend(ControllerBackend):
    def __init__(self) -> None:
        self.states: list[GamepadState] = []
        self.reset_count = 0

    async def set_state(self, state: GamepadState) -> None:
        self.states.append(state)

    async def reset(self) -> None:
        self.reset_count += 1
        self.states.append(GamepadState())

    @property
    def non_neutral_states(self) -> list[GamepadState]:
        return [s for s in self.states if not s.is_neutral()]


def _pipeline(now: float) -> PipelineContext:
    return PipelineContext(
        frame_id=1,
        decision_id=2,
        control_generation=1,
        session_generation=1,
        t0_ts=now - 0.05,
        t1_ts=now - 0.04,
        t2_ts=now - 0.02,
        t3_ts=now,
        capture_ms=10.0,
        vision_ms=5.0,
        decision_ms=2.0,
    )


def _attach_manager(tmp_path: Path, backend: ControllerBackend) -> tuple[
    NasServiceManager, PreemptiveActionScheduler, PerformanceMonitor
]:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    safety = SafetyGuard(backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0)
    scheduler = PreemptiveActionScheduler(
        safety, tick_hz=60.0, decision_timeout_s=2.0, monitor=manager._metrics
    )
    manager._safety = safety
    manager._scheduler = scheduler
    return manager, scheduler, manager._metrics


# ---------------------------------------------------------------------------
# 1. SafetyGuard explicit three-state outcomes + lock-under deadline recheck
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_safety_set_state_distinguishes_applied_skipped_and_neutralized() -> None:
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0)

    # Normal write -> APPLIED.
    outcome = await safety.set_state(GamepadState(lx=0.6))
    assert outcome == DispatchOutcome.APPLIED
    assert safety.last_write_outcome == DispatchOutcome.APPLIED
    assert safety.last_write_reason == "applied"
    assert backend.states[-1].lx == 0.6

    # E-STOP latched while controller is already confirmed neutral -> SKIPPED.
    await safety.reset()
    safety.latch_estop()
    write_count = len(backend.states)
    outcome = await safety.set_state(GamepadState(lx=1.0))
    assert outcome == DispatchOutcome.SKIPPED
    assert safety.last_write_outcome == DispatchOutcome.SKIPPED
    assert safety.last_write_reason == "estop_latched"
    assert len(backend.states) == write_count  # no backend write at all

    # E-STOP latched while controller is non-neutral -> NEUTRALIZED (reset done).
    safety.clear_estop()
    await safety.set_state(GamepadState(lx=0.3))
    safety.latch_estop()
    outcome = await safety.set_state(GamepadState(lx=1.0))
    assert outcome == DispatchOutcome.NEUTRALIZED
    assert safety.last_write_outcome == DispatchOutcome.NEUTRALIZED
    assert safety.last_write_reason == "estop_latched_neutralized"
    assert backend.states[-1].is_neutral()
    assert safety.is_confirmed_neutral is True

    # Paused while already neutral -> SKIPPED.
    safety.clear_estop()
    await safety.set_paused(True)
    outcome = await safety.set_state(GamepadState(lx=0.8))
    assert outcome == DispatchOutcome.SKIPPED
    assert safety.last_write_reason == "paused"
    assert backend.non_neutral_states[-1].lx == 0.3  # no new non-neutral write

    # Values are the explicit strings expected by callers/timeline tests.
    assert DispatchOutcome.APPLIED.value == "applied"
    assert DispatchOutcome.SKIPPED.value == "skipped"
    assert DispatchOutcome.NEUTRALIZED.value == "neutralized"


@pytest.mark.asyncio
async def test_scheduler_deadline_passed_while_waiting_io_lock_skips_write() -> None:
    now_box = [10.0]
    monitor = PerformanceMonitor()
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=0.2,
        clock=lambda: now_box[0],
        monitor=monitor,
    )
    pipeline = _pipeline(10.0)

    # Hold the SafetyGuard I/O lock so the urgent dispatch has to wait for it.
    await safety._io_lock.acquire()
    try:
        submit_task = asyncio.create_task(
            scheduler.submit_plan(
                ActionPlan(
                    tactic="wait-lock",
                    urgent=True,
                    actions=[ActionStep(lx=1.0, duration_ms=200)],
                ),
                pipeline=pipeline,
            )
        )
        await asyncio.sleep(0.01)  # dispatch is now waiting on SafetyGuard._io_lock at t=10.0
        now_box[0] = 10.25  # deadline (10.2) has elapsed while waiting for the lock
    finally:
        safety._io_lock.release()

    accepted = await asyncio.wait_for(submit_task, timeout=1.0)
    assert accepted is False
    assert backend.non_neutral_states == []  # expired action was NEVER written
    assert safety.last_write_outcome == DispatchOutcome.SKIPPED
    assert safety.last_write_reason == "deadline_passed_after_lock"
    assert scheduler.last_dispatch_outcome == "skipped"
    assert scheduler.last_dispatch_reason == "deadline_passed_after_lock"
    assert scheduler.expired_plan_count == 1
    assert scheduler.incorrect_expiration_count == 0
    assert scheduler.queue_length == 0

    records = monitor.timeline_records()
    assert records[-1]["action_applied"] is False
    assert records[-1]["drop_reason"] == "deadline_passed_after_lock"
    snap = monitor.snapshot()
    assert snap["metrics"]["controller_dispatch_latency_ms"]["count"] == 0
    assert snap["counters"]["stale_action_executed"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["estop", "pause"])
async def test_scheduler_gate_latched_while_waiting_io_lock_not_applied(gate: str) -> None:
    now_box = [10.0]
    monitor = PerformanceMonitor()
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=1.0,
        clock=lambda: now_box[0],
        monitor=monitor,
    )
    # Start from a known non-neutral state so the gated path must neutralize.
    await safety.set_state(GamepadState(lx=0.4))
    non_neutral_before = len(backend.non_neutral_states)

    await safety._io_lock.acquire()
    pause_task: asyncio.Task[Any] | None = None
    try:
        submit_task = asyncio.create_task(
            scheduler.submit_plan(
                ActionPlan(
                    tactic=f"wait-{gate}",
                    urgent=True,
                    actions=[ActionStep(lx=1.0, duration_ms=200)],
                ),
                pipeline=_pipeline(10.0),
            )
        )
        await asyncio.sleep(0.01)
        if gate == "estop":
            safety.latch_estop()
        else:
            pause_task = asyncio.create_task(safety.set_paused(True))
            await asyncio.sleep(0.005)  # _paused is set synchronously before reset waits lock
    finally:
        safety._io_lock.release()

    accepted = await asyncio.wait_for(submit_task, timeout=1.0)
    if pause_task is not None:
        await asyncio.wait_for(pause_task, timeout=1.0)

    assert accepted is False
    assert len(backend.non_neutral_states) == non_neutral_before  # plan state never written
    assert backend.states[-1].is_neutral()
    assert safety.is_confirmed_neutral is True
    assert safety.last_write_outcome in (DispatchOutcome.SKIPPED, DispatchOutcome.NEUTRALIZED)
    assert safety.last_write_outcome == DispatchOutcome.NEUTRALIZED
    assert scheduler.last_dispatch_outcome == "neutralized"
    assert scheduler.queue_length == 0
    records = monitor.timeline_records()
    assert records[-1]["action_applied"] is False
    assert records[-1]["drop_reason"] == "gated_during_dispatch"
    assert monitor.snapshot()["metrics"]["controller_dispatch_latency_ms"]["count"] == 0


@pytest.mark.asyncio
async def test_late_backend_confirmation_after_deadline_is_not_counted_applied() -> None:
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

    now_box = [10.0]
    monitor = PerformanceMonitor()
    backend = _GatedWriteBackend()
    safety = SafetyGuard(
        backend, clock=lambda: now_box[0], comm_retry_attempts=0, comm_retry_base_delay_s=0.0
    )
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=0.2,
        clock=lambda: now_box[0],
        monitor=monitor,
    )
    submit_task = asyncio.create_task(
        scheduler.submit_plan(
            ActionPlan(
                tactic="late-confirm",
                urgent=True,
                actions=[ActionStep(lx=1.0, duration_ms=200)],
            ),
            pipeline=_pipeline(10.0),
        )
    )
    await asyncio.wait_for(backend.write_started.wait(), timeout=1.0)
    # Deadline elapses while the backend write is in flight.
    now_box[0] = 10.25
    backend.gate.set()
    accepted = await asyncio.wait_for(submit_task, timeout=1.0)

    assert accepted is False
    # The backend did receive then confirm the stale write, but it was immediately
    # neutralized and MUST NOT be recorded as applied/success.
    assert len(backend.non_neutral_states) >= 1
    assert backend.states[-1].is_neutral()
    assert backend.reset_count >= 1
    assert safety.last_write_outcome == DispatchOutcome.NEUTRALIZED
    assert safety.last_write_reason == "deadline_passed_during_write"
    assert safety.last_applied_state.is_neutral()
    assert safety.is_confirmed_neutral is True
    assert scheduler.last_dispatch_outcome == "neutralized"
    assert scheduler.last_dispatch_reason == "deadline_passed_during_write"
    assert scheduler.expired_plan_count == 1
    assert scheduler.incorrect_expiration_count == 0

    records = monitor.timeline_records()
    assert records[-1]["action_applied"] is False
    assert records[-1]["drop_reason"] == "deadline_passed_during_write"
    snap = monitor.snapshot()
    assert snap["metrics"]["controller_dispatch_latency_ms"]["count"] == 0
    assert snap["metrics"]["browser_apply_latency_ms"]["count"] == 0
    assert snap["counters"]["stale_action_executed"] == 0


# ---------------------------------------------------------------------------
# 2. controller_dispatch_latency_ms sampled exactly once per successful write
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_controller_dispatch_latency_sampled_once_per_successful_write() -> None:
    now_box = [10.0]
    monitor = PerformanceMonitor()
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=1.0,
        clock=lambda: now_box[0],
        monitor=monitor,
    )

    accepted = await scheduler.submit_plan(
        ActionPlan(
            tactic="once",
            urgent=True,
            actions=[ActionStep(lx=0.5, duration_ms=500)],
        ),
        pipeline=_pipeline(10.0),
    )
    assert accepted is True
    snap = monitor.snapshot()
    assert snap["timeline_count"] == 1
    assert snap["metrics"]["controller_dispatch_latency_ms"]["count"] == 1
    assert snap["metrics"]["browser_apply_latency_ms"]["count"] == 1
    assert snap["metrics"]["scheduler_wait_ms"]["count"] == 1
    assert snap["metrics"]["local_pipeline_latency_ms"]["count"] == 1

    # Re-applying the active step is another successful write without a new
    # timeline row: it must still add exactly one dispatch sample.
    now_box[0] = 10.1
    await scheduler.step_once()
    snap = monitor.snapshot()
    assert snap["timeline_count"] == 1
    assert snap["metrics"]["controller_dispatch_latency_ms"]["count"] == 2
    assert snap["metrics"]["browser_apply_latency_ms"]["count"] == 2

    # Calling record_timeline directly with an applied record also samples once
    # (never duplicated by the scheduler's old explicit record_sample path).
    monitor.record_timeline(
        PipelineTimelineRecord(
            frame_id=2,
            decision_id=3,
            control_generation=1,
            session_generation=1,
            capture_ms=1.0,
            vision_ms=1.0,
            decision_ms=1.0,
            scheduler_wait_ms=1.0,
            controller_dispatch_ms=2.0,
            observation_age_ms=10.0,
            action_applied=True,
        )
    )
    assert monitor.snapshot()["metrics"]["controller_dispatch_latency_ms"]["count"] == 3

    # Non-applied records never add dispatch latency samples.
    monitor.record_timeline(
        PipelineTimelineRecord(
            frame_id=3,
            decision_id=4,
            control_generation=1,
            session_generation=1,
            capture_ms=1.0,
            vision_ms=1.0,
            decision_ms=1.0,
            scheduler_wait_ms=0.0,
            controller_dispatch_ms=0.0,
            observation_age_ms=20.0,
            action_applied=False,
            drop_reason="gated_during_dispatch",
        )
    )
    assert monitor.snapshot()["metrics"]["controller_dispatch_latency_ms"]["count"] == 3


# ---------------------------------------------------------------------------
# 3. Docs & metric semantics: T0, watchdog split, OCR heuristic, estop n
# ---------------------------------------------------------------------------


def test_t0_semantics_and_watchdog_split_and_ocr_heuristic_exposed() -> None:
    assert "Python capture request initiation" in LOCAL_PIPELINE_NOTE
    assert "NOT video frame ready" in LOCAL_PIPELINE_NOTE

    monitor = PerformanceMonitor()
    snap = monitor.snapshot()
    assert "Python capture request initiation" in snap["metric_semantics"]["t0_ts"]
    assert "NOT the video frame ready" in snap["metric_semantics"]["t0_ts"]
    assert "NOT video frame ready" in snap["clock_sources"]["monotonic"]
    notes = " ".join(snap["notes"])
    assert "T0 is Python capture request initiation" in notes
    assert "capture_ms = T1 - T0" in notes

    # Watchdog split: Python 0, JS unknown (null) — never silently 0.
    assert "watchdog_python_trigger_count" in COUNTER_METRICS
    assert "watchdog_js_trigger_count" in COUNTER_METRICS
    assert snap["counters"]["watchdog_python_trigger_count"] == 0
    assert snap["counters"]["watchdog_trigger_count"] == 0
    assert snap["counters"]["watchdog_js_trigger_count"] is None
    assert snap["watchdog_trigger_counts"]["python"] == 0
    assert snap["watchdog_trigger_counts"]["js"] is None
    assert snap["watchdog_trigger_counts"]["js_collected"] is False
    assert "null" in snap["metric_semantics"]["watchdog_js_trigger_count"].lower()

    # OCR false hits are explicitly labeled heuristic (old name kept compatible).
    assert "ocr_cache_false_hit_heuristic_count" in COUNTER_METRICS
    monitor.increment_counter("ocr_cache_false_hit_count")
    snap = monitor.snapshot()
    assert snap["counters"]["ocr_cache_false_hit_count"] == 1
    assert snap["counters"]["ocr_cache_false_hit_heuristic_count"] == 1
    assert "HEURISTIC ESTIMATE" in snap["metric_semantics"]["ocr_cache_false_hit_count"]
    assert "HEURISTIC estimates" in " ".join(snap["notes"])
    assert "heuristic" in snap["notes"][0].lower() or any(
        "heuristic" in note.lower() for note in snap["notes"]
    )

    # Public docs carry the corrected semantics.
    handoff = (REPO_ROOT / "docs" / "AGENT_HANDOFF.md").read_text(encoding="utf-8")
    local_setup = (REPO_ROOT / "docs" / "LOCAL_PC_SETUP.md").read_text(encoding="utf-8")
    for doc in (handoff, local_setup):
        assert "Python 发起采集" in doc or "Python 发起采集请求" in doc
        assert "不是视频帧就绪" in doc
        assert "启发式估算" in doc
        assert "控制会话重建" in doc and "视频实际恢复" in doc
        assert "未知" in doc
    assert "JS 侧未采集" in handoff or "JS 侧未采集应标为未知" in handoff


@pytest.mark.asyncio
async def test_manager_watchdog_split_js_unknown_and_js_collected(tmp_path: Path) -> None:
    now_box = [10.0]
    backend = _RecordingBackend()
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    safety = SafetyGuard(
        backend,
        watchdog_timeout_s=1.6,
        clock=lambda: now_box[0],
        comm_retry_attempts=0,
        comm_retry_base_delay_s=0.0,
    )
    manager._safety = safety
    await safety.set_state(GamepadState(lx=1.0))
    now_box[0] = 12.0
    assert await safety.check_watchdog() is True

    snap = manager.get_metrics_snapshot()
    assert snap["counters"]["watchdog_python_trigger_count"] == 1
    assert snap["counters"]["watchdog_trigger_count"] == 1  # legacy alias mirrors Python
    assert snap["counters"]["watchdog_js_trigger_count"] is None
    assert snap["watchdog_trigger_counts"] == {
        "python": 1,
        "js": None,
        "js_collected": False,
        "note": snap["watchdog_trigger_counts"]["note"],
    }
    status = manager.get_status()
    assert status["watchdog_python_trigger_count"] == 1
    assert status["watchdog_trigger_count"] == 1
    assert status["watchdog_js_trigger_count"] is None
    assert status["watchdog_js_trigger_count_collected"] is False

    # Once JS count is actually collected (even 0), it is reported as known.
    manager.set_js_watchdog_trigger_count(0)
    snap = manager.get_metrics_snapshot()
    assert snap["counters"]["watchdog_js_trigger_count"] == 0
    assert snap["watchdog_trigger_counts"]["js_collected"] is True
    status = manager.get_status()
    assert status["watchdog_js_trigger_count"] == 0
    assert status["watchdog_js_trigger_count_collected"] is True
    exported = manager.export_metrics_json()
    assert exported["snapshot"]["watchdog_trigger_counts"]["js"] == 0


def test_ocr_heuristic_alias_and_frontend_label(tmp_path: Path) -> None:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    manager._bot = types.SimpleNamespace(ocr_cache_false_hits=3)  # type: ignore[assignment]
    snap = manager.get_metrics_snapshot()
    assert snap["counters"]["ocr_cache_false_hit_count"] == 3
    assert snap["counters"]["ocr_cache_false_hit_heuristic_count"] == 3
    assert "HEURISTIC ESTIMATE" in snap["metric_semantics"]["ocr_cache_false_hit_count"]
    exported = manager.export_metrics_json()
    assert exported["snapshot"]["counters"]["ocr_cache_false_hit_heuristic_count"] == 3
    assert "HEURISTIC ESTIMATE" in exported["snapshot"]["metric_semantics"]["ocr_cache_false_hit_count"]

    app = create_app(manager, auto_open_browser=False)
    with TestClient(app) as client:
        html = client.get("/").text
        assert "OCR缓存误命中(启发式估算)" in html
        assert "Watchdog(Py)" in html
        assert "Watchdog(JS)" in html
        assert "未知" in html
        data = client.get("/api/metrics").json()
        assert data["counters"]["watchdog_js_trigger_count"] is None
        assert data["watchdog_trigger_counts"]["js"] is None
        assert data["estop_latch_latency_sample_count"] == 0


# ---------------------------------------------------------------------------
# 4. E-STOP latch latency under simulated slow OCR + sample count n
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_estop_latch_not_blocked_by_slow_ocr_running_in_thread(tmp_path: Path) -> None:
    backend = _RecordingBackend()
    manager, _scheduler, _monitor = _attach_manager(tmp_path, backend)

    entered = threading.Event()
    release = threading.Event()

    def _slow_ocr() -> None:
        entered.set()
        release.wait(timeout=2.0)

    ocr_future = asyncio.to_thread(_slow_ocr)
    try:
        await asyncio.to_thread(entered.wait, 1.0)
        request_ts = manager.clock_now()
        st = await manager.stop_bot(estop=True, request_started_ts=request_ts)
        assert st["estop"] is True
        assert st["estop_latch_latency_sample_count"] == 1
        assert st["estop_latch_latency_ms"] < 100.0  # latching is independent of OCR thread
        snap = manager.get_metrics_snapshot()
        latch = snap["metrics"]["estop_latch_latency_ms"]
        assert latch["count"] == 1
        assert latch["p95"] < 100.0
        assert snap["estop_latch_latency_sample_count"] == 1
        assert snap["kpis"]["estop_latch_p95_ms"]["sample_size"] == 1
    finally:
        release.set()
        await ocr_future


@pytest.mark.asyncio
async def test_estop_latch_latency_reflects_event_loop_blocked_by_sync_ocr(tmp_path: Path) -> None:
    backend = _RecordingBackend()
    manager, _scheduler, _monitor = _attach_manager(tmp_path, backend)
    loop = asyncio.get_running_loop()
    issued_at: list[float] = []
    estop_done = asyncio.Event()
    errors: list[BaseException] = []

    def _issue_estop_from_other_thread() -> None:
        issued_at.append(manager.clock_now())

        def _schedule() -> None:
            async def _run() -> None:
                try:
                    await manager.stop_bot(estop=True, request_started_ts=issued_at[0])
                except BaseException as exc:  # pragma: no cover - diagnostic
                    errors.append(exc)
                finally:
                    estop_done.set()

            loop.create_task(_run())

        loop.call_soon_threadsafe(_schedule)

    requester = threading.Thread(target=_issue_estop_from_other_thread)
    requester.start()
    try:
        # Simulate synchronous OCR occupying the event loop (blocks all handlers).
        time.sleep(0.25)
    finally:
        requester.join(timeout=1.0)
        await asyncio.wait_for(estop_done.wait(), timeout=2.0)

    assert errors == []
    assert manager.estop_active is True
    status = manager.get_status()
    assert status["estop_latch_latency_sample_count"] == 1
    # The metric truthfully reflects request-to-latch delay including the
    # event-loop block (instead of reporting only the tiny post-unblock latch).
    assert status["estop_latch_latency_ms"] >= 150.0
    snap = manager.get_metrics_snapshot()
    latch = snap["metrics"]["estop_latch_latency_ms"]
    assert latch["count"] == 1
    assert latch["p95"] >= 150.0
    assert snap["estop_latch_latency_sample_count"] == 1
    assert snap["kpis"]["estop_latch_p95_ms"]["sample_size"] == 1


def test_estop_endpoint_records_latch_sample_count(tmp_path: Path) -> None:
    backend = _RecordingBackend()
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    manager._backend = backend  # type: ignore[assignment]
    manager._safety = SafetyGuard(
        backend, comm_retry_attempts=0, comm_retry_base_delay_s=0.0
    )
    app = create_app(manager, auto_open_browser=False)
    with TestClient(app) as client:
        r = client.post("/api/estop")
        assert r.status_code == 200
        body = r.json()
        assert body["estop"] is True
        assert body["estop_latch_latency_sample_count"] == 1
        assert body["estop_latch_latency_ms"] >= 0.0
        snap = client.get("/api/metrics").json()
        assert snap["metrics"]["estop_latch_latency_ms"]["count"] == 1
        assert snap["estop_latch_latency_sample_count"] == 1
        exported = json.loads(client.get("/api/metrics/export/json").text)
        assert exported["snapshot"]["estop_latch_latency_sample_count"] == 1
        assert exported["snapshot"]["watchdog_trigger_counts"]["js"] is None
