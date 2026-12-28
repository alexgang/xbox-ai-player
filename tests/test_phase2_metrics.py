"""Phase 2.0B performance monitoring & baseline infrastructure tests.

Covers:
1. Average / P50 / P95 / P99 aggregation.
2. Pipeline Timeline T0-T5 records with linkage fields.
3. Dropped decisions recorded with action_applied=False.
4. Stale Action Executed and Incorrect Expiration Count counters.
5. Scheduler jitter / controller dispatch latency metrics.
6. Bot vision/decision/OCR timing breakdown.
7. E-STOP latch / neutralize latency metrics on the manager.
8. /api/metrics, timeline, CSV/JSON export endpoints and Web Console hooks.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.bots import brotato_ocr as brotato_ocr_mod
from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot
from xbox_ai_player.bots.brotato_ocr import BrotatoOcrReader
from xbox_ai_player.capture.browser_capture import CapturedFrame
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import ControllerBackend, SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState
from xbox_ai_player.metrics import (
    KPI_SPECS,
    TIMELINE_CSV_FIELDS,
    TIMING_METRICS,
    MetricAggregate,
    PerformanceMonitor,
    PipelineContext,
    PipelineTimelineRecord,
    SystemMetricsSampler,
)
from xbox_ai_player.web.manager import NasServiceManager
from xbox_ai_player.web.server import create_app


class _RecordingBackend(ControllerBackend):
    def __init__(self) -> None:
        self.states: list[GamepadState] = []
        self.reset_count = 0

    async def set_state(self, state: GamepadState) -> None:
        self.states.append(state)

    async def reset(self) -> None:
        self.reset_count += 1
        self.states.append(GamepadState())


# ---------------------------------------------------------------------------
# 1. Aggregation: Average / P50 / P95 / P99
# ---------------------------------------------------------------------------


def test_metric_aggregate_average_p50_p95_p99() -> None:
    agg = MetricAggregate(maxlen=256)
    for value in range(1, 101):
        agg.add(float(value))
    snap = agg.snapshot()
    assert snap["count"] == 100
    assert snap["avg"] == pytest.approx(50.5)
    assert snap["p50"] == pytest.approx(50.5)
    assert snap["p95"] == pytest.approx(95.05)
    assert snap["p99"] == pytest.approx(99.01)
    assert snap["min"] == 1.0
    assert snap["max"] == 100.0
    assert snap["last"] == 100.0

    # Non-finite values are ignored and empty aggregates report null stats
    agg.add(float("nan"))
    agg.add(float("inf"))
    assert agg.snapshot()["count"] == 100
    empty = MetricAggregate()
    assert empty.snapshot()["count"] == 0
    assert empty.snapshot()["avg"] is None
    assert empty.snapshot()["p95"] is None


def test_monitor_snapshot_exposes_all_timing_metrics_with_percentiles() -> None:
    monitor = PerformanceMonitor()
    for value in (4.0, 8.0, 12.0, 16.0):
        monitor.record_sample("combat_vision_latency_ms", value)
    snap = monitor.snapshot()
    for name in TIMING_METRICS:
        assert name in snap["metrics"]
        for stat in ("avg", "p50", "p95", "p99", "min", "max", "last", "count"):
            assert stat in snap["metrics"][name]
    vision = snap["metrics"]["combat_vision_latency_ms"]
    assert vision["count"] == 4
    assert vision["avg"] == pytest.approx(10.0)
    assert vision["p50"] == pytest.approx(10.0)
    assert vision["p95"] == pytest.approx(15.4)
    assert vision["p99"] == pytest.approx(15.88)


# ---------------------------------------------------------------------------
# 2. Pipeline Timeline (T0-T5) and linkage fields
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pipeline_timeline_records_t0_to_t5_with_linkage_fields() -> None:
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
        frame_id=17,
        decision_id=23,
        control_generation=4,
        session_generation=2,
        t0_ts=9.9,
        t1_ts=9.91,
        t2_ts=9.93,
        t3_ts=10.0,
        capture_ms=10.0,
        vision_ms=20.0,
        decision_ms=5.0,
    )
    accepted = await scheduler.submit_plan(
        ActionPlan(
            tactic="timeline-step",
            urgent=True,
            actions=[ActionStep(lx=0.8, duration_ms=200, note="move")],
        ),
        pipeline=pipeline,
    )
    assert accepted is True
    assert backend.states[-1].lx == 0.8

    records = monitor.timeline_records()
    assert len(records) == 1
    rec = records[0]
    assert rec["frame_id"] == 17
    assert rec["decision_id"] == 23
    assert rec["control_generation"] == 4
    assert rec["session_generation"] == 2
    assert rec["capture_ms"] == pytest.approx(10.0)
    assert rec["vision_ms"] == pytest.approx(20.0)
    assert rec["decision_ms"] == pytest.approx(5.0)
    assert rec["scheduler_wait_ms"] == pytest.approx(0.0)
    assert rec["controller_dispatch_ms"] >= 0.0
    assert rec["observation_age_ms"] == pytest.approx(100.0)
    assert rec["action_applied"] is True
    for field_name in TIMELINE_CSV_FIELDS:
        assert field_name in rec

    snap = monitor.snapshot()
    assert snap["metrics"]["local_pipeline_latency_ms"]["count"] == 1
    assert snap["metrics"]["local_pipeline_latency_ms"]["p50"] == pytest.approx(100.0)
    assert snap["metrics"]["scheduler_wait_ms"]["count"] == 1
    assert snap["metrics"]["controller_dispatch_latency_ms"]["count"] >= 1
    assert snap["counters"]["stale_action_executed"] == 0

    # Re-applying the same active step keeps watchdog alive without duplicating timeline records
    now_box[0] = 10.15
    await scheduler.step_once()
    assert monitor.snapshot()["timeline_count"] == 1
    assert monitor.snapshot()["metrics"]["controller_dispatch_latency_ms"]["count"] >= 2


@pytest.mark.asyncio
async def test_pipeline_timeline_multi_step_per_action_record() -> None:
    now_box = [20.0]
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
    pipeline = PipelineContext(
        frame_id=1,
        decision_id=2,
        control_generation=1,
        session_generation=1,
        t0_ts=19.95,
        t1_ts=19.96,
        t2_ts=19.97,
        t3_ts=20.0,
        capture_ms=10.0,
        vision_ms=10.0,
        decision_ms=3.0,
    )
    await scheduler.submit_plan(
        ActionPlan(
            tactic="combo",
            urgent=True,
            actions=[
                ActionStep(lx=1.0, duration_ms=100, note="step1"),
                ActionStep(ly=-1.0, duration_ms=100, note="step2"),
            ],
        ),
        pipeline=pipeline,
    )
    now_box[0] = 20.12
    await scheduler.step_once()
    records = monitor.timeline_records()
    assert len(records) == 2
    assert records[0]["decision_id"] == records[1]["decision_id"] == 2
    assert records[1]["action_applied"] is True
    assert records[1]["scheduler_wait_ms"] == pytest.approx(120.0)
    assert records[1]["observation_age_ms"] == pytest.approx(170.0)


# ---------------------------------------------------------------------------
# 3. Dropped decisions + stale / incorrect expiration counters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dropped_decision_recorded_without_action_applied(tmp_path: Path) -> None:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path, clock=lambda: 10.0)
    manager._estop_latched = True
    pipeline = PipelineContext(
        frame_id=5,
        decision_id=6,
        control_generation=1,
        session_generation=1,
        t0_ts=9.9,
        t1_ts=9.91,
        t2_ts=9.93,
        t3_ts=9.95,
        capture_ms=10.0,
        vision_ms=20.0,
        decision_ms=5.0,
    )
    accepted = await manager.submit_decision(
        ActionPlan(tactic="blocked", urgent=True, actions=[ActionStep(lx=1.0, duration_ms=100)]),
        expected_generation=manager._control_generation,
        pipeline=pipeline,
    )
    assert accepted is False
    records = manager.get_timeline_records()
    assert len(records) == 1
    rec = records[0]
    assert rec["frame_id"] == 5
    assert rec["decision_id"] == 6
    assert rec["action_applied"] is False
    assert rec["drop_reason"] == "control_gate_rejected"
    assert rec["observation_age_ms"] == pytest.approx(100.0)

    # Scheduler-rejected stale observation is also recorded with action_applied=False
    cfg2 = AppConfig(profile_dir=tmp_path / "profile2", headless=True, browser_channel="chromium")
    manager2 = NasServiceManager(cfg2, vnc_port=0, custom_bots_dir=tmp_path)
    backend = _RecordingBackend()
    safety = SafetyGuard(backend)
    manager2._safety = safety
    manager2._scheduler = PreemptiveActionScheduler(
        safety,
        decision_timeout_s=0.1,
        monitor=manager2._metrics,
    )
    accepted2 = await manager2.submit_decision(
        ActionPlan(tactic="stale", urgent=True, actions=[ActionStep(lx=1.0, duration_ms=100)]),
        expected_generation=manager2._control_generation,
        observed_ts=0.0,
        pipeline=pipeline,
    )
    assert accepted2 is False
    records2 = manager2.get_timeline_records()
    assert records2[-1]["action_applied"] is False
    assert records2[-1]["drop_reason"] == "scheduler_rejected"
    snap2 = manager2.get_metrics_snapshot()
    assert snap2["counters"]["expired_plan_count"] == 1
    assert snap2["counters"]["incorrect_expiration_count"] == 0
    assert snap2["counters"]["stale_action_executed"] == 0


def test_stale_action_executed_counts_only_stale_applied_actions() -> None:
    monitor = PerformanceMonitor(stale_frame_threshold_ms=500.0)
    base = dict(
        frame_id=1,
        decision_id=1,
        control_generation=1,
        session_generation=1,
        capture_ms=5.0,
        vision_ms=5.0,
        decision_ms=2.0,
        scheduler_wait_ms=1.0,
        controller_dispatch_ms=1.0,
    )
    monitor.record_timeline(
        PipelineTimelineRecord(**base, observation_age_ms=800.0, action_applied=True)
    )
    assert monitor.snapshot()["counters"]["stale_action_executed"] == 1

    monitor.record_timeline(
        PipelineTimelineRecord(**base, observation_age_ms=120.0, action_applied=True)
    )
    # Dropped records never count as executed even if the age is high
    monitor.record_timeline(
        PipelineTimelineRecord(**base, observation_age_ms=900.0, action_applied=False)
    )
    assert monitor.snapshot()["counters"]["stale_action_executed"] == 1


@pytest.mark.asyncio
async def test_incorrect_expiration_count_guard() -> None:
    now_box = [10.0]
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, clock=lambda: now_box[0])
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=0.3,
        clock=lambda: now_box[0],
    )
    # Legit expiry of an unfinished step past deadline
    await scheduler.submit_plan(
        ActionPlan(
            tactic="long",
            urgent=True,
            actions=[ActionStep(lx=1.0, duration_ms=1000)],
        )
    )
    now_box[0] = 10.35
    await scheduler.step_once()
    assert scheduler.expired_plan_count == 1
    assert scheduler.incorrect_expiration_count == 0

    # Normal completion must never be counted at all
    now_box[0] = 20.0
    await scheduler.submit_plan(
        ActionPlan(
            tactic="short",
            urgent=True,
            actions=[ActionStep(lx=0.5, duration_ms=100)],
        )
    )
    now_box[0] = 20.2
    await scheduler.step_once()
    assert scheduler.expired_plan_count == 1
    assert scheduler.incorrect_expiration_count == 0

    # Wrongly attributed expirations go to incorrect_expiration_count instead
    scheduler._record_expiration(deadline=30.5, now=30.2, unfinished=True)
    scheduler._record_expiration(deadline=None, now=30.2, unfinished=True)
    scheduler._record_expiration(deadline=29.0, now=30.2, unfinished=False)
    assert scheduler.expired_plan_count == 1
    assert scheduler.incorrect_expiration_count == 3


# ---------------------------------------------------------------------------
# 4. Scheduler jitter / dispatch latency instrumentation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_loop_records_jitter_and_dispatch_latency() -> None:
    monitor = PerformanceMonitor()
    backend = _RecordingBackend()
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=100.0,
        decision_timeout_s=5.0,
        monitor=monitor,
    )
    await scheduler.submit_plan(
        ActionPlan(
            tactic="hold",
            urgent=True,
            actions=[ActionStep(lx=0.6, duration_ms=2000)],
        )
    )
    await scheduler.start()
    try:
        await asyncio.sleep(0.12)
    finally:
        await scheduler.stop()
    snap = monitor.snapshot()
    assert snap["metrics"]["scheduler_jitter_ms"]["count"] >= 3
    assert snap["metrics"]["scheduler_jitter_ms"]["p95"] >= 0.0
    assert snap["metrics"]["controller_dispatch_latency_ms"]["count"] >= 3


# ---------------------------------------------------------------------------
# 5. Bot timing breakdown (vision / decision / OCR inference)
# ---------------------------------------------------------------------------


def _encode_frame(arr: np.ndarray, *, timestamp: float = 1.0) -> CapturedFrame:
    import io

    from PIL import Image

    h, w, _ = arr.shape
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return CapturedFrame(
        full_jpeg=buf.getvalue(),
        ai_crop_jpeg=None,
        timestamp=timestamp,
        width=w,
        height=h,
        source="video_canvas",
    )


@pytest.mark.asyncio
async def test_bot_decide_emits_vision_and_decision_timings() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", kite_swirl=0.0, stick_smoothing=1.0)
    )
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr[:, :80] = (5, 5, 5)  # visible void wall on the left
    await bot.decide(AgentObservation(current_frame=_encode_frame(arr)))
    telemetry = bot.telemetry
    assert telemetry.phase == "combat"
    assert telemetry.process_ms > 0.0
    assert telemetry.vision_ms > 0.0
    assert telemetry.decision_ms >= 0.0
    assert telemetry.vision_ms + telemetry.decision_ms == pytest.approx(
        telemetry.process_ms, rel=0.25, abs=0.5
    )


def test_ocr_reader_records_inference_timing_only_on_real_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = BrotatoOcrReader()
    calls: list[int] = []

    def _fake_engine(_bgr: np.ndarray) -> tuple[list[Any], float]:
        calls.append(1)
        import time as _time

        start = _time.perf_counter()
        while _time.perf_counter() - start < 0.006:
            pass
        return [], 0.0

    reader._engine = _fake_engine
    monkeypatch.setattr(brotato_ocr_mod, "RapidOCR", object)

    # Sharp text-like edges so the blank-frame fast skip does not trigger
    rgb = np.full((90, 160, 3), (20, 20, 24), dtype=np.uint8)
    for y in range(5, 85, 10):
        rgb[y : y + 4, 10:150] = (235, 235, 235)
    reader.read_frame(rgb)
    assert len(calls) == 1
    assert reader.inference_calls == 1
    assert reader.last_inference_ms >= 5.0
    assert reader.total_inference_ms == pytest.approx(reader.last_inference_ms)

    # Identical frame hits the static-frame cache: no new inference
    reader.read_frame(rgb)
    assert len(calls) == 1
    assert reader.inference_calls == 1
    assert reader.last_inference_ms == 0.0


# ---------------------------------------------------------------------------
# 6. Manager estop latency metrics + system sampler degradation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manager_records_estop_latency_metrics(tmp_path: Path) -> None:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    backend = _RecordingBackend()
    manager._safety = SafetyGuard(backend)
    manager._scheduler = PreemptiveActionScheduler(manager._safety, tick_hz=60.0)

    status = await manager.stop_bot(estop=True)
    assert status["estop_latch_latency_ms"] >= 0.0
    assert status["estop_neutralize_latency_ms"] >= 0.0
    snap = manager.get_metrics_snapshot()
    assert snap["metrics"]["estop_latch_latency_ms"]["count"] == 1
    assert snap["metrics"]["estop_neutralize_latency_ms"]["count"] >= 1
    assert snap["kpis"]["estop_latch_p95_ms"]["observed"] is not None


@pytest.mark.asyncio
async def test_bot_loop_wires_capture_vision_decision_and_timeline_metrics(tmp_path: Path) -> None:
    import contextlib
    import io
    import time

    from PIL import Image

    cfg = AppConfig(
        profile_dir=tmp_path / "profile",
        headless=True,
        browser_channel="chromium",
        control_tick_hz=60.0,
        watchdog_timeout_s=2.0,
    )
    manager = NasServiceManager(
        cfg,
        vnc_port=0,
        custom_bots_dir=tmp_path,
        default_loop_hz=25.0,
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
    assert snap["counters"]["frames_captured"] >= 2
    assert snap["metrics"]["capture_latency_ms"]["count"] >= 2
    assert snap["metrics"]["capture_fps"]["count"] >= 1
    assert snap["metrics"]["combat_vision_latency_ms"]["count"] >= 1
    assert snap["metrics"]["decision_latency_ms"]["count"] >= 1
    assert snap["timeline_count"] >= 1
    applied = [r for r in manager.get_timeline_records() if r["action_applied"]]
    assert applied, "bot loop should produce at least one applied Pipeline Timeline record"
    rec = applied[0]
    assert rec["frame_id"] >= 1
    assert rec["decision_id"] >= 1
    assert rec["control_generation"] == manager._control_generation
    assert rec["session_generation"] == manager._session_generation
    assert rec["capture_ms"] >= 0.0
    assert rec["vision_ms"] > 0.0
    assert rec["decision_ms"] >= 0.0
    assert rec["scheduler_wait_ms"] >= 0.0
    assert rec["controller_dispatch_ms"] >= 0.0
    assert rec["observation_age_ms"] > 0.0
    assert snap["metrics"]["local_pipeline_latency_ms"]["count"] >= 1


def test_system_metrics_sampler_degrades_honestly() -> None:
    sampler = SystemMetricsSampler()
    first = sampler.sample()
    second = sampler.sample()
    for key in (
        "cpu_process_percent",
        "memory_process_mb",
        "memory_total_mb",
        "memory_used_mb",
        "memory_percent",
        "gpu_utilization_percent",
        "gpu_source",
        "gpu_note",
    ):
        assert key in first
        assert key in second
    if second["gpu_utilization_percent"] is None:
        assert second["gpu_note"]


# ---------------------------------------------------------------------------
# 7. Web endpoints: metrics, timeline, CSV/JSON export, console hooks
# ---------------------------------------------------------------------------


def test_metrics_endpoints_export_and_console(tmp_path: Path) -> None:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    monitor = manager._metrics
    monitor.record_capture(capture_ts=1.0, capture_ms=12.0)
    monitor.record_capture(capture_ts=1.03, capture_ms=14.0)
    monitor.record_sample("combat_vision_latency_ms", 12.5)
    monitor.record_sample("decision_latency_ms", 25.0)
    monitor.record_sample("controller_dispatch_latency_ms", 4.0)
    monitor.record_sample("scheduler_jitter_ms", 2.0)
    monitor.record_sample("ocr_inference_ms", 42.0)
    monitor.increment_counter("ocr_inference_count")
    monitor.record_stale_frame()
    monitor.record_frame_drop("session_changed")
    monitor.record_timeline(
        PipelineTimelineRecord(
            frame_id=11,
            decision_id=12,
            control_generation=2,
            session_generation=3,
            capture_ms=14.0,
            vision_ms=12.5,
            decision_ms=4.0,
            scheduler_wait_ms=1.5,
            controller_dispatch_ms=4.0,
            observation_age_ms=35.0,
            action_applied=True,
        )
    )
    app = create_app(manager, auto_open_browser=False)

    with TestClient(app) as client:
        r_metrics = client.get("/api/metrics")
        assert r_metrics.status_code == 200
        data = r_metrics.json()
        assert data["schema_version"] == "2.0B"
        for name in TIMING_METRICS:
            assert name in data["metrics"]
            assert "avg" in data["metrics"][name]
            assert "p50" in data["metrics"][name]
            assert "p95" in data["metrics"][name]
            assert "p99" in data["metrics"][name]
        assert data["counters"]["stale_frame_count"] == 1
        assert data["counters"]["frames_captured"] == 2
        assert data["counters"]["frames_dropped"] == 1
        assert data["frame_drop_rate"] == pytest.approx(1 / 3, abs=1e-3)
        assert data["frame_drop_percent"] == pytest.approx(33.33, abs=0.05)
        assert data["metrics"]["combat_vision_latency_ms"]["p95"] == pytest.approx(12.5)
        assert data["metrics"]["local_pipeline_latency_ms"]["count"] == 1
        for spec in KPI_SPECS:
            assert spec["key"] in data["kpis"]
            kpi = data["kpis"][spec["key"]]
            assert {"label", "metric", "stat", "op", "target", "observed", "status"} <= set(kpi)
        assert data["kpis"]["combat_vision_p95_ms"]["status"] == "pass"
        assert data["kpis"]["decision_p95_ms"]["status"] == "fail"
        assert data["kpis"]["local_pipeline_p95_ms"]["status"] == "pass"
        assert data["kpis"]["stale_action_executed"]["status"] == "pass"
        assert data["kpis"]["incorrect_expiration_count"]["status"] == "pass"
        assert data["kpis"]["combat_capture_fps"]["observed"] == pytest.approx(33.333, abs=0.01)
        assert "xbox console rendering" in " ".join(data["notes"]).lower()
        assert "webrtc" in " ".join(data["notes"]).lower()
        assert "memory_process_mb" in data["system"]
        assert "gpu_source" in data["system"]

        r_timeline = client.get("/api/metrics/timeline?limit=10")
        assert r_timeline.status_code == 200
        timeline = r_timeline.json()
        assert timeline["count"] == 1
        assert timeline["records"][0]["frame_id"] == 11
        assert timeline["records"][0]["action_applied"] is True

        r_json = client.get("/api/metrics/export/json")
        assert r_json.status_code == 200
        assert "attachment" in r_json.headers["content-disposition"]
        assert ".json" in r_json.headers["content-disposition"]
        exported = json.loads(r_json.text)
        assert exported["schema_version"] == "2.0B"
        assert exported["snapshot"]["metrics"]["decision_latency_ms"]["count"] == 1
        assert len(exported["timeline"]) == 1
        assert exported["timeline"][0]["decision_id"] == 12

        r_csv = client.get("/api/metrics/export/csv")
        assert r_csv.status_code == 200
        assert "text/csv" in r_csv.headers["content-type"]
        assert "attachment" in r_csv.headers["content-disposition"]
        assert ".csv" in r_csv.headers["content-disposition"]
        lines = r_csv.text.strip().splitlines()
        assert len(lines) == 2
        header = lines[0].split(",")
        for column in (
            "frame_id",
            "decision_id",
            "control_generation",
            "session_generation",
            "capture_ms",
            "vision_ms",
            "decision_ms",
            "scheduler_wait_ms",
            "controller_dispatch_ms",
            "observation_age_ms",
            "action_applied",
        ):
            assert column in header
        row = dict(zip(header, lines[1].split(",")))
        assert row["frame_id"] == "11"
        assert row["decision_id"] == "12"
        assert row["action_applied"] == "True"

        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "导出 JSON" in r_index.text
        assert "导出 CSV" in r_index.text
        assert "/api/metrics" in r_index.text
        assert "refreshMetrics" in r_index.text
        assert "/api/metrics/export/json" in r_index.text or "exportMetrics" in r_index.text
