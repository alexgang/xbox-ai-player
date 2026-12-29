"""Phase 2.0B end-to-end performance monitoring: Pipeline Timeline (T0-T5),
rolling Average/P50/P95/P99 aggregation, KPI comparison, and CSV/JSON export.

No new third-party dependencies: system CPU/memory sampling uses the standard
library (`ctypes` on Windows, `/proc` / `resource` on POSIX). GPU metrics are
probed via optional `pynvml` and degrade honestly when unavailable.
"""

from __future__ import annotations

import ctypes
import csv
import io
import json
import math
import os
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

# Timing metrics aggregated with Average / P50 / P95 / P99.
TIMING_METRICS: tuple[str, ...] = (
    "capture_latency_ms",
    "capture_fps",
    "combat_vision_latency_ms",
    "decision_latency_ms",
    "controller_dispatch_latency_ms",
    "browser_apply_latency_ms",
    "scheduler_jitter_ms",
    "scheduler_wait_ms",
    "scheduler_tick_hz",
    "bot_loop_hz",
    "event_loop_lag_ms",
    "frame_age_ms",
    "ocr_inference_ms",
    "local_pipeline_latency_ms",
    "estop_latch_latency_ms",
    "estop_neutralize_latency_ms",
)

COUNTER_METRICS: tuple[str, ...] = (
    "stale_frame_count",
    "browser_reconnect_count",
    "stale_action_executed",
    "incorrect_expiration_count",
    "expired_plan_count",
    "frames_captured",
    "frames_dropped",
    "ocr_inference_count",
    "ocr_cache_false_hit_count",
    "ocr_cache_false_hit_heuristic_count",
    "neutralize_failure_count",
    "scheduler_exit_count",
    "watchdog_trigger_count",
    "watchdog_python_trigger_count",
    "watchdog_js_trigger_count",
)

# Counters whose value is genuinely UNKNOWN until collected; they must be
# reported as null rather than silently defaulting to 0.
UNKNOWN_BY_DEFAULT_COUNTERS: frozenset[str] = frozenset({"watchdog_js_trigger_count"})

# Legacy/compatibility counter names that must stay in sync with their newer
# explicit counterparts.
_ALIAS_COUNTER_GROUPS: tuple[tuple[str, str], ...] = (
    ("watchdog_trigger_count", "watchdog_python_trigger_count"),
    ("ocr_cache_false_hit_count", "ocr_cache_false_hit_heuristic_count"),
)

# Fixed timeline CSV columns (required pipeline fields first).
TIMELINE_CSV_FIELDS: tuple[str, ...] = (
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
    "t0_ts",
    "t1_ts",
    "t2_ts",
    "t3_ts",
    "t4_ts",
    "t5_ts",
    "recorded_at_ts",
    "drop_reason",
    "ocr_ms",
    "browser_apply_ms",
    "frame_age_ms",
    "clock_source",
)

LOCAL_PIPELINE_NOTE = (
    "Local Pipeline Latency = T0 Python capture request initiation (browser_capture.capture() "
    "starts, BEFORE the page.evaluate round-trip; NOT video frame ready) -> T5 browser virtual "
    "gamepad state applied. It includes local capture/JPEG extraction overhead and EXCLUDES "
    "Xbox console rendering, WebRTC encode/decode, and the network return path; it is not a "
    "console-side end-to-end latency."
)

METRIC_SEMANTICS: dict[str, str] = {
    "t0_ts": (
        "T0 = Python capture request initiation: time.perf_counter() taken by Python "
        "immediately before issuing the browser capture call. It is NOT the video frame "
        "ready/presented timestamp; capture_ms = T1 - T0 includes the browser page.evaluate round-trip."
    ),
    "watchdog_trigger_count": (
        "Legacy compatibility alias for watchdog_python_trigger_count (Python SafetyGuard "
        "watchdog only; it never includes the browser-side JS watchdog)."
    ),
    "watchdog_python_trigger_count": "Python-side SafetyGuard watchdog trigger count.",
    "watchdog_js_trigger_count": (
        "Browser-side JS watchdog trigger count. null means NOT COLLECTED (unknown), NOT 0; "
        "a numeric 0 means it was collected and observed zero triggers."
    ),
    "ocr_cache_false_hit_count": (
        "HEURISTIC ESTIMATE: coarse 16x9 cache signature matched while the finer 32x18 "
        "signature differed beyond the configured threshold. Not a ground-truth OCR cache "
        "error count; such frames are re-run through OCR."
    ),
    "ocr_cache_false_hit_heuristic_count": (
        "Explicit heuristic-name alias kept in sync with ocr_cache_false_hit_count."
    ),
    "estop_latch_latency_ms": (
        "From E-STOP request handling start (or supplied request_started_ts) to synchronous "
        "logical latch completion. Sample size n is preserved in metrics.estop_latch_latency_ms.count, "
        "snapshot.estop_latch_latency_sample_count, and KPI sample_size."
    ),
}


@dataclass
class PipelineContext:
    """Timing/identity context carried from frame capture to controller dispatch.

    ``t0_ts`` is the Python capture request initiation timestamp taken by
    ``BrowserFrameCapturer.capture()`` immediately before the browser evaluate
    call; it is NOT the video frame ready timestamp.
    """

    frame_id: int
    decision_id: int
    control_generation: int
    session_generation: int
    t0_ts: float
    t1_ts: float
    t2_ts: float
    t3_ts: float
    capture_ms: float
    vision_ms: float
    decision_ms: float
    ocr_ms: float = 0.0


@dataclass
class PipelineTimelineRecord:
    """One end-to-end local pipeline action record (T0..T5)."""

    frame_id: int
    decision_id: int
    control_generation: int
    session_generation: int
    capture_ms: float
    vision_ms: float
    decision_ms: float
    scheduler_wait_ms: float
    controller_dispatch_ms: float
    observation_age_ms: float
    action_applied: bool
    t0_ts: float | None = None
    t1_ts: float | None = None
    t2_ts: float | None = None
    t3_ts: float | None = None
    t4_ts: float | None = None
    t5_ts: float | None = None
    recorded_at_ts: float = field(default_factory=time.time)
    drop_reason: str = ""
    # Phase 2.0B completeness fields (backward-compatible defaults).
    ocr_ms: float = 0.0
    browser_apply_ms: float = 0.0
    frame_age_ms: float = 0.0
    clock_source: str = "monotonic_perf_counter"

    def to_export_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in (
            "capture_ms",
            "vision_ms",
            "decision_ms",
            "scheduler_wait_ms",
            "controller_dispatch_ms",
            "observation_age_ms",
            "ocr_ms",
            "browser_apply_ms",
            "frame_age_ms",
        ):
            data[key] = round(float(data[key]), 3)
        return data


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (same convention as numpy percentile)."""
    if not sorted_values:
        raise ValueError("percentile of empty sample set")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


class MetricAggregate:
    """Bounded rolling sample window with Average / P50 / P95 / P99 statistics."""

    def __init__(self, *, maxlen: int = 4096) -> None:
        self._samples: deque[float] = deque(maxlen=maxlen)
        self._count = 0
        self._sum = 0.0
        self._min: float | None = None
        self._max: float | None = None
        self._last: float | None = None

    @property
    def count(self) -> int:
        return self._count

    def add(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            return
        self._samples.append(v)
        self._count += 1
        self._sum += v
        self._min = v if self._min is None else min(self._min, v)
        self._max = v if self._max is None else max(self._max, v)
        self._last = v

    def snapshot(self) -> dict[str, Any]:
        if self._count == 0 or not self._samples:
            return {
                "count": 0,
                "avg": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "min": None,
                "max": None,
                "last": None,
                "window_samples": 0,
            }
        ordered = sorted(self._samples)
        return {
            "count": self._count,
            "avg": round(self._sum / self._count, 3),
            "p50": round(_percentile(ordered, 50.0), 3),
            "p95": round(_percentile(ordered, 95.0), 3),
            "p99": round(_percentile(ordered, 99.0), 3),
            "min": round(self._min if self._min is not None else ordered[0], 3),
            "max": round(self._max if self._max is not None else ordered[-1], 3),
            "last": round(self._last if self._last is not None else ordered[-1], 3),
            "window_samples": len(ordered),
        }


# KPI targets from the Phase 2.0 review email.
KPI_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "combat_capture_fps",
        "label": "Combat Capture FPS >= 25",
        "metric": "capture_fps",
        "stat": "p50",
        "op": ">=",
        "target": 25.0,
        "description": "Median capture FPS measured from consecutive local frame captures.",
    },
    {
        "key": "bot_loop_hz",
        "label": "Bot Loop >= 25 Hz (P50)",
        "metric": "bot_loop_hz",
        "stat": "p50",
        "op": ">=",
        "target": 25.0,
        "description": "Median local bot loop cycle rate (one capture->decide->submit cycle).",
    },
    {
        "key": "scheduler_tick_hz",
        "label": "Scheduler 60 Hz (P50)",
        "metric": "scheduler_tick_hz",
        "stat": "p50",
        "op": ">=",
        "target": 60.0,
        "description": "Median actual 60 Hz control scheduler tick rate.",
    },
    {
        "key": "combat_vision_p95_ms",
        "label": "Combat Vision P95 <= 30 ms",
        "metric": "combat_vision_latency_ms",
        "stat": "p95",
        "op": "<=",
        "target": 30.0,
        "description": "Combat perception (decode + arena/blob/tracking/HP) latency inside decide().",
    },
    {
        "key": "decision_p95_ms",
        "label": "Decision P95 <= 10 ms",
        "metric": "decision_latency_ms",
        "stat": "p95",
        "op": "<=",
        "target": 10.0,
        "description": "Local combat policy decision latency after perception.",
    },
    {
        "key": "controller_dispatch_p95_ms",
        "label": "Controller Dispatch P95 <= 15 ms",
        "metric": "controller_dispatch_latency_ms",
        "stat": "p95",
        "op": "<=",
        "target": 15.0,
        "description": (
            "Time to dispatch a gamepad state to the browser virtual gamepad "
            "(sampled exactly once per successful controller write)."
        ),
    },
    {
        "key": "local_pipeline_p95_ms",
        "label": "Local Pipeline P95 <= 100 ms",
        "metric": "local_pipeline_latency_ms",
        "stat": "p95",
        "op": "<=",
        "target": 100.0,
        "description": LOCAL_PIPELINE_NOTE,
    },
    {
        "key": "scheduler_jitter_p95_ms",
        "label": "Scheduler Jitter P95 <= 10 ms",
        "metric": "scheduler_jitter_ms",
        "stat": "p95",
        "op": "<=",
        "target": 10.0,
        "description": "Absolute deviation of actual scheduler tick period from the target period.",
    },
    {
        "key": "estop_latch_p95_ms",
        "label": "E-STOP Latch P95 <= 50 ms",
        "metric": "estop_latch_latency_ms",
        "stat": "p95",
        "op": "<=",
        "target": 50.0,
        "description": "Synchronous E-STOP logical latch latency (independent of controller I/O).",
    },
    {
        "key": "estop_neutralize_p95_ms",
        "label": "Neutralization Confirm P95 <= 150 ms",
        "metric": "estop_neutralize_latency_ms",
        "stat": "p95",
        "op": "<=",
        "target": 150.0,
        "description": (
            "Browser-side virtual gamepad neutralization confirmation latency under normal "
            "communication (STOP / E-STOP / Reset E-STOP). Does not confirm the Xbox console "
            "applied the inputs."
        ),
    },
    {
        "key": "stale_action_executed",
        "label": "Stale Action Executed = 0",
        "metric": "stale_action_executed",
        "stat": "count",
        "op": "==",
        "target": 0.0,
        "description": "Actions applied while observation_age_ms exceeded the stale-frame threshold.",
    },
    {
        "key": "incorrect_expiration_count",
        "label": "Incorrect Expiration Count = 0",
        "metric": "incorrect_expiration_count",
        "stat": "count",
        "op": "==",
        "target": 0.0,
        "description": "Expirations counted on unfinished work that had not actually reached its deadline.",
    },
)


class PerformanceMonitor:
    """Thread/event-loop friendly in-memory performance monitor (bounded memory)."""

    def __init__(
        self,
        *,
        max_samples: int = 4096,
        max_timeline_records: int = 2048,
        stale_frame_threshold_ms: float = 500.0,
    ) -> None:
        self.max_samples = max(16, int(max_samples))
        self.max_timeline_records = max(16, int(max_timeline_records))
        self.stale_frame_threshold_ms = max(1.0, float(stale_frame_threshold_ms))
        self._aggregates: dict[str, MetricAggregate] = {
            name: MetricAggregate(maxlen=self.max_samples) for name in TIMING_METRICS
        }
        self._counters: dict[str, int | None] = {
            name: (None if name in UNKNOWN_BY_DEFAULT_COUNTERS else 0)
            for name in COUNTER_METRICS
        }
        self._timeline: deque[PipelineTimelineRecord] = deque(maxlen=self.max_timeline_records)
        self._capture_timestamps: deque[float] = deque(maxlen=240)
        self._last_capture_ts: float | None = None
        self._frame_drop_reasons: Counter[str] = Counter()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def record_sample(self, name: str, value_ms: float) -> None:
        agg = self._aggregates.get(name)
        if agg is None:
            agg = MetricAggregate(maxlen=self.max_samples)
            self._aggregates[name] = agg
        agg.add(value_ms)

    def increment_counter(self, name: str, delta: int = 1) -> None:
        targets: tuple[str, ...] = (name,)
        for alias_group in _ALIAS_COUNTER_GROUPS:
            if name in alias_group:
                targets = alias_group
                break
        for target in targets:
            current = self._counters.get(target)
            base = 0 if current is None else int(current)
            self._counters[target] = base + int(delta)

    def record_capture(self, *, capture_ts: float, capture_ms: float) -> None:
        self._counters["frames_captured"] = self._counters.get("frames_captured", 0) + 1
        self.record_sample("capture_latency_ms", capture_ms)
        if self._last_capture_ts is not None:
            dt = capture_ts - self._last_capture_ts
            if dt > 1e-6:
                self.record_sample("capture_fps", 1.0 / dt)
        self._last_capture_ts = capture_ts
        self._capture_timestamps.append(capture_ts)

    def record_frame_drop(self, reason: str = "") -> None:
        self._counters["frames_dropped"] = self._counters.get("frames_dropped", 0) + 1
        self._frame_drop_reasons[reason or "unknown"] += 1

    def record_stale_frame(self) -> None:
        self._counters["stale_frame_count"] = self._counters.get("stale_frame_count", 0) + 1

    def record_dispatch_applied(
        self,
        *,
        controller_dispatch_ms: float,
        browser_apply_ms: float,
        record: PipelineTimelineRecord | None = None,
    ) -> None:
        """Single sampling entry for a successful controller write.

        Every successful write is sampled exactly once here (controller dispatch
        latency and browser apply latency), optionally appending its Pipeline
        Timeline record and its associated scheduler/pipeline samples.
        """
        if record is not None:
            self._timeline.append(record)
        self.record_sample("controller_dispatch_latency_ms", controller_dispatch_ms)
        self.record_sample("browser_apply_latency_ms", browser_apply_ms)
        if record is not None:
            self.record_sample("scheduler_wait_ms", record.scheduler_wait_ms)
            self.record_sample("local_pipeline_latency_ms", record.observation_age_ms)
            if record.observation_age_ms > self.stale_frame_threshold_ms:
                self.increment_counter("stale_action_executed")

    def record_timeline(self, record: PipelineTimelineRecord) -> None:
        if record.action_applied:
            self.record_dispatch_applied(
                controller_dispatch_ms=record.controller_dispatch_ms,
                browser_apply_ms=record.browser_apply_ms,
                record=record,
            )
        else:
            self._timeline.append(record)

    # ------------------------------------------------------------------
    # Read / export
    # ------------------------------------------------------------------
    def timeline_records(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        records = list(self._timeline)
        if limit is not None and limit >= 0:
            records = records[-limit:] if limit else []
        return [r.to_export_dict() for r in records]

    def timeline_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(TIMELINE_CSV_FIELDS), lineterminator="\n")
        writer.writeheader()
        for record in self._timeline:
            row = record.to_export_dict()
            writer.writerow({key: row.get(key, "") for key in TIMELINE_CSV_FIELDS})
        return buf.getvalue()

    def summary_csv(self) -> str:
        """Export an aggregate CSV with Average / P50 / P95 / P99 per timing metric."""
        buf = io.StringIO()
        fields = ["metric", "count", "avg", "p50", "p95", "p99", "min", "max", "last"]
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name in sorted(self._aggregates):
            snap = self._aggregates[name].snapshot()
            writer.writerow(
                {
                    "metric": name,
                    "count": snap["count"],
                    "avg": snap["avg"],
                    "p50": snap["p50"],
                    "p95": snap["p95"],
                    "p99": snap["p99"],
                    "min": snap["min"],
                    "max": snap["max"],
                    "last": snap["last"],
                }
            )
        return buf.getvalue()

    def _capture_fps_window(self) -> float | None:
        if len(self._capture_timestamps) < 2:
            return None
        first = self._capture_timestamps[0]
        last = self._capture_timestamps[-1]
        span = last - first
        if span <= 1e-6:
            return None
        return round((len(self._capture_timestamps) - 1) / span, 3)

    def _evaluate_kpis(
        self,
        metrics_snapshot: dict[str, dict[str, Any]],
        counters: dict[str, int],
    ) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for spec in KPI_SPECS:
            key = spec["key"]
            metric = spec["metric"]
            op = spec["op"]
            target = float(spec["target"])
            sample_size: int | None = None
            if spec["stat"] == "count":
                observed: float | None = float(counters.get(metric, 0) or 0)
            else:
                metric_snap = metrics_snapshot.get(metric, {})
                observed = metric_snap.get(spec["stat"])
                sample_size = int(metric_snap.get("count", 0))
            if observed is None:
                passed: bool | None = None
                status = "insufficient_data"
            else:
                if op == ">=":
                    passed = observed >= target
                elif op == "<=":
                    passed = observed <= target
                else:
                    passed = observed == target
                status = "pass" if passed else "fail"
            results[key] = {
                "label": spec["label"],
                "metric": metric,
                "stat": spec["stat"],
                "op": op,
                "target": target,
                "observed": round(float(observed), 3) if observed is not None else None,
                "pass": passed,
                "status": status,
                "sample_size": sample_size,
                "description": spec["description"],
            }
        return results

    def snapshot(
        self,
        *,
        system: dict[str, Any] | None = None,
        counter_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metrics_snapshot = {name: agg.snapshot() for name, agg in self._aggregates.items()}
        counters: dict[str, Any] = dict(self._counters)
        if counter_overrides:
            for key, value in counter_overrides.items():
                if value is None:
                    if key in UNKNOWN_BY_DEFAULT_COUNTERS:
                        counters[key] = None
                    continue
                counters[key] = int(value)
        # Keep legacy/new alias counters consistent when only one was supplied.
        for alias_a, alias_b in _ALIAS_COUNTER_GROUPS:
            value_a = counters.get(alias_a)
            value_b = counters.get(alias_b)
            if not value_a and value_b:
                counters[alias_a] = value_b
            elif value_a and not value_b:
                counters[alias_b] = value_a
        for name in UNKNOWN_BY_DEFAULT_COUNTERS:
            counters.setdefault(name, None)
        captured = int(counters.get("frames_captured", 0) or 0)
        dropped = int(counters.get("frames_dropped", 0) or 0)
        total_frames = captured + dropped
        drop_rate = (dropped / total_frames) if total_frames > 0 else 0.0
        kpis = self._evaluate_kpis(metrics_snapshot, counters)
        python_watchdog = int(counters.get("watchdog_python_trigger_count") or 0)
        js_watchdog = counters.get("watchdog_js_trigger_count")
        estop_latch_n = int(metrics_snapshot.get("estop_latch_latency_ms", {}).get("count", 0))
        return {
            "schema_version": "2.0B",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "stale_frame_threshold_ms": self.stale_frame_threshold_ms,
            "metrics": metrics_snapshot,
            "counters": counters,
            "watchdog_trigger_counts": {
                "python": python_watchdog,
                "js": js_watchdog,
                "js_collected": js_watchdog is not None,
                "note": (
                    "python = Python SafetyGuard watchdog triggers (legacy counters.watchdog_trigger_count "
                    "mirrors python); js = browser-side JS watchdog triggers, null when NOT collected "
                    "(unknown, never silently 0); numeric 0 means collected and observed zero."
                ),
            },
            "estop_latch_latency_sample_count": estop_latch_n,
            "metric_semantics": dict(METRIC_SEMANTICS),
            "frame_drop_rate": round(drop_rate, 4),
            "frame_drop_percent": round(drop_rate * 100.0, 2),
            "frame_drop_reasons": dict(self._frame_drop_reasons),
            "capture_fps_window": self._capture_fps_window(),
            "timeline_count": len(self._timeline),
            "timeline_capacity": self.max_timeline_records,
            "kpis": kpis,
            "clock_sources": {
                "monotonic": (
                    "time.perf_counter() used for T0-T5, frame age, and latencies; T0 is Python "
                    "capture request initiation (NOT video frame ready)"
                ),
                "wall": "time.time() used only for recorded_at_ts / generated_at timestamps",
            },
            "system": system or {},
            "notes": [
                LOCAL_PIPELINE_NOTE,
                "Latency KPIs are evaluated at P95; capture FPS / bot loop / scheduler tick KPIs at P50 (median).",
                "All timeline latencies use the monotonic clock source (clock_source=monotonic_perf_counter); "
                "recorded_at_ts is wall-clock time and is not used for latency math.",
                "T0 is Python capture request initiation (capture() call start), NOT video frame ready; "
                "capture_ms = T1 - T0 includes the browser evaluate round-trip and JPEG extraction.",
                "Watchdog trigger counts are split: watchdog_python_trigger_count covers Python SafetyGuard only "
                "(legacy watchdog_trigger_count mirrors it); watchdog_js_trigger_count is the browser JS watchdog "
                "count and is null/unknown when not collected (a numeric 0 means collected and zero).",
                "OCR cache false-hit metrics (ocr_cache_false_hit_count and "
                "ocr_cache_false_hit_heuristic_count) are HEURISTIC estimates from coarse/fine signature deltas, "
                "not ground-truth OCR error counts.",
                "E-STOP latch latency keeps sample size n in metrics.estop_latch_latency_ms.count, "
                "snapshot.estop_latch_latency_sample_count, and KPI sample_size.",
                "JSON export embeds snapshot P50/P95/P99 plus raw timeline; timeline CSV exports raw "
                "per-frame/decision rows; summary CSV (/api/metrics/export/summary.csv) exports P50/P95/P99 per metric.",
                "System CPU/memory are sampled via the Python standard library; GPU metrics "
                "degrade to null with gpu_note when no supported probe is available.",
            ],
        }

    def export_json(
        self,
        *,
        system: dict[str, Any] | None = None,
        counter_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "schema_version": "2.0B",
            "snapshot": self.snapshot(system=system, counter_overrides=counter_overrides),
            "timeline": self.timeline_records(),
        }

    def export_json_text(
        self,
        *,
        system: dict[str, Any] | None = None,
        counter_overrides: dict[str, Any] | None = None,
    ) -> str:
        return json.dumps(
            self.export_json(system=system, counter_overrides=counter_overrides),
            ensure_ascii=False,
            indent=2,
        )


# ---------------------------------------------------------------------------
# System CPU / Memory / GPU sampling (stdlib-first, honest GPU degradation)
# ---------------------------------------------------------------------------


class SystemMetricsSampler:
    """Samples process CPU/memory and system memory with the standard library.

    GPU utilization is probed lazily via optional `pynvml`; when unavailable it
    is reported as null together with an explicit `gpu_note`.
    """

    def __init__(self) -> None:
        self._last_wall: float | None = None
        self._last_proc_cpu: float | None = None
        self._gpu_probe: dict[str, Any] | None = None

    @staticmethod
    def _process_memory_mb() -> float | None:
        try:
            if os.name == "nt":
                import ctypes.wintypes as wt

                class _ProcessMemoryCounters(ctypes.Structure):
                    _fields_ = [
                        ("cb", wt.DWORD),
                        ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                counters = _ProcessMemoryCounters()
                counters.cb = ctypes.sizeof(counters)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle,
                    ctypes.byref(counters),
                    counters.cb,
                )
                if not ok:
                    return None
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)

            with open("/proc/self/statm", encoding="ascii") as fh:
                pages = int(fh.read().split()[1])
            return round(pages * (os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)), 2)
        except Exception:
            return None

    @staticmethod
    def _system_memory() -> dict[str, float | None]:
        result: dict[str, float | None] = {
            "total_mb": None,
            "used_mb": None,
            "percent": None,
        }
        try:
            if os.name == "nt":
                import ctypes.wintypes as wt

                class _MemoryStatusEx(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", wt.DWORD),
                        ("dwMemoryLoad", wt.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = _MemoryStatusEx()
                status.dwLength = ctypes.sizeof(status)
                if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    return result
                total_mb = status.ullTotalPhys / (1024.0 * 1024.0)
                avail_mb = status.ullAvailPhys / (1024.0 * 1024.0)
                result["total_mb"] = round(total_mb, 1)
                result["used_mb"] = round(total_mb - avail_mb, 1)
                result["percent"] = round(float(status.dwMemoryLoad), 1)
                return result

            total_kb = 0.0
            avail_kb = 0.0
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total_kb = float(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = float(line.split()[1])
            if total_kb > 0:
                total_mb = total_kb / 1024.0
                used_mb = (total_kb - avail_kb) / 1024.0
                result["total_mb"] = round(total_mb, 1)
                result["used_mb"] = round(used_mb, 1)
                result["percent"] = round(used_mb / total_mb * 100.0, 1)
        except Exception:
            return result
        return result

    def _probe_gpu(self) -> dict[str, Any]:
        if self._gpu_probe is not None:
            return self._gpu_probe
        try:
            import pynvml  # type: ignore[import-not-found]
        except Exception as exc:
            self._gpu_probe = {
                "available": False,
                "source": "unavailable",
                "note": f"GPU metrics degraded: pynvml not installed ({type(exc).__name__})",
            }
            return self._gpu_probe
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self._gpu_probe = {
                "available": True,
                "source": "pynvml",
                "note": "NVIDIA GPU metrics from pynvml device 0",
            }
            self._gpu_probe["_handle"] = handle
            self._gpu_probe["_pynvml"] = pynvml
            self._gpu_probe["_last_util"] = float(util.gpu)
            self._gpu_probe["_last_mem_used_mb"] = round(mem.used / (1024.0 * 1024.0), 1)
        except Exception as exc:
            self._gpu_probe = {
                "available": False,
                "source": "unavailable",
                "note": f"GPU metrics degraded: pynvml probe failed ({type(exc).__name__})",
            }
        return self._gpu_probe

    def _gpu_metrics(self) -> dict[str, Any]:
        probe = self._probe_gpu()
        if not probe.get("available"):
            return {
                "utilization_percent": None,
                "memory_used_mb": None,
                "source": probe.get("source", "unavailable"),
                "note": probe.get("note", "GPU metrics unavailable"),
            }
        try:
            pynvml = probe["_pynvml"]
            handle = probe["_handle"]
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "utilization_percent": float(util.gpu),
                "memory_used_mb": round(mem.used / (1024.0 * 1024.0), 1),
                "source": "pynvml",
                "note": probe.get("note", ""),
            }
        except Exception as exc:
            return {
                "utilization_percent": None,
                "memory_used_mb": None,
                "source": "unavailable",
                "note": f"GPU metrics degraded: pynvml read failed ({type(exc).__name__})",
            }

    def sample(self) -> dict[str, Any]:
        now_wall = time.monotonic()
        proc_cpu = time.process_time()
        cpu_process_percent: float | None = None
        if self._last_wall is not None and self._last_proc_cpu is not None:
            wall_dt = now_wall - self._last_wall
            if wall_dt > 1e-6:
                cpu_process_percent = max(
                    0.0, (proc_cpu - self._last_proc_cpu) / wall_dt * 100.0
                )
        self._last_wall = now_wall
        self._last_proc_cpu = proc_cpu

        proc_mem_mb = self._process_memory_mb()
        sys_mem = self._system_memory()
        gpu = self._gpu_metrics()
        return {
            "cpu_process_percent": (
                round(cpu_process_percent, 2) if cpu_process_percent is not None else None
            ),
            "memory_process_mb": proc_mem_mb,
            "memory_total_mb": sys_mem.get("total_mb"),
            "memory_used_mb": sys_mem.get("used_mb"),
            "memory_percent": sys_mem.get("percent"),
            "gpu_utilization_percent": gpu.get("utilization_percent"),
            "gpu_memory_used_mb": gpu.get("memory_used_mb"),
            "gpu_source": gpu.get("source"),
            "gpu_note": gpu.get("note"),
        }
