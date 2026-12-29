"""Background session & local-bot orchestrator for the NAS Web Console."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xbox_ai_player.agent.base import AgentObservation, BaseAgent, DemoScriptAgent
from xbox_ai_player.bots.base import LocalBotPolicy, load_custom_bot_from_file
from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot
from xbox_ai_player.capture.browser_capture import BrowserFrameCapturer, BrowserStreamSession
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep
from xbox_ai_player.controller.web_gamepad import WebGamepadBackend
from xbox_ai_player.coop_comms import CoopCommandBus
from xbox_ai_player.metrics import (
    PerformanceMonitor,
    PipelineContext,
    PipelineTimelineRecord,
    SystemMetricsSampler,
)

logger = logging.getLogger(__name__)


class EmergencyStopActiveError(RuntimeError):
    """Raised when an operation attempts to actuate controls while E-STOP is latched."""


class NeutralizationError(RuntimeError):
    """Raised when resetting E-STOP fails to confirm controller neutralization."""


@dataclass
class CleanupResult:
    """Structured outcome of tearing down a browser + control session.

    Separates "old control session confirmed invalid" (scheduler stopped and
    browser session closed) from "controller confirmed neutral" and from
    "cleanup failed / state unknown" (``error`` / False flags).
    """

    had_resources: bool
    scheduler_stopped: bool
    session_closed: bool
    neutralized: bool
    error: str | None = None

    @property
    def old_control_session_invalidated(self) -> bool:
        """Old control path is confirmed unable to drive inputs."""
        return self.scheduler_stopped and self.session_closed

    @property
    def succeeded(self) -> bool:
        return (
            self.scheduler_stopped
            and self.session_closed
            and self.neutralized
            and self.error is None
        )


class NasServiceManager:
    """Manages persistent Xbox Remote Play browser + zero-latency local bot loop on NAS."""

    def __init__(
        self,
        config: AppConfig,
        *,
        vnc_port: int = 6080,
        custom_bots_dir: Path | None = None,
        default_loop_hz: float = 16.0,
        reconnect_base_delay_s: float = 1.0,
        reconnect_max_delay_s: float = 30.0,
        clock: Any = time.perf_counter,
        estop_neutralize_timeout_s: float = 1.0,
        in_flight_cancel_timeout_s: float = 0.5,
    ) -> None:
        self.config = config
        self.vnc_port = vnc_port
        self.default_loop_hz = float(default_loop_hz)
        self._clock = clock
        self._reconnect_base_delay_s = max(0.05, float(reconnect_base_delay_s))
        self._reconnect_max_delay_s = max(self._reconnect_base_delay_s, float(reconnect_max_delay_s))
        self._estop_neutralize_timeout_s = max(0.05, float(estop_neutralize_timeout_s))
        self._in_flight_cancel_timeout_s = max(0.05, float(in_flight_cancel_timeout_s))
        env_bots = os.getenv("XBOX_CUSTOM_BOTS_DIR")
        if custom_bots_dir is not None:
            self.custom_bots_dir = custom_bots_dir
        elif env_bots:
            self.custom_bots_dir = Path(env_bots)
        else:
            nas_dir = Path("/data/custom_bots")
            self.custom_bots_dir = (
                nas_dir if nas_dir.exists() else (Path.home() / ".xbox-ai-player" / "custom_bots")
            )

        self._session: BrowserStreamSession | None = None
        self._backend: WebGamepadBackend | None = None
        self._safety: SafetyGuard | None = None
        self._scheduler: PreemptiveActionScheduler | None = None
        self._capturer: BrowserFrameCapturer | None = None

        self._bot_mode: str = "brotato"
        self._bot: BaseAgent = BrotatoPotentialFieldBot(BrotatoBotConfig())
        self._comms = CoopCommandBus(initial_layout="shared", order_ttl_s=40.0)

        self._loop_task: asyncio.Task[None] | None = None
        self._running_bot: bool = False
        self._estop_latched: bool = False
        self._neutralization_confirmed: bool = True
        self._control_generation: int = 0
        self._session_generation: int = 0
        self._stale_decision_drops: int = 0
        self._error_count: int = 0
        self._cycle_count: int = 0
        self._actual_hz: float = 0.0
        self._prev_frame: Any = None
        self._last_raw_jpeg: bytes | None = None
        self._last_error: str | None = None
        self._reconnect_failures: int = 0
        self._retry_delay_s: float = 0.0
        self._next_retry_ts: float = 0.0
        self._browser_reconnect_count: int = 0
        self._had_browser_before: bool = False
        self._active_connect_tasks: set[asyncio.Task[Any]] = set()
        self._in_flight_control_tasks: set[asyncio.Task[Any]] = set()
        self._pause_epoch: int = 0
        self._pause_intent_version: int = 0
        self._start_intent_version: int = 0
        self._last_estop_latch_latency_s: float = 0.0
        self._last_estop_neutralize_latency_s: float = 0.0
        self._estop_latch_sample_count: int = 0
        # JS-side watchdog count is NOT collected by default; None means UNKNOWN,
        # never a silent 0. Set explicitly when a future collector reads getState().
        self._js_watchdog_trigger_count: int | None = None
        self._metrics = PerformanceMonitor()
        self._system_sampler = SystemMetricsSampler()
        self._next_frame_id: int = 0
        self._next_decision_id: int = 0
        self._lock = asyncio.Lock()
        self._control_lock = asyncio.Lock()

    def _record_error(self, context: str, exc: BaseException) -> str:
        self._error_count += 1
        msg = f"{context}: {type(exc).__name__}: {exc}"
        self._last_error = msg
        logger.warning("%s", msg)
        return msg

    def clock_now(self) -> float:
        """Current monotonic timestamp in this manager's clock domain."""
        return self._clock()

    def set_js_watchdog_trigger_count(self, count: int | None) -> None:
        """Record the browser-side JS watchdog count when collected; None means unknown."""
        self._js_watchdog_trigger_count = None if count is None else max(0, int(count))

    @asynccontextmanager
    async def _track_control_task(self):
        """Register the current task as an in-flight control operation (cancellable by E-STOP)."""
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._in_flight_control_tasks.add(cur_task)
        try:
            yield
        finally:
            if cur_task is not None:
                self._in_flight_control_tasks.discard(cur_task)

    def _reset_bot_session_state(self) -> None:
        self._prev_frame = None
        self._last_raw_jpeg = None
        if isinstance(self._bot, LocalBotPolicy):
            try:
                self._bot.on_session_reset()
            except Exception as exc:
                self._record_error("bot_session_reset", exc)

    def _advance_backoff(self) -> float:
        """Overflow-safe incremental capped exponential backoff."""
        self._reconnect_failures += 1
        if self._retry_delay_s <= 0.0:
            self._retry_delay_s = self._reconnect_base_delay_s
        else:
            self._retry_delay_s = min(
                self._reconnect_max_delay_s,
                max(self._reconnect_base_delay_s, self._retry_delay_s * 2.0),
            )
        self._next_retry_ts = self._clock() + self._retry_delay_s
        return self._retry_delay_s

    def _reset_backoff(self) -> None:
        self._reconnect_failures = 0
        self._retry_delay_s = 0.0
        self._next_retry_ts = 0.0

    @property
    def estop_active(self) -> bool:
        return self._estop_latched or (self._safety is not None and self._safety.estop_active)

    @property
    def browser_connected(self) -> bool:
        session = self._session
        if session is None:
            return False
        try:
            is_conn = getattr(session, "is_connected", None)
            if isinstance(is_conn, bool):
                return is_conn
            return not session.page.is_closed()
        except Exception:
            return False

    @property
    def bot_running(self) -> bool:
        return self._running_bot and self._loop_task is not None and not self._loop_task.done()

    @property
    def control_state(self) -> str:
        if self.estop_active:
            return "E-STOP"
        if self._comms.paused:
            return "PAUSED"
        if self.bot_running:
            return "RUNNING"
        return "STOPPED"

    async def _cleanup_browser_locked(self) -> CleanupResult:
        """Tear down scheduler/browser while holding ``self._lock``.

        Returns a structured result instead of silently recording errors so
        callers can distinguish confirmed invalidation/neutralization from
        cleanup failure or unknown state.
        """
        scheduler = self._scheduler
        safety = self._safety
        session = self._session
        had_resources = scheduler is not None or safety is not None or session is not None
        self._session = None
        self._backend = None
        self._safety = None
        self._scheduler = None
        self._capturer = None
        if had_resources:
            self._session_generation += 1
            self._control_generation += 1
        self._reset_bot_session_state()

        scheduler_stopped = True
        neutralized = True
        session_closed = True
        errors: list[str] = []

        if scheduler is not None:
            try:
                await scheduler.stop()
            except Exception as exc:
                scheduler_stopped = False
                neutralized = False
                errors.append(self._record_error("scheduler_stop", exc))
                self._metrics.increment_counter("neutralize_failure_count")
                # Retain failed resources so a later cleanup/reset can retry confirmation.
                self._scheduler = scheduler
                self._safety = safety
        elif safety is not None:
            try:
                await safety.reset()
            except Exception as exc:
                scheduler_stopped = False
                neutralized = False
                errors.append(self._record_error("cleanup_neutralize", exc))
                self._metrics.increment_counter("neutralize_failure_count")
                self._safety = safety

        if session is not None:
            try:
                await session.close()
            except Exception as exc:
                session_closed = False
                errors.append(self._record_error("session_close", exc))
                # Retain the handle so a later cleanup/reset can retry closing it.
                self._session = session

        return CleanupResult(
            had_resources=had_resources,
            scheduler_stopped=scheduler_stopped,
            session_closed=session_closed,
            neutralized=neutralized,
            error="; ".join(errors) if errors else None,
        )

    async def ensure_browser(self, *, url: str | None = None, respect_backoff: bool = False) -> bool:
        """Start the persistent browser session atomically with cancel-safe cleanup and backoff."""
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._active_connect_tasks.add(cur_task)
        try:
            async with self._lock:
                if self.browser_connected:
                    return True

                if self._session is not None or self._scheduler is not None:
                    await self._cleanup_browser_locked()

                if respect_backoff and self._clock() < self._next_retry_ts:
                    return False

                session = BrowserStreamSession(self.config)
                scheduler: PreemptiveActionScheduler | None = None
                try:
                    page = await session.start(url=url)
                    backend = WebGamepadBackend(page)
                    safety = SafetyGuard(
                        backend,
                        allow_guide_button=self.config.allow_guide_button,
                        watchdog_timeout_s=self.config.watchdog_timeout_s,
                    )
                    scheduler = PreemptiveActionScheduler(
                        safety,
                        tick_hz=self.config.control_tick_hz,
                        decision_timeout_s=self.config.watchdog_timeout_s,
                        monitor=self._metrics,
                    )
                    capturer = BrowserFrameCapturer(page, self.config)
                    if self._estop_latched:
                        await safety.trigger_estop()
                    if self._comms.paused:
                        await safety.set_paused(True)
                    await backend.connect()
                    await scheduler.start()
                except BaseException as exc:
                    if scheduler is not None:
                        try:
                            await scheduler.stop()
                        except Exception as stop_exc:
                            self._record_error("partial_scheduler_stop", stop_exc)
                    try:
                        await session.close()
                    except Exception as close_exc:
                        self._record_error("partial_session_close", close_exc)
                    self._session = None
                    self._backend = None
                    self._safety = None
                    self._scheduler = None
                    self._capturer = None
                    if isinstance(exc, asyncio.CancelledError):
                        logger.info("Browser startup cancelled; partial resources cleaned up.")
                    else:
                        self._record_error("browser_start", exc)
                        self._advance_backoff()
                    raise

                self._session = session
                self._backend = backend
                self._safety = safety
                self._scheduler = scheduler
                self._capturer = capturer
                self._session_generation += 1
                self._reset_bot_session_state()
                self._last_error = None
                self._reset_backoff()
                if self._had_browser_before:
                    self._browser_reconnect_count += 1
                    self._metrics.increment_counter("browser_reconnect_count")
                self._had_browser_before = True
                return True
        finally:
            if cur_task is not None:
                self._active_connect_tasks.discard(cur_task)

    async def reconnect_browser(
        self,
        *,
        url: str | None = None,
        respect_backoff: bool = False,
    ) -> dict[str, Any]:
        """Invalidate old actions, neutralize controller, and force-rebuild the browser session."""
        async with self._track_control_task():
            cur_task = asyncio.current_task()
            if cur_task is not None:
                self._active_connect_tasks.add(cur_task)
            try:
                try:
                    await asyncio.wait_for(
                        self._neutralize_for_reconnect(),
                        timeout=self._estop_neutralize_timeout_s,
                    )
                except Exception as exc:
                    self._record_error("reconnect_neutralize", exc)
                    self._metrics.increment_counter("neutralize_failure_count")
                async with self._lock:
                    if self._session is not None or self._scheduler is not None:
                        await self._cleanup_browser_locked()
                await self.ensure_browser(url=url, respect_backoff=respect_backoff)
            finally:
                if cur_task is not None:
                    self._active_connect_tasks.discard(cur_task)
            return self.get_status()

    async def _neutralize_for_reconnect(self) -> None:
        # Generation invalidation happens synchronously before any lock/I/O wait,
        # so stale decisions/taps cannot survive a reconnect request.
        self._control_generation += 1
        async with self._control_lock:
            if self._scheduler is not None:
                await self._scheduler.clear_and_neutralize()
            elif self._safety is not None:
                await self._safety.reset()

    async def _neutralize_controller(self, *, estop: bool) -> None:
        """Neutralize scheduler/safety controller; raises if neutralization is unconfirmed."""
        if self._scheduler is not None:
            await self._scheduler.clear_and_neutralize()
        if self._safety is not None:
            if estop:
                await self._safety.trigger_estop()
            else:
                await self._safety.set_paused(False)
                await self._safety.reset()

    async def _neutralize_for_reset(self) -> None:
        """Neutralize controller for E-STOP reset; raises if unconfirmed."""
        if self._scheduler is not None:
            await self._scheduler.clear_and_neutralize()
        elif self._safety is not None:
            await self._safety.reset()

    async def _apply_stop_overlay_locked(self, *, estop: bool, neutralized: bool) -> None:
        safety = self._safety
        if safety is None:
            return
        try:
            await safety.set_overlay(
                {
                    "status": "E-STOP" if estop else "STOPPED",
                    "tactic": "controller centered" if neutralized else "neutralize failed",
                    "callout": "-",
                    "latency": "-",
                }
            )
        except Exception as exc:
            self._record_error("estop_overlay" if estop else "stop_overlay", exc)

    async def _neutralize_and_overlay(self, *, estop: bool) -> bool:
        """Run neutralization + overlay under ``_control_lock``; bounded by caller wait_for."""
        async with self._control_lock:
            neutralized = True
            try:
                await self._neutralize_controller(estop=estop)
            except Exception as exc:
                neutralized = False
                self._record_error("estop_neutralize" if estop else "stop_neutralize", exc)
            await self._apply_stop_overlay_locked(estop=estop, neutralized=neutralized)
            return neutralized

    async def start_bot(self, *, bot_mode: str | None = None, loop_hz: float | None = None) -> dict[str, Any]:
        """Start the local zero-latency bot loop. Never auto-clears a latched E-STOP."""
        async with self._track_control_task():
            self._start_intent_version += 1
            start_intent_version = self._start_intent_version
            generation = self._control_generation
            if self.estop_active:
                raise EmergencyStopActiveError(
                    "Emergency stop is latched. Call /api/estop/reset explicitly before starting."
                )

            await self.ensure_browser()

            async with self._control_lock:
                if self.estop_active:
                    raise EmergencyStopActiveError(
                        "Emergency stop is latched. Call /api/estop/reset explicitly before starting."
                    )
                if generation != self._control_generation:
                    # Overlapping Start clicks (newer intent) or an already-running bot
                    # are coalesced; a STOP/E-STOP/Reset boundary invalidates the request.
                    if start_intent_version != self._start_intent_version or self.bot_running:
                        return self.get_status()
                    raise EmergencyStopActiveError(
                        "Start request expired across STOP/E-STOP/reset boundary."
                    )
                assert self._safety is not None and self._scheduler is not None

                if bot_mode and bot_mode != self._bot_mode:
                    self.select_bot(bot_mode)

                await self._safety.set_paused(False)
                self._pause_epoch += 1
                # Start also advances the control generation so decisions/taps issued
                # before Start can never be applied after it.
                self._control_generation += 1
                self._comms.handle_line("/resume")
                self._last_error = None

                if self.bot_running:
                    return self.get_status()

                effective_hz = self.default_loop_hz if (loop_hz is None or loop_hz <= 0) else loop_hz
                self._running_bot = True
                self._loop_task = asyncio.create_task(
                    self._bot_loop(loop_hz=max(2.0, min(60.0, effective_hz))),
                    name="nas-local-bot-loop",
                )
                return self.get_status()

    async def stop_bot(
        self,
        *,
        estop: bool = False,
        request_started_ts: float | None = None,
    ) -> dict[str, Any]:
        """Stop the local bot loop, bump control generation, cancel active connects, and neutralize.

        For ``estop=True`` the logical E-STOP latch, control generation bump and
        in-flight task cancellation happen synchronously BEFORE any lock
        acquisition or controller I/O, so a stalled backend write can never delay
        latching. ``request_started_ts`` (same clock domain as ``clock_now()``)
        lets callers measure request-to-latch latency including any pre-handler
        delay. Neutralization afterwards runs with a bounded timeout; if it
        fails/times out the latch is kept and ``neutralization_confirmed`` is False.
        """
        if estop:
            request_ts = self._clock() if request_started_ts is None else request_started_ts
            # --- Synchronous latch: no await before this point ---
            self._estop_latched = True
            self._running_bot = False
            self._control_generation += 1
            if self._safety is not None:
                self._safety.latch_estop()
            self._last_estop_latch_latency_s = max(0.0, self._clock() - request_ts)
            self._metrics.record_sample(
                "estop_latch_latency_ms", self._last_estop_latch_latency_s * 1000.0
            )
            self._estop_latch_sample_count += 1

            cur_task = asyncio.current_task()
            loop_task = self._loop_task
            self._loop_task = None
            to_cancel: list[asyncio.Task[Any]] = []
            if loop_task is not None and loop_task is not cur_task and not loop_task.done():
                to_cancel.append(loop_task)
            for task in list(self._in_flight_control_tasks):
                if task is not cur_task and task not in to_cancel and not task.done():
                    to_cancel.append(task)
            for task in list(self._active_connect_tasks):
                if task is not cur_task and task not in to_cancel and not task.done():
                    to_cancel.append(task)
            for task in to_cancel:
                task.cancel()
            if to_cancel:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*to_cancel, return_exceptions=True),
                        timeout=self._in_flight_cancel_timeout_s,
                    )
                except asyncio.TimeoutError as exc:
                    self._record_error("estop_cancel_in_flight", exc)

            neutralize_started_ts = self._clock()
            neutralized = False
            try:
                neutralized = await asyncio.wait_for(
                    self._neutralize_and_overlay(estop=True),
                    timeout=self._estop_neutralize_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                self._record_error("estop_neutralize_timeout", exc)
            self._last_estop_neutralize_latency_s = max(
                0.0, self._clock() - neutralize_started_ts
            )
            self._metrics.record_sample(
                "estop_neutralize_latency_ms", self._last_estop_neutralize_latency_s * 1000.0
            )
            self._neutralization_confirmed = neutralized
            if not neutralized:
                self._metrics.increment_counter("neutralize_failure_count")
            return self.get_status()

        async with self._track_control_task():
            # --- Synchronous generation invalidation: MUST NOT wait for control I/O ---
            self._running_bot = False
            self._control_generation += 1
            self._pause_epoch += 1
            self._comms.handle_line("/resume")
            loop_task = self._loop_task
            self._loop_task = None

            cur_task = asyncio.current_task()
            to_cancel: list[asyncio.Task[Any]] = []
            if loop_task is not None and loop_task is not cur_task and not loop_task.done():
                to_cancel.append(loop_task)
            for task in list(self._in_flight_control_tasks):
                if task is not cur_task and task not in to_cancel and not task.done():
                    to_cancel.append(task)
            for task in to_cancel:
                task.cancel()
            if to_cancel:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*to_cancel, return_exceptions=True),
                        timeout=self._in_flight_cancel_timeout_s,
                    )
                except asyncio.TimeoutError as exc:
                    self._record_error("stop_cancel_in_flight", exc)

            neutralize_started_ts = self._clock()
            neutralized = False
            try:
                neutralized = await asyncio.wait_for(
                    self._neutralize_and_overlay(estop=False),
                    timeout=self._estop_neutralize_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                self._record_error("stop_neutralize_timeout", exc)
            self._last_estop_neutralize_latency_s = max(
                0.0, self._clock() - neutralize_started_ts
            )
            self._metrics.record_sample(
                "estop_neutralize_latency_ms", self._last_estop_neutralize_latency_s * 1000.0
            )
            self._neutralization_confirmed = neutralized
            if not neutralized:
                self._metrics.increment_counter("neutralize_failure_count")
            return self.get_status()

    async def reset_estop(self) -> dict[str, Any]:
        """Fail-closed E-STOP reset: keeps latch active unless neutralization is confirmed."""
        if self._session is not None and not self.browser_connected:
            async with self._lock:
                if self._session is not None and not self.browser_connected:
                    cleanup = await self._cleanup_browser_locked()
            if not cleanup.succeeded:
                # Cannot confirm the old control session is invalidated / neutral:
                # keep the latch, keep the recovery error visible.
                self._estop_latched = True
                self._neutralization_confirmed = False
                self._metrics.increment_counter("neutralize_failure_count")
                if self._safety is not None:
                    self._safety.latch_estop()
                raise NeutralizationError(
                    "E-STOP remains latched: browser session cleanup failed "
                    f"(scheduler_stopped={cleanup.scheduler_stopped}, "
                    f"session_closed={cleanup.session_closed}, "
                    f"neutralized={cleanup.neutralized}, error={cleanup.error})"
                )

        async with self._track_control_task():
            async with self._control_lock:
                self._estop_latched = True
                if self._session is not None and self._scheduler is None and self._safety is None:
                    self._neutralization_confirmed = False
                    self._metrics.increment_counter("neutralize_failure_count")
                    err_msg = self._record_error(
                        "Controller neutralization failed",
                        RuntimeError("controller state unknown for active browser session"),
                    )
                    raise NeutralizationError(err_msg)

                reset_neutralize_started_ts = self._clock()
                try:
                    await asyncio.wait_for(
                        self._neutralize_for_reset(),
                        timeout=self._estop_neutralize_timeout_s,
                    )
                except Exception as exc:
                    self._neutralization_confirmed = False
                    self._metrics.increment_counter("neutralize_failure_count")
                    if self._safety is not None:
                        self._safety.latch_estop()
                    err_msg = self._record_error("Controller neutralization failed", exc)
                    raise NeutralizationError(err_msg) from exc
                finally:
                    self._last_estop_neutralize_latency_s = max(
                        0.0, self._clock() - reset_neutralize_started_ts
                    )
                    self._metrics.record_sample(
                        "estop_neutralize_latency_ms",
                        self._last_estop_neutralize_latency_s * 1000.0,
                    )

                self._neutralization_confirmed = True
                self._estop_latched = False
                self._running_bot = False
                self._control_generation += 1
                self._pause_epoch += 1
                self._comms.handle_line("/resume")
                self._last_error = None

                if self._safety is not None:
                    self._safety.clear_estop()
                    try:
                        await self._safety.set_paused(False)
                    except Exception as exc:
                        self._record_error("reset_estop_unpause", exc)
                    try:
                        await self._safety.set_overlay(
                            {
                                "status": "STOPPED",
                                "tactic": "E-STOP reset; ready",
                                "callout": "-",
                                "latency": "-",
                            }
                        )
                    except Exception as exc:
                        self._record_error("reset_estop_overlay", exc)
            return self.get_status()

    async def set_paused(self, paused: bool) -> dict[str, Any]:
        async with self._track_control_task():
            # Version every Pause/Resume click synchronously so overlapping clicks can
            # be ordered and a Resume re-checks the latest user intent before applying.
            self._pause_intent_version += 1
            intent_version = self._pause_intent_version
            if not paused and self.estop_active:
                raise EmergencyStopActiveError(
                    "Emergency stop is latched. Reset E-STOP explicitly before resuming."
                )
            async with self._control_lock:
                if intent_version != self._pause_intent_version:
                    # A newer Pause/Resume click superseded this one; let it win.
                    return self.get_status()
                if not paused and self.estop_active:
                    raise EmergencyStopActiveError(
                        "Emergency stop is latched. Reset E-STOP explicitly before resuming."
                    )
                self._comms.handle_line("/pause" if paused else "/resume")
                self._pause_epoch += 1
                # Pause/Resume advance the control generation so decisions/taps taken
                # before Pause are invalid after Resume.
                self._control_generation += 1
                if self._safety is not None:
                    try:
                        await self._safety.set_paused(paused)
                        if paused and self._scheduler is not None:
                            await self._scheduler.clear_and_neutralize()
                    except Exception as exc:
                        self._record_error("pause" if paused else "resume", exc)
            return self.get_status()

    def select_bot(self, bot_mode: str) -> None:
        """Switch active local bot engine without restarting browser."""
        mode = bot_mode.strip().lower()
        if mode == "brotato":
            self._bot = BrotatoPotentialFieldBot(BrotatoBotConfig())
            self._bot_mode = "brotato"
        elif mode == "demo":
            self._bot = DemoScriptAgent()
            self._bot_mode = "demo"
        else:
            raise ValueError(f"Unsupported local bot mode: {bot_mode}")

    def load_custom_script(self, filename: str) -> dict[str, Any]:
        """Hot-reload a Gemini-written LocalBotPolicy script from custom_bots_dir."""
        safe_name = Path(filename).name
        script_path = self.custom_bots_dir / safe_name
        bot = load_custom_bot_from_file(script_path)
        self._bot = bot
        self._bot_mode = f"custom:{safe_name}"
        return self.get_status()

    def update_bot_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if isinstance(self._bot, LocalBotPolicy):
            return self._bot.update_params(params)
        return {}

    def submit_callout(self, text: str) -> str:
        return self._comms.handle_line(text)

    async def submit_decision(
        self,
        plan: ActionPlan,
        *,
        expected_generation: int,
        expected_session_generation: int | None = None,
        max_age_s: float | None = None,
        observed_ts: float | None = None,
        pipeline: PipelineContext | None = None,
    ) -> bool:
        """Submit an async bot decision only if control/session generations still match."""
        async with self._track_control_task():
            async with self._control_lock:
                if (
                    self.estop_active
                    or self._comms.paused
                    or expected_generation != self._control_generation
                    or (
                        expected_session_generation is not None
                        and expected_session_generation != self._session_generation
                    )
                    or self._scheduler is None
                ):
                    self._stale_decision_drops += 1
                    self._record_dropped_timeline(pipeline, "control_gate_rejected")
                    return False
                accepted = await self._scheduler.submit_plan(
                    plan,
                    max_age_s=max_age_s,
                    observed_ts=observed_ts,
                    pipeline=pipeline,
                )
                if not accepted:
                    self._stale_decision_drops += 1
                    self._record_dropped_timeline(pipeline, "scheduler_rejected")
                return accepted

    def _record_dropped_timeline(
        self,
        pipeline: PipelineContext | None,
        reason: str,
    ) -> None:
        """Record a T0-T3 timeline entry when a decision never reached the gamepad."""
        if pipeline is None:
            return
        now = self._clock()
        self._metrics.record_timeline(
            PipelineTimelineRecord(
                frame_id=pipeline.frame_id,
                decision_id=pipeline.decision_id,
                control_generation=pipeline.control_generation,
                session_generation=pipeline.session_generation,
                capture_ms=pipeline.capture_ms,
                vision_ms=pipeline.vision_ms,
                decision_ms=pipeline.decision_ms,
                scheduler_wait_ms=0.0,
                controller_dispatch_ms=0.0,
                observation_age_ms=round(max(0.0, (now - pipeline.t0_ts) * 1000.0), 3),
                action_applied=False,
                t0_ts=pipeline.t0_ts,
                t1_ts=pipeline.t1_ts,
                t2_ts=pipeline.t2_ts,
                t3_ts=pipeline.t3_ts,
                t4_ts=None,
                t5_ts=None,
                drop_reason=reason,
                ocr_ms=round(float(getattr(pipeline, "ocr_ms", 0.0) or 0.0), 3),
                browser_apply_ms=0.0,
                frame_age_ms=round(max(0.0, (now - pipeline.t0_ts) * 1000.0), 3),
            )
        )

    async def _restore_pause_after_tap(self, *, generation: int, pause_epoch: int) -> None:
        """Re-apply actuator pause after a manual tap only if user intent is unchanged."""
        try:
            async with self._control_lock:
                if (
                    pause_epoch != self._pause_epoch
                    or generation != self._control_generation
                    or self.estop_active
                    or not self._comms.paused
                    or self._safety is None
                ):
                    return
                await self._safety.set_paused(True)
        except Exception as exc:
            self._record_error("manual_tap_repause", exc)

    async def manual_tap(self, button: str, duration_ms: int = 110) -> dict[str, Any]:
        """Send a one-shot button press from the mobile UI. Invalidated across E-STOP/STOP/reconnect.

        User pause intent is owned by ``_comms.paused`` and versioned with
        ``_pause_epoch``. While paused, the actuator gate (``SafetyGuard.paused``)
        is lifted only for the duration of the tap and always restored (try/finally)
        unless the user changed pause intent / control generation in the meantime.
        """
        async with self._track_control_task():
            generation = self._control_generation
            if self.estop_active:
                raise EmergencyStopActiveError(
                    "Emergency stop is latched. Reset E-STOP explicitly before manual control."
                )

            await self.ensure_browser()

            restore_paused = False
            pause_epoch = self._pause_epoch
            try:
                async with self._control_lock:
                    if (
                        self.estop_active
                        or generation != self._control_generation
                        or self._scheduler is None
                        or self._safety is None
                    ):
                        raise EmergencyStopActiveError(
                            "Control request expired across STOP/E-STOP/reset boundary."
                        )
                    pause_epoch = self._pause_epoch
                    if self._comms.paused:
                        await self._safety.set_paused(False)
                        restore_paused = True

                    plan = ActionPlan(
                        situation="manual phone button tap",
                        tactic=f"tap-{button}",
                        urgent=True,
                        actions=[
                            ActionStep(
                                buttons=[button],
                                duration_ms=duration_ms,
                                note=f"manual {button}",
                            )
                        ],
                    )
                    await self._scheduler.submit_plan(
                        plan,
                        max_age_s=max(self.config.watchdog_timeout_s, duration_ms / 1000.0 + 0.3),
                    )

                if restore_paused:
                    await asyncio.sleep(duration_ms / 1000.0 + 0.03)
                return {"ok": True, "button": button}
            finally:
                if restore_paused:
                    await self._restore_pause_after_tap(
                        generation=generation,
                        pause_epoch=pause_epoch,
                    )

    def get_frame_jpeg(self, *, radar: bool = True) -> bytes | None:
        if radar and isinstance(self._bot, LocalBotPolicy) and self._bot.debug_jpeg:
            return self._bot.debug_jpeg
        return self._last_raw_jpeg

    def _metric_counter_overrides(self) -> dict[str, Any]:
        overrides: dict[str, Any] = {
            "browser_reconnect_count": self._browser_reconnect_count,
            "watchdog_js_trigger_count": self._js_watchdog_trigger_count,
        }
        scheduler = self._scheduler
        if scheduler is not None:
            overrides["expired_plan_count"] = scheduler.expired_plan_count
            overrides["incorrect_expiration_count"] = scheduler.incorrect_expiration_count
        ocr_false_hits = getattr(self._bot, "ocr_cache_false_hits", None)
        if ocr_false_hits is not None:
            overrides["ocr_cache_false_hit_count"] = int(ocr_false_hits)
            overrides["ocr_cache_false_hit_heuristic_count"] = int(ocr_false_hits)
        python_watchdog = (
            int(self._safety.watchdog_trigger_count) if self._safety is not None else 0
        )
        overrides["watchdog_trigger_count"] = python_watchdog
        overrides["watchdog_python_trigger_count"] = python_watchdog
        return overrides

    def get_metrics_snapshot(self) -> dict[str, Any]:
        """Return Phase 2.0B metric aggregates, counters, KPI comparison & system usage."""
        return self._metrics.snapshot(
            system=self._system_sampler.sample(),
            counter_overrides=self._metric_counter_overrides(),
        )

    def get_timeline_records(self, *, limit: int | None = 200) -> list[dict[str, Any]]:
        return self._metrics.timeline_records(limit=limit)

    def export_metrics_json(self) -> dict[str, Any]:
        return self._metrics.export_json(
            system=self._system_sampler.sample(),
            counter_overrides=self._metric_counter_overrides(),
        )

    def export_metrics_json_text(self) -> str:
        return self._metrics.export_json_text(
            system=self._system_sampler.sample(),
            counter_overrides=self._metric_counter_overrides(),
        )

    def export_metrics_csv(self) -> str:
        return self._metrics.timeline_csv()

    def export_metrics_summary_csv(self) -> str:
        """Export P50/P95/P99 aggregate metrics CSV."""
        return self._metrics.summary_csv()

    def get_status(self) -> dict[str, Any]:
        telemetry_dict: dict[str, Any] = {}
        params: dict[str, Any] = {}
        if isinstance(self._bot, LocalBotPolicy):
            t = self._bot.telemetry
            telemetry_dict = {
                "bot_name": t.bot_name,
                "phase": t.phase,
                "process_ms": t.process_ms,
                "self_pos": list(t.self_pos),
                "danger_level": t.danger_level,
                "threat_count": t.threat_count,
                "loot_count": t.loot_count,
                "stick_vector": list(t.stick_vector),
                "note": t.note,
                "extra": dict(t.extra) if getattr(t, "extra", None) else {},
                "vision_ms": t.vision_ms,
                "decision_ms": t.decision_ms,
                "ocr_inference_ms": t.ocr_inference_ms,
                "ocr_inference_ran": t.ocr_inference_ran,
            }
            params = self._bot.get_params()

        retry_after_s = (
            round(max(0.0, self._next_retry_ts - self._clock()), 2)
            if (not self.browser_connected and self._next_retry_ts > 0)
            else 0.0
        )
        python_watchdog = (
            self._safety.watchdog_trigger_count if self._safety is not None else 0
        )
        return {
            "browser_connected": self.browser_connected,
            "browser_reconnect_count": self._browser_reconnect_count,
            "browser_retry_after_s": retry_after_s,
            "bot_running": self.bot_running,
            "paused": self._comms.paused,
            "estop": self.estop_active,
            "estop_latch_latency_ms": round(self._last_estop_latch_latency_s * 1000.0, 3),
            "estop_latch_latency_sample_count": self._estop_latch_sample_count,
            "estop_neutralize_latency_ms": round(
                self._last_estop_neutralize_latency_s * 1000.0, 3
            ),
            "neutralization_confirmed": self._neutralization_confirmed,
            "control_state": self.control_state,
            "control_generation": self._control_generation,
            "session_generation": self._session_generation,
            "pause_epoch": self._pause_epoch,
            "stale_decision_drops": self._stale_decision_drops,
            "scheduler_running": bool(self._scheduler is not None and self._scheduler.running),
            "scheduler_last_fault": (
                self._scheduler.last_fault if self._scheduler is not None else None
            ),
            "safety_state_unknown": bool(
                self._safety is not None and self._safety.applied_state_unknown
            ),
            # Legacy Python-side alias kept for compatibility; JS side is separate
            # and is null (unknown) unless actually collected.
            "watchdog_trigger_count": python_watchdog,
            "watchdog_python_trigger_count": python_watchdog,
            "watchdog_js_trigger_count": self._js_watchdog_trigger_count,
            "watchdog_js_trigger_count_collected": self._js_watchdog_trigger_count is not None,
            "watchdog_trigger_counts": {
                "python": python_watchdog,
                "js": self._js_watchdog_trigger_count,
                "js_collected": self._js_watchdog_trigger_count is not None,
            },
            "error_count": self._error_count,
            "bot_mode": self._bot_mode,
            "cycle_count": self._cycle_count,
            "actual_hz": round(self._actual_hz, 1),
            "active_order": self._comms.get_active_order_text(),
            "vnc_port": self.vnc_port,
            "telemetry": telemetry_dict,
            "params": params,
            "last_error": self._last_error,
        }

    def _extract_bot_timings(
        self,
        decide_started_ts: float,
        decision_ready_ts: float,
    ) -> tuple[float, float, float, bool, str]:
        """Return (vision_ms, decision_ms, ocr_ms, ocr_ran, phase) for the last decide()."""
        total_ms = max(0.0, (decision_ready_ts - decide_started_ts) * 1000.0)
        if isinstance(self._bot, LocalBotPolicy):
            t = self._bot.telemetry
            phase = str(getattr(t, "phase", "") or "")
            vision_ms = max(0.0, float(getattr(t, "vision_ms", 0.0) or 0.0))
            decision_ms = max(0.0, float(getattr(t, "decision_ms", 0.0) or 0.0))
            ocr_ms = max(0.0, float(getattr(t, "ocr_inference_ms", 0.0) or 0.0))
            ocr_ran = bool(getattr(t, "ocr_inference_ran", False))
            if vision_ms <= 0.0 and decision_ms <= 0.0:
                decision_ms = total_ms
            vision_ms = min(vision_ms, total_ms)
            decision_ms = min(decision_ms, max(0.0, total_ms - vision_ms))
            return vision_ms, decision_ms, ocr_ms, ocr_ran, phase
        return 0.0, total_ms, 0.0, False, ""

    async def _bot_loop(self, *, loop_hz: float) -> None:
        interval_s = 1.0 / loop_hz
        last_tick = self._clock()
        seen_session_gen = self._session_generation

        while self._running_bot:
            t0 = self._clock()
            try:
                if self.estop_active or self._comms.paused:
                    await asyncio.sleep(0.1)
                    continue

                if not self.browser_connected:
                    self._prev_frame = None
                    self._metrics.record_frame_drop("disconnected")
                    if not self._last_error:
                        self._last_error = "Browser disconnected; waiting to reconnect."
                    try:
                        await self.ensure_browser(respect_backoff=True)
                    except Exception as exc:
                        self._record_error("bot_loop_reconnect", exc)
                    await asyncio.sleep(0.25)
                    continue

                if seen_session_gen != self._session_generation:
                    self._prev_frame = None
                    seen_session_gen = self._session_generation

                capturer = self._capturer
                safety = self._safety
                if capturer is None or safety is None:
                    self._metrics.record_frame_drop("capturer_unavailable")
                    await asyncio.sleep(0.1)
                    continue

                gen = self._control_generation
                sess_gen = self._session_generation

                # T0 = Python capture request initiation (CapturedFrame.timestamp is
                # taken inside capturer.capture() right before page.evaluate; it is
                # NOT the video frame ready timestamp).
                frame = await capturer.capture(coop_layout="shared")
                capture_done_ts = self._clock()
                capture_ms = max(0.0, (capture_done_ts - frame.timestamp) * 1000.0)
                self._metrics.record_capture(capture_ts=frame.timestamp, capture_ms=capture_ms)
                if sess_gen != self._session_generation:
                    self._metrics.record_frame_drop("session_changed")
                    continue
                self._next_frame_id += 1
                frame_id = self._next_frame_id
                self._last_raw_jpeg = frame.full_jpeg

                obs = AgentObservation(
                    current_frame=frame,
                    previous_frame=self._prev_frame,
                    coop_layout="shared",
                    teammate_order=self._comms.get_active_order_text(),
                    recent_actions=self._scheduler.recent_actions_summary if self._scheduler else [],
                )

                decide_started_ts = self._clock()
                plan = await self._bot.decide(obs)
                decision_ready_ts = self._clock()
                vision_ms, bot_decision_ms, ocr_ms, ocr_ran, phase = self._extract_bot_timings(
                    decide_started_ts, decision_ready_ts
                )
                if ocr_ran:
                    self._metrics.record_sample("ocr_inference_ms", ocr_ms)
                    self._metrics.increment_counter("ocr_inference_count")
                if phase == "combat":
                    self._metrics.record_sample("combat_vision_latency_ms", vision_ms)
                    self._metrics.record_sample("decision_latency_ms", bot_decision_ms)

                self._next_decision_id += 1
                decision_id = self._next_decision_id
                observation_age_at_decision_ms = max(
                    0.0, (decision_ready_ts - frame.timestamp) * 1000.0
                )
                self._metrics.record_sample("frame_age_ms", observation_age_at_decision_ms)
                if observation_age_at_decision_ms > self._metrics.stale_frame_threshold_ms:
                    self._metrics.record_stale_frame()
                t2_ts = max(
                    capture_done_ts,
                    min(decision_ready_ts, decision_ready_ts - bot_decision_ms / 1000.0),
                )
                pipeline = PipelineContext(
                    frame_id=frame_id,
                    decision_id=decision_id,
                    control_generation=gen,
                    session_generation=sess_gen,
                    t0_ts=frame.timestamp,
                    t1_ts=capture_done_ts,
                    t2_ts=t2_ts,
                    t3_ts=decision_ready_ts,
                    capture_ms=round(capture_ms, 3),
                    vision_ms=round(vision_ms, 3),
                    decision_ms=round(bot_decision_ms, 3),
                    ocr_ms=round(ocr_ms, 3),
                )

                accepted = await self.submit_decision(
                    plan,
                    expected_generation=gen,
                    expected_session_generation=sess_gen,
                    observed_ts=frame.timestamp,
                    pipeline=pipeline,
                )
                if not accepted:
                    continue

                if sess_gen == self._session_generation:
                    self._prev_frame = frame

                self._cycle_count += 1
                now = self._clock()
                dt_cycle = max(0.001, now - last_tick)
                last_tick = now
                self._actual_hz = 0.8 * self._actual_hz + 0.2 * (1.0 / dt_cycle)
                self._metrics.record_sample("bot_loop_hz", 1.0 / dt_cycle)

                proc_ms = (
                    self._bot.telemetry.process_ms
                    if isinstance(self._bot, LocalBotPolicy)
                    else (now - t0) * 1000.0
                )
                await safety.set_overlay(
                    {
                        "status": "URGENT" if plan.urgent else "LOCAL-BOT",
                        "tactic": plan.tactic[:44] or "-",
                        "callout": (obs.teammate_order or "-")[:44],
                        "latency": f"{proc_ms:.1f}ms",
                    }
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_error("bot_loop", exc)
                await asyncio.sleep(0.25)

            elapsed = self._clock() - t0
            if elapsed < interval_s:
                await asyncio.sleep(interval_s - elapsed)

    async def shutdown(self) -> None:
        """Gracefully stop bot, neutralize gamepad, and close browser."""
        await self.stop_bot(estop=True)
        async with self._lock:
            await self._cleanup_browser_locked()
