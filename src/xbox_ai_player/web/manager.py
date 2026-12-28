"""Background session & local-bot orchestrator for the NAS Web Console."""

from __future__ import annotations

import asyncio
import os
import time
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


class NasServiceManager:
    """Manages persistent Xbox Remote Play browser + zero-latency local bot loop on NAS."""

    def __init__(
        self,
        config: AppConfig,
        *,
        vnc_port: int = 6080,
        custom_bots_dir: Path | None = None,
        default_loop_hz: float = 16.0,
    ) -> None:
        self.config = config
        self.vnc_port = vnc_port
        self.default_loop_hz = float(default_loop_hz)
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
        self._cycle_count: int = 0
        self._actual_hz: float = 0.0
        self._last_raw_jpeg: bytes | None = None
        self._last_error: str | None = None
        self._lock = asyncio.Lock()

    @property
    def browser_connected(self) -> bool:
        return self._session is not None and not self._session.page.is_closed()

    @property
    def bot_running(self) -> bool:
        return self._running_bot and self._loop_task is not None and not self._loop_task.done()

    async def ensure_browser(self, *, url: str | None = None) -> None:
        """Start the persistent Chromium session inside Xvfb if not already open."""
        async with self._lock:
            if self.browser_connected:
                return
            self._session = BrowserStreamSession(self.config)
            page = await self._session.start(url=url)
            self._backend = WebGamepadBackend(page)
            self._safety = SafetyGuard(
                self._backend,
                allow_guide_button=self.config.allow_guide_button,
                watchdog_timeout_s=self.config.watchdog_timeout_s,
            )
            self._scheduler = PreemptiveActionScheduler(
                self._safety,
                tick_hz=self.config.control_tick_hz,
            )
            self._capturer = BrowserFrameCapturer(page, self.config)
            await self._backend.connect()
            await self._scheduler.start()

    async def start_bot(self, *, bot_mode: str | None = None, loop_hz: float | None = None) -> dict[str, Any]:
        """Start the local zero-latency bot loop."""
        await self.ensure_browser()
        assert self._safety is not None and self._scheduler is not None

        if bot_mode and bot_mode != self._bot_mode:
            self.select_bot(bot_mode)

        self._safety.clear_estop()
        await self._safety.set_paused(False)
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

    async def stop_bot(self, *, estop: bool = False) -> dict[str, Any]:
        """Stop the local bot loop and neutralize all virtual gamepad inputs."""
        self._running_bot = False
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None

        if self._scheduler is not None:
            await self._scheduler.clear_and_neutralize()
        if self._safety is not None:
            if estop:
                await self._safety.trigger_estop()
            else:
                await self._safety.reset()
            await self._safety.set_overlay(
                {
                    "status": "E-STOP" if estop else "STOPPED",
                    "tactic": "controller centered",
                    "callout": "-",
                    "latency": "-",
                }
            )
        return self.get_status()

    async def set_paused(self, paused: bool) -> dict[str, Any]:
        self._comms.handle_line("/pause" if paused else "/resume")
        if self._safety is not None:
            await self._safety.set_paused(paused)
            if paused and self._scheduler is not None:
                await self._scheduler.clear_and_neutralize()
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

    async def manual_tap(self, button: str, duration_ms: int = 110) -> dict[str, Any]:
        """Send a one-shot button press from the mobile UI (great for Brotato shop!)."""
        await self.ensure_browser()
        assert self._scheduler is not None and self._safety is not None
        if self._safety.estop_active:
            self._safety.clear_estop()
        was_paused = self._safety.paused
        if was_paused:
            await self._safety.set_paused(False)

        plan = ActionPlan(
            situation="manual phone button tap",
            tactic=f"tap-{button}",
            urgent=True,
            actions=[ActionStep(buttons=[button], duration_ms=duration_ms, note=f"manual {button}")],
        )
        await self._scheduler.submit_plan(plan)
        if was_paused:
            await asyncio.sleep(duration_ms / 1000.0 + 0.03)
            await self._safety.set_paused(True)
        return {"ok": True, "button": button}

    def get_frame_jpeg(self, *, radar: bool = True) -> bytes | None:
        if radar and isinstance(self._bot, LocalBotPolicy) and self._bot.debug_jpeg:
            return self._bot.debug_jpeg
        return self._last_raw_jpeg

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
            }
            params = self._bot.get_params()

        return {
            "browser_connected": self.browser_connected,
            "bot_running": self.bot_running,
            "paused": self._comms.paused,
            "estop": self._safety.estop_active if self._safety else False,
            "bot_mode": self._bot_mode,
            "cycle_count": self._cycle_count,
            "actual_hz": round(self._actual_hz, 1),
            "active_order": self._comms.get_active_order_text(),
            "vnc_port": self.vnc_port,
            "telemetry": telemetry_dict,
            "params": params,
            "last_error": self._last_error,
        }

    async def _bot_loop(self, *, loop_hz: float) -> None:
        assert self._capturer is not None
        assert self._scheduler is not None
        assert self._safety is not None

        interval_s = 1.0 / loop_hz
        prev_frame = None
        last_tick = time.monotonic()

        while self._running_bot and self.browser_connected:
            t0 = time.monotonic()
            try:
                if self._comms.paused or self._safety.estop_active:
                    await asyncio.sleep(0.1)
                    continue

                frame = await self._capturer.capture(coop_layout="shared")
                self._last_raw_jpeg = frame.full_jpeg

                obs = AgentObservation(
                    current_frame=frame,
                    previous_frame=prev_frame,
                    coop_layout="shared",
                    teammate_order=self._comms.get_active_order_text(),
                    recent_actions=self._scheduler.recent_actions_summary,
                )
                prev_frame = frame

                plan = await self._bot.decide(obs)
                await self._scheduler.submit_plan(plan)

                self._cycle_count += 1
                now = time.monotonic()
                dt_cycle = max(0.001, now - last_tick)
                last_tick = now
                self._actual_hz = 0.8 * self._actual_hz + 0.2 * (1.0 / dt_cycle)

                proc_ms = (
                    self._bot.telemetry.process_ms
                    if isinstance(self._bot, LocalBotPolicy)
                    else (now - t0) * 1000.0
                )
                await self._safety.set_overlay(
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
                self._last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(0.25)

            elapsed = time.monotonic() - t0
            if elapsed < interval_s:
                await asyncio.sleep(interval_s - elapsed)

    async def shutdown(self) -> None:
        """Gracefully stop bot, neutralize gamepad, and close browser."""
        await self.stop_bot(estop=True)
        if self._scheduler is not None:
            await self._scheduler.stop()
        if self._session is not None:
            await self._session.close()
            self._session = None
