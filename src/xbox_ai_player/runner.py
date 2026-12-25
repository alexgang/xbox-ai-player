"""Dual-loop real-time orchestrator connecting capture, Gemini, co-op comms, and 60Hz gamepad."""

from __future__ import annotations

import asyncio
import time
from collections import deque

from xbox_ai_player.agent.base import AgentObservation, BaseAgent
from xbox_ai_player.capture.browser_capture import BrowserFrameCapturer, CapturedFrame
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.coop_comms import CoopCommandBus


class DualLoopRunner:
    """Runs the 60Hz action scheduler concurrently with the async Gemini vision loop."""

    def __init__(
        self,
        *,
        config: AppConfig,
        capturer: BrowserFrameCapturer,
        safety: SafetyGuard,
        scheduler: PreemptiveActionScheduler,
        agent: BaseAgent,
        comms: CoopCommandBus,
    ) -> None:
        self.config = config
        self.capturer = capturer
        self.safety = safety
        self.scheduler = scheduler
        self.agent = agent
        self.comms = comms
        self._frame_ring: deque[CapturedFrame] = deque(maxlen=6)

    def _pick_previous_frame(self, current: CapturedFrame) -> CapturedFrame | None:
        """Select a prior frame at least motion_frame_gap_ms older for motion awareness."""
        min_gap_s = self.config.motion_frame_gap_ms / 1000.0
        for frame in reversed(self._frame_ring):
            if (current.timestamp - frame.timestamp) >= min_gap_s:
                return frame
        return self._frame_ring[-1] if self._frame_ring else None

    async def run(self, *, max_cycles: int | None = None) -> None:
        """Start both loops and run until /stop, Ctrl+C, or max_cycles."""
        await self.scheduler.start()
        self.comms.start_stdin_listener()

        cycle = 0
        min_interval_s = self.config.decision_interval_ms / 1000.0

        try:
            while not self.comms.stop_requested:
                if max_cycles is not None and cycle >= max_cycles:
                    break

                # Sync pause state with safety guard
                if self.comms.paused:
                    if not self.safety.paused:
                        await self.safety.set_paused(True)
                        await self.scheduler.clear_and_neutralize()
                        await self.safety.set_overlay(
                            {
                                "status": "PAUSED",
                                "tactic": "waiting for /resume",
                                "callout": self.comms.get_active_order_text() or "-",
                                "latency": "-",
                            }
                        )
                    await asyncio.sleep(0.1)
                    continue
                elif self.safety.paused:
                    await self.safety.set_paused(False)

                cycle_start = time.monotonic()
                layout = self.comms.coop_layout
                current_frame = await self.capturer.capture(coop_layout=layout)
                prev_frame = self._pick_previous_frame(current_frame)
                self._frame_ring.append(current_frame)

                order_text = self.comms.get_active_order_text()
                obs = AgentObservation(
                    current_frame=current_frame,
                    previous_frame=prev_frame,
                    coop_layout=layout,
                    teammate_order=order_text,
                    recent_actions=self.scheduler.recent_actions_summary,
                )

                plan = await self.agent.decide(obs)
                cycle += 1

                if self.comms.stop_requested or self.comms.paused:
                    continue

                await self.scheduler.submit_plan(plan)

                latency_ms = (time.monotonic() - cycle_start) * 1000.0
                await self.safety.set_overlay(
                    {
                        "status": "URGENT" if plan.urgent else "ACTIVE",
                        "tactic": plan.tactic[:48] or "-",
                        "callout": (order_text or "-")[:48],
                        "latency": f"{latency_ms:.0f}ms",
                    }
                )
                print(
                    f"[Cycle {cycle:04d} | {latency_ms:4.0f}ms | {current_frame.source}] "
                    f"{'!' if plan.urgent else ' '} {plan.tactic} | steps={len(plan.actions)} | {plan.situation}",
                    flush=True,
                )

                elapsed = time.monotonic() - cycle_start
                if elapsed < min_interval_s:
                    await asyncio.sleep(min_interval_s - elapsed)
        finally:
            await self.safety.trigger_estop()
            await self.scheduler.stop()
