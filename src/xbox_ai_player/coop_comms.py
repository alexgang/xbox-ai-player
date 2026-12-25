"""Real-time human-to-AI co-op callout channel (non-blocking terminal commands)."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from dataclasses import dataclass

from xbox_ai_player.config import CoopLayout


@dataclass
class TeammateOrder:
    """Latest tactical instruction from the human co-op partner."""

    text: str
    created_at: float
    ttl_s: float = 25.0

    def is_expired(self, now: float) -> bool:
        return (now - self.created_at) > self.ttl_s


class CoopCommandBus:
    """Reads live natural-language callouts and control commands from stdin.

    Supported slash commands:
      /pause                     Pause AI and center controller immediately
      /resume                    Resume AI gameplay
      /stop                      Emergency stop and exit gracefully
      /clear                     Clear current teammate callout
      /layout left|right|top|bottom|shared
                                 Switch split-screen viewport focus on the fly
    Any other non-empty text is forwarded directly to Gemini as the human
    teammate's highest-priority callout (e.g. "过来拉右边的开关", "快闪避然后救我").
    """

    def __init__(
        self,
        *,
        initial_layout: CoopLayout = "right",
        order_ttl_s: float = 25.0,
    ) -> None:
        self._order_ttl_s = order_ttl_s
        self._active_order: TeammateOrder | None = None
        self._layout: CoopLayout = initial_layout
        self._paused: bool = False
        self._stop_requested: bool = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    @property
    def coop_layout(self) -> CoopLayout:
        with self._lock:
            return self._layout

    def get_active_order_text(self, now: float | None = None) -> str | None:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if self._active_order is None:
                return None
            if self._active_order.is_expired(ts):
                self._active_order = None
                return None
            return self._active_order.text

    def handle_line(self, raw_line: str) -> str:
        """Process one input line and return a short feedback message."""
        line = raw_line.strip()
        if not line:
            return ""

        lower = line.lower()
        with self._lock:
            if lower in ("/stop", "/quit", "/exit"):
                self._stop_requested = True
                return "[CO-OP] Emergency stop requested. Neutralizing controller..."
            if lower == "/pause":
                self._paused = True
                return "[CO-OP] AI paused (controller centered)."
            if lower == "/resume":
                self._paused = False
                return "[CO-OP] AI resumed."
            if lower == "/clear":
                self._active_order = None
                return "[CO-OP] Teammate order cleared."
            if lower.startswith("/layout "):
                parts = lower.split()
                if len(parts) == 2 and parts[1] in ("shared", "left", "right", "top", "bottom"):
                    self._layout = parts[1]  # type: ignore[assignment]
                    return f"[CO-OP] Split-screen focus updated -> {self._layout}"
                return "[CO-OP] Usage: /layout shared|left|right|top|bottom"

            self._active_order = TeammateOrder(
                text=line,
                created_at=time.monotonic(),
                ttl_s=self._order_ttl_s,
            )
            return f"[CO-OP] Callout sent to AI: {line}"

    def start_stdin_listener(self) -> None:
        """Start a daemon thread reading teammate commands without blocking asyncio."""
        if self._thread is not None or not sys.stdin or sys.stdin.closed:
            return

        def _reader() -> None:
            while not self.stop_requested:
                try:
                    line = sys.stdin.readline()
                except Exception:
                    break
                if not line:
                    # EOF (e.g. non-interactive process)
                    break
                feedback = self.handle_line(line)
                if feedback:
                    print(feedback, flush=True)

        self._thread = threading.Thread(
            target=_reader,
            name="coop-stdin-listener",
            daemon=True,
        )
        self._thread.start()

    async def wait_for_stop(self) -> None:
        """Await until stop is requested."""
        while not self.stop_requested:
            await asyncio.sleep(0.1)
