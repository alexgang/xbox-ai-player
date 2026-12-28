"""Playwright-backed virtual Xbox gamepad controller (Route A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xbox_ai_player.controller.safety import ControllerBackend
from xbox_ai_player.controller.types import GamepadState

_INJECT_JS_PATH = Path(__file__).with_name("inject_gamepad.js")


def build_init_script(
    *,
    slot: int = 0,
    preserve_physical: bool = True,
    show_hud: bool = True,
    watchdog_timeout_ms: int = 800,
    watchdog_check_interval_ms: int = 50,
) -> str:
    """Build the complete init script with runtime configuration prepended."""
    config_json = json.dumps(
        {
            "slot": slot,
            "preservePhysical": preserve_physical,
            "showHud": show_hud,
            "watchdogTimeoutMs": watchdog_timeout_ms,
            "watchdogCheckIntervalMs": watchdog_check_interval_ms,
        }
    )
    script_body = _INJECT_JS_PATH.read_text(encoding="utf-8")
    return f"window.__AI_GAMEPAD_CONFIG__ = {config_json};\n{script_body}"


class WebGamepadBackend(ControllerBackend):
    """Drives the injected virtual Xbox gamepad inside a Playwright Page."""

    def __init__(self, page: Any) -> None:
        self._page = page

    async def connect(self) -> None:
        """Explicitly emit gamepadconnected in case the page loaded late."""
        await self._page.evaluate("() => window.__AI_GAMEPAD__ && window.__AI_GAMEPAD__.connect()")

    async def set_state(self, state: GamepadState) -> None:
        payload = state.to_w3c_payload()
        await self._page.evaluate(
            "(payload) => window.__AI_GAMEPAD__ && window.__AI_GAMEPAD__.setState(payload)",
            payload,
        )

    async def reset(self) -> None:
        await self._page.evaluate("() => window.__AI_GAMEPAD__ && window.__AI_GAMEPAD__.reset()")

    async def heartbeat(self) -> None:
        """Refresh the independent browser-side JS watchdog heartbeat without changing inputs."""
        await self._page.evaluate("() => window.__AI_GAMEPAD__ && window.__AI_GAMEPAD__.heartbeat()")

    async def set_overlay(self, info: dict[str, str]) -> None:
        await self._page.evaluate(
            "(info) => window.__AI_GAMEPAD__ && window.__AI_GAMEPAD__.setOverlay(info)",
            info,
        )

    async def read_state(self) -> dict[str, Any] | None:
        """Read back the current injected gamepad state (for diagnostics & tests)."""
        return await self._page.evaluate(
            "() => window.__AI_GAMEPAD__ ? window.__AI_GAMEPAD__.getState() : null"
        )
