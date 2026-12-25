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
) -> str:
    """Build the complete init script with runtime configuration prepended."""
    config_json = json.dumps(
        {
            "slot": slot,
            "preservePhysical": preserve_physical,
            "showHud": show_hud,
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
