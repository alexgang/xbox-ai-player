"""Playwright-backed virtual Xbox gamepad controller (Route A)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from xbox_ai_player.controller.safety import ControllerBackend
from xbox_ai_player.controller.types import GamepadState

_INJECT_JS_PATH = Path(__file__).with_name("inject_gamepad.js")

# Default upper bound for a single in-page control command (Playwright evaluate).
# Keeps a hung renderer/DevTools pipe from blocking control paths indefinitely.
DEFAULT_COMMAND_TIMEOUT_S = 2.0

_CONNECT_JS = """() => {
  const pad = window.__AI_GAMEPAD__;
  if (!pad || typeof pad.connect !== 'function') return false;
  pad.connect();
  return true;
}"""

_SET_STATE_JS = """(payload) => {
  const pad = window.__AI_GAMEPAD__;
  if (!pad || typeof pad.setState !== 'function') return false;
  pad.setState(payload);
  return true;
}"""

# Stage 2/3 of neutralization: run reset() AND read back the in-page controller state.
# The result separates "command executed" from "controller state verified".
_RESET_AND_VERIFY_JS = """() => {
  const pad = window.__AI_GAMEPAD__;
  if (!pad || typeof pad.reset !== 'function') {
    return { executed: false, verified: false, error: 'window.__AI_GAMEPAD__ missing' };
  }
  pad.reset();
  if (typeof pad.getState !== 'function') {
    return { executed: true, verified: false, error: 'getState unavailable' };
  }
  const st = pad.getState();
  const axes = Array.isArray(st && st.axes) ? st.axes.map((v) => Number(v) || 0) : [];
  const buttons = Array.isArray(st && st.buttons) ? st.buttons : [];
  const connected = Boolean(st && st.connected === true);
  const axesNeutral = axes.length === 4 && axes.every((v) => Math.abs(v) <= 1e-3);
  const pressedButtons = [];
  const nonzeroButtons = [];
  buttons.forEach((b, i) => {
    if (!b) return;
    if (b.pressed || b.touched) pressedButtons.push(i);
    else if (Number(b.value) > 1e-4) nonzeroButtons.push(i);
  });
  const buttonsNeutral =
    buttons.length === 17 && pressedButtons.length === 0 && nonzeroButtons.length === 0;
  return {
    executed: true,
    verified: Boolean(connected && axesNeutral && buttonsNeutral),
    object_present: true,
    axes,
    axes_neutral: axesNeutral,
    buttons_neutral: buttonsNeutral,
    pressed_buttons: pressedButtons,
    nonzero_buttons: nonzeroButtons,
    connected,
  };
}"""


class GamepadControlError(RuntimeError):
    """Base error for failures while commanding the in-page virtual gamepad."""


class GamepadCommandError(GamepadControlError):
    """The command could not be delivered/executed in the page (Command Sent/Executed stage)."""


class GamepadVerificationError(GamepadControlError):
    """The command ran, but the in-page controller state could not be verified."""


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
    """Drives the injected virtual Xbox gamepad inside a Playwright Page.

    Every control command is bounded by ``command_timeout_s`` so a stalled
    renderer / DevTools connection cannot block Python control paths forever.
    """

    def __init__(self, page: Any, *, command_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S) -> None:
        self._page = page
        self.command_timeout_s = max(0.05, float(command_timeout_s))

    async def _evaluate_with_timeout(
        self,
        script: str,
        arg: Any = None,
        *,
        stage: str,
    ) -> Any:
        try:
            return await asyncio.wait_for(
                self._page.evaluate(script, arg),
                timeout=self.command_timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise GamepadCommandError(
                f"virtual gamepad {stage} timed out after {self.command_timeout_s:.2f}s"
            ) from exc
        except Exception as exc:
            raise GamepadCommandError(
                f"virtual gamepad {stage} failed: {type(exc).__name__}: {exc}"
            ) from exc

    async def connect(self) -> None:
        """Explicitly emit gamepadconnected in case the page loaded late."""
        ok = await self._evaluate_with_timeout(_CONNECT_JS, stage="connect")
        if ok is not True:
            raise GamepadCommandError(
                "virtual gamepad connect not executed: window.__AI_GAMEPAD__ missing"
            )

    async def set_state(self, state: GamepadState) -> None:
        payload = state.to_w3c_payload()
        ok = await self._evaluate_with_timeout(_SET_STATE_JS, payload, stage="set_state")
        if ok is not True:
            raise GamepadCommandError(
                "virtual gamepad set_state not executed: window.__AI_GAMEPAD__ missing"
            )

    async def reset(self) -> None:
        """Release all inputs and VERIFY the in-page virtual gamepad state.

        Flow stages:
          1. Command Sent: ``reset()`` is dispatched to the injected gamepad.
          2. Command Executed: the JS shim reports whether the virtual gamepad
             object existed and reset() actually ran.
          3. Controller State Verified: read back axes/buttons and require all
             axes centered and every button released.

        Raises:
            GamepadCommandError: Command could not be sent/executed (timeout,
                missing ``window.__AI_GAMEPAD__`` object).
            GamepadVerificationError: Command executed but the controller state
                is not confirmed neutral.

        Note: this confirms the *browser-side* virtual controller state only.
        It does NOT confirm that the Xbox console received or applied the input.
        """
        try:
            result = await asyncio.wait_for(
                self._page.evaluate(_RESET_AND_VERIFY_JS),
                timeout=self.command_timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise GamepadCommandError(
                f"virtual gamepad reset timed out after {self.command_timeout_s:.2f}s"
            ) from exc
        except Exception as exc:
            raise GamepadCommandError(
                f"virtual gamepad reset command failed: {type(exc).__name__}: {exc}"
            ) from exc

        if not isinstance(result, dict):
            raise GamepadVerificationError(
                "virtual gamepad neutral state unverified: page returned no state "
                "(window.__AI_GAMEPAD__ missing)"
            )
        if not result.get("executed"):
            raise GamepadCommandError(
                "virtual gamepad reset not executed: "
                f"{result.get('error') or 'reset() unavailable'}"
            )
        connected = result.get("connected")
        axes = result.get("axes")
        axes_neutral = (
            isinstance(axes, list)
            and len(axes) == 4
            and all(abs(float(v)) <= 1e-3 for v in axes)
        )
        pressed_buttons = result.get("pressed_buttons") or []
        nonzero_buttons = result.get("nonzero_buttons") or []
        buttons_neutral = (
            result.get("buttons_neutral") is True
            and not pressed_buttons
            and not nonzero_buttons
        )
        # Never trust only the page-provided boolean: independently require the
        # virtual gamepad object to be connected with neutral axes and buttons.
        verified = (
            result.get("verified") is True
            and connected is True
            and axes_neutral
            and buttons_neutral
        )
        if not verified:
            raise GamepadVerificationError(
                "virtual gamepad neutral state unverified after reset: "
                f"connected={connected} "
                f"axes={axes} "
                f"pressed_buttons={pressed_buttons} "
                f"nonzero_buttons={nonzero_buttons} "
                f"error={result.get('error')}"
            )

    async def heartbeat(self) -> None:
        """Refresh the independent browser-side JS watchdog heartbeat without changing inputs."""
        ok = await self._evaluate_with_timeout(
            "() => { const pad = window.__AI_GAMEPAD__; if (!pad || typeof pad.heartbeat !== 'function') return false; pad.heartbeat(); return true; }",
            stage="heartbeat",
        )
        if ok is not True:
            raise GamepadCommandError(
                "virtual gamepad heartbeat not executed: window.__AI_GAMEPAD__ missing"
            )

    async def set_overlay(self, info: dict[str, str]) -> None:
        # Cosmetic HUD only: never let a missing HUD block a control path.
        await self._page.evaluate(
            "(info) => window.__AI_GAMEPAD__ && window.__AI_GAMEPAD__.setOverlay(info)",
            info,
        )

    async def read_state(self) -> dict[str, Any] | None:
        """Read back the current injected gamepad state (for diagnostics & tests)."""
        return await self._page.evaluate(
            "() => window.__AI_GAMEPAD__ ? window.__AI_GAMEPAD__.getState() : null"
        )
