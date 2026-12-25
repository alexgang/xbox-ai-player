"""CLI entrypoint for Xbox AI Player (login, test-pad, run)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from xbox_ai_player.agent.base import BaseAgent, DemoScriptAgent
from xbox_ai_player.agent.gemini_agent import GeminiActionAgent
from xbox_ai_player.agent.profiles import GAME_PRESETS, apply_preset_to_config
from xbox_ai_player.capture.browser_capture import BrowserFrameCapturer, BrowserStreamSession
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import GamepadState
from xbox_ai_player.controller.web_gamepad import WebGamepadBackend
from xbox_ai_player.coop_comms import CoopCommandBus
from xbox_ai_player.runner import DualLoopRunner

_LOCAL_TEST_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Xbox AI Virtual Gamepad Self-Test</title>
  <style>
    body { background: #10151f; color: #e8eef8; font-family: Consolas, monospace; padding: 24px; }
    .box { background: #182132; border: 1px solid #2e405e; border-radius: 10px; padding: 16px; max-width: 720px; }
    .ok { color: #4ade80; font-weight: bold; }
    pre { background: #0b0f17; padding: 12px; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="box">
    <h2>Xbox AI Virtual Gamepad Live Visualizer</h2>
    <p id="status">Waiting for navigator.getGamepads()...</p>
    <pre id="dump">{}</pre>
  </div>
  <script>
    function tick() {
      const pads = navigator.getGamepads ? navigator.getGamepads() : [];
      const p = pads[0];
      const status = document.getElementById("status");
      const dump = document.getElementById("dump");
      if (p) {
        status.innerHTML = '<span class="ok">CONNECTED:</span> ' + p.id + ' (mapping=' + p.mapping + ')';
        const pressed = p.buttons
          .map((b, i) => (b.pressed || b.value > 0.05 ? i + ":" + b.value.toFixed(2) : null))
          .filter(Boolean);
        dump.textContent = JSON.stringify({
          axes: p.axes.map(v => Number(v.toFixed(3))),
          activeButtons: pressed,
          timestamp: Math.round(p.timestamp)
        }, null, 2);
      } else {
        status.textContent = "No gamepad detected at slot 0";
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  </script>
</body>
</html>
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xbox-ai-player",
        description="Control Xbox Remote Play via browser Gamepad API injection so Gemini can play co-op action games with you.",
    )
    parser.add_argument(
        "--browser",
        choices=["msedge", "chrome", "chromium"],
        default=None,
        help="Browser channel (Windows 11 default: msedge).",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Persistent browser profile folder for Microsoft login.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser headlessly (for automated checks only).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # 1) login
    p_login = sub.add_parser(
        "login",
        help="Open xbox.com/remoteplay to sign into the AI's Xbox account and test console connection.",
    )
    p_login.add_argument("--url", default=None, help="Override Remote Play URL.")

    # 2) test-pad
    p_test = sub.add_parser(
        "test-pad",
        help="Verify virtual Xbox gamepad injection in a local visualizer or hardwaretester.com/gamepad.",
    )
    p_test.add_argument(
        "--online",
        action="store_true",
        help="Open https://hardwaretester.com/gamepad instead of the built-in offline visualizer.",
    )
    p_test.add_argument(
        "--duration",
        type=float,
        default=6.0,
        help="Seconds to run the button/stick sweep.",
    )

    # 3) presets
    sub.add_parser(
        "presets",
        help="List all built-in game presets (It Takes Two, Overcooked, Brotato, Mortal Kombat, etc.).",
    )

    # 4) run
    p_run = sub.add_parser(
        "run",
        help="Launch Remote Play and start the 60Hz dual-loop Gemini co-op AI.",
    )
    p_run.add_argument("--url", default=None, help="Override Remote Play URL.")
    p_run.add_argument(
        "--preset",
        "--profile",
        dest="preset",
        choices=list(GAME_PRESETS.keys()),
        default="coop_action",
        help="Game-specific preset with tuned button maps & latency pacing.",
    )
    p_run.add_argument("--game", default=None, help="Override game title.")
    p_run.add_argument(
        "--coop-layout",
        choices=["shared", "left", "right", "top", "bottom"],
        default=None,
        help="Override where the AI player appears on screen.",
    )
    p_run.add_argument(
        "--ai-role",
        default=None,
        help="Override visual description of the AI character.",
    )
    p_run.add_argument("--goal", default=None, help="Override gameplay objective.")
    p_run.add_argument("--model", default=None, help="Gemini model ID (default: gemini-3.5-flash-lite).")
    p_run.add_argument(
        "--thinking",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Gemini 3.x thinking level.",
    )
    p_run.add_argument("--api-key", default=None, help="Gemini API key (or set GEMINI_API_KEY in .env).")
    p_run.add_argument(
        "--bot",
        choices=["brotato", "gemini", "demo"],
        default=None,
        help="Select execution engine: brotato (local 0-latency CV bot), gemini (cloud VLM), or demo.",
    )
    p_run.add_argument(
        "--demo",
        action="store_true",
        help="Shortcut for --bot demo.",
    )
    p_run.add_argument(
        "--auto-start",
        action="store_true",
        help="Start AI immediately without waiting for Enter after opening Remote Play.",
    )
    p_run.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle limit (useful for quick smoke tests).",
    )

    # 5) serve (NAS Docker Mobile Web Console)
    p_serve = sub.add_parser(
        "serve",
        help="Start the NAS Mobile Web Console & zero-latency local Brotato bot server.",
    )
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p_serve.add_argument("--port", type=int, default=8080, help="Web Console HTTP port (default: 8080).")
    p_serve.add_argument("--vnc-port", type=int, default=6080, help="noVNC port shown in UI button.")
    p_serve.add_argument("--viewport-width", type=int, default=960, help="Browser viewport width.")
    p_serve.add_argument("--viewport-height", type=int, default=540, help="Browser viewport height.")
    p_serve.add_argument("--control-hz", type=float, default=30.0, help="Gamepad scheduler tick Hz.")
    p_serve.add_argument(
        "--no-auto-browser",
        action="store_true",
        help="Do not open Chromium automatically on startup (wait for UI button).",
    )
    return parser


def _apply_common_args(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.browser:
        config.browser_channel = args.browser
    if args.profile_dir:
        config.profile_dir = args.profile_dir.expanduser()
    if args.headless:
        config.headless = True
    return config


async def _cmd_login(config: AppConfig, url: str | None) -> None:
    session = BrowserStreamSession(config)
    print(f"Opening {url or config.remote_play_url} using persistent profile: {config.profile_dir}")
    print("1) Sign in with the Xbox account you want the AI to control.")
    print("2) Click your Xbox console to verify Remote Play video appears.")
    print("3) Close the browser window or press Ctrl+C here when finished.")
    await session.start(url=url)
    try:
        while not session.page.is_closed():
            await asyncio.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        await session.close()


async def _cmd_test_pad(config: AppConfig, *, online: bool, duration: float) -> None:
    session = BrowserStreamSession(config)
    target = "https://hardwaretester.com/gamepad" if online else "about:blank"
    page = await session.start(url=target)
    if not online:
        await page.set_content(_LOCAL_TEST_HTML)

    backend = WebGamepadBackend(page)
    safety = SafetyGuard(backend, allow_guide_button=False)
    await backend.connect()

    print("Running virtual Xbox controller test sweep (L-stick, R-stick, LT/RT, A/B/X/Y)...")
    steps = [
        ("Left Stick UP + A", GamepadState(lx=0.0, ly=1.0, buttons=["A"])),
        ("Left Stick RIGHT + B", GamepadState(lx=1.0, ly=0.0, buttons=["B"])),
        ("Right Stick LEFT + X + RT 0.75", GamepadState(rx=-0.8, rt=0.75, buttons=["X"])),
        ("LT 1.0 + Y + DPAD_UP", GamepadState(lt=1.0, buttons=["Y", "DPAD_UP"])),
        ("Guide blocked check (should stay empty)", GamepadState(buttons=["GUIDE"])),
        ("Neutral Reset", GamepadState()),
    ]
    step_delay = max(0.25, duration / len(steps))
    try:
        for label, state in steps:
            await safety.set_state(state)
            await safety.set_overlay({"status": "SELF-TEST", "tactic": label, "callout": "-", "latency": "0ms"})
            snap = await backend.read_state()
            print(f"  -> {label}: axes={snap['axes'] if snap else None}")
            await asyncio.sleep(step_delay)
    finally:
        await safety.reset()
        await session.close()
    print("Virtual gamepad self-test complete.")


def _cmd_presets() -> None:
    print("Built-in Xbox AI Game Presets:\n")
    for preset in GAME_PRESETS.values():
        print(
            f"  - {preset.preset_id:15s} | {preset.display_name}\n"
            f"      layout={preset.default_coop_layout}, cadence={preset.decision_interval_ms}ms, "
            f"role={preset.default_ai_role}"
        )


async def _cmd_run(config: AppConfig, args: argparse.Namespace) -> None:
    preset = apply_preset_to_config(
        config,
        args.preset,
        override_game=args.game,
        override_layout=args.coop_layout,
        override_ai_role=args.ai_role,
        override_goal=args.goal,
    )
    if args.model:
        config.gemini_model = args.model
    if args.thinking:
        config.gemini_thinking_level = args.thinking
    if args.api_key:
        config.gemini_api_key = args.api_key

    selected_bot = "demo" if args.demo else (args.bot or ("brotato" if args.preset == "brotato" else "gemini"))
    agent: BaseAgent
    if selected_bot == "demo":
        agent = DemoScriptAgent()
        print(f"Preset: {preset.display_name} | Engine: DemoScriptAgent (offline test mode)")
    elif selected_bot == "brotato":
        from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot

        config.decision_interval_ms = 65  # ~15Hz local zero-latency loop
        agent = BrotatoPotentialFieldBot(BrotatoBotConfig())
        print(
            f"Preset: {preset.display_name} | Engine: BrotatoPotentialFieldBot "
            f"(LOCAL 0ms API latency, $0 cost, ~15Hz loop)"
        )
    else:
        agent = GeminiActionAgent(config)
        print(
            f"Preset: {preset.display_name} ({config.decision_interval_ms}ms cadence)\n"
            f"Agent: Gemini ({config.gemini_model}, thinking={config.gemini_thinking_level}) | "
            f"Co-op layout={config.coop_layout} | Role={config.ai_player_desc}"
        )

    session = BrowserStreamSession(config)
    page = await session.start(url=args.url)
    backend = WebGamepadBackend(page)
    safety = SafetyGuard(
        backend,
        allow_guide_button=config.allow_guide_button,
        watchdog_timeout_s=config.watchdog_timeout_s,
    )
    scheduler = PreemptiveActionScheduler(safety, tick_hz=config.control_tick_hz)
    capturer = BrowserFrameCapturer(page, config)
    comms = CoopCommandBus(initial_layout=config.coop_layout)

    await backend.connect()

    if not args.auto_start:
        print("\n=== Xbox Remote Play Ready ===")
        print("1. In the browser window, connect to your Xbox console and start your co-op game.")
        print("2. Pick up your physical Xbox controller (signed in with your 2nd account) to join as co-op partner.")
        print("3. Press ENTER in this terminal to let the AI partner take control...")
        await asyncio.to_thread(sys.stdin.readline)

    print("\n=== AI Co-op Active ===")
    print("Type live instructions anytime (e.g. '保守躲避', '疯狂吃材料', '往左走').")
    print("Commands: /pause | /resume | /layout left|right|top|bottom|shared | /clear | /stop\n")

    runner = DualLoopRunner(
        config=config,
        capturer=capturer,
        safety=safety,
        scheduler=scheduler,
        agent=agent,
        comms=comms,
    )
    try:
        await runner.run(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        print("\nInterrupted by Ctrl+C — neutralizing controller...")
    finally:
        await safety.trigger_estop()
        await session.close()


def _cmd_serve(config: AppConfig, args: argparse.Namespace) -> None:
    import uvicorn

    from xbox_ai_player.web.manager import NasServiceManager
    from xbox_ai_player.web.server import create_app

    config.viewport_width = args.viewport_width
    config.viewport_height = args.viewport_height
    config.control_tick_hz = args.control_hz

    manager = NasServiceManager(config, vnc_port=args.vnc_port)
    app = create_app(manager, auto_open_browser=not args.no_auto_browser)
    print(
        f"Starting NAS Web Console on http://{args.host}:{args.port} "
        f"(noVNC port={args.vnc_port}, viewport={config.viewport_width}x{config.viewport_height})"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = _apply_common_args(AppConfig.from_env(), args)

    try:
        if args.command == "login":
            asyncio.run(_cmd_login(config, args.url))
        elif args.command == "test-pad":
            asyncio.run(_cmd_test_pad(config, online=args.online, duration=args.duration))
        elif args.command == "presets":
            _cmd_presets()
        elif args.command == "run":
            asyncio.run(_cmd_run(config, args))
        elif args.command == "serve":
            _cmd_serve(config, args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
