r"""Native Windows launcher for Xbox AI Player v5.0 (no NAS / no Docker required).

Starts:
- FastAPI Web Console on http://127.0.0.1:8080 (or custom --port)
- Native Microsoft Edge persistent session (Core Ultra / RTX hardware WebRTC decode)
- High-res 384x216 @ 25Hz BrotatoPotentialFieldBot with local bilingual RapidOCR
  and SZMods-PotatoBot/build.gd semantic decision brain.

Usage:
  .\.venv\Scripts\python.exe scripts\run_local_windows.py
  .\.venv\Scripts\python.exe scripts\run_local_windows.py --mode coop2 --player-color orange
  .\.venv\Scripts\python.exe scripts\run_local_windows.py --port 8088 --no-proxy
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot
from xbox_ai_player.config import AppConfig
from xbox_ai_player.web.manager import NasServiceManager
from xbox_ai_player.web.server import create_app


def _tcp_open(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _pick_proxy(explicit: str | None, no_proxy: bool) -> str | None:
    if no_proxy:
        return None
    if explicit:
        return explicit.strip() or None
    env_p = os.getenv("XBOX_BROWSER_PROXY", "").strip()
    if env_p:
        return env_p
    # Auto-detect the home router Clash proxy used for Xbox Remote Play region egress
    if _tcp_open("192.168.2.1", 7890):
        return "http://192.168.2.1:7890"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Xbox AI Player v5.0 natively on Windows.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    default_browser = "msedge" if sys.platform == "win32" else "chromium"
    ap.add_argument("--browser", choices=["msedge", "chrome", "chromium"], default=default_browser)
    ap.add_argument("--url", default="https://play.xbox.com/en-us/remoteplay")
    ap.add_argument("--proxy", default=None, help="Optional HTTP/SOCKS proxy URL for Edge.")
    ap.add_argument("--no-proxy", action="store_true", help="Disable auto proxy detection.")
    ap.add_argument("--mode", choices=["solo", "coop2", "coop3", "coop4"], default="solo")
    ap.add_argument("--player-color", default=None, help="Override player ring color.")
    ap.add_argument("--loop-hz", type=float, default=25.0)
    ap.add_argument("--analysis-width", type=int, default=384)
    ap.add_argument("--analysis-height", type=int, default=216)
    ap.add_argument("--auto-run", action="store_true", help="Enable auto_shop & auto_start_run on startup.")
    ap.add_argument("--no-auto-browser", action="store_true")
    args = ap.parse_args()

    proxy_url = _pick_proxy(args.proxy, args.no_proxy)
    profile_dir = Path.home() / ".xbox-ai-player" / "browser-profile"
    custom_bots_dir = Path.home() / ".xbox-ai-player" / "custom_bots"
    custom_bots_dir.mkdir(parents=True, exist_ok=True)

    cfg = AppConfig(
        remote_play_url=args.url,
        proxy_url=proxy_url,
        browser_channel=args.browser,
        profile_dir=profile_dir,
        headless=False,
        viewport_width=1280,
        viewport_height=720,
        frame_width=1280,
        frame_height=720,
        jpeg_quality=82,
        control_tick_hz=60.0,
        decision_interval_ms=80,
        coop_layout="shared",
    )

    player_color = args.player_color or ("solo" if args.mode == "solo" else "orange")
    coop_players = 0 if args.mode == "solo" else int(args.mode[-1])

    bot_cfg = BrotatoBotConfig(
        analysis_width=args.analysis_width,
        analysis_height=args.analysis_height,
        player_color=player_color,
        coop_players=coop_players,
        coop_slot=0,
        auto_shop=args.auto_run,
        auto_start_run=args.auto_run,
        auto_restart_on_loss=False,
        weapon_focus="ranged",
        summary_action="new_run",
        shop_action_interval_s=0.32,
        enable_ocr=True,
        render_debug_overlay=True,
        debug_overlay_interval_s=0.12,
    )

    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=custom_bots_dir, default_loop_hz=args.loop_hz)
    manager._bot = BrotatoPotentialFieldBot(bot_cfg)
    manager._bot_mode = "brotato_v5_local"

    # Start safely paused so user can confirm Microsoft login / console stream first
    if not args.auto_run:
        manager._comms.handle_line("/pause")

    app = create_app(manager, auto_open_browser=not args.no_auto_browser)
    print(
        f"[v5.0 LOCAL] Console: http://{args.host}:{args.port} | Browser: {args.browser} "
        f"| Proxy: {proxy_url or 'DIRECT'} | Analysis: {args.analysis_width}x{args.analysis_height} "
        f"| OCR: ON | Mode: {args.mode} ({player_color}) | Loop: {args.loop_hz}Hz"
    )
    print(f"[v5.0 LOCAL] Persistent profile: {profile_dir}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
