"""Runtime configuration for Xbox AI Player."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CoopLayout = Literal["shared", "left", "right", "top", "bottom"]
BrowserChannel = Literal["msedge", "chrome", "chromium"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]


class AppConfig(BaseModel):
    """Unified configuration for browser streaming, safety, co-op, and Gemini."""

    # Browser / Remote Play settings
    remote_play_url: str = Field(
        default="https://www.xbox.com/remoteplay",
        description="Xbox Web Remote Play URL.",
    )
    proxy_url: str | None = Field(
        default=None,
        description="Optional HTTP/SOCKS proxy URL for Chromium/Edge Remote Play egress.",
    )
    browser_channel: BrowserChannel = Field(
        default="msedge",
        description="Windows 11 defaults to Edge (msedge) for hardware WebRTC decode.",
    )
    profile_dir: Path = Field(
        default_factory=lambda: Path.home() / ".xbox-ai-player" / "browser-profile",
        description="Persistent Chromium/Edge user data dir so Microsoft login stays cached.",
    )
    headless: bool = Field(
        default=False,
        description="Keep False during real gameplay so you can see/manage the stream.",
    )
    gamepad_slot: int = Field(default=0, ge=0, le=3)
    preserve_physical_gamepads: bool = Field(
        default=True,
        description="Preserve physical controllers at other slots when injecting virtual pad.",
    )
    show_overlay_hud: bool = Field(
        default=True,
        description="Show non-intrusive live AI status & input overlay inside the stream page.",
    )

    # Browser viewport (smaller viewport e.g. 960x540 saves significant CPU on J1900 NAS)
    viewport_width: int = Field(default=1280, ge=640, le=1920)
    viewport_height: int = Field(default=720, ge=360, le=1080)

    # Frame capture settings (tuned for low-latency real-time action games)
    frame_width: int = Field(default=640, ge=320, le=1920)
    frame_height: int = Field(default=360, ge=180, le=1080)
    jpeg_quality: int = Field(default=68, ge=30, le=95)
    send_dual_frames: bool = Field(
        default=True,
        description="Send previous + current frame so Gemini perceives motion and attack windups.",
    )
    motion_frame_gap_ms: int = Field(
        default=180,
        ge=50,
        le=600,
        description="Minimum gap between previous and current frame for motion perception.",
    )

    # Co-op settings (1P Human + 2P AI)
    coop_mode: bool = Field(default=True)
    coop_layout: CoopLayout = Field(
        default="right",
        description="Where the AI player appears: shared, left, right, top, or bottom.",
    )
    ai_player_desc: str = Field(
        default="Player 2 (right half of split-screen)",
        description="Short visual description of which character/side the AI controls.",
    )
    game_name: str = Field(default="Action Co-op Game")
    profile_name: str = Field(default="coop_action")
    goal: str = Field(
        default="Cooperate closely with the human teammate, survive, solve co-op puzzles, and defeat enemies together.",
    )

    # Control loop & safety settings
    control_tick_hz: float = Field(default=60.0, ge=15.0, le=120.0)
    decision_interval_ms: int = Field(
        default=280,
        ge=80,
        le=3000,
        description="Target pacing between Gemini inference requests.",
    )
    watchdog_timeout_s: float = Field(
        default=1.6,
        ge=0.3,
        le=10.0,
        description="Auto-neutralize all sticks/buttons if no active command ticks within timeout.",
    )
    browser_watchdog_timeout_ms: int = Field(
        default=800,
        ge=150,
        le=5000,
        description="Independent browser-side JS gamepad watchdog timeout in milliseconds.",
    )
    allow_guide_button: bool = Field(
        default=False,
        description="Keep False so AI cannot open Xbox Guide / Store / System settings.",
    )

    # Gemini settings
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_thinking_level: ThinkingLevel = Field(default="minimal")
    gemini_timeout_s: float = Field(default=8.0, ge=1.0, le=30.0)

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load defaults merged with environment variables."""
        channel_raw = os.getenv("XBOX_BROWSER_CHANNEL", "msedge").strip().lower()
        channel: BrowserChannel = (
            channel_raw if channel_raw in ("msedge", "chrome", "chromium") else "msedge"
        )  # type: ignore[assignment]

        layout_raw = os.getenv("XBOX_COOP_LAYOUT", "right").strip().lower()
        layout: CoopLayout = (
            layout_raw if layout_raw in ("shared", "left", "right", "top", "bottom") else "right"
        )  # type: ignore[assignment]

        thinking_raw = os.getenv("GEMINI_THINKING_LEVEL", "minimal").strip().lower()
        thinking: ThinkingLevel = (
            thinking_raw if thinking_raw in ("minimal", "low", "medium", "high") else "minimal"
        )  # type: ignore[assignment]

        profile_env = os.getenv("XBOX_PROFILE_DIR")
        profile_dir = (
            Path(profile_env).expanduser()
            if profile_env
            else Path.home() / ".xbox-ai-player" / "browser-profile"
        )

        return cls(
            remote_play_url=os.getenv("XBOX_REMOTE_PLAY_URL", "https://www.xbox.com/remoteplay"),
            proxy_url=os.getenv("XBOX_BROWSER_PROXY", "").strip() or None,
            browser_channel=channel,
            profile_dir=profile_dir,
            coop_layout=layout,
            ai_player_desc=os.getenv(
                "XBOX_AI_PLAYER_DESC",
                "Player 2 (right half of split-screen)",
            ),
            game_name=os.getenv("XBOX_GAME_NAME", "Action Co-op Game"),
            gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            gemini_thinking_level=thinking,
        )
