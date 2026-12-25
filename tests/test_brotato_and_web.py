"""Tests for zero-latency BrotatoPotentialFieldBot, hot-reload custom bot, and NAS Web Console API."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.bots.base import load_custom_bot_from_file
from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot
from xbox_ai_player.capture.browser_capture import CapturedFrame
from xbox_ai_player.config import AppConfig
from xbox_ai_player.web.manager import NasServiceManager
from xbox_ai_player.web.server import create_app


def _make_brotato_frame(
    *,
    width: int = 320,
    height: int = 180,
    arena: bool = True,
    player_xy: tuple[int, int] | None = (160, 95),
    red_dangers: list[tuple[int, int]] | None = None,
    green_loots: list[tuple[int, int]] | None = None,
) -> CapturedFrame:
    if arena:
        # Dark earthy Brotato arena floor
        arr = np.full((height, width, 3), (52, 48, 56), dtype=np.uint8)
        # Simulated top HUD strip (red HP bar that must be ignored by hud_top_ratio!)
        arr[4:14, 10:100] = (230, 30, 30)
    else:
        # Bright shop / upgrade screen
        arr = np.full((height, width, 3), (210, 215, 225), dtype=np.uint8)

    if player_xy is not None:
        px, py = player_xy
        arr[max(0, py - 6) : py + 6, max(0, px - 6) : px + 6] = (40, 220, 240)  # cyan ring

    for rx, ry in red_dangers or []:
        arr[max(0, ry - 7) : ry + 7, max(0, rx - 7) : rx + 7] = (240, 35, 35)  # bright red danger X

    for gx, gy in green_loots or []:
        arr[max(0, gy - 5) : gy + 5, max(0, gx - 5) : gx + 5] = (50, 235, 70)  # neon green material

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return CapturedFrame(
        full_jpeg=buf.getvalue(),
        ai_crop_jpeg=None,
        timestamp=1.0,
        width=width,
        height=height,
        source="video_canvas",
    )


@pytest.mark.asyncio
async def test_brotato_bot_evades_red_danger_to_opposite_side() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="cyan", kite_swirl=0.0, stick_smoothing=1.0)
    )
    # Player at center (160, 95), bright red spawn X directly to the RIGHT (210, 95)
    frame = _make_brotato_frame(player_xy=(160, 95), red_dangers=[(210, 95)])
    plan = await bot.decide(AgentObservation(current_frame=frame, coop_layout="shared"))

    assert bot.telemetry.phase == "combat"
    assert bot.telemetry.threat_count >= 1
    assert bot.telemetry.process_ms < 100.0
    # Must steer LEFT (lx < -0.3) away from right-side red danger!
    assert plan.actions[0].lx < -0.3
    assert bot.debug_jpeg is not None and len(bot.debug_jpeg) > 500


@pytest.mark.asyncio
async def test_brotato_bot_attracts_to_green_loot_when_safe() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="cyan", kite_swirl=0.0, stick_smoothing=1.0)
    )
    # Player at center (160, 100), green materials ABOVE-RIGHT (220, 60)
    frame = _make_brotato_frame(player_xy=(160, 100), green_loots=[(220, 60)])
    plan = await bot.decide(AgentObservation(current_frame=frame, coop_layout="shared"))

    assert bot.telemetry.loot_count >= 1
    # Must steer RIGHT (+lx) and UP (+ly in AI coordinates!)
    assert plan.actions[0].lx > 0.3
    assert plan.actions[0].ly > 0.3


@pytest.mark.asyncio
async def test_brotato_bot_detects_shop_and_respects_auto_shop() -> None:
    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(auto_shop=False))
    shop_frame = _make_brotato_frame(arena=False, player_xy=None)

    plan_idle = await bot.decide(AgentObservation(current_frame=shop_frame))
    assert bot.telemetry.phase == "shop"
    assert plan_idle.actions[0].buttons == []

    bot.update_params({"auto_shop": True})
    plan_confirm = await bot.decide(AgentObservation(current_frame=shop_frame))
    assert plan_confirm.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_bot_wall_avoidance_and_callout_bias() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="cyan", kite_swirl=0.0, stick_smoothing=1.0)
    )
    # Player stuck near right wall (305, 95) -> must push LEFT away from wall
    frame = _make_brotato_frame(player_xy=(305, 95))
    plan = await bot.decide(AgentObservation(current_frame=frame))
    assert plan.actions[0].lx < -0.3

    # Human callout "往右" from center should push RIGHT
    center_frame = _make_brotato_frame(player_xy=(160, 95))
    plan_order = await bot.decide(
        AgentObservation(current_frame=center_frame, teammate_order="往右走")
    )
    assert plan_order.actions[0].lx > 0.3


@pytest.mark.asyncio
async def test_hot_reload_custom_bot_script(tmp_path: Path) -> None:
    script = tmp_path / "gemini_custom_bot.py"
    script.write_text(
        """
from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.bots.base import LocalBotPolicy
from xbox_ai_player.controller.types import ActionPlan, ActionStep

class CustomWaveBot(LocalBotPolicy):
    async def decide(self, obs: AgentObservation) -> ActionPlan:
        return ActionPlan(
            situation="custom bot ok",
            tactic="custom-dash",
            urgent=False,
            actions=[ActionStep(lx=0.5, buttons=["B"], duration_ms=100)],
        )

def create_bot():
    return CustomWaveBot()
""",
        encoding="utf-8",
    )
    bot = load_custom_bot_from_file(script)
    frame = _make_brotato_frame()
    plan = await bot.decide(AgentObservation(current_frame=frame))
    assert plan.tactic == "custom-dash"
    assert plan.actions[0].buttons == ["B"]


def test_nas_web_console_endpoints(tmp_path: Path) -> None:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=6080, custom_bots_dir=tmp_path)
    app = create_app(manager, auto_open_browser=False)

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "土豆兄弟" in r_home.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        data = r_status.json()
        assert data["bot_mode"] == "brotato"
        assert data["vnc_port"] == 6080

        r_params = client.post(
            "/api/bot/params",
            json={"danger_weight": 4.2, "player_color": "yellow", "auto_shop": True},
        )
        assert r_params.status_code == 200
        assert r_params.json()["params"]["danger_weight"] == 4.2
        assert r_params.json()["params"]["player_color"] == "yellow"
        assert r_params.json()["params"]["auto_shop"] is True

        r_callout = client.post("/api/callout", json={"text": "保守躲避"})
        assert r_callout.status_code == 200
        assert r_callout.json()["status"]["active_order"] == "保守躲避"

        r_pause = client.post("/api/pause")
        assert r_pause.status_code == 200
        assert r_pause.json()["paused"] is True

        r_resume = client.post("/api/resume")
        assert r_resume.status_code == 200
        assert r_resume.json()["paused"] is False
