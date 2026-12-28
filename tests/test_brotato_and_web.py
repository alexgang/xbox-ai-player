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


def _encode_rgb_frame(arr: np.ndarray, *, timestamp: float = 1.0, source: str = "video_canvas") -> CapturedFrame:
    h, w, _ = arr.shape
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return CapturedFrame(
        full_jpeg=buf.getvalue(),
        ai_crop_jpeg=None,
        timestamp=timestamp,
        width=w,
        height=h,
        source=source,
    )


@pytest.mark.asyncio
async def test_brotato_v3_solo_void_wall_detection() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", kite_swirl=0.0, stick_smoothing=1.0)
    )
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    # Visible dark outer void on LEFT edge (~25% wide) -> must push RIGHT (+lx)
    arr[:, :80] = (5, 5, 5)
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert plan.actions[0].lx > 0.3


@pytest.mark.asyncio
async def test_brotato_v3_shop_dark_card_and_coop_split_detection() -> None:
    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(auto_shop=False))

    # Central dark card menu
    arr_dark = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr_dark[45:145, 70:250] = (8, 8, 10)
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_dark)))
    assert bot.telemetry.phase == "shop"

    # Co-op split-screen teal (left) vs brown (right)
    arr_split = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr_split[25:165, 110:158] = (45, 78, 88)
    arr_split[25:165, 162:210] = (92, 62, 42)
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_split)))
    assert bot.telemetry.phase == "shop"

    # Non-video stream guard
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_dark, source="page")))
    assert bot.telemetry.phase == "idle"
    assert bot.telemetry.stick_vector == (0.0, 0.0)


@pytest.mark.asyncio
async def test_brotato_v3_velocity_prediction_sidesteps_bullet() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(
            player_color="cyan",
            kite_swirl=0.0,
            stick_smoothing=1.0,
            enable_velocity_tracking=True,
        )
    )
    # Two frames of a fast red bullet moving straight RIGHT toward player at (160, 90)
    # Bullet moves from x=72 to x=112 in 0.066s -> ~1800 px/s (clamped to 1600 px/s) horizontally
    for i, bx in enumerate((80, 104)):
        arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
        arr[84:96, 154:166] = (40, 220, 240)  # cyan player
        arr[84:96, bx - 6 : bx + 6] = (240, 35, 35)  # incoming red bullet
        plan = await bot.decide(
            AgentObservation(current_frame=_encode_rgb_frame(arr, timestamp=1.0 + i * 0.066))
        )
    # Must sidestep perpendicularly (strong |ly|) rather than retreating straight into bullet line
    assert abs(plan.actions[0].ly) > 0.45


@pytest.mark.asyncio
async def test_brotato_v3_threads_narrow_corridor_between_dangers() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="cyan", kite_swirl=0.0, stick_smoothing=1.0)
    )
    # Two flanking red dangers to the LEFT (105, 95) and RIGHT (215, 95) with green loot straight UP
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr[89:101, 154:166] = (40, 220, 240)  # cyan player at (160, 95)
    arr[87:103, 97:113] = (240, 35, 35)  # left danger
    arr[87:103, 207:223] = (240, 35, 35)  # right danger
    arr[35:45, 155:165] = (50, 235, 70)  # clear corridor loot straight UP
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    # Naive APF cancels left/right repulsion to near-zero; CPA planner threads UP cleanly
    assert plan.actions[0].ly > 0.6


@pytest.mark.asyncio
async def test_brotato_v3_hp_reader_and_track_guard() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", enable_hp_reader=True)
    )
    # Solid red bar with NO dark unfilled track -> must stay 1.0 (no false low HP)
    arr_solid = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr_solid[6:14, 10:70] = (230, 30, 30)
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_solid)))
    assert bot.telemetry.extra["health_est"] >= 0.95

    # Half-empty HP bar inside recessed dark trough -> must drop below 0.9
    arr_low = np.full((180, 320, 3), (58, 54, 62), dtype=np.uint8)
    arr_low[6:14, 10:34] = (230, 35, 35)  # filled ~24px
    arr_low[6:14, 34:82] = (14, 14, 18)  # dark unfilled ~48px
    for _ in range(5):
        await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_low)))
    assert bot.telemetry.extra["health_est"] < 0.70


@pytest.mark.asyncio
async def test_brotato_v3_coop_orange_tracks_2p_and_spaces_from_1p() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="orange", kite_swirl=0.0, stick_smoothing=1.0)
    )
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    arr[89:101, 154:166] = (235, 120, 30)  # 2P orange at (160, 95)
    arr[89:101, 132:144] = (40, 220, 240)  # 1P cyan very close to the LEFT
    arr[72:77, 130:146] = (235, 30, 30)  # 1P overhead red HP bar (must be excluded from danger!)
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert abs(bot.telemetry.self_pos[0] - 0.50) < 0.05
    # 2P separates slightly RIGHT away from 1P
    assert plan.actions[0].lx > 0.0


@pytest.mark.asyncio
async def test_brotato_v3_radar_throttling_and_fast_latency() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(
            player_color="cyan",
            render_debug_overlay=True,
            debug_overlay_interval_s=0.25,
        )
    )
    frame = _make_brotato_frame(player_xy=(160, 95), red_dangers=[(210, 95)])
    await bot.decide(AgentObservation(current_frame=frame))
    first_jpeg = bot.debug_jpeg
    assert first_jpeg is not None and len(first_jpeg) > 400
    assert bot.telemetry.process_ms < 40.0

    # Immediate second frame should reuse the exact cached debug_jpeg object
    await bot.decide(AgentObservation(current_frame=frame))
    assert bot.debug_jpeg is first_jpeg
    assert bot.telemetry.process_ms < 40.0


@pytest.mark.asyncio
async def test_brotato_v3_solo_potato_block_tracker_ignores_white_flashes() -> None:
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", kite_swirl=0.0, stick_smoothing=1.0)
    )
    arr = np.full((180, 320, 3), (69, 69, 69), dtype=np.uint8)
    # Top WAVE 1 banner text strip (must be ignored)
    arr[18:30, 125:195] = (235, 235, 235)
    # Top-left HUD coin icon
    arr[22:34, 14:26] = (235, 235, 235)
    # Real solo potato sprite near (230, 120)
    arr[112:128, 222:238] = (238, 232, 220)
    plan1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert abs(bot.telemetry.self_pos[0] - (230 / 320)) < 0.05
    assert abs(bot.telemetry.self_pos[1] - (120 / 180)) < 0.05

    # Next frame: add 20 bright white damage flashes elsewhere
    arr2 = arr.copy()
    rng = np.random.default_rng(7)
    for _ in range(20):
        fy = int(rng.integers(40, 165))
        fx = int(rng.integers(50, 290))
        if abs(fx - 230) < 35 and abs(fy - 120) < 30:
            continue
        arr2[fy : fy + 8, fx : fx + 8] = (240, 240, 240)
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr2, timestamp=1.05)))
    assert abs(bot.telemetry.self_pos[0] - (230 / 320)) < 0.06
    assert abs(bot.telemetry.self_pos[1] - (120 / 180)) < 0.06
    assert plan1.tactic != ""


def _make_intermission_base(width: int = 320, height: int = 180) -> np.ndarray:
    arr = np.full((height, width, 3), (45, 42, 48), dtype=np.uint8)
    # Right dark Stats panel (x=0.79..0.98, y=0.10..0.90)
    arr[int(height * 0.10) : int(height * 0.90), int(width * 0.79) : int(width * 0.98)] = (14, 14, 16)
    return arr


@pytest.mark.asyncio
async def test_brotato_v3_auto_upgrade_picks_highest_value_card() -> None:
    import asyncio

    slots = ((0.025, 0.200), (0.215, 0.390), (0.405, 0.580), (0.595, 0.770))
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    for i, (fx0, fx1) in enumerate(slots):
        x0, x1 = int(W * fx0), int(W * fx1)
        arr[int(H * 0.35) : int(H * 0.58), x0:x1] = (14, 14, 16)
        arr[int(H * 0.585) : int(H * 0.640), x0 + 4 : x1 - 4] = (45, 45, 48)

    # Slot 1 focused (bright Choose), Common cyan icon (low priority)
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.585) : int(H * 0.640), s1x0 + 4 : s1x1 - 4] = (205, 205, 205)
    arr[int(H * 0.365) : int(H * 0.455), s1x0 + 4 : s1x0 + 20] = (60, 140, 185)

    # Slot 2 Uncommon blue border + red Heart icon (high priority!)
    s2x0, s2x1 = int(W * slots[2][0]), int(W * slots[2][1])
    arr[int(H * 0.338) : int(H * 0.362), s2x0:s2x1] = (50, 110, 210)
    arr[int(H * 0.365) : int(H * 0.455), s2x0 + 4 : s2x0 + 20] = (200, 60, 65)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "upgrade"
    assert plan1.actions[0].buttons == ["DPAD_RIGHT"]

    # Move focus highlight to Slot 2 -> must confirm with A
    arr2 = arr.copy()
    arr2[int(H * 0.585) : int(H * 0.640), s1x0 + 4 : s1x1 - 4] = (45, 45, 48)
    arr2[int(H * 0.585) : int(H * 0.640), s2x0 + 4 : s2x1 - 4] = (210, 210, 210)
    await asyncio.sleep(0.16)
    plan2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr2)))
    assert plan2.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_auto_shop_buys_weapon_skips_unaffordable_and_goes_ready() -> None:
    import asyncio

    slots = ((0.025, 0.200), (0.215, 0.390), (0.405, 0.580), (0.595, 0.770))
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    for i in (0, 1, 2):
        fx0, fx1 = slots[i]
        x0, x1 = int(W * fx0), int(W * fx1)
        arr[int(H * 0.18) : int(H * 0.46), x0:x1] = (14, 14, 16)
        arr[int(H * 0.468) : int(H * 0.532), x0 + 4 : x1 - 4] = (48, 48, 52)

    # Slot 0 focused, UNAFFORDABLE (red price text) weapon
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.468) : int(H * 0.532), s0x0 + 4 : s0x1 - 4] = (205, 205, 205)
    arr[int(H * 0.490) : int(H * 0.515), s0x0 + 18 : s0x0 + 34] = (210, 45, 45)
    arr[int(H * 0.34) : int(H * 0.40), s0x0 + 12 : s0x0 + 36] = (215, 215, 215)

    # Slot 1 AFFORDABLE ranged weapon (white stats + magenta bow icon, no red debuffs)
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.34) : int(H * 0.40), s1x0 + 12 : s1x0 + 36] = (215, 215, 215)
    arr[int(H * 0.30) : int(H * 0.34), s1x0 + 12 : s1x0 + 20] = (195, 70, 175)

    # Slot 2 AFFORDABLE common item with red debuffs
    s2x0, s2x1 = int(W * slots[2][0]), int(W * slots[2][1])
    arr[int(H * 0.34) : int(H * 0.42), s2x0 + 12 : s2x0 + 36] = (200, 50, 50)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    # 1) Must move RIGHT from unaffordable Slot 0 to affordable Weapon Slot 1
    plan1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert plan1.actions[0].buttons == ["DPAD_RIGHT"]

    # 2) Move focus to Slot 1 -> must buy with A
    arr2 = arr.copy()
    arr2[int(H * 0.468) : int(H * 0.532), s0x0 + 4 : s0x1 - 4] = (48, 48, 52)
    arr2[int(H * 0.490) : int(H * 0.515), s0x0 + 18 : s0x0 + 34] = (210, 45, 45)
    arr2[int(H * 0.468) : int(H * 0.532), s1x0 + 4 : s1x1 - 4] = (205, 205, 205)
    await asyncio.sleep(0.16)
    plan2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr2)))
    assert plan2.actions[0].buttons == ["A"]

    # 3) Accidental recycle popup spanning gap [0.575..0.600] -> must press B immediately
    arr_pop = arr2.copy()
    arr_pop[int(H * 0.50) : int(H * 0.62), int(W * 0.45) : int(W * 0.63)] = (215, 215, 215)
    await asyncio.sleep(0.16)
    plan_pop = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_pop)))
    assert plan_pop.actions[0].buttons == ["B"]

    # 4) Once all cards are gone (shop_visit_seen latched), focus on Go -> must press A
    arr_empty = _make_intermission_base()
    # Bottom Weapons/Items tray keeps empty-shop dark ratio realistic
    arr_empty[int(H * 0.64) : int(H * 0.92), int(W * 0.03) : int(W * 0.76)] = (14, 14, 16)
    arr_empty[int(H * 0.69) : int(H * 0.76), int(W * 0.78) : int(W * 0.96)] = (220, 220, 220)
    await asyncio.sleep(0.16)
    plan_go = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_empty)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert plan_go.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_pause_menu_stays_safe_idle() -> None:
    arr = np.full((180, 320, 3), (38, 36, 42), dtype=np.uint8)
    arr[50:130, 100:220] = (15, 15, 18)  # dark centered modal, NO right Stats panel
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "menu_idle"
    assert plan.actions[0].buttons == []


@pytest.mark.asyncio
async def test_brotato_v3_solo_tracker_ignores_wave_timer_and_takes_crate() -> None:
    # 1) No top arena wall + bright white WAVE 14/timer blob at y=0.25 -> must lock onto center potato
    arr = np.full((180, 320, 3), (69, 69, 69), dtype=np.uint8)
    arr[40:50, 145:175] = (240, 240, 240)  # WAVE 14 / countdown text at y~0.25
    arr[86:102, 152:168] = (238, 232, 220)  # actual potato at center (0.50, 0.52)
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert abs(bot.telemetry.self_pos[0] - 0.50) < 0.05
    assert abs(bot.telemetry.self_pos[1] - 0.52) < 0.06

    # 2) Translucent right Stats panel (~33) + centered dark Crate card -> must press A
    crate_arr = np.full((180, 320, 3), (45, 42, 48), dtype=np.uint8)
    crate_arr[18:162, 252:314] = (33, 33, 36)  # translucent right Stats panel
    crate_arr[52:122, 92:170] = (14, 14, 16)  # centered Item/Crate card
    plan_crate = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(crate_arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "crate"
    assert plan_crate.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_all_rarity_tier_cards_detected_as_menu() -> None:
    slots = ((0.025, 0.200), (0.215, 0.390), (0.405, 0.580), (0.595, 0.770))
    arr = np.full((180, 320, 3), (36, 36, 36), dtype=np.uint8)
    H, W, _ = arr.shape
    # Right dark Stats panel (matching real Wave 5 frame)
    arr[int(H * 0.10) : int(H * 0.90), int(W * 0.79) : int(W * 0.98)] = (18, 18, 20)
    # 3 Tier-2 Dark-Teal/Blue cards (exact RGB from real Xbox Wave 5 frame!) + 1 Tier-3 Dark-Purple card
    for i, (fx0, fx1) in enumerate(slots):
        x0, x1 = int(W * fx0), int(W * fx1)
        color = (44, 18, 56) if i == 3 else (14, 32, 36)
        arr[int(H * 0.35) : int(H * 0.58), x0:x1] = color
        arr[int(H * 0.585) : int(H * 0.640), x0 + 4 : x1 - 4] = (48, 52, 56)
    # Focus Slot 1 (Tier 2 Blue)
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.585) : int(H * 0.640), s1x0 + 4 : s1x1 - 4] = (205, 205, 205)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "upgrade"
    assert bot.telemetry.extra["target_slot"] == 3
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]


@pytest.mark.asyncio
async def test_brotato_v3_half_empty_shop_stays_in_shop_not_combat() -> None:
    arr = np.full((180, 320, 3), (62, 60, 56), dtype=np.uint8)
    H, W, _ = arr.shape
    # Persistent right Stats panel with translucent dark bg + bright stat rows in top & bottom halves
    arr[int(H * 0.10) : int(H * 0.72), int(W * 0.79) : int(W * 0.97)] = (34, 34, 36)
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 3, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)
    # Only Slots 0 and 3 remain (red unaffordable prices); middle Slots 1 & 2 bought (arena floor visible!)
    for fx0, fx1 in ((0.018, 0.195), (0.575, 0.755)):
        x0, x1 = int(W * fx0), int(W * fx1)
        arr[int(H * 0.18) : int(H * 0.48), x0:x1] = (14, 14, 16)
        cx = (x0 + x1) // 2
        arr[int(H * 0.49) : int(H * 0.55), cx - 10 : cx + 10] = (205, 42, 42)
    # Go (Wave 5) focused bright white button at bottom-right
    arr[int(H * 0.75) : int(H * 0.83), int(W * 0.77) : int(W * 0.97)] = (210, 210, 210)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert plan.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_real_item_found_crate_escapes_stats_and_takes() -> None:
    import asyncio

    arr = np.full((180, 320, 3), (38, 38, 38), dtype=np.uint8)
    H, W, _ = arr.shape
    # Shifted Stats panel at x=[0.57..0.77], leaving right edge [0.79..0.97] as dimmed floor
    arr[int(H * 0.18) : int(H * 0.90), int(W * 0.57) : int(W * 0.77)] = (16, 16, 18)
    for y in range(int(H * 0.22), int(H * 0.86), 12):
        arr[y : y + 3, int(W * 0.59) : int(W * 0.75)] = (180, 185, 190)
    # Single Item card at x=[0.28..0.48], y=[0.33..0.60]
    arr[int(H * 0.33) : int(H * 0.60), int(W * 0.28) : int(W * 0.48)] = (14, 14, 16)
    # Take & Recycle buttons initially dark
    ty0, ty1 = int(H * 0.65), int(H * 0.72)
    ry0, ry1 = int(H * 0.73), int(H * 0.80)
    bx0, bx1 = int(W * 0.22), int(W * 0.54)
    arr[ty0:ty1, bx0:bx1] = (14, 14, 16)
    arr[ry0:ry1, bx0:bx1] = (14, 14, 16)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    # 1) Focus stuck in shifted Stats panel -> DPAD_LEFT
    plan1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "crate"
    assert bot.telemetry.extra["focused"] == "crate_stats:0"
    assert plan1.actions[0].buttons == ["DPAD_LEFT"]

    # 2) Focus lands on Recycle -> DPAD_UP
    arr_rec = arr.copy()
    arr_rec[ry0:ry1, bx0:bx1] = (215, 215, 215)
    await asyncio.sleep(0.16)
    plan2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_rec)))
    assert bot.telemetry.extra["menu_screen"] == "crate"
    assert bot.telemetry.extra["focused"] == "crate_recycle:0"
    assert plan2.actions[0].buttons == ["DPAD_UP"]

    # 3) Focus lands on Take -> A
    arr_take = arr.copy()
    arr_take[ty0:ty1, bx0:bx1] = (215, 215, 215)
    await asyncio.sleep(0.16)
    plan3 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_take)))
    assert bot.telemetry.extra["menu_screen"] == "crate"
    assert bot.telemetry.extra["focused"] == "crate_take:0"
    assert plan3.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_run_over_modal_stops_safely() -> None:
    arr = np.full((180, 320, 3), (42, 42, 42), dtype=np.uint8)
    H, W, _ = arr.shape
    # Bright white "RUN LOST" / "RUN WON" header stripe
    arr[int(H * 0.15) : int(H * 0.22), int(W * 0.38) : int(W * 0.62)] = (230, 230, 230)
    # Solid centered white "Ok" button, NO right stats panel
    arr[int(H * 0.605) : int(H * 0.660), int(W * 0.35) : int(W * 0.65)] = (215, 215, 215)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "run_over"
    assert plan.actions[0].buttons == []
    assert bot.telemetry.note == "run_over-safe"


@pytest.mark.asyncio
async def test_brotato_v3_shop_rerolls_when_rich_and_stops_when_broke() -> None:
    import asyncio

    slots = ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755))
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    # Add bright stat text rows inside right Stats panel (matching real Xbox Shop)
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 3, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)
    # Visible (Y) REROLL button with white text (affordable)
    arr[int(H * 0.03) : int(H * 0.09), int(W * 0.58) : int(W * 0.75)] = (16, 16, 18)
    arr[int(H * 0.05) : int(H * 0.07), int(W * 0.61) : int(W * 0.72)] = (210, 210, 210)
    # Slot 0 focused on Buy with affordable heavy-debuff item (skipped); Slots 1-3 empty
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.18) : int(H * 0.48), s0x0:s0x1] = (14, 14, 16)
    # Realistic thin left-aligned red debuff text rows (does not trigger Tier-3 dark-red card bg!)
    arr[int(H * 0.36) : int(H * 0.385), s0x0 + 6 : s0x0 + 26] = (118, 36, 36)
    arr[int(H * 0.40) : int(H * 0.425), s0x0 + 6 : s0x0 + 26] = (118, 36, 36)
    fc = (slots[0][0] + slots[0][1]) * 0.5
    bx0, bx1 = int(W * (fc - 0.048)), int(W * (fc + 0.048))
    arr[int(H * 0.485) : int(H * 0.560), bx0:bx1] = (205, 205, 205)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    bot._wave_est = 7
    bot._weapons_est = 6

    # 1) Rich (reroll affordable & card affordable) -> instant Xbox Y button reroll
    plan1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert plan1.actions[0].buttons == ["Y"]

    # 2) Broke (card price turns red -> unaffordable) -> must NOT reroll, head toward Go
    arr_broke = arr.copy()
    arr_broke[int(H * 0.505) : int(H * 0.535), bx0 + 6 : bx1 - 6] = (210, 40, 40)
    await asyncio.sleep(0.16)
    plan2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_broke)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert plan2.actions[0].buttons in (["DPAD_RIGHT"], ["DPAD_DOWN"])


def _make_pre_run_base(width: int = 320, height: int = 180) -> np.ndarray:
    arr = np.full((height, width, 3), (62, 58, 56), dtype=np.uint8)
    # Top-left Back pill
    arr[int(height * 0.02) : int(height * 0.08), int(width * 0.015) : int(width * 0.14)] = (18, 18, 20)
    # Upper-right dark info card
    arr[int(height * 0.16) : int(height * 0.63), int(width * 0.52) : int(width * 0.90)] = (14, 14, 16)
    return arr


@pytest.mark.asyncio
async def test_brotato_v3_char_select_navigates_to_well_rounded_and_confirms() -> None:
    import asyncio

    arr = _make_pre_run_base()
    H, W, _ = arr.shape
    # 3x16 character grid dark tiles across y=[0.665..0.955], x=[0.032..0.968]
    arr[int(H * 0.665) : int(H * 0.955), int(W * 0.032) : int(W * 0.968)] = (22, 22, 24)

    def highlight_tile(base: np.ndarray, row: int, col: int) -> np.ndarray:
        out = base.copy()
        y0 = int(H * (0.665 + (0.955 - 0.665) * row / 3.0))
        y1 = int(H * (0.665 + (0.955 - 0.665) * (row + 1) / 3.0))
        x0 = int(W * (0.032 + (0.968 - 0.032) * col / 16.0))
        x1 = int(W * (0.032 + (0.968 - 0.032) * (col + 1) / 16.0))
        out[y0:y1, x0:x1] = (220, 220, 220)
        return out

    # auto_start_run=False must stay idle
    bot_idle = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_start_run=False, shop_action_interval_s=0.15)
    )
    p_idle = await bot_idle.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_tile(arr, 2, 1))))
    assert bot_idle.telemetry.extra["menu_screen"] == "char_select"
    assert p_idle.actions[0].buttons == []

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_start_run=True, shop_action_interval_s=0.15)
    )
    # Row 2 Col 1 -> DPAD_UP
    p1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_tile(arr, 2, 1))))
    assert p1.actions[0].buttons == ["DPAD_UP"]

    # Row 0 Col 0 -> DPAD_RIGHT
    await asyncio.sleep(0.16)
    p2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_tile(arr, 0, 0))))
    assert p2.actions[0].buttons == ["DPAD_RIGHT"]

    # Row 0 Col 1 (Well-Rounded) -> A
    await asyncio.sleep(0.16)
    p3 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_tile(arr, 0, 1))))
    assert p3.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_weapon_select_navigates_to_smg_and_confirms() -> None:
    import asyncio

    arr = _make_pre_run_base()
    H, W, _ = arr.shape
    # Single horizontal weapon row at y=[0.695..0.805], x=[0.09..0.91] (lower_rows stay floor!)
    arr[int(H * 0.695) : int(H * 0.805), int(W * 0.09) : int(W * 0.91)] = (22, 22, 24)

    def highlight_x(fx: float) -> np.ndarray:
        out = arr.copy()
        cx = int(W * fx)
        out[int(H * 0.695) : int(H * 0.805), cx - 8 : cx + 8] = (220, 220, 220)
        return out

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_start_run=True, shop_action_interval_s=0.15)
    )
    # Left tile (x=0.14) -> DPAD_RIGHT
    p1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_x(0.14))))
    assert bot.telemetry.extra["menu_screen"] == "weapon_select"
    assert p1.actions[0].buttons == ["DPAD_RIGHT"]

    # SMG slot (x=0.60) -> A
    await asyncio.sleep(0.16)
    p2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_x(0.60))))
    assert bot.telemetry.extra["menu_screen"] == "weapon_select"
    assert p2.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_difficulty_select_confirms_danger_zero() -> None:
    import asyncio

    arr = _make_pre_run_base()
    H, W, _ = arr.shape
    # Centered difficulty strip x=[0.30..0.70], y=[0.665..0.770] (left_row [0.09..0.28] stays floor!)
    arr[int(H * 0.665) : int(H * 0.770), int(W * 0.30) : int(W * 0.70)] = (22, 22, 24)

    def highlight_x(fx: float) -> np.ndarray:
        out = arr.copy()
        cx = int(W * fx)
        out[int(H * 0.665) : int(H * 0.770), cx - 8 : cx + 8] = (220, 220, 220)
        return out

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_start_run=True, shop_action_interval_s=0.15)
    )
    # Danger 2 (x=0.48) -> DPAD_LEFT
    p1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_x(0.48))))
    assert bot.telemetry.extra["menu_screen"] == "difficulty_select"
    assert p1.actions[0].buttons == ["DPAD_LEFT"]

    # Danger 0 (x=0.34) -> A
    await asyncio.sleep(0.16)
    p2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(highlight_x(0.34))))
    assert bot.telemetry.extra["menu_screen"] == "difficulty_select"
    assert p2.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_xbox_controller_confirm_modal_presses_a() -> None:
    arr = np.full((180, 320, 3), (32, 32, 32), dtype=np.uint8)
    H, W, _ = arr.shape
    # Bottom-left green-bordered Xbox confirm button
    y0, y1 = int(H * 0.71), int(H * 0.83)
    x0, x1 = int(W * 0.04), int(W * 0.22)
    arr[y0:y1, x0:x1] = (65, 135, 42)
    arr[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4] = (78, 78, 78)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "xbox_confirm"
    assert plan.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_in_game_pause_menu_stays_safe_by_default_and_resumes_when_auto_start() -> None:
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    # Bright stat rows in right Stats panel
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 3, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)
    # Full-width dark bottom Wave 1/20 progress bar with white milestone dots
    arr[int(H * 0.87) : int(H * 0.96), int(W * 0.03) : int(W * 0.97)] = (14, 14, 16)
    for x in range(int(W * 0.08), int(W * 0.92), int(W * 0.05)):
        arr[int(H * 0.90) : int(H * 0.925), x : x + 4] = (235, 235, 235)
    # 6 left menu bars crossing Slot0-Slot1 gap [0.192..0.212]
    arr[int(H * 0.23) : int(H * 0.70), int(W * 0.025) : int(W * 0.335)] = (14, 14, 16)

    # Default auto_start_run=False -> stays safely paused
    bot_safe = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=False, shop_action_interval_s=0.15)
    )
    p_safe = await bot_safe.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot_safe.telemetry.extra["menu_screen"] == "pause_in_game"
    assert p_safe.actions[0].buttons == []

    # auto_start_run=True -> presses B to resume combat
    bot_auto = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, shop_action_interval_s=0.15)
    )
    p_auto = await bot_auto.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot_auto.telemetry.extra["menu_screen"] == "pause_in_game"
    assert p_auto.actions[0].buttons == ["B"]


@pytest.mark.asyncio
async def test_brotato_v3_upgrade_on_bright_sandy_map_translucent_stats_panel() -> None:
    arr = np.full((180, 320, 3), (58, 54, 48), dtype=np.uint8)
    H, W, _ = arr.shape
    # Translucent right Stats panel (max=38 >= 30 so stats_dark_30 == 0, dark50 == 1.0)
    arr[int(H * 0.10) : int(H * 0.90), int(W * 0.79) : int(W * 0.98)] = (38, 36, 36)
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 3, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)
    # 4 dark Level Up cards
    for fx0, fx1 in ((0.025, 0.200), (0.215, 0.390), (0.405, 0.580), (0.595, 0.770)):
        arr[int(H * 0.35) : int(H * 0.58), int(W * fx0) : int(W * fx1)] = (14, 14, 16)
    # Bright focused Reroll button
    arr[int(H * 0.69) : int(H * 0.78), int(W * 0.26) : int(W * 0.54)] = (210, 210, 210)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "upgrade"
    assert bot.telemetry.extra["focused"] == "upgrade_reroll:0"
    assert plan.actions[0].buttons == ["DPAD_UP"]


@pytest.mark.asyncio
async def test_brotato_v3_run_won_always_stops_and_run_lost_auto_restarts() -> None:
    arr = np.full((180, 320, 3), (42, 42, 42), dtype=np.uint8)
    H, W, _ = arr.shape
    arr[int(H * 0.15) : int(H * 0.22), int(W * 0.38) : int(W * 0.62)] = (230, 230, 230)
    arr[int(H * 0.605) : int(H * 0.660), int(W * 0.35) : int(W * 0.65)] = (215, 215, 215)

    # 1) Alive red HP bar -> RUN WON -> ALWAYS stops safely
    arr_won = arr.copy()
    arr_won[int(H * 0.02) : int(H * 0.055), int(W * 0.02) : int(W * 0.15)] = (215, 35, 35)
    bot_won = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, shop_action_interval_s=0.15)
    )
    p_won = await bot_won.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_won)))
    assert bot_won.telemetry.extra["menu_screen"] == "run_won"
    assert p_won.actions[0].buttons == []
    assert bot_won.telemetry.note == "run_won-safe"

    # 2) Dead 0-HP bar -> RUN LOST -> auto-restarts with A when auto_start_run=True
    arr_lost = arr.copy()
    arr_lost[int(H * 0.02) : int(H * 0.055), int(W * 0.02) : int(W * 0.15)] = (60, 60, 60)
    bot_lost = BrotatoPotentialFieldBot(
        BrotatoBotConfig(
            player_color="solo",
            auto_shop=True,
            auto_start_run=True,
            auto_restart_on_loss=True,
            shop_action_interval_s=0.15,
        )
    )
    p_lost = await bot_lost.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_lost)))
    assert bot_lost.telemetry.extra["menu_screen"] == "run_over"
    assert p_lost.actions[0].buttons == ["A"]
    assert bot_lost.telemetry.note == "auto-restart-lost A"


@pytest.mark.asyncio
async def test_brotato_v3_run_summary_navigates_to_restart_when_auto_start() -> None:
    import asyncio

    arr = np.full((180, 320, 3), (40, 40, 40), dtype=np.uint8)
    H, W, _ = arr.shape
    # Far-left Stats panel [0.04..0.25, 0.14..0.84] with bright stat rows in top & bottom halves
    arr[int(H * 0.14) : int(H * 0.84), int(W * 0.04) : int(W * 0.25)] = (14, 14, 16)
    for y in range(int(H * 0.18), int(H * 0.80), 12):
        arr[y : y + 3, int(W * 0.06) : int(W * 0.22)] = (180, 185, 190)
    # Bottom 3 buttons: Restart | New Run | Main Menu
    arr[int(H * 0.90) : int(H * 0.97), int(W * 0.17) : int(W * 0.82)] = (14, 14, 16)

    # 1) auto_start_run=False -> stays safely idle
    bot_safe = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=False, shop_action_interval_s=0.15)
    )
    p_safe = await bot_safe.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot_safe.telemetry.extra["menu_screen"] == "run_summary"
    assert p_safe.actions[0].buttons == []

    # 2) auto_start_run=True, focus elsewhere -> DPAD_DOWN
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, shop_action_interval_s=0.15)
    )
    p1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert p1.actions[0].buttons == ["DPAD_DOWN"]

    # 3) Focus on New Run (0.35..0.49) -> DPAD_LEFT
    arr_other = arr.copy()
    arr_other[int(H * 0.90) : int(H * 0.97), int(W * 0.35) : int(W * 0.49)] = (215, 215, 215)
    await asyncio.sleep(0.16)
    p2 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_other)))
    assert p2.actions[0].buttons == ["DPAD_LEFT"]

    # 4) Focus on Restart (0.17..0.33) -> A
    arr_rst = arr.copy()
    arr_rst[int(H * 0.90) : int(H * 0.97), int(W * 0.17) : int(W * 0.33)] = (215, 215, 215)
    await asyncio.sleep(0.16)
    p3 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_rst)))
    assert p3.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v3_shop_prefers_ranged_gun_over_melee_wrench() -> None:
    slots = ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755))
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 3, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)

    # Slot 0: affordable Wrench (white text + cyan engineering wrench icon), focused
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.18) : int(H * 0.48), s0x0:s0x1] = (14, 14, 16)
    arr[int(H * 0.30) : int(H * 0.37), s0x0 + 8 : s0x1 - 8] = (215, 215, 215)
    arr[int(H * 0.39) : int(H * 0.44), s0x0 + 10 : s0x0 + 18] = (55, 165, 210)
    fc0 = (slots[0][0] + slots[0][1]) * 0.5
    arr[int(H * 0.485) : int(H * 0.560), int(W * (fc0 - 0.048)) : int(W * (fc0 + 0.048))] = (205, 205, 205)

    # Slot 1: affordable SMG (white text + magenta ranged bow icon)
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.18) : int(H * 0.48), s1x0:s1x1] = (14, 14, 16)
    arr[int(H * 0.30) : int(H * 0.37), s1x0 + 8 : s1x1 - 8] = (215, 215, 215)
    arr[int(H * 0.39) : int(H * 0.44), s1x0 + 10 : s1x0 + 18] = (195, 70, 175)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, weapon_focus="ranged", shop_action_interval_s=0.15)
    )
    bot._weapons_est = 2
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert bot.telemetry.extra["target_slot"] == 1
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]


@pytest.mark.asyncio
async def test_brotato_v3_upgrade_values_magenta_ranged_damage_for_smg_build() -> None:
    slots = ((0.025, 0.200), (0.215, 0.390), (0.405, 0.580), (0.595, 0.770))
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    for i, (fx0, fx1) in enumerate(slots):
        x0, x1 = int(W * fx0), int(W * fx1)
        arr[int(H * 0.35) : int(H * 0.58), x0:x1] = (14, 14, 16)
        arr[int(H * 0.585) : int(H * 0.640), x0 + 4 : x1 - 4] = (45, 45, 48)
    # Slot 0 focused Common white icon
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.585) : int(H * 0.640), s0x0 + 4 : s0x1 - 4] = (210, 210, 210)
    arr[int(H * 0.37) : int(H * 0.44), s0x0 + 6 : s0x0 + 18] = (205, 205, 205)
    # Slot 2 Common magenta Ranged Damage icon
    s2x0 = int(W * slots[2][0])
    arr[int(H * 0.37) : int(H * 0.44), s2x0 + 6 : s2x0 + 18] = (195, 75, 175)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, weapon_focus="ranged", shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.extra["menu_screen"] == "upgrade"
    assert bot.telemetry.extra["target_slot"] == 2
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]


@pytest.mark.asyncio
async def test_brotato_v4_ignores_healer_green_aura_and_detects_maroon_bruiser() -> None:
    arr = np.full((180, 320, 3), (115, 95, 94), dtype=np.uint8)
    # Solo potato at center
    arr[82:98, 152:168] = (240, 236, 228)
    # Giant Healer green healing aura (radius ~28px on 320x180 -> >38 virtual px -> MUST BE DROPPED)
    yy, xx = np.ogrid[:180, :320]
    aura_mask = ((xx - 220) ** 2 + (yy - 125) ** 2) <= 28 ** 2
    arr[aura_mask] = (96, 146, 109)
    # Tiny real green material drop (MUST BE KEPT)
    arr[76:84, 66:74] = (107, 157, 108)
    # Wave 8 dark-red/maroon Bruiser (MUST BE DETECTED as enemy threat)
    arr[92:118, 118:138] = (85, 37, 51)

    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(player_color="solo"))
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.loot_count == 1
    assert bot.telemetry.threat_count >= 1


@pytest.mark.asyncio
async def test_brotato_v4_hard_rejects_offclass_wrench_in_ranged_build() -> None:
    slots = ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755))
    arr = _make_intermission_base()
    H, W, _ = arr.shape
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 3, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)

    # ONLY Slot 0: affordable cyan engineering Wrench, focused on Slot 0
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.18) : int(H * 0.48), s0x0:s0x1] = (14, 14, 16)
    arr[int(H * 0.30) : int(H * 0.37), s0x0 + 8 : s0x1 - 8] = (215, 215, 215)
    arr[int(H * 0.39) : int(H * 0.44), s0x0 + 10 : s0x0 + 18] = (55, 165, 210)
    fc0 = (slots[0][0] + slots[0][1]) * 0.5
    arr[int(H * 0.485) : int(H * 0.560), int(W * (fc0 - 0.048)) : int(W * (fc0 + 0.048))] = (205, 205, 205)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, weapon_focus="ranged", shop_action_interval_s=0.15)
    )
    bot._weapons_est = 1
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert plan.actions[0].buttons != ["A"]


@pytest.mark.asyncio
async def test_brotato_v4_run_summary_new_run_and_no_blind_restart_on_loss() -> None:
    import asyncio

    # 1) RUN LOST with auto_start_run=True, auto_restart_on_loss=False -> MUST stop safely
    lost = np.full((180, 320, 3), (42, 42, 42), dtype=np.uint8)
    H, W, _ = lost.shape
    lost[int(H * 0.15) : int(H * 0.22), int(W * 0.38) : int(W * 0.62)] = (230, 230, 230)
    lost[int(H * 0.605) : int(H * 0.660), int(W * 0.35) : int(W * 0.65)] = (215, 215, 215)
    bot_stop = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, auto_restart_on_loss=False, shop_action_interval_s=0.15)
    )
    p_stop = await bot_stop.decide(AgentObservation(current_frame=_encode_rgb_frame(lost)))
    assert bot_stop.telemetry.extra["menu_screen"] == "run_over"
    assert p_stop.actions[0].buttons == []
    assert bot_stop.telemetry.note == "run_over-safe"

    # 2) Run Summary with summary_action="new_run"
    arr = np.full((180, 320, 3), (40, 40, 40), dtype=np.uint8)
    arr[int(H * 0.14) : int(H * 0.84), int(W * 0.04) : int(W * 0.25)] = (14, 14, 16)
    for y in range(int(H * 0.18), int(H * 0.80), 12):
        arr[y : y + 3, int(W * 0.06) : int(W * 0.22)] = (180, 185, 190)
    arr[int(H * 0.90) : int(H * 0.97), int(W * 0.17) : int(W * 0.82)] = (14, 14, 16)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, summary_action="new_run", shop_action_interval_s=0.15)
    )
    a_rst = arr.copy()
    a_rst[int(H * 0.90) : int(H * 0.97), int(W * 0.17) : int(W * 0.33)] = (215, 215, 215)
    assert (await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(a_rst)))).actions[0].buttons == ["DPAD_RIGHT"]

    a_main = arr.copy()
    a_main[int(H * 0.90) : int(H * 0.97), int(W * 0.52) : int(W * 0.80)] = (215, 215, 215)
    await asyncio.sleep(0.16)
    assert (await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(a_main)))).actions[0].buttons == ["DPAD_LEFT"]

    a_new = arr.copy()
    a_new[int(H * 0.90) : int(H * 0.97), int(W * 0.34) : int(W * 0.50)] = (215, 215, 215)
    await asyncio.sleep(0.16)
    assert (await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(a_new)))).actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v41_ranged_whitelist_rejects_silver_melee_dagger_and_buys_ranged_gun() -> None:
    slots = ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755))
    arr = _make_intermission_base(width=640, height=360)
    H, W, _ = arr.shape
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 6, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)

    # Slot 0: focused affordable silver melee weapon (Thief Dagger style — white text, zero magenta/orange/cyan)
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.18) : int(H * 0.48), s0x0:s0x1] = (14, 14, 16)
    arr[int(H * 0.29) : int(H * 0.38), s0x0 + 16 : s0x1 - 16] = (215, 215, 215)
    fc0 = (slots[0][0] + slots[0][1]) * 0.5
    arr[int(H * 0.485) : int(H * 0.560), int(W * (fc0 - 0.048)) : int(W * (fc0 + 0.048))] = (205, 205, 205)

    # Slot 1: affordable ranged gun with muted real-Xbox magenta bow icon [125, 101, 115] at y=0.256
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.18) : int(H * 0.48), s1x0:s1x1] = (14, 14, 16)
    arr[int(H * 0.29) : int(H * 0.38), s1x0 + 16 : s1x1 - 16] = (215, 215, 215)
    arr[int(H * 0.252) : int(H * 0.264), s1x0 + 28 : s1x0 + 36] = (125, 80, 115)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, weapon_focus="ranged", shop_action_interval_s=0.15)
    )
    bot._weapons_est = 3
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert bot.telemetry.extra["target_slot"] == 1
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]


@pytest.mark.asyncio
async def test_brotato_v41_real_grey_hp_bar_with_white_digits_reads_low_hp() -> None:
    arr = np.full((360, 640, 3), (115, 95, 94), dtype=np.uint8)
    # Solo potato at center
    arr[164:196, 304:336] = (240, 236, 228)
    # Real Xbox Wave 8 HP bar (10/36): black frame, short red fill x=0.02..0.055, grey track + white digits to x=0.172
    arr[8:26, 12:124] = (10, 10, 12)
    arr[11:22, 13:36] = (190, 42, 42)
    arr[11:22, 36:120] = (64, 64, 64)
    # White HUD digits "10 / 36" inside grey track
    arr[12:21, 52:56] = (210, 210, 210)
    arr[12:21, 61:66] = (210, 210, 210)
    arr[12:21, 70:74] = (210, 210, 210)
    # Nearby green loot drop to confirm low HP suppresses loot greed
    arr[170:186, 420:436] = (107, 157, 108)

    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(player_color="solo", enable_hp_reader=True))
    for _ in range(5):
        await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert bot.telemetry.extra["health_est"] < 0.45


@pytest.mark.asyncio
async def test_brotato_v41_pre_run_three_screens_with_real_grey_back_pill_and_white_icons() -> None:
    def make_real_pre_run() -> np.ndarray:
        out = np.full((360, 640, 3), (78, 72, 66), dtype=np.uint8)
        # Real Xbox grey "← 返回" capsule (interior RGB ~38, NOT pure black)
        out[10:28, 12:92] = (38, 38, 38)
        # Left card
        out[58:226, 68:320] = (46, 44, 42)
        return out

    # 1) Character Select: focused Random tile (Row 0, Col 0) + 3x16 grid
    c_arr = make_real_pre_run()
    c_arr[58:226, 326:448] = (14, 14, 16)  # dark options panel
    c_arr[240:344, 20:620] = (20, 20, 22)
    for row in range(3):
        ry0 = int(360 * (0.665 + (0.955 - 0.665) * row / 3.0))
        ry1 = int(360 * (0.665 + (0.955 - 0.665) * (row + 1) / 3.0))
        for col in range(16):
            cx0 = int(640 * (0.032 + (0.968 - 0.032) * col / 16.0))
            cx1 = int(640 * (0.032 + (0.968 - 0.032) * (col + 1) / 16.0))
            c_arr[ry0 + 3 : ry1 - 3, cx0 + 3 : cx1 - 3] = (48, 48, 50)
    # Highlight Row 0, Col 0
    c_arr[240:274, 20:58] = (225, 225, 225)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_start_run=True, shop_action_interval_s=0.15)
    )
    p_c = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(c_arr)))
    assert bot.telemetry.extra["menu_screen"] == "char_select"
    assert bot.telemetry.extra["focused"] == "char_tile:0"
    assert p_c.actions[0].buttons == ["DPAD_RIGHT"]

    # 2) Weapon Select: '?' selected at x=0.114, bright white Fist/Spear distractors at x=0.28 and x=0.89!
    import asyncio

    w_arr = make_real_pre_run()
    w_arr[58:226, 326:448] = (14, 14, 16)
    w_arr[250:286, 56:584] = (22, 22, 24)
    w_arr[252:284, 60:86] = (225, 225, 225)  # selected '?' slot at x~0.114
    w_arr[258:276, 174:186] = (230, 230, 230)  # smaller white Fist icon distractor
    w_arr[258:276, 564:576] = (230, 230, 230)  # smaller white Spear icon distractor

    await asyncio.sleep(0.16)
    p_w = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(w_arr)))
    assert bot.telemetry.extra["menu_screen"] == "weapon_select"
    foc_w = bot.telemetry.extra["focused"]
    assert foc_w.startswith("weapon_x:") and 9 <= int(foc_w.split(":")[1]) <= 13
    assert p_w.actions[0].buttons == ["DPAD_RIGHT"]

    # 3) Difficulty Select: dark SMG + Danger 0 panels reaching x=0.90, far-right margin stays floor!
    d_arr = make_real_pre_run()
    d_arr[58:226, 326:576] = (14, 14, 16)
    d_arr[240:276, 192:448] = (22, 22, 24)
    d_arr[242:274, 200:236] = (225, 225, 225)  # Danger 0 focused at x~0.34

    await asyncio.sleep(0.16)
    p_d = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(d_arr)))
    assert bot.telemetry.extra["menu_screen"] == "difficulty_select"
    foc_d = bot.telemetry.extra["focused"]
    assert foc_d.startswith("diff_x:") and 32 <= int(foc_d.split(":")[1]) <= 36
    assert p_d.actions[0].buttons == ["A"]


@pytest.mark.asyncio
async def test_brotato_v41_black_disconnect_frame_stays_menu_idle() -> None:
    arr = np.full((180, 320, 3), (8, 8, 8), dtype=np.uint8)
    # Small centered bright disconnect text strip (no right Stats panel, very dark mean)
    arr[82:96, 100:220] = (210, 210, 210)
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "menu_idle"
    assert plan.actions[0].buttons == []


@pytest.mark.asyncio
async def test_brotato_v42_bottom_row_weapon_recycle_popup_presses_b() -> None:
    arr = _make_intermission_base(width=640, height=360)
    H, W, _ = arr.shape
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 6, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)
    # 4 dimmed shop cards behind the popup (matching real Xbox Shop Wave 4)
    for fx0, fx1 in ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755)):
        arr[int(H * 0.18) : int(H * 0.46), int(W * fx0) : int(W * fx1)] = (14, 14, 16)
    # Dark bottom-row weapon popup modal box
    arr[int(H * 0.40) : int(H * 0.83), int(W * 0.45) : int(W * 0.64)] = (14, 14, 16)

    # 1) Focused Recycle (+8) button at y=[0.72..0.77], x=[0.46..0.63]
    arr_rec = arr.copy()
    arr_rec[int(H * 0.72) : int(H * 0.77), int(W * 0.46) : int(W * 0.63)] = (215, 215, 215)
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    p1 = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_rec)))
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert bot.telemetry.extra["focused"] == "popup:0"
    assert p1.actions[0].buttons == ["B"]
    assert bot.telemetry.note == "shop-cancel-popup"

    # 2) Focused Cancel button at y=[0.78..0.83], x=[0.46..0.63]
    arr_can = arr.copy()
    arr_can[int(H * 0.78) : int(H * 0.83), int(W * 0.46) : int(W * 0.63)] = (215, 215, 215)
    bot2 = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, shop_action_interval_s=0.15)
    )
    p2 = await bot2.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_can)))
    assert bot2.telemetry.extra["focused"] == "popup:0"
    assert p2.actions[0].buttons == ["B"]


@pytest.mark.asyncio
async def test_brotato_v42_english_melee_weapon_with_red_green_stats_hard_rejected() -> None:
    slots = ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755))
    arr = _make_intermission_base(width=640, height=360)
    H, W, _ = arr.shape
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 6, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)

    # Slot 0: focused affordable English melee weapon (Lightning Shiv style):
    # 5 white label rows on left 22% (tight y=[0.245..0.368]) + green/red stat values on right half
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.18) : int(H * 0.48), s0x0:s0x1] = (14, 14, 16)
    for fy in (0.252, 0.278, 0.304, 0.330, 0.354):
        y = int(H * fy)
        arr[y : y + 3, int(W * (slots[0][0] + 0.012)) : int(W * (slots[0][0] + 0.055))] = (205, 205, 205)
    # Green Damage/Range & red Cooldown values on right side (must NOT fool is_weapon into False!)
    arr[int(H * 0.252) : int(H * 0.264), int(W * (slots[0][0] + 0.085)) : int(W * (slots[0][0] + 0.130))] = (75, 195, 85)
    arr[int(H * 0.304) : int(H * 0.316), int(W * (slots[0][0] + 0.085)) : int(W * (slots[0][0] + 0.125))] = (210, 60, 50)
    arr[int(H * 0.354) : int(H * 0.366), int(W * (slots[0][0] + 0.085)) : int(W * (slots[0][0] + 0.130))] = (75, 195, 85)
    fc0 = (slots[0][0] + slots[0][1]) * 0.5
    arr[int(H * 0.485) : int(H * 0.560), int(W * (fc0 - 0.048)) : int(W * (fc0 + 0.048))] = (205, 205, 205)

    # Slot 1: affordable ranged gun with 5 white label rows + magenta bow pixels at y=0.256
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.18) : int(H * 0.48), s1x0:s1x1] = (14, 14, 16)
    for fy in (0.252, 0.278, 0.304, 0.330, 0.354):
        y = int(H * fy)
        arr[y : y + 3, int(W * (slots[1][0] + 0.012)) : int(W * (slots[1][0] + 0.055))] = (205, 205, 205)
    arr[int(H * 0.252) : int(H * 0.264), s1x0 + 48 : s1x0 + 56] = (125, 80, 115)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, weapon_focus="ranged", shop_action_interval_s=0.15)
    )
    bot._weapons_est = 3
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    cards = bot.telemetry.extra.get("cards") or []
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert bot.telemetry.extra["target_slot"] == 1
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]
    if len(cards) >= 2:
        assert cards[0]["is_weapon"] is True and cards[0]["score"] == -5.0
        assert cards[1]["is_weapon"] is True and cards[1]["score"] >= 30.0


@pytest.mark.asyncio
async def test_brotato_v43_spear_blank_bottom_and_plank_green_passive_both_rejected_while_cake_bought() -> None:
    slots = ((0.018, 0.195), (0.205, 0.380), (0.390, 0.565), (0.575, 0.755))
    arr = _make_intermission_base(width=640, height=360)
    H, W, _ = arr.shape
    for fy in (0.18, 0.26, 0.34, 0.48, 0.56, 0.64):
        y = int(H * fy)
        arr[y : y + 6, int(W * 0.81) : int(W * 0.94)] = (180, 185, 190)

    # Slot 0: Spear-style blue T2 melee weapon (5 white lines in 0.245..0.368, blank below 0.37, zero magenta)
    s0x0, s0x1 = int(W * slots[0][0]), int(W * slots[0][1])
    arr[int(H * 0.18) : int(H * 0.48), s0x0:s0x1] = (14, 32, 42)
    for fy in (0.252, 0.278, 0.304, 0.330, 0.354):
        y = int(H * fy)
        arr[y : y + 3, int(W * (slots[0][0] + 0.012)) : int(W * (slots[0][0] + 0.055))] = (205, 205, 205)
    fc0 = (slots[0][0] + slots[0][1]) * 0.5
    arr[int(H * 0.485) : int(H * 0.560), int(W * (fc0 - 0.048)) : int(W * (fc0 + 0.048))] = (205, 205, 205)

    # Slot 1: Plank-style melee weapon (5 white lines in 0.245..0.368 + green passive in left margin y=0.39..0.42)
    s1x0, s1x1 = int(W * slots[1][0]), int(W * slots[1][1])
    arr[int(H * 0.18) : int(H * 0.48), s1x0:s1x1] = (14, 14, 16)
    for fy in (0.252, 0.278, 0.304, 0.330, 0.354):
        y = int(H * fy)
        arr[y : y + 3, int(W * (slots[1][0] + 0.012)) : int(W * (slots[1][0] + 0.055))] = (205, 205, 205)
    arr[int(H * 0.39) : int(H * 0.42), int(W * (slots[1][0] + 0.012)) : int(W * (slots[1][0] + 0.048))] = (70, 190, 80)

    # Slot 2: Cake-style common survival item (+3 Max HP green, -1% Damage small red)
    s2x0, s2x1 = int(W * slots[2][0]), int(W * slots[2][1])
    arr[int(H * 0.18) : int(H * 0.48), s2x0:s2x1] = (14, 14, 16)
    arr[int(H * 0.28) : int(H * 0.305), int(W * (slots[2][0] + 0.012)) : int(W * (slots[2][0] + 0.058))] = (70, 195, 80)
    arr[int(H * 0.33) : int(H * 0.345), int(W * (slots[2][0] + 0.012)) : int(W * (slots[2][0] + 0.036))] = (195, 55, 50)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, weapon_focus="ranged", shop_action_interval_s=0.15)
    )
    bot._weapons_est = 4
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    cards_s = bot.telemetry.extra.get("cards_summary", "")
    assert bot.telemetry.extra["menu_screen"] == "shop"
    assert bot.telemetry.extra["target_slot"] == 2
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]
    assert "S0:WPN=-5.0" in cards_s
    assert "S1:WPN=-5.0" in cards_s
    assert "S2:ITM=" in cards_s


@pytest.mark.asyncio
async def test_brotato_v43_xbox_dashboard_green_wave_stays_menu_idle() -> None:
    arr = np.full((180, 320, 3), (12, 14, 16), dtype=np.uint8)
    H, W, _ = arr.shape
    # Sweeping dark-green Xbox Dashboard background across upper-middle y=[0.08..0.55]
    arr[int(H * 0.08) : int(H * 0.55), :] = (10, 58, 12)
    # Bottom dark tile row
    arr[int(H * 0.60) : int(H * 0.90), int(W * 0.05) : int(W * 0.95)] = (20, 22, 24)
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_shop=True, auto_start_run=True, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "shop"
    assert bot.telemetry.extra["menu_screen"] == "menu_idle"
    assert plan.actions[0].buttons == []


@pytest.mark.asyncio
async def test_brotato_v43_crash_zone_bruiser_and_dark_crimson_charger_detected() -> None:
    arr = np.full((180, 320, 3), (79, 94, 91), dtype=np.uint8)
    # Solo potato at center (0.50, 0.50)
    arr[84:96, 154:166] = (240, 236, 228)
    # Muted lavender Bruiser (80, 84, 101) just ~0.032 left of center (inside old 0.045 self_excl!)
    arr[82:98, 144:152] = (80, 84, 101)
    # Dark-crimson Charger (100, 22, 20) (b < 28, below old maroon_bruiser gate)
    arr[62:78, 210:226] = (100, 22, 20)

    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(player_color="solo"))
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert bot.telemetry.threat_count >= 2


@pytest.mark.asyncio
async def test_brotato_v44_coop_orange_ignores_top_right_hud_icon_and_tracks_arena_potato() -> None:
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    # Stationary top-right 2P orange material HUD icon around (0.93, 0.15)
    arr[24:31, 295:302] = (235, 115, 35)
    # Real Xbox salmon-orange 2P ring + white potato at (154, 98) -> (0.481, 0.544)
    arr[93:103, 148:160] = (180, 108, 76)
    arr[92:98, 151:157] = (235, 232, 224)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="orange", kite_swirl=0.0, stick_smoothing=1.0)
    )
    await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert abs(bot.telemetry.self_pos[0] - (154 / 320)) < 0.06
    assert abs(bot.telemetry.self_pos[1] - (98 / 180)) < 0.06


@pytest.mark.asyncio
async def test_brotato_v44_coop_shop_cancels_cancel_pill_buys_affordable_and_readies() -> None:
    def _base_coop2_shop() -> np.ndarray:
        a = np.full((180, 320, 3), (45, 78, 88), dtype=np.uint8)  # 1P teal left
        a[:, 160:] = (92, 62, 42)  # 2P warm brown right
        # Dark shop card box & Ready bar on 2P side
        a[int(180 * 0.17) : int(180 * 0.44), int(320 * 0.53) : int(320 * 0.97)] = (14, 14, 16)
        a[int(180 * 0.89) : int(180 * 0.97), int(320 * 0.54) : int(320 * 0.96)] = (14, 14, 16)
        return a

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="orange", auto_shop=True, shop_action_interval_s=0.15)
    )

    # Sub-case A: orange Cancel pill at y=[0.84..0.87], x=[0.55..0.70] -> press B
    arr_pop = _base_coop2_shop()
    arr_pop[int(180 * 0.82) : int(180 * 0.88), int(320 * 0.55) : int(320 * 0.72)] = (195, 118, 72)
    plan_a = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_pop, timestamp=1.0)))
    assert bot.telemetry.extra["menu_screen"] == "coop_split"
    assert plan_a.actions[0].buttons == ["B"]
    assert "coop-popup-cancel" in plan_a.tactic

    # Sub-case B: Row 0 focused with orange highlight & white affordable price -> press A
    bot._last_shop_tap_ts = 0.0
    arr_buy = _base_coop2_shop()
    ry0, ry1 = int(180 * 0.185), int(180 * 0.243)
    arr_buy[ry0:ry1, int(320 * 0.53) : int(320 * 0.97)] = (195, 120, 65)
    arr_buy[ry0 + 2 : ry1 - 2, int(320 * 0.86) : int(320 * 0.94)] = (230, 230, 230)
    plan_b = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_buy, timestamp=2.0)))
    assert plan_b.actions[0].buttons == ["A"]
    assert plan_b.tactic == "coop-buy R0"

    # Sub-case C: Owned weapon row focused with no affordable rows -> DPAD_DOWN, never A
    bot._last_shop_tap_ts = 0.0
    arr_wpn = _base_coop2_shop()
    arr_wpn[int(180 * 0.45) : int(180 * 0.55), int(320 * 0.53) : int(320 * 0.60)] = (205, 120, 60)
    plan_c = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_wpn, timestamp=3.0)))
    assert plan_c.actions[0].buttons == ["DPAD_DOWN"]
    assert plan_c.tactic == "coop-down-from-wpn"

    # Sub-case D: Bottom Ready button highlighted -> press A
    bot._last_shop_tap_ts = 0.0
    arr_rdy = _base_coop2_shop()
    arr_rdy[int(180 * 0.89) : int(180 * 0.97), int(320 * 0.54) : int(320 * 0.96)] = (210, 125, 65)
    plan_d = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_rdy, timestamp=4.0)))
    assert plan_d.actions[0].buttons == ["A"]
    assert plan_d.tactic == "coop-ready(P2/2) A"


@pytest.mark.asyncio
async def test_brotato_v44_coop_3p_split_screen_shop_detects_middle_and_right_columns() -> None:
    def _base_3p() -> np.ndarray:
        a = np.full((180, 320, 3), (45, 78, 88), dtype=np.uint8)  # 1P teal [0..1/3]
        a[:, 106:213] = (92, 62, 42)  # 2P orange-brown [1/3..2/3]
        a[:, 213:] = (78, 52, 92)  # 3P purple [2/3..1]
        for cx0, cx1 in ((8, 98), (114, 205), (221, 312)):
            a[int(180 * 0.89) : int(180 * 0.97), cx0:cx1] = (14, 14, 16)
        return a

    # 2P orange auto-resolves col 2/3, ignores checkmarks in 1P & 3P, waits when in 2P
    bot2 = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="orange", auto_shop=True, shop_action_interval_s=0.15)
    )
    arr_other_ck = _base_3p()
    arr_other_ck[65:95, 35:70] = (106, 228, 90)
    arr_other_ck[65:95, 250:285] = (106, 228, 90)
    plan2 = await bot2.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_other_ck, timestamp=1.0)))
    assert bot2.telemetry.extra["coop_cols"] == 3
    assert bot2.telemetry.extra["coop_slot"] == 2
    assert plan2.tactic != "coop-ready-done"

    bot2._last_shop_tap_ts = 0.0
    arr_mid_ck = _base_3p()
    arr_mid_ck[65:95, 145:175] = (106, 228, 90)
    plan2_wait = await bot2.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_mid_ck, timestamp=2.0)))
    assert plan2_wait.actions[0].buttons == []
    assert plan2_wait.tactic == "coop-ready-done"

    # 3P purple auto-resolves col 3/3, cancels purple popup with B, waits on checkmark
    bot3 = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="purple", auto_shop=True, shop_action_interval_s=0.15)
    )
    arr_pop3 = _base_3p()
    arr_pop3[int(180 * 0.78) : int(180 * 0.87), 225:285] = (145, 95, 185)
    plan3 = await bot3.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_pop3, timestamp=1.0)))
    assert bot3.telemetry.extra["coop_cols"] == 3
    assert bot3.telemetry.extra["coop_slot"] == 3
    assert plan3.actions[0].buttons == ["B"]
    assert plan3.tactic == "coop-popup-cancel B"

    bot3._last_shop_tap_ts = 0.0
    arr_ck3 = _base_3p()
    arr_ck3[65:95, 250:285] = (106, 228, 90)
    plan3_wait = await bot3.decide(AgentObservation(current_frame=_encode_rgb_frame(arr_ck3, timestamp=2.0)))
    assert plan3_wait.actions[0].buttons == []
    assert plan3_wait.tactic == "coop-ready-done"


@pytest.mark.asyncio
async def test_brotato_v44_coop_4p_split_screen_detection_and_green_tint_safety() -> None:
    arr = np.full((180, 320, 3), (45, 78, 88), dtype=np.uint8)  # 1P teal
    arr[:, 80:160] = (92, 62, 42)  # 2P orange
    arr[:, 160:240] = (78, 52, 92)  # 3P purple
    arr[:, 240:] = (50, 88, 52)  # 4P soft green tint (must NOT trigger checkmark!)
    arr[int(180 * 0.89) : int(180 * 0.97), 246:314] = (14, 14, 16)

    bot4 = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="green", auto_shop=True, shop_action_interval_s=0.15)
    )
    plan = await bot4.decide(AgentObservation(current_frame=_encode_rgb_frame(arr, timestamp=1.0)))
    assert bot4.telemetry.extra["coop_cols"] == 4
    assert bot4.telemetry.extra["coop_slot"] == 4
    assert plan.tactic != "coop-ready-done"

    bot4._last_shop_tap_ts = 0.0
    arr[65:95, 265:295] = (106, 228, 90)  # neon green Ready checkmark in col 4
    plan_wait = await bot4.decide(AgentObservation(current_frame=_encode_rgb_frame(arr, timestamp=2.0)))
    assert plan_wait.actions[0].buttons == []
    assert plan_wait.tactic == "coop-ready-done"


@pytest.mark.asyncio
async def test_brotato_v44_coop_3p_multi_teammate_spacing_and_corner_hud_mask() -> None:
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    # Bot = 3P purple at (180, 95)
    arr[89:101, 174:186] = (165, 60, 225)
    # 1P real Xbox teal at (150, 95) + red overhead HP bar
    arr[89:101, 144:156] = (92, 186, 163)
    arr[76:80, 142:158] = (235, 30, 30)
    # 2P real Xbox orange at (180, 72) + red overhead HP bar
    arr[66:78, 174:186] = (214, 109, 66)
    arr[53:57, 172:188] = (235, 30, 30)
    # 3P bottom-left corner HUD red HP bar (must be masked!)
    arr[156:165, 8:44] = (235, 30, 30)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="purple", coop_players=3, kite_swirl=0.0, stick_smoothing=1.0)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert bot.telemetry.threat_count == 0
    assert bot.telemetry.extra["mate_count"] == 2
    assert plan.actions[0].lx > 0.15
    assert plan.actions[0].ly < -0.15


@pytest.mark.asyncio
async def test_brotato_v44_coop_3p_green_loot_not_confused_for_green_teammate() -> None:
    arr = np.full((180, 320, 3), (52, 48, 56), dtype=np.uint8)
    # Bot = 2P orange at (160, 95)
    arr[89:101, 154:166] = (235, 120, 30)
    # Pure green loot drop (no white potato, no overhead HP bar) at (220, 95)
    arr[90:100, 215:225] = (50, 235, 70)

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="orange", coop_players=3, kite_swirl=0.0, stick_smoothing=1.0)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(arr)))
    assert bot.telemetry.phase == "combat"
    assert bot.telemetry.loot_count >= 1
    assert bot.telemetry.extra["mate_count"] == 0
    assert plan.actions[0].lx > 0.3


@pytest.mark.asyncio
async def test_brotato_v44_coop_char_select_colored_focus_picks_well_rounded() -> None:
    def _char_frame(col_idx: int) -> np.ndarray:
        a = np.full((360, 640, 3), (78, 72, 66), dtype=np.uint8)
        # Real Xbox grey Back pill at top-left + lobby cards
        a[10:28, 12:92] = (38, 38, 38)
        a[58:226, 68:320] = (46, 44, 42)
        a[58:226, 326:448] = (14, 14, 16)
        # 3x16 character tile grid dark interiors
        y0, y1 = int(360 * 0.665), int(360 * 0.955)
        x0, x1 = int(640 * 0.032), int(640 * 0.968)
        a[y0:y1, x0:x1] = (20, 20, 22)
        # 2P orange focus tile on (row=0, col=col_idx)
        ry1 = int(360 * (0.665 + (0.955 - 0.665) / 3.0))
        cx0 = int(640 * (0.032 + (0.968 - 0.032) * col_idx / 16.0))
        cx1 = int(640 * (0.032 + (0.968 - 0.032) * (col_idx + 1) / 16.0))
        a[y0:ry1, cx0:cx1] = (205, 118, 68)
        return a

    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="orange", auto_start_run=True, shop_action_interval_s=0.15)
    )
    plan_nav = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(_char_frame(0), timestamp=1.0)))
    assert bot.telemetry.extra["menu_screen"] == "char_select"
    assert plan_nav.actions[0].buttons == ["DPAD_RIGHT"]
    assert plan_nav.tactic == "char-nav c0->c1"

    bot._last_shop_tap_ts = 0.0
    plan_pick = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(_char_frame(1), timestamp=2.0)))
    assert plan_pick.actions[0].buttons == ["A"]
    assert plan_pick.tactic == "char-pick-well-rounded"


# --- v5.0 Bilingual RapidOCR + SZMods build.gd semantic brain tests ---


def test_brotato_v5_build_brain_deficit_weights_match_build_gd() -> None:
    from xbox_ai_player.bots.brotato_ocr import BrotatoBuildBrain

    early_stats = {"max_hp": 15.0, "armor": 0.0, "lifesteal": 0.0, "hp_regen": 0.0, "ranged_damage": 0.0, "speed": 0.0}
    w_early = BrotatoBuildBrain.compute_stat_weights(early_stats, wave=3, weapon_focus="ranged", rapid_fire=True)
    assert w_early["max_hp"] == 4.3
    assert w_early["armor"] == 9.0
    assert w_early["lifesteal"] == 10.5
    assert w_early["ranged_damage"] > 20.0
    assert w_early["harvesting"] > 1.5
    assert w_early["melee_damage"] == 0.0

    late_stats = {"max_hp": 90.0, "armor": 20.0, "lifesteal": 12.0, "hp_regen": 6.0, "ranged_damage": 18.0, "speed": 24.0}
    w_late = BrotatoBuildBrain.compute_stat_weights(late_stats, wave=18, weapon_focus="ranged", rapid_fire=True)
    assert w_late["max_hp"] == 1.55
    assert w_late["armor"] == 5.0
    assert w_late["lifesteal"] == 1.45
    assert w_late["harvesting"] < 0.2


def test_brotato_v5_build_brain_bilingual_weapon_whitelist() -> None:
    from xbox_ai_player.bots.brotato_ocr import BrotatoBuildBrain, OcrBox

    def _mk(lines: list[str]) -> list[OcrBox]:
        return [OcrBox(t, 0.1, 0.2 + i * 0.04, 0.05, 0.18 + i * 0.04, 0.15, 0.22 + i * 0.04, 0.99) for i, t in enumerate(lines)]

    w = BrotatoBuildBrain.compute_stat_weights({}, wave=4, weapon_focus="ranged")
    smg_zh = BrotatoBuildBrain.score_card_ocr(_mk(["冲锋枪", "枪械", "伤害: 3", "冷却: 0.167s", "范围: 400 (远程)"]), weights=w, wave=4, weapons_filled=2)
    smg_en = BrotatoBuildBrain.score_card_ocr(_mk(["SMG II", "Gun", "Damage: 4", "Cooldown: 0.15s", "Range: 400"]), weights=w, wave=4, weapons_filled=2, tier=1)
    db_zh = BrotatoBuildBrain.score_card_ocr(_mk(["双管霰弹枪 II", "枪械", "冷却: 0.9s"]), weights=w, wave=4, weapons_filled=2, tier=1)
    cb_en = BrotatoBuildBrain.score_card_ocr(_mk(["Crossbow", "Precise", "Range: 450 (Ranged)"]), weights=w, wave=4, weapons_filled=2)
    assert smg_zh["kind"] == "WPN" and smg_zh["score"] > 50.0
    assert smg_en["kind"] == "WPN" and smg_en["score"] > smg_zh["score"]
    assert db_zh["kind"] == "WPN" and db_zh["score"] > 40.0
    assert cb_en["kind"] == "WPN" and cb_en["score"] > 40.0

    for bad in (
        ["长矛 II", "原始", "冷却: 0.8s"],
        ["Spear", "Primitive", "Range: 250"],
        ["扳手", "工具", "冷却: 1.0s"],
        ["Wrench", "Tool", "Damage: 12"],
        ["木板", "元素", "冷却: 1.1s"],
        ["Plank", "Elemental", "Cooldown: 1.1s"],
        ["雷光刀", "精准，元素", "冷却: 0.7s"],
        ["Lightning Shiv", "Precise", "Cooldown: 0.7s"],
    ):
        res = BrotatoBuildBrain.score_card_ocr(_mk(bad), weights=w, wave=4, weapons_filled=2)
        assert res["kind"] == "WPN" and res["score"] == -100.0, (bad, res)


def test_brotato_v5_build_brain_rejects_traps_and_boosts_synergies() -> None:
    from xbox_ai_player.bots.brotato_ocr import BrotatoBuildBrain, OcrBox

    def _mk(lines: list[str]) -> list[OcrBox]:
        return [OcrBox(t, 0.1, 0.2 + i * 0.04, 0.05, 0.18 + i * 0.04, 0.15, 0.22 + i * 0.04, 0.99) for i, t in enumerate(lines)]

    w = BrotatoBuildBrain.compute_stat_weights({"max_hp": 18.0, "lifesteal": 0.0}, wave=6, weapon_focus="ranged")
    for trap in ("奇怪的幽灵", "Weird Ghost", "酷刑", "Torture", "外星婴儿", "Alien Baby", "诱饵", "Bait", "变种人", "Mutant"):
        r = BrotatoBuildBrain.score_card_ocr(_mk([trap, "+5 最大生命值"]), weights=w, wave=6, weapons_filled=4)
        assert r["score"] <= -65.0, (trap, r)

    bandana = BrotatoBuildBrain.score_card_ocr(_mk(["头巾", "+1 贯通"]), weights=w, wave=6, weapons_filled=4)
    sharp = BrotatoBuildBrain.score_card_ocr(_mk(["Sharp Bullet", "+1 Piercing", "-5% Damage"]), weights=w, wave=6, weapons_filled=4)
    mushroom = BrotatoBuildBrain.score_card_ocr(_mk(["蘑菇", "+3 生命再生", "-2 幸运"]), weights=w, wave=6, weapons_filled=4)
    assert bandana["score"] >= 50.0
    assert sharp["score"] >= 40.0
    assert mushroom["score"] > 10.0


def test_brotato_v5_classify_screen_ocr_bilingual_all_screens() -> None:
    from xbox_ai_player.bots.brotato_ocr import OcrBox, classify_screen_ocr

    def _b(text: str, cx: float = 0.5, cy: float = 0.1) -> OcrBox:
        return OcrBox(text, cx, cy, cx - 0.05, cy - 0.02, cx + 0.05, cy + 0.02, 0.98)

    assert classify_screen_ocr([_b("角色选择", 0.5, 0.08), _b("返回", 0.06, 0.06)], is_solo=True)["screen"] == "char_select"
    assert classify_screen_ocr([_b("武器选择", 0.5, 0.08), _b("冲锋枪", 0.55, 0.25)], is_solo=False)["screen"] == "weapon_select"
    assert classify_screen_ocr([_b("危险 0", 0.35, 0.70), _b("危险 1", 0.45, 0.70)], is_solo=True)["screen"] == "difficulty_select"
    s = classify_screen_ocr([_b("商店 (第6波)", 0.25, 0.08), _b("刷新 - 4", 0.65, 0.08), _b("出发 (第7波)", 0.85, 0.80)], is_solo=True)
    assert s["screen"] == "shop" and s["wave"] == 6 and not s["has_recycle_popup"]
    sp = classify_screen_ocr([_b("Shop (Wave 4)", 0.25, 0.08), _b("Recycle (+8)", 0.52, 0.74), _b("Cancel", 0.52, 0.80)], is_solo=True)
    assert sp["screen"] == "shop" and sp["has_recycle_popup"]
    c2 = classify_screen_ocr([_b("商店", 0.25, 0.08), _b("商店", 0.75, 0.08), _b("准备完毕 (第4波)", 0.25, 0.92), _b("取消", 0.62, 0.88), _b("回收 (+7)", 0.62, 0.82)], is_solo=False)
    assert c2["screen"] == "coop_split" and c2["coop_cols"] == 2 and c2["has_recycle_popup"] and c2["popup_cols"] == [1]
    c3 = classify_screen_ocr([_b("商店", 0.16, 0.08), _b("商店", 0.50, 0.08), _b("商店", 0.84, 0.08)], is_solo=False)
    assert c3["screen"] == "coop_split" and c3["coop_cols"] == 3
    c4 = classify_screen_ocr([_b("准备完毕", 0.12, 0.92), _b("准备完毕", 0.37, 0.92), _b("准备完毕", 0.62, 0.92), _b("准备完毕", 0.87, 0.92)], is_solo=False)
    assert c4["screen"] == "coop_split" and c4["coop_cols"] == 4
    assert classify_screen_ocr([_b("Disconnected from game streaming session", 0.5, 0.4)], is_solo=True)["screen"] == "menu_idle"
    assert classify_screen_ocr([_b("My games & apps", 0.2, 0.2)], is_solo=True)["screen"] == "menu_idle"


def test_brotato_v5_parse_stats_panel_ocr_zh_and_en() -> None:
    from xbox_ai_player.bots.brotato_ocr import OcrBox, parse_stats_panel_ocr

    boxes = [
        OcrBox("最大生命值", 0.84, 0.20, 0.79, 0.18, 0.90, 0.22, 0.99),
        OcrBox("23", 0.95, 0.20, 0.93, 0.18, 0.97, 0.22, 0.99),
        OcrBox("远程伤害", 0.84, 0.35, 0.79, 0.33, 0.90, 0.37, 0.99),
        OcrBox("8", 0.95, 0.35, 0.93, 0.33, 0.97, 0.37, 0.99),
        OcrBox("Armor", 0.84, 0.55, 0.79, 0.53, 0.90, 0.57, 0.99),
        OcrBox("3", 0.95, 0.55, 0.93, 0.53, 0.97, 0.57, 0.99),
        OcrBox("Life Steal", 0.84, 0.30, 0.79, 0.28, 0.90, 0.32, 0.99),
        OcrBox("5%", 0.95, 0.30, 0.93, 0.28, 0.97, 0.32, 0.99),
    ]
    st = parse_stats_panel_ocr(boxes)
    assert st["max_hp"] == 23.0
    assert st["ranged_damage"] == 8.0
    assert st["armor"] == 3.0
    assert st["lifesteal"] == 5.0


@pytest.mark.asyncio
async def test_brotato_v5_chinese_narrow_back_pill_passes_pre_run_menu() -> None:
    # Reproduce XBOX-004 end_state_raw.jpg condition: back_pill dark<58 ratio = 0.44 (< 0.45 old, >= 0.36 new)
    a = np.full((360, 640, 3), (78, 72, 66), dtype=np.uint8)
    # Narrow 2-char Chinese back pill inside y=[0.02..0.105], x=[0.015..0.145] covering ~44% of box
    a[10:26, 12:82] = (34, 34, 34)
    a[58:226, 68:320] = (46, 44, 42)
    a[58:226, 326:448] = (14, 14, 16)
    a[240:344, 20:620] = (20, 20, 22)
    a[240:274, 20:58] = (225, 225, 225)
    bot = BrotatoPotentialFieldBot(
        BrotatoBotConfig(player_color="solo", auto_start_run=True, enable_ocr=False, shop_action_interval_s=0.15)
    )
    plan = await bot.decide(AgentObservation(current_frame=_encode_rgb_frame(a)))
    assert bot.telemetry.extra["menu_screen"] == "char_select"
    assert plan.actions[0].buttons == ["DPAD_RIGHT"]


def test_brotato_v5_config_allows_384x216_local_pc_resolution() -> None:
    cfg = BrotatoBotConfig(analysis_width=384, analysis_height=216, enable_ocr=True)
    assert cfg.analysis_width == 384
    assert cfg.analysis_height == 216
    assert cfg.enable_ocr is True


def test_brotato_v5_ocr_pre_run_target_helpers() -> None:
    from xbox_ai_player.bots.brotato_ocr import (
        OcrBox,
        ocr_char_is_target,
        ocr_diff_is_target,
        ocr_weapon_is_target,
    )

    assert ocr_char_is_target([OcrBox("全能者", 0.35, 0.25, 0.30, 0.22, 0.40, 0.28, 0.99)], col_x0=0.15, col_x1=0.65)
    assert not ocr_char_is_target([OcrBox("法师", 0.35, 0.25, 0.30, 0.22, 0.40, 0.28, 0.99)], col_x0=0.15, col_x1=0.65)
    assert ocr_weapon_is_target([OcrBox("冲锋枪", 0.58, 0.22, 0.54, 0.20, 0.62, 0.24, 0.99)], col_x0=0.50, col_x1=0.72)
    assert ocr_diff_is_target([OcrBox("Danger 0", 0.50, 0.30, 0.44, 0.28, 0.56, 0.32, 0.99)])


def test_default_loop_hz_and_start_request(tmp_path: Path) -> None:
    from xbox_ai_player.web.server import StartRequest

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path, default_loop_hz=25.0)
    assert manager.default_loop_hz == 25.0
    req = StartRequest()
    assert req.bot_mode == ""
    assert req.loop_hz is None
