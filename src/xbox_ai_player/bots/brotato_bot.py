"""Zero-latency local CV + 17-direction Continuous-CPA Trajectory Planner for Brotato.

Upgraded from naive Artificial Potential Fields (v2) using core tactical
mechanisms from SZMods-PotatoBot (arena.gd / field.gd), adapted for pure-vision
Xbox Remote Play on Synology J1900:

1. Isotropic virtual 1080p coordinate space (eliminates 16:9 aspect squash).
2. Connected-blob segmentation on 32x18 supercells with frame-to-frame
   velocity tracking (camera-compensated in solo mode) for moving bullets &
   closing enemies.
3. Continuous visible arena wall scanner (solo dark void edges) and top-left
   HP bar reader (with unfilled-track guard + post-hit escape window).
4. Vectorized 17/18-direction continuous-CPA trajectory evaluator:
   - Exact closest-point-of-approach (CPA) over [earliest, 0.52s].
   - Lexicographic safety veto (choose strictly clear path before scoring).
   - Wall-projected retreat & persistent tangential orbit (prevents corner traps).
   - Surrounded escape-lane lookahead & swarm risk saturation.
   - Homing chaser 3-step pursuit forecast.
   - Firing-range sweet-spot coverage (subordinate to survival).
   - 118px loot clustering with segment-crossing pickup & route scoring.
   - Co-op teammate separation & live voice/callout modifiers.
   - Zero-lag snap on urgent dodges / sharp direction reversals.
"""

from __future__ import annotations

import io
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

try:
    import cv2  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional speedup on local PC
    cv2 = None  # type: ignore[assignment]

from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.bots.base import BotTelemetry, LocalBotPolicy
from xbox_ai_player.bots.brotato_ocr import (
    BrotatoBuildBrain,
    BrotatoOcrReader,
    OcrBox,
    classify_screen_ocr,
    ocr_char_is_target,
    ocr_weapon_is_target,
    parse_stats_panel_ocr,
)
from xbox_ai_player.controller.types import ActionPlan, ActionStep

PlayerRingColor = Literal[
    "solo", "orange", "cyan", "blue", "yellow", "purple", "green", "pink", "auto"
]

VIRTUAL_H = 1080.0
_CARD_SLOTS: tuple[tuple[float, float], ...] = (
    (0.025, 0.200),
    (0.215, 0.390),
    (0.405, 0.580),
    (0.595, 0.770),
)
_SHOP_SLOTS: tuple[tuple[float, float], ...] = (
    (0.018, 0.195),
    (0.205, 0.380),
    (0.390, 0.565),
    (0.575, 0.755),
)
_BASE_DIRECTIONS: np.ndarray = np.array(
    [
        [math.cos(i * math.pi / 8.0), math.sin(i * math.pi / 8.0)]
        for i in range(16)
    ]
    + [[0.0, 0.0]],
    dtype=np.float32,
)  # shape (17, 2) in image coords (+y = DOWN)
_NEIGHBORS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


class BrotatoBotConfig(BaseModel):
    """Live-tunable parameters for BrotatoPotentialFieldBot (v3 CPA planner)."""

    analysis_width: int = Field(default=192, ge=80, le=640)
    analysis_height: int = Field(default=108, ge=45, le=360)
    grid_cols: int = Field(default=32, ge=8, le=40)
    grid_rows: int = Field(default=18, ge=6, le=24)

    # Which colored ring marks the AI potato in co-op, or "solo" for 1P camera-centered
    player_color: PlayerRingColor = Field(default="cyan")
    coop_players: int = Field(
        default=0,
        ge=0,
        le=4,
        description="Total co-op players (0=auto-detect 2-4P split columns, or explicit 2/3/4).",
    )
    coop_slot: int = Field(
        default=0,
        ge=0,
        le=4,
        description="1-based player column in co-op split-screen (0=auto-infer from player_color, or 1..4).",
    )

    # High-level steering weights (adjustable live from NAS mobile Web UI)
    danger_weight: float = Field(default=3.0, ge=0.5, le=8.0)
    enemy_weight: float = Field(default=1.6, ge=0.2, le=6.0)
    loot_weight: float = Field(default=1.4, ge=0.0, le=4.0)
    wall_weight: float = Field(default=2.2, ge=0.2, le=6.0)
    kite_swirl: float = Field(default=0.35, ge=0.0, le=1.5)
    kite_direction: int = Field(default=1)  # +1 clockwise, -1 counter-clockwise

    # Legacy radius fields kept for Web UI / API backward compatibility
    danger_radius: float = Field(default=0.40, ge=0.15, le=0.8)
    enemy_radius: float = Field(default=0.34, ge=0.15, le=0.8)
    loot_radius: float = Field(default=0.55, ge=0.15, le=0.95)
    wall_margin: float = Field(default=0.14, ge=0.05, le=0.30)

    # HUD masking margins (ignore top HP/wave bar and bottom edge)
    hud_top_ratio: float = Field(default=0.12, ge=0.0, le=0.30)
    hud_bottom_ratio: float = Field(default=0.05, ge=0.0, le=0.20)

    # Trajectory planner parameters (virtual 1080p pixels / sec)
    player_speed_px: float = Field(default=420.0, ge=180.0, le=800.0)
    enable_velocity_tracking: bool = Field(default=True)
    enable_hp_reader: bool = Field(default=True)
    teammate_spacing: float = Field(default=260.0, ge=0.0, le=600.0)

    # Smoothing & shop automation
    stick_smoothing: float = Field(default=0.65, ge=0.15, le=1.0)
    step_duration_ms: int = Field(default=100, ge=50, le=350)
    auto_shop: bool = Field(
        default=False,
        description="If True, evaluates & selects Level Up upgrades, buys Weapons/Items in Shop, and readies up.",
    )
    auto_start_run: bool = Field(
        default=False,
        description="If True, autonomously navigates Character Selection (Well-Rounded) -> Weapon Selection (SMG) -> Difficulty Selection (Danger 0).",
    )
    weapon_focus: Literal["ranged", "melee", "any"] = Field(
        default="ranged",
        description="Build synergy preference from SZMods-PotatoBot/build.gd (ranged SMG, melee, or any).",
    )
    auto_restart_on_loss: bool = Field(
        default=False,
        description="If False (recommended), stops cleanly on RUN LOST so black-box post-mortem can be captured.",
    )
    summary_action: Literal["restart", "new_run"] = Field(
        default="restart",
        description="Target button on Run Summary: 'restart' (same loadout) or 'new_run' (re-select Well-Rounded + SMG).",
    )
    shop_action_interval_s: float = Field(default=0.48, ge=0.15, le=2.0)
    enable_ocr: bool = Field(
        default=True,
        description="Use local bilingual RapidOCR + SZMods build.gd brain on menus when rapidocr_onnxruntime is installed.",
    )
    render_debug_overlay: bool = Field(default=True)
    debug_overlay_interval_s: float = Field(default=0.22, ge=0.0, le=2.0)


@dataclass
class _Blob:
    x: float  # virtual 1080p px
    y: float
    radius: float
    mass: float


@dataclass
class _TrackedBlob:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    mass: float
    age: int


class _BlobVelocityTracker:
    """Lightweight greedy nearest-neighbor tracker with camera compensation."""

    def __init__(
        self,
        *,
        match_dist_px: float = 155.0,
        max_speed_px: float = 1600.0,
        ema_alpha: float = 0.60,
        deadzone_px: float = 45.0,
    ) -> None:
        self.match_dist_px = match_dist_px
        self.max_speed_px = max_speed_px
        self.ema_alpha = ema_alpha
        self.deadzone_px = deadzone_px
        self._tracks: list[_TrackedBlob] = []

    def reset(self) -> None:
        self._tracks.clear()

    def update(
        self,
        blobs: list[_Blob],
        *,
        dt: float,
        cam_vx: float = 0.0,
        cam_vy: float = 0.0,
        enabled: bool = True,
    ) -> list[_TrackedBlob]:
        if not enabled or dt <= 0.005 or dt > 0.40 or not self._tracks:
            new_tracks = [
                _TrackedBlob(b.x, b.y, 0.0, 0.0, b.radius, b.mass, 0) for b in blobs
            ]
            self._tracks = new_tracks
            return new_tracks

        # Predict previous tracks into current screen coords
        preds = [
            (t.x + (t.vx - cam_vx) * dt, t.y + (t.vy - cam_vy) * dt)
            for t in self._tracks
        ]
        used_tracks: set[int] = set()
        used_blobs: set[int] = set()
        pairs: list[tuple[float, int, int]] = []

        max_d2 = self.match_dist_px * self.match_dist_px
        for bi, b in enumerate(blobs):
            for ti, (px, py) in enumerate(preds):
                d2 = (b.x - px) ** 2 + (b.y - py) ** 2
                if d2 <= max_d2:
                    pairs.append((d2, bi, ti))
        pairs.sort(key=lambda p: p[0])

        matched: dict[int, int] = {}
        for _, bi, ti in pairs:
            if bi in used_blobs or ti in used_tracks:
                continue
            used_blobs.add(bi)
            used_tracks.add(ti)
            matched[bi] = ti

        new_tracks: list[_TrackedBlob] = []
        for bi, b in enumerate(blobs):
            ti = matched.get(bi)
            if ti is None:
                new_tracks.append(_TrackedBlob(b.x, b.y, 0.0, 0.0, b.radius, b.mass, 0))
                continue

            prev = self._tracks[ti]
            # Screen displacement / dt + camera velocity = world velocity
            raw_vx = (b.x - prev.x) / dt + cam_vx
            raw_vy = (b.y - prev.y) / dt + cam_vy
            spd = math.hypot(raw_vx, raw_vy)
            if spd > self.max_speed_px:
                scale = self.max_speed_px / spd
                raw_vx *= scale
                raw_vy *= scale

            if prev.age == 0:
                vx, vy = raw_vx, raw_vy
            else:
                a = self.ema_alpha
                vx = a * raw_vx + (1.0 - a) * prev.vx
                vy = a * raw_vy + (1.0 - a) * prev.vy

            if math.hypot(vx, vy) < self.deadzone_px:
                vx, vy = 0.0, 0.0

            new_tracks.append(
                _TrackedBlob(b.x, b.y, vx, vy, b.radius, b.mass, prev.age + 1)
            )

        self._tracks = new_tracks
        return new_tracks


def _card_bg_mask(patch: np.ndarray) -> np.ndarray:
    """Match all 4 Brotato card interior rarities (Black, Dark-Blue, Dark-Purple, Dark-Red)."""
    r8 = patch[:, :, 0]
    g8 = patch[:, :, 1]
    b8 = patch[:, :, 2]
    mx = np.maximum(np.maximum(r8, g8), b8)
    mn = np.minimum(np.minimum(r8, g8), b8)
    return (mn < 24) & (mx < 95)


def _bright_neutral_ratio(patch: np.ndarray, thresh: int = 125) -> float:
    if patch.size == 0:
        return 0.0
    mx = patch.max(axis=2)
    mn = patch.min(axis=2)
    return float(((mn > thresh) & ((mx - mn) < 40)).mean())


def _seam_bg_chroma(
    roi: np.ndarray,
    seam_x: float,
    half_span: float = 0.095,
    gap: float = 0.015,
) -> float:
    """Measure background chroma jump across a vertical split-screen seam."""
    if roi.size == 0:
        return 0.0
    _, rw, _ = roi.shape
    lx0 = int(rw * max(0.0, seam_x - half_span))
    lx1 = max(lx0 + 1, int(rw * max(0.01, seam_x - gap)))
    rx0 = int(rw * min(0.99, seam_x + gap))
    rx1 = max(rx0 + 1, int(rw * min(1.0, seam_x + half_span)))
    left = roi[:, lx0:lx1, :].astype(np.int16)
    right = roi[:, rx0:rx1, :].astype(np.int16)
    if left.size == 0 or right.size == 0:
        return 0.0
    lmx = left.max(axis=2)
    lmn = left.min(axis=2)
    rmx = right.max(axis=2)
    rmn = right.min(axis=2)
    l_valid = (lmx >= 25) & (~((lmx > 150) & ((lmx - lmn) > 125)))
    r_valid = (rmx >= 25) & (~((rmx > 150) & ((rmx - rmn) > 125)))
    if int(l_valid.sum()) < 8 or int(r_valid.sum()) < 8:
        return 0.0
    l_rb = float((left[:, :, 0][l_valid] - left[:, :, 2][l_valid]).mean())
    r_rb = float((right[:, :, 0][r_valid] - right[:, :, 2][r_valid]).mean())
    l_rg = float((left[:, :, 0][l_valid] - left[:, :, 1][l_valid]).mean())
    r_rg = float((right[:, :, 0][r_valid] - right[:, :, 1][r_valid]).mean())
    l_gb = float((left[:, :, 1][l_valid] - left[:, :, 2][l_valid]).mean())
    r_gb = float((right[:, :, 1][r_valid] - right[:, :, 2][r_valid]).mean())
    return max(abs(r_rb - l_rb), abs(r_rg - l_rg), abs(r_gb - l_gb))


def _player_ui_highlight_mask(patch_i16: np.ndarray, color: PlayerRingColor) -> np.ndarray:
    """Match a player's colored UI focus highlight / button / border in co-op menus."""
    r = patch_i16[:, :, 0]
    g = patch_i16[:, :, 1]
    b = patch_i16[:, :, 2]
    if color == "cyan":
        return (g > 130) & (b > 120) & (r < 130) & ((g - r) >= 35) & ((b - r) >= 25)
    if color == "blue":
        return (b > 145) & (r < 115) & ((b - r) >= 45)
    if color == "yellow":
        return (r > 175) & (g > 160) & (b < 115) & ((r - b) >= 65)
    if color == "purple":
        return (r > 120) & (b > 145) & (g < 125) & ((b - g) >= 35)
    if color == "pink":
        return (r > 165) & (b > 115) & (g < 135) & ((r - g) >= 40)
    if color == "green":
        return (g > 145) & (r < 125) & (b < 130) & ((g - r) >= 40) & ((g - b) >= 35)
    return (r > 150) & ((r - b) >= 42) & (g >= 75) & (g <= 215)


def _resolve_coop_column(
    rgb: np.ndarray,
    cfg: BrotatoBotConfig,
    arena_metrics: dict[str, float],
) -> tuple[int, int]:
    """Return (n_cols, 0-based col_idx) for the bot's co-op split-screen shop/upgrade column."""
    if cfg.coop_players in (2, 3, 4):
        n_cols = cfg.coop_players
    else:
        det = int(round(arena_metrics.get("coop_split_cols", 0.0)))
        n_cols = det if det in (2, 3, 4) else 2
    if cfg.coop_slot in (1, 2, 3, 4):
        return (n_cols, min(cfg.coop_slot - 1, n_cols - 1))
    if cfg.player_color == "cyan":
        return (n_cols, 0)
    if cfg.player_color in ("orange", "auto"):
        return (n_cols, min(1, n_cols - 1))

    h, w, _ = rgb.shape
    y0, y1 = int(h * 0.04), max(int(h * 0.04) + 1, int(h * 0.92))
    best_c = 2 if n_cols >= 3 else 1
    best_score = -1e9
    for c in range(n_cols):
        x0 = int(w * ((c + 0.08) / n_cols))
        x1 = max(x0 + 1, int(w * ((c + 0.92) / n_cols)))
        patch = rgb[y0:y1, x0:x1, :].astype(np.int16)
        mx = patch.max(axis=2)
        mn = patch.min(axis=2)
        valid = (mx >= 25) & (~((mx > 150) & ((mx - mn) > 125)))
        if int(valid.sum()) < 10:
            continue
        rv = patch[:, :, 0][valid]
        gv = patch[:, :, 1][valid]
        bv = patch[:, :, 2][valid]
        if cfg.player_color == "yellow":
            sc = float(((rv - bv) + (gv - bv) - 0.5 * np.abs(rv - gv)).mean())
        elif cfg.player_color == "green":
            sc = float(((gv - rv) + (gv - bv)).mean())
        elif cfg.player_color == "purple":
            sc = float(((bv - gv) + 0.7 * (rv - gv)).mean())
        elif cfg.player_color == "pink":
            sc = float(((rv - gv) + 0.7 * (bv - gv)).mean())
        elif cfg.player_color == "blue":
            sc = float(((bv - rv) + 0.5 * (bv - gv)).mean())
        else:
            sc = float(((rv - bv) + 0.5 * (rv - gv)).mean())
        if sc > best_score:
            best_score = sc
            best_c = c
    if best_score <= 3.0:
        best_c = 2 if n_cols >= 3 else 1
    return (n_cols, best_c)


def _analyze_arena_metrics(
    rgb: np.ndarray,
    *,
    top_px: int,
    bottom_px: int,
    check_coop_split: bool = True,
) -> dict[str, float]:
    h, w, _ = rgb.shape
    roi = rgb[top_px:bottom_px:4, ::4, :]
    r8 = roi[:, :, 0]
    g8 = roi[:, :, 1]
    b8 = roi[:, :, 2]

    max_c = np.maximum(np.maximum(r8, g8), b8)
    min_c = np.minimum(np.minimum(r8, g8), b8)
    chroma = max_c - min_c  # uint8 safe because max_c >= min_c

    floor_ratio = float(((max_c >= 18) & (max_c <= 135) & (chroma <= 45)).mean())
    bright_ratio = float((min_c >= 170).mean())

    # Central 70% x 67% box avoids false shop detection on solo dark arena edges
    cy0, cy1 = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.85))
    cx0, cx1 = int(w * 0.15), max(int(w * 0.15) + 1, int(w * 0.85))
    dark_card_ratio = float(_card_bg_mask(rgb[cy0:cy1:4, cx0:cx1:4, :]).mean())

    # Persistent right-side Stats column (present on EVERY Brotato Shop/Upgrade/Crate screen, even with 0 cards!)
    hp_probe = rgb[
        int(h * 0.015) : max(int(h * 0.015) + 1, int(h * 0.065)),
        int(w * 0.015) : max(int(w * 0.015) + 1, int(w * 0.175)),
    ]
    hpr = hp_probe[:, :, 0].astype(np.int16)
    hpg = hp_probe[:, :, 1].astype(np.int16)
    hpb = hp_probe[:, :, 2].astype(np.int16)
    no_hp_red = int(((hpr > 130) & ((hpr - hpg) >= 45) & ((hpr - hpb) >= 45)).sum()) < 3

    sp_top = rgb[
        int(h * 0.12) : max(int(h * 0.12) + 1, int(h * 0.41)) : 2,
        int(w * 0.79) : max(int(w * 0.79) + 1, int(w * 0.97)) : 2,
        :,
    ]
    sp_bot = rgb[
        int(h * 0.41) : max(int(h * 0.41) + 1, int(h * 0.70)) : 2,
        int(w * 0.79) : max(int(w * 0.79) + 1, int(w * 0.97)) : 2,
        :,
    ]
    top_mx = sp_top.max(axis=2)
    bot_mx = sp_bot.max(axis=2)
    sp_dark_50 = float(((top_mx < 50).mean() + (bot_mx < 50).mean()) * 0.5)
    sp_top_txt = float((top_mx > 105).mean())
    sp_bot_txt = float((bot_mx > 105).mean())
    right_stats_panel = (
        1.0 if (sp_dark_50 >= 0.38 and sp_top_txt >= 0.04 and sp_bot_txt >= 0.04) else 0.0
    )

    # RUN LOST / RUN WON centered white "Ok" button + bright header + quiet dimmed margins
    run_end_modal = 0.0
    run_end_won = 0.0
    if right_stats_panel < 0.5:
        ok_btn = rgb[
            int(h * 0.605) : max(int(h * 0.605) + 1, int(h * 0.660)),
            int(w * 0.35) : max(int(w * 0.35) + 1, int(w * 0.65)),
        ]
        end_title = rgb[
            int(h * 0.14) : max(int(h * 0.14) + 1, int(h * 0.23)),
            int(w * 0.36) : max(int(w * 0.36) + 1, int(w * 0.64)),
        ]
        left_m = rgb[
            int(h * 0.35) : max(int(h * 0.35) + 1, int(h * 0.65)),
            int(w * 0.05) : max(int(w * 0.05) + 1, int(w * 0.22)),
        ]
        right_m = rgb[
            int(h * 0.35) : max(int(h * 0.35) + 1, int(h * 0.65)),
            int(w * 0.78) : max(int(w * 0.78) + 1, int(w * 0.95)),
        ]
        if (
            _bright_neutral_ratio(ok_btn, thresh=165) >= 0.55
            and _bright_neutral_ratio(end_title, thresh=165) >= 0.08
            and float((left_m.max(axis=2) > 120).mean()) < 0.08
            and float((right_m.max(axis=2) > 120).mean()) < 0.08
        ):
            run_end_modal = 1.0
            hp_box = rgb[
                int(h * 0.015) : max(int(h * 0.015) + 1, int(h * 0.065)),
                int(w * 0.015) : max(int(w * 0.015) + 1, int(w * 0.175)),
            ]
            hr = hp_box[:, :, 0].astype(np.int16)
            hg = hp_box[:, :, 1].astype(np.int16)
            hb = hp_box[:, :, 2].astype(np.int16)
            hp_red = (hr > 140) & ((hr - hg) >= 50) & ((hr - hb) >= 50)
            run_end_won = 1.0 if int(hp_red.sum()) >= 3 else 0.0

    # Xbox Console Dashboard (sweeping dark-green ribbon across upper-middle y=[0.08..0.55]):
    # Checked before pre_run_menu because dark green also satisfies _card_bg_mask.
    xbox_dashboard = 0.0
    if right_stats_panel < 0.5 and run_end_modal < 0.5:
        dash_band = rgb[
            int(h * 0.08) : max(int(h * 0.08) + 1, int(h * 0.55)),
            :,
            :,
        ]
        dr = dash_band[:, :, 0].astype(np.int16)
        dg = dash_band[:, :, 1].astype(np.int16)
        db = dash_band[:, :, 2].astype(np.int16)
        if float(((dg > 30) & ((dg - dr) >= 10) & ((dg - db) >= 10)).mean()) >= 0.14:
            xbox_dashboard = 1.0

    # Pre-run selection menus (Character / Weapon / Difficulty): grey Back pill top-left,
    # no HP bar, exposed far-right floor (unlike Shop/Disconnect), dark upper card, textured strip.
    pre_run_menu = 0.0
    if right_stats_panel < 0.5 and run_end_modal < 0.5 and xbox_dashboard < 0.5:
        back_pill = rgb[
            int(h * 0.02) : max(int(h * 0.02) + 1, int(h * 0.105)),
            int(w * 0.015) : max(int(w * 0.015) + 1, int(w * 0.145)),
        ]
        has_back_pill = no_hp_red and (
            float((back_pill.max(axis=2) < 58).mean()) >= 0.36
            or float(_card_bg_mask(back_pill).mean()) >= 0.35
            or _bright_neutral_ratio(back_pill, thresh=140) >= 0.35
        )
        far_right = rgb[
            int(h * 0.16) : max(int(h * 0.16) + 1, int(h * 0.63)),
            int(w * 0.91) : max(int(w * 0.91) + 1, int(w * 0.98)),
        ]
        no_far_right_dark = float((far_right.max(axis=2) < 50).mean()) < 0.30
        upper_r_card = rgb[
            int(h * 0.16) : max(int(h * 0.16) + 1, int(h * 0.63)),
            int(w * 0.51) : max(int(w * 0.51) + 1, int(w * 0.90)),
        ]
        has_upper_card = (
            float((upper_r_card.max(axis=2) < 45).mean()) >= 0.25
            or float(_card_bg_mask(upper_r_card).mean()) >= 0.28
        )
        sel_mid = rgb[
            int(h * 0.66) : max(int(h * 0.66) + 1, int(h * 0.79)),
            int(w * 0.30) : max(int(w * 0.30) + 1, int(w * 0.70)),
        ]
        sel_gray = sel_mid.mean(axis=2)
        sel_edge = float(np.abs(np.diff(sel_gray, axis=1)).mean() + np.abs(np.diff(sel_gray, axis=0)).mean())
        has_sel_strip = (
            sel_edge >= 15.0
            or float((sel_mid.max(axis=2) < 40).mean()) >= 0.12
            or _bright_neutral_ratio(sel_mid, thresh=165) >= 0.02
        )
        if has_back_pill and no_far_right_dark and has_upper_card and has_sel_strip:
            pre_run_menu = 1.0

    # Xbox OS "你需要手柄才能玩此游戏" controller-confirm modal (may overlap right_stats_panel with avatar!):
    # flat solid dark-charcoal center (std < 10, max < 55) + green-bordered confirm button at bottom-left.
    xbox_confirm = 0.0
    if run_end_modal < 0.5 and pre_run_menu < 0.5:
        mid_flat = rgb[
            int(h * 0.36) : max(int(h * 0.36) + 1, int(h * 0.64)),
            int(w * 0.12) : max(int(w * 0.12) + 1, int(w * 0.50)),
        ]
        btn_box = rgb[
            int(h * 0.70) : max(int(h * 0.70) + 1, int(h * 0.85)),
            int(w * 0.03) : max(int(w * 0.03) + 1, int(w * 0.23)),
        ]
        br = btn_box[:, :, 0].astype(np.int16)
        bg = btn_box[:, :, 1].astype(np.int16)
        bb = btn_box[:, :, 2].astype(np.int16)
        xbox_green_ratio = float(((bg > 85) & ((bg - br) >= 20) & ((bg - bb) >= 22)).mean())
        if (
            float((mid_flat.max(axis=2) < 55).mean()) >= 0.90
            and float(mid_flat.std()) < 10.0
            and xbox_green_ratio >= 0.04
        ):
            xbox_confirm = 1.0

    # Brotato Run Summary screen (after RUN LOST Ok): Stats panel sits on the FAR LEFT [0.04..0.25],
    # bottom 3 buttons ("Restart | New Run | Main Menu") sit at y=[0.90..0.97], NO right_stats_panel.
    run_summary_panel = 0.0
    if (
        right_stats_panel < 0.5
        and run_end_modal < 0.5
        and pre_run_menu < 0.5
        and xbox_confirm < 0.5
        and xbox_dashboard < 0.5
    ):
        left_sp = rgb[
            int(h * 0.14) : max(int(h * 0.14) + 1, int(h * 0.84)),
            int(w * 0.04) : max(int(w * 0.04) + 1, int(w * 0.25)),
        ]
        lm = max(1, left_sp.shape[0] // 2)
        bot_btns = rgb[
            int(h * 0.90) : max(int(h * 0.90) + 1, int(h * 0.97)),
            int(w * 0.17) : max(int(w * 0.17) + 1, int(w * 0.82)),
        ]
        if (
            float(_card_bg_mask(left_sp).mean()) >= 0.45
            and float((left_sp[:lm].max(axis=2) > 105).mean()) >= 0.04
            and float((left_sp[lm:].max(axis=2) > 105).mean()) >= 0.04
            and (
                float(_card_bg_mask(bot_btns).mean()) >= 0.35
                or _bright_neutral_ratio(bot_btns) >= 0.15
            )
        ):
            run_summary_panel = 1.0

    delta_rb = 0.0
    delta_rg = 0.0
    coop_split_cols = 0.0
    coop_hdr_split = 0.0
    if check_coop_split:
        # Co-op split-screen Shop / Upgrade overlay: detect 2P, 3P, or 4P tinted vertical columns
        _, rw, _ = roi.shape
        lx0, lx1 = int(rw * 0.35), max(int(rw * 0.35) + 1, int(rw * 0.49))
        rx0, rx1 = int(rw * 0.51), max(int(rw * 0.51) + 1, int(rw * 0.65))
        left = roi[:, lx0:lx1, :].astype(np.int16)
        right = roi[:, rx0:rx1, :].astype(np.int16)
        l_valid = left.max(axis=2) >= 25
        r_valid = right.max(axis=2) >= 25
        if bool(l_valid.any()) and bool(r_valid.any()):
            l_rb = float((left[:, :, 0][l_valid] - left[:, :, 2][l_valid]).mean())
            r_rb = float((right[:, :, 0][r_valid] - right[:, :, 2][r_valid]).mean())
            l_rg = float((left[:, :, 0][l_valid] - left[:, :, 1][l_valid]).mean())
            r_rg = float((right[:, :, 0][r_valid] - right[:, :, 1][r_valid]).mean())
            delta_rb = r_rb - l_rb
            delta_rg = r_rg - l_rg
        bg_y0 = int(h * 0.04)
        bg_roi = rgb[bg_y0 : max(bg_y0 + 1, bottom_px), :, :]
        s25 = _seam_bg_chroma(bg_roi, 0.25)
        s33 = _seam_bg_chroma(bg_roi, 1.0 / 3.0)
        s50 = _seam_bg_chroma(bg_roi, 0.50)
        s67 = _seam_bg_chroma(bg_roi, 2.0 / 3.0)
        s75 = _seam_bg_chroma(bg_roi, 0.75)
        if s25 >= 9.5 and s50 >= 9.5 and s75 >= 9.5:
            coop_split_cols = 4.0
        elif s33 >= 9.5 and s67 >= 9.5 and s50 < 0.65 * min(s33, s67):
            coop_split_cols = 3.0
        elif (delta_rb >= 10.0 and delta_rg >= 6.0) or (
            s50 >= 10.5 and s25 < 0.55 * s50 and s75 < 0.55 * s50
        ):
            coop_split_cols = 2.0
        hdr_y0 = int(h * 0.03)
        hdr_y1 = max(hdr_y0 + 1, int(h * 0.16))
        hdr_roi = rgb[hdr_y0:hdr_y1, :, :]
        coop_hdr_split = max(
            _seam_bg_chroma(hdr_roi, 0.50),
            min(_seam_bg_chroma(hdr_roi, 1.0 / 3.0), _seam_bg_chroma(hdr_roi, 2.0 / 3.0)),
        )

    return {
        "floor_ratio": floor_ratio,
        "bright_ratio": bright_ratio,
        "dark_card_ratio": dark_card_ratio,
        "right_stats_panel": right_stats_panel,
        "run_end_modal": run_end_modal,
        "run_end_won": run_end_won,
        "pre_run_menu": pre_run_menu,
        "xbox_confirm": xbox_confirm,
        "xbox_dashboard": xbox_dashboard,
        "run_summary_panel": run_summary_panel,
        "delta_rb": delta_rb,
        "delta_rg": delta_rg,
        "coop_split_cols": coop_split_cols,
        "coop_hdr_split": coop_hdr_split,
        "no_hp_red": 1.0 if no_hp_red else 0.0,
    }


def _is_combat_arena(
    rgb: np.ndarray,
    *,
    top_px: int,
    bottom_px: int,
    metrics: dict[str, float] | None = None,
) -> bool:
    m = metrics if metrics is not None else _analyze_arena_metrics(rgb, top_px=top_px, bottom_px=bottom_px)
    if m.get("right_stats_panel", 0.0) >= 0.5:
        return False
    if m.get("run_end_modal", 0.0) >= 0.5:
        return False
    if m.get("pre_run_menu", 0.0) >= 0.5:
        return False
    if m.get("xbox_confirm", 0.0) >= 0.5:
        return False
    if m.get("xbox_dashboard", 0.0) >= 0.5:
        return False
    if m.get("run_summary_panel", 0.0) >= 0.5:
        return False
    if m.get("coop_split_cols", 0.0) >= 2.0 or (m["delta_rb"] >= 10.0 and m["delta_rg"] >= 6.0):
        return False
    if m["dark_card_ratio"] >= 0.15:
        return False
    if m["bright_ratio"] >= 0.35 or m["floor_ratio"] < 0.25:
        return False
    return True


def _detect_player_ring(
    rgb: np.ndarray,
    color: PlayerRingColor,
    *,
    top_px: int,
    bottom_px: int,
    gate_center: tuple[float, float] | None = None,
    gate_radius: float = 0.24,
    require_player_cue: bool = False,
    exclude_zones: list[tuple[float, float]] | None = None,
) -> tuple[float, float] | None:
    """Locate a player's colored co-op foot ring with 4-corner HUD masking and clustering."""
    if color == "solo":
        return (0.50, 0.50)

    h, w, _ = rgb.shape
    roi = rgb[top_px:bottom_px, :, :]
    rh = roi.shape[0]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)

    if color in ("orange", "auto"):
        mask = (
            (r > 135)
            & (g >= 68)
            & (g <= 158)
            & (b < 100)
            & ((r - b) >= 48)
            & ((r - g) >= 22)
            & ((r - g) <= 115)
        )
    elif color == "cyan":
        mask = (g > 130) & (b > 115) & (r < 120) & ((g - r) >= 38) & ((b - r) >= 28)
    elif color == "blue":
        mask = (b > 165) & (r < 95) & (g < 155) & ((b - r) > 75)
    elif color == "yellow":
        mask = (r > 195) & (g > 180) & (b < 95) & ((r - b) > 100)
    elif color == "purple":
        mask = (r > 135) & (b > 180) & (g < 95) & ((b - g) > 80)
    elif color == "green":
        mask = (g > 185) & (r < 105) & (b < 115) & ((g - r) > 80)
    elif color == "pink":
        mask = (r > 175) & (b > 120) & (g < 130) & ((r - g) >= 50) & ((b - g) >= 20)
    else:
        mask = (r > 135) & (g >= 55) & (g <= 158) & (b < 100) & ((r - b) >= 48) & ((r - g) >= 22)

    # Mask all 4 player corner HUD boxes (material icons/HP bars) & top WAVE banner
    yy = (np.arange(rh, dtype=np.float32)[:, None] + top_px) / max(1, h)
    xx = np.arange(w, dtype=np.float32)[None, :] / max(1, w)
    corner_hud = ((xx < 0.23) | (xx > 0.77)) & ((yy < 0.24) | (yy > 0.78))
    top_banner = (xx > 0.34) & (xx < 0.66) & (yy < 0.17)
    mask &= ~(corner_hud | top_banner)

    if exclude_zones:
        for zx, zy in exclude_zones:
            mask &= ((xx - zx) ** 2 + (yy - zy) ** 2) > (0.06**2)

    total_count = int(mask.sum())
    if total_count < 4 or total_count > int(mask.size * 0.12):
        return None

    # Fast 4x4 block connected-component clustering
    bs = 4
    bh = rh // bs
    bw = w // bs
    if bh < 1 or bw < 1:
        ys, xs = np.where(mask)
        return (
            float(np.median(xs)) / max(1, w),
            float(np.median(ys) + top_px) / max(1, h),
        )
    blk = mask[: bh * bs, : bw * bs].reshape(bh, bs, bw, bs).sum(axis=(1, 3))
    by_nz, bx_nz = np.where(blk > 0)
    if len(by_nz) == 0:
        return None
    active = {(int(by), int(bx)): int(blk[by, bx]) for by, bx in zip(by_nz, bx_nz)}
    visited: set[tuple[int, int]] = set()
    cands: list[tuple[float, float, int]] = []
    half_bs = bs * 0.5
    inv_w = 1.0 / max(1, w)
    inv_h = 1.0 / max(1, h)
    for start in active:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        cnt = 0
        sum_x = 0.0
        sum_y = 0.0
        while stack:
            by, bx = stack.pop()
            c = active[(by, bx)]
            cnt += c
            sum_x += c * (bx * bs + half_bs)
            sum_y += c * (by * bs + half_bs)
            for dy, dx in _NEIGHBORS_8:
                nb = (by + dy, bx + dx)
                if nb in active and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if cnt < 4 or cnt > 320:
            continue
        cx = (sum_x / cnt) * inv_w
        cy = (sum_y / cnt + top_px) * inv_h
        cands.append((cx, cy, cnt))

    if not cands:
        return None

    pool = cands
    if gate_center is not None:
        gx_c, gy_c = gate_center
        near = [c for c in cands if math.hypot(c[0] - gx_c, c[1] - gy_c) <= gate_radius]
        if near:
            pool = near
        elif require_player_cue:
            # Allow global re-acquisition only for cue-verified teammates
            pool = cands

    best_pos: tuple[float, float] | None = None
    best_score = -1e9
    for cx, cy, cnt in pool:
        wx0 = max(0, int(w * (cx - 0.035)))
        wx1 = min(w, max(wx0 + 1, int(w * (cx + 0.035))))
        wy0 = max(0, int(h * (cy - 0.06)))
        wy1 = min(h, max(wy0 + 1, int(h * (cy + 0.02))))
        wp = rgb[wy0:wy1, wx0:wx1]
        has_white = False
        if wp.size > 0:
            wmx = wp.max(axis=2)
            wmn = wp.min(axis=2)
            has_white = int(((wmn >= 160) & ((wmx - wmn) <= 45)).sum()) >= 2

        hx0 = max(0, int(w * (cx - 0.04)))
        hx1 = min(w, max(hx0 + 1, int(w * (cx + 0.04))))
        hy0 = max(0, int(h * (cy - 0.12)))
        hy1 = min(h, max(hy0 + 1, int(h * (cy - 0.02))))
        hp = rgb[hy0:hy1, hx0:hx1].astype(np.int16)
        has_hp = False
        if hp.size > 0:
            hr, hg, hb = hp[:, :, 0], hp[:, :, 1], hp[:, :, 2]
            has_hp = int(((hr > 160) & ((hr - hg) >= 60) & ((hr - hb) >= 60)).sum()) >= 2

        if require_player_cue and not (has_white or has_hp):
            continue

        dist_pen = (
            math.hypot(cx - gate_center[0], cy - gate_center[1]) * 120.0
            if gate_center is not None
            else math.hypot(cx - 0.50, cy - 0.52) * 18.0
        )
        score = min(cnt, 80) * 0.5 + (20.0 if has_white else 0.0) + (15.0 if has_hp else 0.0) - dist_pen
        if score > best_score:
            best_score = score
            best_pos = (cx, cy)

    return best_pos


def _find_white_blobs_block(
    sub_mask: np.ndarray,
    y_off: int,
    x_off: int,
    h: int,
    w: int,
    top_px: int,
    bs: int = 3,
) -> list[tuple[float, float, int]]:
    """Fast 3x3 block-reduced connected components over a white binary mask."""
    sh, sw = sub_mask.shape
    if sh <= 0 or sw <= 0:
        return []

    pad_y = (-sh) % bs
    pad_x = (-sw) % bs
    if pad_y or pad_x:
        padded = np.pad(sub_mask, ((0, pad_y), (0, pad_x)), mode="constant", constant_values=False)
    else:
        padded = sub_mask

    gy = padded.shape[0] // bs
    gx = padded.shape[1] // bs
    sum_dtype = np.uint8 if (bs * bs) <= 255 else np.uint16
    counts = padded.reshape(gy, bs, gx, bs).sum(axis=3, dtype=sum_dtype).sum(axis=1, dtype=sum_dtype)
    act_ys, act_xs = np.where(counts >= 1)
    if act_ys.size == 0:
        return []

    active: dict[tuple[int, int], int] = {
        (int(y), int(x)): int(counts[y, x]) for y, x in zip(act_ys.tolist(), act_xs.tolist())
    }
    visited: set[tuple[int, int]] = set()
    cands: list[tuple[float, float, int]] = []
    inv_w = 1.0 / max(1, w)
    inv_h = 1.0 / max(1, h)
    half_bs = bs * 0.5

    for start in active:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        cnt = 0
        sum_x = 0.0
        sum_y = 0.0
        min_bx = max_bx = start[1]
        min_by = max_by = start[0]
        while stack:
            by, bx = stack.pop()
            c = active[(by, bx)]
            cnt += c
            sum_x += c * (x_off + bx * bs + half_bs)
            sum_y += c * (y_off + by * bs + half_bs)
            if bx < min_bx:
                min_bx = bx
            if bx > max_bx:
                max_bx = bx
            if by < min_by:
                min_by = by
            if by > max_by:
                max_by = by
            for dy, dx in _NEIGHBORS_8:
                nb = (by + dy, bx + dx)
                if nb in active and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)

        if cnt < 4 or cnt > 240:
            continue
        bw = (max_bx - min_bx + 1) * bs
        bh = (max_by - min_by + 1) * bs
        aspect = bw / max(1, bh)
        fill = cnt / max(1.0, bw * bh)
        min_fill = 0.14 if cnt <= 16 else 0.22
        if aspect < 0.28 or aspect > 2.4 or fill < min_fill:
            continue
        nx_c = (sum_x / cnt) * inv_w
        ny_c = (sum_y / cnt + top_px) * inv_h
        if ny_c < 0.21 and 0.22 < nx_c < 0.72:
            continue
        cands.append((nx_c, ny_c, cnt))

    return cands


def _detect_solo_potato(
    rgb: np.ndarray,
    *,
    top_px: int,
    bottom_px: int,
    gate_center: tuple[float, float] | None = None,
    gate_radius: float = 0.24,
    allow_top_band: bool = True,
) -> tuple[float, float] | None:
    """Locate the Solo white/cream potato sprite inside the arena (camera-clamped!).

    Uses 3x3 NumPy block reduction + gated ROI fast-path so heavy white hit
    flashes and banners never cause latency spikes.
    """
    h, w, _ = rgb.shape
    roi = rgb[top_px:bottom_px, :, :]
    rh = roi.shape[0]
    hud_x = max(1, int(w * 0.14))
    hud_y_rel = max(0, min(rh, int(h * 0.24) - top_px))
    if allow_top_band:
        ban_x0 = int(w * 0.22)
        ban_x1 = int(w * 0.72)
        ban_y_rel = max(0, min(rh, int(h * 0.21) - top_px))
    else:
        # When no top arena wall is visible, mask wider/lower WAVE N + countdown timer band
        ban_x0 = int(w * 0.24)
        ban_x1 = int(w * 0.76)
        ban_y_rel = max(0, min(rh, int(h * 0.29) - top_px))

    def _mask_slice(sub_rgb: np.ndarray, y0: int, x0: int) -> np.ndarray:
        r8 = sub_rgb[:, :, 0]
        g8 = sub_rgb[:, :, 1]
        b8 = sub_rgb[:, :, 2]
        mx8 = np.maximum(np.maximum(r8, g8), b8)
        mn8 = np.minimum(np.minimum(r8, g8), b8)
        m = (r8 > 155) & (g8 > 150) & (b8 > 145) & ((mx8 - mn8) < 38)
        sh, sw = m.shape
        # Exclude top-left currency/bag HUD box if overlapping
        if x0 < hud_x and y0 < hud_y_rel:
            m[: min(sh, hud_y_rel - y0), : min(sw, hud_x - x0)] = False
        # Exclude top-center "WAVE N" banner strip if overlapping
        if y0 < ban_y_rel and x0 < ban_x1 and (x0 + sw) > ban_x0:
            bx0 = max(0, ban_x0 - x0)
            bx1 = min(sw, ban_x1 - x0)
            if bx1 > bx0:
                m[: min(sh, ban_y_rel - y0), bx0:bx1] = False
        return m

    if gate_center is not None:
        gx, gy = gate_center
        gx_px = int(gx * w)
        gy_px = int(gy * h) - top_px
        rx = int(w * gate_radius) + 3
        ry = int(h * gate_radius) + 3
        sx0 = max(0, gx_px - rx)
        sx1 = min(w, gx_px + rx)
        sy0 = max(0, gy_px - ry)
        sy1 = min(rh, gy_px + ry)
        sub_mask = _mask_slice(roi[sy0:sy1, sx0:sx1, :], sy0, sx0)
        cands = _find_white_blobs_block(sub_mask, sy0, sx0, h, w, top_px, bs=3)
        if not cands:
            return None
        near = [
            (math.hypot(cx - gx, cy - gy), cx, cy, area)
            for cx, cy, area in cands
            if math.hypot(cx - gx, cy - gy) <= gate_radius
        ]
        if near:
            near.sort(key=lambda t: t[0] - min(0.03, t[3] * 0.001))
            return (near[0][1], near[0][2])
        return None

    mask = _mask_slice(roi, 0, 0)
    cands = _find_white_blobs_block(mask, 0, 0, h, w, top_px, bs=3)
    if not cands:
        return None

    # Unlocked initial acquisition: prefer medium compact blob near center/lower-arena
    cands.sort(
        key=lambda t: (
            -min(t[2], 32)
            + math.hypot(t[0] - 0.50, t[1] - 0.52) * 18.0
        )
    )
    return (cands[0][0], cands[0][1])


def _detect_arena_bounds(
    rgb: np.ndarray,
    *,
    is_solo: bool,
    top_px: int,
    bottom_px: int,
    virtual_w: float,
    is_void: np.ndarray | None = None,
) -> tuple[float, float, float, float, tuple[bool, bool, bool, bool]]:
    """Return (min_x, max_x, min_y, max_y, (vis_l, vis_r, vis_t, vis_b)) in virtual px."""
    h, w, _ = rgb.shape
    if not is_solo:
        min_y = (top_px / max(1, h)) * VIRTUAL_H
        max_y = (bottom_px / max(1, h)) * VIRTUAL_H
        return (0.0, virtual_w, min_y, max_y, (True, True, True, True))

    if is_void is None:
        roi = rgb[top_px:bottom_px, :, :]
        mx = roi.max(axis=2)
        void_roi = (mx < 22) | ((roi[:, :, 1] < 18) & (mx < 58))
    elif is_void.shape[0] == h:
        void_roi = is_void[top_px:bottom_px, :]
    else:
        void_roi = is_void

    rh, rw = void_roi.shape
    col_void = void_roi.mean(axis=0)
    row_void = void_roi.mean(axis=1)

    max_scan_x = max(2, int(rw * 0.42))
    max_scan_y = max(2, int(rh * 0.42))
    thresh = 0.50

    left_edge = 0
    while left_edge < max_scan_x and col_void[left_edge] > thresh:
        left_edge += 1
    right_edge = 0
    while right_edge < max_scan_x and col_void[rw - 1 - right_edge] > thresh:
        right_edge += 1
    top_edge = 0
    while top_edge < max_scan_y and row_void[top_edge] > thresh:
        top_edge += 1
    bottom_edge = 0
    while bottom_edge < max_scan_y and row_void[rh - 1 - bottom_edge] > thresh:
        bottom_edge += 1

    vis_l = left_edge >= 1
    vis_r = right_edge >= 1
    vis_t = top_edge >= 1
    vis_b = bottom_edge >= 1

    px_to_vx = virtual_w / max(1, w)
    px_to_vy = VIRTUAL_H / max(1, h)
    min_x = left_edge * px_to_vx if vis_l else -650.0
    max_x = (rw - right_edge) * px_to_vx if vis_r else virtual_w + 650.0
    min_y = (top_px + top_edge) * px_to_vy if vis_t else -650.0
    max_y = (top_px + rh - bottom_edge) * px_to_vy if vis_b else VIRTUAL_H + 650.0
    return (min_x, max_x, min_y, max_y, (vis_l, vis_r, vis_t, vis_b))


def _estimate_health_ratio(rgb: np.ndarray, corner: str = "tl") -> float | None:
    """Estimate HP ratio from a corner red bar, supporting dark/grey tracks and white digits."""
    h, w, _ = rgb.shape
    if corner == "tr":
        y0, y1 = int(h * 0.02), max(int(h * 0.02) + 2, int(h * 0.085))
        x0, x1 = int(w * 0.72), max(int(w * 0.72) + 12, int(w * 0.98))
    elif corner == "bl":
        y0, y1 = int(h * 0.84), max(int(h * 0.84) + 2, int(h * 0.92))
        x0, x1 = int(w * 0.02), max(int(w * 0.02) + 12, int(w * 0.28))
    elif corner == "br":
        y0, y1 = int(h * 0.84), max(int(h * 0.84) + 2, int(h * 0.92))
        x0, x1 = int(w * 0.72), max(int(w * 0.72) + 12, int(w * 0.98))
    else:
        y0, y1 = int(h * 0.02), max(int(h * 0.02) + 2, int(h * 0.085))
        x0, x1 = int(w * 0.02), max(int(w * 0.02) + 12, int(w * 0.28))
    strip = rgb[y0:y1, x0:x1, :]
    r = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    b = strip[:, :, 2].astype(np.int16)

    is_red = (r > 155) & ((r - g) > 65) & ((r - b) > 65)
    row_counts = is_red.sum(axis=1)
    best_row = int(np.argmax(row_counts))
    filled = int(row_counts[best_row])
    if filled < max(3, int(w * 0.02)):
        return None

    red_xs = np.where(is_red[best_row])[0]
    first_r = int(red_xs[0])
    last_r = int(red_xs[-1])
    span = last_r - first_r + 1
    if span < 3 or (filled / span) < 0.75:
        return None

    # Scan unfilled HP bar track right after red segment, capped to max HUD bar span
    after = strip[best_row, last_r + 1 :, :]
    if after.shape[0] < 3:
        return 1.0
    max_bar_span = max(14, int(w * 0.175))
    max_after = max(0, first_r + max_bar_span - (last_r + 1))
    if max_after <= 0:
        return 1.0
    after = after[: min(after.shape[0], max_after), :]
    amx = after.max(axis=1)
    amn = after.min(axis=1)
    is_track = (amx < 82) & ((amx - amn) < 28)
    is_white_digit = (amn > 115) & ((amx - amn) < 30)

    start_dark = 0
    while start_dark < min(3, len(is_track)) and not bool(is_track[start_dark]):
        start_dark += 1
    if start_dark >= len(is_track):
        return 1.0

    empty = 0
    saw_grey = False
    n_after = len(is_track)
    for i in range(start_dark, n_after):
        val_mx = int(amx[i])
        if bool(is_track[i]):
            if saw_grey and val_mx < 18:
                break
            if val_mx >= 40:
                saw_grey = True
            empty += 1
        elif bool(is_white_digit[i]):
            prev_ok = empty > 0
            next_ok = any(bool(is_track[j]) for j in range(i + 1, min(n_after, i + 5)))
            if prev_ok and next_ok:
                empty += 1
            else:
                break
        else:
            break

    min_empty = max(3, int(w * 0.02))
    if empty < min_empty:
        return 1.0

    # Guard against uniform dark background next to a solid red bar (e.g. arena/HUD bg)
    track_start = last_r + 1 + start_dark
    track_end = track_start + empty
    above_y = max(0, best_row - 2)
    below_y = min(strip.shape[0] - 1, best_row + 2)
    neighbor_vals = []
    if above_y != best_row:
        neighbor_vals.append(strip[above_y, track_start:track_end, :].max(axis=1))
    if below_y != best_row:
        neighbor_vals.append(strip[below_y, track_start:track_end, :].max(axis=1))
    if neighbor_vals:
        track_mean = float(amx[start_dark : start_dark + empty].mean())
        nb_mean = float(np.concatenate(neighbor_vals).mean())
        if track_end >= strip.shape[1] and track_mean < 55.0 and abs(nb_mean - track_mean) < 6.0:
            return 1.0

    total = filled + start_dark + empty
    return max(0.05, min(1.0, filled / total))


def _extract_blobs(
    mask: np.ndarray,
    *,
    grid_rows: int,
    grid_cols: int,
    min_cell_pixels: int,
    virtual_w: float,
    min_radius_px: float,
    max_radius_px: float,
    y_offset_px: int = 0,
    full_h: int | None = None,
    drop_over_radius_px: float | None = None,
) -> list[_Blob]:
    """Merge 8-adjacent active supercells into blobs in virtual 1080p coords."""
    h, w = mask.shape
    row_h = h // grid_rows
    col_w = w // grid_cols
    if row_h <= 0 or col_w <= 0:
        return []

    th = row_h * grid_rows
    tw = col_w * grid_cols
    trimmed = mask[:th, :tw]
    blocks = trimmed.reshape(grid_rows, row_h, grid_cols, col_w)
    cell_area_i = row_h * col_w
    sum_dtype = np.uint8 if cell_area_i <= 255 else np.uint16
    counts = blocks.sum(axis=3, dtype=sum_dtype).sum(axis=1, dtype=sum_dtype)

    active_ys, active_xs = np.where(counts >= min_cell_pixels)
    if active_ys.size == 0:
        return []

    denom_h = full_h or h
    px_to_vx = virtual_w / max(1, w)
    px_to_vy = VIRTUAL_H / max(1, denom_h)
    scale_r = math.sqrt(px_to_vx * px_to_vy)
    half_c = col_w * 0.5
    half_r = row_h * 0.5
    cell_area = float(row_h * col_w)
    blobs: list[_Blob] = []

    if cv2 is not None:
        active_u8 = (counts >= min_cell_pixels).astype(np.uint8)
        n_labels, labels = cv2.connectedComponents(active_u8, connectivity=8)
        if n_labels <= 1:
            return []
        for lbl in range(1, n_labels):
            ys_l, xs_l = np.where(labels == lbl)
            if ys_l.size == 0:
                continue
            ws_l = counts[ys_l, xs_l].astype(np.float64)
            tot_cnt = float(ws_l.sum())
            if tot_cnt <= 0.0:
                continue
            cx_px = float((ws_l * (xs_l * col_w + half_c)).sum() / tot_cnt)
            cy_px = float((ws_l * (y_offset_px + ys_l * row_h + half_r)).sum() / tot_cnt)
            raw_radius_px = math.sqrt(tot_cnt / math.pi) * scale_r
            if drop_over_radius_px is not None and raw_radius_px > drop_over_radius_px:
                continue
            radius_px = max(min_radius_px, min(max_radius_px, raw_radius_px))
            mass = tot_cnt / max(1.0, float(ys_l.size) * cell_area)
            blobs.append(
                _Blob(
                    x=cx_px * px_to_vx,
                    y=cy_px * px_to_vy,
                    radius=radius_px,
                    mass=mass,
                )
            )
        return blobs

    cell_data: dict[tuple[int, int], int] = {
        (int(y), int(x)): int(counts[y, x])
        for y, x in zip(active_ys.tolist(), active_xs.tolist())
    }
    visited: set[tuple[int, int]] = set()
    px_to_vy = VIRTUAL_H / max(1, denom_h)
    scale_r = VIRTUAL_H / max(1, denom_h)
    cell_area = float(cell_area_i)
    half_r = row_h * 0.5
    half_c = col_w * 0.5

    for start in cell_data:
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        tot_cnt = 0.0
        tot_x = 0.0
        tot_y = 0.0
        cells = 0

        while queue:
            gy, gx = queue.popleft()
            c = float(cell_data[(gy, gx)])
            tot_cnt += c
            tot_x += c * (gx * col_w + half_c)
            tot_y += c * (y_offset_px + gy * row_h + half_r)
            cells += 1
            for dy, dx in _NEIGHBORS_8:
                nb = (gy + dy, gx + dx)
                if nb in cell_data and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        cx_px = tot_x / tot_cnt
        cy_px = tot_y / tot_cnt
        raw_radius_px = math.sqrt(tot_cnt / math.pi) * scale_r
        if drop_over_radius_px is not None and raw_radius_px > drop_over_radius_px:
            continue
        radius_px = max(min_radius_px, min(max_radius_px, raw_radius_px))
        mass = tot_cnt / max(1.0, cells * cell_area)
        blobs.append(
            _Blob(
                x=cx_px * px_to_vx,
                y=cy_px * px_to_vy,
                radius=radius_px,
                mass=mass,
            )
        )

    return blobs


def _classify_menu_screen(
    rgb: np.ndarray,
    *,
    shop_seen: bool,
    is_solo: bool,
    arena_metrics: dict[str, float],
) -> str:
    """Classify non-combat frames: upgrade | shop | crate | bright_generic | coop_split | menu_idle."""
    if not is_solo and (
        arena_metrics.get("pre_run_menu", 0.0) < 0.5
        or arena_metrics.get("coop_hdr_split", 0.0) >= 8.0
    ) and (
        arena_metrics.get("coop_split_cols", 0.0) >= 2.0
        or (arena_metrics["delta_rb"] >= 10.0 and arena_metrics["delta_rg"] >= 6.0)
    ):
        return "coop_split"
    if arena_metrics.get("run_end_modal", 0.0) >= 0.5:
        return "run_won" if arena_metrics.get("run_end_won", 0.0) >= 0.5 else "run_over"
    if arena_metrics.get("xbox_confirm", 0.0) >= 0.5:
        return "xbox_confirm"
    if arena_metrics.get("xbox_dashboard", 0.0) >= 0.5:
        return "menu_idle"
    if arena_metrics.get("run_summary_panel", 0.0) >= 0.5:
        return "run_summary"
    if arena_metrics.get("pre_run_menu", 0.0) >= 0.5:
        h, w, _ = rgb.shape
        lower_rows = rgb[
            int(h * 0.81) : max(int(h * 0.81) + 1, int(h * 0.95)),
            int(w * 0.03) : max(int(w * 0.03) + 1, int(w * 0.97)),
        ]
        lr_gray = lower_rows.mean(axis=2)
        lr_edge = float(np.abs(np.diff(lr_gray, axis=1)).mean() + np.abs(np.diff(lr_gray, axis=0)).mean())
        if lr_edge >= 15.0 or float((lower_rows.max(axis=2) < 35).mean()) >= 0.15:
            return "char_select"
        sides = np.concatenate(
            [
                rgb[
                    int(h * 0.69) : max(int(h * 0.69) + 1, int(h * 0.80)),
                    int(w * 0.08) : max(int(w * 0.08) + 1, int(w * 0.28)),
                ],
                rgb[
                    int(h * 0.69) : max(int(h * 0.69) + 1, int(h * 0.80)),
                    int(w * 0.72) : max(int(w * 0.72) + 1, int(w * 0.92)),
                ],
            ],
            axis=1,
        )
        s_gray = sides.mean(axis=2)
        s_edge = float(np.abs(np.diff(s_gray, axis=1)).mean() + np.abs(np.diff(s_gray, axis=0)).mean())
        if (
            s_edge >= 15.0
            or float((sides.max(axis=2) < 35).mean()) >= 0.12
            or _bright_neutral_ratio(sides, thresh=165) >= 0.04
        ):
            return "weapon_select"
        return "difficulty_select"

    if arena_metrics.get("right_stats_panel", 0.0) < 0.5 and float(rgb.mean()) < 16.0:
        return "menu_idle"

    h, w, _ = rgb.shape
    stats_panel = rgb[int(h * 0.10) : max(int(h * 0.10) + 1, int(h * 0.68)), int(w * 0.79) : max(int(w * 0.79) + 1, int(w * 0.98))]
    stats_max = stats_panel.max(axis=2)
    stats_dark_30 = float((stats_max < 30).mean())
    stats_dark_45 = float((stats_max < 45).mean())
    stats_dark_50 = float((stats_max < 50).mean())
    has_right_stats = (arena_metrics.get("right_stats_panel", 0.0) >= 0.5) or (stats_dark_45 >= 0.40)

    # Real Xbox Brotato In-Game Pause menu has right Stats panel PLUS full-width bottom Wave 1/20 progress bar
    # (y=[0.87..0.96]) and left menu bars crossing the Shop/Upgrade Slot0-Slot1 gap (x=[0.192..0.212]).
    if has_right_stats:
        wbar_all = rgb[
            int(h * 0.87) : max(int(h * 0.87) + 1, int(h * 0.96)),
            int(w * 0.03) : max(int(w * 0.03) + 1, int(w * 0.97)),
        ]
        wbar_r = rgb[
            int(h * 0.87) : max(int(h * 0.87) + 1, int(h * 0.96)),
            int(w * 0.77) : max(int(w * 0.77) + 1, int(w * 0.97)),
        ]
        gap01 = rgb[
            int(h * 0.23) : max(int(h * 0.23) + 1, int(h * 0.70)),
            int(w * 0.192) : max(int(w * 0.192) + 1, int(w * 0.212)),
        ]
        if (
            float(_card_bg_mask(wbar_all).mean()) >= 0.65
            and float(_card_bg_mask(wbar_r).mean()) >= 0.65
            and float((wbar_all.min(axis=2) > 160).mean()) >= 0.015
            and float(_card_bg_mask(gap01).mean()) >= 0.45
        ):
            return "pause_in_game"

    upper = rgb[int(h * 0.18) : max(int(h * 0.18) + 1, int(h * 0.31)), int(w * 0.02) : max(int(w * 0.02) + 1, int(w * 0.77))]
    mid = rgb[int(h * 0.35) : max(int(h * 0.35) + 1, int(h * 0.58)), int(w * 0.02) : max(int(w * 0.02) + 1, int(w * 0.77))]
    upper_dark = float(_card_bg_mask(upper).mean())
    mid_dark = float(_card_bg_mask(mid).mean())

    shop_cards_count = 0
    upgrade_cards_count = 0
    sy0, sy1 = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.31))
    uy0, uy1 = int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.58))
    for fx0, fx1 in _SHOP_SLOTS:
        x0, x1 = int(w * fx0), max(int(w * fx0) + 1, int(w * fx1))
        if float(_card_bg_mask(rgb[sy0:sy1, x0:x1]).mean()) >= 0.38:
            shop_cards_count += 1
    for fx0, fx1 in _CARD_SLOTS:
        x0, x1 = int(w * fx0), max(int(w * fx0) + 1, int(w * fx1))
        if float(_card_bg_mask(rgb[uy0:uy1, x0:x1]).mean()) >= 0.40:
            upgrade_cards_count += 1

    # Real Xbox "ITEM FOUND!" loot crate screen: right edge is dimmed floor (no right_stats_panel),
    # left slot 0 is empty, item card sits at x=[0.28..0.48], Take/Recycle at y=[0.65..0.80],
    # and the Stats panel shifts left to x=[0.57..0.77].
    if arena_metrics.get("right_stats_panel", 0.0) < 0.5:
        left_empty = (
            float(
                _card_bg_mask(
                    rgb[
                        int(h * 0.18) : max(int(h * 0.18) + 1, int(h * 0.60)),
                        int(w * 0.02) : max(int(w * 0.02) + 1, int(w * 0.20)),
                    ]
                ).mean()
            )
            < 0.15
        )
        shifted_stats = rgb[
            int(h * 0.18) : max(int(h * 0.18) + 1, int(h * 0.85)),
            int(w * 0.57) : max(int(w * 0.57) + 1, int(w * 0.77)),
        ]
        shifted_stats_ok = (
            float((shifted_stats.max(axis=2) < 50).mean()) >= 0.35
            and float((shifted_stats.max(axis=2) > 105).mean()) >= 0.05
        )
        crate_card_ok = (
            float(
                _card_bg_mask(
                    rgb[
                        int(h * 0.33) : max(int(h * 0.33) + 1, int(h * 0.60)),
                        int(w * 0.28) : max(int(w * 0.28) + 1, int(w * 0.48)),
                    ]
                ).mean()
            )
            >= 0.38
        )
        take_p = rgb[
            int(h * 0.65) : max(int(h * 0.65) + 1, int(h * 0.72)),
            int(w * 0.22) : max(int(w * 0.22) + 1, int(w * 0.54)),
        ]
        recy_p = rgb[
            int(h * 0.73) : max(int(h * 0.73) + 1, int(h * 0.80)),
            int(w * 0.22) : max(int(w * 0.22) + 1, int(w * 0.54)),
        ]
        take_ok = (
            float((take_p.max(axis=2) < 50).mean()) >= 0.35
            or _bright_neutral_ratio(take_p) >= 0.20
            or float(take_p.mean()) >= 100.0
        )
        recy_ok = (
            float((recy_p.max(axis=2) < 50).mean()) >= 0.35
            or _bright_neutral_ratio(recy_p) >= 0.20
            or float(recy_p.mean()) >= 100.0
        )
        if left_empty and shifted_stats_ok and crate_card_ok and take_ok and recy_ok:
            return "crate"

    # Shop right Stats panel is slightly translucent grey (~33-45); catch Shop even with 1-2 remaining cards or Go focused!
    if has_right_stats and (upper_dark >= 0.22 or (shop_cards_count >= 1 and upper_dark >= 0.14)):
        return "shop"
    go_band = rgb[int(h * 0.75) : max(int(h * 0.75) + 1, int(h * 0.83)), int(w * 0.77) : max(int(w * 0.77) + 1, int(w * 0.97))]
    if has_right_stats and stats_dark_50 >= 0.38 and (_bright_neutral_ratio(go_band) >= 0.22 or float(go_band.mean()) >= 115.0):
        return "shop"
    if has_right_stats and upper_dark < 0.14:
        center_card = rgb[int(h * 0.28) : max(int(h * 0.28) + 1, int(h * 0.68)), int(w * 0.28) : max(int(w * 0.28) + 1, int(w * 0.54))]
        s0 = rgb[uy0:uy1, int(w * 0.025) : max(int(w * 0.025) + 1, int(w * 0.200))]
        s3 = rgb[uy0:uy1, int(w * 0.595) : max(int(w * 0.595) + 1, int(w * 0.770))]
        if (
            float(_card_bg_mask(center_card).mean()) >= 0.40
            and float(_card_bg_mask(s0).mean()) < 0.22
            and float(_card_bg_mask(s3).mean()) < 0.22
        ):
            return "crate"
    if (arena_metrics.get("right_stats_panel", 0.0) >= 0.5) or (stats_dark_30 >= 0.42):
        if mid_dark >= 0.35 and upgrade_cards_count >= 2 and upper_dark < 0.14:
            return "upgrade"
        if shop_seen:
            return "shop"
        return "menu_idle"
    if shop_seen and has_right_stats:
        return "shop"
    if float(rgb.mean()) >= 130.0:
        return "bright_generic"
    return "menu_idle"


def _detect_menu_focus(
    rgb: np.ndarray,
    screen: str,
    player_color: PlayerRingColor = "solo",
) -> tuple[str, int] | None:
    """Detect which UI control holds Xbox's white/light-grey focus highlight."""
    h, w, _ = rgb.shape
    if screen == "upgrade":
        y0, y1 = int(h * 0.580), max(int(h * 0.580) + 1, int(h * 0.648))
        means: list[float] = []
        for fx0, fx1 in _CARD_SLOTS:
            x0, x1 = int(w * (fx0 + 0.015)), max(int(w * (fx0 + 0.015)) + 1, int(w * (fx1 - 0.015)))
            means.append(float(rgb[y0:y1, x0:x1].mean()))
        order = sorted(range(4), key=lambda idx: means[idx], reverse=True)
        if means[order[0]] >= 100.0 and means[order[0]] >= means[order[1]] + 30.0:
            return ("upgrade_slot", order[0])
        reroll_patch = rgb[int(h * 0.69) : max(int(h * 0.69) + 1, int(h * 0.78)), int(w * 0.26) : max(int(w * 0.26) + 1, int(w * 0.54))]
        if _bright_neutral_ratio(reroll_patch) >= 0.20:
            return ("upgrade_reroll", 0)
        stats_tab = rgb[int(h * 0.20) : max(int(h * 0.20) + 1, int(h * 0.30)), int(w * 0.79) : max(int(w * 0.79) + 1, int(w * 0.98))]
        if _bright_neutral_ratio(stats_tab) >= 0.16:
            return ("upgrade_stats", 0)
        return None

    if screen == "shop":
        # Check accidental Weapon Recycle/Cancel popup:
        # 1) Top-row weapon popup spanning inter-card gap [0.564..0.578] or y=[0.64..0.70]
        # 2) Bottom-row weapon popup (Recycle/Cancel buttons at y=[0.70..0.845], x=[0.45..0.58])
        gap_btn = rgb[int(h * 0.48) : max(int(h * 0.48) + 1, int(h * 0.64)), int(w * 0.564) : max(int(w * 0.564) + 1, int(w * 0.578))]
        pop_btn = rgb[int(h * 0.48) : max(int(h * 0.48) + 1, int(h * 0.64)), int(w * 0.43) : max(int(w * 0.43) + 1, int(w * 0.64))]
        low_pop = rgb[int(h * 0.640) : max(int(h * 0.640) + 1, int(h * 0.700)), int(w * 0.43) : max(int(w * 0.43) + 1, int(w * 0.64))]
        recy_pop = rgb[int(h * 0.700) : max(int(h * 0.700) + 1, int(h * 0.780)), int(w * 0.45) : max(int(w * 0.45) + 1, int(w * 0.58))]
        canc_pop = rgb[int(h * 0.770) : max(int(h * 0.770) + 1, int(h * 0.845)), int(w * 0.45) : max(int(w * 0.45) + 1, int(w * 0.58))]
        if (
            (_bright_neutral_ratio(gap_btn) >= 0.20 and _bright_neutral_ratio(pop_btn) >= 0.12)
            or _bright_neutral_ratio(low_pop) >= 0.22
            or _bright_neutral_ratio(recy_pop, thresh=145) >= 0.18
            or _bright_neutral_ratio(canc_pop, thresh=145) >= 0.18
        ):
            return ("popup", 0)

        # Go (Wave N+1) button (bottom-right)
        gx0, gx1 = int(w * 0.77), max(int(w * 0.77) + 1, int(w * 0.97))
        for fy0, fy1 in ((0.68, 0.75), (0.75, 0.83), (0.83, 0.94)):
            band = rgb[int(h * fy0) : max(int(h * fy0) + 1, int(h * fy1)), gx0:gx1]
            if _bright_neutral_ratio(band) >= 0.22 or float(band.mean()) >= 115.0:
                return ("shop_go", 0)

        # 4 Buy buttons (centered ±0.048 inside _SHOP_SLOTS at y=[0.485..0.560])
        by0, by1 = int(h * 0.485), max(int(h * 0.485) + 1, int(h * 0.560))
        b_means: list[float] = []
        b_ratios: list[float] = []
        for fx0, fx1 in _SHOP_SLOTS:
            fc = (fx0 + fx1) * 0.5
            x0, x1 = int(w * (fc - 0.048)), max(int(w * (fc - 0.048)) + 1, int(w * (fc + 0.048)))
            patch = rgb[by0:by1, x0:x1]
            b_means.append(float(patch.mean()))
            b_ratios.append(_bright_neutral_ratio(patch))
        b_order = sorted(range(4), key=lambda idx: b_means[idx], reverse=True)
        if b_means[b_order[0]] >= 100.0 and (
            b_means[b_order[0]] >= b_means[b_order[1]] + 25.0 or b_ratios[b_order[0]] >= 0.22
        ):
            return ("shop_buy", b_order[0])

        # 4 Lock buttons
        ly0, ly1 = int(h * 0.575), max(int(h * 0.575) + 1, int(h * 0.635))
        l_means: list[float] = []
        l_ratios: list[float] = []
        for fx0, fx1 in _SHOP_SLOTS:
            x0, x1 = int(w * (fx0 + 0.015)), max(int(w * (fx0 + 0.015)) + 1, int(w * (fx1 - 0.015)))
            patch = rgb[ly0:ly1, x0:x1]
            l_means.append(float(patch.mean()))
            l_ratios.append(_bright_neutral_ratio(patch))
        l_order = sorted(range(4), key=lambda idx: l_means[idx], reverse=True)
        if l_means[l_order[0]] >= 100.0 or l_ratios[l_order[0]] >= 0.22:
            return ("shop_lock", l_order[0])

        # Stats Primary/Secondary tabs (right edge escape)
        stats_tab = rgb[int(h * 0.10) : max(int(h * 0.10) + 1, int(h * 0.22)), int(w * 0.79) : max(int(w * 0.79) + 1, int(w * 0.98))]
        if _bright_neutral_ratio(stats_tab) >= 0.16:
            return ("shop_stats", 0)

        # Shop Reroll button (top-right of cards area)
        s_reroll = rgb[int(h * 0.05) : max(int(h * 0.05) + 1, int(h * 0.14)), int(w * 0.55) : max(int(w * 0.55) + 1, int(w * 0.77))]
        if _bright_neutral_ratio(s_reroll) >= 0.18:
            return ("shop_reroll", 0)

        # Bottom Weapons / Items inventory tray
        inv_patch = rgb[int(h * 0.63) : max(int(h * 0.63) + 1, int(h * 0.95)), int(w * 0.02) : max(int(w * 0.02) + 1, int(w * 0.76))]
        if _bright_neutral_ratio(inv_patch, thresh=150) >= 0.015:
            return ("shop_inventory", 0)
        return None

    if screen == "crate":
        take_btn = rgb[
            int(h * 0.65) : max(int(h * 0.65) + 1, int(h * 0.72)),
            int(w * 0.22) : max(int(w * 0.22) + 1, int(w * 0.54)),
        ]
        if float(take_btn.mean()) >= 100.0 or _bright_neutral_ratio(take_btn) >= 0.20:
            return ("crate_take", 0)
        recy_btn = rgb[
            int(h * 0.73) : max(int(h * 0.73) + 1, int(h * 0.80)),
            int(w * 0.22) : max(int(w * 0.22) + 1, int(w * 0.54)),
        ]
        if float(recy_btn.mean()) >= 100.0 or _bright_neutral_ratio(recy_btn) >= 0.20:
            return ("crate_recycle", 0)
        shifted_stats = rgb[
            int(h * 0.18) : max(int(h * 0.18) + 1, int(h * 0.85)),
            int(w * 0.57) : max(int(w * 0.57) + 1, int(w * 0.77)),
        ]
        if (
            float((shifted_stats.max(axis=2) < 50).mean()) >= 0.35
            and float((shifted_stats.max(axis=2) > 105).mean()) >= 0.05
        ):
            return ("crate_stats", 0)
        return None

    if screen == "char_select":
        y_start, y_end = 0.665, 0.955
        x_start, x_end = 0.032, 0.968
        if player_color != "solo":
            best_cr, best_cc, best_cval = 0, 0, 0.0
            for row in range(3):
                ry0 = int(h * (y_start + (y_end - y_start) * row / 3.0))
                ry1 = max(ry0 + 1, int(h * (y_start + (y_end - y_start) * (row + 1) / 3.0)))
                for col in range(16):
                    cx0 = int(w * (x_start + (x_end - x_start) * col / 16.0))
                    cx1 = max(cx0 + 1, int(w * (x_start + (x_end - x_start) * (col + 1) / 16.0)))
                    val = float(
                        _player_ui_highlight_mask(rgb[ry0:ry1, cx0:cx1].astype(np.int16), player_color).mean()
                    )
                    if val > best_cval:
                        best_cval = val
                        best_cr, best_cc = row, col
            if best_cval >= 0.12:
                return ("char_tile", best_cr * 16 + best_cc)
        best_r, best_c, best_val = 0, 0, 0.0
        for row in range(3):
            ry0 = int(h * (y_start + (y_end - y_start) * row / 3.0))
            ry1 = max(ry0 + 1, int(h * (y_start + (y_end - y_start) * (row + 1) / 3.0)))
            for col in range(16):
                cx0 = int(w * (x_start + (x_end - x_start) * col / 16.0))
                cx1 = max(cx0 + 1, int(w * (x_start + (x_end - x_start) * (col + 1) / 16.0)))
                val = _bright_neutral_ratio(rgb[ry0:ry1, cx0:cx1], thresh=165)
                if val > best_val:
                    best_val = val
                    best_r, best_c = row, col
        if best_val >= 0.22:
            return ("char_tile", best_r * 16 + best_c)
        return None

    if screen == "weapon_select":
        sy0, sy1 = int(h * 0.695), max(int(h * 0.695) + 1, int(h * 0.805))
        sx0, sx1 = int(w * 0.08), max(int(w * 0.08) + 1, int(w * 0.92))
        win = max(4, int(w * 0.052))
        best_cx, best_val = -1.0, 0.0
        for px in range(sx0, max(sx0 + 1, sx1 - win + 1), 2):
            val = _bright_neutral_ratio(rgb[sy0:sy1, px : px + win], thresh=165)
            if val > best_val:
                best_val = val
                best_cx = px + win * 0.5
        if best_val >= 0.28 and best_cx >= 0.0:
            return ("weapon_x", int(round((best_cx / max(1, w)) * 100)))
        return None

    if screen == "difficulty_select":
        dy0, dy1 = int(h * 0.665), max(int(h * 0.665) + 1, int(h * 0.770))
        dx0, dx1 = int(w * 0.29), max(int(w * 0.29) + 1, int(w * 0.71))
        win = max(4, int(w * 0.052))
        best_cx, best_val = -1.0, 0.0
        for px in range(dx0, max(dx0 + 1, dx1 - win + 1), 2):
            val = _bright_neutral_ratio(rgb[dy0:dy1, px : px + win], thresh=165)
            if val > best_val:
                best_val = val
                best_cx = px + win * 0.5
        if best_val >= 0.28 and best_cx >= 0.0:
            return ("diff_x", int(round((best_cx / max(1, w)) * 100)))
        return None

    if screen == "run_summary":
        rst_btn = rgb[
            int(h * 0.90) : max(int(h * 0.90) + 1, int(h * 0.97)),
            int(w * 0.17) : max(int(w * 0.17) + 1, int(w * 0.33)),
        ]
        if float(rst_btn.mean()) >= 100.0 or _bright_neutral_ratio(rst_btn) >= 0.20:
            return ("summary_restart", 0)
        new_btn = rgb[
            int(h * 0.90) : max(int(h * 0.90) + 1, int(h * 0.97)),
            int(w * 0.34) : max(int(w * 0.34) + 1, int(w * 0.50)),
        ]
        if float(new_btn.mean()) >= 100.0 or _bright_neutral_ratio(new_btn) >= 0.20:
            return ("summary_new_run", 0)
        main_btn = rgb[
            int(h * 0.90) : max(int(h * 0.90) + 1, int(h * 0.97)),
            int(w * 0.51) : max(int(w * 0.51) + 1, int(w * 0.82)),
        ]
        if float(main_btn.mean()) >= 100.0 or _bright_neutral_ratio(main_btn) >= 0.14:
            return ("summary_main", 0)
        return None

    return None


def _detect_card_rarity(patch: np.ndarray) -> int:
    """Return Brotato card rarity tier: 0=Common, 1=Blue, 2=Purple, 3=Red."""
    if patch.size == 0:
        return 0
    r = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    b = patch[:, :, 2].astype(np.int16)
    red_cnt = int(((r > 125) & ((r - g) >= 38) & ((r - b) >= 38)).sum())
    purp_cnt = int(((r > 85) & (b > 105) & ((r + b - 2 * g) >= 52)).sum())
    blue_cnt = int(((b > 95) & ((b - r) >= 24) & ((b - g) >= 8)).sum())
    dark_red = int(((r > 48) & ((r - g) >= 24) & ((r - b) >= 24) & (g < 45)).sum())
    dark_purp = int(((r > 32) & (b > 42) & ((r + b - 2 * g) >= 26) & (g < 45)).sum())
    dark_blue = int(((b > 28) & (g > 25) & ((b - r) >= 12) & ((g - r) >= 8) & (r < 45)).sum())
    area = patch.shape[0] * patch.shape[1]
    min_px = max(4, int(area * 0.018))
    min_bg = max(12, int(area * 0.12))
    if red_cnt >= min_px or dark_red >= min_bg:
        return 3
    if purp_cnt >= min_px or dark_purp >= min_bg:
        return 2
    if blue_cnt >= min_px or dark_blue >= min_bg:
        return 1
    return 0


def _score_upgrade_cards(
    rgb: np.ndarray,
    *,
    wave_est: int,
    lowest_hp: float,
    focused_slot: int | None,
) -> list[dict[str, Any]]:
    """Score the 4 Level Up cards using SZMods-PotatoBot build.gd stat/rarity heuristics."""
    h, w, _ = rgb.shape
    cards: list[dict[str, Any]] = []
    uy0, uy1 = int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.58))
    by0, by1 = int(h * 0.335), max(int(h * 0.335) + 1, int(h * 0.470))
    iy0, iy1 = int(h * 0.355), max(int(h * 0.355) + 1, int(h * 0.475))
    sy0, sy1 = int(h * 0.470), max(int(h * 0.470) + 1, int(h * 0.580))

    for i, (fx0, fx1) in enumerate(_CARD_SLOTS):
        x0, x1 = int(w * fx0), max(int(w * fx0) + 1, int(w * fx1))
        card_body = rgb[uy0:uy1, x0:x1]
        exists = float(_card_bg_mask(card_body).mean()) >= 0.36
        if not exists:
            cards.append({"slot": i, "exists": False, "tier": 0, "score": -1e9})
            continue

        tier = _detect_card_rarity(rgb[int(h * 0.34) : uy1, x0:x1])
        ix1 = x0 + max(2, int((x1 - x0) * 0.44))
        icon = rgb[iy0:iy1, x0:ix1]
        ir = icon[:, :, 0].astype(np.int16)
        ig = icon[:, :, 1].astype(np.int16)
        ib = icon[:, :, 2].astype(np.int16)

        icon_r = int(((ir > 85) & ((ir - ig) >= 16) & ((ir - ib) >= 14)).sum())
        icon_p = int(((ir > 85) & (ib > 78) & ((ir + ib - 2 * ig) >= 34) & ((ir - ig) >= 18) & ((ib - ig) >= 12)).sum())
        icon_y = int(((ir > 100) & (ig > 85) & ((ir - ib) >= 28)).sum())
        icon_g = int(((ig > 75) & ((ig - ir) >= 14) & ((ig - ib) >= 12)).sum())
        icon_b = int(((ib > 85) & ((ib - ir) >= 16) & ((ib - ig) >= 6)).sum())
        icon_w = int(
            ((ir > 120) & (ig > 120) & (ib > 120) & (np.abs(ir - ig) < 18) & (np.abs(ir - ib) < 18)).sum()
        )

        stat = rgb[sy0:sy1, x0:x1]
        sr = stat[:, :, 0].astype(np.int16)
        sg = stat[:, :, 1].astype(np.int16)
        sb = stat[:, :, 2].astype(np.int16)
        stat_g = int(((sg > 42) & ((sg - sr) >= 10) & ((sg - sb) >= 10)).sum())
        stat_r = int(((sr > 60) & ((sr - sg) >= 18) & ((sr - sb) >= 18)).sum())
        stat_p = int(((sr > 85) & (sb > 78) & ((sr + sb - 2 * sg) >= 34) & ((sr - sg) >= 18) & ((sb - sg) >= 12)).sum())

        score = tier * 4.5
        if icon_r >= 4:
            if wave_est >= 14:
                score += 6.0 if lowest_hp < 0.75 else 5.0
            elif wave_est >= 7:
                score += 5.8 if lowest_hp < 0.70 else 4.6
            else:
                score += 5.5 if lowest_hp < 0.65 else 4.2
        elif icon_p >= 4:
            score += 5.0 if wave_est <= 13 else 3.8
        elif icon_y >= 4:
            score += 4.4
        elif icon_g >= 4:
            if wave_est >= 14 and lowest_hp >= 0.70:
                score += 1.4
            else:
                score += 3.6 if lowest_hp < 0.70 else 3.0
        elif icon_b >= 4 and tier == 0:
            score -= 1.5
        elif icon_w >= 4:
            score += 2.6 if wave_est >= 14 else 1.6

        if stat_g >= 3:
            score += 0.8
        if stat_r >= 2:
            score += 1.5
        if stat_p >= 2:
            score += 1.8
        if i == focused_slot:
            score += 0.15

        cards.append({"slot": i, "exists": True, "tier": tier, "score": round(score, 2)})

    return cards


def _estimate_weapon_slots(rgb: np.ndarray) -> int:
    """Estimate occupied weapon slots (1..6) from bottom-center Weapons tray."""
    h, w, _ = rgb.shape
    tray = rgb[int(h * 0.73) : max(int(h * 0.73) + 2, int(h * 0.91)), int(w * 0.58) : max(int(w * 0.58) + 3, int(w * 0.76))]
    th, tw, _ = tray.shape
    ch = max(1, th // 2)
    cw = max(1, tw // 3)
    filled = 0
    for row in range(2):
        for col in range(3):
            cell = tray[row * ch : min(th, (row + 1) * ch), col * cw : min(tw, (col + 1) * cw)]
            if cell.size > 0 and float((cell.max(axis=2) > 75).mean()) >= 0.08:
                filled += 1
    return max(1, min(6, filled))


def _score_shop_cards(
    rgb: np.ndarray,
    *,
    wave_est: int,
    weapons_filled: int,
    ignored_slots: set[int],
    weapon_focus: str = "ranged",
    full_rgb: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Score the 4 Shop cards using ARMING/GROWTH weapon-first logic (build.gd)."""
    h, w, _ = rgb.shape
    src = full_rgb if full_rgb is not None else rgb
    sh, sw, _ = src.shape
    ranged_min = 4 if sw >= 300 else 2
    cards: list[dict[str, Any]] = []
    cy0, cy1 = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.46))
    ry0 = int(h * 0.135)
    ty0, ty1 = int(h * 0.26), max(int(h * 0.26) + 1, int(h * 0.48))
    by0, by1 = int(h * 0.485), max(int(h * 0.485) + 1, int(h * 0.560))

    for i, (fx0, fx1) in enumerate(_SHOP_SLOTS):
        x0, x1 = int(w * fx0), max(int(w * fx0) + 1, int(w * fx1))
        exists = float(_card_bg_mask(rgb[cy0:cy1, x0:x1]).mean()) >= 0.36
        if not exists:
            cards.append(
                {
                    "slot": i,
                    "exists": False,
                    "affordable": False,
                    "is_weapon": False,
                    "tier": 0,
                    "score": -1e9,
                }
            )
            continue

        fc = (fx0 + fx1) * 0.5
        bx0, bx1 = int(w * (fc - 0.048)), max(int(w * (fc - 0.048)) + 1, int(w * (fc + 0.048)))
        buy_patch = rgb[by0:by1, bx0:bx1]
        pr = buy_patch[:, :, 0].astype(np.int16)
        pg = buy_patch[:, :, 1].astype(np.int16)
        pb = buy_patch[:, :, 2].astype(np.int16)
        red_price_px = int(((pr > 95) & ((pr - pg) >= 28) & ((pr - pb) >= 28)).sum())
        affordable = red_price_px < 3

        sy0_s, sy1_s = int(sh * 0.235), max(int(sh * 0.235) + 1, int(sh * 0.44))
        sx0_s = int(sw * (fx0 + 0.008))
        sx1_s = max(sx0_s + 1, int(sw * (fx1 - 0.008)))
        icon_body = src[sy0_s:sy1_s, sx0_s:sx1_s]
        sr = icon_body[:, :, 0].astype(np.int16)
        sg = icon_body[:, :, 1].astype(np.int16)
        sb = icon_body[:, :, 2].astype(np.int16)

        is_weapon_full = False
        if sw >= 300:
            wy0 = int(sh * 0.245)
            wy1 = max(wy0 + 1, int(sh * 0.368))
            w_body = src[wy0:wy1, sx0_s:sx1_s]
            wr = w_body[:, :, 0].astype(np.int16)
            wg = w_body[:, :, 1].astype(np.int16)
            wb = w_body[:, :, 2].astype(np.int16)
            swht = (wr > 95) & (wg > 95) & (wb > 95) & (np.abs(wr - wg) < 22) & (np.abs(wr - wb) < 22)
            sgrn = (wg > 55) & ((wg - wr) >= 16) & ((wg - wb) >= 16)
            sred = (wr > 70) & (wb < 85) & ((wr - wg) >= 20) & ((wr - wb) >= 28)
            lw = max(2, int(w_body.shape[1] * 0.22))
            l_wht = int(swht[:, :lw].sum())
            l_col = int(sgrn[:, :lw].sum()) + int(sred[:, :lw].sum())
            w_bands = 0
            half_w = max(2, int(w_body.shape[1] * 0.55))
            min_band_px = 4 if sw >= 500 else 2
            for bi in range(5):
                by0_b = int(w_body.shape[0] * (bi / 5.0))
                by1_b = max(by0_b + 1, int(w_body.shape[0] * ((bi + 1) / 5.0)))
                if int(swht[by0_b:by1_b, :half_w].sum()) >= min_band_px:
                    w_bands += 1
            min_l_wht = 60 if sw >= 500 else 12
            is_weapon_full = (
                (w_bands >= 5 and l_wht >= min_l_wht and l_col <= 5)
                or (
                    w_bands >= 4
                    and float(swht.mean()) >= 0.085
                    and l_wht >= int(min_l_wht * 1.2)
                    and l_col <= 3
                    and l_wht >= 10 * max(1, l_col)
                )
            )

        body = rgb[ty0:ty1, x0:x1]
        tr = body[:, :, 0].astype(np.int16)
        tg = body[:, :, 1].astype(np.int16)
        tb = body[:, :, 2].astype(np.int16)
        green_stat_px = int(((tg > 46) & ((tg - tr) >= 12) & ((tg - tb) >= 12)).sum())
        red_stat_px = int(((tr > 65) & (tb < 85) & ((tr - tg) >= 18) & ((tr - tb) >= 28)).sum())
        white_text_px = int(((tr > 95) & (tg > 95) & (tb > 95) & (np.abs(tr - tg) < 22)).sum())
        white_ratio = white_text_px / max(1, body.shape[0] * body.shape[1])
        is_weapon = (
            is_weapon_full
            or (white_ratio >= 0.105 and red_stat_px <= 2)
            or (green_stat_px <= 3 and red_stat_px <= 2 and white_text_px >= 6)
        )

        tier = _detect_card_rarity(rgb[ry0:cy1, x0:x1])
        if (not affordable) or (i in ignored_slots):
            score = -1e9
        elif is_weapon:
            ranged_icon_px = int(
                ((sr > 75) & (sb > 68) & ((sr + sb - 2 * sg) >= 34) & ((sr - sg) >= 20) & ((sb - sg) >= 12)).sum()
            )
            melee_icon_px = int(((sr > 140) & (sg > 115) & (sb < 85) & ((sr - sb) >= 55)).sum())
            eng_icon_px = int(((sb > 125) & (sg > 110) & (sr < 90) & ((sb - sr) >= 40)).sum())
            slot_bonus = 24.0 if weapons_filled < 4 else (18.0 if weapons_filled < 6 else 8.0)
            if weapon_focus == "ranged":
                if ranged_icon_px >= ranged_min and eng_icon_px < 4:
                    score = 12.0 + tier * 6.0 + slot_bonus + 12.0
                else:
                    score = -5.0  # strict whitelist: reject all non-ranged melee/eng weapons
            elif weapon_focus == "melee":
                if melee_icon_px >= 2:
                    score = 12.0 + tier * 6.0 + slot_bonus + 12.0
                elif ranged_icon_px >= ranged_min:
                    score = -5.0
                else:
                    score = 12.0 + tier * 6.0 + slot_bonus
            else:
                score = 12.0 + tier * 6.0 + slot_bonus
        else:
            score = 6.0 + tier * 4.5 + min(10.0, green_stat_px * 0.45) - min(10.0, red_stat_px * 0.65)
            if tier == 0 and red_stat_px >= 4 and red_stat_px >= green_stat_px:
                score -= 4.5

        cards.append(
            {
                "slot": i,
                "exists": True,
                "affordable": affordable,
                "is_weapon": is_weapon,
                "tier": tier,
                "score": round(score, 2),
            }
        )
    return cards


def _cluster_loot(
    loots: list[_Blob],
    origin_x: float,
    origin_y: float,
    *,
    cell_px: float = 118.0,
    loot_range_px: float = 600.0,
) -> tuple[tuple[float, float] | None, list[tuple[float, float, float]]]:
    """Group green drops into 118px cells (arena.gd:185-234) and return (goal, route)."""
    if not loots:
        return (None, [])

    cells: dict[tuple[int, int], list[float]] = {}
    for b in loots:
        key = (int(math.floor(b.x / cell_px)), int(math.floor(b.y / cell_px)))
        val = max(0.5, b.mass * 3.0)
        entry = cells.get(key)
        if entry is None:
            cells[key] = [b.x * val, b.y * val, val]
        else:
            entry[0] += b.x * val
            entry[1] += b.y * val
            entry[2] += val

    best_val = 0.0
    goal: tuple[float, float] | None = None
    route: list[tuple[float, float, float]] = []

    for sx, sy, wsum in cells.values():
        cx = sx / wsum
        cy = sy / wsum
        dist = math.hypot(cx - origin_x, cy - origin_y)
        if dist > loot_range_px * 1.45:
            continue
        score = (1.0 + math.sqrt(wsum)) / (dist + 140.0)
        if 35.0 < dist < loot_range_px:
            route.append((cx - origin_x, cy - origin_y, min(3.0, math.sqrt(wsum))))
        if score > best_val:
            best_val = score
            goal = (cx, cy)

    return (goal, route)


class BrotatoPotentialFieldBot(LocalBotPolicy):
    """Real-time local 17-direction Continuous-CPA Trajectory Planner for Brotato.

    Keeps the original class name (`BrotatoPotentialFieldBot`) for full drop-in
    compatibility with `NasServiceManager`, tests, and hot-reload plugins.
    """

    def __init__(self, config: BrotatoBotConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or BrotatoBotConfig()
        self._self_pos: tuple[float, float] = (0.50, 0.50)
        self._mate_pos: tuple[float, float] | None = None
        self._mate_positions: list[tuple[float, float]] = []
        self._mate_last_by_color: dict[str, tuple[float, float]] = {}
        self._last_coop_cols: int = 0
        self._stuck_anchor_pos: tuple[float, float] = (0.50, 0.50)
        self._stuck_lock_frames: int = 0
        self._bad_lock_zones: list[tuple[float, float, float]] = []
        self._has_lock: bool = False
        self._missed_frames: int = 0
        self._last_dir: tuple[float, float] = (0.0, 0.0)  # image coords (+y = DOWN)
        self._last_stick: tuple[float, float] = (0.0, 0.0)  # AI stick (+y = UP)
        self._last_ts: float = time.monotonic()
        self._last_shop_tap_ts: float = 0.0

        self._danger_tracker = _BlobVelocityTracker(match_dist_px=175.0, max_speed_px=1600.0)
        self._enemy_tracker = _BlobVelocityTracker(match_dist_px=145.0, max_speed_px=950.0)

        self._orbit_dir: int = 1 if self.cfg.kite_direction >= 0 else -1
        self._orbit_latched: bool = False
        self._orbit_angle: float = 0.0

        self._health_ratio: float = 1.0
        self._prev_health_ratio: float = 1.0
        self._invuln_until_ts: float = 0.0

        # Cached constant pixel grids keyed by (h, w, top_px, bottom_px, hud_mode)
        self._grid_cache_key: tuple[int, int, int, int, str] | None = None
        self._grid_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        # Lazy on-demand debug overlay throttling (0.00ms inside decide())
        self._last_debug_render_ts: float = 0.0
        self._last_debug_phase: str = ""
        self._debug_snapshot: dict[str, Any] | None = None
        self._debug_force_dirty: bool = False

        # Pure-vision Auto-Upgrade / Auto-Shop intermission state (SZMods build.gd inspired)
        self._wave_est: int = 1
        self._combat_accum_s: float = 0.0
        self._lowest_wave_hp: float = 1.0
        self._shop_visit_seen: bool = False
        self._shop_ops: int = 0
        self._shop_rerolls: int = 0
        self._shop_reroll_seek_ticks: int = 0
        self._shop_ignored_slots: set[int] = set()
        self._shop_buy_attempts: dict[int, int] = {}
        self._shop_last_focus: tuple[str, int] | None = None
        self._shop_focus_stuck_count: int = 0
        self._shop_no_focus_ticks: int = 0
        self._weapons_est: int = 1
        self._ocr = BrotatoOcrReader()
        self._last_stats: dict[str, float] = {}

    @property
    def ocr_cache_false_hits(self) -> int:
        """Phase 2.0B OCR static-frame cache heuristic false-hit estimate (not ground truth)."""
        return self._ocr.cache_false_hits

    @property
    def debug_jpeg(self) -> bytes | None:
        """Lazily render annotated radar JPEG only when polled by the Web UI."""
        if not self.cfg.render_debug_overlay:
            return self._debug_jpeg
        snap = self._debug_snapshot
        if snap is not None:
            now = time.monotonic()
            if (
                self._debug_jpeg is None
                or self._debug_force_dirty
                or (now - self._last_debug_render_ts) >= self.cfg.debug_overlay_interval_s
            ):
                self._debug_jpeg = self._render_debug_radar(**snap)
                self._last_debug_render_ts = now
                self._last_debug_phase = str(snap["phase"])
                self._debug_force_dirty = False
        return self._debug_jpeg

    def get_params(self) -> dict[str, Any]:
        return self.cfg.model_dump()

    def update_params(self, params: dict[str, Any]) -> dict[str, Any]:
        merged = self.cfg.model_dump()
        for k, v in params.items():
            if k in merged:
                merged[k] = v
        prev_color = self.cfg.player_color
        prev_players = self.cfg.coop_players
        self.cfg = BrotatoBotConfig.model_validate(merged)
        if self.cfg.player_color != prev_color or self.cfg.coop_players != prev_players:
            self._has_lock = False
            self._missed_frames = 0
            self._danger_tracker.reset()
            self._enemy_tracker.reset()
            self._mate_pos = None
            self._mate_positions = []
            self._mate_last_by_color.clear()
            self._last_coop_cols = 0
            self._stuck_lock_frames = 0
            self._bad_lock_zones.clear()
            if self.cfg.player_color == "solo":
                self._self_pos = (0.50, 0.50)
        self._orbit_dir = 1 if self.cfg.kite_direction >= 0 else -1
        return self.cfg.model_dump()

    def _reset_combat_state(self) -> None:
        self._last_dir = (0.0, 0.0)
        self._last_stick = (0.0, 0.0)
        self._has_lock = False
        self._missed_frames = 0
        self._mate_pos = None
        self._mate_positions = []
        self._mate_last_by_color.clear()
        self._stuck_lock_frames = 0
        self._orbit_latched = False
        self._danger_tracker.reset()
        self._enemy_tracker.reset()

    def _reset_shop_state(self) -> None:
        self._shop_visit_seen = False
        self._shop_ops = 0
        self._shop_rerolls = 0
        self._shop_reroll_seek_ticks = 0
        self._shop_ignored_slots.clear()
        self._shop_buy_attempts.clear()
        self._shop_last_focus = None
        self._shop_focus_stuck_count = 0
        self._shop_no_focus_ticks = 0

    def on_session_reset(self) -> None:
        """Clear transient tracking/OCR/frame state on browser reconnect while keeping build strategy."""
        self._reset_combat_state()
        self._stuck_anchor_pos = (0.50, 0.50)
        self._bad_lock_zones.clear()
        self._shop_focus_stuck_count = 0
        self._shop_no_focus_ticks = 0
        self._shop_last_focus = None
        self._debug_snapshot = None
        self._debug_force_dirty = True
        self._ocr.reset_cache()

    def _get_static_grids(
        self, h: int, w: int, top_px: int, bottom_px: int, hud_mode: str = "solo"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (h, w, top_px, bottom_px, hud_mode)
        if self._grid_cache_key != key or self._grid_cache is None:
            arena_mask = np.zeros((h, w), dtype=bool)
            arena_mask[top_px:bottom_px, :] = True
            yy_norm = np.arange(h, dtype=np.float32)[:, None] / max(1, h)
            xx_norm = np.arange(w, dtype=np.float32)[None, :] / max(1, w)
            if hud_mode == "coop34":
                hud_icon_excl = ((xx_norm < 0.22) | (xx_norm > 0.78)) & ((yy_norm < 0.24) | (yy_norm > 0.78))
            elif hud_mode == "coop2":
                hud_icon_excl = ((xx_norm < 0.22) | (xx_norm > 0.78)) & (yy_norm < 0.24)
            else:
                hud_icon_excl = (xx_norm < 0.14) & (yy_norm < 0.24)
            self._grid_cache_key = key
            self._grid_cache = (arena_mask, xx_norm, yy_norm, hud_icon_excl)
        return self._grid_cache

    def _plan_menu_action(
        self,
        rgb: np.ndarray,
        t0: float,
        arena_metrics: dict[str, float],
        *,
        full_rgb: np.ndarray | None = None,
        full_jpeg: bytes | None = None,
    ) -> tuple[list[str], bool, str, dict[str, Any]]:
        """Closed-loop pure-vision menu planner (Upgrade / Shop / Popup / Pause-safe)."""
        is_solo = self.cfg.player_color == "solo"
        screen = _classify_menu_screen(
            rgb,
            shop_seen=self._shop_visit_seen,
            is_solo=is_solo,
            arena_metrics=arena_metrics,
        )

        # v5.0 semantic bilingual OCR override (gracefully skipped when rapidocr isn't installed)
        ocr_boxes: list[OcrBox] = []
        ocr_cls: dict[str, Any] = {}
        if self.cfg.enable_ocr and self._ocr.available and (full_rgb is not None or full_jpeg is not None):
            if full_rgb is None and full_jpeg is not None:
                with Image.open(io.BytesIO(full_jpeg)) as fimg:
                    if fimg.mode != "RGB":
                        fimg = fimg.convert("RGB")
                    if fimg.width > 640:
                        nh = max(1, int(fimg.height * (640.0 / fimg.width)))
                        fimg = fimg.resize((640, nh), Image.Resampling.BILINEAR)
                    full_rgb = np.asarray(fimg, dtype=np.uint8)
            if full_rgb is not None:
                ocr_boxes = self._ocr.read_frame(full_rgb)
                ocr_cls = classify_screen_ocr(ocr_boxes, is_solo=is_solo)
                if ocr_cls.get("wave") is not None:
                    self._wave_est = max(1, int(ocr_cls["wave"]))
                if ocr_cls.get("screen"):
                    screen = str(ocr_cls["screen"])
                if is_solo and screen in ("shop", "upgrade"):
                    st = parse_stats_panel_ocr(ocr_boxes, x_min=0.74)
                    if st:
                        self._last_stats.update(st)

        if screen == "shop":
            self._shop_visit_seen = True
        elif screen in ("upgrade", "crate"):
            self._shop_visit_seen = False

        focused = _detect_menu_focus(rgb, screen, player_color=self.cfg.player_color)
        info: dict[str, Any] = {
            "menu_screen": screen,
            "focused": f"{focused[0]}:{focused[1]}" if focused is not None else "none",
            "target_slot": None,
            "wave_est": self._wave_est,
            "weapons_est": self._weapons_est,
            "shop_ops": self._shop_ops,
            "coop_cols": int(ocr_cls.get("coop_cols") or self._last_coop_cols),
            "coop_slot": self.cfg.coop_slot,
            "ocr_used": bool(ocr_boxes),
            "cards": [],
        }

        if screen in ("char_select", "weapon_select", "difficulty_select"):
            if not self.cfg.auto_start_run:
                return ([], False, f"{screen}-idle", info)
            if (t0 - self._last_shop_tap_ts) < self.cfg.shop_action_interval_s:
                return ([], False, f"{screen} wait", info)
            self._last_shop_tap_ts = t0
            if screen == "char_select":
                if not is_solo:
                    h_m, w_m, _ = rgb.shape
                    n_c_ch, slot_idx = _resolve_coop_column(rgb, self.cfg, arena_metrics)
                    c0_x = max(0, int(w_m * (0.01 + slot_idx * 0.20)))
                    c1_x = min(w_m, max(c0_x + 1, int(w_m * (0.20 + slot_idx * 0.20))))
                    ck = rgb[
                        int(h_m * 0.20) : max(int(h_m * 0.20) + 1, int(h_m * 0.56)),
                        c0_x:c1_x,
                        :,
                    ].astype(np.int16)
                    if ck.size > 0:
                        cr, cg, cb = ck[:, :, 0], ck[:, :, 1], ck[:, :, 2]
                        if float(((cg > 145) & ((cg - cr) >= 48) & ((cg - cb) >= 48)).mean()) >= 0.020:
                            return ([], False, "coop-char-ready", info)
                    if ocr_boxes and ocr_char_is_target(
                        ocr_boxes,
                        col_x0=0.01 + slot_idx * 0.20,
                        col_x1=0.20 + slot_idx * 0.20,
                    ):
                        return (["A"], True, "char-pick-well-rounded-ocr", info)
                elif ocr_boxes and ocr_char_is_target(ocr_boxes, col_x0=0.15, col_x1=0.65):
                    return (["A"], True, "char-pick-well-rounded-ocr", info)
                if focused is not None and focused[0] == "char_tile":
                    row, col = divmod(focused[1], 16)
                    if row > 0:
                        return (["DPAD_UP"], True, f"char-up r{row}c{col}", info)
                    if col == 1:
                        return (["A"], True, "char-pick-well-rounded", info)
                    btn = "DPAD_RIGHT" if col < 1 else "DPAD_LEFT"
                    return ([btn], True, f"char-nav c{col}->c1", info)
                return (["DPAD_DOWN"], True, "char-seek-grid", info)
            if screen == "weapon_select":
                if not is_solo:
                    h_m, w_m, _ = rgb.shape
                    n_c, slot_idx = _resolve_coop_column(rgb, self.cfg, arena_metrics)
                    if n_c == 2:
                        fx0, fx1 = (0.28, 0.49) if slot_idx == 0 else (0.50, 0.71)
                    else:
                        cw = 0.88 / max(2, n_c)
                        fx0 = 0.06 + slot_idx * cw
                        fx1 = fx0 + cw
                    wx0, wx1 = int(w_m * fx0), max(int(w_m * fx0) + 1, int(w_m * fx1))
                    w_ck = rgb[
                        int(h_m * 0.18) : max(int(h_m * 0.18) + 1, int(h_m * 0.54)),
                        wx0:wx1,
                        :,
                    ].astype(np.int16)
                    if w_ck.size > 0:
                        cr, cg, cb = w_ck[:, :, 0], w_ck[:, :, 1], w_ck[:, :, 2]
                        if float(((cg > 145) & ((cg - cr) >= 48) & ((cg - cb) >= 48)).mean()) >= 0.020:
                            return ([], False, "coop-wpn-ready", info)
                    if ocr_boxes and ocr_weapon_is_target(ocr_boxes, col_x0=fx0, col_x1=fx1):
                        return (["A"], True, "coop-wpn-pick-smg-ocr", info)
                    w_prev = rgb[
                        int(h_m * 0.22) : max(int(h_m * 0.22) + 1, int(h_m * 0.46)),
                        wx0:wx1,
                        :,
                    ].astype(np.int16)
                    if w_prev.size > 0:
                        pr, pg, pb = w_prev[:, :, 0], w_prev[:, :, 1], w_prev[:, :, 2]
                        mag_px = int(
                            ((pr > 85) & (pb > 78) & ((pr + pb - 2 * pg) >= 34) & ((pr - pg) >= 18) & ((pb - pg) >= 12)).sum()
                        )
                        if mag_px >= 2:
                            return (["A"], True, "coop-wpn-pick-ranged", info)
                    return (["DPAD_DOWN"], True, "coop-wpn-seek-smg", info)
                if focused is not None and focused[0] == "weapon_x":
                    pct = focused[1]
                    if 58 <= pct <= 63:
                        return (["A"], True, "weapon-pick-smg", info)
                    btn = "DPAD_RIGHT" if pct < 58 else "DPAD_LEFT"
                    return ([btn], True, f"weapon-nav x{pct}->smg", info)
                return (["DPAD_DOWN"], True, "weapon-seek-row", info)
            # difficulty_select
            if focused is not None and focused[0] == "diff_x":
                pct = focused[1]
                if pct <= 39:
                    return (["A"], True, "diff-pick-d0", info)
                return (["DPAD_LEFT"], True, f"diff-nav x{pct}->d0", info)
            return (["DPAD_DOWN"], True, "diff-seek-d0", info)

        if screen == "pause_in_game":
            if not self.cfg.auto_start_run:
                return ([], False, "pause_in_game-idle", info)
            if (t0 - self._last_shop_tap_ts) < self.cfg.shop_action_interval_s:
                return ([], False, "pause_in_game wait", info)
            self._last_shop_tap_ts = t0
            return (["B"], True, "auto-pause-resume B", info)

        if screen == "run_summary":
            if not self.cfg.auto_start_run:
                return ([], False, "run_summary-idle", info)
            if (t0 - self._last_shop_tap_ts) < self.cfg.shop_action_interval_s:
                return ([], False, "run_summary wait", info)
            self._last_shop_tap_ts = t0
            if self.cfg.summary_action == "new_run":
                if focused is not None and focused[0] == "summary_new_run":
                    return (["A"], True, "summary-new-run A", info)
                if focused is not None and focused[0] == "summary_restart":
                    return (["DPAD_RIGHT"], True, "summary-right-to-new-run", info)
                if focused is not None and focused[0] == "summary_main":
                    return (["DPAD_LEFT"], True, "summary-left-to-new-run", info)
                return (["DPAD_DOWN"], True, "summary-down-to-new-run", info)
            if focused is not None and focused[0] == "summary_restart":
                return (["A"], True, "summary-restart A", info)
            if focused is not None and focused[0] in ("summary_new_run", "summary_main"):
                return (["DPAD_LEFT"], True, "summary-left-to-restart", info)
            return (["DPAD_DOWN"], True, "summary-down-to-restart", info)

        if not self.cfg.auto_shop:
            return ([], False, f"{screen} idle", info)

        if (t0 - self._last_shop_tap_ts) < self.cfg.shop_action_interval_s:
            return ([], False, f"{screen} wait", info)

        if screen == "run_won":
            return ([], False, "run_won-safe", info)

        if screen == "run_over":
            if not (self.cfg.auto_start_run and self.cfg.auto_restart_on_loss):
                return ([], False, "run_over-safe", info)
            if (t0 - self._last_shop_tap_ts) < self.cfg.shop_action_interval_s:
                return ([], False, "run_over wait", info)
            self._last_shop_tap_ts = t0
            return (["A"], True, "auto-restart-lost A", info)

        if screen == "menu_idle":
            return ([], False, "menu_idle-safe", info)

        if screen == "coop_split":
            h, w, _ = rgb.shape
            ocr_n_cols = int(ocr_cls.get("coop_cols") or 0)
            if ocr_n_cols in (2, 3, 4) and self.cfg.coop_players == 0:
                n_cols, col_idx = _resolve_coop_column(
                    rgb, self.cfg, {**arena_metrics, "coop_split_cols": float(ocr_n_cols)}
                )
            else:
                n_cols, col_idx = _resolve_coop_column(rgb, self.cfg, arena_metrics)
            self._last_coop_cols = n_cols
            info["coop_cols"] = n_cols
            info["coop_slot"] = col_idx + 1
            col_w = 1.0 / n_cols
            col_x0 = col_idx * col_w

            if ocr_cls.get("has_recycle_popup") and col_idx in (ocr_cls.get("popup_cols") or []):
                self._last_shop_tap_ts = t0
                return (["B"], True, "coop-popup-cancel-ocr B", info)

            def _cx(f0: float, f1: float) -> tuple[int, int]:
                x0_c = max(0, min(w - 1, int(w * (col_x0 + f0 * col_w))))
                x1_c = max(x0_c + 1, min(w, int(w * (col_x0 + f1 * col_w))))
                return (x0_c, x1_c)

            # 1) If our column shows the neon green Ready checkmark, wait for teammates.
            ckx0, ckx1 = _cx(0.22, 0.78)
            ck = rgb[
                int(h * 0.26) : max(int(h * 0.26) + 1, int(h * 0.62)),
                ckx0:ckx1,
                :,
            ].astype(np.int16)
            if ck.size > 0:
                cr, cg, cb = ck[:, :, 0], ck[:, :, 1], ck[:, :, 2]
                ready_green = float(((cg > 145) & ((cg - cr) >= 48) & ((cg - cb) >= 48)).mean())
                if ready_green >= 0.018:
                    return ([], False, "coop-ready-done", info)

            # 2) If weapon Recycle / Cancel popup is open in our column (covers both pills across 960x540 & cropped VNC), press B.
            px0, px1 = _cx(0.04, 0.48)
            pop = rgb[
                int(h * 0.76) : max(int(h * 0.76) + 1, int(h * 0.92)),
                px0:px1,
                :,
            ].astype(np.int16)
            rside_x0, rside_x1 = _cx(0.72, 0.94)
            rside = rgb[
                int(h * 0.87) : max(int(h * 0.87) + 1, int(h * 0.93)),
                rside_x0:rside_x1,
                :,
            ].astype(np.int16)
            rside_hl = (
                float(_player_ui_highlight_mask(rside, self.cfg.player_color).mean())
                if rside.size > 0
                else 0.0
            )
            if pop.size > 0 and rside_hl < 0.25:
                pm = _player_ui_highlight_mask(pop, self.cfg.player_color)
                if float(pm.mean()) >= 0.06 or float(pm.mean(axis=1).max()) >= 0.25:
                    self._last_shop_tap_ts = t0
                    return (["B"], True, "coop-popup-cancel B", info)

            # 3) If bottom Ready button is highlighted in our column, press A and wait to settle.
            bx0, bx1 = _cx(0.08, 0.92)
            r_btn = rgb[
                int(h * 0.915) : max(int(h * 0.915) + 1, int(h * 0.98)),
                bx0:bx1,
                :,
            ]
            if r_btn.size > 0:
                r_hl = float(_player_ui_highlight_mask(r_btn.astype(np.int16), self.cfg.player_color).mean())
                if r_hl >= 0.08 or _bright_neutral_ratio(r_btn, thresh=140) >= 0.16:
                    self._last_shop_tap_ts = t0 + 0.35
                    return (["A"], True, f"coop-ready(P{col_idx + 1}/{n_cols}) A", info)

            # 4) Distinguish Co-op Shop vs Co-op Level-Up Upgrade inside our column.
            rbar_x0, rbar_x1 = _cx(0.10, 0.90)
            rbar = rgb[
                int(h * 0.89) : max(int(h * 0.89) + 1, int(h * 0.96)),
                rbar_x0:rbar_x1,
            ]
            rr_x0, rr_x1 = _cx(0.66, 0.95)
            rr_pill = rgb[
                int(h * 0.08) : max(int(h * 0.08) + 1, int(h * 0.16)),
                rr_x0:rr_x1,
            ]
            is_coop_shop = (
                (rbar.size > 0 and float(_card_bg_mask(rbar).mean()) >= 0.28)
                or (rr_pill.size > 0 and float(_card_bg_mask(rr_pill).mean()) >= 0.25)
            )

            self._last_shop_tap_ts = t0
            op_idx = self._shop_ops
            self._shop_ops += 1

            if is_coop_shop:
                row_x0, row_x1 = _cx(0.06, 0.94)
                lx0, lx1 = _cx(0.07, 0.58)
                prx0, prx1 = _cx(0.70, 0.94)
                tx0, tx1 = _cx(0.14, 0.65)
                row_affordable: list[bool] = []
                row_score: list[float] = []
                focused_row: int | None = None
                best_hl = 0.0
                for ri in range(4):
                    ry0 = int(h * (0.185 + ri * 0.062))
                    ry1 = max(ry0 + 1, int(h * (0.185 + ri * 0.062 + 0.058)))
                    row_p = rgb[ry0:ry1, row_x0:row_x1]
                    f_hl = (
                        float(_player_ui_highlight_mask(row_p.astype(np.int16), self.cfg.player_color).mean())
                        if row_p.size > 0
                        else 0.0
                    )
                    if f_hl >= 0.06 and f_hl > best_hl:
                        best_hl = f_hl
                        focused_row = ri
                    left_p = rgb[ry0:ry1, lx0:lx1]
                    exists = (
                        left_p.size > 0 and float((left_p.max(axis=2) > 45).mean()) >= 0.04
                    ) or f_hl >= 0.06
                    price_p = rgb[ry0:ry1, prx0:prx1]
                    if price_p.size > 0:
                        pp = price_p.astype(np.int16)
                        red_ratio = float(
                            (
                                (pp[:, :, 0] > 140)
                                & (pp[:, :, 1] < 85)
                                & (pp[:, :, 2] < 85)
                                & ((pp[:, :, 0] - pp[:, :, 1]) >= 65)
                                & ((pp[:, :, 0] - pp[:, :, 2]) >= 65)
                            ).mean()
                        )
                        wht_ratio = _bright_neutral_ratio(price_p, thresh=115)
                    else:
                        red_ratio, wht_ratio = 0.0, 0.0
                    aff = exists and (red_ratio < 0.025) and (wht_ratio >= 0.010 or f_hl >= 0.08)
                    row_affordable.append(aff)
                    title_p = rgb[ry0:ry1, tx0:tx1]
                    tier = _detect_card_rarity(title_p) if title_p.size > 0 else 0
                    row_score.append(float(tier) * 5.0 + (2.0 if ri == focused_row else 0.0))

                info["focused"] = f"coop_row:{focused_row}" if focused_row is not None else "none"

                # Off-class melee weapon tooltip rejection (when weapon_focus == 'ranged')
                if focused_row is not None and self.cfg.weapon_focus == "ranged":
                    ttx0, ttx1 = _cx(0.06, 0.54)
                    tt = rgb[
                        int(h * 0.53) : max(int(h * 0.53) + 1, int(h * 0.80)),
                        ttx0:ttx1,
                    ]
                    if tt.size > 0 and float(_card_bg_mask(tt).mean()) >= 0.40:
                        ti = tt.astype(np.int16)
                        tr, tg, tb = ti[:, :, 0], ti[:, :, 1], ti[:, :, 2]
                        mag_px = int(
                            ((tr > 85) & (tb > 78) & ((tr + tb - 2 * tg) >= 34) & ((tr - tg) >= 18) & ((tb - tg) >= 12)).sum()
                        )
                        grn_px = int(((tg > 55) & ((tg - tr) >= 16) & ((tg - tb) >= 16)).sum())
                        red_px = int(((tr > 75) & (tb < 85) & ((tr - tg) >= 20) & ((tr - tb) >= 28)).sum())
                        wht_rows = 0
                        swht = (tr > 105) & (tg > 105) & (tb > 105) & (np.abs(tr - tg) < 22) & (np.abs(tr - tb) < 22)
                        for bi in range(5):
                            by0_b = int(tt.shape[0] * (0.18 + bi * 0.12))
                            by1_b = max(by0_b + 1, int(tt.shape[0] * (0.18 + (bi + 1) * 0.12)))
                            if int(swht[by0_b:by1_b].sum()) >= 2:
                                wht_rows += 1
                        if wht_rows >= 4 and mag_px == 0 and grn_px <= 2 and red_px <= 2:
                            self._shop_ignored_slots.add(focused_row)

                affordable_rows = [
                    r for r in range(4) if row_affordable[r] and r not in self._shop_ignored_slots
                ]

                on_reroll_pill = False
                reroll_affordable = False
                if rr_pill.size > 0:
                    rr_i = rr_pill.astype(np.int16)
                    on_reroll_pill = (
                        float(_player_ui_highlight_mask(rr_i, self.cfg.player_color).mean()) >= 0.08
                        or _bright_neutral_ratio(rr_pill, thresh=140) >= 0.20
                    )
                    rr_red = float(
                        (
                            (rr_i[:, :, 0] > 140)
                            & (rr_i[:, :, 1] < 85)
                            & (rr_i[:, :, 2] < 85)
                            & ((rr_i[:, :, 0] - rr_i[:, :, 1]) >= 65)
                            & ((rr_i[:, :, 0] - rr_i[:, :, 2]) >= 65)
                        ).mean()
                    )
                    reroll_affordable = rr_red < 0.025

                # Detect owned weapon/item tray focus so we never press A and open Recycle popup
                wx0, wx1 = _cx(0.04, 0.92)
                wpn_tray = rgb[
                    int(h * 0.44) : max(int(h * 0.44) + 1, int(h * 0.56)),
                    wx0:wx1,
                ].astype(np.int16)
                on_wpn_or_item_tray = False
                if wpn_tray.size > 0:
                    wm = _player_ui_highlight_mask(wpn_tray, self.cfg.player_color)
                    cw_cell = max(1, wm.shape[1] // 6)
                    max_cell = max(
                        float(wm[:, ci * cw_cell : (ci + 1) * cw_cell].mean()) for ci in range(6)
                    )
                    on_wpn_or_item_tray = max_cell >= 0.04
                if not on_wpn_or_item_tray:
                    itm_tray = rgb[
                        int(h * 0.56) : max(int(h * 0.56) + 1, int(h * 0.75)),
                        wx0:wx1,
                    ].astype(np.int16)
                    if itm_tray.size > 0:
                        on_wpn_or_item_tray = (
                            float(_player_ui_highlight_mask(itm_tray, self.cfg.player_color).mean()) >= 0.015
                        )

                if on_wpn_or_item_tray:
                    if affordable_rows and op_idx < 14:
                        return (["DPAD_UP"], True, "coop-up-from-wpn", info)
                    return (["DPAD_DOWN"], True, "coop-down-from-wpn", info)
                if on_reroll_pill:
                    if affordable_rows and op_idx < 14:
                        return (["DPAD_DOWN"], True, "coop-down-from-reroll", info)
                    if self._shop_rerolls < 2 and op_idx < 12 and reroll_affordable:
                        self._shop_rerolls += 1
                        return (["A"], True, "coop-reroll A", info)
                    return (["DPAD_DOWN"], True, "coop-down-to-ready", info)
                if focused_row is not None and op_idx < 14:
                    if focused_row in affordable_rows:
                        att = self._shop_buy_attempts.get(focused_row, 0) + 1
                        self._shop_buy_attempts[focused_row] = att
                        if att > 3:
                            self._shop_ignored_slots.add(focused_row)
                            return (["DPAD_DOWN"], True, "coop-skip-stuck-row", info)
                        info["target_slot"] = focused_row
                        return (["A"], True, f"coop-buy R{focused_row}", info)
                    if affordable_rows:
                        target_r = max(affordable_rows, key=lambda r: (row_score[r], -abs(r - focused_row)))
                        info["target_slot"] = target_r
                        btn = "DPAD_DOWN" if target_r > focused_row else "DPAD_UP"
                        return ([btn], True, f"coop-nav R{focused_row}->R{target_r}", info)
                    return (["DPAD_DOWN"], True, "coop-down-to-ready", info)
                if op_idx < 4 and affordable_rows:
                    return (["DPAD_DOWN"], True, "coop-seek-row", info)
                return (["DPAD_DOWN"], True, "coop-down-to-ready", info)

            # Co-op Level-Up Upgrade screen: alternate selecting card and stepping down
            if op_idx < 8 and (op_idx % 2 == 0):
                return (["A"], True, "coop-upg A", info)
            return (["DPAD_DOWN"], True, "coop-down-to-ready", info)

        if screen in ("bright_generic", "xbox_confirm"):
            self._last_shop_tap_ts = t0
            return (["A"], True, f"auto-{screen} A", info)

        if screen == "crate":
            if focused == self._shop_last_focus and focused is not None:
                self._shop_focus_stuck_count += 1
            else:
                self._shop_focus_stuck_count = 0
            self._shop_last_focus = focused
            if focused is not None and focused[0] == "crate_recycle":
                self._last_shop_tap_ts = t0
                return (["DPAD_UP"], True, "crate-up-to-take", info)
            if focused is not None and focused[0] == "crate_stats":
                btn = (
                    "DPAD_DOWN"
                    if (self._shop_focus_stuck_count > 0 and self._shop_focus_stuck_count % 4 == 3)
                    else "DPAD_LEFT"
                )
                self._last_shop_tap_ts = t0
                return ([btn], True, f"crate-{btn.lower()}-to-take", info)
            self._last_shop_tap_ts = t0
            return (["A"], True, "crate-take", info)

        if screen == "upgrade":
            foc_slot = focused[1] if (focused is not None and focused[0] == "upgrade_slot") else None
            cards = _score_upgrade_cards(
                rgb,
                wave_est=self._wave_est,
                lowest_hp=self._lowest_wave_hp,
                focused_slot=foc_slot,
            )
            if ocr_boxes:
                weights = BrotatoBuildBrain.compute_stat_weights(
                    self._last_stats, self._wave_est, weapon_focus=self.cfg.weapon_focus
                )
                ocr_upg_hits = 0
                for c in cards:
                    if not c["exists"]:
                        continue
                    fx0, fx1 = _CARD_SLOTS[int(c["slot"])]
                    cboxes = [b for b in ocr_boxes if fx0 <= b.cx <= fx1 and 0.30 <= b.cy <= 0.62]
                    if cboxes:
                        ocr_upg_hits += 1
                        res = BrotatoBuildBrain.score_card_ocr(
                            cboxes,
                            weights=weights,
                            wave=self._wave_est,
                            weapons_filled=self._weapons_est,
                            weapon_focus=self.cfg.weapon_focus,
                            tier=int(c["tier"]),
                            is_upgrade=True,
                        )
                        c["score"] = round(res["score"] + (0.15 if c["slot"] == foc_slot else 0.0), 2)
                        c["name"] = res["name"]
                        c["reason"] = res["reason"]
                if ocr_upg_hits > 0:
                    info["cards_summary"] = " ".join(
                        f"S{c['slot']}:{c.get('name', 'UPG')}({c['score']})" for c in cards if c["exists"]
                    )
            info["cards"] = cards
            valid = [c for c in cards if c["exists"]]
            if not valid:
                return ([], False, "upgrade-no-cards", info)
            best = max(valid, key=lambda c: c["score"])
            target_slot = int(best["slot"])
            info["target_slot"] = target_slot

            if focused is not None:
                self._shop_no_focus_ticks = 0
                if focused[0] == "upgrade_slot":
                    cur = focused[1]
                    if cur == target_slot:
                        self._last_shop_tap_ts = t0
                        return (["A"], True, f"upgrade-pick S{target_slot}", info)
                    btn = "DPAD_RIGHT" if target_slot > cur else "DPAD_LEFT"
                    self._last_shop_tap_ts = t0
                    return ([btn], True, f"upgrade-nav S{cur}->S{target_slot}", info)
                if focused[0] == "upgrade_reroll":
                    self._last_shop_tap_ts = t0
                    return (["DPAD_UP"], True, "upgrade-up-from-reroll", info)
                if focused[0] == "upgrade_stats":
                    self._last_shop_tap_ts = t0
                    return (["DPAD_LEFT"], True, "upgrade-left-from-stats", info)

            self._shop_no_focus_ticks += 1
            if self._shop_no_focus_ticks >= 3:
                btn = "DPAD_LEFT" if (self._shop_no_focus_ticks % 2 == 1) else "DPAD_RIGHT"
                self._last_shop_tap_ts = t0
                return ([btn], True, "upgrade-seek-focus", info)
            return ([], False, "upgrade-wait-focus", info)

        # screen == "shop"
        if focused == self._shop_last_focus and focused is not None:
            self._shop_focus_stuck_count += 1
        else:
            self._shop_focus_stuck_count = 0
        self._shop_last_focus = focused

        if ocr_cls.get("has_recycle_popup") or (focused is not None and focused[0] == "popup"):
            self._last_shop_tap_ts = t0
            return (["B"], True, "shop-cancel-popup", info)

        if focused is not None and focused[0] == "shop_inventory" and self._shop_focus_stuck_count >= 3:
            self._shop_focus_stuck_count = 0
            self._last_shop_tap_ts = t0
            return (["B"], True, "shop-escape-inv-b", info)

        if is_solo:
            est_w = _estimate_weapon_slots(rgb)
            self._weapons_est = max(self._weapons_est, est_w)
        info["weapons_est"] = self._weapons_est

        if full_rgb is None and full_jpeg is not None:
            with Image.open(io.BytesIO(full_jpeg)) as fimg:
                full_rgb = np.asarray(fimg.convert("RGB"), dtype=np.uint8)

        is_arming = (self._wave_est <= 5) and (self._weapons_est < 6)
        cards = _score_shop_cards(
            rgb,
            wave_est=self._wave_est,
            weapons_filled=self._weapons_est,
            ignored_slots=self._shop_ignored_slots,
            weapon_focus=self.cfg.weapon_focus,
            full_rgb=full_rgb,
        )
        ocr_card_hits = 0
        if ocr_boxes:
            weights = BrotatoBuildBrain.compute_stat_weights(
                self._last_stats, self._wave_est, weapon_focus=self.cfg.weapon_focus
            )
            for c in cards:
                if not c["exists"]:
                    continue
                fx0, fx1 = _SHOP_SLOTS[int(c["slot"])]
                cboxes = [b for b in ocr_boxes if fx0 <= b.cx <= fx1 and 0.14 <= b.cy <= 0.50]
                if not cboxes:
                    continue
                ocr_card_hits += 1
                res = BrotatoBuildBrain.score_card_ocr(
                    cboxes,
                    weights=weights,
                    wave=self._wave_est,
                    weapons_filled=self._weapons_est,
                    weapon_focus=self.cfg.weapon_focus,
                    tier=int(c["tier"]),
                    is_upgrade=False,
                )
                c["is_weapon"] = res["kind"] == "WPN"
                c["name"] = res["name"]
                c["reason"] = res["reason"]
                if c["affordable"] and c["slot"] not in self._shop_ignored_slots:
                    c["score"] = res["score"]
                else:
                    c["score"] = -1e9
        info["cards"] = cards
        if ocr_card_hits > 0:
            info["cards_summary"] = " ".join(
                f"S{c['slot']}:{c.get('name', '?')}({'WPN' if c['is_weapon'] else 'ITM'}={'NA' if not c['affordable'] else c['score']})"
                for c in cards
                if c["exists"]
            )
        else:
            info["cards_summary"] = " ".join(
                f"S{c['slot']}:{'WPN' if c['is_weapon'] else 'ITM'}={'NA' if not c['affordable'] else c['score']}"
                for c in cards
                if c["exists"]
            )

        best_card = None
        if self._shop_ops < 24:
            buyable = [c for c in cards if c["exists"] and c["affordable"] and c["slot"] not in self._shop_ignored_slots and c["score"] >= 5.5]
            if buyable:
                best_card = max(buyable, key=lambda c: c["score"])

        # Wealth-aware full-run multi-rerolling when shop shows skippable affordable cards (or empty tray)
        h, w, _ = rgb.shape
        reroll_patch = rgb[
            int(h * 0.02) : max(int(h * 0.02) + 1, int(h * 0.10)),
            int(w * 0.55) : max(int(w * 0.55) + 1, int(w * 0.77)),
        ]
        rr = reroll_patch[:, :, 0].astype(np.int16)
        rg = reroll_patch[:, :, 1].astype(np.int16)
        rb = reroll_patch[:, :, 2].astype(np.int16)
        reroll_btn_visible = float((reroll_patch.max(axis=2) > 110).mean()) >= 0.03
        reroll_affordable = reroll_btn_visible and (
            int(((rr > 95) & ((rr - rg) >= 28) & ((rr - rb) >= 28)).sum()) < 4
        )
        existing_cards = sum(1 for c in cards if c["exists"])
        has_any_affordable = any(c["exists"] and c["affordable"] for c in cards)
        max_rerolls = 4 if self._wave_est <= 5 else 6
        want_reroll = (
            self._shop_ops < 22
            and self._shop_rerolls < max_rerolls
            and self._shop_reroll_seek_ticks < 4
            and best_card is None
            and reroll_affordable
            and (existing_cards == 0 or has_any_affordable)
        )

        if want_reroll:
            self._shop_rerolls += 1
            self._shop_ops += 1
            self._shop_reroll_seek_ticks = 0
            self._shop_ignored_slots.clear()
            self._shop_buy_attempts.clear()
            self._last_shop_tap_ts = t0
            return (["Y"], True, "shop-reroll Y", info)

        if best_card is not None:
            target_slot = int(best_card["slot"])
            info["target_slot"] = target_slot
            if focused is not None:
                self._shop_no_focus_ticks = 0
                kind, cur = focused
                if kind == "shop_buy":
                    if cur == target_slot:
                        attempts = self._shop_buy_attempts.get(target_slot, 0)
                        if attempts >= 2:
                            self._shop_ignored_slots.add(target_slot)
                            return ([], False, f"shop-ignore-stuck S{target_slot}", info)
                        self._shop_buy_attempts[target_slot] = attempts + 1
                        self._shop_ops += 1
                        if best_card["is_weapon"]:
                            self._weapons_est = min(6, self._weapons_est + 1)
                        self._last_shop_tap_ts = t0
                        kind_tag = "WPN" if best_card["is_weapon"] else "ITM"
                        return (["A"], True, f"shop-buy-{kind_tag} S{target_slot}", info)
                    btn = "DPAD_RIGHT" if target_slot > cur else "DPAD_LEFT"
                    self._last_shop_tap_ts = t0
                    return ([btn], True, f"shop-nav S{cur}->S{target_slot}", info)
                if kind in ("shop_lock", "shop_inventory"):
                    self._last_shop_tap_ts = t0
                    return (["DPAD_UP"], True, "shop-up-to-buy", info)
                if kind == "shop_reroll":
                    self._last_shop_tap_ts = t0
                    return (["DPAD_DOWN"], True, "shop-down-to-buy", info)
                if kind in ("shop_go", "shop_stats"):
                    self._last_shop_tap_ts = t0
                    return (["DPAD_LEFT"], True, "shop-left-to-buy", info)

            self._shop_no_focus_ticks += 1
            if self._shop_no_focus_ticks >= 2:
                self._last_shop_tap_ts = t0
                return (["DPAD_UP"], True, "shop-seek-buy", info)
            return ([], False, "shop-wait-focus", info)

        # Done shopping -> navigate closed-loop to Go (Wave N+1)
        info["target_slot"] = "go"
        if focused is not None:
            self._shop_no_focus_ticks = 0
            kind, cur = focused
            if kind == "shop_go":
                self._last_shop_tap_ts = t0 + 0.55
                return (["A"], True, f"shop-go W{self._wave_est + 1}", info)
            if kind in ("shop_reroll", "shop_stats"):
                self._last_shop_tap_ts = t0
                return (["DPAD_DOWN"], True, "shop-to-go-down", info)
            if kind == "shop_buy":
                btn = "DPAD_RIGHT" if (cur < 3 or self._shop_focus_stuck_count % 2 == 0) else "DPAD_DOWN"
                self._last_shop_tap_ts = t0
                return ([btn], True, f"shop-to-go-{btn.lower()}", info)
            if kind in ("shop_lock", "shop_inventory"):
                btn = "DPAD_RIGHT" if self._shop_focus_stuck_count % 2 == 0 else "DPAD_DOWN"
                self._last_shop_tap_ts = t0
                return ([btn], True, f"shop-to-go-{btn.lower()}", info)

        btn = "DPAD_DOWN" if self._shop_no_focus_ticks % 2 == 0 else "DPAD_RIGHT"
        self._shop_no_focus_ticks += 1
        self._last_shop_tap_ts = t0
        return ([btn], True, f"shop-seek-go-{btn.lower()}", info)

    def _parse_callout_modifiers(
        self, order: str | None
    ) -> tuple[float, float, tuple[float, float]]:
        """Translate human live callouts into multipliers and IMAGE-coord bias (+y = DOWN)."""
        if not order:
            return (1.0, 1.0, (0.0, 0.0))

        text = order.lower()
        danger_mult = 1.0
        loot_mult = 1.0
        bias_x, bias_y = 0.0, 0.0

        if any(k in text for k in ("保守", "躲", "小心", "别死", "safe", "dodge", "careful")):
            danger_mult = 1.65
            loot_mult = 0.25
        if any(k in text for k in ("贪", "吃材料", "捡", "发育", "loot", "greed", "collect")):
            loot_mult = 2.2
            danger_mult = 0.85
        if any(k in text for k in ("往左", "左边", "去左", "left")):
            bias_x -= 1.2
        if any(k in text for k in ("往右", "右边", "去右", "right")):
            bias_x += 1.2
        if any(k in text for k in ("往上", "上面", "去上", "up", "top")):
            bias_y -= 1.2  # image -y is UP
        if any(k in text for k in ("往下", "下面", "去下", "down", "bottom")):
            bias_y += 1.2  # image +y is DOWN
        if any(k in text for k in ("中间", "回来", "center", "middle")):
            bias_x += (0.5 - self._self_pos[0]) * 2.5
            bias_y += (0.5 - self._self_pos[1]) * 2.5

        return (danger_mult, loot_mult, (bias_x, bias_y))

    def _choose_direction(
        self,
        *,
        origin: tuple[float, float],
        bounds: tuple[float, float, float, float, tuple[bool, bool, bool, bool]],
        dangers: list[_TrackedBlob],
        enemies: list[_TrackedBlob],
        loots: list[_Blob],
        mate_pos_px: tuple[float, float] | None = None,
        mate_positions_px: list[tuple[float, float]] | None = None,
        health: float,
        earliest: float,
        danger_mult: float,
        loot_mult: float,
        bias_img: tuple[float, float],
        dt: float,
        virtual_w: float,
    ) -> tuple[
        tuple[float, float],  # chosen unit dir (image coords)
        float,  # danger_level
        bool,  # urgent
        str,  # tactic
        np.ndarray,  # options (K, 2)
        np.ndarray,  # unsafe mask (K,)
        np.ndarray,  # rejected mask (K,)
        tuple[float, float] | None,  # primary loot goal (virtual px)
        int,  # safe_count
    ]:
        ox, oy = origin
        min_x, max_x, min_y, max_y, (vis_l, vis_r, vis_t, vis_b) = bounds
        speed = self.cfg.player_speed_px
        is_solo = self.cfg.player_color == "solo"
        fragile = health < 0.38 or (time.monotonic() < self._invuln_until_ts and health < 0.65)
        self_pad = 40.0 + (5.0 if fragile else 0.0)

        # 1) Gather crowd & directional pressure (arena.gd:508-534)
        pressure_x, pressure_y = 0.0, 0.0
        nearby = 0
        pack_pts: list[tuple[float, float]] = []
        chasers: list[tuple[float, float, float, float, float]] = []
        enemy_future_pts: list[tuple[float, float]] = []

        for e in enemies:
            dx = e.x - ox
            dy = e.y - oy
            d = math.hypot(dx, dy)
            if d < 520.0:
                nearby += 1
                inv = 1.0 / max(d, 1.0)
                w_p = 1.0 - d / 520.0
                pressure_x -= dx * inv * w_p
                pressure_y -= dy * inv * w_p
            if d < 760.0:
                vlen = math.hypot(e.vx, e.vy)
                cv = min(1.0, 350.0 / max(vlen, 1.0)) if vlen > 0 else 0.0
                pack_pts.append((e.x + e.vx * cv * 0.38, e.y + e.vy * cv * 0.38))
            if d < 460.0:
                enemy_future_pts.append((e.x + e.vx * 0.22, e.y + e.vy * 0.22))
            if d < 440.0:
                vlen = math.hypot(e.vx, e.vy)
                if vlen > speed * 0.50:
                    closing = -(dx * e.vx + dy * e.vy)
                    if closing > 0.0:
                        chasers.append((dx, dy, e.vx, e.vy, e.radius + self_pad + 6.0))

        for t in dangers:
            dx = t.x - ox
            dy = t.y - oy
            d = math.hypot(dx, dy)
            if d < 520.0:
                nearby += 1
                inv = 1.0 / max(d, 1.0)
                w_p = (1.0 - d / 520.0) * 1.4
                pressure_x -= dx * inv * w_p
                pressure_y -= dy * inv * w_p

        crowded = min(1.0, nearby / 10.0)
        surrounded = nearby >= 10
        p_len = math.hypot(pressure_x, pressure_y)
        p_nx = pressure_x / p_len if p_len > 1e-4 else 0.0
        p_ny = pressure_y / p_len if p_len > 1e-4 else 0.0
        retreat_mag = (crowded * 25.0 + max(0.0, 0.6 - health) * 32.0) * danger_mult
        retreat_x = p_nx * retreat_mag
        retreat_y = p_ny * retreat_mag

        # 2) Margin, wall-projected retreat & persistent tangential orbit (arena.gd:386-394, 592-597)
        margin = min(ox - min_x, max_x - ox, oy - min_y, max_y - oy)
        out_x, out_y = 0.0, 0.0
        if is_solo:
            if vis_l and (ox - min_x) < 460.0:
                out_x -= 1.0 - (ox - min_x) / 460.0
            if vis_r and (max_x - ox) < 460.0:
                out_x += 1.0 - (max_x - ox) / 460.0
            if vis_t and (oy - min_y) < 460.0:
                out_y -= 1.0 - (oy - min_y) / 460.0
            if vis_b and (max_y - oy) < 460.0:
                out_y += 1.0 - (max_y - oy) / 460.0
        else:
            cx_a = (min_x + max_x) * 0.5
            cy_a = (min_y + max_y) * 0.5
            out_x = ox - cx_a
            out_y = oy - cy_a

        out_len = math.hypot(out_x, out_y)
        if out_len > 1e-4:
            out_nx, out_ny = out_x / out_len, out_y / out_len
        else:
            out_nx, out_ny = 0.0, 0.0

        sweep = crowded * max(0.0, min(1.0, (440.0 - margin) / 240.0))
        out_dot = max(0.0, retreat_x * out_nx + retreat_y * out_ny)
        retreat_x -= out_nx * out_dot * sweep
        retreat_y -= out_ny * out_dot * sweep

        # Persistent orbit heading around visible wall / arena center
        if nearby < 6:
            self._orbit_latched = False
            self._orbit_dir = 1 if self.cfg.kite_direction >= 0 else -1

        if out_len > 25.0:
            tang_x, tang_y = -out_ny, out_nx
            if nearby >= 6 and not self._orbit_latched:
                ldx, ldy = self._last_dir
                if (tang_x * ldx + tang_y * ldy) < -0.3:
                    self._orbit_dir = -1
                else:
                    self._orbit_dir = 1
                self._orbit_latched = True
            tang_x *= self._orbit_dir
            tang_y *= self._orbit_dir
            inward = max(0.0, min(0.85, (260.0 - margin) / 260.0)) if margin < 260.0 else 0.0
            tx = tang_x - out_nx * inward
            ty = tang_y - out_ny * inward
            tl = math.hypot(tx, ty)
            tang_x, tang_y = (tx / tl, ty / tl) if tl > 1e-4 else (tang_x, tang_y)
        elif self.cfg.kite_swirl > 0.0:
            self._orbit_angle += dt * 0.45 * self._orbit_dir
            tang_x = math.cos(self._orbit_angle)
            tang_y = math.sin(self._orbit_angle)
        else:
            tang_x, tang_y = 0.0, 0.0

        # 3) Loot clustering (118px cells) + candidate list (17 base + optional direct loot vector)
        loot_range = max(320.0, self.cfg.loot_radius * VIRTUAL_H)
        goal, route = _cluster_loot(loots, ox, oy, cell_px=118.0, loot_range_px=loot_range)
        if goal is not None:
            gdx = goal[0] - ox
            gdy = goal[1] - oy
            glen = math.hypot(gdx, gdy)
            if glen > 25.0:
                options = np.vstack(
                    [_BASE_DIRECTIONS, np.array([[gdx / glen, gdy / glen]], dtype=np.float32)]
                )
            else:
                options = _BASE_DIRECTIONS
        else:
            options = _BASE_DIRECTIONS

        k_cnt = options.shape[0]
        is_stop = (options[:, 0] == 0.0) & (options[:, 1] == 0.0)
        vx = options[:, 0] * speed
        vy = options[:, 1] * speed
        vs = np.stack([vx, vy], axis=1)  # (K, 2)

        # 4) Hard wall rejection & corner cost (arena.gd:616-631)
        dest_x = ox + vx * 0.46
        dest_y = oy + vy * 0.46
        dx_wall = np.minimum(dest_x - min_x, max_x - dest_x)
        dy_wall = np.minimum(dest_y - min_y, max_y - dest_y)
        edge = np.minimum(dx_wall, dy_wall)
        max_axis = np.maximum(dx_wall, dy_wall)

        rejected = (edge < min(34.0, margin)) & (~is_stop)
        wall_scale = (self.cfg.wall_weight / 2.2) * (1.35 if nearby >= 4 else 1.0) * (1.25 if health < 0.50 else 1.0)
        wall_cost = (
            np.maximum(0.0, 260.0 - edge) * 0.32
            + np.maximum(0.0, 410.0 - max_axis) * 0.55
        ) * wall_scale

        # Base continuity, wall, retreat & tangential orbit score
        ldx, ldy = self._last_dir
        scores = (
            (options[:, 0] * ldx + options[:, 1] * ldy) * 12.0
            - wall_cost
            + (options[:, 0] * retreat_x + options[:, 1] * retreat_y)
            + (options[:, 0] * tang_x + options[:, 1] * tang_y)
            * (self.cfg.kite_swirl / 0.35)
            * (8.0 + 21.0 * crowded + 26.0 * sweep)
        )

        # Slightly discourage standing still in combat when moving options exist
        scores = np.where(is_stop, scores - (8.0 + crowded * 35.0), scores)

        # Corner escape boost during post-hit protection
        if margin < 100.0 and earliest > 0.10:
            scores += np.minimum(240.0, np.maximum(0.0, edge)) * 0.62

        # 5) Escape lane & dead-end cost (arena.gd:364-382, 635-642)
        fwd_x = ox + vx * 0.68
        fwd_y = oy + vy * 0.68
        lane_x = np.clip(fwd_x, min_x + 32.0, max_x - 32.0)
        lane_y = np.clip(fwd_y, min_y + 32.0, max_y - 32.0)
        if pack_pts and (surrounded or nearby >= 4):
            pack_arr = np.array(pack_pts, dtype=np.float32)  # (P, 2)
            ld_dx = lane_x[:, None] - pack_arr[None, :, 0]
            ld_dy = lane_y[:, None] - pack_arr[None, :, 1]
            ld_mat = np.sqrt(ld_dx * ld_dx + ld_dy * ld_dy)
            scores -= np.maximum(0.0, 255.0 - ld_mat).sum(axis=1) * 0.065
        else:
            pack_arr = None

        if surrounded:
            wall_pen = np.sqrt((lane_x - fwd_x) ** 2 + (lane_y - fwd_y) ** 2) * 1.15
            turn_x = ox + vx * 0.32
            turn_y = oy + vy * 0.32
            blocked = np.zeros(k_cnt, dtype=np.float32)
            if pack_arr is not None:
                g2 = (turn_x[:, None] - pack_arr[None, :, 0]) ** 2 + (
                    turn_y[:, None] - pack_arr[None, :, 1]
                ) ** 2
                blocked = np.minimum(
                    12.0, np.where(g2 < 32400.0, 1.0 - g2 / 32400.0, 0.0).sum(axis=1)
                )
            rev_pen = np.maximum(0.0, -(options[:, 0] * ldx + options[:, 1] * ldy)) * 78.0
            stop_pen = np.where(is_stop, 180.0, 0.0)
            prot_mult = 34.0 if earliest > 0.10 else 18.0
            scores -= wall_pen + blocked * prot_mult + rev_pen + stop_pen
            scores += (options[:, 0] * tang_x + options[:, 1] * tang_y) * (85.0 + 95.0 * sweep)
            scores -= np.maximum(0.0, 280.0 - edge) * 0.60

        # 6) Vectorized 2D Continuous-CPA Danger Forecast (arena.gd:306-315, 716-737)
        t_px: list[float] = []
        t_py: list[float] = []
        t_vx: list[float] = []
        t_vy: list[float] = []
        t_rad: list[float] = []
        t_scale: list[float] = []

        d_scale = (self.cfg.danger_weight / 2.8) * danger_mult
        e_scale = (self.cfg.enemy_weight / 1.6) * danger_mult

        for t in dangers:
            t_px.append(t.x)
            t_py.append(t.y)
            t_vx.append(t.vx)
            t_vy.append(t.vy)
            t_rad.append(t.radius + self_pad + 18.0)
            t_scale.append(d_scale)
        for e in enemies:
            t_px.append(e.x)
            t_py.append(e.y)
            t_vx.append(e.vx)
            t_vy.append(e.vy)
            t_rad.append(e.radius + self_pad + 6.0)
            t_scale.append(e_scale)

        worst = np.zeros(k_cnt, dtype=np.float32)
        total = np.zeros(k_cnt, dtype=np.float32)
        unsafe = np.zeros(k_cnt, dtype=bool)
        if t_px:
            px_arr = np.array(t_px, dtype=np.float32)
            py_arr = np.array(t_py, dtype=np.float32)
            pvx_arr = np.array(t_vx, dtype=np.float32)
            pvy_arr = np.array(t_vy, dtype=np.float32)
            rad_arr = np.array(t_rad, dtype=np.float32)
            scl_arr = np.array(t_scale, dtype=np.float32)

            rel_x = px_arr[None, :] - ox
            rel_y = py_arr[None, :] - oy
            rvx = pvx_arr[None, :] - vx[:, None]
            rvy = pvy_arr[None, :] - vy[:, None]
            vv = np.maximum(1.0, rvx * rvx + rvy * rvy)
            tcpa = np.clip(-(rel_x * rvx + rel_y * rvy) / vv, earliest, 0.52)
            cx_c = rel_x + rvx * tcpa
            cy_c = rel_y + rvy * tcpa
            gap = np.sqrt(cx_c * cx_c + cy_c * cy_c) - rad_arr[None, :]

            severity = np.where(
                gap < 0.0,
                300.0 - gap * 4.0,
                np.maximum(0.0, (85.0 - gap) * 0.40),
            )
            urgency = np.where(tcpa < 0.16, 2.4, 1.0)
            time_decay = np.maximum(0.15, 1.18 - tcpa * 1.82)
            risk = np.where(
                gap > 85.0,
                0.0,
                severity * time_decay * urgency * scl_arr[None, :],
            )

            worst = risk.max(axis=1)
            total = risk.sum(axis=1)
            if surrounded:
                total = np.where(total > 650.0, 650.0 + (total - 650.0) * 0.28, total)
            scores -= total + worst * 1.45
            veto_thresh = 230.0 if fragile else 520.0
            unsafe = worst > veto_thresh

        # 7) Homing chaser 3-step pursuit forecast (arena.gd:738-745)
        if chasers:
            for cdx, cdy, cvx, cvy, crad in chasers:
                rx = cdx + (cvx - vx) * 0.12
                ry = cdy + (cvy - vy) * 0.12
                step_len = math.hypot(cvx, cvy) * 0.11
                for i in range(3):
                    rlen = np.sqrt(rx * rx + ry * ry)
                    move = np.where(rlen > 1e-4, np.minimum(step_len, rlen) / np.maximum(rlen, 1e-4), 0.0)
                    rx = rx * (1.0 - move) - vx * 0.11
                    ry = ry * (1.0 - move) - vy * 0.11
                    clearance = np.sqrt(rx * rx + ry * ry) - crad
                    if earliest <= 0.23 + i * 0.11:
                        scores -= np.maximum(0.0, 72.0 - clearance) * (0.46 - 0.13 * i)

        # 8) Firing-range sweet-spot coverage (strictly subordinate to survival, arena.gd:781-797)
        if enemy_future_pts and not fragile:
            ef = np.array(enemy_future_pts, dtype=np.float32)
            fx_pos = ox + vx * 0.32
            fy_pos = oy + vy * 0.32
            dx_ef = fx_pos[:, None] - ef[None, :, 0]
            dy_ef = fy_pos[:, None] - ef[None, :, 1]
            d2_ef = dx_ef * dx_ef + dy_ef * dy_ef
            hits = np.minimum(5, (d2_ef < 129600.0).sum(axis=1))
            shooting_val = max(0.35, min(1.0, health * 2.0))
            scores += np.where(hits > 0, (16.0 + hits * 4.0) * shooting_val * 0.35, 0.0)

            nearest_d = np.sqrt(d2_ef.min(axis=1))
            preferred = 240.0 + 70.0 * (1.0 - health)
            scores -= np.abs(preferred - nearest_d) * (0.125 * (1.0 - 0.65 * crowded))

        # 9) Loot segment-crossing pickup & route scoring (arena.gd:430-455)
        if health < 0.55 or nearby >= 6:
            loot_scale = 0.0
        else:
            loot_scale = (self.cfg.loot_weight / 1.0) * loot_mult * (1.0 - 0.85 * crowded)
        if goal is not None and loot_scale > 0.01:
            tw_x = goal[0] - ox
            tw_y = goal[1] - oy
            tw_len = math.hypot(tw_x, tw_y)
            travel = speed * 0.36
            along = np.clip(options[:, 0] * tw_x + options[:, 1] * tw_y, 0.0, travel)
            mx_g = tw_x - options[:, 0] * along
            my_g = tw_y - options[:, 1] * along
            miss = np.sqrt(mx_g * mx_g + my_g * my_g)
            gain = tw_len - miss
            scores += gain * 0.34 * loot_scale
            if route:
                r_arr = np.array(route, dtype=np.float32)  # (R, 3)
                rx_r = r_arr[:, 0]
                ry_r = r_arr[:, 1]
                rw_r = r_arr[:, 2]
                r_travel = speed * 0.40
                al = options[:, 0:1] * rx_r[None, :] + options[:, 1:2] * ry_r[None, :]
                cl = np.clip(al, 0.0, r_travel)
                mx_r = rx_r[None, :] - options[:, 0:1] * cl
                my_r = ry_r[None, :] - options[:, 1:2] * cl
                ms = np.sqrt(mx_r * mx_r + my_r * my_r)
                r_val = np.where(
                    al > 0.0, rw_r[None, :] * np.clip((115.0 - ms) / 55.0, 0.0, 1.0), 0.0
                ).sum(axis=1)
                scores += np.minimum(3.0, r_val) * 10.0 * loot_scale

        # 10) Co-op teammate separation across all teammates (arena.gd:809-811)
        all_mates = mate_positions_px if mate_positions_px is not None else (
            [mate_pos_px] if mate_pos_px is not None else []
        )
        if all_mates and self.cfg.teammate_spacing > 0.0:
            for mx_px, my_px in all_mates:
                dm_x = dest_x - mx_px
                dm_y = dest_y - my_px
                d_mate = np.sqrt(dm_x * dm_x + dm_y * dm_y)
                scores -= np.maximum(0.0, self.cfg.teammate_spacing - d_mate) * 0.09

        # 11) Live human callout directional bias
        bx, by = bias_img
        if abs(bx) > 1e-4 or abs(by) > 1e-4:
            scores += (options[:, 0] * bx + options[:, 1] * by) * 220.0

        # 12) Lexicographic selection (safe non-rejected > non-rejected > any)
        valid_mask = ~rejected
        safe_valid = valid_mask & (~unsafe)
        if bool(safe_valid.any()):
            cand_scores = np.where(safe_valid, scores, -1e18)
            best_idx = int(np.argmax(cand_scores))
        elif bool(valid_mask.any()):
            cand_scores = np.where(valid_mask, scores, -1e18)
            best_idx = int(np.argmax(cand_scores))
        else:
            best_idx = int(np.argmax(scores))

        chosen = (float(options[best_idx, 0]), float(options[best_idx, 1]))
        safe_count = int(safe_valid[:16].sum())
        danger_level = float(worst.max()) / 400.0 if t_px else 0.0
        urgent = bool(unsafe.any()) or danger_level >= 1.2

        if urgent:
            tactic = "evade-cpa"
        elif surrounded:
            tactic = "escape-swarm"
        elif goal is not None and loot_scale > 0.05:
            tactic = "collect-loot"
        else:
            tactic = "kite-orbit"

        return (
            chosen,
            danger_level,
            urgent,
            tactic,
            options,
            unsafe,
            rejected,
            goal,
            safe_count,
        )

    def _render_debug_radar(
        self,
        rgb: np.ndarray,
        *,
        self_pos: tuple[float, float],
        bounds: tuple[float, float, float, float, tuple[bool, bool, bool, bool]],
        dangers: list[_TrackedBlob],
        enemies: list[_TrackedBlob],
        loots: list[_Blob],
        goal: tuple[float, float] | None,
        options: np.ndarray | None,
        unsafe: np.ndarray | None,
        rejected: np.ndarray | None,
        stick: tuple[float, float],
        phase: str,
        danger_level: float,
        health: float,
        safe_count: int,
        virtual_w: float,
        menu_info: dict[str, Any] | None = None,
        mate_positions: list[tuple[float, float]] | None = None,
    ) -> bytes:
        """Render a 320x180 annotated CPA trajectory radar JPEG for the mobile UI."""
        img = Image.fromarray(rgb, mode="RGB").resize((320, 180), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(img)
        w, h = img.size
        vx_to_px = w / max(1.0, virtual_w)
        vy_to_px = h / VIRTUAL_H

        # Draw HUD boundary & detected solo void walls
        top_y = int(self.cfg.hud_top_ratio * h)
        draw.line([(0, top_y), (w, top_y)], fill=(90, 90, 110), width=1)
        min_x, max_x, min_y, max_y, (vis_l, vis_r, vis_t, vis_b) = bounds
        if self.cfg.player_color == "solo":
            if vis_l:
                lx = int(min_x * vx_to_px)
                draw.line([(lx, top_y), (lx, h)], fill=(34, 211, 238), width=2)
            if vis_r:
                rx = int(max_x * vx_to_px)
                draw.line([(rx, top_y), (rx, h)], fill=(34, 211, 238), width=2)
            if vis_t:
                ty = int(min_y * vy_to_px)
                draw.line([(0, ty), (w, ty)], fill=(34, 211, 238), width=2)
            if vis_b:
                by = int(max_y * vy_to_px)
                draw.line([(0, by), (w, by)], fill=(34, 211, 238), width=2)

        sx, sy = int(self_pos[0] * w), int(self_pos[1] * h)

        # Draw 16 candidate direction rays (green=safe, red=vetoed/wall)
        if options is not None and unsafe is not None and rejected is not None:
            for i in range(min(16, options.shape[0])):
                dx, dy = float(options[i, 0]), float(options[i, 1])
                color = (239, 68, 68) if (bool(unsafe[i]) or bool(rejected[i])) else (34, 197, 94)
                ex_r = int(sx + dx * 22)
                ey_r = int(sy + dy * 22)
                draw.line([(sx, sy), (ex_r, ey_r)], fill=color, width=1)

        # Draw dangers + velocity vectors
        for t in dangers:
            px, py = int(t.x * vx_to_px), int(t.y * vy_to_px)
            r_px = max(4, min(14, int(t.radius * vy_to_px)))
            draw.ellipse((px - r_px, py - r_px, px + r_px, py + r_px), outline=(255, 60, 60), width=2)
            if math.hypot(t.vx, t.vy) >= 45.0:
                draw.line(
                    [(px, py), (int(px + t.vx * 0.04), int(py + t.vy * 0.04))],
                    fill=(255, 110, 110),
                    width=2,
                )

        # Draw enemies + velocity vectors
        for e in enemies:
            px, py = int(e.x * vx_to_px), int(e.y * vy_to_px)
            r_px = max(3, min(12, int(e.radius * vy_to_px)))
            draw.rectangle((px - r_px, py - r_px, px + r_px, py + r_px), outline=(255, 165, 0), width=1)
            if math.hypot(e.vx, e.vy) >= 45.0:
                draw.line(
                    [(px, py), (int(px + e.vx * 0.04), int(py + e.vy * 0.04))],
                    fill=(253, 186, 116),
                    width=1,
                )

        # Draw loot drops & primary loot goal crosshair
        for b in loots:
            px, py = int(b.x * vx_to_px), int(b.y * vy_to_px)
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), outline=(74, 222, 128), width=1)
        if goal is not None:
            gx, gy = int(goal[0] * vx_to_px), int(goal[1] * vy_to_px)
            draw.line([(gx - 5, gy), (gx + 5, gy)], fill=(190, 242, 100), width=1)
            draw.line([(gx, gy - 5), (gx, gy + 5)], fill=(190, 242, 100), width=1)

        # Draw detected co-op teammates
        if mate_positions:
            for mx_n, my_n in mate_positions:
                mx_p, my_p = int(mx_n * w), int(my_n * h)
                draw.ellipse((mx_p - 5, my_p - 5, mx_p + 5, my_p + 5), outline=(168, 85, 247), width=2)

        # Draw tracked self & bold winning steering vector
        draw.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), outline=(56, 189, 248), width=2)
        draw.line([(sx, sy), (int(sx + stick[0] * 34), int(sy - stick[1] * 34))], fill=(250, 204, 21), width=3)

        # Draw menu slot overlay (auto-upgrade / auto-shop debug view)
        if phase == "shop" and menu_info is not None:
            mscreen = str(menu_info.get("menu_screen", "menu"))
            target_s = menu_info.get("target_slot")
            focused_str = str(menu_info.get("focused", "none"))
            cards = menu_info.get("cards") or []
            if mscreen == "upgrade":
                by0, by1 = int(0.35 * h), int(0.64 * h)
                slot_tbl = _CARD_SLOTS
            else:
                by0, by1 = int(0.18 * h), int(0.56 * h)
                slot_tbl = _SHOP_SLOTS
            for c in cards:
                s_idx = int(c["slot"])
                fx0, fx1 = slot_tbl[s_idx]
                x0, x1 = int(fx0 * w), int(fx1 * w)
                if s_idx == target_s:
                    col = (34, 197, 94)
                elif focused_str.endswith(f":{s_idx}") and focused_str.startswith(("upgrade_slot", "shop_buy")):
                    col = (56, 189, 248)
                elif not c.get("exists", False):
                    continue
                elif c.get("score", 0.0) < -1e7:
                    col = (239, 68, 68)
                else:
                    col = (148, 163, 184)
                draw.rectangle((x0, by0, x1, by1), outline=col, width=2)
            if mscreen == "shop":
                go_col = (250, 204, 21) if target_s == "go" else (100, 116, 139)
                draw.rectangle((int(0.77 * w), int(0.75 * h), int(0.97 * w), int(0.83 * h)), outline=go_col, width=2)
            mode_tag = "SOLO" if self.cfg.player_color == "solo" else self.cfg.player_color.upper()
            draw.rectangle((4, 4, 314, 21), fill=(10, 14, 24))
            draw.text(
                (7, 6),
                f"{mode_tag} [{mscreen.upper()}] FOC={focused_str} TGT={target_s} W{menu_info.get('wave_est',1)} G{menu_info.get('weapons_est',1)}",
                fill=(226, 232, 240),
            )
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=68)
            return buf.getvalue()

        mode_tag = "SOLO" if self.cfg.player_color == "solo" else self.cfg.player_color.upper()
        draw.rectangle((4, 4, 306, 21), fill=(10, 14, 24))
        draw.text(
            (7, 6),
            f"V3-{mode_tag} [{phase.upper()}] HP={int(health*100)}% SAFE={safe_count}/16 D={danger_level:.1f}",
            fill=(226, 232, 240),
        )

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=68)
        return buf.getvalue()

    async def decide(self, obs: AgentObservation) -> ActionPlan:
        t0 = time.monotonic()
        t_perf = time.perf_counter()
        ocr_calls_start = self._ocr.inference_calls
        ocr_ms_start = self._ocr.total_inference_ms
        dt = max(0.01, min(0.35, t0 - self._last_ts))
        self._last_ts = t0

        # Non-video stream guard (never move on web pages / login modals)
        if obs.current_frame.source != "video_canvas":
            self._reset_combat_state()
            proc_ms = (time.perf_counter() - t_perf) * 1000.0
            self._telemetry = BotTelemetry(
                bot_name="brotato_v3_cpa",
                phase="idle",
                process_ms=round(proc_ms, 2),
                self_pos=self._self_pos,
                stick_vector=(0.0, 0.0),
                note="no-video-stream",
                vision_ms=round(proc_ms, 2),
                decision_ms=0.0,
            )
            return ActionPlan(
                situation="Waiting for Xbox Remote Play video stream",
                tactic="idle-no-video",
                urgent=False,
                actions=[ActionStep(duration_ms=120, note="idle")],
            )

        # 1) Fast JPEG draft decode and NEAREST downsample to analysis grid (192x108)
        target_size = (self.cfg.analysis_width, self.cfg.analysis_height)
        with Image.open(io.BytesIO(obs.current_frame.full_jpeg)) as img:
            img.draft("RGB", target_size)
            if img.mode != "RGB":
                img = img.convert("RGB")
            if img.size != target_size:
                small = img.resize(target_size, Image.Resampling.NEAREST)
            else:
                small = img
            rgb = np.asarray(small, dtype=np.uint8)

        h, w, _ = rgb.shape
        virtual_w = VIRTUAL_H * (w / max(1, h))
        top_px = int(h * self.cfg.hud_top_ratio)
        bottom_px = max(top_px + 1, int(h * (1.0 - self.cfg.hud_bottom_ratio)))

        # 2) Combat arena vs shop / upgrade / pause menu check (stride-4 uint8 fast-path)
        arena_metrics = _analyze_arena_metrics(
            rgb,
            top_px=top_px,
            bottom_px=bottom_px,
            check_coop_split=(self.cfg.player_color != "solo"),
        )
        is_combat = _is_combat_arena(rgb, top_px=top_px, bottom_px=bottom_px, metrics=arena_metrics)
        cached_full_rgb: np.ndarray | None = None
        if (
            is_combat
            and self.cfg.enable_ocr
            and self._ocr.available
            and arena_metrics.get("no_hp_red", 0.0) >= 0.5
            and self._combat_accum_s < 1.5
        ):
            bp_y0, bp_y1 = int(h * 0.02), max(int(h * 0.02) + 1, int(h * 0.105))
            bp_x0, bp_x1 = int(w * 0.015), max(int(w * 0.015) + 1, int(w * 0.145))
            bp_patch = rgb[bp_y0:bp_y1, bp_x0:bp_x1]
            has_back_probe = (
                bp_patch.size > 0
                and float((bp_patch.max(axis=2) < 58).mean()) >= 0.30
                and int((bp_patch.min(axis=2) > 150).sum()) >= 3
            )
            if has_back_probe:
                with Image.open(io.BytesIO(obs.current_frame.full_jpeg)) as fimg:
                    if fimg.mode != "RGB":
                        fimg = fimg.convert("RGB")
                    if fimg.width > 640:
                        nh = max(1, int(fimg.height * (640.0 / fimg.width)))
                        fimg = fimg.resize((640, nh), Image.Resampling.BILINEAR)
                    cached_full_rgb = np.asarray(fimg, dtype=np.uint8)
                probe_boxes = self._ocr.read_frame(cached_full_rgb)
                probe_cls = classify_screen_ocr(probe_boxes, is_solo=(self.cfg.player_color == "solo"))
                if probe_cls.get("screen") is not None:
                    is_combat = False

        if not is_combat:
            if self._combat_accum_s >= 6.0:
                self._wave_est += 1
                self._reset_shop_state()
                self._combat_accum_s = 0.0
            elif self._combat_accum_s >= 3.0:
                self._reset_shop_state()
                self._combat_accum_s = 0.0
            self._reset_combat_state()

            t_menu_start = time.perf_counter()
            buttons, urgent, note, menu_info = self._plan_menu_action(
                rgb,
                t0,
                arena_metrics,
                full_rgb=cached_full_rgb,
                full_jpeg=obs.current_frame.full_jpeg,
            )
            t_menu_end = time.perf_counter()
            menu_vision_ms = (t_menu_start - t_perf) * 1000.0
            menu_decision_ms = (t_menu_end - t_menu_start) * 1000.0
            menu_ocr_ran = self._ocr.inference_calls > ocr_calls_start
            menu_ocr_ms = (
                self._ocr.total_inference_ms - ocr_ms_start if menu_ocr_ran else 0.0
            )

            if self.cfg.render_debug_overlay:
                bounds_idle = (
                    0.0,
                    virtual_w,
                    top_px * VIRTUAL_H / h,
                    bottom_px * VIRTUAL_H / h,
                    (False, False, False, False),
                )
                if self._last_debug_phase != "shop" or bool(buttons):
                    self._debug_force_dirty = True
                self._debug_snapshot = {
                    "rgb": rgb,
                    "self_pos": self._self_pos,
                    "bounds": bounds_idle,
                    "dangers": [],
                    "enemies": [],
                    "loots": [],
                    "goal": None,
                    "options": None,
                    "unsafe": None,
                    "rejected": None,
                    "stick": (0.0, 0.0),
                    "phase": "shop",
                    "danger_level": 0.0,
                    "health": self._health_ratio,
                    "safe_count": 16,
                    "virtual_w": virtual_w,
                    "menu_info": menu_info,
                }

            proc_ms = (time.perf_counter() - t_perf) * 1000.0
            self._telemetry = BotTelemetry(
                bot_name="brotato_v3_cpa",
                phase="shop",
                process_ms=round(proc_ms, 2),
                self_pos=self._self_pos,
                danger_level=0.0,
                threat_count=0,
                loot_count=0,
                stick_vector=(0.0, 0.0),
                note=note,
                vision_ms=round(menu_vision_ms, 3),
                decision_ms=round(menu_decision_ms, 3),
                ocr_inference_ms=round(menu_ocr_ms, 3),
                ocr_inference_ran=menu_ocr_ran,
                extra={
                    "menu_screen": menu_info["menu_screen"],
                    "focused": menu_info["focused"],
                    "target_slot": menu_info["target_slot"],
                    "wave_est": menu_info["wave_est"],
                    "weapons_est": menu_info["weapons_est"],
                    "shop_ops": menu_info["shop_ops"],
                    "coop_cols": menu_info.get("coop_cols", 0),
                    "coop_slot": menu_info.get("coop_slot", 0),
                    "ocr_used": bool(menu_info.get("ocr_used", False)),
                    "cards_summary": menu_info.get("cards_summary", ""),
                },
            )
            step_dur = 90 if buttons else 120
            return ActionPlan(
                situation=f"Menu ({menu_info['menu_screen']}): focus={menu_info['focused']} -> {note}",
                tactic=note,
                urgent=urgent,
                actions=[ActionStep(buttons=buttons, duration_ms=step_dur, note=note)],
            )

        # Returned to combat arena
        if self._combat_accum_s == 0.0:
            self._lowest_wave_hp = 1.0
        self._combat_accum_s += dt
        if self._combat_accum_s >= 3.0 and self._shop_visit_seen:
            self._reset_shop_state()

        # 3) Track self (& all co-op teammates) + detect arena walls & HP
        is_solo = self.cfg.player_color == "solo"
        if is_solo:
            eff_players = 1
            hud_mode = "solo"
        else:
            if self.cfg.coop_players >= 2:
                eff_players = self.cfg.coop_players
            elif self._last_coop_cols >= 3:
                eff_players = self._last_coop_cols
            elif self.cfg.player_color not in ("cyan", "orange", "auto"):
                eff_players = 3
            else:
                eff_players = 2
            hud_mode = "coop34" if eff_players >= 3 else "coop2"
        pred_x = min(0.97, max(0.03, self._self_pos[0] + (self._last_dir[0] * self.cfg.player_speed_px * dt) / max(1.0, virtual_w)))
        pred_y = min(0.96, max(0.13, self._self_pos[1] + (self._last_dir[1] * self.cfg.player_speed_px * dt) / VIRTUAL_H))
        gate = (pred_x, pred_y) if (self._has_lock and self._missed_frames < 5) else None

        # Single-pass ROI void mask & cached static geometry grids (needed before solo top-band guard)
        arena_mask, xx_norm, yy_norm, hud_icon_excl = self._get_static_grids(
            h, w, top_px, bottom_px, hud_mode=hud_mode
        )
        roi = rgb[top_px:bottom_px, :, :]
        r8 = roi[:, :, 0]
        g8 = roi[:, :, 1]
        b8 = roi[:, :, 2]
        mx8 = np.maximum(np.maximum(r8, g8), b8)
        void_roi = (mx8 < 22) | ((g8 < 18) & (mx8 < 58))

        bounds = _detect_arena_bounds(
            rgb,
            is_solo=is_solo,
            top_px=top_px,
            bottom_px=bottom_px,
            virtual_w=virtual_w,
            is_void=void_roi,
        )
        _, _, _, _, (vis_l, vis_r, vis_t, vis_b) = bounds

        if is_solo:
            detected = _detect_solo_potato(
                rgb,
                top_px=top_px,
                bottom_px=bottom_px,
                gate_center=gate,
                gate_radius=0.22,
                allow_top_band=vis_t,
            )
            if detected is not None:
                self._missed_frames = 0
                if not self._has_lock:
                    self._self_pos = detected
                    self._has_lock = True
                else:
                    a = 0.78
                    self._self_pos = (
                        a * detected[0] + (1.0 - a) * pred_x,
                        a * detected[1] + (1.0 - a) * pred_y,
                    )
            else:
                self._missed_frames += 1
                if not self._has_lock:
                    # Fallback when no white sprite exists (e.g. synthetic void-wall tests)
                    self._self_pos = (0.50, 0.50)
                else:
                    if not vis_l and not vis_r:
                        pred_x = 0.85 * pred_x + 0.15 * 0.50
                    if not vis_t and not vis_b:
                        pred_y = 0.85 * pred_y + 0.15 * 0.50
                    self._self_pos = (pred_x, pred_y)
            self._mate_pos = None
            self._mate_positions = []
        else:
            self._bad_lock_zones = [z for z in self._bad_lock_zones if z[2] > t0]
            excl_zones = [(zx, zy) for zx, zy, _ in self._bad_lock_zones]
            detected = _detect_player_ring(
                rgb,
                self.cfg.player_color,
                top_px=top_px,
                bottom_px=bottom_px,
                gate_center=gate,
                gate_radius=0.24,
                exclude_zones=excl_zones if excl_zones else None,
            )
            if detected is not None:
                self._missed_frames = 0
                if not self._has_lock:
                    self._self_pos = detected
                    self._has_lock = True
                else:
                    a = 0.75
                    self._self_pos = (a * detected[0] + (1.0 - a) * pred_x, a * detected[1] + (1.0 - a) * pred_y)
            else:
                self._missed_frames += 1
                self._self_pos = (0.92 * pred_x + 0.08 * 0.50, 0.92 * pred_y + 0.08 * 0.52)

            # Stationary-lock escape: release lock on false static HUD/corner pixels
            if self._has_lock and math.hypot(self._last_dir[0], self._last_dir[1]) > 0.45:
                if (
                    math.hypot(
                        self._self_pos[0] - self._stuck_anchor_pos[0],
                        self._self_pos[1] - self._stuck_anchor_pos[1],
                    )
                    < 0.015
                ):
                    self._stuck_lock_frames += 1
                else:
                    self._stuck_anchor_pos = self._self_pos
                    self._stuck_lock_frames = 0
                if self._stuck_lock_frames >= 10 and (
                    self._self_pos[0] < 0.18
                    or self._self_pos[0] > 0.82
                    or self._self_pos[1] < 0.24
                    or self._self_pos[1] > 0.82
                ):
                    self._bad_lock_zones.append((self._self_pos[0], self._self_pos[1], t0 + 3.0))
                    self._has_lock = False
                    self._stuck_lock_frames = 0
            else:
                self._stuck_lock_frames = 0
                self._stuck_anchor_pos = self._self_pos

            self_c = "orange" if self.cfg.player_color == "auto" else self.cfg.player_color
            if eff_players == 2:
                mate_colors: tuple[PlayerRingColor, ...] = (
                    ("cyan",)
                    if self_c == "orange"
                    else (("orange",) if self_c == "cyan" else ("cyan", "orange"))
                )
            else:
                all_coop_colors: tuple[PlayerRingColor, ...] = (
                    "cyan", "orange", "yellow", "pink", "purple", "green"
                )
                mate_colors = tuple(c for c in all_coop_colors if c != self_c)
            mates: list[tuple[float, float]] = []
            for mc in mate_colors:
                mpos = _detect_player_ring(
                    rgb,
                    mc,
                    top_px=top_px,
                    bottom_px=bottom_px,
                    gate_center=self._mate_last_by_color.get(mc),
                    gate_radius=0.28,
                    require_player_cue=(mc in ("green", "purple", "orange")),
                )
                if mpos is None:
                    continue
                if math.hypot(mpos[0] - self._self_pos[0], mpos[1] - self._self_pos[1]) < 0.03:
                    continue
                mates.append(mpos)
                self._mate_last_by_color[mc] = mpos
            self._mate_positions = mates
            self._mate_pos = mates[0] if mates else None

        sx, sy = self._self_pos
        origin = (sx * virtual_w, sy * VIRTUAL_H)
        mate_positions_px = [
            (mx * virtual_w, my * VIRTUAL_H) for mx, my in self._mate_positions
        ]
        mate_pos_px = mate_positions_px[0] if mate_positions_px else None

        if self.cfg.enable_hp_reader:
            if is_solo:
                hp_corner = "tl"
            elif self.cfg.coop_slot in (1, 2, 3, 4):
                hp_corner = ("tl", "tr", "bl", "br")[self.cfg.coop_slot - 1]
            elif self.cfg.player_color == "cyan":
                hp_corner = "tl"
            elif self.cfg.player_color in ("orange", "auto"):
                hp_corner = "tr"
            else:
                hp_corner = "bl"
            hp_obs = _estimate_health_ratio(rgb, corner=hp_corner)
            if hp_obs is not None:
                self._prev_health_ratio = self._health_ratio
                self._health_ratio = 0.35 * hp_obs + 0.65 * self._health_ratio
                if self._health_ratio < self._lowest_wave_hp:
                    self._lowest_wave_hp = self._health_ratio
                if (self._prev_health_ratio - self._health_ratio) >= 0.05:
                    self._invuln_until_ts = t0 + 0.50
        else:
            self._health_ratio = 1.0

        earliest = 0.12 if t0 < self._invuln_until_ts else 0.035

        # 4) Segment red dangers, enemies & green loot on ROI rows only
        r = r8.astype(np.int16)
        g = g8.astype(np.int16)
        b = b8.astype(np.int16)
        not_void = ~void_roi
        hud_roi = hud_icon_excl[top_px:bottom_px, :]
        xx_roi = xx_norm
        yy_roi = yy_norm[top_px:bottom_px, :]

        if is_solo:
            self_excl = (
                (np.abs(xx_roi - sx) < 0.024)
                & (yy_roi > (sy - 0.036))
                & (yy_roi < (sy + 0.036))
            )
            danger_excl = self_excl | hud_roi
            valid_roi = not_void & (~self_excl) & (~hud_roi)
        else:
            self_excl = (
                (np.abs(xx_roi - sx) < 0.045)
                & (yy_roi > (sy - 0.12))
                & (yy_roi < (sy + 0.05))
            )
            danger_excl = self_excl | hud_roi
            mate_body_excl = np.zeros_like(self_excl)
            for mx, my in self._mate_positions:
                danger_excl = danger_excl | (
                    (np.abs(xx_roi - mx) < 0.045)
                    & (yy_roi > (my - 0.12))
                    & (yy_roi < (my + 0.03))
                )
                mate_body_excl = mate_body_excl | (
                    (np.abs(xx_roi - mx) < 0.042)
                    & (yy_roi > (my - 0.06))
                    & (yy_roi < (my + 0.045))
                )
            valid_roi = not_void & (~danger_excl) & (~mate_body_excl)
        # Real Xbox spawn X: bright red (R>160) OR early faint red (R>88, r-g>=22, r-b>=22)
        danger_roi = (
            not_void
            & (~danger_excl)
            & (r > 105)
            & ((r - g) >= 34)
            & ((r - b) >= 34)
        )
        # Real Xbox purple/slate-lavender baby aliens + dark-red/maroon bruisers (Wave 7-8+)
        # Exclude 1px halo around danger_roi so bright-red spawn-X JPEG borders don't emit phantom enemies.
        danger_halo = danger_roi.copy()
        danger_halo[1:, :] |= danger_roi[:-1, :]
        danger_halo[:-1, :] |= danger_roi[1:, :]
        danger_halo[:, 1:] |= danger_roi[:, :-1]
        danger_halo[:, :-1] |= danger_roi[:, 1:]
        purple_alien = ((b > 68) & ((b - g) >= 10) & ((b - r) >= 8)) | (
            (r > 95) & (b > 95) & ((r + b - 2 * g) > 65)
        )
        maroon_bruiser = (
            (~danger_halo)
            & (r > 68)
            & (r < 125)
            & (g < 58)
            & ((r - g) >= 30)
            & ((r - b) >= 18)
        )
        if (not is_solo) or self.cfg.player_color in ("orange", "auto"):
            enemy_roi = valid_roi & (~danger_halo) & (purple_alien | maroon_bruiser)
        else:
            enemy_roi = valid_roi & (~danger_halo) & (
                purple_alien
                | maroon_bruiser
                | ((r > 155) & (g >= 60) & (g <= 145) & (b < 85) & ((r - b) > 65))
            )
        loot_roi = valid_roi & (g > 98) & ((g - r) >= 20) & ((g - b) >= 20)

        roi_grid_rows = max(1, (bottom_px - top_px) // max(1, h // self.cfg.grid_rows))
        raw_dangers = _extract_blobs(
            danger_roi,
            grid_rows=roi_grid_rows,
            grid_cols=self.cfg.grid_cols,
            min_cell_pixels=2,
            virtual_w=virtual_w,
            min_radius_px=26.0,
            max_radius_px=95.0,
            y_offset_px=top_px,
            full_h=h,
        )
        raw_enemies = _extract_blobs(
            enemy_roi,
            grid_rows=roi_grid_rows,
            grid_cols=self.cfg.grid_cols,
            min_cell_pixels=2,
            virtual_w=virtual_w,
            min_radius_px=24.0,
            max_radius_px=90.0,
            y_offset_px=top_px,
            full_h=h,
        )
        raw_loots = _extract_blobs(
            loot_roi,
            grid_rows=roi_grid_rows,
            grid_cols=self.cfg.grid_cols,
            min_cell_pixels=2,
            virtual_w=virtual_w,
            min_radius_px=12.0,
            max_radius_px=38.0,
            y_offset_px=top_px,
            full_h=h,
            drop_over_radius_px=38.0,
        )

        # 5) Velocity tracking (disable solo camera compensation when camera is clamped!)
        if is_solo:
            cam_vx = (
                0.0
                if (vis_l or vis_r or abs(sx - 0.50) > 0.08)
                else self._last_dir[0] * self.cfg.player_speed_px
            )
            cam_vy = (
                0.0
                if (vis_t or vis_b or abs(sy - 0.50) > 0.08)
                else self._last_dir[1] * self.cfg.player_speed_px
            )
        else:
            cam_vx, cam_vy = 0.0, 0.0
        dangers = self._danger_tracker.update(
            raw_dangers, dt=dt, cam_vx=cam_vx, cam_vy=cam_vy, enabled=self.cfg.enable_velocity_tracking
        )
        enemies = self._enemy_tracker.update(
            raw_enemies, dt=dt, cam_vx=cam_vx, cam_vy=cam_vy, enabled=self.cfg.enable_velocity_tracking
        )

        # 6) Choose optimal direction via 17/18-direction Continuous-CPA planner
        t_vision_done = time.perf_counter()
        danger_mult, loot_mult, bias_img = self._parse_callout_modifiers(obs.teammate_order)
        (
            chosen_dir,
            danger_level,
            urgent,
            tactic,
            options,
            unsafe,
            rejected,
            goal,
            safe_count,
        ) = self._choose_direction(
            origin=origin,
            bounds=bounds,
            dangers=dangers,
            enemies=enemies,
            loots=raw_loots,
            mate_pos_px=mate_pos_px,
            mate_positions_px=mate_positions_px,
            health=self._health_ratio,
            earliest=earliest,
            danger_mult=danger_mult,
            loot_mult=loot_mult,
            bias_img=bias_img,
            dt=dt,
            virtual_w=virtual_w,
        )

        # Zero-lag snap on urgent dodges or sharp reversals; gentle EMA otherwise
        ldx, ldy = self._last_dir
        turn_dot = ldx * chosen_dir[0] + ldy * chosen_dir[1]
        if urgent or self.cfg.stick_smoothing >= 0.99 or turn_dot < 0.50:
            out_dx, out_dy = chosen_dir
        else:
            s = self.cfg.stick_smoothing
            rx_d = s * chosen_dir[0] + (1.0 - s) * ldx
            ry_d = s * chosen_dir[1] + (1.0 - s) * ldy
            rmag = math.hypot(rx_d, ry_d)
            out_dx, out_dy = (rx_d / rmag, ry_d / rmag) if rmag > 0.05 else (0.0, 0.0)

        self._last_dir = (out_dx, out_dy)
        # Convert image coords (+y DOWN) to Xbox stick coords (+y UP)
        out_lx = round(max(-1.0, min(1.0, out_dx)), 3)
        out_ly = round(max(-1.0, min(1.0, -out_dy)), 3)
        self._last_stick = (out_lx, out_ly)

        if self.cfg.render_debug_overlay:
            if self._last_debug_phase != "combat":
                self._debug_force_dirty = True
            self._debug_snapshot = {
                "rgb": rgb,
                "self_pos": self._self_pos,
                "bounds": bounds,
                "dangers": dangers,
                "enemies": enemies,
                "loots": raw_loots,
                "goal": goal,
                "options": options,
                "unsafe": unsafe,
                "rejected": rejected,
                "stick": (out_lx, out_ly),
                "phase": "combat",
                "danger_level": danger_level,
                "health": self._health_ratio,
                "safe_count": safe_count,
                "virtual_w": virtual_w,
                "mate_positions": list(self._mate_positions),
            }

        proc_ms = (time.perf_counter() - t_perf) * 1000.0
        vision_ms = (t_vision_done - t_perf) * 1000.0
        decision_ms = max(0.0, proc_ms - vision_ms)
        combat_ocr_ran = self._ocr.inference_calls > ocr_calls_start
        combat_ocr_ms = (
            self._ocr.total_inference_ms - ocr_ms_start if combat_ocr_ran else 0.0
        )

        self._telemetry = BotTelemetry(
            bot_name="brotato_v3_cpa",
            phase="combat",
            process_ms=round(proc_ms, 2),
            self_pos=(round(sx, 3), round(sy, 3)),
            danger_level=round(danger_level, 2),
            threat_count=len(dangers) + len(enemies),
            loot_count=len(raw_loots),
            stick_vector=(out_lx, out_ly),
            note=tactic,
            vision_ms=round(vision_ms, 3),
            decision_ms=round(decision_ms, 3),
            ocr_inference_ms=round(combat_ocr_ms, 3),
            ocr_inference_ran=combat_ocr_ran,
            extra={
                "health_est": round(self._health_ratio, 2),
                "safe_dirs": safe_count,
                "tracked_dangers": len(dangers),
                "tracked_enemies": len(enemies),
                "mate_count": len(self._mate_positions),
                "coop_players_eff": eff_players,
            },
        )

        return ActionPlan(
            situation=f"Brotato v3 CPA ({'solo' if is_solo else 'coop'}): threats={len(dangers)+len(enemies)}, loot={len(raw_loots)}, safe={safe_count}/16, hp={int(self._health_ratio*100)}%",
            tactic=tactic,
            urgent=urgent,
            actions=[
                ActionStep(
                    lx=out_lx,
                    ly=out_ly,
                    duration_ms=self.cfg.step_duration_ms,
                    note=f"{tactic} ({out_lx:+.2f},{out_ly:+.2f})",
                )
            ],
        )


BrotatoTrajectoryBot = BrotatoPotentialFieldBot


def create_bot(**kwargs: Any) -> LocalBotPolicy:
    """Factory entry point for hot-reloading as a custom bot plugin."""
    return BrotatoPotentialFieldBot(BrotatoBotConfig(**kwargs) if kwargs else BrotatoBotConfig())
