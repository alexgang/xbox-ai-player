"""Zero-latency local CV + Artificial Potential Field bot for Brotato Co-op.

Because Brotato's weapons auto-aim and auto-fire during combat waves, a fast
local NumPy vision + Artificial Potential Field steering loop gives crisp
15-30Hz dodging with <5ms compute latency and zero Gemini API cost.
"""

from __future__ import annotations

import io
import math
import time
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.bots.base import BotTelemetry, LocalBotPolicy
from xbox_ai_player.controller.types import ActionPlan, ActionStep

PlayerRingColor = Literal["auto", "cyan", "blue", "yellow", "purple", "green"]


class BrotatoBotConfig(BaseModel):
    """Live-tunable parameters for BrotatoPotentialFieldBot."""

    analysis_width: int = Field(default=160, ge=80, le=320)
    analysis_height: int = Field(default=90, ge=45, le=180)
    grid_cols: int = Field(default=20, ge=8, le=40)
    grid_rows: int = Field(default=12, ge=6, le=24)

    # Which colored ring/indicator marks the AI's potato in co-op
    player_color: PlayerRingColor = Field(default="cyan")

    # Potential field weights (adjustable live from NAS mobile Web UI)
    danger_weight: float = Field(default=2.8, ge=0.5, le=8.0)
    enemy_weight: float = Field(default=1.6, ge=0.2, le=6.0)
    loot_weight: float = Field(default=1.0, ge=0.0, le=4.0)
    wall_weight: float = Field(default=2.2, ge=0.2, le=6.0)
    kite_swirl: float = Field(default=0.35, ge=0.0, le=1.5)
    kite_direction: int = Field(default=1)  # +1 clockwise, -1 counter-clockwise

    # Detection radii (normalized screen coordinates 0..1)
    danger_radius: float = Field(default=0.40, ge=0.15, le=0.8)
    enemy_radius: float = Field(default=0.34, ge=0.15, le=0.8)
    loot_radius: float = Field(default=0.55, ge=0.15, le=0.95)
    wall_margin: float = Field(default=0.14, ge=0.05, le=0.30)

    # HUD masking margins (ignore top HP/wave bar and bottom edge)
    hud_top_ratio: float = Field(default=0.14, ge=0.0, le=0.30)
    hud_bottom_ratio: float = Field(default=0.06, ge=0.0, le=0.20)

    # Smoothing & shop automation
    stick_smoothing: float = Field(default=0.65, ge=0.15, le=1.0)
    step_duration_ms: int = Field(default=110, ge=50, le=350)
    auto_shop: bool = Field(
        default=False,
        description="If True, pulses A on shop/upgrade screens to pick items & ready up.",
    )
    render_debug_overlay: bool = Field(default=True)


def _extract_grid_points(
    mask: np.ndarray,
    *,
    grid_rows: int,
    grid_cols: int,
    min_density: float,
) -> list[tuple[float, float, float]]:
    """Downsample a boolean mask into (norm_x, norm_y, density) cluster centroids."""
    h, w = mask.shape
    row_h = h // grid_rows
    col_w = w // grid_cols
    if row_h <= 0 or col_w <= 0:
        return []

    trimmed = mask[: row_h * grid_rows, : col_w * grid_cols]
    blocks = trimmed.reshape(grid_rows, row_h, grid_cols, col_w)
    densities = blocks.mean(axis=(1, 3))

    ys, xs = np.where(densities >= min_density)
    points: list[tuple[float, float, float]] = []
    for gy, gx in zip(ys.tolist(), xs.tolist()):
        cx = (gx + 0.5) / grid_cols
        cy = (gy + 0.5) / grid_rows
        points.append((cx, cy, float(densities[gy, gx])))
    return points


def _detect_player_ring(
    rgb: np.ndarray,
    color: PlayerRingColor,
    *,
    top_px: int,
    bottom_px: int,
) -> tuple[float, float] | None:
    """Locate the AI potato via its colored co-op indicator ring."""
    roi = rgb[top_px:bottom_px, :, :]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)

    if color == "cyan":
        mask = (g > 155) & (b > 175) & (r < 115) & ((b - r) > 65)
    elif color == "blue":
        mask = (b > 165) & (r < 95) & (g < 155) & ((b - r) > 75)
    elif color == "yellow":
        mask = (r > 195) & (g > 180) & (b < 95) & ((r - b) > 100)
    elif color == "purple":
        mask = (r > 135) & (b > 180) & (g < 95) & ((b - g) > 80)
    elif color == "green":
        mask = (g > 185) & (r < 105) & (b < 115) & ((g - r) > 80)
    else:
        # "auto": look for bright cyan/blue co-op indicator rings first
        mask = (b > 170) & (r < 105) & ((b - r) > 70)

    count = int(mask.sum())
    if count < 4 or count > int(mask.size * 0.12):
        return None

    ys, xs = np.where(mask)
    h, w, _ = rgb.shape
    cx = float(np.median(xs)) / max(1, w)
    cy = float(np.median(ys) + top_px) / max(1, h)
    return (cx, cy)


def _is_combat_arena(rgb: np.ndarray, *, top_px: int, bottom_px: int) -> bool:
    """Distinguish Brotato's dark earthy combat arena from bright shop/upgrade menus."""
    roi = rgb[top_px:bottom_px, :, :]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    chroma = max_c - min_c

    # Brotato arena floor pixels are dark-to-medium grey/brown with low chroma
    arena_floor = (max_c >= 18) & (max_c <= 135) & (chroma <= 45)
    floor_ratio = float(arena_floor.mean())

    # Bright flat white/light UI cards dominate shop/level-up screens
    bright_ui = (min_c >= 170)
    bright_ratio = float(bright_ui.mean())

    return floor_ratio >= 0.30 and bright_ratio < 0.35


class BrotatoPotentialFieldBot(LocalBotPolicy):
    """Real-time local steering bot for Brotato Co-op (0 API latency, $0 cost)."""

    def __init__(self, config: BrotatoBotConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or BrotatoBotConfig()
        self._self_pos: tuple[float, float] = (0.55, 0.52)
        self._has_lock: bool = False
        self._last_stick: tuple[float, float] = (0.0, 0.0)
        self._last_ts: float = time.monotonic()
        self._last_shop_tap_ts: float = 0.0
        self._swirl_flip_ts: float = time.monotonic()

    def get_params(self) -> dict[str, Any]:
        return self.cfg.model_dump()

    def update_params(self, params: dict[str, Any]) -> dict[str, Any]:
        merged = self.cfg.model_dump()
        for k, v in params.items():
            if k in merged:
                merged[k] = v
        self.cfg = BrotatoBotConfig.model_validate(merged)
        return self.cfg.model_dump()

    def _parse_callout_modifiers(
        self, order: str | None
    ) -> tuple[float, float, tuple[float, float]]:
        """Translate human live callouts into weight multipliers and bias vectors."""
        if not order:
            return (1.0, 1.0, (0.0, 0.0))

        text = order.lower()
        danger_mult = 1.0
        loot_mult = 1.0
        bias_x, bias_y = 0.0, 0.0

        if any(k in text for k in ("保守", "躲", "小心", "别死", "safe", "dodge", "careful")):
            danger_mult = 1.8
            loot_mult = 0.25
        if any(k in text for k in ("贪", "吃材料", "捡", "发育", "loot", "greed", "collect")):
            loot_mult = 2.2
            danger_mult = 0.85
        if any(k in text for k in ("往左", "左边", "去左", "left")):
            bias_x -= 1.2
        if any(k in text for k in ("往右", "右边", "去右", "right")):
            bias_x += 1.2
        if any(k in text for k in ("往上", "上面", "去上", "up", "top")):
            bias_y += 1.2
        if any(k in text for k in ("往下", "下面", "去下", "down", "bottom")):
            bias_y -= 1.2
        if any(k in text for k in ("中间", "回来", "center", "middle")):
            bias_x += (0.5 - self._self_pos[0]) * 2.5
            bias_y += (self._self_pos[1] - 0.5) * 2.5

        return (danger_mult, loot_mult, (bias_x, bias_y))

    def _render_debug_radar(
        self,
        rgb: np.ndarray,
        *,
        self_pos: tuple[float, float],
        dangers: list[tuple[float, float, float]],
        enemies: list[tuple[float, float, float]],
        loots: list[tuple[float, float, float]],
        stick: tuple[float, float],
        phase: str,
        danger_level: float,
    ) -> bytes:
        """Render a crisp 320x180 annotated radar JPEG for the mobile Web Console."""
        img = Image.fromarray(rgb, mode="RGB").resize((320, 180), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(img)
        w, h = img.size

        # Draw HUD ignore boundary
        top_y = int(self.cfg.hud_top_ratio * h)
        draw.line([(0, top_y), (w, top_y)], fill=(90, 90, 110), width=1)

        # Draw threats (red) and enemies (orange)
        for tx, ty, _ in dangers:
            px, py = int(tx * w), int(ty * h)
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline=(255, 60, 60), width=2)
        for ex, ey, _ in enemies:
            px, py = int(ex * w), int(ey * h)
            draw.rectangle((px - 4, py - 4, px + 4, py + 4), outline=(255, 165, 0), width=1)

        # Draw green loot drops
        for gx, gy, _ in loots:
            px, py = int(gx * w), int(gy * h)
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), outline=(74, 222, 128), width=1)

        # Draw tracked AI player & resultant steering vector arrow
        sx, sy = int(self_pos[0] * w), int(self_pos[1] * h)
        draw.ellipse((sx - 7, sy - 7, sx + 7, sy + 7), outline=(56, 189, 248), width=2)
        vx = int(sx + stick[0] * 34)
        vy = int(sy - stick[1] * 34)  # AI +y is UP -> subtract on image Y
        draw.line([(sx, sy), (vx, vy)], fill=(250, 204, 21), width=3)

        # Status badge
        draw.rectangle((4, 4, 210, 22), fill=(10, 14, 24))
        draw.text(
            (8, 7),
            f"BROTATO [{phase.upper()}] D={danger_level:.1f} L({stick[0]:+.2f},{stick[1]:+.2f})",
            fill=(226, 232, 240),
        )

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=72)
        return buf.getvalue()

    async def decide(self, obs: AgentObservation) -> ActionPlan:
        t0 = time.monotonic()
        dt = max(0.01, min(0.35, t0 - self._last_ts))
        self._last_ts = t0

        # 1) Decode and downsample frame to fast analysis grid (160x90)
        with Image.open(io.BytesIO(obs.current_frame.full_jpeg)) as img:
            small = img.convert("RGB").resize(
                (self.cfg.analysis_width, self.cfg.analysis_height),
                Image.Resampling.BILINEAR,
            )
            rgb = np.asarray(small, dtype=np.uint8)

        h, w, _ = rgb.shape
        top_px = int(h * self.cfg.hud_top_ratio)
        bottom_px = max(top_px + 1, int(h * (1.0 - self.cfg.hud_bottom_ratio)))

        # 2) Detect combat arena vs shop/upgrade UI
        in_combat = _is_combat_arena(rgb, top_px=top_px, bottom_px=bottom_px)
        if not in_combat:
            proc_ms = (time.monotonic() - t0) * 1000.0
            self._last_stick = (0.0, 0.0)
            if self.cfg.render_debug_overlay:
                self._debug_jpeg = self._render_debug_radar(
                    rgb,
                    self_pos=self._self_pos,
                    dangers=[],
                    enemies=[],
                    loots=[],
                    stick=(0.0, 0.0),
                    phase="shop",
                    danger_level=0.0,
                )

            buttons: list[str] = []
            note = "shop/menu idle"
            if self.cfg.auto_shop and (t0 - self._last_shop_tap_ts) >= 0.85:
                self._last_shop_tap_ts = t0
                buttons = ["A"]
                note = "auto-shop confirm A"

            self._telemetry = BotTelemetry(
                bot_name="brotato_potential_field",
                phase="shop",
                process_ms=round(proc_ms, 2),
                self_pos=self._self_pos,
                danger_level=0.0,
                threat_count=0,
                loot_count=0,
                stick_vector=(0.0, 0.0),
                note=note,
            )
            return ActionPlan(
                situation="Shop/upgrade menu detected",
                tactic=note,
                urgent=False,
                actions=[ActionStep(buttons=buttons, duration_ms=140, note=note)],
            )

        # 3) Track AI player position (ring detector + dead-reckoning smoothing)
        predicted_x = min(0.92, max(0.08, self._self_pos[0] + self._last_stick[0] * dt * 0.28))
        predicted_y = min(0.90, max(0.16, self._self_pos[1] - self._last_stick[1] * dt * 0.28))
        detected = _detect_player_ring(
            rgb,
            self.cfg.player_color,
            top_px=top_px,
            bottom_px=bottom_px,
        )
        if detected is not None:
            if not self._has_lock:
                self._self_pos = detected
                self._has_lock = True
            else:
                alpha = 0.75
                self._self_pos = (
                    alpha * detected[0] + (1.0 - alpha) * predicted_x,
                    alpha * detected[1] + (1.0 - alpha) * predicted_y,
                )
        else:
            # Gently pull back toward arena center if ring is temporarily occluded
            self._self_pos = (
                0.92 * predicted_x + 0.08 * 0.5,
                0.92 * predicted_y + 0.08 * 0.52,
            )

        sx, sy = self._self_pos

        # 4) Segment red dangers (spawn X / bullets), enemies, and green loot in arena ROI
        r = rgb[:, :, 0].astype(np.int16)
        g = rgb[:, :, 1].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)

        arena_mask = np.zeros((h, w), dtype=bool)
        arena_mask[top_px:bottom_px, :] = True

        danger_mask = arena_mask & (r > 165) & ((r - g) > 65) & ((r - b) > 65)
        enemy_mask = arena_mask & ~danger_mask & (
            ((r > 110) & (b > 110) & (g < 95))
            | ((r > 170) & (g >= 75) & (g <= 145) & (b < 80))
        )
        loot_mask = arena_mask & (g > 145) & ((g - r) > 35) & ((g - b) > 35)

        dangers = _extract_grid_points(
            danger_mask,
            grid_rows=self.cfg.grid_rows,
            grid_cols=self.cfg.grid_cols,
            min_density=0.04,
        )
        enemies = _extract_grid_points(
            enemy_mask,
            grid_rows=self.cfg.grid_rows,
            grid_cols=self.cfg.grid_cols,
            min_density=0.06,
        )
        loots = _extract_grid_points(
            loot_mask,
            grid_rows=self.cfg.grid_rows,
            grid_cols=self.cfg.grid_cols,
            min_density=0.04,
        )

        # 5) Compute Artificial Potential Field vector (fx, fy) in AI stick coords (+y = UP)
        danger_mult, loot_mult, (bias_x, bias_y) = self._parse_callout_modifiers(
            obs.teammate_order
        )
        fx, fy = bias_x, bias_y
        danger_intensity = 0.0

        # Red spawn X & bullet repulsion (highest priority)
        for tx, ty, mass in dangers:
            dx = sx - tx
            dy_ai = ty - sy  # +y is UP
            dist = math.hypot(dx, dy_ai)
            if dist < self.cfg.danger_radius:
                strength = (self.cfg.danger_weight * danger_mult * (0.4 + mass)) / (
                    dist * dist + 0.012
                )
                inv = 1.0 / max(dist, 0.02)
                fx += dx * inv * strength
                fy += dy_ai * inv * strength
                danger_intensity += strength * 0.08

        # Enemy repulsion
        for ex, ey, mass in enemies:
            dx = sx - ex
            dy_ai = ey - sy
            dist = math.hypot(dx, dy_ai)
            if dist < self.cfg.enemy_radius:
                strength = (self.cfg.enemy_weight * danger_mult * (0.35 + mass)) / (
                    dist * dist + 0.018
                )
                inv = 1.0 / max(dist, 0.02)
                fx += dx * inv * strength
                fy += dy_ai * inv * strength
                danger_intensity += strength * 0.04

        # Arena wall repulsion (prevent corner traps)
        m = self.cfg.wall_margin
        top_m = max(m, self.cfg.hud_top_ratio + 0.06)
        if sx < m:
            fx += self.cfg.wall_weight * ((m - sx) / m) * 2.5
        elif sx > (1.0 - m):
            fx -= self.cfg.wall_weight * ((sx - (1.0 - m)) / m) * 2.5

        if sy < top_m:
            fy -= self.cfg.wall_weight * ((top_m - sy) / top_m) * 2.5  # push DOWN (-y)
        elif sy > (1.0 - m):
            fy += self.cfg.wall_weight * ((sy - (1.0 - m)) / m) * 2.5  # push UP (+y)

        # Green material attraction (automatically suppressed when danger is close)
        survival_scale = 1.0 / (1.0 + danger_intensity * 2.2)
        for lx_pt, ly_pt, mass in loots:
            dx = lx_pt - sx
            dy_ai = sy - ly_pt  # +y is UP
            dist = math.hypot(dx, dy_ai)
            if 0.02 < dist < self.cfg.loot_radius:
                strength = (
                    self.cfg.loot_weight * loot_mult * survival_scale * (0.4 + mass)
                ) / (dist + 0.08)
                inv = 1.0 / max(dist, 0.02)
                fx += dx * inv * strength
                fy += dy_ai * inv * strength

        # Gentle orbital kiting swirl around arena center so potato never stalls
        if (t0 - self._swirl_flip_ts) > 12.0 and danger_intensity > 1.8:
            # Occasionally reverse kite orbit if cornered by heavy wave
            self.cfg.kite_direction *= -1
            self._swirl_flip_ts = t0

        rx_c = sx - 0.5
        ry_c = 0.52 - sy  # AI +y up
        r_len = math.hypot(rx_c, ry_c)
        if r_len > 0.04:
            # Tangential orbit vector
            tang_x = (ry_c / r_len) * self.cfg.kite_direction
            tang_y = (-rx_c / r_len) * self.cfg.kite_direction
            fx += tang_x * self.cfg.kite_swirl
            fy += tang_y * self.cfg.kite_swirl
        else:
            fx += 0.3 * self.cfg.kite_direction

        # Normalize to strong crisp stick output + smooth EMA
        mag = math.hypot(fx, fy)
        if mag > 0.05:
            target_lx = max(-1.0, min(1.0, (fx / mag) * min(1.0, 0.55 + mag * 0.45)))
            target_ly = max(-1.0, min(1.0, (fy / mag) * min(1.0, 0.55 + mag * 0.45)))
        else:
            target_lx, target_ly = 0.0, 0.0

        s = self.cfg.stick_smoothing
        out_lx = round(s * target_lx + (1.0 - s) * self._last_stick[0], 3)
        out_ly = round(s * target_ly + (1.0 - s) * self._last_stick[1], 3)
        self._last_stick = (out_lx, out_ly)

        urgent = danger_intensity >= 1.2
        tactic = "evade-red-danger" if urgent else ("collect-loot" if loots else "kite-orbit")
        proc_ms = (time.monotonic() - t0) * 1000.0

        if self.cfg.render_debug_overlay:
            self._debug_jpeg = self._render_debug_radar(
                rgb,
                self_pos=self._self_pos,
                dangers=dangers,
                enemies=enemies,
                loots=loots,
                stick=(out_lx, out_ly),
                phase="combat",
                danger_level=danger_intensity,
            )

        self._telemetry = BotTelemetry(
            bot_name="brotato_potential_field",
            phase="combat",
            process_ms=round(proc_ms, 2),
            self_pos=(round(sx, 3), round(sy, 3)),
            danger_level=round(danger_intensity, 2),
            threat_count=len(dangers) + len(enemies),
            loot_count=len(loots),
            stick_vector=(out_lx, out_ly),
            note=tactic,
        )

        return ActionPlan(
            situation=f"Brotato combat: threats={len(dangers)+len(enemies)}, loot={len(loots)}, danger={danger_intensity:.1f}",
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
