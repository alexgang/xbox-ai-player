"""Local bilingual (ZH+EN) OCR perception & SZMods-PotatoBot build.gd semantic brain.

100% offline, zero cloud LLM dependency. Designed for native Windows / Intel Core Ultra / PC
deployment with `rapidocr-onnxruntime` (gracefully degrades if not installed, e.g. on J1900 NAS).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional dependency on low-power NAS
    RapidOCR = None  # type: ignore[assignment]


@dataclass(frozen=True)
class OcrBox:
    """One OCR text detection normalized to [0..1] image coordinates."""

    text: str
    cx: float
    cy: float
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _compact(s: str) -> str:
    return re.sub(r"[\s:：()（）\[\]【】]", "", s.strip().lower())


class BrotatoOcrReader:
    """Lazy-initialized RapidOCR wrapper with lightweight 16x9 frame-diff caching."""

    def __init__(
        self,
        *,
        diff_threshold: float = 2.2,
        cache_false_hit_threshold: float = 6.0,
    ) -> None:
        self._engine: Any = None
        self._init_failed: bool = False
        self._diff_threshold = diff_threshold
        self._cache_false_hit_threshold = max(0.0, float(cache_false_hit_threshold))
        self._last_sig: np.ndarray | None = None
        self._last_fine_sig: np.ndarray | None = None
        self._last_boxes: list[OcrBox] = []
        # Phase 2.0B OCR inference timing counters (cumulative, monotonic).
        self.inference_calls: int = 0
        self.total_inference_ms: float = 0.0
        self.last_inference_ms: float = 0.0
        # Phase 2.0B static-frame cache diagnostics: HEURISTIC ESTIMATE of a coarse
        # 16x9 cache hit whose finer 32x18 signature delta exceeds the threshold
        # (suspected false hit; used to force a real OCR recompute, not ground truth).
        self.cache_hits: int = 0
        self.cache_false_hits: int = 0

    @property
    def available(self) -> bool:
        return RapidOCR is not None and not self._init_failed

    def _ensure_engine(self) -> Any:
        if self._engine is None and RapidOCR is not None and not self._init_failed:
            try:
                self._engine = RapidOCR(
                    use_cls=False,
                    intra_op_num_threads=4,
                    inter_op_num_threads=1,
                    det_limit_side_len=640,
                )
            except TypeError:
                try:
                    self._engine = RapidOCR()
                except Exception:
                    self._init_failed = True
                    self._engine = None
            except Exception:
                self._init_failed = True
                self._engine = None
        return self._engine

    def reset_cache(self) -> None:
        self._last_sig = None
        self._last_fine_sig = None
        self._last_boxes = []

    @staticmethod
    def _signature(rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        sy = max(1, h // 9)
        sx = max(1, w // 16)
        small = rgb[::sy, ::sx, :][:9, :16, :]
        # Fast uint8 luma approximation
        gray = (
            small[:, :, 0].astype(np.uint16) * 3
            + small[:, :, 1].astype(np.uint16) * 6
            + small[:, :, 2].astype(np.uint16)
        ) // 10
        return gray.astype(np.float32)

    @staticmethod
    def _fine_signature(rgb: np.ndarray) -> np.ndarray:
        """Higher-resolution signature used to detect coarse-cache false hits."""
        h, w, _ = rgb.shape
        sy = max(1, h // 18)
        sx = max(1, w // 32)
        small = rgb[::sy, ::sx, :][:18, :32, :]
        gray = (
            small[:, :, 0].astype(np.uint16) * 3
            + small[:, :, 1].astype(np.uint16) * 6
            + small[:, :, 2].astype(np.uint16)
        ) // 10
        return gray.astype(np.float32)

    def read_frame(self, rgb: np.ndarray, *, force: bool = False) -> list[OcrBox]:
        """Run OCR on an RGB frame, reusing cached boxes when static and skipping blank synthetic frames."""
        self.last_inference_ms = 0.0
        if rgb.size == 0 or not self.available:
            return []
        sig = self._signature(rgb)
        fine_sig = self._fine_signature(rgb)
        if (
            not force
            and self._last_sig is not None
            and self._last_sig.shape == sig.shape
            and float(np.abs(sig - self._last_sig).mean()) < self._diff_threshold
        ):
            false_hit = False
            if (
                self._last_fine_sig is not None
                and self._last_fine_sig.shape == fine_sig.shape
            ):
                fine_diff = float(np.abs(fine_sig - self._last_fine_sig).mean())
                false_hit = fine_diff >= self._cache_false_hit_threshold
            if not false_hit:
                self.cache_hits += 1
                return self._last_boxes
            # Coarse 16x9 diff matched but the finer signature changed: count the
            # heuristic suspected false cache hit and fall through to a real OCR recompute.
            self.cache_false_hits += 1

        # Fast blank/synthetic-frame skip (< 0.2ms): real game UI screens have hundreds of sharp text edges
        if not force:
            sh, sw, _ = rgb.shape
            step_y = max(1, sh // 90)
            step_x = max(1, sw // 160)
            gs = rgb[::step_y, ::step_x, :]
            gl = (
                gs[:, :, 0].astype(np.int16) * 3
                + gs[:, :, 1].astype(np.int16) * 6
                + gs[:, :, 2].astype(np.int16)
            ) // 10
            if int((np.abs(np.diff(gl, axis=1)) > 35).sum()) < 18:
                self._last_sig = sig
                self._last_fine_sig = fine_sig
                self._last_boxes = []
                return []

        engine = self._ensure_engine()
        if engine is None:
            return []

        h, w, _ = rgb.shape
        if w > 640:
            nh = max(1, int(h * (640.0 / w)))
            sy = np.linspace(0, h - 1, nh).astype(np.int32)
            sx = np.linspace(0, w - 1, 640).astype(np.int32)
            rgb_run = rgb[sy][:, sx]
        else:
            rgb_run = rgb
        rh, rw, _ = rgb_run.shape
        # RapidOCR accepts BGR numpy arrays; convert RGB->BGR
        bgr = np.ascontiguousarray(rgb_run[:, :, ::-1])
        t_infer_start = time.perf_counter()
        try:
            result, _elapse = engine(bgr)
        except Exception:
            self.last_inference_ms = (time.perf_counter() - t_infer_start) * 1000.0
            self.inference_calls += 1
            self.total_inference_ms += self.last_inference_ms
            return []
        self.last_inference_ms = (time.perf_counter() - t_infer_start) * 1000.0
        self.inference_calls += 1
        self.total_inference_ms += self.last_inference_ms

        boxes: list[OcrBox] = []
        if result:
            inv_w = 1.0 / max(1, rw)
            inv_h = 1.0 / max(1, rh)
            for item in result:
                if not item or len(item) < 3:
                    continue
                pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
                if not text or conf < 0.35:
                    continue
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                x0 = max(0.0, min(1.0, min(xs) * inv_w))
                x1 = max(0.0, min(1.0, max(xs) * inv_w))
                y0 = max(0.0, min(1.0, min(ys) * inv_h))
                y1 = max(0.0, min(1.0, max(ys) * inv_h))
                boxes.append(
                    OcrBox(
                        text=text,
                        cx=(x0 + x1) * 0.5,
                        cy=(y0 + y1) * 0.5,
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        conf=conf,
                    )
                )

        self._last_sig = sig
        self._last_fine_sig = fine_sig
        self._last_boxes = boxes
        return boxes


def _cluster_positions(xs: list[float], min_gap: float = 0.14) -> list[float]:
    if not xs:
        return []
    xs_s = sorted(xs)
    groups: list[list[float]] = [[xs_s[0]]]
    for x in xs_s[1:]:
        if (x - groups[-1][-1]) < min_gap:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [sum(g) / len(g) for g in groups]


def _extract_wave(all_text: str) -> int | None:
    m = re.search(r"第\s*(\d{1,2})\s*波", all_text)
    if m:
        return max(1, min(99, int(m.group(1))))
    m = re.search(r"\bwave\s*(\d{1,2})\b", all_text)
    if m:
        return max(1, min(99, int(m.group(1))))
    return None


def classify_screen_ocr(boxes: list[OcrBox], *, is_solo: bool) -> dict[str, Any]:
    """Semantically classify Brotato / Xbox screens from bilingual (ZH+EN) OCR boxes."""
    out: dict[str, Any] = {
        "screen": None,
        "coop_cols": 0,
        "wave": None,
        "has_recycle_popup": False,
        "popup_cols": [],
    }
    if not boxes:
        return out

    joined = " | ".join(_norm_text(b.text) for b in boxes)
    compact_all = _compact(joined)
    out["wave"] = _extract_wave(joined)

    # 1) Disconnect / Offline / Xbox Dashboard / Xbox Guide Sidebar -> safe idle
    if any(
        k in joined
        for k in (
            "disconnected from game",
            "inactive for too long",
            "looks like you're offline",
            "looks like you are offline",
            "couldn't start your game",
            "give feedback",
            "my games & apps",
            "我的游戏和应用",
            "已断开",
            "长时间未活动",
            "quick resume",
            "查找某人",
            "玩家分数排行榜",
        )
    ):
        out["screen"] = "menu_idle"
        return out

    has_shop_hdr = any(
        ("商店" in b.text or "shop" in b.text.lower()) and b.cy < 0.22 for b in boxes
    )
    has_upg_hdr = any(
        ("升级" in b.text or "level up" in b.text.lower()) and b.cy < 0.24 for b in boxes
    )
    has_ready_btn = any(
        ("准备完毕" in b.text or "ready" in b.text.lower()) and b.cy > 0.80 for b in boxes
    )
    has_char_hdr = any(
        ("角色选择" in b.text or "character selection" in b.text.lower()) and b.cy < 0.24
        for b in boxes
    )
    has_wpn_hdr = any(
        ("武器选择" in b.text or "weapon selection" in b.text.lower()) and b.cy < 0.24
        for b in boxes
    )
    has_diff_hdr = any(
        ("选择危险" in b.text or "危险选择" in b.text or "danger selection" in b.text.lower())
        and b.cy < 0.28
        for b in boxes
    )

    # 2) Xbox Controller confirm modal
    if (
        ("press a" in joined or "按a" in compact_all or "按住a" in compact_all or "controller" in joined or "手柄" in joined)
        and ("confirm" in joined or "确认" in joined or "continue" in joined or "继续" in joined)
        and not (has_shop_hdr or has_char_hdr or has_wpn_hdr or has_diff_hdr)
    ):
        out["screen"] = "xbox_confirm"
        return out

    # 3) Run Won / Run Over
    if (
        "run won" in joined
        or ("游戏胜利" in joined)
        or ("通关" in joined and ("确定" in joined or "ok" in joined))
    ):
        out["screen"] = "run_won"
        return out
    if (
        ("run lost" in joined or "战斗失败" in joined or "游戏结束" in joined or "战败" in joined or "击杀者" in joined)
        and not ("restart" in joined or "重新开始" in joined)
    ):
        out["screen"] = "run_over"
        return out

    # 4) Run Summary (Restart / New Run / Main Menu)
    if (
        ("restart" in joined or "重新开始" in joined)
        and ("new run" in joined or "新游戏" in joined or "新的一局" in joined or "main menu" in joined or "主菜单" in joined)
    ):
        out["screen"] = "run_summary"
        return out

    # 5) Pause In-Game
    if (
        ("resume" in joined or ("继续" in joined and "准备" not in joined))
        and ("return to main menu" in joined or "返回主菜单" in joined or ("主菜单" in joined and "restart" not in joined and "重新开始" not in joined))
    ):
        out["screen"] = "pause_in_game"
        return out

    # 6) Pre-Run Selection Menus (checked BEFORE coop_split so Co-op lobby never hijacks!)
    if has_char_hdr:
        out["screen"] = "char_select"
        return out
    has_back_top = any(("返回" in b.text or "back" in b.text.lower()) and b.cy < 0.14 and b.cx < 0.22 for b in boxes)
    has_wpn_stat_kw = any(k in joined for k in ("冷却", "cooldown", "枪械", "gun"))
    if (
        has_wpn_hdr
        or "显示角色" in joined
        or "show character" in joined
        or (has_back_top and has_wpn_stat_kw and not has_shop_hdr and not has_ready_btn)
    ):
        out["screen"] = "weapon_select"
        return out
    if (
        has_diff_hdr
        or (("危险 0" in joined or "危险0" in compact_all) and ("危险 1" in joined or "危险1" in compact_all))
        or ("danger 0" in joined and "danger 1" in joined)
    ):
        out["screen"] = "difficulty_select"
        return out

    # 7) Recycle / Cancel popup check
    has_recycle = any("回收" in b.text or "recycle" in b.text.lower() for b in boxes)
    has_cancel = any("取消" in b.text or "cancel" in b.text.lower() for b in boxes)
    has_take = any("拿取" in b.text or "拾取" in b.text or "take" in b.text.lower() for b in boxes)

    # 8) Co-op Split-Screen (2P/3P/4P)
    if not is_solo:
        hdr_xs = [
            b.cx
            for b in boxes
            if (
                ("商店" in b.text or "shop" in b.text.lower() or "升级" in b.text or "level up" in b.text.lower())
                and b.cy < 0.22
            )
        ]
        rdy_xs = [
            b.cx
            for b in boxes
            if ("准备完毕" in b.text or "ready" in b.text.lower()) and b.cy > 0.80
        ]
        cols_h = _cluster_positions(hdr_xs, min_gap=0.14)
        cols_r = _cluster_positions(rdy_xs, min_gap=0.14)
        n_cols = max(len(cols_h), len(cols_r))
        if n_cols >= 2:
            out["screen"] = "coop_split"
            out["coop_cols"] = min(4, n_cols)
            if has_recycle and has_cancel:
                out["has_recycle_popup"] = True
                pop_cols: set[int] = set()
                for b in boxes:
                    if ("回收" in b.text or "recycle" in b.text.lower() or "取消" in b.text or "cancel" in b.text.lower()) and b.cy > 0.55:
                        pop_cols.add(min(out["coop_cols"] - 1, int(b.cx * out["coop_cols"])))
                out["popup_cols"] = sorted(pop_cols)
            return out

    # 9) Crate / Item Found (must NOT be shop)
    if (
        ("发现物品" in joined or "item found" in joined or (has_take and has_recycle))
        and not has_shop_hdr
        and not has_ready_btn
    ):
        out["screen"] = "crate"
        return out

    # 10) Solo Shop / Upgrade
    if has_shop_hdr or (
        ("刷新" in joined or "reroll" in joined)
        and ("出发" in joined or "go (" in joined or "go(" in compact_all or "weapon" in joined or "武器" in joined)
    ):
        out["screen"] = "shop"
        out["has_recycle_popup"] = bool(has_recycle and has_cancel)
        return out
    if has_upg_hdr or any("选择" in b.text and b.cy > 0.54 and b.cy < 0.69 for b in boxes) or (
        sum(1 for b in boxes if b.text.strip().lower() == "choose" and 0.54 < b.cy < 0.69) >= 2
    ):
        out["screen"] = "upgrade"
        return out

    return out


_STAT_LABEL_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("max_hp", ("最大生命值", "最大生命", "max hp")),
    ("hp_regen", ("生命再生", "hp regeneration", "hp regen")),
    ("lifesteal", ("生命窃取", "生命偷取", "life steal", "lifesteal")),
    ("pct_damage", ("%伤害", "% damage", "伤害%", "damage%")),
    ("melee_damage", ("近战伤害", "melee damage")),
    ("ranged_damage", ("远程伤害", "ranged damage")),
    ("elemental_damage", ("元素伤害", "elemental damage")),
    ("attack_speed", ("攻击速度", "attack speed")),
    ("crit_chance", ("暴击率", "暴击", "crit chance")),
    ("engineering", ("工程学", "engineering")),
    ("range", ("范围", "range")),
    ("armor", ("护甲", "armor")),
    ("dodge", ("闪避", "dodge")),
    ("speed", ("速度", "speed")),
    ("luck", ("幸运", "luck")),
    ("harvesting", ("收获", "harvesting")),
)


def parse_stats_panel_ocr(boxes: list[OcrBox], *, x_min: float = 0.74) -> dict[str, float]:
    """Parse right-side Brotato Stats panel (label + nearest right-aligned numeric value)."""
    right = [b for b in boxes if b.cx >= x_min and 0.12 <= b.cy <= 0.85]
    if not right:
        return {}
    nums: list[tuple[OcrBox, float]] = []
    for b in right:
        t = b.text.strip().replace("%", "").replace(" ", "")
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t):
            try:
                nums.append((b, float(t)))
            except ValueError:
                pass
    stats: dict[str, float] = {}
    for b in right:
        tl = _norm_text(b.text)
        matched_key: str | None = None
        for key, aliases in _STAT_LABEL_MAP:
            if any(a in tl for a in aliases):
                matched_key = key
                break
        if matched_key is None or matched_key in stats:
            continue
        # First check if the numeric value is embedded in the same OCR box (e.g. "护甲 3")
        m_emb = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%?\s*$", b.text.strip())
        if m_emb:
            stats[matched_key] = float(m_emb.group(1))
            continue
        # Otherwise pair with the nearest numeric box on the same horizontal row
        cands = [
            (abs(nb.cy - b.cy), nb.cx - b.cx, val)
            for nb, val in nums
            if abs(nb.cy - b.cy) <= 0.025 and nb.cx >= b.cx - 0.01
        ]
        if cands:
            cands.sort(key=lambda t: (t[0], t[1]))
            stats[matched_key] = cands[0][2]
    return stats


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


_DELTA_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("enemy_speed", ("敌人速度", "enemy speed")),
    ("enemy_damage", ("敌人伤害", "enemy damage")),
    ("enemy_health", ("敌人生命", "enemy health")),
    ("max_hp", ("最大生命值", "最大生命", "max hp")),
    ("hp_regen", ("生命再生", "hp regeneration", "hp regen")),
    ("lifesteal", ("生命窃取", "生命偷取", "life steal", "lifesteal")),
    ("melee_damage", ("近战伤害", "melee damage")),
    ("ranged_damage", ("远程伤害", "ranged damage")),
    ("elemental_damage", ("元素伤害", "elemental damage")),
    ("attack_speed", ("攻击速度", "attack speed")),
    ("crit_chance", ("暴击率", "暴击", "crit chance")),
    ("engineering", ("工程学", "engineering")),
    ("armor", ("护甲", "armor")),
    ("dodge", ("闪避", "dodge")),
    ("speed", ("速度", "speed")),
    ("luck", ("幸运", "luck")),
    ("harvesting", ("收获", "harvesting")),
    ("piercing", ("贯通", "穿透", "piercing", "pierce")),
    ("bounce", ("弹跳", "bounce")),
    ("trees", ("树木", "trees")),
    ("consumable_heal", ("消耗品", "consumable")),
    ("range", ("范围", "range")),
    ("pct_damage", ("%伤害", "% damage", "伤害", "damage")),
)

_S_TIER_GUNS: tuple[str, ...] = ("冲锋枪", "smg", "加特林", "minigun", "链枪", "chain gun")
_A_TIER_GUNS: tuple[str, ...] = (
    "双管霰弹枪", "double barrel", "粉碎机", "shredder", "左轮", "revolver",
    "手枪", "pistol", "激光枪", "laser gun", "十字弓", "crossbow", "弹弓", "slingshot",
    "狙击", "sniper", "燧发枪", "flintlock", "霰弹枪", "shotgun", "枪械", "gun",
)
_OFFCLASS_MELEE_NAMES: tuple[str, ...] = (
    "长矛", "spear", "扳手", "wrench", "刺棍", "spiky club", "木板", "plank",
    "匕首", "dagger", "雷光刀", "lightning shiv", "小刀", "knife", "剑", "sword",
    "斧", "axe", "锤", "hammer", "拳", "fist", "木棍", "stick", "魔杖", "wand",
    "火把", "torch", "爪", "claw", "螺丝刀", "screwdriver", "尖牙", "tooth",
    "锯", "saw", "镰", "scythe", "剪刀", "scissors", "法杖", "staff",
)
_TRAP_ITEMS: dict[str, float] = {
    "奇怪的幽灵": -100.0,
    "weird ghost": -100.0,
    "酷刑": -100.0,
    "torture": -100.0,
    "血手": -90.0,
    "bloody hand": -90.0,
    "献血": -90.0,
    "blood donation": -90.0,
    "诱饵": -85.0,
    "bait": -85.0,
    "外星婴儿": -85.0,
    "alien baby": -85.0,
    "镣铐": -80.0,
    "shackles": -80.0,
    "脚镣": -80.0,
    "ball and chain": -80.0,
    "手铐": -80.0,
    "handcuffs": -80.0,
    "雕像": -75.0,
    "statue": -75.0,
    "路障": -75.0,
    "barricade": -75.0,
    "变色龙": -70.0,
    "chameleon": -70.0,
    "死结": -70.0,
    "knot": -70.0,
    "变种人": -65.0,
    "mutant": -65.0,
}
_SYNERGY_ITEMS: dict[str, float] = {
    "长胡子的婴儿": 30.0,
    "baby with a beard": 30.0,
    "头巾": 28.0,
    "bandana": 28.0,
    "弹跳": 26.0,
    "ricochet": 26.0,
    "尖锐子弹": 22.0,
    "sharp bullet": 22.0,
    "水熊虫": 18.0,
    "tardigrade": 18.0,
    "优惠券": 16.0,
    "coupon": 16.0,
    "巨人腰带": 15.0,
    "giant belt": 15.0,
    "存钱罐": 14.0,
    "piggy bank": 14.0,
    "王冠": 14.0,
    "crown": 14.0,
    "可爱猴子": 10.0,
    "cute monkey": 10.0,
    "咖啡": 8.0,
    "coffee": 8.0,
    "树": 8.0,
    "tree": 8.0,
    "蘑菇": 6.0,
    "mushroom": 6.0,
    "蛋糕": 6.0,
    "cake": 6.0,
    "柠檬水": 6.0,
    "lemonade": 6.0,
}


class BrotatoBuildBrain:
    """Port of SZMods-PotatoBot/build.gd dynamic stat-deficit & weapon/item scoring."""

    @staticmethod
    def compute_stat_weights(
        stats: dict[str, float],
        wave: int,
        *,
        weapon_focus: str = "ranged",
        rapid_fire: bool = True,
    ) -> dict[str, float]:
        wave = max(1, wave)
        economy = _clamp((19.0 - wave) / 14.0, 0.0, 1.0)
        hp = stats.get("max_hp", 15.0 + wave * 1.5)
        fragile = hp < (13.0 + wave * 3.6)
        armor = stats.get("armor", 0.0)
        speed = stats.get("speed", 0.0)
        dodge = stats.get("dodge", 0.0)
        leech = stats.get("lifesteal", 0.0)
        regen = stats.get("hp_regen", 0.0)
        sustain = max(0.0, regen) + max(0.0, leech)
        flat_r = stats.get("ranged_damage", 0.0)

        lifesteal_w = (
            (10.5 if rapid_fire else 4.0)
            if (sustain < 12.0 or (rapid_fire and leech < 8.0))
            else 1.45
        )
        if rapid_fire and wave < 6 and leech >= 3.0:
            lifesteal_w = 3.0

        ranged_w = (14.0 if rapid_fire else 9.0) * _clamp(20.0 / (12.0 + max(0.0, flat_r)), 0.55, 1.0)
        if rapid_fire and flat_r < min(wave + 2, 12):
            ranged_w *= 1.55

        w: dict[str, float] = {
            "max_hp": 4.3 if fragile else 1.55,
            "armor": 9.0 if armor < wave * 0.7 else 5.0,
            "speed": 4.2 if speed < 12.0 else (2.3 if speed < 20.0 else 0.28),
            "dodge": (2.65 if wave >= 10 else 1.55) if dodge < 60.0 else 0.0,
            "attack_speed": 1.35,
            "pct_damage": 1.8 if wave >= 8 else 0.98,
            "hp_regen": 3.2 if sustain < 8.0 else 1.35,
            "lifesteal": lifesteal_w,
            "ranged_damage": ranged_w if weapon_focus == "ranged" else 0.2,
            "melee_damage": 0.0 if weapon_focus == "ranged" else 9.0,
            "elemental_damage": 0.0 if weapon_focus == "ranged" else 1.0,
            "engineering": 0.0 if weapon_focus == "ranged" else 1.0,
            "crit_chance": 0.78 if rapid_fire else 1.3,
            "range": 0.13,
            "luck": 0.84 * economy + 0.12,
            "harvesting": 1.85 * economy,
            "piercing": 28.0 if rapid_fire else 12.0,
            "bounce": 26.0 if rapid_fire else 14.0,
            "trees": 3.5 * economy,
            "consumable_heal": 2.5,
            "enemy_speed": -1.6,
            "enemy_health": -1.1,
            "enemy_damage": -1.1,
        }
        return w

    @staticmethod
    def parse_stat_deltas(lines: list[str]) -> list[tuple[str, float]]:
        deltas: list[tuple[str, float]] = []
        for raw in lines:
            line = _norm_text(raw)
            if not line or "伤害:" in line or "damage:" in line or "冷却" in line or "cooldown" in line:
                continue
            m = re.search(r"([+-]\s*\d+(?:\.\d+)?)\s*%?", line)
            if not m:
                continue
            val_str = m.group(1).replace(" ", "")
            try:
                val = float(val_str)
            except ValueError:
                continue
            for key, aliases in _DELTA_PATTERNS:
                if any(a in line for a in aliases):
                    deltas.append((key, val))
                    break
        return deltas

    @classmethod
    def score_card_ocr(
        cls,
        card_boxes: list[OcrBox],
        *,
        weights: dict[str, float],
        wave: int,
        weapons_filled: int,
        weapon_focus: str = "ranged",
        tier: int = 0,
        is_upgrade: bool = False,
    ) -> dict[str, Any]:
        if not card_boxes:
            return {"name": "", "kind": "EMPTY", "score": -1e9, "reason": "no-text"}

        ordered = sorted(card_boxes, key=lambda b: (b.y0, b.x0))
        lines = [b.text.strip() for b in ordered if b.text.strip()]
        name = lines[0]
        joined = " | ".join(_norm_text(ln) for ln in lines)
        compact = _compact(joined)

        # 1) Determine if this card is a weapon
        is_wpn_stats = any(
            k in joined for k in ("冷却", "cooldown", "暴击:", "crit:", "范围:", "range:", "击退", "knockback")
        )
        is_melee_class = any(k in joined for k in ("近战", "melee", "工程", "engineering")) and not any(
            k in joined for k in ("枪械", "gun", "远程", "ranged")
        )
        is_s_gun = any(k in compact for k in _S_TIER_GUNS)
        is_a_gun = any(k in compact for k in _A_TIER_GUNS)
        is_off_name = any(k in compact for k in _OFFCLASS_MELEE_NAMES) and not (is_s_gun or is_a_gun)
        is_weapon = (not is_upgrade) and (is_wpn_stats or is_s_gun or is_a_gun or is_off_name or is_melee_class)

        if is_weapon:
            slot_bonus = 24.0 if weapons_filled < 4 else (16.0 if weapons_filled < 6 else 6.0)
            if weapon_focus == "ranged":
                if is_off_name or is_melee_class:
                    return {"name": name, "kind": "WPN", "score": -100.0, "reason": "offclass-reject"}
                if is_s_gun:
                    sc = 34.0 + tier * 8.0 + slot_bonus
                    return {"name": name, "kind": "WPN", "score": round(sc, 2), "reason": "s-tier-gun"}
                if is_a_gun or ("远程" in joined or "ranged" in joined):
                    sc = 20.0 + tier * 8.0 + slot_bonus
                    return {"name": name, "kind": "WPN", "score": round(sc, 2), "reason": "a-tier-ranged"}
                return {"name": name, "kind": "WPN", "score": -100.0, "reason": "unknown-wpn-reject"}
            sc = 18.0 + tier * 8.0 + slot_bonus
            return {"name": name, "kind": "WPN", "score": round(sc, 2), "reason": "weapon"}

        # 2) Trap item hard-reject
        name_l = _compact(name)
        for trap_k, pen in _TRAP_ITEMS.items():
            if _compact(trap_k) in name_l:
                return {"name": name, "kind": "ITM", "score": pen, "reason": f"trap:{trap_k}"}

        # 3) Stat delta scoring + synergy bonus
        deltas = cls.parse_stat_deltas(lines)
        score = float(tier) * (4.5 if is_upgrade else 3.0)
        reasons: list[str] = []
        for stat_k, val in deltas:
            w_s = weights.get(stat_k, 0.5)
            contrib = val * w_s
            score += contrib
            reasons.append(f"{stat_k}{val:+.0f}")

        if not is_upgrade:
            for syn_k, bonus in _SYNERGY_ITEMS.items():
                if _compact(syn_k) in name_l:
                    eff_b = bonus * _clamp((19.0 - wave) / 14.0, 0.3, 1.0) if syn_k in ("优惠券", "coupon", "存钱罐", "piggy bank", "王冠", "crown") else bonus
                    score += eff_b
                    reasons.append(f"syn:{syn_k}")
                    break

        return {
            "name": name,
            "kind": "UPG" if is_upgrade else "ITM",
            "score": round(score, 2),
            "reason": ",".join(reasons[:4]) or "neutral",
        }


def ocr_char_is_target(
    boxes: list[OcrBox],
    *,
    col_x0: float = 0.0,
    col_x1: float = 1.0,
    target_names: tuple[str, ...] = ("全能者", "well-rounded", "well rounded"),
) -> bool:
    for b in boxes:
        if col_x0 <= b.cx <= col_x1 and 0.10 <= b.cy <= 0.46:
            t = _norm_text(b.text)
            if any(tn in t for tn in target_names):
                return True
    return False


def ocr_weapon_is_target(
    boxes: list[OcrBox],
    *,
    col_x0: float = 0.0,
    col_x1: float = 1.0,
    target_names: tuple[str, ...] = ("冲锋枪", "smg"),
) -> bool:
    for b in boxes:
        if col_x0 <= b.cx <= col_x1 and 0.10 <= b.cy <= 0.46:
            t = _norm_text(b.text)
            if any(tn in t for tn in target_names):
                return True
    return False


def ocr_diff_is_target(
    boxes: list[OcrBox],
    *,
    target_names: tuple[str, ...] = ("危险 0", "危险0", "danger 0", "danger0"),
) -> bool:
    for b in boxes:
        if 0.14 <= b.cy <= 0.56:
            tc = _compact(b.text)
            if any(_compact(tn) == tc or _compact(tn) in tc for tn in target_names):
                return True
    return False
