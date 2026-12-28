"""Offline verification of v5.0 (RapidOCR + SZMods build.gd + OpenCV 384x216) on real Xbox screenshots."""

from __future__ import annotations

import argparse
import asyncio
import io
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot
from xbox_ai_player.bots.brotato_ocr import BrotatoOcrReader, classify_screen_ocr, parse_stats_panel_ocr
from xbox_ai_player.capture.browser_capture import CapturedFrame

def _build_frames(scratch_dir: Path | None) -> list[tuple[str, Path, str, tuple[int, int, int, int] | None]]:
    frames: list[tuple[str, Path, str, tuple[int, int, int, int] | None]] = [
        ("XBOX-004 ZH pre_run 1729", REPO_ROOT / "logs/xbox004/vnc_pre_run_1729.png", "solo", (0, 60, 1024, 660)),
        ("XBOX-004 ZH end_state", REPO_ROOT / "logs/xbox004/end_state_raw.jpg", "solo", None),
        ("XBOX-003 EN Wave6 shop", REPO_ROOT / "logs/xbox003/blackbox_last_shop.jpg", "solo", None),
        ("XBOX-002 Wave4 popup", REPO_ROOT / "logs/xbox002/blackbox_last_shop.jpg", "solo", None),
        ("XBOX-003 Dashboard", REPO_ROOT / "logs/xbox003/vnc_run_t0.png", "solo", (0, 60, 1024, 660)),
        ("XBOX-001 weapon_select", REPO_ROOT / "logs/xbox001/unrecognized_weapon_select.jpg", "solo", None),
        ("XBOX-001 diff_select", REPO_ROOT / "logs/xbox001/unrecognized_difficulty_select.jpg", "solo", None),
        ("XBOX-003 combat W8 #1", REPO_ROOT / "logs/xbox003/blackbox_pre_death_1.jpg", "solo", None),
        ("XBOX-003 combat W8 #3", REPO_ROOT / "logs/xbox003/blackbox_pre_death_3.jpg", "solo", None),
    ]
    if scratch_dir is not None:
        frames[7:7] = [
            ("Co-op ZH char_select", scratch_dir / "vnc_coop_joined.png", "orange", (0, 60, 1024, 660)),
            ("Co-op ZH weapon_select", scratch_dir / "vnc_coop_wpn.png", "orange", (0, 60, 1024, 660)),
            ("Co-op ZH Wave4 popup", scratch_dir / "vnc_coop_bug.png", "orange", (0, 60, 1024, 660)),
            ("Co-op ZH Wave2 shop", scratch_dir / "vnc_coop_upg.png", "orange", (0, 60, 1024, 660)),
        ]
    return frames


def _load_jpeg(path: Path, crop: tuple[int, int, int, int] | None) -> tuple[bytes, np.ndarray]:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if crop is not None:
            img = img.crop(crop)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), np.asarray(img, dtype=np.uint8)


async def main() -> int:
    ap = argparse.ArgumentParser(description="Offline verification of v5.0 on real Xbox screenshots.")
    ap.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Optional directory containing extra co-op screenshots (vnc_coop_*.png).",
    )
    args = ap.parse_args()
    frames = _build_frames(args.scratch_dir)

    reader = BrotatoOcrReader()
    print(f"RapidOCR available: {reader.available}")
    # Warm up OCR engine once
    t_warm = time.monotonic()
    warm_p = REPO_ROOT / "logs/xbox004/end_state_raw.jpg"
    if warm_p.exists():
        _, warm_arr = _load_jpeg(warm_p, None)
        _ = reader.read_frame(warm_arr, force=True)
    print(f"RapidOCR warm-up: {(time.monotonic() - t_warm) * 1000:.1f} ms\n")

    for label, path, color, crop in frames:
        if not path.exists():
            print(f"[SKIP] {label}: missing {path}")
            continue
        raw, arr = _load_jpeg(path, crop)
        h, w, _ = arr.shape
        t0 = time.perf_counter()
        bot = BrotatoPotentialFieldBot(
            BrotatoBotConfig(
                analysis_width=384,
                analysis_height=216,
                player_color=color,
                auto_shop=True,
                auto_start_run=True,
                weapon_focus="ranged",
                enable_ocr=True,
                shop_action_interval_s=0.15,
            )
        )
        bot._ocr = reader
        reader.reset_cache()
        f = CapturedFrame(full_jpeg=raw, ai_crop_jpeg=raw, timestamp=10.0, width=w, height=h, source="video_canvas")
        plan = await bot.decide(AgentObservation(current_frame=f))
        elapsed = (time.perf_counter() - t0) * 1000.0
        ex = bot.telemetry.extra
        extra_str = f"phase={bot.telemetry.phase} screen={ex.get('menu_screen')} cols={ex.get('coop_cols')} btn={plan.actions[0].buttons} tactic={plan.tactic!r} thr={bot.telemetry.threat_count} ocr={ex.get('ocr_used')} ms={elapsed:.1f}"
        print(f"[OK] {label:25s} | {extra_str}")
        if ex.get("cards_summary"):
            print(f"     CARDS: {ex['cards_summary']}")
        if bot._last_stats:
            print(f"     STATS: {bot._last_stats}")

    # Benchmark pure combat latency @ 384x216 (20 runs)
    combat_p = REPO_ROOT / "logs/xbox003/blackbox_pre_death_1.jpg"
    if combat_p.exists():
        raw, arr = _load_jpeg(combat_p, None)
        bot = BrotatoPotentialFieldBot(
            BrotatoBotConfig(
                analysis_width=384,
                analysis_height=216,
                player_color="solo",
                enable_ocr=True,
                render_debug_overlay=True,
            )
        )
        f = CapturedFrame(full_jpeg=raw, ai_crop_jpeg=raw, timestamp=10.0, width=arr.shape[1], height=arr.shape[0], source="video_canvas")
        times = []
        for i in range(20):
            f.timestamp = 10.0 + i * 0.04
            t0 = time.perf_counter()
            await bot.decide(AgentObservation(current_frame=f))
            times.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(times)
        print(f"\n[BENCH] Local 384x216 Combat (20 frames): med={med:.2f} ms | min={min(times):.2f} ms | max={max(times):.2f} ms | est_max_hz={1000.0 / max(0.01, med):.1f} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
