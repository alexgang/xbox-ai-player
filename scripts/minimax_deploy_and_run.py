"""Reusable MiniMax-delegated deploy, container test, hot-reload, and VLM-monitored run script.

Usage:
  # Deploy brotato_bot.py -> NAS brotato_v3.py, run all unit tests inside container, and hot-reload
  $env:NAS_SSH_PASS = "..." ; python scripts/minimax_deploy_and_run.py --deploy-test

  # Apply autonomous v3.8 params (auto_start_run + auto_shop), resume, and monitor with mmx vision describe
  python scripts/minimax_deploy_and_run.py --run --log-path <path> --scratch-dir <dir>
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BOT_LOCAL = REPO_ROOT / "src" / "xbox_ai_player" / "bots" / "brotato_bot.py"
TEST_LOCAL = REPO_ROOT / "tests" / "test_brotato_and_web.py"

DEFAULT_NAS_HOST = "192.168.2.142"
DEFAULT_SSH_PORT = "2222"
DEFAULT_SSH_USER = "admin"
DEFAULT_API_BASE = f"http://{DEFAULT_NAS_HOST}:8080"
REMOTE_BOT_DIR = "/volume2/docker/xbox-ai-player/data/custom_bots"
CONTAINER_NAME = "xbox-ai-partner"
BOT_FILENAME = "brotato_v3.py"

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api_get_bytes(base: str, path: str, timeout: int = 8) -> bytes:
    with OPENER.open(base + path, timeout=timeout) as r:
        return r.read()


def api_get_json(base: str, path: str, timeout: int = 8) -> dict:
    return json.loads(api_get_bytes(base, path, timeout=timeout).decode("utf-8"))


def api_post(base: str, path: str, payload: dict | None = None, timeout: int = 10) -> dict:
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def mmx_describe(image_path: Path, prompt: str) -> str:
    """Delegate screenshot reading to MiniMax VLM via mmx-cli to save primary LLM image tokens."""
    cmd = [
        "mmx",
        "vision",
        "describe",
        "--image",
        str(image_path),
        "--prompt",
        prompt,
        "--quiet",
        "--non-interactive",
    ]
    # On Windows, mmx is installed as mmx.ps1 / mmx.cmd; shell=True resolves it cleanly.
    proc = subprocess.run(
        " ".join(f'"{c}"' if (" " in c or ":" in c) else c for c in cmd),
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=45,
    )
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        return f"[MMX_ERR rc={proc.returncode}] {err or out}"
    try:
        data = json.loads(out)
        return str(data.get("content") or out).replace("\n", " ").strip()
    except Exception:
        return out.replace("\n", " ").strip()


def deploy_and_test(nas_host: str, ssh_port: str, ssh_user: str, nas_pass: str, api_base: str) -> int:
    b64_bot = base64.b64encode(BOT_LOCAL.read_bytes().replace(b"\r\n", b"\n")).decode("ascii")
    b64_test = base64.b64encode(TEST_LOCAL.read_bytes().replace(b"\r\n", b"\n")).decode("ascii")

    runner_src = r"""
import asyncio, importlib.util, inspect, sys, tempfile, types
from pathlib import Path

import xbox_ai_player.bots
spec = importlib.util.spec_from_file_location('xbox_ai_player.bots.brotato_bot', '/data/custom_bots/brotato_v3.py')
mod = importlib.util.module_from_spec(spec)
sys.modules['xbox_ai_player.bots.brotato_bot'] = mod
spec.loader.exec_module(mod)

pt = types.ModuleType('pytest')
class _Mark:
    def asyncio(self, fn): return fn
    def parametrize(self, *a, **kw):
        def dec(fn): return fn
        return dec
pt.mark = _Mark()
def _approx(expected, rel=1e-6, abs=1e-12):
    class _A:
        def __eq__(self, actual):
            tol = max(abs, rel * max(0, __import__('builtins').abs(expected)))
            return __import__('builtins').abs(actual - expected) <= tol
    return _A()
pt.approx = _approx
def _raises(exc):
    class _Ctx:
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is None: raise AssertionError(f'Did not raise {exc}')
            return issubclass(et, exc)
    return _Ctx()
pt.raises = _raises
sys.modules['pytest'] = pt

tspec = importlib.util.spec_from_file_location('_test_v3', '/data/custom_bots/_test_v3.py')
tmod = importlib.util.module_from_spec(tspec)
tspec.loader.exec_module(tmod)

tests = [(n, fn) for n, fn in vars(tmod).items() if n.startswith('test_') and callable(fn)]
passed = 0
failed = []
for name, fn in tests:
    try:
        sig = inspect.signature(fn)
        kw = {}
        with tempfile.TemporaryDirectory() as td:
            if 'tmp_path' in sig.parameters:
                kw['tmp_path'] = Path(td)
            res = fn(**kw)
            if inspect.iscoroutine(res):
                asyncio.run(res)
        print(f'PASS {name}')
        passed += 1
    except Exception as e:
        import traceback
        print(f'FAIL {name}: {e}')
        traceback.print_exc()
        failed.append(name)

print(f'TOTAL: {passed}/{len(tests)} passed, {len(failed)} failed')
sys.exit(0 if not failed else 1)
"""
    b64_runner = base64.b64encode(runner_src.encode("utf-8")).decode("ascii")

    askpass_fd, askpass_path = tempfile.mkstemp(prefix="nas_askpass_", suffix=".cmd")
    os.close(askpass_fd)
    Path(askpass_path).write_text(f"@echo {nas_pass}\n", encoding="ascii")

    env = os.environ.copy()
    env["SSH_ASKPASS"] = askpass_path
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "none"

    sudo_pw = json.dumps(nas_pass + "\n")
    remote_py = f"""
import base64, os, subprocess, sys
bot_dst = '{REMOTE_BOT_DIR}/{BOT_FILENAME}'
test_dst = '{REMOTE_BOT_DIR}/_test_v3.py'
runner_dst = '{REMOTE_BOT_DIR}/_run_v3.py'

open(bot_dst, 'wb').write(base64.b64decode('{b64_bot}'))
open(test_dst, 'wb').write(base64.b64decode('{b64_test}'))
open(runner_dst, 'wb').write(base64.b64decode('{b64_runner}'))
print('UPLOADED:', os.path.getsize(bot_dst), os.path.getsize(test_dst))

try:
    p = subprocess.Popen(
        ['sudo', '-S', '/usr/local/bin/docker', 'exec', '{CONTAINER_NAME}', 'python3', '/data/custom_bots/_run_v3.py'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    out, _ = p.communicate({sudo_pw})
    sys.stdout.write(out)
    rc = p.returncode
finally:
    for tmpf in (test_dst, runner_dst):
        if os.path.exists(tmpf):
            os.remove(tmpf)
sys.exit(rc)
"""

    try:
        proc = subprocess.run(
            [
                "ssh",
                "-p",
                ssh_port,
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=NUL",
                f"{ssh_user}@{nas_host}",
                "python -",
            ],
            input=remote_py.encode("utf-8"),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=90,
        )
        out_txt = proc.stdout.decode("utf-8", errors="replace")
        print(out_txt)
        if proc.returncode != 0:
            err_txt = proc.stderr.decode("utf-8", errors="replace")
            if err_txt:
                print("STDERR:", err_txt, file=sys.stderr)
            return proc.returncode
    finally:
        if os.path.exists(askpass_path):
            os.remove(askpass_path)

    res = api_post(api_base, "/api/bot/reload", {"filename": BOT_FILENAME})
    print("RELOAD_OK:", res.get("bot_mode"), "paused=", res.get("paused"))
    return 0


def run_monitored(
    api_base: str,
    scratch_dir: Path,
    log_path: Path,
    mmx_interval_s: float,
    *,
    weapon_focus: str = "ranged",
    summary_action: str = "new_run",
    auto_restart_on_loss: bool = False,
) -> int:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    check_jpg = scratch_dir / "check_now.jpg"
    end_raw = scratch_dir / "end_state_raw.jpg"
    end_radar = scratch_dir / "end_state_radar.jpg"
    combat_ring: deque[tuple[str, bytes, bytes, str]] = deque(maxlen=3)
    last_shop_snap: tuple[str, bytes, bytes] | None = None

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def pause_and_finish(reason: str) -> None:
        log(f"STOP_REASON: {reason}")
        try:
            api_post(api_base, "/api/pause")
            api_post(
                api_base,
                "/api/bot/params",
                {"auto_shop": False, "auto_start_run": False, "auto_restart_on_loss": False},
            )
        except Exception as e:
            log(f"PAUSE_ERR: {e}")
        try:
            raw = api_get_bytes(api_base, "/api/frame.jpg?radar=false")
            radar = api_get_bytes(api_base, "/api/frame.jpg?radar=true")
            end_raw.write_bytes(raw)
            end_radar.write_bytes(radar)
            (scratch_dir / "blackbox_death_modal.jpg").write_bytes(raw)
            (scratch_dir / "blackbox_death_radar.jpg").write_bytes(radar)
            for idx, (ts_s, _r, rad, n_s) in enumerate(combat_ring, start=1):
                (scratch_dir / f"blackbox_pre_death_{idx}.jpg").write_bytes(rad)
                log(f"BLACKBOX: saved blackbox_pre_death_{idx}.jpg (t={ts_s}, note={n_s!r})")
            if last_shop_snap is not None:
                s_ts, s_raw, _s_rad = last_shop_snap
                s_path = scratch_dir / "blackbox_last_shop.jpg"
                s_path.write_bytes(s_raw)
                log(f"BLACKBOX: saved blackbox_last_shop.jpg (t={s_ts})")
                shop_desc = mmx_describe(
                    s_path,
                    "只描述清晰可见内容，看不清写'无'，严禁猜测。简报最后一次商店/升级页：1)波数 2)底部武器栏共几把、是什么武器 3)剩余材料 4)右侧关键属性(生命/护甲/吸血/远程伤害/近战伤害)。",
                )
                log(f"FINAL_MMX_LAST_SHOP: {shop_desc}")
            desc = mmx_describe(
                end_raw,
                "只描述画面中清晰可见的真实内容，看不清或没有的项目写'无'，严禁猜测数字。用1-2句中文汇报：1)界面类型(战斗/商店/升级/宝箱/选人/选武器/选难度/结算赢或输/Xbox系统弹窗) 2)波数与死因怪 3)左上角HP与材料数。",
            )
            log(f"FINAL_MMX_DEATH: {desc}")
        except Exception as e:
            log(f"FINAL_CAPTURE_ERR: {e}")

    api_post(
        api_base,
        "/api/bot/params",
        {
            "player_color": "solo",
            "auto_shop": True,
            "auto_start_run": True,
            "auto_restart_on_loss": auto_restart_on_loss,
            "summary_action": summary_action,
            "weapon_focus": weapon_focus,
            "danger_weight": 3.4,
            "enemy_weight": 2.1,
            "loot_weight": 1.1,
            "shop_action_interval_s": 0.70,
            "debug_overlay_interval_s": 0.22,
        },
    )
    api_post(api_base, "/api/resume")
    log(
        f"WATCHDOG STARTED (v4.0 black-box mode, weapon_focus={weapon_focus}, "
        f"summary_action={summary_action}, auto_restart_on_loss={auto_restart_on_loss})"
    )

    t_start = time.monotonic()
    prev_phase: str | None = None
    phase_since = t_start
    phase_transitions: list[float] = []
    last_note = ""
    last_cards_summary = ""
    note_since = t_start
    run_over_since: float | None = None
    run_won_since: float | None = None
    auto_restarts = 0
    last_restart_ts = 0.0
    last_hash: str | None = None
    hash_since = t_start
    last_mmx = t_start - mmx_interval_s + 15.0  # first VLM check at ~15s
    last_progress = t_start
    waves_entered = 0
    ms_samples: list[float] = []
    hz_samples: list[float] = []
    poll_n = 0

    while True:
        time.sleep(4.0)
        poll_n += 1
        now = time.monotonic()
        elapsed = int(now - t_start)

        try:
            st = api_get_json(api_base, "/api/status")
        except Exception as e:
            pause_and_finish(f"ERROR (status fetch failed: {e})")
            break

        err = st.get("last_error")
        if err:
            pause_and_finish(f"ERROR ({err})")
            break
        if not st.get("browser_connected"):
            pause_and_finish("DISCONNECTED (browser_connected=False)")
            break
        if st.get("paused"):
            log("EXIT: paused externally")
            break

        tel = st.get("telemetry") or {}
        phase = str(tel.get("phase") or "")
        note = str(tel.get("note") or "")
        p_ms = float(tel.get("process_ms") or 0.0)
        hz = float(st.get("actual_hz") or 0.0)
        if p_ms > 0:
            ms_samples.append(p_ms)
        if hz > 0:
            hz_samples.append(hz)

        if "run_won" in note:
            if run_won_since is None:
                run_won_since = now
            elif (now - run_won_since) >= 4.0:
                pause_and_finish(f"RUN_WON (note={note!r})")
                break
        else:
            run_won_since = None

        if "run_over-safe" in note:
            if run_over_since is None:
                run_over_since = now
            elif (now - run_over_since) >= 4.0:
                pause_and_finish(f"RUN_OVER (note={note!r})")
                break
        else:
            run_over_since = None

        if "auto-restart-lost" in note and (now - last_restart_ts) >= 10.0:
            auto_restarts += 1
            last_restart_ts = now
            phase_transitions.clear()
            log(f"AUTO_RESTART #{auto_restarts} triggered on RUN LOST")
            if auto_restarts > 3:
                pause_and_finish(f"MAX_RETRIES_EXCEEDED ({auto_restarts} restarts)")
                break

        if phase != prev_phase:
            log(f"PHASE {prev_phase} -> {phase} (t={elapsed}s, ms={p_ms:.1f}, hz={hz:.1f}, note={note!r})")
            if prev_phase == "shop" and phase == "combat":
                waves_entered += 1
            if prev_phase is not None:
                phase_transitions.append(now)
            prev_phase = phase
            phase_since = now
            last_note = note
            note_since = now
        elif note != last_note:
            last_note = note
            note_since = now

        phase_transitions = [t for t in phase_transitions if (now - t) <= 45.0]
        if len(phase_transitions) >= 6:
            pause_and_finish(f"PHASE_FLAP ({len(phase_transitions)} in 45s, cur={phase}, note={note!r})")
            break

        phase_dur = now - phase_since
        note_dur = now - note_since

        if phase == "shop":
            cards_summary = str((tel.get("extra") or {}).get("cards_summary") or "")
            if cards_summary and cards_summary != last_cards_summary:
                last_cards_summary = cards_summary
                log(f"SHOP_CARDS t={elapsed}s note={note!r} {cards_summary}")
        elif phase == "combat":
            last_cards_summary = ""

        if phase == "shop" and ("idle" in note) and note_dur > 12.0:
            pause_and_finish(f"MENU_IDLE (note={note!r} for {note_dur:.0f}s)")
            break
        if phase == "shop" and (not note.endswith(" wait")) and note_dur > 28.0:
            pause_and_finish(f"SHOP_STALL (same note {note!r} for {note_dur:.0f}s)")
            break
        if phase == "shop" and phase_dur > 75.0:
            pause_and_finish(f"SHOP_STALL (total shop {phase_dur:.0f}s, note={note!r})")
            break
        if phase == "combat" and phase_dur > 105.0:
            pause_and_finish(f"LONG_COMBAT_CHECK (combat {phase_dur:.0f}s, note={note!r})")
            break

        # Black-box flight recorder: ring buffer of last 3 combat radar frames + last Shop frame
        try:
            raw_bb = api_get_bytes(api_base, "/api/frame.jpg?radar=false")
            if phase == "combat":
                radar_bb = api_get_bytes(api_base, "/api/frame.jpg?radar=true")
                combat_ring.append((time.strftime("%H:%M:%S"), raw_bb, radar_bb, note))
            elif phase == "shop" and not any(k in note for k in ("run_over", "run_won", "run_summary", "pause_in_game", "xbox_confirm")):
                if note.startswith("shop") or "buy" in note or "reroll" in note:
                    radar_bb = api_get_bytes(api_base, "/api/frame.jpg?radar=true")
                    last_shop_snap = (time.strftime("%H:%M:%S"), raw_bb, radar_bb)
        except Exception:
            raw_bb = None

        if poll_n % 2 == 0 and raw_bb is not None:
            hsh = hashlib.md5(raw_bb).hexdigest()
            if hsh != last_hash:
                last_hash = hsh
                hash_since = now
            elif (now - hash_since) > 18.0:
                pause_and_finish(f"STATIC_MODAL (identical frame {now - hash_since:.0f}s, note={note!r})")
                break

        if (now - last_progress) >= 32.0:
            med_ms = statistics.median(ms_samples[-30:]) if ms_samples else 0.0
            med_hz = statistics.median(hz_samples[-30:]) if hz_samples else 0.0
            log(f"PROGRESS t={elapsed}s waves={waves_entered} phase={phase} thr={tel.get('threat_count')} loot={tel.get('loot_count')} med_ms={med_ms:.1f} med_hz={med_hz:.1f} note={note!r}")
            last_progress = now

        if (now - last_mmx) >= mmx_interval_s:
            try:
                raw = api_get_bytes(api_base, "/api/frame.jpg?radar=false")
                check_jpg.write_bytes(raw)
                desc = mmx_describe(
                    check_jpg,
                    "只描述画面中清晰可见的真实内容，看不清或没有的项目写'无'，严禁猜测数字。用1-2句中文汇报：1)界面类型(战斗/商店/升级/宝箱/选人/选武器/选难度/结算赢或输/Xbox系统弹窗) 2)波数 3)左上角HP与材料数。",
                )
                log(f"MMX_CHECK t={elapsed}s: {desc}")
            except Exception as e:
                log(f"MMX_CHECK_ERR: {e}")
            last_mmx = now

    if ms_samples:
        s_ms = sorted(ms_samples)
        p95 = s_ms[min(len(s_ms) - 1, int(len(s_ms) * 0.95))]
        log(f"SUMMARY: samples={len(ms_samples)} waves={waves_entered} med_ms={statistics.median(s_ms):.2f} p95_ms={p95:.2f} max_ms={s_ms[-1]:.2f} med_hz={statistics.median(hz_samples) if hz_samples else 0:.1f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy-test", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--nas-host", default=DEFAULT_NAS_HOST)
    parser.add_argument("--ssh-port", default=DEFAULT_SSH_PORT)
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--nas-pass", default=os.environ.get("NAS_SSH_PASS", ""))
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--scratch-dir", default=str(REPO_ROOT / ".tmp_run"))
    parser.add_argument("--log-path", default="")
    parser.add_argument("--mmx-interval", type=float, default=120.0)
    parser.add_argument("--weapon-focus", default="ranged", choices=["ranged", "melee", "any"])
    parser.add_argument("--summary-action", default="new_run", choices=["new_run", "restart"])
    parser.add_argument("--auto-restart-on-loss", action="store_true")
    args = parser.parse_args()

    if args.deploy_test:
        if not args.nas_pass:
            print("ERROR: set NAS_SSH_PASS or pass --nas-pass", file=sys.stderr)
            return 2
        rc = deploy_and_test(args.nas_host, args.ssh_port, args.ssh_user, args.nas_pass, args.api_base)
        if rc != 0:
            return rc

    if args.run:
        sdir = Path(args.scratch_dir)
        lpath = Path(args.log_path) if args.log_path else (sdir / "wave20_run.log")
        return run_monitored(
            args.api_base,
            sdir,
            lpath,
            args.mmx_interval,
            weapon_focus=args.weapon_focus,
            summary_action=args.summary_action,
            auto_restart_on_loss=args.auto_restart_on_loss,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
