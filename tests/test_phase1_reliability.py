"""Phase 1 reliability regression tests:
1. Latched E-STOP (never auto-cleared by manual_tap, start_bot, or resume; drops stale actions).
2. BrowserStreamSession atomic startup, partial-failure resource cleanup, disconnect detection, and backoff reconnect.
3. Independent browser-side JavaScript gamepad watchdog (getGamepads polling never refreshes control heartbeat).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import xbox_ai_player.capture.browser_capture as browser_capture
import xbox_ai_player.web.manager as manager_mod
from xbox_ai_player.capture.browser_capture import BrowserStreamSession
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import ControllerBackend, SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import ActionPlan, ActionStep, GamepadState
from xbox_ai_player.controller.web_gamepad import WebGamepadBackend
from xbox_ai_player.web.manager import EmergencyStopActiveError, NasServiceManager
from xbox_ai_player.web.server import create_app


class _RecordingBackend(ControllerBackend):
    def __init__(self) -> None:
        self.states: list[GamepadState] = []
        self.reset_count = 0
        self.overlays: list[dict[str, str]] = []

    async def set_state(self, state: GamepadState) -> None:
        self.states.append(state)

    async def reset(self) -> None:
        self.reset_count += 1
        self.states.append(GamepadState())

    async def set_overlay(self, info: dict[str, str]) -> None:
        self.overlays.append(dict(info))

    @property
    def non_neutral_states(self) -> list[GamepadState]:
        return [s for s in self.states if not s.is_neutral()]


class _FakePage:
    def __init__(self, *, closed: bool = False) -> None:
        self._closed = closed

    def is_closed(self) -> bool:
        return self._closed

    def close_now(self) -> None:
        self._closed = True

    async def evaluate(self, script: str, arg: Any = None) -> Any:
        # Minimal model of the injected in-page gamepad shim used by WebGamepadBackend.
        if "pad.setState(payload)" in script or "pad.connect()" in script or "pad.heartbeat()" in script:
            return True
        if "pad.reset()" in script and "getState" in script:
            return {
                "executed": True,
                "verified": True,
                "axes": [0.0, 0.0, 0.0, 0.0],
                "axes_neutral": True,
                "buttons_neutral": True,
                "pressed_buttons": [],
                "nonzero_buttons": [],
                "connected": True,
            }
        if "setOverlay" in script or "getState()" in script:
            return None
        return None


class _FakeSession:
    """Stub BrowserStreamSession tracking start() / close() calls."""

    def __init__(
        self,
        _config: AppConfig,
        *,
        fail_with: Exception | None = None,
    ) -> None:
        self._fail_with = fail_with
        self._page: _FakePage | None = None
        self.start_calls = 0
        self.close_calls = 0

    @property
    def page(self) -> _FakePage:
        if self._page is None:
            raise RuntimeError("BrowserStreamSession has not been started yet.")
        return self._page

    @property
    def is_connected(self) -> bool:
        return self._page is not None and not self._page.is_closed()

    async def start(self, *, url: str | None = None) -> _FakePage:
        self.start_calls += 1
        if self._fail_with is not None:
            raise self._fail_with
        self._page = _FakePage()
        return self._page

    async def close(self) -> None:
        self.close_calls += 1
        if self._page is not None:
            self._page.close_now()
        self._page = None


def _attach_fake_connected_manager(tmp_path: Path) -> tuple[NasServiceManager, _RecordingBackend, _FakeSession]:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    backend = _RecordingBackend()
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0)
    session = _FakeSession(cfg)
    session._page = _FakePage()
    manager._session = session  # type: ignore[assignment]
    manager._backend = backend  # type: ignore[assignment]
    manager._safety = safety
    manager._scheduler = scheduler
    return manager, backend, session


@pytest.mark.asyncio
async def test_latched_estop_blocks_manual_tap_start_and_resume_until_explicit_reset(tmp_path: Path) -> None:
    manager, backend, _session = _attach_fake_connected_manager(tmp_path)
    assert manager._scheduler is not None

    # Queue a valid pending action before E-STOP
    await manager._scheduler.submit_plan(
        ActionPlan(
            tactic="pre-estop-move",
            urgent=False,
            actions=[ActionStep(lx=0.9, buttons=["X"], duration_ms=500, note="stale move")],
        )
    )
    assert manager._scheduler.queue_length == 1

    # Trigger E-STOP -> latches and immediately clears queued actions
    st = await manager.stop_bot(estop=True)
    assert st["estop"] is True
    assert st["control_state"] == "E-STOP"
    assert manager._scheduler.queue_length == 0
    assert backend.non_neutral_states == []

    # Submitting a new plan while latched must also be ignored
    await manager._scheduler.submit_plan(
        ActionPlan(
            tactic="blocked-plan",
            urgent=True,
            actions=[ActionStep(ly=1.0, buttons=["Y"], duration_ms=200)],
        )
    )
    assert manager._scheduler.queue_length == 0

    # Ordinary manual_tap, resume, and start_bot must ALL refuse and emit ZERO non-neutral outputs
    with pytest.raises(EmergencyStopActiveError):
        await manager.manual_tap("A")
    with pytest.raises(EmergencyStopActiveError):
        await manager.set_paused(False)
    with pytest.raises(EmergencyStopActiveError):
        await manager.start_bot()

    assert manager.estop_active is True
    assert backend.non_neutral_states == []

    # Explicit reset clears E-STOP, keeps bot STOPPED, and does NOT replay pre-estop actions
    st_reset = await manager.reset_estop()
    assert st_reset["estop"] is False
    assert st_reset["bot_running"] is False
    assert st_reset["control_state"] == "STOPPED"
    assert manager._scheduler.queue_length == 0
    await manager._scheduler.step_once()
    assert backend.non_neutral_states == []

    # Now manual control works again
    res = await manager.manual_tap("A", duration_ms=80)
    assert res == {"ok": True, "button": "A"}
    assert len(backend.non_neutral_states) == 1
    assert backend.non_neutral_states[0].buttons == ["A"]


def test_estop_api_endpoints_and_control_states(tmp_path: Path) -> None:
    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    app = create_app(manager, auto_open_browser=False)

    with TestClient(app) as client:
        html = client.get("/").text
        assert "解除急停 (Reset E-STOP)" in html
        assert "/api/stop" in html
        assert "/api/browser/open" in html

        r_estop = client.post("/api/estop")
        assert r_estop.status_code == 200
        assert r_estop.json()["estop"] is True
        assert r_estop.json()["control_state"] == "E-STOP"

        assert client.post("/api/manual/tap", json={"button": "A"}).status_code == 409
        assert client.post("/api/resume").status_code == 409
        assert client.post("/api/start", json={"bot_mode": ""}).status_code == 409

        r_reset = client.post("/api/estop/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["estop"] is False
        assert r_reset.json()["control_state"] == "STOPPED"

        r_pause = client.post("/api/pause")
        assert r_pause.status_code == 200
        assert r_pause.json()["control_state"] == "PAUSED"

        r_stop = client.post("/api/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["control_state"] == "STOPPED"
        assert r_stop.json()["paused"] is False


@pytest.mark.asyncio
async def test_browser_startup_failure_cleans_up_and_recovers_without_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeSession] = []

    def _factory(config: AppConfig) -> _FakeSession:
        attempt = len(created)
        fail = OSError(f"launch failed #{attempt + 1}") if attempt < 2 else None
        sess = _FakeSession(config, fail_with=fail)
        created.append(sess)
        return sess

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", _factory)

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)

    # Attempt 1 fails cleanly
    with pytest.raises(OSError, match="launch failed #1"):
        await manager.ensure_browser()
    assert manager.browser_connected is False
    st1 = manager.get_status()
    assert st1["browser_connected"] is False
    assert "OSError: launch failed #1" in (st1["last_error"] or "")
    assert created[0].close_calls == 1

    # Attempt 2 fails cleanly
    with pytest.raises(OSError, match="launch failed #2"):
        await manager.ensure_browser()
    assert manager.browser_connected is False
    assert created[1].close_calls == 1
    assert "OSError: launch failed #2" in (manager.get_status()["last_error"] or "")

    # Attempt 3 succeeds without restarting manager
    ok = await manager.ensure_browser()
    assert ok is True
    assert manager.browser_connected is True
    assert manager.get_status()["last_error"] is None
    assert len(created) == 3

    await manager.shutdown()


@pytest.mark.asyncio
async def test_browser_page_close_detection_and_reconnect_with_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    created: list[_FakeSession] = []
    fail_mode = {"fail": False}

    def _factory(config: AppConfig) -> _FakeSession:
        sess = _FakeSession(
            config,
            fail_with=OSError("transient crash") if fail_mode["fail"] else None,
        )
        created.append(sess)
        return sess

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", _factory)

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(
        cfg,
        vnc_port=0,
        custom_bots_dir=tmp_path,
        reconnect_base_delay_s=1.0,
        reconnect_max_delay_s=4.0,
        clock=lambda: now,
    )

    assert await manager.ensure_browser() is True
    assert manager.get_status()["browser_reconnect_count"] == 0

    # Simulate unexpected page close -> browser_connected must safely drop to False
    created[0].page.close_now()
    assert manager.browser_connected is False

    # Backoff: 1st fail -> wait 1s
    fail_mode["fail"] = True
    with pytest.raises(OSError):
        await manager.ensure_browser(respect_backoff=True)
    assert len(created) == 2
    assert manager.get_status()["browser_retry_after_s"] == pytest.approx(1.0)

    # Before 1s elapses -> skipped without spawning a new session
    now = 100.5
    assert await manager.ensure_browser(respect_backoff=True) is False
    assert len(created) == 2

    # At 1.0s -> 2nd fail -> wait 2s
    now = 101.0
    with pytest.raises(OSError):
        await manager.ensure_browser(respect_backoff=True)
    assert len(created) == 3
    assert manager.get_status()["browser_retry_after_s"] == pytest.approx(2.0)

    # Explicit reconnect bypasses backoff and succeeds cleanly
    fail_mode["fail"] = False
    st = await manager.reconnect_browser()
    assert st["browser_connected"] is True
    assert st["browser_reconnect_count"] == 1
    assert st["browser_retry_after_s"] == 0.0
    assert st["last_error"] is None

    await manager.shutdown()


@pytest.mark.asyncio
async def test_browser_stream_session_cleans_playwright_and_context_on_partial_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _MockPage:
        def is_closed(self) -> bool:
            return False

        async def goto(self, _url: str, wait_until: str = "domcontentloaded") -> None:
            events.append(f"goto:{wait_until}")
            raise OSError("network unreachable")

    class _MockContext:
        pages = [_MockPage()]

        async def add_init_script(self, _script: str) -> None:
            events.append("add_init_script")

        async def close(self) -> None:
            events.append("ctx.close")

    class _MockChromium:
        async def launch_persistent_context(self, **_kwargs: Any) -> _MockContext:
            events.append("launch")
            return _MockContext()

    class _MockPlaywright:
        chromium = _MockChromium()

        async def stop(self) -> None:
            events.append("pw.stop")

    class _MockStarter:
        async def start(self) -> _MockPlaywright:
            events.append("pw.start")
            return _MockPlaywright()

    monkeypatch.setattr(browser_capture, "async_playwright", lambda: _MockStarter())

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    session = BrowserStreamSession(cfg)

    with pytest.raises(OSError, match="network unreachable"):
        await session.start(url="https://example.com")

    assert session.is_connected is False
    assert "ctx.close" in events
    assert "pw.stop" in events
    with pytest.raises(RuntimeError):
        _ = session.page


def test_web_console_stays_reachable_when_browser_launch_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {"fail": True}

    def _factory(config: AppConfig) -> _FakeSession:
        return _FakeSession(
            config,
            fail_with=OSError("edge missing") if state["fail"] else None,
        )

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", _factory)

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    app = create_app(manager, auto_open_browser=True)

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        st = client.get("/api/status").json()
        assert st["browser_connected"] is False
        assert "edge missing" in (st["last_error"] or "")

        r_fail = client.post("/api/browser/open")
        assert r_fail.status_code == 503
        assert "edge missing" in r_fail.json()["detail"]

        state["fail"] = False
        r_ok = client.post("/api/browser/open")
        assert r_ok.status_code == 200
        assert r_ok.json()["browser_connected"] is True
        assert r_ok.json()["last_error"] is None


@pytest.mark.asyncio
async def test_js_watchdog_neutralizes_stuck_inputs_despite_getgamepads_polling(tmp_path: Path) -> None:
    cfg = AppConfig(
        browser_channel="chromium",
        profile_dir=tmp_path / "profile",
        headless=True,
        show_overlay_hud=False,
        browser_watchdog_timeout_ms=250,
    )
    session = BrowserStreamSession(cfg)
    page = await session.start(url="about:blank")
    try:
        backend = WebGamepadBackend(page)
        await backend.connect()

        # Apply non-neutral sticks and buttons
        await backend.set_state(GamepadState(lx=0.85, ly=1.0, rt=0.75, buttons=["A", "B"]))
        st0 = await backend.read_state()
        assert st0 is not None
        assert st0["axes"] == [0.85, -1.0, 0.0, 0.0]
        assert st0["watchdogTripped"] is False
        hb0 = st0["lastControlHeartbeatMs"]

        # Continuously poll navigator.getGamepads() past watchdog timeout without sending control heartbeat
        poll_res = await page.evaluate(
            """async () => {
                const start = performance.now();
                let lastTs = 0;
                while (performance.now() - start < 450) {
                    const p = navigator.getGamepads()[0];
                    lastTs = p ? p.timestamp : 0;
                    await new Promise(r => setTimeout(r, 35));
                }
                const p = navigator.getGamepads()[0];
                return {
                    lastTs,
                    axes: Array.from(p.axes),
                    aPressed: p.buttons[0].pressed,
                    bPressed: p.buttons[1].pressed,
                    rtValue: p.buttons[7].value,
                    meta: window.__AI_GAMEPAD__.getState(),
                };
            }"""
        )
        assert poll_res["axes"] == [0.0, 0.0, 0.0, 0.0]
        assert poll_res["aPressed"] is False
        assert poll_res["bPressed"] is False
        assert poll_res["rtValue"] == 0.0
        assert poll_res["meta"]["watchdogTripped"] is True
        assert poll_res["meta"]["watchdogTripCount"] >= 1
        # getGamepads() MUST NOT have refreshed control heartbeat
        assert poll_res["meta"]["lastControlHeartbeatMs"] == pytest.approx(hb0, abs=1e-3)
        assert poll_res["lastTs"] > hb0

        # Active heartbeat() keeps valid non-neutral input alive past timeout
        await backend.set_state(GamepadState(lx=-0.6, buttons=["X"]))
        for _ in range(4):
            await asyncio.sleep(0.11)
            await backend.heartbeat()
        alive = await backend.read_state()
        assert alive is not None
        assert alive["axes"][0] == pytest.approx(-0.6, abs=1e-3)
        assert alive["buttons"][2]["pressed"] is True
        assert alive["watchdogTripped"] is False
    finally:
        await session.close()


# ---------------------------------------------------------------------------
# Phase 1.1 Hardening Regression Tests (Control Generation, Fail-Closed Reset,
# Cancellation Cleanup, Overflow-Safe Backoff, Force Reconnect, Decision Expiry)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pending_manual_tap_invalidated_by_estop_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()
    entered = asyncio.Event()
    created: list[_FakeSession] = []

    class _GatedSession(_FakeSession):
        async def start(self, *, url: str | None = None) -> _FakePage:
            entered.set()
            await gate.wait()
            return await super().start(url=url)

    def _factory(config: AppConfig) -> _FakeSession:
        sess = _GatedSession(config)
        created.append(sess)
        return sess

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", _factory)

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)

    # T0: manual_tap starts and suspends while waiting for browser initialization
    tap_task = asyncio.create_task(manager.manual_tap("A"))
    await entered.wait()

    # T2: E-STOP triggers (cancels in-flight connect task and bumps control generation)
    await manager.stop_bot(estop=True)
    # T3: Reset E-STOP (bumps generation again)
    st_reset = await manager.reset_estop()
    assert st_reset["estop"] is False
    assert st_reset["control_state"] == "STOPPED"

    # T4/T5: Release gate; the pre-estop tap MUST NOT execute
    gate.set()
    with pytest.raises((EmergencyStopActiveError, asyncio.CancelledError)):
        await tap_task

    assert manager._scheduler is None or manager._scheduler.queue_length == 0
    await manager.shutdown()


@pytest.mark.asyncio
async def test_pending_start_invalidated_by_estop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    gate = asyncio.Event()

    class _SlowSession(_FakeSession):
        async def start(self, *, url: str | None = None) -> _FakePage:
            entered.set()
            await gate.wait()
            return await super().start(url=url)

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", lambda c: _SlowSession(c))

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)

    start_task = asyncio.create_task(manager.start_bot())
    await entered.wait()

    await manager.stop_bot(estop=True)
    gate.set()

    with pytest.raises((EmergencyStopActiveError, asyncio.CancelledError)):
        await start_task

    assert manager.bot_running is False
    assert manager.estop_active is True
    await manager.shutdown()


@pytest.mark.asyncio
async def test_estop_reset_failure_keeps_latched(tmp_path: Path) -> None:
    from xbox_ai_player.web.manager import NeutralizationError

    class _FailingResetBackend(_RecordingBackend):
        fail_reset = True

        async def reset(self) -> None:
            if self.fail_reset:
                raise RuntimeError("backend reset io error")
            await super().reset()

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)
    backend = _FailingResetBackend()
    safety = SafetyGuard(backend)
    scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0)
    session = _FakeSession(cfg)
    session._page = _FakePage()
    manager._session = session  # type: ignore[assignment]
    manager._backend = backend  # type: ignore[assignment]
    manager._safety = safety
    manager._scheduler = scheduler

    st_estop = await manager.stop_bot(estop=True)
    assert st_estop["estop"] is True
    assert st_estop["neutralization_confirmed"] is False

    # Fail-closed: reset_estop MUST keep E-STOP latched & return HTTP 503 via API
    with pytest.raises(NeutralizationError, match="backend reset io error"):
        await manager.reset_estop()
    assert manager.estop_active is True
    assert manager.get_status()["neutralization_confirmed"] is False
    assert "backend reset io error" in (manager.get_status()["last_error"] or "")

    app = create_app(manager, auto_open_browser=False)
    with TestClient(app) as client:
        r_503 = client.post("/api/estop/reset")
        assert r_503.status_code == 503
        assert "backend reset io error" in r_503.json()["detail"]
        st_api = client.get("/api/status").json()
        assert st_api["estop"] is True
        assert st_api["neutralization_confirmed"] is False

        # Once backend recovers, explicit reset confirms neutralization and unlocks
        backend.fail_reset = False
        r_ok = client.post("/api/estop/reset")
        assert r_ok.status_code == 200
        assert r_ok.json()["estop"] is False
        assert r_ok.json()["neutralization_confirmed"] is True
        assert r_ok.json()["control_state"] == "STOPPED"


@pytest.mark.asyncio
async def test_stale_decision_rejected_after_reset(tmp_path: Path) -> None:
    manager, backend, _session = _attach_fake_connected_manager(tmp_path)
    old_gen = manager.get_status()["control_generation"]
    old_sess_gen = manager.get_status()["session_generation"]

    await manager.stop_bot(estop=True)
    await manager.reset_estop()

    accepted = await manager.submit_decision(
        ActionPlan(tactic="stale-ai", urgent=True, actions=[ActionStep(lx=1.0, buttons=["X"], duration_ms=200)]),
        expected_generation=old_gen,
        expected_session_generation=old_sess_gen,
    )
    assert accepted is False
    assert manager.get_status()["stale_decision_drops"] == 1
    assert backend.non_neutral_states == []


@pytest.mark.asyncio
async def test_browser_start_cancelled_during_navigation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    in_goto = asyncio.Event()

    class _HangingPage:
        def is_closed(self) -> bool:
            return False

        async def goto(self, _url: str, wait_until: str = "domcontentloaded") -> None:
            events.append(f"goto:{wait_until}")
            in_goto.set()
            await asyncio.sleep(60.0)

    class _MockContext:
        pages = [_HangingPage()]

        async def add_init_script(self, _script: str) -> None:
            events.append("add_init_script")

        async def close(self) -> None:
            events.append("ctx.close")

    class _MockChromium:
        async def launch_persistent_context(self, **_kwargs: Any) -> _MockContext:
            events.append("launch")
            return _MockContext()

    class _MockPlaywright:
        chromium = _MockChromium()

        async def stop(self) -> None:
            events.append("pw.stop")

    class _MockStarter:
        async def start(self) -> _MockPlaywright:
            events.append("pw.start")
            return _MockPlaywright()

    monkeypatch.setattr(browser_capture, "async_playwright", lambda: _MockStarter())

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    session = BrowserStreamSession(cfg)

    task = asyncio.create_task(session.start(url="https://example.com"))
    await in_goto.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert session.is_connected is False
    assert events.count("ctx.close") == 1
    assert events.count("pw.stop") == 1


@pytest.mark.asyncio
async def test_reconnect_cancelled_by_estop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_start = asyncio.Event()
    created: list[_FakeSession] = []

    class _HangingSession(_FakeSession):
        async def start(self, *, url: str | None = None) -> _FakePage:
            in_start.set()
            await asyncio.sleep(60.0)
            return await super().start(url=url)

    def _factory(config: AppConfig) -> _FakeSession:
        sess = _HangingSession(config)
        created.append(sess)
        return sess

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", _factory)

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(cfg, vnc_port=0, custom_bots_dir=tmp_path)

    recon_task = asyncio.create_task(manager.reconnect_browser())
    await in_start.wait()

    st = await manager.stop_bot(estop=True)
    with pytest.raises(asyncio.CancelledError):
        await recon_task

    assert st["estop"] is True
    assert manager.browser_connected is False
    assert len(created) == 1
    assert created[0].close_calls == 1


@pytest.mark.asyncio
async def test_reconnect_backoff_after_10000_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    fail_mode = {"fail": True}

    monkeypatch.setattr(
        manager_mod,
        "BrowserStreamSession",
        lambda c: _FakeSession(c, fail_with=OSError("down") if fail_mode["fail"] else None),
    )

    cfg = AppConfig(profile_dir=tmp_path / "profile", headless=True, browser_channel="chromium")
    manager = NasServiceManager(
        cfg,
        vnc_port=0,
        custom_bots_dir=tmp_path,
        reconnect_base_delay_s=1.0,
        reconnect_max_delay_s=30.0,
        clock=lambda: now,
    )

    for _ in range(10000):
        with pytest.raises(OSError, match="down"):
            await manager.ensure_browser(respect_backoff=True)
        delay = manager.get_status()["browser_retry_after_s"]
        assert 1.0 <= delay <= 30.0
        now += delay

    # Recovery resets backoff state cleanly
    fail_mode["fail"] = False
    assert await manager.ensure_browser(respect_backoff=True) is True
    assert manager.get_status()["browser_retry_after_s"] == 0.0
    assert manager._retry_delay_s == 0.0
    await manager.shutdown()


@pytest.mark.asyncio
async def test_force_reconnect_invalidates_old_actions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(manager_mod, "BrowserStreamSession", lambda c: _FakeSession(c))
    manager, backend, _session = _attach_fake_connected_manager(tmp_path)
    assert manager._scheduler is not None

    old_gen = manager.get_status()["control_generation"]
    await manager._scheduler.submit_plan(
        ActionPlan(tactic="old-session", urgent=False, actions=[ActionStep(lx=0.8, buttons=["B"], duration_ms=500)])
    )
    assert manager._scheduler.queue_length == 1

    st = await manager.reconnect_browser()
    assert st["browser_connected"] is True
    assert st["control_generation"] > old_gen
    assert backend.reset_count >= 1

    # Old action decision is rejected against the new control generation
    accepted = await manager.submit_decision(
        ActionPlan(tactic="stale-reconnect", urgent=True, actions=[ActionStep(ly=1.0, duration_ms=200)]),
        expected_generation=old_gen,
    )
    assert accepted is False
    await manager.shutdown()


@pytest.mark.asyncio
async def test_reconnect_clears_previous_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot

    monkeypatch.setattr(manager_mod, "BrowserStreamSession", lambda c: _FakeSession(c))
    manager, _backend, _session = _attach_fake_connected_manager(tmp_path)
    bot = BrotatoPotentialFieldBot(BrotatoBotConfig(player_color="orange", weapon_focus="ranged"))
    bot._wave_est = 7
    bot._stuck_lock_frames = 5
    bot._bad_lock_zones.append((0.9, 0.1, 0.08))
    manager._bot = bot
    manager._prev_frame = object()
    old_sess_gen = manager.get_status()["session_generation"]

    st = await manager.reconnect_browser()
    assert st["session_generation"] > old_sess_gen
    assert manager._prev_frame is None
    # Transient tracking state cleared while build strategy / wave estimate preserved
    assert bot._stuck_lock_frames == 0
    assert bot._bad_lock_zones == []
    assert bot._wave_est == 7
    assert bot.cfg.weapon_focus == "ranged"
    await manager.shutdown()


@pytest.mark.asyncio
async def test_watchdog_does_not_mask_expired_decisions() -> None:
    now = 10.0
    backend = _RecordingBackend()
    safety = SafetyGuard(backend, watchdog_timeout_s=1.6, clock=lambda: now)
    scheduler = PreemptiveActionScheduler(
        safety,
        tick_hz=60.0,
        decision_timeout_s=0.3,
        clock=lambda: now,
    )

    long_plan = ActionPlan(
        tactic="stale-long-walk",
        urgent=False,
        actions=[
            ActionStep(lx=1.0, duration_ms=1000, note="step1"),
            ActionStep(ly=1.0, duration_ms=1000, note="step2"),
        ],
    )
    await scheduler.submit_plan(long_plan)

    # Before deadline (0.1s elapsed) -> executes normally
    now = 10.1
    await scheduler.step_once()
    assert backend.states[-1].lx == 1.0
    assert scheduler.expired_plan_count == 0

    # Past decision deadline (0.35s elapsed, no fresh decision) -> drops queue and neutralizes
    now = 10.35
    await scheduler.step_once()
    assert backend.states[-1].is_neutral()
    assert scheduler.queue_length == 0
    assert scheduler.expired_plan_count == 1
