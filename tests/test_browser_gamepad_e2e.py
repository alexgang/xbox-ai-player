"""End-to-end Playwright Chromium test verifying virtual Xbox gamepad injection & <video> capture."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from xbox_ai_player.agent.base import DemoScriptAgent
from xbox_ai_player.capture.browser_capture import BrowserFrameCapturer, BrowserStreamSession
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.safety import SafetyGuard
from xbox_ai_player.controller.scheduler import PreemptiveActionScheduler
from xbox_ai_player.controller.types import GamepadState
from xbox_ai_player.controller.web_gamepad import WebGamepadBackend
from xbox_ai_player.coop_comms import CoopCommandBus
from xbox_ai_player.runner import DualLoopRunner

# Local test page simulating Xbox Remote Play:
# - renders an animated <canvas> piped into a live <video> element via captureStream()
# - listens for gamepadconnected events
_MOCK_REMOTE_PLAY_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Mock Xbox Remote Play</title></head>
<body style="margin:0;background:#000;">
  <canvas id="src" width="640" height="360" style="display:none;"></canvas>
  <video id="stream" autoplay muted playsinline width="640" height="360"></video>
  <script>
    window.__CONNECTED_EVENTS__ = [];
    window.addEventListener("gamepadconnected", (e) => {
      window.__CONNECTED_EVENTS__.push(e.gamepad ? e.gamepad.id : "missing");
    });

    const canvas = document.getElementById("src");
    const ctx = canvas.getContext("2d");
    let frame = 0;
    function draw() {
      // Left half = Player 1 (blue), Right half = Player 2 / AI (green)
      ctx.fillStyle = "#1e3a8a";
      ctx.fillRect(0, 0, 320, 360);
      ctx.fillStyle = "#166534";
      ctx.fillRect(320, 0, 320, 360);
      ctx.fillStyle = "#facc15";
      ctx.fillRect((frame * 5) % 600, 150, 40, 40);
      frame++;
      requestAnimationFrame(draw);
    }
    draw();

    const video = document.getElementById("stream");
    video.srcObject = canvas.captureStream(30);
    video.play().catch(() => {});
  </script>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_playwright_gamepad_injection_video_capture_and_dual_loop(tmp_path: Path) -> None:
    config = AppConfig(
        browser_channel="chromium",
        profile_dir=tmp_path / "profile",
        headless=True,
        coop_layout="right",
        frame_width=640,
        frame_height=360,
        decision_interval_ms=80,
        show_overlay_hud=True,
    )

    session = BrowserStreamSession(config)
    page = await session.start(url="about:blank")
    try:
        await page.set_content(_MOCK_REMOTE_PLAY_HTML)
        # Wait until <video> has live frames
        await page.wait_for_function("() => window.__AI_FRAME_GRABBER__ && window.__AI_FRAME_GRABBER__.hasVideo()")

        backend = WebGamepadBackend(page)
        safety = SafetyGuard(backend, allow_guide_button=False)
        await backend.connect()

        # 1) Verify navigator.getGamepads()[0] and gamepadconnected event
        pad_info = await page.evaluate(
            """() => {
                const p = navigator.getGamepads()[0];
                return p ? { id: p.id, mapping: p.mapping, index: p.index, connected: p.connected, btnCount: p.buttons.length } : null;
            }"""
        )
        assert pad_info is not None
        assert pad_info["mapping"] == "standard"
        assert pad_info["index"] == 0
        assert pad_info["connected"] is True
        assert pad_info["btnCount"] == 17

        events = await page.evaluate("() => window.__CONNECTED_EVENTS__")
        assert len(events) >= 1

        # 2) Verify button, stick Y-inversion, analog trigger, and GUIDE lock in browser
        await safety.set_state(
            GamepadState(lx=0.75, ly=1.0, rx=-0.5, ry=-0.25, lt=0.9, rt=0.4, buttons=["A", "B", "GUIDE"])
        )
        live = await page.evaluate(
            """() => {
                const p = navigator.getGamepads()[0];
                return {
                    axes: Array.from(p.axes),
                    a: p.buttons[0].pressed,
                    b: p.buttons[1].pressed,
                    lt: p.buttons[6].value,
                    rt: p.buttons[7].value,
                    guide: p.buttons[16].pressed,
                };
            }"""
        )
        assert live["axes"] == [0.75, -1.0, -0.5, 0.25]
        assert live["a"] is True
        assert live["b"] is True
        assert live["lt"] == pytest.approx(0.9, abs=1e-3)
        assert live["rt"] == pytest.approx(0.4, abs=1e-3)
        assert live["guide"] is False  # blocked by SafetyGuard!

        # 3) Verify <video> Canvas capture + right-half split-screen crop
        capturer = BrowserFrameCapturer(page, config)
        frame = await capturer.capture(coop_layout="right")
        assert frame.source == "video_canvas"
        assert len(frame.full_jpeg) > 500
        assert frame.ai_crop_jpeg is not None
        with Image.open(io.BytesIO(frame.ai_crop_jpeg)) as crop_img:
            assert crop_img.size == (320, 360)
            # Right half of mock stream is green (#166534) -> green channel dominates blue
            r, g, b = crop_img.getpixel((160, 40))
            assert g > b and g > r

        # 4) Verify full DualLoopRunner runs 3 cycles cleanly and resets gamepad on exit
        scheduler = PreemptiveActionScheduler(safety, tick_hz=60.0)
        comms = CoopCommandBus(initial_layout="right")
        runner = DualLoopRunner(
            config=config,
            capturer=capturer,
            safety=safety,
            scheduler=scheduler,
            agent=DemoScriptAgent(),
            comms=comms,
        )
        await runner.run(max_cycles=3)

        after_exit = await backend.read_state()
        assert after_exit is not None
        assert after_exit["axes"] == [0.0, 0.0, 0.0, 0.0]
        assert all(not b["pressed"] for b in after_exit["buttons"])
    finally:
        await session.close()
