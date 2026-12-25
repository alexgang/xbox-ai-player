"""Unit tests for GeminiActionAgent, thinking_level normalization, co-op crop, and CoopCommandBus."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from PIL import Image

from xbox_ai_player.agent.base import AgentObservation
from xbox_ai_player.agent.gemini_agent import GeminiActionAgent, resolve_thinking_level
from xbox_ai_player.agent.profiles import (
    GAME_PRESETS,
    apply_preset_to_config,
    build_system_instruction,
)
from xbox_ai_player.capture.browser_capture import CapturedFrame, crop_coop_viewport
from xbox_ai_player.config import AppConfig
from xbox_ai_player.controller.types import ActionPlan, ActionStep
from xbox_ai_player.coop_comms import CoopCommandBus


def _make_jpeg(width: int = 640, height: int = 360) -> bytes:
    img = Image.new("RGB", (width, height), color=(20, 80, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_four_game_presets_configuration() -> None:
    expected = {
        "it_takes_two": ("right", "Ground Pound", "KEEP left stick pushed forward"),
        "overcooked": ("shared", "FIRE EMERGENCY", "LEFTMOST order card"),
        "brotato": ("shared", "AUTO-AIM", "RED X spawn markers"),
        "mortal_kombat": ("shared", "BLOCK!", "Uppercut"),
    }
    for preset_id, (layout, token_a, token_b) in expected.items():
        assert preset_id in GAME_PRESETS
        cfg = AppConfig()
        apply_preset_to_config(cfg, preset_id)
        assert cfg.coop_layout == layout
        prompt = build_system_instruction(cfg)
        assert token_a in prompt
        assert token_b in prompt

    # Mortal Kombat should run faster cadence than It Takes Two
    cfg_mk = AppConfig()
    apply_preset_to_config(cfg_mk, "mortal_kombat")
    cfg_itt = AppConfig()
    apply_preset_to_config(cfg_itt, "it_takes_two")
    assert cfg_mk.decision_interval_ms < cfg_itt.decision_interval_ms


def test_resolve_thinking_level_across_gemini_generations() -> None:
    assert resolve_thinking_level("gemini-3.5-flash-lite", "minimal") == "MINIMAL"
    assert resolve_thinking_level("gemini-3.6-flash", "minimal") == "MINIMAL"
    # Gemini 3.8 Flash rejects MINIMAL -> must auto-upgrade to LOW
    assert resolve_thinking_level("gemini-3.8-flash", "minimal") == "LOW"
    assert resolve_thinking_level("gemini-3.8-flash", "low") == "LOW"
    # Legacy 2.5 does not accept thinking_level
    assert resolve_thinking_level("gemini-2.5-flash", "minimal") is None


def test_crop_coop_viewport_dimensions() -> None:
    raw = _make_jpeg(640, 360)
    assert crop_coop_viewport(raw, "shared") is None

    for layout, expected_size in [
        ("left", (320, 360)),
        ("right", (320, 360)),
        ("top", (640, 180)),
        ("bottom", (640, 180)),
    ]:
        cropped = crop_coop_viewport(raw, layout)  # type: ignore[arg-type]
        assert cropped is not None
        with Image.open(io.BytesIO(cropped)) as im:
            assert im.size == expected_size


def test_coop_command_bus_callouts_and_controls() -> None:
    bus = CoopCommandBus(initial_layout="right", order_ttl_s=30.0)
    assert bus.get_active_order_text() is None

    bus.handle_line("过来拉右边开关")
    assert bus.get_active_order_text() == "过来拉右边开关"

    bus.handle_line("/layout left")
    assert bus.coop_layout == "left"

    bus.handle_line("/pause")
    assert bus.paused is True

    bus.handle_line("/resume")
    assert bus.paused is False

    bus.handle_line("/clear")
    assert bus.get_active_order_text() is None

    bus.handle_line("/stop")
    assert bus.stop_requested is True


@pytest.mark.asyncio
async def test_gemini_agent_structured_response_and_error_fallback() -> None:
    expected_plan = ActionPlan(
        situation="Boss winding up sweep; teammate on left.",
        tactic="dodge-right-and-counter",
        urgent=True,
        actions=[
            ActionStep(lx=1.0, buttons=["B"], duration_ms=160, note="dodge right"),
            ActionStep(lx=-0.4, buttons=["X"], duration_ms=180, note="counter slash"),
        ],
    )

    captured_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(parsed=expected_plan, text=expected_plan.model_dump_json())

    fake_client = SimpleNamespace(models=FakeModels())
    cfg = AppConfig(
        gemini_model="gemini-3.5-flash-lite",
        gemini_thinking_level="minimal",
        coop_layout="right",
        send_dual_frames=True,
    )
    agent = GeminiActionAgent(cfg, client=fake_client)

    raw = _make_jpeg()
    crop = crop_coop_viewport(raw, "right")
    obs = AgentObservation(
        current_frame=CapturedFrame(raw, crop, timestamp=2.0, width=640, height=360, source="video_canvas"),
        previous_frame=CapturedFrame(raw, crop, timestamp=1.8, width=640, height=360, source="video_canvas"),
        coop_layout="right",
        teammate_order="先闪避然后拉右边开关",
        recent_actions=["move(+0.5,+0.0) 200ms"],
    )

    plan = await agent.decide(obs)
    assert plan.urgent is True
    assert len(plan.actions) == 2
    assert plan.actions[0].buttons == ["B"]
    assert len(captured_calls) == 1
    # Verify prev frame + current frame + zoomed right-half crop + prompt are included
    assert any("先闪避然后拉右边开关" in str(part) for part in captured_calls[0]["contents"])

    # Error resilience: API exception should yield a safe neutral fallback instead of crashing
    class FailingModels:
        def generate_content(self, **kwargs):
            raise TimeoutError("simulated network blip")

    failing_agent = GeminiActionAgent(cfg, client=SimpleNamespace(models=FailingModels()))
    fallback_plan = await failing_agent.decide(obs)
    assert fallback_plan.tactic == "fallback-neutral"
    assert fallback_plan.actions[0].to_gamepad_state().is_neutral()
