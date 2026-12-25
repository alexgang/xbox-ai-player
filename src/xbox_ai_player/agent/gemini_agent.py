"""Low-latency Gemini multimodal agent using the official google-genai SDK."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from xbox_ai_player.agent.base import AgentObservation, BaseAgent
from xbox_ai_player.agent.profiles import build_system_instruction
from xbox_ai_player.config import AppConfig, ThinkingLevel
from xbox_ai_player.controller.types import ActionPlan, ActionStep

# Models that reject MINIMAL thinking_level and require at least LOW
_MODELS_WITHOUT_MINIMAL_THINKING = (
    "gemini-3.8-flash",
    "gemini-3.1-pro",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-argon",
)


def resolve_thinking_level(model: str, requested: ThinkingLevel) -> str | None:
    """Normalize thinking_level for the chosen Gemini model.

    - Gemini 3.5 Flash-Lite / 3.6 Flash support MINIMAL/LOW/MEDIUM/HIGH.
    - Gemini 3.8 Flash / Gemini 4 models reject MINIMAL -> auto-upgrade to LOW.
    - Legacy Gemini 2.5 models do not support thinking_level -> return None.
    """
    m = model.strip().lower()
    if "gemini-2." in m or "gemini-1." in m:
        return None
    level = requested.strip().lower()
    if level == "minimal" and any(prefix in m for prefix in _MODELS_WITHOUT_MINIMAL_THINKING):
        level = "low"
    return level.upper()


class GeminiActionAgent(BaseAgent):
    """Real-time multimodal Xbox co-op agent backed by Gemini (google-genai SDK)."""

    def __init__(
        self,
        config: AppConfig,
        *,
        client: Any | None = None,
    ) -> None:
        self.config = config
        self._system_instruction = build_system_instruction(config)
        self._client = client
        self._last_latency_ms: float = 0.0
        self._call_count: int = 0
        self._total_latency_ms: float = 0.0

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    @property
    def avg_latency_ms(self) -> float:
        if self._call_count == 0:
            return 0.0
        return self._total_latency_ms / self._call_count

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google import genai

        api_key = self.config.gemini_api_key
        if not api_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY. Set it in .env or pass --api-key before running GeminiActionAgent."
            )
        self._client = genai.Client(api_key=api_key)
        return self._client

    def _build_contents(self, obs: AgentObservation) -> list[Any]:
        """Assemble concise multimodal parts: optional prev frame, current frame, co-op crop, and state prompt."""
        from google.genai import types

        parts: list[Any] = []

        if self.config.send_dual_frames and obs.previous_frame is not None:
            dt_ms = max(1, int((obs.current_frame.timestamp - obs.previous_frame.timestamp) * 1000))
            parts.append(f"Frame T-{dt_ms}ms (previous full screen):")
            parts.append(
                types.Part.from_bytes(
                    data=obs.previous_frame.full_jpeg,
                    mime_type="image/jpeg",
                )
            )

        parts.append("Frame T=0ms (CURRENT full screen):")
        parts.append(
            types.Part.from_bytes(
                data=obs.current_frame.full_jpeg,
                mime_type="image/jpeg",
            )
        )

        if obs.current_frame.ai_crop_jpeg is not None and obs.coop_layout != "shared":
            parts.append(
                f"ZOOMED VIEW of YOUR split-screen ({obs.coop_layout} half — focus here for your character's precise movement/combat):"
            )
            parts.append(
                types.Part.from_bytes(
                    data=obs.current_frame.ai_crop_jpeg,
                    mime_type="image/jpeg",
                )
            )

        recent = ", ".join(obs.recent_actions[-4:]) if obs.recent_actions else "none"
        order_block = (
            f"HUMAN TEAMMATE LATEST CALLOUT (TOP PRIORITY): {obs.teammate_order}\n"
            if obs.teammate_order
            else "Human teammate callout: none (cooperate autonomously).\n"
        )
        prompt = (
            f"{order_block}"
            f"Your recent executed inputs: {recent}\n"
            "Return the next real-time ActionPlan JSON for the upcoming 450-1000ms."
        )
        parts.append(prompt)
        return parts

    def _build_generate_config(self) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": self._system_instruction,
            "response_mime_type": "application/json",
            "response_schema": ActionPlan,
        }
        level = resolve_thinking_level(
            self.config.gemini_model,
            self.config.gemini_thinking_level,
        )
        if level is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def parse_response(response: Any) -> ActionPlan:
        """Extract ActionPlan safely from google-genai response."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, ActionPlan):
            return parsed

        text = getattr(response, "text", None) or ""
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()

        if text:
            return ActionPlan.model_validate_json(text)

        return ActionPlan(
            situation="empty model response",
            tactic="safe-neutral",
            urgent=False,
            actions=[ActionStep(duration_ms=150, note="neutral fallback")],
        )

    async def decide(self, obs: AgentObservation) -> ActionPlan:
        """Run one non-blocking Gemini inference call with timeout and graceful fallback."""
        client = self._get_client()
        contents = self._build_contents(obs)
        gen_config = self._build_generate_config()

        t0 = time.monotonic()

        def _invoke() -> Any:
            return client.models.generate_content(
                model=self.config.gemini_model,
                contents=contents,
                config=gen_config,
            )

        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(_invoke),
                timeout=self.config.gemini_timeout_s,
            )
            plan = self.parse_response(response)
            if not plan.actions:
                plan.actions = [ActionStep(duration_ms=160, note="brief wait")]
        except Exception as exc:
            plan = ActionPlan(
                situation=f"inference error: {type(exc).__name__}",
                tactic="fallback-neutral",
                urgent=False,
                actions=[ActionStep(duration_ms=200, note="safe neutral")],
            )
        finally:
            dt_ms = (time.monotonic() - t0) * 1000.0
            self._last_latency_ms = dt_ms
            self._call_count += 1
            self._total_latency_ms += dt_ms

        return plan
