"""Agent interface and built-in offline demo agent for pipeline testing."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

from xbox_ai_player.capture.browser_capture import CapturedFrame
from xbox_ai_player.config import CoopLayout
from xbox_ai_player.controller.types import ActionPlan, ActionStep


@dataclass
class AgentObservation:
    """Bundled sensory context passed into an Agent on each decision cycle."""

    current_frame: CapturedFrame
    previous_frame: CapturedFrame | None = None
    coop_layout: CoopLayout = "right"
    teammate_order: str | None = None
    recent_actions: list[str] = field(default_factory=list)


class BaseAgent(abc.ABC):
    """Pluggable policy interface (VLM, hybrid CV+VLM, or scripted test agent)."""

    @abc.abstractmethod
    async def decide(self, obs: AgentObservation) -> ActionPlan:
        """Produce the next short-horizon ActionPlan from the latest frames."""


class DemoScriptAgent(BaseAgent):
    """Offline test agent that cycles safe movement/camera patterns without API calls."""

    def __init__(self) -> None:
        self._step_index = 0

    async def decide(self, obs: AgentObservation) -> ActionPlan:
        idx = self._step_index % 4
        self._step_index += 1

        if idx == 0:
            return ActionPlan(
                situation="Demo mode: sweeping left stick right and tapping A.",
                tactic="demo-right-jump",
                urgent=False,
                actions=[
                    ActionStep(lx=0.8, ly=0.0, duration_ms=300, note="move right"),
                    ActionStep(lx=0.8, ly=0.0, buttons=["A"], duration_ms=140, note="jump"),
                ],
            )
        if idx == 1:
            return ActionPlan(
                situation="Demo mode: sweeping left stick forward and pressing X.",
                tactic="demo-forward-attack",
                urgent=False,
                actions=[
                    ActionStep(lx=0.0, ly=0.85, duration_ms=300, note="move forward"),
                    ActionStep(lx=0.0, ly=0.5, buttons=["X"], duration_ms=140, note="light attack"),
                ],
            )
        if idx == 2:
            return ActionPlan(
                situation="Demo mode: dodging left with B.",
                tactic="demo-dodge-left",
                urgent=True,
                actions=[
                    ActionStep(lx=-0.9, ly=0.0, buttons=["B"], duration_ms=180, note="dodge left"),
                    ActionStep(lx=-0.4, ly=0.2, duration_ms=220, note="recover"),
                ],
            )
        return ActionPlan(
            situation="Demo mode: rotating camera gently.",
            tactic="demo-camera",
            urgent=False,
            actions=[
                ActionStep(rx=0.4, ry=0.0, duration_ms=260, note="pan camera"),
                ActionStep(duration_ms=180, note="pause neutral"),
            ],
        )
