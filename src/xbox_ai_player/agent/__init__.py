"""AI agents and game-specific co-op prompt profiles."""

from xbox_ai_player.agent.base import AgentObservation, BaseAgent, DemoScriptAgent
from xbox_ai_player.agent.gemini_agent import GeminiActionAgent, resolve_thinking_level
from xbox_ai_player.agent.profiles import (
    GAME_PRESETS,
    GamePreset,
    apply_preset_to_config,
    build_system_instruction,
    get_game_preset,
)

__all__ = [
    "AgentObservation",
    "BaseAgent",
    "DemoScriptAgent",
    "GAME_PRESETS",
    "GamePreset",
    "GeminiActionAgent",
    "apply_preset_to_config",
    "build_system_instruction",
    "get_game_preset",
    "resolve_thinking_level",
]
