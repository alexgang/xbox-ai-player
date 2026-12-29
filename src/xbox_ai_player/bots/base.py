"""Base classes for zero-latency local CV bots and hot-reloadable policy plugins."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xbox_ai_player.agent.base import BaseAgent


@dataclass
class BotTelemetry:
    """Real-time diagnostic metrics exposed to the NAS Web Console."""

    bot_name: str = "unknown"
    phase: str = "idle"
    process_ms: float = 0.0
    self_pos: tuple[float, float] = (0.5, 0.5)
    danger_level: float = 0.0
    threat_count: int = 0
    loot_count: int = 0
    stick_vector: tuple[float, float] = (0.0, 0.0)
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    # Phase 2.0B pipeline timing breakdown (T1 -> T2 vision, T2 -> T3 decision).
    vision_ms: float = 0.0
    decision_ms: float = 0.0
    ocr_inference_ms: float = 0.0
    ocr_inference_ran: bool = False


class LocalBotPolicy(BaseAgent):
    """Base class for fast local CV/algorithm bots (0ms API latency, $0 runtime cost)."""

    def __init__(self) -> None:
        self._telemetry = BotTelemetry()
        self._debug_jpeg: bytes | None = None

    @property
    def telemetry(self) -> BotTelemetry:
        return self._telemetry

    @property
    def debug_jpeg(self) -> bytes | None:
        """Latest annotated radar JPEG for the mobile Web Console."""
        return self._debug_jpeg

    def update_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Update tunable runtime parameters from the Web Console."""
        return {}

    def get_params(self) -> dict[str, Any]:
        """Return current tunable parameters for the Web Console."""
        return {}

    def on_session_reset(self) -> None:
        """Reset transient visual/session caches after browser disconnect or reconnect."""
        return None

    @property
    def ocr_cache_false_hits(self) -> int:
        """Heuristic estimate of OCR static-frame cache false hits (overridden by OCR-using bots)."""
        return 0


def load_custom_bot_from_file(script_path: Path, **kwargs: Any) -> LocalBotPolicy:
    """Dynamically load a Gemini-generated LocalBotPolicy plugin from a .py file.

    The plugin file must define a `create_bot(**kwargs) -> LocalBotPolicy` factory
    or a subclass of `LocalBotPolicy`.
    """
    path = Path(script_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Custom bot script not found: {path}")

    module_name = f"xbox_ai_custom_bot_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Python module from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if hasattr(module, "create_bot") and callable(module.create_bot):
        bot = module.create_bot(**kwargs)
        if isinstance(bot, LocalBotPolicy):
            return bot
        raise TypeError("create_bot() must return a LocalBotPolicy instance")

    for obj in vars(module).values():
        if isinstance(obj, type) and issubclass(obj, LocalBotPolicy) and obj is not LocalBotPolicy:
            return obj(**kwargs)

    raise RuntimeError(
        f"No LocalBotPolicy subclass or create_bot() factory found in {path}"
    )
