"""Zero-latency local CV/algorithm bots and hot-reload plugin loader."""

from xbox_ai_player.bots.base import BotTelemetry, LocalBotPolicy, load_custom_bot_from_file
from xbox_ai_player.bots.brotato_bot import BrotatoBotConfig, BrotatoPotentialFieldBot

__all__ = [
    "BotTelemetry",
    "BrotatoBotConfig",
    "BrotatoPotentialFieldBot",
    "LocalBotPolicy",
    "load_custom_bot_from_file",
]
