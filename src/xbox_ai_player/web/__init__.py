"""Mobile-friendly NAS Web Console."""

from xbox_ai_player.web.manager import NasServiceManager
from xbox_ai_player.web.server import create_app

__all__ = ["NasServiceManager", "create_app"]
