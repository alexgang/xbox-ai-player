"""Playwright persistent session manager and low-latency <video> frame capture."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image
from playwright.async_api import BrowserContext, Page, Playwright, async_playwright

from xbox_ai_player.config import AppConfig, CoopLayout
from xbox_ai_player.controller.web_gamepad import build_init_script

logger = logging.getLogger(__name__)


@dataclass
class CapturedFrame:
    """One captured frame from the Xbox Remote Play stream."""

    full_jpeg: bytes
    ai_crop_jpeg: bytes | None
    timestamp: float
    width: int
    height: int
    source: str  # "video_canvas" | "page_screenshot"


def crop_coop_viewport(
    jpeg_bytes: bytes,
    layout: CoopLayout,
    *,
    jpeg_quality: int = 72,
) -> bytes | None:
    """Crop the AI player's half of a split-screen frame.

    Returns None when layout == 'shared' (no split-screen).
    """
    if layout == "shared":
        return None

    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        w, h = img.size
        if layout == "left":
            box = (0, 0, w // 2, h)
        elif layout == "right":
            box = (w // 2, 0, w, h)
        elif layout == "top":
            box = (0, 0, w, h // 2)
        elif layout == "bottom":
            box = (0, h // 2, w, h)
        else:
            return None

        cropped = img.crop(box)
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue()


class BrowserStreamSession:
    """Manages a persistent Edge/Chrome Playwright browser connected to Xbox Remote Play."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._playwright: Playwright | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("BrowserStreamSession has not been started yet.")
        return self._page

    @property
    def context(self) -> BrowserContext:
        if self._context is None:
            raise RuntimeError("BrowserStreamSession has not been started yet.")
        return self._context

    @property
    def is_connected(self) -> bool:
        """Safely report whether the underlying page/context is alive and open."""
        if self._page is None or self._context is None:
            return False
        try:
            return not self._page.is_closed()
        except Exception:
            return False

    @staticmethod
    async def _close_handles(ctx: BrowserContext | None, pw: Playwright | None) -> None:
        """Best-effort cleanup for Playwright context and driver handles."""
        try:
            if ctx is not None:
                try:
                    await ctx.close()
                except Exception as exc:
                    logger.warning("Browser context close failed: %s: %s", type(exc).__name__, exc)
        finally:
            if pw is not None:
                try:
                    await pw.stop()
                except Exception as exc:
                    logger.warning("Playwright stop failed: %s: %s", type(exc).__name__, exc)

    async def start(self, *, url: str | None = None) -> Page:
        """Launch persistent browser, inject virtual Xbox controller, and navigate."""
        self.config.profile_dir.mkdir(parents=True, exist_ok=True)
        pw: Playwright | None = None
        ctx: BrowserContext | None = None
        page: Page | None = None

        try:
            pw = await async_playwright().start()

            launch_kwargs: dict[str, Any] = {
                "user_data_dir": str(self.config.profile_dir),
                "headless": self.config.headless,
                "viewport": {
                    "width": self.config.viewport_width,
                    "height": self.config.viewport_height,
                },
                "args": [
                    "--disable-blink-features=AutomationControlled",
                    "--autoplay-policy=no-user-gesture-required",
                    "--disable-background-timer-throttling",
                    "--disable-renderer-backgrounding",
                    "--disable-dev-shm-usage",
                ],
            }
            if self.config.browser_channel in ("msedge", "chrome"):
                launch_kwargs["channel"] = self.config.browser_channel
            if self.config.proxy_url:
                launch_kwargs["proxy"] = {"server": self.config.proxy_url}

            ctx = await pw.chromium.launch_persistent_context(**launch_kwargs)

            init_script = build_init_script(
                slot=self.config.gamepad_slot,
                preserve_physical=self.config.preserve_physical_gamepads,
                show_hud=self.config.show_overlay_hud,
                watchdog_timeout_ms=self.config.browser_watchdog_timeout_ms,
            )
            await ctx.add_init_script(init_script)

            page = ctx.pages[0] if ctx.pages else await ctx.new_page()
            target = url or self.config.remote_play_url
            await page.goto(target, wait_until="domcontentloaded")
        except BaseException:
            # Handles both normal exceptions and asyncio.CancelledError without leaking handles
            self._playwright = None
            self._context = None
            self._page = None
            await self._close_handles(ctx, pw)
            raise

        self._playwright = pw
        self._context = ctx
        self._page = page
        return page

    async def close(self) -> None:
        """Close browser context cleanly while preserving cached login profile."""
        ctx = self._context
        pw = self._playwright
        self._page = None
        self._context = None
        self._playwright = None
        await self._close_handles(ctx, pw)


class BrowserFrameCapturer:
    """Grabs low-latency JPEG frames from the active Remote Play <video> element."""

    def __init__(self, page: Page, config: AppConfig) -> None:
        self._page = page
        self.config = config

    async def capture(self, *, coop_layout: CoopLayout | None = None) -> CapturedFrame:
        """Grab one resized JPEG frame, falling back to page screenshot if <video> isn't ready."""
        # T0: Python capture request initiation timestamp taken BEFORE the browser
        # evaluate round-trip (NOT video frame ready). High-resolution monotonic clock
        # (Windows time.monotonic has ~15.6ms granularity).
        now = time.perf_counter()
        layout = coop_layout or self.config.coop_layout
        quality_float = max(0.3, min(0.95, self.config.jpeg_quality / 100.0))

        result = await self._page.evaluate(
            "([w, h, q]) => window.__AI_FRAME_GRABBER__ ? window.__AI_FRAME_GRABBER__.grab(w, h, q) : null",
            [self.config.frame_width, self.config.frame_height, quality_float],
        )

        if isinstance(result, dict) and result.get("base64"):
            raw_jpeg = base64.b64decode(result["base64"])
            crop_jpeg = crop_coop_viewport(
                raw_jpeg, layout, jpeg_quality=self.config.jpeg_quality
            )
            return CapturedFrame(
                full_jpeg=raw_jpeg,
                ai_crop_jpeg=crop_jpeg,
                timestamp=now,
                width=int(result.get("width", self.config.frame_width)),
                height=int(result.get("height", self.config.frame_height)),
                source="video_canvas",
            )

        # Fallback: screenshot page and downscale in Pillow
        png_or_jpeg = await self._page.screenshot(
            type="jpeg",
            quality=self.config.jpeg_quality,
        )
        with Image.open(io.BytesIO(png_or_jpeg)) as img:
            resized = img.resize(
                (self.config.frame_width, self.config.frame_height),
                Image.Resampling.BILINEAR,
            )
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=self.config.jpeg_quality)
            raw_jpeg = buf.getvalue()

        crop_jpeg = crop_coop_viewport(
            raw_jpeg, layout, jpeg_quality=self.config.jpeg_quality
        )
        return CapturedFrame(
            full_jpeg=raw_jpeg,
            ai_crop_jpeg=crop_jpeg,
            timestamp=now,
            width=self.config.frame_width,
            height=self.config.frame_height,
            source="page_screenshot",
        )
