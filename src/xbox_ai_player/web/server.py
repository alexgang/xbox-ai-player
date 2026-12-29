"""FastAPI mobile-friendly Web Console for controlling the NAS Xbox AI Bot."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from xbox_ai_player.web.manager import (
    EmergencyStopActiveError,
    NasServiceManager,
    NeutralizationError,
)

_INDEX_HTML_PATH = Path(__file__).with_name("index.html")


class StartRequest(BaseModel):
    bot_mode: str = ""
    loop_hz: float | None = None


class CalloutRequest(BaseModel):
    text: str


class ManualTapRequest(BaseModel):
    button: str
    duration_ms: int = 110


class ReloadBotRequest(BaseModel):
    filename: str


def create_app(
    manager: NasServiceManager,
    *,
    auto_open_browser: bool = True,
) -> FastAPI:
    """Create the FastAPI app bound to a NasServiceManager instance."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_open_browser:
            try:
                await manager.ensure_browser()
            except Exception:
                # Allow server to stay reachable so user can inspect status/logs
                pass
        yield
        await manager.shutdown()

    app = FastAPI(title="Xbox AI Partner — NAS Console", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _INDEX_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return manager.get_status()

    @app.get("/api/metrics")
    async def get_metrics() -> dict[str, Any]:
        return manager.get_metrics_snapshot()

    @app.get("/api/metrics/timeline")
    async def get_metrics_timeline(limit: int = Query(default=200, ge=1, le=2048)) -> dict[str, Any]:
        records = manager.get_timeline_records(limit=limit)
        return {"count": len(records), "records": records}

    @app.get("/api/metrics/export/json")
    async def export_metrics_json() -> Response:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return Response(
            content=manager.export_metrics_json_text(),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="xbox_ai_metrics_{stamp}.json"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/metrics/export/csv")
    async def export_metrics_csv() -> Response:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return Response(
            content=manager.export_metrics_csv(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="xbox_ai_timeline_{stamp}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/metrics/export/summary.csv")
    async def export_metrics_summary_csv() -> Response:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return Response(
            content=manager.export_metrics_summary_csv(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="xbox_ai_metrics_summary_{stamp}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/browser/open")
    async def open_browser() -> dict[str, Any]:
        try:
            await manager.ensure_browser()
            return manager.get_status()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/browser/reconnect")
    async def reconnect_browser() -> dict[str, Any]:
        try:
            return await manager.reconnect_browser()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/start")
    async def start_bot(req: StartRequest) -> dict[str, Any]:
        try:
            return await manager.start_bot(bot_mode=req.bot_mode, loop_hz=req.loop_hz)
        except EmergencyStopActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/stop")
    async def stop_bot() -> dict[str, Any]:
        return await manager.stop_bot(estop=False)

    @app.post("/api/estop")
    async def estop() -> dict[str, Any]:
        # Measure request-to-latch latency from this handler's clock timestamp.
        request_started_ts = manager.clock_now()
        return await manager.stop_bot(estop=True, request_started_ts=request_started_ts)

    @app.post("/api/estop/reset")
    async def reset_estop() -> dict[str, Any]:
        try:
            return await manager.reset_estop()
        except NeutralizationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/pause")
    async def pause_bot() -> dict[str, Any]:
        return await manager.set_paused(True)

    @app.post("/api/resume")
    async def resume_bot() -> dict[str, Any]:
        try:
            return await manager.set_paused(False)
        except EmergencyStopActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/callout")
    async def send_callout(req: CalloutRequest) -> dict[str, Any]:
        msg = manager.submit_callout(req.text)
        return {"message": msg, "status": manager.get_status()}

    @app.post("/api/bot/params")
    async def update_params(params: dict[str, Any]) -> dict[str, Any]:
        updated = manager.update_bot_params(params)
        return {"params": updated}

    @app.post("/api/bot/reload")
    async def reload_custom_bot(req: ReloadBotRequest) -> dict[str, Any]:
        try:
            return manager.load_custom_script(req.filename)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/manual/tap")
    async def manual_tap(req: ManualTapRequest) -> dict[str, Any]:
        try:
            return await manager.manual_tap(req.button, duration_ms=req.duration_ms)
        except EmergencyStopActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/frame.jpg")
    async def get_frame(radar: bool = Query(default=True)) -> Response:
        jpeg = manager.get_frame_jpeg(radar=radar)
        if not jpeg:
            return Response(status_code=204)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    return app
