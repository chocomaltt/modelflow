from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from mfcore.schemas import Graph
from ..jobs.manager import QueueFullError, ValidationFailedError

router = APIRouter(tags=["jobs"])


class ExportRequest(BaseModel):
    format: str
    quantization: str = "none"
    options: dict[str, Any] = {}


@router.post("/api/jobs")
async def create_job(graph: Graph, request: Request) -> dict[str, Any]:
    jm = request.app.state.job_manager
    try:
        rec = await jm.submit_job(graph)
        return {"job_id": rec.id, "status": rec.status, "framework": rec.framework}
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except ValidationFailedError as exc:
        raise HTTPException(status_code=400, detail=exc.result.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/jobs")
async def list_jobs(request: Request) -> list[dict[str, Any]]:
    jm = request.app.state.job_manager
    return [
        {
            "id": j.id,
            "status": j.status,
            "framework": j.framework,
            "created_at": j.created_at,
            "error": j.error,
        }
        for j in sorted(jm.jobs.values(), key=lambda x: x.created_at, reverse=True)
    ]


@router.get("/api/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict[str, Any]:
    jm = request.app.state.job_manager
    try:
        return jm.get_job_details(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/api/jobs/{job_id}/stop")
async def stop_job(job_id: str, request: Request) -> dict[str, Any]:
    jm = request.app.state.job_manager
    try:
        rec = await jm.stop_job(job_id)
        return {"id": rec.id, "status": rec.status}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/api/jobs/{job_id}/export")
async def export_job(job_id: str, req: ExportRequest, request: Request) -> dict[str, Any]:
    jm = request.app.state.job_manager
    try:
        await jm.submit_export(job_id, req.model_dump())
        return {"status": "queued", "job_id": job_id}
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/jobs/{job_id}/files/{filename}")
async def download_job_file(job_id: str, filename: str, request: Request) -> FileResponse:
    jm = request.app.state.job_manager
    try:
        path = jm.allowed_file_path(job_id, filename)
        return FileResponse(path, filename=path.name)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.websocket("/ws/jobs/{job_id}")
async def job_ws(websocket: WebSocket, job_id: str) -> None:
    origin = websocket.headers.get("origin")
    if origin:
        allowed_hosts = {h.strip("[]").lower() for h in getattr(websocket.app.state, "allowed_hosts", ["127.0.0.1", "localhost", "::1"])}
        allowed_hosts.update({"127.0.0.1", "localhost", "::1"})
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").strip("[]").lower()
        if not origin_host or origin_host not in allowed_hosts:
            await websocket.close(code=4403)
            return

    jm = websocket.app.state.job_manager
    try:
        snapshot, queue = jm.subscribe(job_id)
    except FileNotFoundError:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    try:
        for ev in snapshot:
            await websocket.send_json(ev)
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                await websocket.send_json(ev)
            except asyncio.TimeoutError:
                # Keepalive check
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    finally:
        jm.unsubscribe(job_id, queue)
