from __future__ import annotations

from fastapi import APIRouter, Request
from ..config import GEMINI_API_KEY

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health(request: Request) -> dict:
    jm = request.app.state.job_manager
    caps = await jm.ensure_capabilities()
    return {
        "status": "ok",
        "capabilities": caps,
        "gemini_configured": bool(GEMINI_API_KEY.strip()),
    }
