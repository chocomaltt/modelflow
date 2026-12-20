from __future__ import annotations

from fastapi import APIRouter, Request

from mfcore.catalog import get_catalog

router = APIRouter(prefix="/api", tags=["catalog"])


@router.get("/catalog")
async def catalog(request: Request) -> dict:
    jm = request.app.state.job_manager
    caps = await jm.ensure_capabilities()
    return get_catalog(caps)
