from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import FRONTEND_DIST
from .jobs.manager import JobManager
from .routers import catalog, datasets, graph, jobs, suggest, system


def create_app(job_manager: JobManager | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jm = job_manager or JobManager()
        app.state.job_manager = jm
        await jm.start()
        try:
            yield
        finally:
            await jm.stop()

    app = FastAPI(title="ModelFlow API", version="0.1.0", lifespan=lifespan)
    app.include_router(system.router)
    app.include_router(catalog.router)
    app.include_router(graph.router)
    app.include_router(datasets.router)
    app.include_router(jobs.router)
    app.include_router(suggest.router)

    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            if full_path.startswith(("api/", "ws/")):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (FRONTEND_DIST / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app


app = create_app()
