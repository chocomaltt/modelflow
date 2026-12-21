from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import ALLOWED_HOSTS, FRONTEND_DIST
from .jobs.manager import JobManager
from .routers import catalog, datasets, graph, jobs, suggest, system

CSRF_HEADER_NAME = "x-modelflow-csrf"
CSRF_HEADER_VALUE = "1"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def create_app(
    job_manager: JobManager | None = None,
    allowed_hosts: list[str] | None = None,
    require_csrf: bool = True,
) -> FastAPI:
    hosts = list(allowed_hosts) if allowed_hosts is not None else list(ALLOWED_HOSTS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jm = job_manager or JobManager()
        app.state.job_manager = jm
        app.state.allowed_hosts = hosts
        await jm.start()
        try:
            yield
        finally:
            await jm.stop()

    app = FastAPI(title="ModelFlow API", version="0.1.0", lifespan=lifespan)
    app.state.allowed_hosts = hosts
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.middleware("http")
    async def csrf_and_security_headers(request: Request, call_next):
        if (
            require_csrf
            and request.url.path.startswith("/api/")
            and request.method.upper() not in SAFE_METHODS
            and request.headers.get(CSRF_HEADER_NAME) != CSRF_HEADER_VALUE
        ):
            response = JSONResponse(
                status_code=403,
                content={"detail": "Missing or invalid X-ModelFlow-CSRF header"},
            )
        else:
            response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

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
