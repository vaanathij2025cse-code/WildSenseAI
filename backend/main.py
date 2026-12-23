
"""FastAPI application factory and entrypoint for WildSense AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes.alerts import router as alerts_router
from backend.api.routes.analytics import router as analytics_router
from backend.api.routes.audio import router as audio_router
from backend.api.routes.birdnet import router as birdnet_router
from backend.api.routes.dashboard import router as dashboard_router
from backend.api.routes.datasets import router as datasets_router
from backend.api.routes.discovery import router as discovery_router
from backend.api.routes.fusion import router as fusion_router
from backend.api.routes.ghost import router as ghost_router
from backend.api.routes.health import router as health_router
from backend.api.routes.media import router as media_router
from backend.api.routes.observations import router as observations_router
from backend.api.routes.research import router as research_router
from backend.api.routes.rules import router as rules_router
from backend.api.routes.vision import router as vision_router
from backend.api.routes.wildlife import router as wildlife_router
from backend.core.config import Settings, get_settings
from backend.core.database import init_database
from backend.core.logging_config import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging and SQLite storage when the application starts."""
    settings: Settings = app.state.settings
    logger = setup_logging(settings.log_level)
    init_database(settings.sqlite_db_path)
    logger.info(
        "Started %s v%s in %s mode",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the WildSense AI FastAPI application."""
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(
        health_router,
        prefix=resolved_settings.api_prefix
    )
    app.include_router(
        vision_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        audio_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        birdnet_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        fusion_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        wildlife_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        analytics_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        observations_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        alerts_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        rules_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        dashboard_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        datasets_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        discovery_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        research_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        ghost_router,
        prefix=resolved_settings.api_prefix,
    )
    app.include_router(
        media_router,
        prefix=resolved_settings.api_prefix,
    )

    dist_dir = (resolved_settings.project_root / "frontend" / "dist").resolve()
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    @app.get("/saved-results", include_in_schema=False)
    def saved_results():
        page = resolved_settings.project_root / "public-demo/index.html"
        if page.is_file():
            return FileResponse(page)
        return FileResponse(resolved_settings.project_root / "evaluation/results/final_summary.json")

    @app.get("/restore", include_in_schema=False)
    def restoration():
        return FileResponse(resolved_settings.project_root / "docs/ASSET_RESTORATION.md", media_type="text/plain")

    @app.get("/", include_in_schema=False)
    def root():
        index_file = dist_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return {
            "project": "WildSense AI",
            "status": "running",
            "message": "Wildlife Intelligence API is ready",
        }

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        api_prefix_clean = resolved_settings.api_prefix.strip("/")
        if api_prefix_clean and (
            full_path == api_prefix_clean or full_path.startswith(f"{api_prefix_clean}/")
        ):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API endpoint not found")

        index_file = dist_dir / "index.html"
        if index_file.is_file():
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_relative_to(dist_dir) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(index_file)

        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    return app


app = create_app()
