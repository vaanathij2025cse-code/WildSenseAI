
"""FastAPI application factory and entrypoint for WildSense AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes.analytics import router as analytics_router
from backend.api.routes.audio import router as audio_router
from backend.api.routes.birdnet import router as birdnet_router
from backend.api.routes.fusion import router as fusion_router
from backend.api.routes.health import router as health_router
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

    @app.get("/")
    def root():
        return {
            "project": "WildSense AI",
            "status": "running",
            "message": "Wildlife Intelligence API is ready"
        }

    return app


app = create_app()
