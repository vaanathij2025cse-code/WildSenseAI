"""Health-check API endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Response, status

from backend.core.config import Settings, get_settings
from backend.core.database import check_database_health
from backend.schemas.health import DatabaseHealth, HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service and database health check",
)
def health_check(
    response: Response,
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return service status, configuration metadata, and SQLite connectivity."""
    db_ok, db_detail = check_database_health(settings.sqlite_db_path)

    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
        database=DatabaseHealth(
            engine="sqlite",
            status="ok" if db_ok else "error",
            detail=None if db_ok else db_detail,
        ),
    )
