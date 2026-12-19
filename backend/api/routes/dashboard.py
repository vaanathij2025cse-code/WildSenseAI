"""Real database-derived wildlife intelligence dashboard routes (/api/v1/dashboard)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.core.config import Settings, get_settings
from backend.schemas.observation import DashboardSummaryResponse
from backend.services.observation_service import ObservationService

router = APIRouter(prefix="/v1/dashboard", tags=["Dashboard"])


def get_observation_service(request: Request) -> ObservationService:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return ObservationService(settings=settings)


@router.get(
    "/summary",
    response_model=DashboardSummaryResponse,
    summary="Return real SQLite-derived platform metrics, recent activity, and model readiness",
)
def dashboard_summary(
    service: ObservationService = Depends(get_observation_service),
) -> DashboardSummaryResponse:
    return service.get_dashboard_summary()
