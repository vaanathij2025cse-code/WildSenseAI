"""Local alert listing, inspection, and review lifecycle routes (/api/v1/alerts)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.core.config import Settings, get_settings
from backend.schemas.alert import (
    AlertRecord,
    AlertSeverity,
    AlertStatus,
    AlertStatusUpdateRequest,
    PaginatedAlertsResponse,
)
from backend.services.alert_service import AlertService

router = APIRouter(prefix="/v1/alerts", tags=["Alert Management"])


def get_alert_service(request: Request) -> AlertService:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return AlertService(settings=settings)


@router.get(
    "",
    response_model=PaginatedAlertsResponse,
    summary="List local alerts with optional status, severity, and rule filters",
)
def list_alerts(
    status_filter: AlertStatus | None = Query(default=None, alias="status"),
    severity: AlertSeverity | None = Query(default=None),
    rule_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service: AlertService = Depends(get_alert_service),
) -> PaginatedAlertsResponse:
    return service.list_alerts(
        status=status_filter, severity=severity, rule_id=rule_id, limit=limit, offset=offset
    )


@router.get(
    "/{alert_id}",
    response_model=AlertRecord,
    summary="Retrieve full details for one local alert",
)
def get_alert(
    alert_id: str,
    service: AlertService = Depends(get_alert_service),
) -> AlertRecord:
    alert = service.get_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert '{alert_id}' not found.")
    return alert


@router.patch(
    "/{alert_id}/status",
    response_model=AlertRecord,
    summary="Update alert status (open, acknowledged, resolved, dismissed)",
)
def update_alert_status(
    alert_id: str,
    payload: AlertStatusUpdateRequest,
    service: AlertService = Depends(get_alert_service),
) -> AlertRecord:
    updated = service.update_alert_status(alert_id, payload)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert '{alert_id}' not found.")
    return updated
