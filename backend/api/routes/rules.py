"""Declarative decision rule listing, evaluation, and configuration routes (/api/v1/rules)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.core.config import Settings, get_settings
from backend.schemas.alert import (
    DecisionRule,
    EvaluateRulesRequest,
    EvaluateRulesResponse,
    RulePatchRequest,
)
from backend.services.alert_service import AlertService
from backend.services.observation_service import ObservationService

router = APIRouter(prefix="/v1/rules", tags=["Decision Rules"])


def get_alert_service(request: Request) -> AlertService:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return AlertService(settings=settings)


def get_observation_service(request: Request) -> ObservationService:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return ObservationService(settings=settings)


@router.get(
    "",
    response_model=list[DecisionRule],
    summary="List all configured wildlife decision rule profiles",
)
def list_rules(service: AlertService = Depends(get_alert_service)) -> list[DecisionRule]:
    return service.list_rules()


@router.post(
    "/evaluate",
    response_model=EvaluateRulesResponse,
    summary="Evaluate enabled decision rules against persisted observations",
)
def evaluate_rules(
    payload: EvaluateRulesRequest,
    obs_service: ObservationService = Depends(get_observation_service),
) -> EvaluateRulesResponse:
    return obs_service.evaluate_rules(payload)


@router.patch(
    "/{rule_id}",
    response_model=DecisionRule,
    summary="Enable/disable or tune severity and cooldown on a configured decision rule",
)
def patch_rule(
    rule_id: str,
    payload: RulePatchRequest,
    service: AlertService = Depends(get_alert_service),
) -> DecisionRule:
    updated = service.patch_rule(rule_id, payload)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Rule '{rule_id}' not found.")
    return updated
