"""Scientific Investigation Copilot & Adaption status API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.core.config import Settings, get_settings
from backend.schemas.scientific_reasoning import (
    AdaptionEvaluationResponse,
    AdaptionStatusResponse,
    ResearchStatusResponse,
    ScientificExplainRequest,
    ScientificExplanationResponse,
)
from backend.services.scientific_reasoning_service import ScientificReasoningService

logger = logging.getLogger("wildsense.api.research")

router = APIRouter(prefix="/v1/research", tags=["Scientific Investigation Copilot"])


def get_reasoning_service(request: Request) -> ScientificReasoningService:
    """Provide a ScientificReasoningService bound to active application settings."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return ScientificReasoningService(settings=settings)


@router.get(
    "/status",
    response_model=ResearchStatusResponse,
    summary="Inspect Scientific Investigation Copilot corpus, mode, and sample examples",
)
def research_status(
    service: ScientificReasoningService = Depends(get_reasoning_service),
) -> ResearchStatusResponse:
    """Return active reasoning mode, corpus sizes, validation report, and limitations."""
    try:
        return service.get_research_status()
    except Exception as exc:
        logger.exception("Research status error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read research status: {exc}",
        ) from exc


@router.get(
    "/adaption/status",
    response_model=AdaptionStatusResponse,
    summary="Inspect Adaption AI integration state, dataset readiness, and artifact provenance",
)
def adaption_status(
    service: ScientificReasoningService = Depends(get_reasoning_service),
) -> AdaptionStatusResponse:
    """Report real Adaption integration status without exposing API keys or triggering paid jobs."""
    try:
        return service.get_adaption_status()
    except Exception as exc:
        logger.exception("Adaption status error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read Adaption status: {exc}",
        ) from exc


@router.post(
    "/explain",
    response_model=ScientificExplanationResponse,
    summary="Generate grounded scientific investigation guidance for a BioNovel observation",
)
def explain_discovery(
    payload: ScientificExplainRequest,
    service: ScientificReasoningService = Depends(get_reasoning_service),
) -> ScientificExplanationResponse:
    """Produce a grounded explanation & retrieval provenance without altering BioNovel's decision."""
    try:
        return service.explain_observation(payload)
    except Exception as exc:
        logger.exception("Scientific explanation error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate scientific explanation: {exc}",
        ) from exc


@router.get(
    "/evaluation",
    response_model=AdaptionEvaluationResponse,
    summary="Inspect before-and-after reasoning evaluation metrics on isolated eval set",
)
def research_evaluation(
    service: ScientificReasoningService = Depends(get_reasoning_service),
) -> AdaptionEvaluationResponse:
    """Return saved or computed reasoning evaluation metrics (never uses frozen Phase 3 test split)."""
    try:
        return service.get_evaluation()
    except Exception as exc:
        logger.exception("Research evaluation error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load reasoning evaluation: {exc}",
        ) from exc
