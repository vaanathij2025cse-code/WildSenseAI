"""Scientific Investigation Copilot & Adaption status API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import WildSenseError
from backend.engines.research_index import current
from backend.engines.research_engine import recommend
from backend.schemas.research import (
    Category, DatasetQuality, Match, Provenance, Recommendation, RecommendationRequest,
)
from backend.services.ghost_service import GhostDataNotReadyError
from backend.services.research_import import read_evaluation
from backend.services.research_evidence import resolve_evidence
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
        result = service.get_research_status()
        result.research_dataset = current(service.settings).provenance
        if result.research_dataset.verified:
            result.adaption_state = "integration_verified"
            result.adapted_corpus_records = result.research_dataset.indexed_rows
            result.active_reasoning_source = "adaption_enhanced_retrieval"
        result.evaluation_available |= read_evaluation(service.settings) is not None
        return result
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
        result = service.get_evaluation()
        result.research_challenge = read_evaluation(service.settings)
        return result
    except Exception as exc:
        logger.exception("Research evaluation error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load reasoning evaluation: {exc}",
        ) from exc


@router.get("/dataset-summary")
def dataset_summary(service: ScientificReasoningService = Depends(get_reasoning_service)) -> DatasetQuality:
    return current(service.settings).quality


@router.get("/provenance")
def provenance(service: ScientificReasoningService = Depends(get_reasoning_service)) -> Provenance:
    return current(service.settings).provenance


@router.get("/search")
def search(
    q: str = Query(min_length=2, max_length=600, pattern=r"\S"),
    category: Category | None = None,
    top_k: int = Query(3, ge=1, le=10),
    service: ScientificReasoningService = Depends(get_reasoning_service),
) -> list[Match]:
    corpus = current(service.settings)
    if not corpus.index:
        return []
    return corpus.index.search(q, category, top_k, corpus.provenance.threshold)


@router.post("/recommend")
def recommend_investigation(
    payload: RecommendationRequest,
    service: ScientificReasoningService = Depends(get_reasoning_service),
) -> Recommendation:
    try:
        evidence = resolve_evidence(service.settings, payload)
        return recommend(evidence, current(service.settings), payload.top_k)
    except GhostDataNotReadyError as exc:
        raise HTTPException(503, detail="Prepare Ghost survey data and predictions before review") from exc
    except LookupError as exc:
        raise HTTPException(404, detail="No matching observation or allocated Ghost record") from exc
    except (ValueError, TypeError, WildSenseError) as exc:
        raise HTTPException(422, detail="Unable to interpret the supplied model evidence") from exc
