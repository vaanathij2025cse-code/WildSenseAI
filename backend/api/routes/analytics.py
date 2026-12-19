"""Phase 6A advanced ML & biodiversity analytics API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InferenceError, InvalidMediaError, WildSenseError
from backend.schemas.analytics import (
    AnalyticsStatus,
    AnomalyDetectRequest,
    AnomalyResult,
    AnomalyTrainingRequest,
    BiodiversityRequest,
    BiodiversitySummary,
    ClusterRequest,
    ClusterResult,
    EmbeddingRecord,
    SimilarityRequest,
    SimilarityResult,
)
from backend.services.analytics_service import AnalyticsService

router = APIRouter(prefix="/v1/analytics", tags=["ML & Biodiversity Analytics"])


def get_analytics_service(request: Request) -> AnalyticsService:
    """Provide an AnalyticsService bound to active application settings."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return AnalyticsService(settings=settings)


def _raise_http_for_analytics_error(exc: Exception) -> None:
    if isinstance(exc, InvalidMediaError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, (InferenceError, WildSenseError)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    raise exc


@router.get(
    "/status",
    response_model=AnalyticsStatus,
    summary="Inspect offline ML libraries, stored acoustic embeddings, and trained anomaly baselines",
)
def analytics_status(
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsStatus:
    """Return Phase 6A analytics library versions, stored embedding counts, and persisted baselines."""
    return service.get_status()


@router.get(
    "/embeddings",
    response_model=list[EmbeddingRecord],
    summary="List stored L2-normalized acoustic embeddings from SQLite",
)
def list_stored_embeddings(
    model_name: str | None = Query(default=None),
    sensor_zone: str | None = Query(default=None),
    level: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    service: AnalyticsService = Depends(get_analytics_service),
) -> list[EmbeddingRecord]:
    """List persisted acoustic embeddings with optional model, zone, and level filters."""
    return service.embedding_engine.list_embeddings(
        model_name=model_name, sensor_zone=sensor_zone, level=level, limit=limit
    )


@router.post(
    "/embeddings",
    response_model=list[EmbeddingRecord],
    summary="Validate, L2-normalize, and persist acoustic embeddings into SQLite",
)
def store_embeddings(
    records: list[EmbeddingRecord],
    service: AnalyticsService = Depends(get_analytics_service),
) -> list[EmbeddingRecord]:
    """Validate and persist one or more embedding records into SQLite."""
    try:
        return service.store_embeddings(records)
    except (InvalidMediaError, InferenceError, WildSenseError) as exc:
        _raise_http_for_analytics_error(exc)


@router.post(
    "/similarity",
    response_model=SimilarityResult,
    summary="Cosine similarity search over historical or inline 1024-D YAMNet embeddings",
)
def search_similarity(
    payload: SimilarityRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> SimilarityResult:
    """Rank compatible reference acoustic embeddings by L2-normalized cosine similarity."""
    try:
        return service.similarity_search(payload)
    except (InvalidMediaError, InferenceError, WildSenseError) as exc:
        _raise_http_for_analytics_error(exc)


@router.post(
    "/anomaly/train",
    response_model=AnomalyResult,
    summary="Train and persist a scikit-learn Isolation Forest acoustic baseline",
)
def train_anomaly_detector(
    payload: AnomalyTrainingRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnomalyResult:
    """Fit and persist an offline Isolation Forest model when baseline sample requirements are met."""
    try:
        return service.train_anomaly_baseline(payload)
    except (InvalidMediaError, InferenceError, WildSenseError) as exc:
        _raise_http_for_analytics_error(exc)


@router.post(
    "/anomaly/detect",
    response_model=AnomalyResult,
    summary="Score acoustic embeddings against a persisted Isolation Forest baseline",
)
def detect_anomalies(
    payload: AnomalyDetectRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnomalyResult:
    """Compute Isolation Forest decision scores and anomaly flags against a saved baseline."""
    try:
        return service.detect_anomalies(payload)
    except (InvalidMediaError, InferenceError, WildSenseError) as exc:
        _raise_http_for_analytics_error(exc)


@router.post(
    "/cluster",
    response_model=ClusterResult,
    summary="Cluster normalized acoustic embeddings using cosine DBSCAN + 2D PCA visualization",
)
def cluster_embeddings(
    payload: ClusterRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> ClusterResult:
    """Run cosine-distance DBSCAN over embeddings and compute separate 2D PCA coordinates."""
    try:
        return service.cluster_embeddings(payload)
    except (InvalidMediaError, InferenceError, WildSenseError) as exc:
        _raise_http_for_analytics_error(exc)


@router.post(
    "/biodiversity",
    response_model=BiodiversitySummary,
    summary="Compute species richness, Shannon H', Gini-Simpson, and activity distributions",
)
def biodiversity_analytics(
    payload: BiodiversityRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> BiodiversitySummary:
    """Aggregate species diversity indices over standardized detection events or fused observations."""
    try:
        return service.compute_biodiversity(payload)
    except (InvalidMediaError, InferenceError, WildSenseError) as exc:
        _raise_http_for_analytics_error(exc)
