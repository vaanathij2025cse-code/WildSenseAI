"""Pydantic schemas for Phase 6A advanced ML and biodiversity analytics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusedObservation


class EmbeddingRecord(BaseModel):
    """Validated acoustic embedding vector paired with model provenance and context."""

    embedding_id: str = Field(default_factory=lambda: str(uuid4()))
    source: str = Field(..., min_length=1)
    observation_id: str | None = None
    level: Literal["recording", "segment"] = "recording"
    segment_index: int | None = Field(default=None, ge=0)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=0.0)
    model_name: str = Field(default="yamnet-tflite", min_length=1)
    model_version: str = Field(default="1.0", min_length=1)
    embedding_dim: int = Field(default=1024, ge=1)
    normalized: bool = False
    vector: list[float] = Field(..., min_length=1)
    sensor_zone: str | None = None
    capture_timestamp: datetime | None = None
    labels: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SimilarityRequest(BaseModel):
    """Cosine similarity search request over stored or inline acoustic embeddings."""

    query_embedding: EmbeddingRecord | list[float] | None = None
    query_embedding_id: str | None = None
    query_source: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    model_name: str = Field(default="yamnet-tflite", min_length=1)
    model_version: str | None = None
    sensor_zone: str | None = None
    level: Literal["recording", "segment"] | None = None
    exclude_same_source: bool = True
    exclude_embedding_ids: list[str] = Field(default_factory=list)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    reference_embeddings: list[EmbeddingRecord] | None = None


class SimilarityMatch(BaseModel):
    """Single matched reference acoustic embedding ordered by cosine similarity."""

    embedding_id: str
    source: str
    observation_id: str | None = None
    similarity_score: float = Field(..., ge=-1.0, le=1.0)
    level: Literal["recording", "segment"] = "recording"
    segment_index: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    model_name: str
    model_version: str
    sensor_zone: str | None = None
    labels: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SimilarityResult(BaseModel):
    """Response from cosine similarity search across acoustic embeddings."""

    status: Literal["ok", "empty_reference_collection"]
    query_source: str | None = None
    query_embedding_id: str | None = None
    model_name: str
    model_version: str | None = None
    reference_count: int = Field(..., ge=0)
    matches: list[SimilarityMatch] = Field(default_factory=list)
    disclaimer: str = (
        "Cosine similarity measures acoustic embedding proximity in AudioSet representation space; "
        "it is not a calibrated probability or proof of identical taxonomic species."
    )
    warnings: list[str] = Field(default_factory=list)


class AnomalyBaselineMetadata(BaseModel):
    """Metadata and persistence details for a fitted Isolation Forest baseline."""

    baseline_name: str
    sample_count: int = Field(..., ge=0)
    min_required_samples: int = Field(..., ge=1)
    feature_dim: int = Field(..., ge=1)
    model_name: str
    model_version: str
    contamination: float = Field(..., gt=0.0, le=0.5)
    random_state: int
    is_demonstration: bool = False
    demonstration_only: bool = False
    persisted_path: str | None = None
    trained_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str | None = None


class AnomalyTrainingRequest(BaseModel):
    """Request to train and persist an acoustic Isolation Forest reference baseline."""

    baseline_name: str = Field(default="default", min_length=1, max_length=64)
    embeddings: list[EmbeddingRecord] = Field(default_factory=list)
    contamination: float | None = Field(default=None, gt=0.0, le=0.5)
    random_state: int | None = None
    is_demonstration: bool = False
    notes: str | None = None


class AnomalyDetectRequest(BaseModel):
    """Request to score target acoustic embeddings against a persisted anomaly baseline."""

    baseline_name: str = Field(default="default", min_length=1, max_length=64)
    embeddings: list[EmbeddingRecord] = Field(..., min_length=1)


class AnomalyItem(BaseModel):
    """Per-embedding Isolation Forest anomaly decision and normalized anomaly score."""

    embedding_id: str
    source: str
    observation_id: str | None = None
    decision_score: float = Field(
        ...,
        description="sklearn IsolationForest decision_function (negative values indicate outlier side).",
    )
    anomaly_score: float = Field(
        ...,
        description="Inverted outlier score (-score_samples in [0, 1]; higher means more unusual).",
    )
    is_anomaly: bool
    sensor_zone: str | None = None
    labels: list[str] = Field(default_factory=list)


class AnomalyResult(BaseModel):
    """Structured result returned by Isolation Forest baseline training and detection."""

    status: Literal["trained", "scored", "insufficient_baseline", "model_not_trained"]
    baseline_name: str
    sample_count: int = Field(..., ge=0)
    min_required_samples: int = Field(..., ge=1)
    is_demonstration: bool = False
    baseline_metadata: AnomalyBaselineMetadata | None = None
    items: list[AnomalyItem] = Field(default_factory=list)
    anomaly_count: int = Field(default=0, ge=0)
    interpretation_warning: str = (
        "Acoustic anomaly flags indicate statistical distance from the fitted reference baseline only; "
        "they do not prove poaching, threat, danger, or discovery of a new species."
    )
    warnings: list[str] = Field(default_factory=list)


class ClusterRequest(BaseModel):
    """DBSCAN clustering + separate 2D PCA visualization request over embeddings."""

    embeddings: list[EmbeddingRecord] | None = None
    eps: float | None = Field(default=None, gt=0.0, le=2.0)
    min_samples: int | None = Field(default=None, ge=1, le=100)
    model_name: str = Field(default="yamnet-tflite", min_length=1)
    model_version: str | None = None
    include_pca: bool = True


class ClusterPoint(BaseModel):
    """Single clustered acoustic embedding with separate 2D PCA visualization coordinates."""

    embedding_id: str
    source: str
    observation_id: str | None = None
    cluster_id: int
    is_noise: bool
    is_representative: bool = False
    pca_x: float | None = None
    pca_y: float | None = None
    sensor_zone: str | None = None
    labels: list[str] = Field(default_factory=list)


class ClusterSummary(BaseModel):
    """Summary metrics and centroid representative for one DBSCAN cluster."""

    cluster_id: int
    size: int = Field(..., ge=1)
    representative_embedding_id: str
    representative_source: str
    mean_intra_cosine_similarity: float = Field(..., ge=-1.0, le=1.0)
    sources: list[str] = Field(default_factory=list)


class ClusterResult(BaseModel):
    """Result from cosine-distance DBSCAN clustering paired with optional PCA 2D projection."""

    status: Literal["ok", "insufficient_data"]
    algorithm: str = "DBSCAN"
    distance_metric: str = "cosine"
    eps: float
    min_samples: int
    model_name: str
    total_points: int = Field(..., ge=0)
    cluster_count: int = Field(..., ge=0)
    noise_count: int = Field(..., ge=0)
    clusters: list[ClusterSummary] = Field(default_factory=list)
    points: list[ClusterPoint] = Field(default_factory=list)
    pca_explained_variance_ratio: list[float] = Field(default_factory=list)
    note: str = (
        "Unsupervised clusters group acoustic similarity in normalized embedding space; "
        "DBSCAN clusters never assign taxonomic species labels automatically, and PCA coordinates "
        "are computed separately for visualization only."
    )
    warnings: list[str] = Field(default_factory=list)


class BiodiversityRequest(BaseModel):
    """Input events and/or fused observations for biodiversity metric aggregation."""

    events: list[DetectionEvent] = Field(default_factory=list)
    fused_observations: list[FusedObservation] = Field(default_factory=list)
    counting_unit: Literal[
        "deduped_source_presence",
        "fused_observation",
    ] = "deduped_source_presence"
    expert_verified_event_ids: list[str] = Field(default_factory=list)
    all_expert_verified: bool = False


class BiodiversitySummary(BaseModel):
    """Ecological diversity and activity analytics over standardized observations."""

    status: Literal["ok", "insufficient_data"]
    diversity_source: Literal[
        "model_predicted",
        "mixed_model_and_verified",
        "expert_verified",
        "no_species_data",
    ]
    counting_unit: str
    total_input_records: int = Field(..., ge=0)
    deduped_sampling_units: int = Field(..., ge=0)
    species_records_evaluated: int = Field(..., ge=0)
    observed_species_richness: int = Field(..., ge=0)
    shannon_diversity_index: float | None = Field(default=None, ge=0.0)
    simpson_diversity_index: float | None = Field(default=None, ge=0.0, le=1.0)
    simpson_dominance_d: float | None = Field(default=None, ge=0.0, le=1.0)
    simpson_convention: str = (
        "Gini-Simpson Index of Diversity (1 - sum(p_i^2)); higher values [0, 1) indicate greater diversity."
    )
    species_counts: dict[str, int] = Field(default_factory=dict)
    taxonomic_category_counts: dict[str, int] = Field(default_factory=dict)
    species_vs_family_counts: dict[str, int] = Field(default_factory=dict)
    uncertain_identification_stats: dict[str, Any] = Field(default_factory=dict)
    modality_contributions: dict[str, int] = Field(default_factory=dict)
    temporal_activity_distribution: dict[str, int] = Field(default_factory=dict)
    sensor_zone_activity_distribution: dict[str, int] = Field(default_factory=dict)
    disclaimer: str = (
        "Diversity metrics reflect model-predicted observations unless explicitly flagged as "
        "expert-verified; repeated acoustic windows are collapsed per recording and do not represent "
        "individual animal abundance."
    )
    warnings: list[str] = Field(default_factory=list)


class AnalyticsStatus(BaseModel):
    """Status report for Phase 6A ML analytics libraries, stored embeddings, and baselines."""

    offline_only: bool = True
    libraries: dict[str, str] = Field(default_factory=dict)
    stored_embeddings_count: int = Field(..., ge=0)
    embedding_models_present: dict[str, int] = Field(default_factory=dict)
    persisted_anomaly_baselines: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
