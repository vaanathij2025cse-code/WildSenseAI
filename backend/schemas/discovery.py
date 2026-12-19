"""Pydantic schemas for the Phase 3 BioNovel Discovery Engine (Open-Set Recognition)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.schemas.analytics import AnomalyResult, EmbeddingRecord
from backend.schemas.audio import AcousticFeatures, BirdNetPredictionItem
from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusionResponse, ObservationContext
from backend.schemas.wildlife import WildlifeDetection

DecisionCategory = Literal[
    "known_species",
    "potentially_unfamiliar_biology",
    "environmental_noise",
    "ambiguous",
]

TaxonomicRank = Literal[
    "subspecies",
    "species",
    "genus",
    "family",
    "order",
    "class",
    "coarse_category",
    "blank",
    "unknown",
    "none",
]


class DiscoveryPolicyConfig(BaseModel):
    """Explicit, versioned thresholds and decision policy parameters (never hidden)."""

    policy_version: str = Field(default="provisional-uncalibrated-v1")
    calibration_status: Literal["uncalibrated", "provisional", "calibrated"] = "uncalibrated"
    known_species_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    known_species_margin: float = Field(default=0.10, ge=0.0, le=1.0)
    biological_evidence_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    environmental_noise_confidence: float = Field(default=0.40, ge=0.0, le=1.0)
    novelty_similarity_threshold: float = Field(default=0.60, ge=-1.0, le=1.0)
    anomaly_score_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    min_audio_rms: float = Field(default=1e-4, ge=0.0, le=1.0)
    min_image_dim: int = Field(default=32, ge=16, le=4096)
    require_reference_for_novelty: bool = True
    require_reference_for_known: bool = False


class CalibrationStatusReport(BaseModel):
    """Transparent reporting of calibration state and threshold provenance."""

    status: Literal["uncalibrated", "provisional", "calibrated"] = "uncalibrated"
    policy_version: str
    calibration_sample_count: int = Field(default=0, ge=0)
    scientific_performance_established: bool = False
    thresholds: DiscoveryPolicyConfig
    note: str = (
        "Thresholds follow an explicitly documented provisional uncalibrated policy; "
        "scores are not calibrated probabilities and test labels are never used for tuning."
    )


class ReferenceEntry(BaseModel):
    """One reproducible record in the BioNovel reference index with explicit provenance."""

    sample_id: str
    source_dataset: str
    source_record_id: str | None = None
    source_hash: str
    modality: Literal["audio", "image", "tabular"]
    embedding_model: str
    model_version: str
    embedding_dim: int | None = None
    vector_ref: str | None = None
    normalized_vector: list[float] | None = None
    embedding_status: Literal[
        "ready",
        "unavailable_no_visual_embedding_extractor",
        "unavailable_tabular_only",
        "skipped_unsupported_extension",
        "invalid_vector",
    ]
    species_label: str | None = None
    taxon_rank: str | None = None
    biological_label: str | None = None
    reference_split: Literal["reference"] = "reference"
    model_provenance: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReferenceBuildRequest(BaseModel):
    """Request parameters for building the reproducible reference embedding index."""

    model_config = ConfigDict(extra="forbid")
    include_vectors_in_response: bool = False
    rebuild: bool = True
    anomaly_baseline_name: str | None = Field(
        default="bionovel_reference",
        description="Optional Isolation Forest baseline name to fit on reference YAMNet vectors when >= min samples.",
    )


class ReferenceIndexMetadata(BaseModel):
    """Persisted metadata summarizing the built reference index without test/calibration leakage."""

    index_id: str
    dataset_revision: int | None = None
    manifest_path: str | None = None
    reference_split: Literal["reference"] = "reference"
    held_out_species: list[str] = Field(default_factory=list)
    total_entries: int = Field(default=0, ge=0)
    acoustic_embedding_entries: int = Field(default=0, ge=0)
    visual_reference_entries: int = Field(default=0, ge=0)
    tabular_reference_entries: int = Field(default=0, ge=0)
    rejected_duplicates: int = Field(default=0, ge=0)
    rejected_invalid: int = Field(default=0, ge=0)
    excluded_non_reference: int = Field(default=0, ge=0)
    excluded_held_out: int = Field(default=0, ge=0)
    known_species: list[str] = Field(default_factory=list)
    visual_species_coverage: list[str] = Field(default_factory=list)
    acoustic_species_coverage: list[str] = Field(default_factory=list)
    model_compatibility: dict[str, Any] = Field(default_factory=dict)
    build_fingerprint: str
    built_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReferenceBuildResponse(BaseModel):
    """Response from POST /api/v1/discovery/reference/build."""

    status: Literal["built", "empty_reference_split", "dataset_not_ready"]
    metadata: ReferenceIndexMetadata | None = None
    entries: list[ReferenceEntry] = Field(default_factory=list)
    anomaly_baseline_status: str | None = None
    warnings: list[str] = Field(default_factory=list)


class CandidateSpeciesSummary(BaseModel):
    """Candidate species extracted from pretrained classifiers with reference coverage flag."""

    scientific_name: str | None = None
    common_name: str | None = None
    taxon_rank: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    modality: str
    is_species_level: bool
    in_reference_index: bool | None = None
    geo_occurrence_score: float | None = Field(default=None, ge=0.0, le=1.0)


class BiologicalEvidenceSummary(BaseModel):
    """Biological signal evidence across camera-trap detections and bioacoustic classes."""

    has_biological_evidence: bool = False
    strength: Literal["strong", "moderate", "weak", "none"] = "none"
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    camera_animal_detections: list[str] = Field(default_factory=list)
    acoustic_biological_classes: list[str] = Field(default_factory=list)
    recurring_pattern_count: int = Field(default=0, ge=0)
    notes: list[str] = Field(default_factory=list)


class EnvironmentalEvidenceSummary(BaseModel):
    """Non-biological environmental sound, weather, mechanical artefact, or blank-frame evidence."""

    has_environmental_evidence: bool = False
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    natural_environmental: list[str] = Field(default_factory=list)
    anthropogenic_or_artefact: list[str] = Field(default_factory=list)
    visual_non_biological: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ReferenceNearestMatch(BaseModel):
    """Nearest compatible reference record returned during acoustic similarity lookup."""

    sample_id: str
    source_dataset: str
    source_record_id: str | None = None
    species_label: str | None = None
    biological_label: str | None = None
    cosine_similarity: float = Field(..., ge=-1.0, le=1.0)
    embedding_model: str
    model_version: str


class ReferenceSimilarityReport(BaseModel):
    """Reference similarity status, keeping acoustic cosine and visual status strictly separate."""

    status: Literal[
        "computed",
        "missing_reference",
        "empty_reference",
        "incompatible_embedding_model",
        "visual_embedding_unavailable",
        "no_query_embedding",
    ]
    reference_available: bool = False
    reference_count: int = Field(default=0, ge=0)
    acoustic_reference_count: int = Field(default=0, ge=0)
    embedding_model: str | None = None
    model_version: str | None = None
    embedding_dim: int | None = None
    max_cosine_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    mean_top_k_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    distance_to_nearest: float | None = Field(default=None, ge=0.0, le=2.0)
    nearest_matches: list[ReferenceNearestMatch] = Field(default_factory=list)
    visual_embedding_status: Literal["unavailable_no_extractor", "not_applicable"] = "not_applicable"
    visual_embedding_note: str | None = None
    reference_species_coverage: list[str] = Field(default_factory=list)
    in_reference_species: bool | None = None
    notes: list[str] = Field(default_factory=list)


class NoveltyIndicatorsReport(BaseModel):
    """Separate novelty signals (never averaged into a fake probability)."""

    reference_novelty_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="1 - max_cosine_similarity in [0, 1] when compatible reference acoustic embeddings exist.",
    )
    acoustic_embedding_novelty: bool = False
    reference_taxonomic_novelty: bool = False
    novelty_basis: Literal[
        "none",
        "acoustic_embedding_distance",
        "reference_taxonomic_holdout",
        "insufficient_reference",
        "visual_embedding_unavailable",
    ] = "none"
    anomaly_score: float | None = Field(default=None, ge=0.0, le=1.0)
    is_anomaly_outlier: bool | None = None
    anomaly_baseline_status: str = "not_evaluated"
    is_globally_unknown_claimed: bool = Field(
        default=False,
        description="Always false: reference novelty never proves global species discovery.",
    )
    notes: list[str] = Field(default_factory=list)


class SignalQualityReport(BaseModel):
    """Measured signal quality and missing quality measurement indicators."""

    overall_acceptable: bool = True
    audio_quality_ok: bool | None = None
    audio_rms_mean: float | None = Field(default=None, ge=0.0)
    audio_rms_max: float | None = Field(default=None, ge=0.0)
    audio_is_silent: bool | None = None
    audio_duration_sec: float | None = Field(default=None, ge=0.0)
    image_quality_ok: bool | None = None
    image_width: int | None = Field(default=None, ge=1)
    image_height: int | None = Field(default=None, ge=1)
    quality_warnings: list[str] = Field(default_factory=list)
    missing_measurements: list[str] = Field(default_factory=list)


class ModalityAvailabilityReport(BaseModel):
    """Explicit modality presence and multimodal fusion status."""

    image_present: bool = False
    video_present: bool = False
    audio_present: bool = False
    ecological_context_present: bool = False
    modalities_analyzed: list[str] = Field(default_factory=list)
    multimodal_relationship: str | None = None
    missing_modalities: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DiscoveryAnalyzeRequest(BaseModel):
    """JSON request for analyzing precomputed detections/embeddings or dataset sample IDs."""

    model_config = ConfigDict(extra="forbid")
    observation_id: str | None = None
    source: str | None = None
    dataset_sample_id: str | None = None
    vision_detections: list[DetectionEvent] = Field(default_factory=list)
    wildlife_detections: list[WildlifeDetection] = Field(default_factory=list)
    audio_predictions: list[DetectionEvent] = Field(default_factory=list)
    birdnet_predictions: list[BirdNetPredictionItem] = Field(default_factory=list)
    audio_summary_features: AcousticFeatures | None = None
    audio_embedding: EmbeddingRecord | None = None
    fusion_response: FusionResponse | None = None
    image_quality: dict[str, Any] | None = None
    context: ObservationContext | None = None
    habitat: str | None = None
    season: str | None = None
    anomaly_result: AnomalyResult | None = None
    policy_override: DiscoveryPolicyConfig | None = None
    exclude_reference_source: str | None = None

    @model_validator(mode="after")
    def validate_context_coords(self) -> "DiscoveryAnalyzeRequest":
        if self.context is not None:
            if (self.context.latitude is None) != (self.context.longitude is None):
                raise ValueError("Both latitude and longitude must be provided together.")
        return self


class DiscoveryAnalysisResponse(BaseModel):
    """Full explainable BioNovel open-set recognition decision output."""

    observation_id: str = Field(default_factory=lambda: str(uuid4()))
    decision_category: DecisionCategory
    candidate_species: list[CandidateSpeciesSummary] = Field(default_factory=list)
    supported_taxonomic_rank: TaxonomicRank = "none"
    original_model_predictions: dict[str, Any] = Field(default_factory=dict)
    biological_evidence: BiologicalEvidenceSummary
    environmental_evidence: EnvironmentalEvidenceSummary
    reference_similarity: ReferenceSimilarityReport
    novelty_indicators: NoveltyIndicatorsReport
    signal_quality: SignalQualityReport
    modality_availability: ModalityAvailabilityReport
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    decision_reasons: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    recommended_investigation: str
    model_versions: dict[str, Any] = Field(default_factory=dict)
    reference_version: str | None = None
    calibration_status: CalibrationStatusReport
    warnings: list[str] = Field(default_factory=list)


class DiscoveryStatusResponse(BaseModel):
    """Status of the BioNovel Discovery Engine, reference index, policy, and models."""

    engine_name: str = "BioNovel Discovery Engine"
    offline_only: bool = True
    reference_status: Literal["ready", "missing_reference", "empty_reference"]
    reference_metadata: ReferenceIndexMetadata | None = None
    visual_embedding_status: Literal["unavailable_no_extractor"] = "unavailable_no_extractor"
    visual_embedding_note: str = (
        "Visual embedding similarity is unavailable in Phase 3; scheduled for the upcoming "
        "self-supervised visual learning phase."
    )
    calibration_status: CalibrationStatusReport
    available_models: dict[str, Any] = Field(default_factory=dict)


class DiscoveryEvaluateRequest(BaseModel):
    """Request to evaluate BioNovel on calibration or test split (never uses test for tuning)."""

    model_config = ConfigDict(extra="forbid")
    split: Literal["calibration", "test"] = "test"
    save_report: bool = True
    run_robustness_checks: bool = True
    policy_override: DiscoveryPolicyConfig | None = None


class EvaluationMetricBlock(BaseModel):
    """Structured evaluation metrics with explicit sample denominators and caveats."""

    status: Literal["evaluated", "not_evaluated"]
    denominator: int = Field(default=0, ge=0)
    reason: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class DiscoveryEvaluationResponse(BaseModel):
    """Scientific evaluation report saved to evaluation/results/open_set_evaluation.json."""

    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    split: Literal["calibration", "test"]
    dataset_revision: int | None = None
    reference_version: str | None = None
    calibration_status: CalibrationStatusReport
    total_records_evaluated: int = Field(default=0, ge=0)
    experiments: dict[str, EvaluationMetricBlock] = Field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)
    per_class_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    macro_f1: float | None = None
    unknown_detection: dict[str, Any] = Field(default_factory=dict)
    false_known_acceptance_rate: dict[str, Any] = Field(default_factory=dict)
    per_sample_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    scientific_limitations: list[str] = Field(default_factory=list)
    report_path: str | None = None
