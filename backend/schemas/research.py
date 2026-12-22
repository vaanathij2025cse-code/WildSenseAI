"""Offline research assistant contracts. Inputs reuse the recognition schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.schemas.discovery import DiscoveryAnalysisResponse, DiscoveryAnalyzeRequest

Category = Literal[
    "known_species", "potentially_unfamiliar_biology", "environmental_noise",
    "conflict", "low_quality", "missing_modality", "ambiguous", "low_effort",
    "sensor_failure", "apparent_loss", "potential_local_loss", "sampling_bias",
    "habitat_disturbance", "verification", "uncertainty", "occupancy",
]
Priority = Literal["high", "medium", "low"]


class GhostQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    site_id: str = Field(pattern=r"^SITE-\d{3}$")
    species_id: str = Field(pattern=r"^SP\d{2}$")
    wave: Literal["W0", "W1", "W2", "W3"] = "W3"
    focus: Literal["occupancy", "loss", "bias", "uncertainty", "verification"] = "occupancy"

    @model_validator(mode="after")
    def require_complete_period(self):
        if self.focus in {"loss", "bias", "verification"} and self.wave != "W3":
            raise ValueError("Full-period analysis requires the W3 endpoint")
        return self


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_id: str | None = Field(default=None, min_length=1, max_length=160, pattern=r"^\S+$")
    discovery_result: DiscoveryAnalysisResponse | None = None
    analysis: DiscoveryAnalyzeRequest | None = None
    ghost: GhostQuery | None = None
    top_k: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def one_source(self):
        if sum(x is not None for x in (
            self.observation_id, self.discovery_result, self.analysis, self.ghost
        )) != 1:
            raise ValueError("Select exactly one observation, discovery result, analysis or Ghost record")
        if self.analysis:
            if self.analysis.dataset_sample_id or self.analysis.policy_override:
                raise ValueError("Use precomputed model outputs without a policy override")
            if "wildlife_detections" not in self.analysis.model_fields_set and not any((
                        self.analysis.vision_detections, self.analysis.wildlife_detections,
                        self.analysis.audio_predictions, self.analysis.birdnet_predictions,
                        self.analysis.audio_summary_features, self.analysis.fusion_response,
                        self.analysis.image_quality, self.analysis.audio_embedding)):
                raise ValueError("Supply a precomputed model result or quality measurement")
        return self


class SourceDatasetQuality(BaseModel):
    source_filename: str
    sha256: str
    total_rows: int = 0
    accepted_rows: int = 0
    rejected_rows: int = 0
    duplicate_rows: int = 0
    within_file_duplicate_rows: int = 0
    cross_dataset_duplicate_rows: int = 0
    structured_completion_percentage: float | None = None
    category_distribution: dict[str, int] = Field(default_factory=dict)
    priority_distribution: dict[str, int] = Field(default_factory=dict)
    missing_fields: dict[str, int] = Field(default_factory=dict)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)


class DatasetQuality(BaseModel):
    source_filename: str | None = None
    source_filenames: list[str] = Field(default_factory=list)
    sha256: str | None = None
    total_rows: int = 0
    accepted_rows: int = 0
    rejected_rows: int = 0
    duplicate_rows: int = 0
    within_file_duplicate_rows: int = 0
    cross_dataset_duplicate_rows: int = 0
    structured_completion_percentage: float | None = None
    category_distribution: dict[str, int] = Field(default_factory=dict)
    priority_distribution: dict[str, int] = Field(default_factory=dict)
    missing_fields: dict[str, int] = Field(default_factory=dict)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    sources: list[SourceDatasetQuality] = Field(default_factory=list)


class SourceProvenance(BaseModel):
    source_filename: str
    sha256: str
    total_rows: int = 0
    accepted_rows: int = 0
    rejected_rows: int = 0
    duplicate_rows: int = 0
    indexed_rows: int = 0
    origin: Literal["operator_confirmed_adaption", "unverified", "unavailable"] = "unavailable"
    verified: bool = False


class Provenance(BaseModel):
    status: str = "Awaiting Adaption AI dataset"
    source_filename: str | None = None
    sha256: str | None = None
    origin: Literal["operator_confirmed_adaption", "unverified", "unavailable"] = "unavailable"
    verified: bool = False
    indexed_rows: int = 0
    index_version: str = "tfidf-eco-2"
    challenge_sha256: str | None = None
    threshold: float = Field(default=0.12, ge=0, le=1)
    sources: list[SourceProvenance] = Field(default_factory=list)


class Example(BaseModel):
    record_id: str = Field(pattern=r"^eco-[a-f0-9]{16}$")
    category: Category
    priority: Literal["low", "medium", "high", "unspecified"]
    tags: list[str]
    actions: list[str] = Field(min_length=1)
    source_filename: str | None = None
    source_sha256: str | None = None


class Match(BaseModel):
    record_id: str
    category: Category
    similarity: float = Field(ge=0, le=1)
    methods: list[str]
    synthetic: bool = True
    source_filename: str | None = None
    source_sha256: str | None = None


class Recommendation(BaseModel):
    source_id: str
    category: Category
    observation_assessment: str
    supporting_evidence: list[str]
    scientific_interpretation: str
    uncertainty_factors: list[str]
    missing_evidence: list[str]
    possible_sampling_bias: list[str]
    recommended_actions: list[str] = Field(min_length=1)
    verification_priority: Priority
    expert_review_required: bool
    retrieved_examples: list[Match]
    provenance: Provenance
    limitations: list[str]
    fallback_reason: str | None
    abstained: bool
    decision_overridden: Literal[False] = False


class EvaluationMetrics(BaseModel):
    status: Literal["evaluated", "not_evaluated"]
    denominator: int = 0
    reason: str | None = None
    relevant_at_k: float | None = None
    relevant_at_one: float | None = None
    retrieval_coverage: float | None = None
    valid_output: float | None = None
    recommendation_coverage: float | None = None
    expected_method_coverage: float | None = None
    required_fields_complete: float | None = None
    appropriate_abstention: float | None = None
    missing_evidence_handling: float | None = None
    unsupported_discovery_claims: int | None = None
    unsupported_extinction_claims: int | None = None
    mean_latency_ms: float | None = None
    mean_retrieval_ms: float | None = None
    p95_latency_ms: float | None = None


class ChallengeReport(BaseModel):
    challenge_sha256: str
    dataset_sha256: str | None
    threshold: float
    challenge_size: int
    retrieval_cases: int
    missing_evidence_cases: int
    k: int
    baseline: EvaluationMetrics
    assisted: EvaluationMetrics
    expert_reviewed: Literal[False] = False
    failed_checks: dict[str, list[str]]
