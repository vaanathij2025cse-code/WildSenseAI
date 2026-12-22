"""Pydantic schemas for Phase 4 Scientific Investigation Copilot & Adaption AI integration."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.discovery import DecisionCategory, DiscoveryAnalysisResponse
from backend.schemas.research import ChallengeReport, Provenance

AdaptionIntegrationState = Literal[
    "not_configured",
    "dataset_prepared",
    "awaiting_approval",
    "job_running",
    "artifact_available",
    "integration_verified",
    "failed",
]

ReasoningSource = Literal[
    "local_baseline",
    "adaption_enhanced_retrieval",
]

SyntheticStatus = Literal[
    "real_reference_inference",
    "real_calibration_inference",
    "synthetic_scenario",
]


class ReasoningCompletion(BaseModel):
    """Structured expected/generated scientific investigation explanation."""

    decision_category: DecisionCategory
    evidence_summary: str = Field(..., min_length=10)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    recommended_investigation: str = Field(..., min_length=5)
    scientific_limitations: list[str] = Field(default_factory=list)


class ReasoningDatasetRecord(BaseModel):
    """Single instruction/reasoning record with strict provenance & leakage isolation."""

    record_id: str
    prompt: str = Field(..., min_length=10)
    context: dict[str, Any]
    completion: ReasoningCompletion
    provenance: dict[str, Any]
    source_sample_ids: list[str] = Field(default_factory=list)
    synthetic_status: SyntheticStatus
    scenario_group: str = Field(..., min_length=1)
    split: Literal["dev", "eval"]
    schema_version: str = Field(default="1.0")


class DatasetValidationReport(BaseModel):
    """Quality, grounding, deduplication, and leakage validation summary."""

    valid: bool
    dev_count: int = Field(default=0, ge=0)
    eval_count: int = Field(default=0, ge=0)
    dev_real_count: int = Field(default=0, ge=0)
    dev_synthetic_count: int = Field(default=0, ge=0)
    eval_real_count: int = Field(default=0, ge=0)
    eval_synthetic_count: int = Field(default=0, ge=0)
    scenario_groups_covered: list[str] = Field(default_factory=list)
    exact_duplicates_removed: int = Field(default=0, ge=0)
    near_duplicate_warnings: list[str] = Field(default_factory=list)
    rejected_records: list[dict[str, Any]] = Field(default_factory=list)
    leakage_checks: dict[str, Any] = Field(default_factory=dict)
    dev_sha256: str | None = None
    adaption_upload_sha256: str | None = None
    eval_sha256: str | None = None


class AdaptionArtifactValidationSummary(BaseModel):
    """Validation results for an exported Adaption artifact after job completion."""

    dataset_id: str | None = None
    run_id: str | None = None
    operation: str | None = None
    input_record_count: int = Field(default=0, ge=0)
    output_record_count: int = Field(default=0, ge=0)
    accepted_record_count: int = Field(default=0, ge=0)
    rejected_record_count: int = Field(default=0, ge=0)
    synthetic_record_count: int = Field(default=0, ge=0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    job_status: str | None = None
    timestamp: datetime | None = None
    credits_consumed: float | None = None
    exported_file_sha256: str | None = None
    schema_version: str = "1.0"


class AdaptionStatusResponse(BaseModel):
    """Live Adaption integration status without exposing credentials or fake balances."""

    integration_state: AdaptionIntegrationState
    credentials_configured: bool
    api_base_url: str
    official_docs_url: str = "https://docs.adaptionlabs.ai/"
    dataset_prepared: bool = False
    dev_dataset_path: str | None = None
    adaption_upload_path: str | None = None
    eval_dataset_path: str | None = None
    original_record_count: int = Field(default=0, ge=0)
    eval_record_count: int = Field(default=0, ge=0)
    real_record_count: int = Field(default=0, ge=0)
    synthetic_record_count: int = Field(default=0, ge=0)
    adaption_dataset_id: str | None = None
    adaption_run_id: str | None = None
    actual_operation: str | None = None
    job_status: str | None = None
    estimated_credits: float | None = None
    actual_credits_consumed: float | None = None
    adapted_record_count: int = Field(default=0, ge=0)
    artifact_sha256: str | None = None
    artifact_validation: AdaptionArtifactValidationSummary | None = None
    approval_required_for_execution: bool = True
    manual_dashboard_instructions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ContributingArtifactRef(BaseModel):
    """Traceable reference to a reasoning record that contributed to an explanation."""

    record_id: str
    scenario_group: str
    synthetic_status: str
    decision_category: DecisionCategory
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    source: Literal["local_dev_corpus", "adaption_optimized_artifact"]


class ScientificExplainRequest(BaseModel):
    """Request to explain a BioNovel observation via the Scientific Investigation Copilot."""

    model_config = ConfigDict(extra="forbid")
    discovery_result: DiscoveryAnalysisResponse
    top_k_examples: int = Field(default=3, ge=1, le=10)
    include_example_snippets: bool = True


class ScientificExplanationResponse(BaseModel):
    """Grounded investigation explanation preserving the deterministic BioNovel decision."""

    explanation_id: str = Field(default_factory=lambda: str(uuid4()))
    observation_id: str
    preserved_decision_category: DecisionCategory
    supported_taxonomic_rank: str
    reasoning_source: ReasoningSource
    evidence_summary: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    contradiction_analysis: str
    recommended_investigation: str
    expert_review_guidance: list[str] = Field(default_factory=list)
    scientific_limitations: list[str] = Field(default_factory=list)
    contributing_artifacts: list[ContributingArtifactRef] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ResearchStatusResponse(BaseModel):
    """Summary of the Scientific Investigation Copilot and dataset/evaluation readiness."""

    service_name: str = "WildSense Scientific Investigation Copilot"
    research_dataset: Provenance = Field(default_factory=Provenance)
    active_reasoning_source: ReasoningSource
    adaption_state: AdaptionIntegrationState
    offline_capable: bool = True
    dev_corpus_records: int = Field(default=0, ge=0)
    adapted_corpus_records: int = Field(default=0, ge=0)
    eval_corpus_records: int = Field(default=0, ge=0)
    dataset_validation: DatasetValidationReport | None = None
    evaluation_available: bool = False
    sample_examples: list[dict[str, Any]] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)


class ReasoningEvaluatorMetrics(BaseModel):
    """Deterministic evaluation metrics on the isolated reasoning evaluation set."""

    status: Literal["evaluated", "not_evaluated"]
    denominator: int = Field(default=0, ge=0)
    reason: str | None = None
    structured_output_validity_rate: float | None = None
    category_consistency_rate: float | None = None
    evidence_grounding_rate: float | None = None
    unsupported_claim_rate: float | None = None
    contradiction_handling_rate: float | None = None
    uncertainty_completeness_rate: float | None = None
    investigation_relevance_rate: float | None = None
    retrieval_coverage_rate: float | None = None
    duplicate_rate: float | None = None


class AdaptionEvaluationResponse(BaseModel):
    """Before-and-after evaluation report saved to evaluation/results/adaption_evaluation.json."""

    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    research_challenge: ChallengeReport | None = None
    eval_dataset_path: str | None = None
    eval_dataset_sha256: str | None = None
    eval_denominator: int = Field(default=0, ge=0)
    baseline_metrics: ReasoningEvaluatorMetrics
    adaption_enhanced_metrics: ReasoningEvaluatorMetrics
    leakage_verified: bool = False
    human_review_rubric: list[str] = Field(default_factory=list)
    scientific_limitations: list[str] = Field(default_factory=list)
    report_path: str | None = None
