"""Pydantic schemas for persistent observations, expert verification, and dashboard analytics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusedObservation

VerificationStatus = Literal["unverified", "confirmed", "rejected", "uncertain"]


class VerificationRecord(BaseModel):
    """Append-only expert review record preserving raw model predictions separately."""

    verification_id: str = Field(default_factory=lambda: str(uuid4()))
    observation_id: str
    status: Literal["confirmed", "rejected", "uncertain"]
    corrected_common_name: str | None = None
    corrected_species: str | None = None
    corrected_taxon_rank: str | None = None
    review_notes: str | None = None
    reviewer_id: str = Field(..., min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VerifyObservationRequest(BaseModel):
    """Human-in-the-loop verification action submitted by an authorized local reviewer."""

    status: Literal["confirmed", "rejected", "uncertain"]
    corrected_common_name: str | None = None
    corrected_species: str | None = None
    corrected_taxon_rank: str | None = None
    review_notes: str | None = None
    reviewer_id: str = Field(..., min_length=1)


class SpeciesCandidateRecord(BaseModel):
    """Persisted candidate species entry linked to a detection or observation."""

    candidate_id: str = Field(default_factory=lambda: str(uuid4()))
    rank_order: int = Field(..., ge=1)
    common_name: str
    scientific_name: str | None = None
    taxon_rank: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_name: str


class PersistentObservation(BaseModel):
    """Unified persisted wildlife observation with separate raw model predictions and expert corrections."""

    observation_id: str
    session_id: str | None = None
    origin_type: Literal["fused", "detection", "manual"]
    modalities: list[str] = Field(default_factory=list)
    primary_modality: str
    canonical_label: str

    # Preserved raw model outputs (never overwritten during expert review)
    model_species: str | None = None
    model_common_name: str | None = None
    model_taxon_rank: str | None = None

    # Optional expert-supplied taxonomy corrections
    corrected_species: str | None = None
    corrected_common_name: str | None = None
    corrected_taxon_rank: str | None = None

    # Active effective taxonomy for filtered queries & biodiversity analytics
    effective_species: str | None = None
    effective_label: str
    effective_taxon_rank: str | None = None

    evidence_relationship: str
    evidence_strength: str
    max_confidence: float = Field(..., ge=0.0, le=1.0)
    model_scores: dict[str, float] = Field(default_factory=dict)
    model_name: str
    model_version: str | None = None
    capture_timestamp: datetime | None = None
    upload_timestamp: datetime
    sensor_id: str | None = None
    sensor_zone: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    source_media_ref: str | None = None
    source_event_ids: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus = "unverified"
    verified_by: str | None = None
    verified_at: datetime | None = None
    candidates: list[SpeciesCandidateRecord] = Field(default_factory=list)
    verification_history: list[VerificationRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class SaveObservationRequest(BaseModel):
    """Request to persist standardized DetectionEvents and/or FusedObservations."""

    session_id: str | None = None
    source_pipeline: str = "manual"
    sensor_id: str | None = None
    sensor_zone: str | None = None
    capture_timestamp: datetime | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    events: list[DetectionEvent] = Field(default_factory=list)
    fused_observations: list[FusedObservation] = Field(default_factory=list)
    candidates_by_event_id: dict[str, list[SpeciesCandidateRecord]] = Field(default_factory=dict)
    evaluate_rules: bool = True


class SaveObservationResponse(BaseModel):
    """Result from persisting observations and optionally evaluating decision rules."""

    session_id: str
    saved_observations: list[PersistentObservation] = Field(default_factory=list)
    superseded_observation_ids: list[str] = Field(default_factory=list)
    duplicate_skipped_count: int = Field(default=0, ge=0)
    triggered_alert_ids: list[str] = Field(default_factory=list)


class PaginatedObservationsResponse(BaseModel):
    """Paginated observation query response with total count and sorting metadata."""

    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)
    sort_by: str
    sort_order: Literal["asc", "desc"]
    items: list[PersistentObservation] = Field(default_factory=list)


class DeleteObservationResponse(BaseModel):
    """Confirmation payload returned after deleting a persisted observation."""

    deleted: bool
    observation_id: str
    updated_alerts_count: int = Field(default=0, ge=0)


class DashboardSummaryResponse(BaseModel):
    """Real SQLite-derived wildlife platform dashboard summary (no hardcoded counts or inference)."""

    total_observations: int = Field(..., ge=0)
    species_level_observations: int = Field(..., ge=0)
    unique_observed_species: int = Field(..., ge=0)
    verified_species_count: int = Field(..., ge=0)
    verified_observations: int = Field(..., ge=0)
    uncertain_observations: int = Field(..., ge=0)
    open_alerts: int = Field(..., ge=0)
    observations_by_modality: dict[str, int] = Field(default_factory=dict)
    observations_by_sensor_zone: dict[str, int] = Field(default_factory=dict)
    recent_activity: list[dict[str, Any]] = Field(default_factory=list)
    recent_observations: list[PersistentObservation] = Field(default_factory=list)
    recent_alerts: list[dict[str, Any]] = Field(default_factory=list)
    model_availability: dict[str, Any] = Field(default_factory=dict)
