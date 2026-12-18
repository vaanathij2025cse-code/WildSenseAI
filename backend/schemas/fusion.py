"""Pydantic schemas for Phase 4 multimodal evidence fusion."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.schemas.detection import DetectionEvent

EvidenceRelationship = Literal[
    "corroborating",
    "compatible",
    "co_occurring",
    "conflicting",
    "visual_only",
    "acoustic_only",
    "signal_context_only",
    "insufficient_evidence",
]

EvidenceStrength = Literal[
    "strong",
    "moderate",
    "weak",
    "low_confidence",
    "insufficient",
]


def _ensure_tz_aware_utc(value: datetime | None, field_name: str) -> datetime | None:
    """Validate timezone awareness on capture/recording timestamps and normalize to UTC."""
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            f"'{field_name}' must be timezone-aware (e.g., '2026-12-18T10:30:00Z' or with offset)."
        )
    return value.astimezone(timezone.utc)


class ObservationContext(BaseModel):
    """Capture-time and spatial metadata describing an observation or sensor stream."""

    session_id: str | None = None
    sensor_id: str | None = None
    sensor_zone: str | None = None
    capture_timestamp: datetime | None = Field(
        default=None,
        description="Timezone-aware actual media capture timestamp (distinct from API upload time).",
    )
    recording_start_timestamp: datetime | None = Field(
        default=None,
        description="Timezone-aware start timestamp for continuous audio/video streams.",
    )
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    location_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional horizontal GPS accuracy radius in meters.",
    )
    user_confirmed_shared_session: bool = Field(
        default=False,
        description="Explicit user confirmation that uploaded modalities belong to one shared observation session.",
    )

    @field_validator("capture_timestamp")
    @classmethod
    def validate_capture_timestamp(cls, value: datetime | None) -> datetime | None:
        return _ensure_tz_aware_utc(value, "capture_timestamp")

    @field_validator("recording_start_timestamp")
    @classmethod
    def validate_recording_start_timestamp(cls, value: datetime | None) -> datetime | None:
        return _ensure_tz_aware_utc(value, "recording_start_timestamp")

    @model_validator(mode="after")
    def validate_coordinate_pair(self) -> "ObservationContext":
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Both 'latitude' and 'longitude' must be provided together.")
        return self


class TimeInterval(BaseModel):
    """Temporal extent of an observation, separating absolute capture time from relative offsets."""

    start_timestamp: datetime | None = None
    end_timestamp: datetime | None = None
    relative_start_sec: float | None = None
    relative_end_sec: float | None = None
    time_basis: Literal[
        "absolute_capture",
        "relative_recording_offset",
        "confirmed_shared_session",
        "unknown",
    ] = "unknown"


class SpatialContext(BaseModel):
    """Resolved spatial metadata and cross-modal proximity evaluation."""

    sensor_id: str | None = None
    sensor_zone: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    location_accuracy: float | None = None
    distance_meters: float | None = None
    spatial_match_status: Literal[
        "matched_zone",
        "matched_coordinates",
        "matched_confirmed_session",
        "different_zones",
        "distance_exceeded",
        "unknown",
    ] = "unknown"


class EvidenceItem(BaseModel):
    """Individual model prediction or signal observation contributing to a fused observation."""

    event_id: str
    modality: str
    label: str
    canonical_concept: str | None = None
    species: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    source: str
    is_broad_context: bool = False
    time_interval: TimeInterval | None = None
    sensor_zone: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class FusedObservation(BaseModel):
    """Explainable multimodal wildlife or environmental observation produced by evidence fusion."""

    observation_id: str = Field(default_factory=lambda: str(uuid4()))
    source_event_ids: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    canonical_label: str
    species: str | None = None
    individual_model_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Per-model maximum confidence scores kept strictly separate by modality and model.",
    )
    heuristic_evidence_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Heuristic ranking score combining available evidence weights; "
            "not a calibrated statistical probability."
        ),
    )
    observation_interval: TimeInterval
    spatial_context: SpatialContext
    evidence_relationship: EvidenceRelationship
    evidence_strength: EvidenceStrength
    low_confidence_flag: bool = False
    supporting_evidence: list[EvidenceItem] = Field(default_factory=list)
    reasoning_summary: str
    warnings: list[str] = Field(default_factory=list)
    model_provenance: dict[str, Any] = Field(default_factory=dict)


class FusionRequest(BaseModel):
    """Request payload for POST /api/v1/fusion/events."""

    events: list[DetectionEvent] = Field(default_factory=list)
    context: ObservationContext | None = None
    vision_context: ObservationContext | None = None
    audio_context: ObservationContext | None = None
    audio_signal_summary: dict[str, Any] | None = None
    time_window_sec: float | None = Field(default=None, gt=0.0)
    max_distance_meters: float | None = Field(default=None, gt=0.0)
    min_model_score: float | None = Field(default=None, ge=0.0, le=1.0)


class FusionResponse(BaseModel):
    """Structured multimodal fusion output returned by /api/v1/fusion/* endpoints."""

    session_id: str | None = None
    fused_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    modalities_analyzed: list[str] = Field(default_factory=list)
    total_input_events: int = Field(..., ge=0)
    total_observations: int = Field(..., ge=0)
    observations: list[FusedObservation] = Field(default_factory=list)
    relationship_counts: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    audio_embedding_preserved: dict[str, Any] | None = Field(
        default=None,
        description="Preserved 1024-D YAMNet audio embeddings stored separately from visual features.",
    )
    fusion_config: dict[str, Any] = Field(default_factory=dict)
