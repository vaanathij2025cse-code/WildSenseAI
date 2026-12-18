"""Pydantic schemas for Phase 5A wildlife-specific recognition (Google SpeciesNet)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.schemas.detection import BoundingBox, DetectionEvent, Modality


class SpeciesCandidate(BaseModel):
    """Single ranked taxonomic candidate from SpeciesNet."""

    raw_label: str
    common_name: str | None = None
    scientific_name: str | None = None
    taxon_rank: Literal[
        "species",
        "genus",
        "family",
        "order",
        "class",
        "coarse_category",
        "blank",
        "unknown",
    ]
    confidence: float = Field(..., ge=0.0, le=1.0)
    is_confirmed_species: bool = False


class WildlifeDetection(BaseModel):
    """Structured wildlife detection combining MegaDetector bbox and SpeciesNet taxonomy."""

    detection_index: int = Field(..., ge=0)
    category: str
    detector_label: str
    detector_confidence: float = Field(..., ge=0.0, le=1.0)
    bounding_box: BoundingBox | None = None
    common_name: str | None = None
    scientific_name: str | None = None
    taxon_rank: str
    classification_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    is_uncertain_or_unknown: bool = False
    top_k_candidates: list[SpeciesCandidate] = Field(default_factory=list)
    prediction_source: str | None = None
    raw_classification: str | None = None


class WildlifeModelStatus(BaseModel):
    """Availability and provenance report for local SpeciesNet wildlife recognition."""

    enabled: bool
    model_available: bool
    runtime_available: bool
    status: Literal["ready", "disabled", "missing_model", "runtime_unavailable"]
    model_name: str = "speciesnet"
    model_version: str | None = None
    model_type: str | None = None
    model_path: str
    device: str
    worker_python: str | None = None
    detector_name: str = "MegaDetector v5a"
    offline_only: bool = True
    detail: str


class WildlifeAnalysisResponse(BaseModel):
    """Response returned by POST /api/v1/wildlife/analyze."""

    modality: Modality = Modality.IMAGE
    source: str
    model_status: WildlifeModelStatus
    device: str
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    top_k: int = Field(..., ge=1)
    inference_latency_ms: float = Field(..., ge=0.0)
    geographic_context: dict[str, Any] = Field(default_factory=dict)
    total_detections: int = Field(..., ge=0)
    wildlife_detections: list[WildlifeDetection] = Field(default_factory=list)
    detections: list[DetectionEvent] = Field(
        default_factory=list,
        description="Standardized DetectionEvent objects directly compatible with Phase 4 fusion.",
    )
    annotated_image_path: str | None = None
    model_provenance: dict[str, Any] = Field(default_factory=dict)
