"""Common multimodal detection-event schema shared across all engines and services."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class Modality(str, Enum):
    """Supported sensor and media input modalities."""

    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    THERMAL = "thermal"
    SENSOR = "sensor"
    TEXT = "text"
    MULTIMODAL = "multimodal"


class BoundingBox(BaseModel):
    """Spatial region of interest associated with a visual or spectrogram detection."""

    x_min: float = Field(..., ge=0.0, description="Left coordinate of the bounding box.")
    y_min: float = Field(..., ge=0.0, description="Top coordinate of the bounding box.")
    x_max: float = Field(..., ge=0.0, description="Right coordinate of the bounding box.")
    y_max: float = Field(..., ge=0.0, description="Bottom coordinate of the bounding box.")
    label: str | None = Field(default=None, description="Optional per-box class label.")
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional per-box confidence score."
    )
    normalized: bool = Field(
        default=True,
        description="Whether coordinates are normalized to [0.0, 1.0] or expressed in pixels.",
    )

    @model_validator(mode="after")
    def validate_coordinates(self) -> "BoundingBox":
        """Verify bounding box geometry is ordered and within normalized bounds if applicable."""
        if self.x_max < self.x_min:
            raise ValueError("x_max must be greater than or equal to x_min")
        if self.y_max < self.y_min:
            raise ValueError("y_max must be greater than or equal to y_min")
        if self.normalized and any(
            coord > 1.0 for coord in (self.x_min, self.y_min, self.x_max, self.y_max)
        ):
            raise ValueError("Normalized bounding box coordinates must be <= 1.0")
        return self


class Location(BaseModel):
    """Optional geospatial or deployment-site metadata for an event."""

    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: float | None = Field(default=None)
    site_id: str | None = Field(default=None)
    zone: str | None = Field(default=None)
    description: str | None = Field(default=None)


class DetectionEvent(BaseModel):
    """Canonical detection event contract produced by WildSense AI engines."""

    event_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique identifier for the detection event.",
    )
    modality: Modality | str = Field(
        ...,
        min_length=1,
        description="Input modality that produced this event (e.g., image, audio, video).",
    )
    label: str = Field(
        ...,
        min_length=1,
        description="Primary detection label or category.",
    )
    species: str | None = Field(
        default=None,
        description="Optional fine-grained species classification.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized detection confidence in [0.0, 1.0].",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the event occurred or was captured.",
    )
    source: str = Field(
        ...,
        min_length=1,
        description="Identifier of the originating sensor, stream, or input file.",
    )
    location: Location | None = Field(
        default=None,
        description="Optional geospatial coordinates or site metadata.",
    )
    count: int | None = Field(
        default=None,
        ge=0,
        description="Optional detected entity count for the event.",
    )
    bounding_boxes: list[BoundingBox] = Field(
        default_factory=list,
        description="Spatial bounding boxes associated with the detection.",
    )
    model_name: str = Field(
        ...,
        min_length=1,
        description="Name or identifier of the model that generated this detection.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible key-value payload for modality- or task-specific attributes.",
    )
