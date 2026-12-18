"""Pydantic schemas for WildSense AI."""

from backend.schemas.detection import BoundingBox, DetectionEvent, Location, Modality
from backend.schemas.health import DatabaseHealth, HealthResponse
from backend.schemas.vision import (
    ImageAnalysisResponse,
    ImageDimensions,
    TrackSummary,
    VideoAnalysisResponse,
)

__all__ = [
    "BoundingBox",
    "DatabaseHealth",
    "DetectionEvent",
    "HealthResponse",
    "ImageAnalysisResponse",
    "ImageDimensions",
    "Location",
    "Modality",
    "TrackSummary",
    "VideoAnalysisResponse",
]
