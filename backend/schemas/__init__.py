"""Pydantic schemas for WildSense AI."""

from backend.schemas.audio import (
    AcousticFeatures,
    AcousticModelStatus,
    AudioAnalysisResponse,
    AudioMetadata,
    AudioSegmentAnalysis,
    RecordingSoundSummary,
    SoundSummaryItem,
)
from backend.schemas.detection import BoundingBox, DetectionEvent, Location, Modality
from backend.schemas.health import DatabaseHealth, HealthResponse
from backend.schemas.vision import (
    ImageAnalysisResponse,
    ImageDimensions,
    TrackSummary,
    VideoAnalysisResponse,
)

__all__ = [
    "AcousticFeatures",
    "AcousticModelStatus",
    "AudioAnalysisResponse",
    "AudioMetadata",
    "AudioSegmentAnalysis",
    "BoundingBox",
    "DatabaseHealth",
    "DetectionEvent",
    "HealthResponse",
    "ImageAnalysisResponse",
    "ImageDimensions",
    "Location",
    "Modality",
    "RecordingSoundSummary",
    "SoundSummaryItem",
    "TrackSummary",
    "VideoAnalysisResponse",
]
