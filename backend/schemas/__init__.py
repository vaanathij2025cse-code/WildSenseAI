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
from backend.schemas.fusion import (
    EvidenceItem,
    EvidenceRelationship,
    EvidenceStrength,
    FusedObservation,
    FusionRequest,
    FusionResponse,
    ObservationContext,
    SpatialContext,
    TimeInterval,
)
from backend.schemas.health import DatabaseHealth, HealthResponse
from backend.schemas.vision import (
    ImageAnalysisResponse,
    ImageDimensions,
    TrackSummary,
    VideoAnalysisResponse,
)
from backend.schemas.wildlife import (
    SpeciesCandidate,
    WildlifeAnalysisResponse,
    WildlifeDetection,
    WildlifeModelStatus,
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
    "EvidenceItem",
    "EvidenceRelationship",
    "EvidenceStrength",
    "FusedObservation",
    "FusionRequest",
    "FusionResponse",
    "HealthResponse",
    "ImageAnalysisResponse",
    "ImageDimensions",
    "Location",
    "Modality",
    "ObservationContext",
    "RecordingSoundSummary",
    "SoundSummaryItem",
    "SpatialContext",
    "SpeciesCandidate",
    "TimeInterval",
    "TrackSummary",
    "VideoAnalysisResponse",
    "WildlifeAnalysisResponse",
    "WildlifeDetection",
    "WildlifeModelStatus",
]
