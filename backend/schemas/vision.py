"""Vision API response schemas reusing canonical DetectionEvent contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field

from backend.schemas.detection import DetectionEvent, Modality


class ImageDimensions(BaseModel):
    """Pixel dimensions of an analyzed image."""

    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)


class ImageAnalysisResponse(BaseModel):
    """Response returned by POST /api/analyze/image and image inference runs."""

    modality: Modality = Modality.IMAGE
    source: str
    model_name: str
    device: str
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    image_dimensions: ImageDimensions
    total_count: int = Field(..., ge=0)
    counts_by_label: dict[str, int] = Field(default_factory=dict)
    detections: list[DetectionEvent] = Field(default_factory=list)
    annotated_image_path: str | None = None
    species_adapter: str = Field(
        default="none",
        description="Active species classifier adapter name; 'none' means coarse detector labels only.",
    )


class TrackSummary(BaseModel):
    """Aggregated summary for a single tracked object across sampled video frames."""

    track_id: int = Field(..., ge=1)
    label: str
    species: str | None = None
    first_frame: int = Field(..., ge=0)
    last_frame: int = Field(..., ge=0)
    frame_hits: int = Field(..., ge=1)
    max_confidence: float = Field(..., ge=0.0, le=1.0)
    avg_confidence: float = Field(..., ge=0.0, le=1.0)


class VideoAnalysisResponse(BaseModel):
    """Response returned by POST /api/analyze/video and video inference runs."""

    modality: Modality = Modality.VIDEO
    source: str
    model_name: str
    device: str
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    fps: float = Field(..., ge=0.0)
    total_frames_in_video: int = Field(..., ge=0)
    frames_processed: int = Field(..., ge=0)
    frame_stride: int = Field(..., ge=1)
    unique_track_count: int = Field(..., ge=0)
    total_detections_across_frames: int = Field(..., ge=0)
    counts_by_label: dict[str, int] = Field(
        default_factory=dict,
        description="Unique tracked object counts grouped by detected label.",
    )
    tracks: list[TrackSummary] = Field(default_factory=list)
    detections: list[DetectionEvent] = Field(default_factory=list)
    annotated_video_path: str | None = None
    species_adapter: str = Field(
        default="none",
        description="Active species classifier adapter name; 'none' means coarse detector labels only.",
    )
