"""Pydantic schemas for the Phase 3 Acoustic Intelligence Engine."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.schemas.detection import DetectionEvent, Modality


class AudioMetadata(BaseModel):
    """Technical metadata for a decoded and preprocessed audio clip."""

    filename: str
    format: str
    original_sample_rate_hz: int = Field(..., ge=1)
    target_sample_rate_hz: int = Field(..., ge=1)
    original_channels: int = Field(..., ge=1)
    mono_converted: bool
    normalized: bool
    duration_sec: float = Field(..., ge=0.0)
    total_samples: int = Field(..., ge=0)


class AcousticFeatures(BaseModel):
    """Measurable acoustic features extracted from an audio signal or segment."""

    duration_sec: float = Field(..., ge=0.0)
    rms_mean: float = Field(..., ge=0.0)
    rms_max: float = Field(..., ge=0.0)
    zcr_mean: float = Field(..., ge=0.0, le=1.0)
    zcr_max: float = Field(..., ge=0.0, le=1.0)
    spectral_centroid_mean_hz: float = Field(..., ge=0.0)
    spectral_centroid_max_hz: float = Field(..., ge=0.0)
    mfcc_mean: list[float] = Field(default_factory=list)
    mfcc_std: list[float] = Field(default_factory=list)
    mel_band_means_db: list[float] = Field(default_factory=list)
    mel_db_min: float
    mel_db_max: float
    mel_db_mean: float
    n_mfcc: int = Field(..., ge=1)
    n_mels: int = Field(..., ge=1)
    is_silent: bool


class AudioSegmentAnalysis(BaseModel):
    """Per-segment timestamped feature extraction and signal baseline summary."""

    segment_index: int = Field(..., ge=0)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    duration_sec: float = Field(..., ge=0.0)
    signal_activity: Literal["silent", "low_energy", "active"]
    spectral_band_hint: str
    features: AcousticFeatures


class SoundSummaryItem(BaseModel):
    """Recording-level aggregation for a detected acoustic class."""

    label: str
    max_confidence: float = Field(..., ge=0.0, le=1.0)
    mean_confidence: float = Field(..., ge=0.0, le=1.0)
    occurrences: int = Field(..., ge=1)
    first_seen_sec: float = Field(..., ge=0.0)
    last_seen_sec: float = Field(..., ge=0.0)


class RecordingSoundSummary(BaseModel):
    """Recording-level sound detections, latency, and optional pooled embeddings."""

    total_predictions: int = Field(default=0, ge=0)
    unique_labels: int = Field(default=0, ge=0)
    top_sounds: list[SoundSummaryItem] = Field(default_factory=list)
    inference_latency_ms: float | None = Field(default=None, ge=0.0)
    embedding_dim: int | None = Field(default=None, ge=1)
    mean_embedding: list[float] | None = None


class AcousticModelStatus(BaseModel):
    """Status report for the configured acoustic analysis / classifier backend."""

    engine_name: str
    analysis_mode: Literal["signal_baseline", "pretrained_classifier"]
    classifier_available: bool
    species_identification_supported: bool
    model_configured: bool
    model_path: str | None = None
    model_exists: bool
    status: Literal[
        "ready_baseline",
        "ready_classifier",
        "missing_model",
        "adapter_required",
    ]
    runtime: str | None = None
    class_count: int | None = None
    supported_formats: list[str] = Field(default_factory=list)
    target_sample_rate_hz: int = Field(..., ge=1)
    segment_duration_sec: float = Field(..., gt=0.0)
    offline_only: bool = True
    detail: str


class AudioAnalysisResponse(BaseModel):
    """Structured response returned by POST /api/v1/audio/analyze."""

    modality: Modality = Modality.AUDIO
    source: str
    analysis_mode: Literal["signal_baseline", "pretrained_classifier"]
    classifier_mode: str | None = None
    notice: str
    audio_metadata: AudioMetadata
    summary_features: AcousticFeatures
    segment_duration_sec: float = Field(..., gt=0.0)
    segments_count: int = Field(..., ge=0)
    segments: list[AudioSegmentAnalysis] = Field(default_factory=list)
    model_status: AcousticModelStatus
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    birdnet_latency_ms: float | None = Field(default=None, ge=0.0)
    warnings: list[str] = Field(default_factory=list)
    recording_summary: RecordingSoundSummary = Field(default_factory=RecordingSoundSummary)
    predictions: list[DetectionEvent] = Field(default_factory=list)


class BirdNetPredictionItem(BaseModel):
    """Timestamped BirdNET V2.4 species or non-species prediction."""

    common_name: str
    scientific_name: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    window_index: int = Field(..., ge=0)
    is_species: bool = True
    geo_occurrence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_label: str


class BirdNetModelStatus(BaseModel):
    """Status and provenance report for the local BirdNET V2.4 acoustic species engine."""

    engine_name: str = "birdnet-v2.4"
    model_version: str = "V2.4"
    enabled: bool = True
    available: bool
    species_identification_supported: bool = True
    model_path: str
    labels_path: str
    meta_model_path: str | None = None
    meta_model_available: bool = False
    runtime: str = "ai-edge-litert"
    class_count: int | None = None
    sample_rate_hz: int = 48000
    window_sec: float = 3.0
    overlap_sec: float = 0.0
    supported_formats: list[str] = Field(default_factory=list)
    weights_license: str = "CC BY-NC-SA 4.0 (Non-Commercial ShareAlike)"
    code_license: str = "MIT (birdnet-team/BirdNET-Analyzer)"
    offline_only: bool = True
    status: Literal["ready", "disabled", "missing_model"]
    detail: str


class BirdNetAnalysisResponse(BaseModel):
    """Structured response returned by POST /api/v1/birdnet/analyze."""

    modality: Modality = Modality.AUDIO
    source: str
    model_name: str = "birdnet-v2.4"
    model_version: str = "V2.4"
    audio_metadata: AudioMetadata
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    top_k: int = Field(..., ge=1)
    overlap_sec: float = Field(default=0.0, ge=0.0)
    latitude: float | None = None
    longitude: float | None = None
    recording_date: date | None = None
    geo_filter_applied: bool = False
    geo_week: int | None = None
    inference_latency_ms: float = Field(..., ge=0.0)
    windows_analyzed: int = Field(..., ge=0)
    silent_windows_skipped: int = Field(..., ge=0)
    predictions: list[BirdNetPredictionItem] = Field(default_factory=list)
    detection_events: list[DetectionEvent] = Field(default_factory=list)
    uncertain_top_candidate: dict[str, Any] | None = None
    model_provenance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
