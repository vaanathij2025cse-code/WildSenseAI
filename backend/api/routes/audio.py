"""Acoustic intelligence API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

from datetime import date
import logging
from typing import Annotated, Literal

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InferenceError, InvalidMediaError, ModelNotFoundError
from backend.schemas.audio import AcousticModelStatus, AudioAnalysisResponse
from backend.services.audio_service import AudioService
from backend.services.observation_service import ObservationService

logger = logging.getLogger("wildsense.api.audio")

router = APIRouter(prefix="/v1/audio", tags=["Acoustic Intelligence"])


def get_audio_service(request: Request) -> AudioService:
    """Provide an AudioService bound to application settings and cached AcousticEngine."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return AudioService(settings=settings)


def _raise_http_for_audio_error(exc: Exception) -> None:
    """Map domain acoustic errors to appropriate HTTP status codes."""
    if isinstance(exc, InvalidMediaError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, ModelNotFoundError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if isinstance(exc, InferenceError):
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    raise exc


@router.get(
    "/status",
    response_model=AcousticModelStatus,
    summary="Inspect acoustic engine configuration, supported decoders, and model status",
)
def audio_status(
    analysis_mode: Annotated[
        Literal["auto", "yamnet", "birdnet", "combined", "signal_baseline"] | None,
        Query(
            description="Optional analysis mode to inspect ('auto', 'yamnet', 'birdnet', 'combined', or 'signal_baseline')."
        ),
    ] = None,
    service: AudioService = Depends(get_audio_service),
) -> AcousticModelStatus:
    """Return offline acoustic engine capabilities and classifier readiness."""
    try:
        return service.get_status(analysis_mode=analysis_mode)
    except InferenceError as exc:
        _raise_http_for_audio_error(exc)


@router.post(
    "/analyze",
    response_model=AudioAnalysisResponse,
    summary="Preprocess, segment, extract features, and classify WAV/MP3/FLAC audio",
)
async def analyze_audio(
    file: Annotated[UploadFile, File(description="Audio file (.wav, .mp3, or .flac)")],
    target_sample_rate: Annotated[
        int | None,
        Form(ge=1000, le=192000, description="Optional target sample rate in Hz (default 16000)."),
    ] = None,
    segment_duration_sec: Annotated[
        float | None,
        Form(gt=0.0, le=300.0, description="Optional segment duration in seconds (default 5.0)."),
    ] = None,
    normalize: Annotated[
        bool | None,
        Form(description="Whether to peak-normalize DSP feature waveforms (raw waveform is always kept for pretrained inference)."),
    ] = None,
    analysis_mode: Annotated[
        Literal["auto", "yamnet", "birdnet", "combined", "signal_baseline"] | None,
        Form(
            description="Analysis mode override: 'auto', 'yamnet', 'birdnet', 'combined', or 'signal_baseline'."
        ),
    ] = None,
    confidence_threshold: Annotated[
        float | None,
        Form(ge=0.0, le=1.0, description="Minimum classifier confidence threshold in [0.0, 1.0]."),
    ] = None,
    top_k: Annotated[
        int | None,
        Form(ge=1, le=20, description="Maximum predictions emitted per analysis window."),
    ] = None,
    include_embeddings: Annotated[
        bool,
        Form(description="Whether to include pooled recording embeddings in recording_summary."),
    ] = True,
    latitude: Annotated[
        float | None,
        Form(ge=-90.0, le=90.0, description="Optional WGS84 latitude for BirdNET seasonal/geo filtering."),
    ] = None,
    longitude: Annotated[
        float | None,
        Form(ge=-180.0, le=180.0, description="Optional WGS84 longitude for BirdNET seasonal/geo filtering."),
    ] = None,
    recording_date: Annotated[
        date | None,
        Form(description="Optional recording date (YYYY-MM-DD) for BirdNET seasonal meta-model."),
    ] = None,
    apply_geo_filter: Annotated[
        bool,
        Form(description="Apply BirdNET geographic plausibility filter when coordinates are supplied."),
    ] = True,
    source: Annotated[
        str | None,
        Form(description="Optional source identifier override (defaults to filename)."),
    ] = None,
    save_result: Annotated[
        bool,
        Form(description="Persist acoustic observations and 1024-D YAMNet embeddings to SQLite."),
    ] = False,
    sensor_zone: Annotated[
        str | None,
        Form(description="Optional sensor zone identifier when persisting results."),
    ] = None,
    session_id: Annotated[
        str | None,
        Form(description="Optional session ID when persisting results."),
    ] = None,
    service: AudioService = Depends(get_audio_service),
) -> AudioAnalysisResponse:
    """Analyze an uploaded audio clip and return metadata, features, segments, and predictions."""
    filename = file.filename or "upload.wav"
    try:
        payload = await file.read()
        result = await run_in_threadpool(
            service.analyze_audio_bytes,
            payload,
            filename=filename,
            source=source,
            target_sample_rate=target_sample_rate,
            segment_duration_sec=segment_duration_sec,
            normalize=normalize,
            analysis_mode=analysis_mode,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            include_embeddings=include_embeddings,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            apply_geo_filter=apply_geo_filter,
        )
        if save_result:
            ObservationService(service.settings).persist_pipeline_outputs(
                source_pipeline="audio",
                events=result.predictions,
                session_id=session_id,
                sensor_zone=sensor_zone,
                latitude=latitude,
                longitude=longitude,
                media_files=[(filename, "audio", payload, None)],
                mean_embedding=result.recording_summary.mean_embedding,
                embedding_source=result.source,
                embedding_labels=[s.label for s in result.recording_summary.top_sounds[:10]],
            )
        return result
    except (InvalidMediaError, ModelNotFoundError, InferenceError) as exc:
        logger.warning("Audio analysis error for '%s': %s", filename, exc)
        _raise_http_for_audio_error(exc)
    finally:
        await file.close()
