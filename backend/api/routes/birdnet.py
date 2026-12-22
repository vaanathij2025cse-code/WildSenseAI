"""BirdNET V2.4 avian acoustic species API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InferenceError, InvalidMediaError, ModelNotFoundError
from backend.schemas.audio import BirdNetAnalysisResponse, BirdNetModelStatus
from backend.services.birdnet_service import BirdNetService
from backend.services.observation_service import ObservationService

router = APIRouter(prefix="/v1/birdnet", tags=["Avian Acoustic Recognition"])


def get_birdnet_service(request: Request) -> BirdNetService:
    """Provide a BirdNetService bound to application settings and cached classifier."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return BirdNetService(settings=settings)


def _raise_http_for_birdnet_error(exc: Exception) -> None:
    if isinstance(exc, InvalidMediaError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, ModelNotFoundError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if isinstance(exc, InferenceError):
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    raise exc


@router.get(
    "/status",
    response_model=BirdNetModelStatus,
    summary="Inspect local BirdNET V2.4 TFLite weights, metadata model, and licensing",
)
def birdnet_status(
    service: BirdNetService = Depends(get_birdnet_service),
) -> BirdNetModelStatus:
    """Return offline BirdNET V2.4 model availability, capabilities, and license details."""
    return service.get_status()


@router.post(
    "/analyze",
    response_model=BirdNetAnalysisResponse,
    summary="Identify bird species in uploaded WAV/MP3/FLAC audio using BirdNET V2.4",
)
async def analyze_bird_audio(
    file: Annotated[UploadFile, File(description="Audio file (.wav, .mp3, or .flac)")],
    confidence_threshold: Annotated[
        float | None,
        Form(ge=0.0, le=1.0, description="Minimum sigmoid confidence score in [0.0, 1.0]."),
    ] = None,
    top_k: Annotated[
        int | None,
        Form(ge=1, le=25, description="Maximum candidate species per 3.0s window."),
    ] = None,
    overlap_sec: Annotated[
        float | None,
        Form(ge=0.0, lt=3.0, description="Optional sliding window overlap in seconds [0.0, 3.0)."),
    ] = None,
    latitude: Annotated[
        float | None,
        Form(ge=-90.0, le=90.0, description="Optional WGS84 latitude for BirdNET meta-model."),
    ] = None,
    longitude: Annotated[
        float | None,
        Form(ge=-180.0, le=180.0, description="Optional WGS84 longitude for BirdNET meta-model."),
    ] = None,
    recording_date: Annotated[
        date | None,
        Form(description="Optional recording date (YYYY-MM-DD) for seasonal BirdNET meta-model."),
    ] = None,
    apply_geo_filter: Annotated[
        bool,
        Form(description="Filter implausible species using BirdNET meta-model when coordinates are supplied."),
    ] = True,
    include_non_species: Annotated[
        bool,
        Form(description="Include BirdNET's 11 non-species labels (Dog, Engine, Human vocal, etc.)."),
    ] = False,
    source: Annotated[
        str | None,
        Form(description="Optional source identifier override (defaults to uploaded filename)."),
    ] = None,
    save_result: Annotated[
        bool,
        Form(description="Persist BirdNET species detections and evaluate decision rules in SQLite."),
    ] = False,
    sensor_zone: Annotated[
        str | None,
        Form(description="Optional sensor zone identifier when persisting results."),
    ] = None,
    session_id: Annotated[
        str | None,
        Form(description="Optional session ID when persisting results."),
    ] = None,
    service: BirdNetService = Depends(get_birdnet_service),
) -> BirdNetAnalysisResponse:
    """Identify bird vocalizations across 3.0s windows at 48 kHz using offline BirdNET V2.4."""
    filename = file.filename or "upload.wav"
    try:
        payload = await file.read()
        result = await run_in_threadpool(
            service.analyze_audio_bytes,
            payload,
            filename=filename,
            source=source,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            overlap_sec=overlap_sec,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            apply_geo_filter=apply_geo_filter,
            include_non_species=include_non_species,
        )
        if save_result:
            ObservationService(service.settings).persist_pipeline_outputs(
                source_pipeline="birdnet",
                events=result.detection_events,
                session_id=session_id,
                sensor_zone=sensor_zone,
                latitude=latitude,
                longitude=longitude,
                media_files=[(filename, "audio", payload, None)],
            )
        return result
    except (InvalidMediaError, ModelNotFoundError, InferenceError) as exc:
        _raise_http_for_birdnet_error(exc)
