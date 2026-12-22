"""Multimodal evidence fusion API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Annotated, Literal

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from pydantic import ValidationError

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    InvalidMediaError,
    ModelNotFoundError,
    UnsupportedDeviceError,
    WildSenseError,
)
from backend.schemas.fusion import FusionRequest, FusionResponse, ObservationContext
from backend.services.fusion_service import FusionService
from backend.services.observation_service import ObservationService

logger = logging.getLogger("wildsense.api.fusion")

router = APIRouter(prefix="/v1/fusion", tags=["Multimodal Fusion"])


def get_fusion_service(request: Request) -> FusionService:
    """Provide a FusionService reusing cached vision, audio, and fusion engines."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    try:
        return FusionService(settings=settings)
    except (UnsupportedDeviceError, WildSenseError) as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


def _raise_http_for_fusion_error(exc: Exception) -> None:
    if isinstance(exc, (InvalidMediaError, UnsupportedDeviceError)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, ModelNotFoundError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if isinstance(exc, (InferenceError, WildSenseError)):
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    raise exc


def _parse_context_json(raw_json: str | None, label: str) -> ObservationContext | None:
    if raw_json is None or not raw_json.strip():
        return None
    try:
        data = json.loads(raw_json)
        return ObservationContext.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid {label}: {exc}",
        ) from exc


def _build_context_from_fields(
    *,
    context_json: str | None,
    session_id: str | None,
    sensor_id: str | None,
    sensor_zone: str | None,
    capture_timestamp: str | None,
    recording_start_timestamp: str | None,
    latitude: float | None,
    longitude: float | None,
    location_accuracy: float | None,
    user_confirmed_shared_session: bool,
) -> ObservationContext | None:
    if context_json is not None and context_json.strip():
        return _parse_context_json(context_json, "context_json")

    has_any = any(
        v is not None
        for v in (
            session_id,
            sensor_id,
            sensor_zone,
            capture_timestamp,
            recording_start_timestamp,
            latitude,
            longitude,
            location_accuracy,
        )
    ) or user_confirmed_shared_session

    if not has_any:
        return None

    try:
        return ObservationContext(
            session_id=session_id,
            sensor_id=sensor_id,
            sensor_zone=sensor_zone,
            capture_timestamp=(
                datetime.fromisoformat(capture_timestamp.replace("Z", "+00:00"))
                if capture_timestamp
                else None
            ),
            recording_start_timestamp=(
                datetime.fromisoformat(recording_start_timestamp.replace("Z", "+00:00"))
                if recording_start_timestamp
                else None
            ),
            latitude=latitude,
            longitude=longitude,
            location_accuracy=location_accuracy,
            user_confirmed_shared_session=user_confirmed_shared_session,
        )
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid observation context fields: {exc}",
        ) from exc


@router.post(
    "/events",
    response_model=FusionResponse,
    summary="Fuse standardized DetectionEvent records into explainable wildlife observations",
)
def fuse_events(
    request: FusionRequest,
    save_result: bool = Query(
        default=False,
        description="Persist fused observations and evaluate decision rules in SQLite.",
    ),
    service: FusionService = Depends(get_fusion_service),
) -> FusionResponse:
    """Fuse precomputed vision/audio DetectionEvent objects with optional ObservationContext."""
    try:
        response = service.fuse_events(request)
        if save_result:
            ctx = request.context or request.vision_context or request.audio_context
            ObservationService(service.settings).persist_pipeline_outputs(
                source_pipeline="fusion_events",
                events=request.events,
                fused_observations=response.observations,
                session_id=response.session_id,
                sensor_id=ctx.sensor_id if ctx else None,
                sensor_zone=ctx.sensor_zone if ctx else None,
                capture_timestamp=(
                    ctx.capture_timestamp or ctx.recording_start_timestamp if ctx else None
                ),
                latitude=ctx.latitude if ctx else None,
                longitude=ctx.longitude if ctx else None,
            )
        return response
    except WildSenseError as exc:
        logger.warning("Event fusion error: %s", exc)
        _raise_http_for_fusion_error(exc)


@router.post(
    "/analyze",
    response_model=FusionResponse,
    summary="Analyze uploaded image/video/audio media and fuse multimodal evidence",
)
async def analyze_and_fuse(
    image: Annotated[UploadFile | None, File(description="Optional JPG/JPEG/PNG image")] = None,
    video: Annotated[UploadFile | None, File(description="Optional video file")] = None,
    audio: Annotated[UploadFile | None, File(description="Optional WAV/MP3/FLAC audio")] = None,
    context_json: Annotated[str | None, Form(description="Optional JSON ObservationContext")] = None,
    vision_context_json: Annotated[
        str | None, Form(description="Optional JSON ObservationContext for visual media")
    ] = None,
    audio_context_json: Annotated[
        str | None, Form(description="Optional JSON ObservationContext for audio media")
    ] = None,
    session_id: Annotated[str | None, Form()] = None,
    sensor_id: Annotated[str | None, Form()] = None,
    sensor_zone: Annotated[str | None, Form()] = None,
    capture_timestamp: Annotated[str | None, Form()] = None,
    recording_start_timestamp: Annotated[str | None, Form()] = None,
    latitude: Annotated[float | None, Form(ge=-90.0, le=90.0)] = None,
    longitude: Annotated[float | None, Form(ge=-180.0, le=180.0)] = None,
    location_accuracy: Annotated[float | None, Form(ge=0.0)] = None,
    user_confirmed_shared_session: Annotated[bool, Form()] = False,
    time_window_sec: Annotated[float | None, Form(gt=0.0)] = None,
    max_distance_meters: Annotated[float | None, Form(gt=0.0)] = None,
    min_model_score: Annotated[float | None, Form(ge=0.0, le=1.0)] = None,
    vision_confidence_threshold: Annotated[float | None, Form(ge=0.0, le=1.0)] = None,
    audio_confidence_threshold: Annotated[float | None, Form(ge=0.0, le=1.0)] = None,
    audio_top_k: Annotated[int | None, Form(ge=1, le=20)] = None,
    audio_analysis_mode: Annotated[
        Literal["auto", "yamnet", "signal_baseline"] | None, Form()
    ] = None,
    frame_stride: Annotated[int | None, Form(ge=1)] = None,
    max_frames: Annotated[int | None, Form(ge=1, le=2000)] = None,
    save_annotated_vision: Annotated[bool, Form()] = False,
    include_audio_embeddings: Annotated[bool, Form()] = True,
    save_result: Annotated[
        bool,
        Form(description="Persist fused observations, media refs, and YAMNet embeddings cleanly."),
    ] = False,
    service: FusionService = Depends(get_fusion_service),
) -> FusionResponse:
    """Run vision/audio inference on uploaded media and fuse all resulting evidence."""
    shared_ctx = _build_context_from_fields(
        context_json=context_json,
        session_id=session_id,
        sensor_id=sensor_id,
        sensor_zone=sensor_zone,
        capture_timestamp=capture_timestamp,
        recording_start_timestamp=recording_start_timestamp,
        latitude=latitude,
        longitude=longitude,
        location_accuracy=location_accuracy,
        user_confirmed_shared_session=user_confirmed_shared_session,
    )
    vision_ctx = _parse_context_json(vision_context_json, "vision_context_json")
    audio_ctx = _parse_context_json(audio_context_json, "audio_context_json")

    image_bytes: bytes | None = None
    image_name: str | None = None
    video_bytes: bytes | None = None
    video_name: str | None = None
    audio_bytes: bytes | None = None
    audio_name: str | None = None

    try:
        if image is not None:
            image_bytes = await image.read()
            image_name = image.filename or "upload.jpg"
        if video is not None:
            video_bytes = await video.read()
            video_name = video.filename or "upload.mp4"
        if audio is not None:
            audio_bytes = await audio.read()
            audio_name = audio.filename or "upload.wav"

        response = await run_in_threadpool(
            service.analyze_and_fuse,
            image_bytes=image_bytes,
            image_filename=image_name,
            video_bytes=video_bytes,
            video_filename=video_name,
            audio_bytes=audio_bytes,
            audio_filename=audio_name,
            context=shared_ctx,
            vision_context=vision_ctx,
            audio_context=audio_ctx,
            time_window_sec=time_window_sec,
            max_distance_meters=max_distance_meters,
            min_model_score=min_model_score,
            vision_confidence_threshold=vision_confidence_threshold,
            audio_confidence_threshold=audio_confidence_threshold,
            audio_top_k=audio_top_k,
            audio_analysis_mode=audio_analysis_mode,
            frame_stride=frame_stride,
            max_frames=max_frames,
            save_annotated_vision=save_annotated_vision,
            include_audio_embeddings=include_audio_embeddings,
        )
        if save_result:
            eff_ctx = shared_ctx or vision_ctx or audio_ctx
            media_files: list[tuple[str, str, bytes | None, str | None]] = []
            if image_bytes is not None and image_name:
                media_files.append((image_name, "image", image_bytes, None))
            if video_bytes is not None and video_name:
                media_files.append((video_name, "video", video_bytes, None))
            if audio_bytes is not None and audio_name:
                media_files.append((audio_name, "audio", audio_bytes, None))
            emb_vec = (
                response.audio_embedding_preserved.get("mean_embedding")
                if response.audio_embedding_preserved
                else None
            )
            ObservationService(service.settings).persist_pipeline_outputs(
                source_pipeline="fusion_analyze",
                fused_observations=response.observations,
                session_id=response.session_id,
                sensor_id=eff_ctx.sensor_id if eff_ctx else None,
                sensor_zone=eff_ctx.sensor_zone if eff_ctx else None,
                capture_timestamp=(
                    eff_ctx.capture_timestamp or eff_ctx.recording_start_timestamp
                    if eff_ctx
                    else None
                ),
                latitude=eff_ctx.latitude if eff_ctx else None,
                longitude=eff_ctx.longitude if eff_ctx else None,
                media_files=media_files,
                mean_embedding=emb_vec,
                embedding_source=audio_name or "fusion_audio",
            )
        return response
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError, WildSenseError) as exc:
        logger.warning("Multimodal fusion analyze error: %s", exc)
        _raise_http_for_fusion_error(exc)
    finally:
        for upload in (image, video, audio):
            if upload is not None:
                await upload.close()
