"""BioNovel Discovery Engine API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

import json
import logging
from typing import Annotated

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import ValidationError

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    InvalidMediaError,
    ModelNotFoundError,
    UnsupportedDeviceError,
    WildSenseError,
)
from backend.engines.dataset_engine import DatasetError
from backend.schemas.discovery import (
    DiscoveryAnalysisResponse,
    DiscoveryAnalyzeRequest,
    DiscoveryEvaluateRequest,
    DiscoveryEvaluationResponse,
    DiscoveryPolicyConfig,
    DiscoveryStatusResponse,
    ReferenceBuildRequest,
    ReferenceBuildResponse,
)
from backend.schemas.fusion import ObservationContext
from backend.services.discovery_service import DiscoveryService
from backend.api.routes.pilot import router as pilot_router

logger = logging.getLogger("wildsense.api.discovery")

router = APIRouter(prefix="/v1/discovery", tags=["BioNovel Discovery"])
router.include_router(pilot_router)


def get_discovery_service(request: Request) -> DiscoveryService:
    """Provide a DiscoveryService bound to active application settings."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    try:
        return DiscoveryService(settings=settings)
    except (UnsupportedDeviceError, WildSenseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc


def _raise_http_for_discovery_error(exc: Exception) -> None:
    if isinstance(exc, (InvalidMediaError, UnsupportedDeviceError, DatasetError)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, ModelNotFoundError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if isinstance(exc, (InferenceError, WildSenseError)):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc
    raise exc


@router.get(
    "/status",
    response_model=DiscoveryStatusResponse,
    summary="Inspect BioNovel Discovery Engine readiness, reference index, and threshold policy",
)
def discovery_status(
    service: DiscoveryService = Depends(get_discovery_service),
) -> DiscoveryStatusResponse:
    """Return BioNovel reference status, calibration policy, and model availability."""
    try:
        return service.get_status()
    except Exception as exc:
        logger.exception("Discovery status error")
        _raise_http_for_discovery_error(exc)
        raise HTTPException(status_code=500, detail="Discovery status check failed.") from exc


@router.post(
    "/reference/build",
    response_model=ReferenceBuildResponse,
    summary="Build reproducible BioNovel reference index strictly from reference split",
)
def build_reference_index(
    payload: ReferenceBuildRequest | None = None,
    service: DiscoveryService = Depends(get_discovery_service),
) -> ReferenceBuildResponse:
    """Build or load the reference embedding & taxonomy index excluding calibration/test/held-out rows."""
    try:
        return service.build_reference(payload)
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError, DatasetError, WildSenseError) as exc:
        logger.warning("Reference build error: %s", exc)
        _raise_http_for_discovery_error(exc)
        raise


@router.post(
    "/analyze",
    response_model=DiscoveryAnalysisResponse,
    summary="Run BioNovel four-way open-set decision analysis on uploaded media or structured payloads",
)
async def analyze_discovery(
    request: Request,
    service: DiscoveryService = Depends(get_discovery_service),
) -> DiscoveryAnalysisResponse:
    """Accept either application/json (DiscoveryAnalyzeRequest) or multipart/form-data (image/audio)."""
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        image = form.get("image")
        audio = form.get("audio")
        context_json = form.get("context_json")
        policy_json = form.get("policy_json")
        sensor_id = form.get("sensor_id")
        sensor_zone = form.get("sensor_zone")
        session_id = form.get("session_id")
        raw_lat = form.get("latitude")
        raw_lon = form.get("longitude")

        ctx: ObservationContext | None = None
        try:
            if isinstance(context_json, str) and context_json.strip():
                ctx = ObservationContext.model_validate_json(context_json)
            elif any(
                v is not None and str(v).strip() != ""
                for v in (sensor_id, sensor_zone, session_id, raw_lat, raw_lon)
            ):
                ctx = ObservationContext(
                    sensor_id=str(sensor_id).strip() if isinstance(sensor_id, str) and sensor_id.strip() else None,
                    sensor_zone=str(sensor_zone).strip() if isinstance(sensor_zone, str) and sensor_zone.strip() else None,
                    session_id=str(session_id).strip() if isinstance(session_id, str) and session_id.strip() else None,
                    latitude=float(raw_lat) if raw_lat not in (None, "") else None,
                    longitude=float(raw_lon) if raw_lon not in (None, "") else None,
                )
            policy_override = (
                DiscoveryPolicyConfig.model_validate_json(policy_json)
                if isinstance(policy_json, str) and policy_json.strip()
                else None
            )
        except (ValueError, ValidationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid discovery context or policy parameters: {exc}",
            ) from exc

        image_bytes: bytes | None = None
        image_name: str | None = None
        audio_bytes: bytes | None = None
        audio_name: str | None = None

        try:
            if hasattr(image, "read"):
                image_bytes = await image.read()  # type: ignore[union-attr]
                image_name = getattr(image, "filename", None) or "upload.jpg"
            if hasattr(audio, "read"):
                audio_bytes = await audio.read()  # type: ignore[union-attr]
                audio_name = getattr(audio, "filename", None) or "upload.wav"

            return await run_in_threadpool(
                service.analyze_media_bytes,
                image_bytes=image_bytes,
                image_filename=image_name,
                audio_bytes=audio_bytes,
                audio_filename=audio_name,
                context=ctx,
                policy_override=policy_override,
            )
        except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError, DatasetError, WildSenseError) as exc:
            logger.warning("Discovery multipart analyze error: %s", exc)
            _raise_http_for_discovery_error(exc)
            raise
        finally:
            for upload in (image, audio):
                if hasattr(upload, "close"):
                    await upload.close()  # type: ignore[union-attr]

    # Default: JSON DiscoveryAnalyzeRequest
    try:
        raw_body = await request.body()
        if not raw_body.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Request body is required (JSON DiscoveryAnalyzeRequest or multipart media upload).",
            )
        payload = DiscoveryAnalyzeRequest.model_validate_json(raw_body)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid discovery analyze payload: {exc}",
        ) from exc

    try:
        return await run_in_threadpool(service.analyze_payload, payload)
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError, DatasetError, WildSenseError) as exc:
        logger.warning("Discovery JSON analyze error: %s", exc)
        _raise_http_for_discovery_error(exc)
        raise


@router.post(
    "/analyze/media",
    response_model=DiscoveryAnalysisResponse,
    summary="Typed multipart media upload endpoint for BioNovel open-set analysis",
)
async def analyze_discovery_media(
    image: Annotated[UploadFile | None, File(description="Optional JPG/JPEG/PNG image")] = None,
    audio: Annotated[UploadFile | None, File(description="Optional WAV/MP3/FLAC audio")] = None,
    context_json: Annotated[str | None, Form()] = None,
    sensor_zone: Annotated[str | None, Form()] = None,
    session_id: Annotated[str | None, Form()] = None,
    latitude: Annotated[float | None, Form(ge=-90.0, le=90.0)] = None,
    longitude: Annotated[float | None, Form(ge=-180.0, le=180.0)] = None,
    service: DiscoveryService = Depends(get_discovery_service),
) -> DiscoveryAnalysisResponse:
    """Upload image and/or audio files directly for BioNovel four-way open-set recognition."""
    ctx: ObservationContext | None = None
    try:
        if context_json and context_json.strip():
            ctx = ObservationContext.model_validate_json(context_json)
        elif any(v is not None for v in (sensor_zone, session_id, latitude, longitude)):
            ctx = ObservationContext(
                sensor_zone=sensor_zone,
                session_id=session_id,
                latitude=latitude,
                longitude=longitude,
            )
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid context parameters: {exc}",
        ) from exc

    try:
        image_bytes = await image.read() if image is not None else None
        image_name = image.filename or "upload.jpg" if image is not None else None
        audio_bytes = await audio.read() if audio is not None else None
        audio_name = audio.filename or "upload.wav" if audio is not None else None

        return await run_in_threadpool(
            service.analyze_media_bytes,
            image_bytes=image_bytes,
            image_filename=image_name,
            audio_bytes=audio_bytes,
            audio_filename=audio_name,
            context=ctx,
        )
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError, DatasetError, WildSenseError) as exc:
        logger.warning("Discovery media analyze error: %s", exc)
        _raise_http_for_discovery_error(exc)
        raise
    finally:
        for upload in (image, audio):
            if upload is not None:
                await upload.close()


@router.post(
    "/evaluate",
    response_model=DiscoveryEvaluationResponse,
    summary="Evaluate BioNovel Discovery Engine on calibration or test split",
)
def evaluate_discovery(
    payload: DiscoveryEvaluateRequest | None = None,
    service: DiscoveryService = Depends(get_discovery_service),
) -> DiscoveryEvaluationResponse:
    """Run reproducible open-set evaluation on calibration or test split and save evaluation JSON."""
    try:
        return service.evaluate(payload)
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError, DatasetError, WildSenseError) as exc:
        logger.warning("Discovery evaluation error: %s", exc)
        _raise_http_for_discovery_error(exc)
        raise
