"""Computer vision API routes for image and video analysis."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    InvalidMediaError,
    ModelNotFoundError,
    UnsupportedDeviceError,
)
from backend.schemas.vision import ImageAnalysisResponse, VideoAnalysisResponse
from backend.services.vision_service import VisionService

logger = logging.getLogger("wildsense.api.vision")

router = APIRouter(prefix="/analyze", tags=["Computer Vision"])


def get_vision_service(settings: Settings = Depends(get_settings)) -> VisionService:
    """Provide a VisionService bound to application settings and cached YOLO engine."""
    try:
        return VisionService(settings=settings)
    except UnsupportedDeviceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _raise_http_for_vision_error(exc: Exception) -> None:
    """Map domain vision errors to appropriate HTTP status codes."""
    if isinstance(exc, InvalidMediaError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, UnsupportedDeviceError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, ModelNotFoundError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if isinstance(exc, InferenceError):
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    raise exc


@router.post(
    "/image",
    response_model=ImageAnalysisResponse,
    summary="Analyze an uploaded JPG, JPEG, or PNG image with YOLO11",
)
async def analyze_image(
    file: Annotated[UploadFile, File(description="JPG, JPEG, or PNG image file")],
    confidence_threshold: Annotated[
        float | None,
        Form(ge=0.0, le=1.0, description="Optional confidence threshold override in [0, 1]."),
    ] = None,
    source: Annotated[
        str | None,
        Form(description="Optional source identifier override (defaults to filename)."),
    ] = None,
    save_annotated: Annotated[
        bool,
        Form(description="Whether to save an OpenCV annotated output image."),
    ] = True,
    service: VisionService = Depends(get_vision_service),
) -> ImageAnalysisResponse:
    """Detect objects in an uploaded image and return canonical DetectionEvent results."""
    filename = file.filename or "upload.jpg"
    try:
        payload = await file.read()
        return service.analyze_image_bytes(
            payload,
            filename=filename,
            source=source,
            confidence_threshold=confidence_threshold,
            save_annotated=save_annotated,
        )
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError) as exc:
        logger.warning("Image analysis error for '%s': %s", filename, exc)
        _raise_http_for_vision_error(exc)
    finally:
        await file.close()


@router.post(
    "/video",
    response_model=VideoAnalysisResponse,
    summary="Analyze an uploaded video with frame extraction and IoU object tracking",
)
async def analyze_video(
    file: Annotated[UploadFile, File(description="Video file (.mp4, .avi, .mov, .mkv, .webm)")],
    confidence_threshold: Annotated[
        float | None,
        Form(ge=0.0, le=1.0, description="Optional confidence threshold override in [0, 1]."),
    ] = None,
    frame_stride: Annotated[
        int | None,
        Form(ge=1, description="Extract and analyze every Nth video frame."),
    ] = None,
    max_frames: Annotated[
        int | None,
        Form(ge=1, le=2000, description="Maximum number of sampled frames to analyze."),
    ] = None,
    source: Annotated[
        str | None,
        Form(description="Optional source identifier override (defaults to filename)."),
    ] = None,
    save_annotated: Annotated[
        bool,
        Form(description="Whether to save an OpenCV annotated output video."),
    ] = True,
    service: VisionService = Depends(get_vision_service),
) -> VideoAnalysisResponse:
    """Extract sampled video frames, run YOLO11 detection, and track objects across frames."""
    filename = file.filename or "upload.mp4"
    try:
        payload = await file.read()
        return service.analyze_video_bytes(
            payload,
            filename=filename,
            source=source,
            confidence_threshold=confidence_threshold,
            frame_stride=frame_stride,
            max_frames=max_frames,
            save_annotated=save_annotated,
        )
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError) as exc:
        logger.warning("Video analysis error for '%s': %s", filename, exc)
        _raise_http_for_vision_error(exc)
    finally:
        await file.close()
