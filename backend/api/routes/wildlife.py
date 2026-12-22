"""Wildlife species recognition API routes (mounted under settings.api_prefix)."""

from __future__ import annotations

import logging
from typing import Annotated

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    InvalidMediaError,
    ModelNotFoundError,
    UnsupportedDeviceError,
)
from backend.schemas.observation import SpeciesCandidateRecord
from backend.schemas.wildlife import WildlifeAnalysisResponse, WildlifeModelStatus
from backend.services.observation_service import ObservationService
from backend.services.wildlife_service import WildlifeService

logger = logging.getLogger("wildsense.api.wildlife")

router = APIRouter(prefix="/v1/wildlife", tags=["Wildlife Recognition"])


def get_wildlife_service(request: Request) -> WildlifeService:
    """Provide a WildlifeService bound to active settings and cached SpeciesNet engine."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return WildlifeService(settings=settings)


def _raise_http_for_wildlife_error(exc: Exception) -> None:
    if isinstance(exc, (InvalidMediaError, UnsupportedDeviceError)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, ModelNotFoundError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if isinstance(exc, InferenceError):
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    raise exc


@router.get(
    "/status",
    response_model=WildlifeModelStatus,
    summary="Inspect local SpeciesNet model assets and runtime availability",
)
def wildlife_status(
    service: WildlifeService = Depends(get_wildlife_service),
) -> WildlifeModelStatus:
    """Return offline SpeciesNet + MegaDetector availability and provenance."""
    return service.get_status()


@router.post(
    "/analyze",
    response_model=WildlifeAnalysisResponse,
    summary="Identify wildlife species in an uploaded image using Google SpeciesNet",
)
async def analyze_wildlife(
    file: Annotated[UploadFile, File(description="JPG, JPEG, or PNG wildlife image")],
    confidence_threshold: Annotated[
        float | None,
        Form(ge=0.0, le=1.0, description="Optional minimum confidence threshold in [0, 1]."),
    ] = None,
    top_k: Annotated[
        int | None,
        Form(ge=1, le=20, description="Maximum top-k candidate species per detection."),
    ] = None,
    country: Annotated[
        str | None,
        Form(description="Optional ISO 3166-1 Alpha-3 country code (e.g., IND, USA) for geofencing."),
    ] = None,
    admin1_region: Annotated[
        str | None,
        Form(description="Optional ISO 3166-2 first-level administrative region code."),
    ] = None,
    latitude: Annotated[float | None, Form(ge=-90.0, le=90.0)] = None,
    longitude: Annotated[float | None, Form(ge=-180.0, le=180.0)] = None,
    source: Annotated[
        str | None,
        Form(description="Optional source identifier override (defaults to filename)."),
    ] = None,
    save_annotated: Annotated[
        bool,
        Form(description="Whether to save an OpenCV annotated output image."),
    ] = True,
    save_result: Annotated[
        bool,
        Form(description="Persist wildlife detections, candidates, and trigger decision rules."),
    ] = False,
    sensor_zone: Annotated[
        str | None,
        Form(description="Optional sensor zone identifier when persisting results."),
    ] = None,
    session_id: Annotated[
        str | None,
        Form(description="Optional session ID when persisting results."),
    ] = None,
    service: WildlifeService = Depends(get_wildlife_service),
) -> WildlifeAnalysisResponse:
    """Detect and classify wildlife in an image via local SpeciesNet + MegaDetector."""
    filename = file.filename or "upload.jpg"
    try:
        payload = await file.read()
        result = await run_in_threadpool(
            service.analyze_image_bytes,
            payload,
            filename=filename,
            source=source,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            country=country,
            admin1_region=admin1_region,
            latitude=latitude,
            longitude=longitude,
            save_annotated=save_annotated,
        )
        if save_result:
            cands_by_ev: dict[str, list[SpeciesCandidateRecord]] = {}
            for det_ev, w_det in zip(result.detections, result.wildlife_detections):
                cands_by_ev[det_ev.event_id] = [
                    SpeciesCandidateRecord(
                        rank_order=idx + 1,
                        common_name=c.common_name or c.raw_label,
                        scientific_name=c.scientific_name,
                        taxon_rank=c.taxon_rank,
                        confidence=c.confidence,
                        model_name=det_ev.model_name,
                    )
                    for idx, c in enumerate(w_det.top_k_candidates)
                ]
            ObservationService(service.settings).persist_pipeline_outputs(
                source_pipeline="speciesnet",
                events=result.detections,
                session_id=session_id,
                sensor_zone=sensor_zone,
                latitude=latitude,
                longitude=longitude,
                media_files=[(filename, "image", payload, result.annotated_image_path)],
                candidates_by_event_id=cands_by_ev,
            )
        return result
    except (InvalidMediaError, UnsupportedDeviceError, ModelNotFoundError, InferenceError) as exc:
        logger.warning("Wildlife recognition error for '%s': %s", filename, exc)
        _raise_http_for_wildlife_error(exc)
    finally:
        await file.close()
