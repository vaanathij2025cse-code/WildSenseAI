"""Observation history, verification, export, and persistence routes (/api/v1/observations)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InvalidMediaError
from backend.schemas.observation import (
    DeleteObservationResponse,
    PaginatedObservationsResponse,
    PersistentObservation,
    SaveObservationRequest,
    SaveObservationResponse,
    VerifyObservationRequest,
)
from backend.services.observation_service import ObservationService

router = APIRouter(prefix="/v1/observations", tags=["Observations & Verification"])


def get_observation_service(request: Request) -> ObservationService:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return ObservationService(settings=settings)


@router.get(
    "",
    response_model=PaginatedObservationsResponse,
    summary="List paginated observations with filtering and sorting",
)
def list_observations(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    sort_by: str = Query(default="created_at"),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    species: str | None = Query(default=None),
    taxon_rank: str | None = Query(default=None),
    modality: str | None = Query(default=None),
    sensor_zone: str | None = Query(default=None),
    verification_status: Literal["unverified", "confirmed", "rejected", "uncertain"] | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    service: ObservationService = Depends(get_observation_service),
) -> PaginatedObservationsResponse:
    try:
        return service.list_observations(
            limit=limit,
            offset=offset,
            sort_by=sort_by,
            sort_order=sort_order,
            species=species,
            taxon_rank=taxon_rank,
            modality=modality,
            sensor_zone=sensor_zone,
            verification_status=verification_status,
            start_date=start_date,
            end_date=end_date,
        )
    except InvalidMediaError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


# Registered BEFORE /{observation_id} so '/export' never matches dynamic ID lookup.
@router.get(
    "/export",
    summary="Export filtered observations as JSON or CSV",
)
def export_observations(
    format: Literal["json", "csv"] = Query(default="json"),
    species: str | None = Query(default=None),
    taxon_rank: str | None = Query(default=None),
    modality: str | None = Query(default=None),
    sensor_zone: str | None = Query(default=None),
    verification_status: Literal["unverified", "confirmed", "rejected", "uncertain"] | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    limit: int = Query(default=5000, ge=1, le=20000),
    service: ObservationService = Depends(get_observation_service),
) -> Response:
    body, media_type = service.export_observations(
        export_format=format,
        species=species,
        taxon_rank=taxon_rank,
        modality=modality,
        sensor_zone=sensor_zone,
        verification_status=verification_status,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
    )
    ext = "csv" if format == "csv" else "json"
    return Response(
        content=body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="wildsense_observations.{ext}"'},
    )


@router.post(
    "",
    response_model=SaveObservationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Persist DetectionEvent and/or FusedObservation records to SQLite",
)
def save_observations(
    payload: SaveObservationRequest,
    service: ObservationService = Depends(get_observation_service),
) -> SaveObservationResponse:
    return service.save_observations(payload)


@router.get(
    "/{observation_id}",
    response_model=PersistentObservation,
    summary="Retrieve one observation including model predictions, candidates, and review history",
)
def get_observation(
    observation_id: str,
    service: ObservationService = Depends(get_observation_service),
) -> PersistentObservation:
    obs = service.get_observation(observation_id)
    if obs is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Observation '{observation_id}' not found.",
        )
    return obs


@router.patch(
    "/{observation_id}/verify",
    response_model=PersistentObservation,
    summary="Submit expert confirmation, rejection, uncertainty flag, or taxonomy correction",
)
def verify_observation(
    observation_id: str,
    payload: VerifyObservationRequest,
    service: ObservationService = Depends(get_observation_service),
) -> PersistentObservation:
    updated = service.verify_observation(observation_id, payload)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Observation '{observation_id}' not found.",
        )
    return updated


@router.delete(
    "/{observation_id}",
    response_model=DeleteObservationResponse,
    summary="Delete an observation and clean up referencing alert links cleanly",
)
def delete_observation(
    observation_id: str,
    service: ObservationService = Depends(get_observation_service),
) -> DeleteObservationResponse:
    res = service.delete_observation(observation_id)
    if not res.deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Observation '{observation_id}' not found.",
        )
    return res
