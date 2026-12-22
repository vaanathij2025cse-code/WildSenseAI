"""FastAPI routes for the Ghost Population bonus mission (Phase 4A)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from backend.schemas.ghost import (
    GhostBaselineResponse,
    GhostDataQualityResponse,
    GhostFeaturesPageResponse,
    GhostOverviewResponse,
    GhostSitesPageResponse,
    GhostSpeciesListResponse,
    GhostStatusResponse,
    GhostSurveysPageResponse,
)
from backend.services.ghost_service import GhostDataNotReadyError, GhostPopulationService

router = APIRouter(prefix="/v1/ghost", tags=["ghost-population"])


def _get_service(request: Request) -> GhostPopulationService:
    return GhostPopulationService(request.app.state.settings)


@router.get("/status", response_model=GhostStatusResponse)
def get_ghost_status(request: Request):
    return _get_service(request).get_status()


@router.get("/overview", response_model=GhostOverviewResponse)
def get_ghost_overview(request: Request):
    try:
        return _get_service(request).get_overview()
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/data-quality", response_model=GhostDataQualityResponse)
def get_ghost_data_quality(request: Request):
    try:
        return _get_service(request).get_data_quality()
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/baseline", response_model=GhostBaselineResponse)
def get_ghost_baseline(request: Request):
    try:
        return _get_service(request).get_baseline()
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/sites", response_model=GhostSitesPageResponse)
def list_ghost_sites(
    request: Request,
    region: str | None = Query(default=None),
    split: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).list_sites(
            region=region, split=split, limit=limit, offset=offset
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/species", response_model=GhostSpeciesListResponse)
def list_ghost_species(
    request: Request,
    guild: str | None = Query(default=None),
):
    try:
        return _get_service(request).list_species(guild=guild)
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/surveys", response_model=GhostSurveysPageResponse)
def list_ghost_surveys(
    request: Request,
    site_id: str | None = Query(default=None),
    wave: str | None = Query(default=None),
    modality: str | None = Query(default=None),
    effort_status: str | None = Query(default=None),
    split: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).list_surveys(
            site_id=site_id,
            wave=wave,
            modality=modality,
            effort_status=effort_status,
            split=split,
            limit=limit,
            offset=offset,
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/features", response_model=GhostFeaturesPageResponse)
def list_ghost_features(
    request: Request,
    site_id: str | None = Query(default=None),
    species_id: str | None = Query(default=None),
    wave: str | None = Query(default=None),
    region: str | None = Query(default=None),
    split: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).list_features(
            site_id=site_id,
            species_id=species_id,
            wave=wave,
            region=region,
            split=split,
            limit=limit,
            offset=offset,
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/reports/{report_name}")
def download_ghost_report(request: Request, report_name: str):
    """Download only explicitly permitted non-label audit JSON reports."""
    svc = _get_service(request)
    path = svc.get_permitted_report_path(report_name)
    if path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found. Permitted reports: data-quality, baseline.",
        )
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_name}' has not been generated yet.",
        )
    return FileResponse(path, media_type="application/json", filename=path.name)
