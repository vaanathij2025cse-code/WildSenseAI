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


@router.get("/occupancy")
def get_ghost_occupancy(
    request: Request,
    site_id: str | None = Query(default=None),
    species_id: str | None = Query(default=None),
    region: str | None = Query(default=None),
    partition: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
):
    try:
        return _get_service(request).get_occupancy_summary(
            site_id=site_id, species_id=species_id, region=region, partition=partition
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/predictions")
def list_ghost_predictions(
    request: Request,
    region: str | None = Query(default=None),
    species_id: str | None = Query(default=None),
    site_id: str | None = Query(default=None),
    wave: str | None = Query(default=None),
    partition: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
    sort_by: str | None = Query(default=None),
    sort_dir: str = Query(default="desc", pattern="^(?i)(asc|desc)$"),
    limit: int = Query(default=50, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).list_predictions(
            region=region,
            species_id=species_id,
            site_id=site_id,
            wave=wave,
            partition=partition,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/trends")
def get_ghost_trends(request: Request):
    try:
        return _get_service(request).get_trends()
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/local-loss")
def list_ghost_local_loss(
    request: Request,
    region: str | None = Query(default=None),
    species_id: str | None = Query(default=None),
    site_id: str | None = Query(default=None),
    partition: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
    change_category: str | None = Query(default=None),
    sort_by: str | None = Query(default="loss_probability"),
    sort_dir: str = Query(default="desc", pattern="^(?i)(asc|desc)$"),
    limit: int = Query(default=50, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).list_local_loss(
            region=region,
            species_id=species_id,
            site_id=site_id,
            partition=partition,
            change_category=change_category,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/uncertainty")
def list_ghost_uncertainty(
    request: Request,
    region: str | None = Query(default=None),
    species_id: str | None = Query(default=None),
    site_id: str | None = Query(default=None),
    wave: str | None = Query(default=None),
    partition: str | None = Query(default=None, pattern="^(?i)(CAL|BLIND)$"),
    sort_by: str | None = Query(default="predictive_entropy"),
    sort_dir: str = Query(default="desc", pattern="^(?i)(asc|desc)$"),
    limit: int = Query(default=50, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).list_uncertainty(
            region=region,
            species_id=species_id,
            site_id=site_id,
            wave=wave,
            partition=partition,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/priority")
def list_ghost_priority(
    request: Request,
    region: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    try:
        return _get_service(request).get_priority_list(region=region, limit=limit, offset=offset)
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/verification-plan")
def get_ghost_verification_plan(
    request: Request,
    budget: float | None = Query(default=None, ge=0.0, le=500.0),
    scope: str | None = Query(default=None, pattern="^(?i)(BLIND|CAL|ALL)$"),
):
    try:
        return _get_service(request).get_verification_plan(budget=budget, scope=scope)
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/model-comparison")
def get_ghost_model_comparison(request: Request):
    try:
        return _get_service(request).get_model_comparison()
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/evaluation")
def get_ghost_evaluation(request: Request):
    try:
        return _get_service(request).get_evaluation()
    except GhostDataNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/export")
def export_ghost_artifact(
    request: Request,
    artifact: str = Query(...),
    fmt: str = Query(default="json", alias="format", pattern="^(?i)(json|csv)$"),
):
    svc = _get_service(request)
    res = svc.get_export_path(artifact, fmt)
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unsupported artifact/format combination.",
        )
    path, media_type = res
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact}' ({fmt}) has not been generated yet.",
        )
    return FileResponse(path, media_type=media_type, filename=path.name)
