"""Offline dataset catalogue under the configured API prefix."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.routing import APIRoute

from backend.engines.dataset_engine import DatasetError
from backend.schemas.dataset import (
    DatasetPage, DatasetQuality, DatasetStatus, DatasetSummary,
    ImportRequest, Modality, Split, SplitRequest,
)
from backend.services.dataset_service import CatalogConflict, DatasetService


class DatasetRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def bounded(request: Request):
            if request.method == "POST":
                # Only small control messages enter the API, including chunked requests.
                receive = request.receive
                remaining = 32768

                async def limited_receive():
                    nonlocal remaining
                    message = await receive()
                    remaining -= len(message.get("body", b""))
                    if remaining < 0:
                        raise HTTPException(413, "Dataset request exceeds 32 KiB")
                    return message

                request = Request(request.scope, receive=limited_receive)
            try:
                return await handler(request)
            except CatalogConflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except DatasetError as exc:
                raise HTTPException(400, str(exc)) from exc

        return bounded


router = APIRouter(prefix="/v1/datasets", tags=["Dataset Intelligence"], route_class=DatasetRoute)


def get_dataset_service(request: Request) -> DatasetService:
    return DatasetService(request.app.state.settings)


Service = Annotated[DatasetService, Depends(get_dataset_service)]


@router.get("/status")
def dataset_status(service: Service) -> DatasetStatus:
    return service.load().status()


@router.get("/summary")
def dataset_summary(service: Service) -> DatasetSummary:
    return service.load().summary()


@router.get("/quality")
def dataset_quality(service: Service) -> DatasetQuality:
    return service.load().quality()


@router.get("/samples")
def dataset_samples(
    service: Service, offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200), modality: Modality | None = None,
    split: Split | None = None, issues_only: bool = False,
) -> DatasetPage:
    return service.load().page(offset, limit, modality, split, issues_only)


@router.post("/import")
def import_dataset(payload: ImportRequest, service: Service) -> DatasetSummary:
    return service.import_manifest(payload).summary()


@router.post("/validate")
def validate_dataset(service: Service) -> DatasetQuality:
    return service.validate().quality()


@router.post("/prepare-splits")
def prepare_dataset_splits(service: Service, payload: SplitRequest | None = None) -> DatasetSummary:
    return service.split(payload or SplitRequest()).summary()
