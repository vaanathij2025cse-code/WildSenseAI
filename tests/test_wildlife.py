"""Tests for Phase 5A wildlife recognition (Google SpeciesNet + MegaDetector)."""

from __future__ import annotations

import asyncio
import io
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException, UploadFile

from backend.api.routes.wildlife import analyze_wildlife, wildlife_status
from backend.core.config import PROJECT_ROOT, Settings
from backend.core.exceptions import InvalidMediaError, ModelNotFoundError
from backend.engines.fusion_engine import MultimodalFusionEngine
from backend.engines.speciesnet_adapter import (
    SpeciesNetCropClassifierAdapter,
    SpeciesNetEngine,
    parse_speciesnet_taxonomy,
)
from backend.main import create_app
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.fusion import FusionRequest, ObservationContext
from backend.services.wildlife_service import WildlifeService

SPECIESNET_DIR = PROJECT_ROOT / "models" / "speciesnet"
SPECIESNET_PY = PROJECT_ROOT / ".venv_speciesnet" / "Scripts" / "python.exe"
LABEL_MAPPING = PROJECT_ROOT / "configs" / "label_mapping.json"
WILDLIFE_DIR = PROJECT_ROOT / "sample_inputs" / "wildlife"

_T0 = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)


def test_speciesnet_taxonomy_parsing_distinguishes_ranks_and_unknowns() -> None:
    """Taxonomic parser separates confirmed species from family rollups, coarse labels, and blanks."""
    tiger = parse_speciesnet_taxonomy(
        "abc;mammalia;carnivora;felidae;panthera;tigris;tiger"
    )
    assert tiger.scientific_name == "Panthera tigris"
    assert tiger.common_name == "tiger"
    assert tiger.taxon_rank == "species"
    assert tiger.is_confirmed_species is True
    assert tiger.is_uncertain_or_unknown is False

    bovidae = parse_speciesnet_taxonomy(
        "8cf3fce2;mammalia;artiodactyla;bovidae;;;bovidae family"
    )
    assert bovidae.taxon_rank == "family"
    assert bovidae.scientific_name == "Bovidae"
    assert bovidae.is_confirmed_species is False
    assert bovidae.is_uncertain_or_unknown is True

    generic_animal = parse_speciesnet_taxonomy("1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal")
    assert generic_animal.taxon_rank == "coarse_category"
    assert generic_animal.scientific_name is None
    assert generic_animal.is_confirmed_species is False

    unknown = parse_speciesnet_taxonomy(
        "f2efdae9-efb8-48fb-8a91-eccf79ab4ffb;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result"
    )
    assert unknown.taxon_rank == "unknown"
    assert unknown.is_confirmed_species is False
    assert unknown.is_uncertain_or_unknown is True

    blank = parse_speciesnet_taxonomy("f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank")
    assert blank.taxon_rank == "blank"
    assert blank.is_confirmed_species is False


def test_speciesnet_status_and_missing_local_assets(tmp_path: Path) -> None:
    """Missing local SpeciesNet weights report 'missing_model' and raise ModelNotFoundError."""
    missing_dir = tmp_path / "missing_speciesnet"
    engine = SpeciesNetEngine(
        enabled=True,
        model_path=missing_dir,
        worker_python=SPECIESNET_PY,
        device="cpu",
    )
    status = engine.get_status()
    assert status.status == "missing_model"
    assert status.model_available is False

    service = WildlifeService(
        settings=Settings(speciesnet_model_path=missing_dir, sqlite_db_path=tmp_path / "w.db"),
        engine=engine,
    )
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    with pytest.raises(ModelNotFoundError):
        service.analyze_image_bytes(buf.tobytes(), filename="dummy.jpg")


def test_wildlife_api_routes_registered_and_validation(tmp_path: Path) -> None:
    """Wildlife endpoints register under /api and reject bad files or unpaired coordinates."""
    settings = Settings(
        api_prefix="/api",
        speciesnet_model_path=SPECIESNET_DIR,
        speciesnet_python_path=SPECIESNET_PY,
        sqlite_db_path=tmp_path / "w.db",
    )
    app = create_app(settings=settings)
    paths = app.openapi()["paths"]
    assert "/api/v1/wildlife/status" in paths
    assert "/api/v1/wildlife/analyze" in paths

    service = WildlifeService(settings=settings)
    st = wildlife_status(service=service)
    assert st.offline_only is True

    bad_upload = UploadFile(filename="notes.txt", file=io.BytesIO(b"not-an-image"))
    with pytest.raises(HTTPException) as bad_ext:
        asyncio.run(analyze_wildlife(file=bad_upload, service=service))
    assert bad_ext.value.status_code == 400

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    lat_only_upload = UploadFile(filename="blank.png", file=io.BytesIO(buf.tobytes()))
    with pytest.raises(HTTPException) as bad_coords:
        asyncio.run(analyze_wildlife(file=lat_only_upload, latitude=11.4, service=service))
    assert bad_coords.value.status_code == 400


def test_speciesnet_real_offline_inference_cpu_and_fusion(tmp_path: Path) -> None:
    """Verify real offline SpeciesNet inference on CPU, SpeciesClassifierAdapter, and fusion."""
    tiger_img = WILDLIFE_DIR / "bengal_tiger.jpg"
    tahr_img = WILDLIFE_DIR / "nilgiri_tahr.jpg"
    if not (
        (SPECIESNET_DIR / "info.json").is_file()
        and SPECIESNET_PY.is_file()
        and tiger_img.is_file()
        and tahr_img.is_file()
    ):
        pytest.skip("Local SpeciesNet assets, worker env, or wildlife samples missing")

    settings = Settings(
        speciesnet_enabled=True,
        speciesnet_model_path=SPECIESNET_DIR,
        speciesnet_python_path=SPECIESNET_PY,
        speciesnet_device="cpu",
        speciesnet_confidence_threshold=0.20,
        speciesnet_top_k=5,
        outputs_dir=tmp_path / "outputs",
        sqlite_db_path=tmp_path / "w.db",
    )
    service = WildlifeService(settings=settings)
    status = service.get_status()
    assert status.status == "ready"
    assert status.model_available is True
    assert status.runtime_available is True

    try:
        # 1. Real inference on Bengal tiger (COCO has no tiger class)
        tiger_res = service.analyze_image_file(
            tiger_img,
            country="IND",
            save_annotated=True,
            output_dir=tmp_path / "wildlife_out",
        )
        assert tiger_res.device == "cpu"
        assert tiger_res.inference_latency_ms > 0.0
        assert tiger_res.annotated_image_path is not None
        assert Path(tiger_res.annotated_image_path).is_file()
        assert tiger_res.total_detections >= 1
        assert any(d.species == "Panthera tigris" for d in tiger_res.detections)
        assert any(w.common_name == "tiger" for w in tiger_res.wildlife_detections)

        # 2. Real inference on Nilgiri tahr (non-COCO Western Ghats endemic -> Bovidae rollup)
        tahr_res = service.analyze_image_file(tahr_img, country="IND", save_annotated=False)
        assert tahr_res.total_detections >= 1
        assert any(w.taxon_rank in {"family", "species", "genus"} for w in tahr_res.wildlife_detections)
        # Never falsely promote family-level rollup to confirmed species.
        for det in tahr_res.detections:
            if det.metadata.get("taxon_rank") != "species":
                assert det.species is None

        # 3. Verify SpeciesClassifierAdapter compatibility on cropped tiger image
        crop_adapter = SpeciesNetCropClassifierAdapter(service.engine)
        bgr = cv2.imread(str(tiger_img))
        assert bgr is not None
        crop_pred = crop_adapter.classify(bgr, "animal", context={"country": "IND"})
        assert crop_pred is not None
        assert crop_pred.species == "Panthera tigris"

        # 4. Verify Fusion compatibility with broad YAMNet acoustic context
        fusion_engine = MultimodalFusionEngine(label_mapping_path=LABEL_MAPPING)
        broad_audio = DetectionEvent(
            modality=Modality.AUDIO,
            label="Wild animals",
            species=None,
            confidence=0.72,
            source="forest.wav",
            model_name="yamnet-tflite",
            metadata={"start_sec": 0.0, "end_sec": 0.96, "synthetic_fixture": True},
        )
        ctx = ObservationContext(
            sensor_zone="western-ghats-1",
            capture_timestamp=_T0,
            recording_start_timestamp=_T0,
        )
        fused = fusion_engine.fuse(
            FusionRequest(events=[*tiger_res.detections, broad_audio], context=ctx)
        )
        assert any(
            obs.evidence_relationship == "compatible" and obs.species == "Panthera tigris"
            for obs in fused.observations
        )
    finally:
        service.engine.close()
