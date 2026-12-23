"""API integration tests for BioNovel Discovery Engine FastAPI routes."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.main import create_app


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings.from_env().model_copy(
        update={
            "sqlite_db_path": tmp_path / "api_test.db",
            "analytics_models_dir": tmp_path / "analytics_models",
            "datasets_dir": tmp_path / "datasets",
            "outputs_dir": tmp_path / "outputs",
            **overrides,
        }
    )


def _wav_bytes(freq_hz: float = 440.0, duration_sec: float = 1.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.25 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_discovery_status_and_empty_reference_build(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/api/v1/discovery/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["engine_name"] == "BioNovel Discovery Engine"
        assert data["reference_status"] == "missing_reference"
        assert data["visual_embedding_status"] == "unavailable_no_extractor"
        assert data["calibration_status"]["status"] == "uncalibrated"
        assert data["calibration_status"]["scientific_performance_established"] is False

        build_resp = client.post("/api/v1/discovery/reference/build", json={})
        assert build_resp.status_code == 200
        assert build_resp.json()["status"] == "dataset_not_ready"


def test_discovery_analyze_json_and_invalid_coordinates(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Valid JSON analyze with missing reference -> abstains or warns honestly
        payload = {
            "source": "unit_bird.wav",
            "audio_predictions": [
                {
                    "modality": "audio",
                    "label": "Bird",
                    "species": None,
                    "confidence": 0.85,
                    "source": "unit_bird.wav",
                    "model_name": "yamnet-tflite",
                }
            ],
        }
        resp = client.post("/api/v1/discovery/analyze", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision_category"] == "ambiguous"
        assert body["reference_similarity"]["status"] == "missing_reference"
        assert body["calibration_status"]["status"] == "uncalibrated"
        assert "recommended_investigation" in body

        # Invalid coordinates -> 422 validation error
        bad_coords = {
            "source": "bad.wav",
            "context": {"latitude": 120.0, "longitude": 76.0},
        }
        bad_resp = client.post("/api/v1/discovery/analyze", json=bad_coords)
        assert bad_resp.status_code == 422


def test_discovery_missing_model_assets_graceful_fallback(tmp_path: Path) -> None:
    missing_cfg = _make_settings(
        tmp_path,
        yolo_model_path=tmp_path / "missing_yolo.pt",
        speciesnet_model_path=tmp_path / "missing_speciesnet",
        yamnet_model_path=tmp_path / "missing_yamnet.tflite",
        yamnet_class_map_path=tmp_path / "missing_map.csv",
        birdnet_model_path=tmp_path / "missing_birdnet.tflite",
        birdnet_labels_path=tmp_path / "missing_labels.txt",
    )
    app = create_app(missing_cfg)
    with TestClient(app) as client:
        wav = _wav_bytes()
        resp = client.post(
            "/api/v1/discovery/analyze",
            files={"audio": ("tone.wav", wav, "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["decision_category"] == "ambiguous"
        assert data["modality_availability"]["audio_present"] is True
        assert any("unavailable" in w.lower() for w in data["warnings"])

        # Corrupt audio upload must still return 400 InvalidMediaError
        corrupt = client.post(
            "/api/v1/discovery/analyze",
            files={"audio": ("corrupt.wav", b"not-a-wav", "audio/wav")},
        )
        assert corrupt.status_code == 400


def test_discovery_unexpected_service_exception_handled_cleanly(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app, raise_server_exceptions=False) as client:
        with patch(
            "backend.services.discovery_service.DiscoveryService.get_status",
            side_effect=RuntimeError("Simulated unexpected storage failure"),
        ):
            resp = client.get("/api/v1/discovery/status")
            assert resp.status_code == 500


def test_discovery_evaluate_requires_prepared_splits(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.post("/api/v1/discovery/evaluate", json={"split": "test", "save_report": False})
        assert resp.status_code == 400


def test_image_without_executable_pipeline_returns_503(tmp_path):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format="PNG")
    cfg = _make_settings(tmp_path, speciesnet_enabled=False, yolo_model_path=tmp_path / "missing.pt")
    with TestClient(create_app(cfg)) as client:
        response = client.post("/api/v1/discovery/analyze",
                               files={"image": ("test.png", buf.getvalue(), "image/png")})
        assert response.status_code == 503
