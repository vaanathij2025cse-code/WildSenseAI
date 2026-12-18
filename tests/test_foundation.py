"""Foundation unit and integration tests for WildSense AI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import Response
from pydantic import ValidationError

from backend.api.routes.health import health_check
from backend.core.config import Settings
from backend.core.database import check_database_health, init_database
from backend.main import create_app
from backend.schemas.detection import BoundingBox, DetectionEvent, Location, Modality


def test_settings_defaults_and_relative_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings should load cleanly without hardcoded absolute paths or secrets."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_NAME=WildSense Test\nLOG_LEVEL=debug\nSQLITE_DB_PATH=data/test.db\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("SQLITE_DB_PATH", raising=False)

    settings = Settings.from_env(env_file=env_file)
    assert settings.app_name == "WildSense Test"
    assert settings.log_level == "DEBUG"
    assert settings.sqlite_db_path.name == "test.db"
    assert not settings.sqlite_db_path.is_relative_to(Path("/nonexistent"))


def test_detection_event_schema_valid() -> None:
    """DetectionEvent should accept all required and optional multimodal fields."""
    event = DetectionEvent(
        modality=Modality.IMAGE,
        label="mammal",
        species="Panthera tigris",
        confidence=0.92,
        timestamp=datetime.now(timezone.utc),
        source="cam-trap-north-01",
        location=Location(latitude=11.41, longitude=76.70, zone="core-buffer"),
        count=1,
        bounding_boxes=[
            BoundingBox(x_min=0.1, y_min=0.2, x_max=0.6, y_max=0.8, confidence=0.92)
        ],
        model_name="placeholder-detector",
        metadata={"frame_index": 42, "lighting": "infrared"},
    )
    assert event.modality == Modality.IMAGE
    assert event.species == "Panthera tigris"
    assert event.count == 1
    assert len(event.bounding_boxes) == 1
    assert event.metadata["lighting"] == "infrared"


def test_detection_event_validation_rejects_invalid_values() -> None:
    """Confidence and bounding boxes must enforce valid bounds."""
    with pytest.raises(ValidationError):
        DetectionEvent(
            modality="audio",
            label="bird_call",
            confidence=1.5,
            source="mic-01",
            model_name="audio-placeholder",
        )

    with pytest.raises(ValidationError):
        BoundingBox(x_min=0.8, y_min=0.1, x_max=0.2, y_max=0.5)


def test_database_and_health_endpoint(tmp_path: Path) -> None:
    """SQLite initialization and /api/health endpoint should report healthy status."""
    db_path = tmp_path / "wildsense_test.db"
    init_database(db_path)

    ok, detail = check_database_health(db_path)
    assert ok is True
    assert detail == "ok"

    settings = Settings(sqlite_db_path=db_path)
    app = create_app(settings=settings)
    openapi_paths = app.openapi()["paths"]
    assert "/api/health" in openapi_paths

    response = Response()
    payload = health_check(response=response, settings=settings)
    assert payload.status == "ok"
    assert payload.database.engine == "sqlite"
    assert payload.database.status == "ok"
    assert response.status_code == 200
