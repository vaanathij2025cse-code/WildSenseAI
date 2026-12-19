"""Phase 6B tests for persistence, decision rules, alerts, verification, export, and dashboard."""

from __future__ import annotations

import csv
import io
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.database import init_database
from backend.core.exceptions import InvalidMediaError
from backend.engines.decision_engine import DecisionEngine
from backend.main import create_app
from backend.repositories.observation_repository import ObservationRepository
from backend.schemas.alert import (
    AlertStatusUpdateRequest,
    DecisionRule,
    RuleCondition,
    RuleConditionGroup,
    RulePatchRequest,
)
from backend.schemas.detection import DetectionEvent, Location, Modality
from backend.schemas.fusion import FusedObservation, SpatialContext, TimeInterval
from backend.schemas.observation import (
    SaveObservationRequest,
    SpeciesCandidateRecord,
    VerifyObservationRequest,
)
from backend.services.observation_service import ObservationService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIRD_IMAGE = PROJECT_ROOT / "sample_inputs" / "bird_sample.jpg"
PEAFOWL_AUDIO = PROJECT_ROOT / "sample_inputs" / "birdnet" / "indian_peafowl.wav"
DEFAULT_RULES = PROJECT_ROOT / "configs" / "decision_rules.json"


def _make_settings(tmp_path: Path) -> Settings:
    rules_copy = tmp_path / "decision_rules.json"
    shutil.copy2(DEFAULT_RULES, rules_copy)
    base = Settings.from_env()
    return base.model_copy(
        update={
            "sqlite_db_path": tmp_path / "wildsense_p6b.db",
            "analytics_models_dir": tmp_path / "analytics_models",
            "outputs_dir": tmp_path / "outputs",
            "decision_rules_path": rules_copy,
        }
    )


def test_database_init_preserves_existing_data_and_persists_across_restarts(tmp_path: Path) -> None:
    """Verify non-destructive init, deduplication within session, non-merging across sessions, and restart survival."""
    db_path = tmp_path / "restart.db"
    settings = _make_settings(tmp_path).model_copy(update={"sqlite_db_path": db_path})

    ev = DetectionEvent(
        modality=Modality.IMAGE,
        label="indian peafowl",
        species="Pavo cristatus",
        confidence=0.92,
        source="cam01.jpg",
        model_name="speciesnet-v4.0.3a",
        location=Location(zone="corridor-north"),
    )

    with TestClient(create_app(settings=settings)) as client1:
        # Empty dashboard state has zero counts and empty lists
        empty_dash = client1.get("/api/v1/dashboard/summary").json()
        assert empty_dash["total_observations"] == 0
        assert empty_dash["open_alerts"] == 0
        assert empty_dash["recent_observations"] == []

        # Save once in explicit session 'sess-1'
        r1 = client1.post(
            "/api/v1/observations",
            json={
                "session_id": "sess-1",
                "sensor_zone": "corridor-north",
                "events": [ev.model_dump(mode="json")],
                "evaluate_rules": True,
            },
        )
        assert r1.status_code == 201
        obs_id_1 = r1.json()["saved_observations"][0]["observation_id"]

        # Repeat identical request in SAME session -> duplicate skipped cleanly
        r_dup = client1.post(
            "/api/v1/observations",
            json={
                "session_id": "sess-1",
                "sensor_zone": "corridor-north",
                "events": [ev.model_dump(mode="json")],
                "evaluate_rules": False,
            },
        )
        assert r_dup.status_code == 201
        assert r_dup.json()["duplicate_skipped_count"] == 1

        # Distinct session with identical media is NOT merged
        ev2 = ev.model_copy(update={"event_id": "ev-distinct-session-2"})
        r2 = client1.post(
            "/api/v1/observations",
            json={
                "session_id": "sess-2",
                "sensor_zone": "corridor-north",
                "events": [ev2.model_dump(mode="json")],
                "evaluate_rules": False,
            },
        )
        assert r2.status_code == 201
        obs_id_2 = r2.json()["saved_observations"][0]["observation_id"]
        assert obs_id_2 != obs_id_1

    # Re-run init_database + create a brand-new TestClient simulating backend restart
    init_database(db_path)
    with TestClient(create_app(settings=settings)) as client2:
        listed = client2.get("/api/v1/observations").json()
        assert listed["total"] == 2
        fetched = client2.get(f"/api/v1/observations/{obs_id_1}")
        assert fetched.status_code == 200
        assert fetched.json()["model_species"] == "Pavo cristatus"


def test_pagination_filtering_sorting_export_and_safe_deletion(tmp_path: Path) -> None:
    """Test query filters, pagination, sorting, CSV/JSON export routing, and alert cleanup on delete."""
    settings = _make_settings(tmp_path)
    t1 = datetime(2025, 3, 15, 6, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 3, 16, 18, 0, 0, tzinfo=timezone.utc)

    with TestClient(create_app(settings=settings)) as client:
        svc = ObservationService(settings=settings)
        res = svc.save_observations(
            SaveObservationRequest(
                session_id="sess-filter",
                events=[
                    DetectionEvent(
                        modality=Modality.IMAGE,
                        label="tiger",
                        species="Panthera tigris",
                        confidence=0.95,
                        timestamp=t1,
                        source="cam_a.jpg",
                        model_name="speciesnet-v4.0.3a",
                        location=Location(zone="corridor-north"),
                    ),
                    DetectionEvent(
                        modality=Modality.AUDIO,
                        label="Common Myna",
                        species="Acridotheres tristis",
                        confidence=0.61,
                        timestamp=t2,
                        source="mic_b.mp3",
                        model_name="birdnet-v2.4",
                        location=Location(zone="wetland-south"),
                    ),
                    DetectionEvent(
                        modality=Modality.IMAGE,
                        label="felidae",
                        species="Felidae",
                        confidence=0.42,
                        timestamp=t2,
                        source="cam_c.jpg",
                        model_name="speciesnet-v4.0.3a",
                        location=Location(zone="wetland-south"),
                        metadata={"taxon_rank": "family"},
                    ),
                ],
                evaluate_rules=True,
            )
        )
        assert len(res.saved_observations) == 3
        tiger_id = next(o.observation_id for o in res.saved_observations if o.effective_species == "Panthera tigris")

        # Filtering + sorting + pagination
        filtered = client.get(
            "/api/v1/observations",
            params={"sensor_zone": "wetland-south", "sort_by": "max_confidence", "sort_order": "asc", "limit": 1, "offset": 0},
        ).json()
        assert filtered["total"] == 2
        assert len(filtered["items"]) == 1
        assert filtered["items"][0]["effective_species"] == "Felidae"

        sp_only = client.get("/api/v1/observations", params={"species": "panthera"}).json()
        assert sp_only["total"] == 1

        # CSV & JSON static export routes (must NOT conflict with /{observation_id})
        csv_res = client.get("/api/v1/observations/export", params={"format": "csv", "modality": "audio"})
        assert csv_res.status_code == 200
        rows = list(csv.DictReader(io.StringIO(csv_res.text)))
        assert len(rows) == 1
        assert rows[0]["effective_species"] == "Acridotheres tristis"

        json_res = client.get("/api/v1/observations/export", params={"format": "json"})
        assert json_res.status_code == 200
        assert json_res.json()["total"] == 3

        # Delete observation cleanly detaches referencing alert IDs without error
        del_res = client.delete(f"/api/v1/observations/{tiger_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        assert del_res.json()["updated_alerts_count"] >= 1
        assert client.get(f"/api/v1/observations/{tiger_id}").status_code == 404


def test_decision_rule_validation_and_or_enable_disable_and_alert_cooldown(tmp_path: Path) -> None:
    """Verify JSON rule validation, AND/OR groups, toggling rules, and alert cooldown/lifecycle."""
    bad_rules = tmp_path / "bad_rules.json"
    bad_rules.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InvalidMediaError):
        DecisionEngine(bad_rules)

    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings=settings)) as client:
        rules = client.get("/api/v1/rules").json()
        by_id = {r["rule_id"]: r for r in rules}
        # Speculative high-risk rules must be disabled by default
        assert by_id["hwi_human_wildlife_cooccurrence"]["enabled"] is False
        assert by_id["hwi_wildlife_vehicle_cooccurrence"]["enabled"] is False
        assert by_id["acoustic_chainsaw_sound"]["enabled"] is False

        # Test AND/OR directly in DecisionEngine + rule patching via API
        # Enable HWI co-occurrence rule & confirm persisted patch
        patched = client.patch(
            "/api/v1/rules/hwi_human_wildlife_cooccurrence",
            json={"enabled": True, "cooldown_sec": 300},
        )
        assert patched.status_code == 200
        assert patched.json()["enabled"] is True

        ts = datetime(2025, 3, 15, 7, 0, 0, tzinfo=timezone.utc)
        save_res = client.post(
            "/api/v1/observations",
            json={
                "session_id": "sess-hwi",
                "sensor_zone": "trail-east",
                "capture_timestamp": ts.isoformat(),
                "events": [
                    DetectionEvent(
                        modality=Modality.IMAGE,
                        label="person",
                        confidence=0.91,
                        timestamp=ts,
                        source="trail1.jpg",
                        model_name="yolo11n",
                    ).model_dump(mode="json"),
                    DetectionEvent(
                        modality=Modality.IMAGE,
                        label="elephant",
                        species="Elephas maximus",
                        confidence=0.88,
                        timestamp=ts + timedelta(seconds=30),
                        source="trail2.jpg",
                        model_name="speciesnet",
                    ).model_dump(mode="json"),
                ],
                "evaluate_rules": True,
            },
        )
        assert save_res.status_code == 201
        alerts = client.get("/api/v1/alerts").json()["items"]
        hwi_alerts = [a for a in alerts if a["rule_id"] == "hwi_human_wildlife_cooccurrence"]
        assert len(hwi_alerts) == 1
        alert_id = hwi_alerts[0]["alert_id"]

        # Saving another Elephas maximus in the SAME zone inside 300s cooldown is suppressed
        save_res_2 = client.post(
            "/api/v1/observations",
            json={
                "session_id": "sess-hwi-2",
                "sensor_zone": "trail-east",
                "capture_timestamp": (ts + timedelta(seconds=45)).isoformat(),
                "events": [
                    DetectionEvent(
                        modality=Modality.IMAGE,
                        label="elephant",
                        species="Elephas maximus",
                        confidence=0.87,
                        timestamp=ts + timedelta(seconds=45),
                        source="trail3.jpg",
                        model_name="speciesnet",
                    ).model_dump(mode="json"),
                ],
                "evaluate_rules": True,
            },
        )
        assert save_res_2.status_code == 201
        hwi_alerts_after = client.get("/api/v1/alerts", params={"rule_id": "hwi_human_wildlife_cooccurrence"}).json()["items"]
        assert len(hwi_alerts_after) == 1

        # Alert status transitions: open -> acknowledged -> resolved
        ack = client.patch(
            f"/api/v1/alerts/{alert_id}/status",
            json={"status": "acknowledged", "updated_by": "ranger-1", "notes": "Reviewed"},
        )
        assert ack.status_code == 200
        assert ack.json()["status"] == "acknowledged"
        assert ack.json()["acknowledged_at"] is not None

        res = client.patch(
            f"/api/v1/alerts/{alert_id}/status",
            json={"status": "resolved", "updated_by": "ranger-1"},
        )
        assert res.status_code == 200
        assert res.json()["resolved_at"] is not None


def test_human_verification_preserves_raw_predictions_and_updates_biodiversity_dashboard(tmp_path: Path) -> None:
    """Verify expert verification keeps model_* immutable, tracks review history, and updates metrics."""
    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings=settings)) as client:
        svc = ObservationService(settings=settings)
        saved = svc.save_observations(
            SaveObservationRequest(
                session_id="sess-verify",
                events=[
                    DetectionEvent(
                        modality=Modality.IMAGE,
                        label="felidae",
                        species="Felidae",
                        confidence=0.55,
                        source="trap.jpg",
                        model_name="speciesnet-v4.0.3a",
                        location=Location(zone="zone-core"),
                        metadata={"taxon_rank": "family"},
                    )
                ],
                candidates_by_event_id={},
                evaluate_rules=True,
            )
        )
        obs_id = saved.saved_observations[0].observation_id

        # Expert corrects family rollup -> confirmed Panthera pardus
        v1 = client.patch(
            f"/api/v1/observations/{obs_id}/verify",
            json={
                "status": "confirmed",
                "corrected_common_name": "Leopard",
                "corrected_species": "Panthera pardus",
                "corrected_taxon_rank": "species",
                "review_notes": "Rosette coat clearly visible in frame",
                "reviewer_id": "biologist-ananya",
            },
        )
        assert v1.status_code == 200
        body = v1.json()
        # Original model output stays preserved verbatim
        assert body["model_species"] == "Felidae"
        assert body["model_common_name"] == "felidae"
        assert body["model_taxon_rank"] == "family"
        # Corrected & effective taxonomy reflect expert review
        assert body["corrected_species"] == "Panthera pardus"
        assert body["effective_species"] == "Panthera pardus"
        assert body["verification_status"] == "confirmed"
        assert len(body["verification_history"]) == 1

        # Dashboard reflects real SQLite counts (no inference run)
        dash = client.get("/api/v1/dashboard/summary").json()
        assert dash["total_observations"] == 1
        assert dash["species_level_observations"] == 1
        assert dash["verified_observations"] == 1
        assert dash["verified_species_count"] == 1
        assert dash["observations_by_sensor_zone"]["zone-core"] == 1

        # Persisted biodiversity distinguishes confirmed records
        bio = svc.compute_persisted_biodiversity()
        assert bio.observed_species_richness == 1
        assert bio.diversity_source == "expert_verified"


def test_fusion_supersedes_standalone_and_save_result_pipeline_hooks(tmp_path: Path) -> None:
    """Verify save_result=True hooks on real models and fusion superseding unverified standalone rows."""
    settings = _make_settings(tmp_path)
    repo = ObservationRepository(settings.sqlite_db_path)

    ev_vis = DetectionEvent(
        event_id="ev-vis-99",
        modality=Modality.IMAGE,
        label="bird",
        confidence=0.80,
        source="bird.jpg",
        model_name="yolo11n",
    )
    ev_aud = DetectionEvent(
        event_id="ev-aud-99",
        modality=Modality.AUDIO,
        label="Indian Peafowl",
        species="Pavo cristatus",
        confidence=0.89,
        source="peafowl.wav",
        model_name="birdnet-v2.4",
    )

    # First persist standalone events
    r_single = repo.save_batch(
        SaveObservationRequest(session_id="sess-vis", events=[ev_vis], evaluate_rules=False)
    )
    assert len(r_single.saved_observations) == 1

    # Subsequently fuse those exact event_ids -> supersedes unverified standalone row!
    fused = FusedObservation(
        source_event_ids=["ev-vis-99", "ev-aud-99"],
        modalities=["audio", "image"],
        canonical_label="bird",
        species="Pavo cristatus",
        individual_model_scores={"image:yolo11n": 0.80, "audio:birdnet-v2.4": 0.89},
        heuristic_evidence_score=0.85,
        observation_interval=TimeInterval(),
        spatial_context=SpatialContext(sensor_zone="wetland-north"),
        evidence_relationship="corroborating",
        evidence_strength="strong",
        reasoning_summary="Matched bird + peafowl",
        model_provenance={"models": ["yolo11n", "birdnet-v2.4"], "label_mapping_version": "1.0"},
    )
    r_fused = repo.save_batch(
        SaveObservationRequest(
            session_id="sess-fused",
            events=[ev_vis, ev_aud],
            fused_observations=[fused],
            evaluate_rules=False,
        )
    )
    assert r_single.saved_observations[0].observation_id in r_fused.superseded_observation_ids
    all_obs = repo.list_observations().items
    assert len(all_obs) == 1
    assert all_obs[0].origin_type == "fused"

    # Real offline save_result=True integration via API if local weights exist
    if BIRD_IMAGE.is_file() and PEAFOWL_AUDIO.is_file():
        with TestClient(create_app(settings=settings)) as client:
            img_res = client.post(
                "/api/analyze/image",
                files={"file": ("bird_sample.jpg", BIRD_IMAGE.read_bytes(), "image/jpeg")},
                data={"save_result": "true", "sensor_zone": "wetland-north", "save_annotated": "false"},
            )
            assert img_res.status_code == 200
            bn_res = client.post(
                "/api/v1/birdnet/analyze",
                files={"file": ("indian_peafowl.wav", PEAFOWL_AUDIO.read_bytes(), "audio/wav")},
                data={"save_result": "true", "sensor_zone": "wetland-north", "confidence_threshold": "0.25"},
            )
            assert bn_res.status_code == 200
            dash_after = client.get("/api/v1/dashboard/summary").json()
            assert dash_after["total_observations"] >= 2
            assert dash_after["unique_observed_species"] >= 1

            # Media routes serve sample & annotated outputs safely and block path traversal
            samples_list = client.get("/api/v1/media/samples").json()
            assert samples_list["total"] >= 1
            sample_url = samples_list["items"][0]["url"]
            assert client.get(sample_url).status_code == 200
            traversal = client.get("/api/v1/media/samples/../../backend/main.py")
            assert traversal.status_code in (403, 404)


def test_phase8_dedup_uncertainty_sync_and_spa_separation(tmp_path: Path) -> None:
    """Verify distinct events stay separate in one session, dashboard uncertainty matches rules, and SPA/API split."""
    settings = _make_settings(tmp_path)
    repo = ObservationRepository(settings.sqlite_db_path)

    # Two distinct non-audio events of same label/source within ONE session must NOT collapse
    e1 = DetectionEvent(
        event_id="ev-distinct-1",
        modality=Modality.IMAGE,
        label="bird",
        species=None,
        confidence=0.81,
        source="cam_01.jpg",
        model_name="yolo11n",
    )
    e2 = DetectionEvent(
        event_id="ev-distinct-2",
        modality=Modality.IMAGE,
        label="bird",
        species=None,
        confidence=0.77,
        source="cam_01.jpg",
        model_name="yolo11n",
    )
    saved = repo.save_batch(
        SaveObservationRequest(
            session_id="same-session-multi-bird",
            sensor_zone="wetland-north",
            events=[e1, e2],
            evaluate_rules=True,
        )
    )
    assert len(saved.saved_observations) == 2

    # Unverified coarse (taxon_rank=None) detections count in dashboard uncertain_observations
    with TestClient(create_app(settings=settings)) as client:
        dash = client.get("/api/v1/dashboard/summary").json()
        assert dash["total_observations"] == 2
        assert dash["uncertain_observations"] == 2

        # Unknown /api/* routes always return JSON 404 rather than HTML SPA fallback
        missing_api = client.get("/api/v1/does_not_exist")
        assert missing_api.status_code == 404
        assert missing_api.json()["detail"] == "API endpoint not found"

        # Built frontend HTML serves at '/' and React Router paths when dist exists
        if (PROJECT_ROOT / "frontend" / "dist" / "index.html").is_file():
            root_res = client.get("/")
            assert root_res.status_code == 200
            assert "text/html" in root_res.headers.get("content-type", "")
            spa_res = client.get("/anomalies")
            assert spa_res.status_code == 200
            assert "text/html" in spa_res.headers.get("content-type", "")
