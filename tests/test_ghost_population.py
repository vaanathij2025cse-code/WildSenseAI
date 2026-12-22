"""Unit and API tests for Ghost Population Phase 4A."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.engines.ghost_engine import (
    GhostIngestionError,
    build_feature_grid,
    clean_ghost_dataset,
    evaluate_naive_baseline,
    run_ghost_pipeline,
    safe_read_zip_csvs,
)
from backend.main import create_app


def _make_csv(headers: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue()


def _make_synthetic_zip(path: Path, extra_files: dict[str, str] | None = None, conflict: bool = False) -> Path:
    sites_csv = _make_csv(
        ["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost"],
        [
            ["SITE-001", "NORTH", "900", "0.7", "0.2", "2"],
            ["SITE-002", "SOUTH", "1100", "0.5", "0.6", "3"],
        ],
    )
    species_csv = _make_csv(
        ["species_id", "guild", "audio_suitability", "camera_suitability", "conservation_weight"],
        [["SP01", "canopy_bird", "0.8", "0.4", "2"]],
    )
    habitat_csv = _make_csv(
        ["site_id", "wave", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"],
        [
            ["SITE-001", "W0", "0.7", "NA", "0.2", "0.8"],
            [" site-001 ", "w0", "0.7", "NA", "0.2", "0.8"],  # equivalent duplicate
            ["SITE-001", "W3", "1.4", "0.3", "-0.1", "0.5"],  # out-of-range values
            ["SITE-002", "W0", "0.5", "0.4", "0.3", "0.6"],
            ["SITE-002", "W3", "0.4", "0.5", "0.4", "0.5"],
        ],
    )
    surveys_csv = _make_csv(
        [
            "survey_id", "site_id", "wave", "replicate", "modality",
            "scheduled_minutes", "active_minutes", "noise_index",
            "obstruction_index", "rain_index", "firmware", "time_of_day",
        ],
        [
            ["S1", "SITE-001", "W0", "1", " audio ", "60", "50", "0.2", "0.1", "0.3", " f1 ", " dawn "],
            [" s1 ", "site-001", "w0", "1", "audio", "60", "50", "0.2", "0.1", "0.3", "F1", "dawn"],  # equiv dup
            ["S2", "SITE-001", "W3", "1", "camera", "240", "0", "0.5", "0.2", "0.1", "F1", "night"],  # zero effort
            ["S3", "SITE-002", "W0", "1", "audio", "60", "80", "0.3", "0.2", "0.1", "F2", "day"],  # active > sched
            ["S4", "SITE-002", "W3", "1", "camera", "240", "200", "0.1", "1.2", "0.1", "F2", "day"],  # out of range
        ],
    )
    det_rows = [
        ["S1", "SP01", "true", "52.5%", "3"],
        [" s1 ", "sp01", "true", "52.5%", "3"],  # equiv dup
        ["S2", "SP01", "", "1.14", "-1"],  # missing det, out-of-range score, negative event
        ["S3", "SP01", "false", "0.1", "0"],
        # S4 deliberately omitted to test missing detector output
    ]
    if conflict:
        det_rows.append(["S1", "SP01", "0", "0.10", "0"])  # conflicting duplicate

    det_csv = _make_csv(
        ["survey_id", "species_id", "reported_detection", "model_score", "event_count"],
        det_rows,
    )
    ref_csv = _make_csv(
        ["site_id", "species_id", "wave", "occupied"],
        [
            ["SITE-001", "SP01", "W0", "1"],
            ["SITE-001", "SP01", "W3", "0"],
        ],
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("sites.csv", sites_csv)
        zf.writestr("species.csv", species_csv)
        zf.writestr("habitat_by_wave.csv", habitat_csv)
        zf.writestr("surveys.csv", surveys_csv)
        zf.writestr("detector_outputs.csv", det_csv)
        zf.writestr("reference_occupancy.csv", ref_csv)
        if extra_files:
            for k, v in extra_files.items():
                zf.writestr(k, v)
    return path


def test_zip_ingestion_rejects_missing_corrupt_traversal_and_unexpected(tmp_path: Path):
    with pytest.raises(GhostIngestionError):
        safe_read_zip_csvs(tmp_path / "does_not_exist.zip")

    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not a zip")
    with pytest.raises(GhostIngestionError):
        safe_read_zip_csvs(bad_zip)

    trav_zip = _make_synthetic_zip(tmp_path / "trav.zip", extra_files={"../evil.csv": "a,b\n1,2\n"})
    with pytest.raises(GhostIngestionError):
        safe_read_zip_csvs(trav_zip)

    extra_zip = _make_synthetic_zip(tmp_path / "extra.zip", extra_files={"unexpected.txt": "hi"})
    with pytest.raises(GhostIngestionError):
        safe_read_zip_csvs(extra_zip)

    # Size limit guard
    small_zip = _make_synthetic_zip(tmp_path / "small.zip")
    with pytest.raises(GhostIngestionError):
        safe_read_zip_csvs(small_zip, max_uncompressed_bytes=10)


def test_cleaning_rules_normalization_missing_values_and_quarantine(tmp_path: Path):
    zpath = _make_synthetic_zip(tmp_path / "clean.zip", conflict=False)
    _, _, raw = safe_read_zip_csvs(zpath)
    cleaned = clean_ghost_dataset(raw)

    assert len(cleaned["habitat"]) == 4  # 1 equiv dup collapsed
    assert len(cleaned["surveys"]) == 4  # 1 equiv dup collapsed
    assert len(cleaned["detector_outputs"]) == 3  # 1 equiv dup collapsed

    det_map = {(d["survey_id"], d["species_id"]): d for d in cleaned["detector_outputs"]}
    s1 = det_map[("S1", "SP01")]
    assert s1["reported_detection"] == 1
    assert s1["model_score"] == pytest.approx(0.525)
    assert s1["event_count"] == 3

    s2 = det_map[("S2", "SP01")]
    # Missing detection never coerced to 0; out-of-range score and negative event nulled
    assert s2["reported_detection"] is None
    assert s2["model_score"] is None
    assert s2["event_count"] is None

    srv_map = {s["survey_id"]: s for s in cleaned["surveys"]}
    assert srv_map["S2"]["effort_status"] == "failed_zero_effort"
    assert srv_map["S3"]["effort_status"] == "invalid_active_gt_scheduled"
    assert srv_map["S4"]["obstruction_index"] is None

    # CAL/BLIND strictly isolated
    assert cleaned["cal_site_ids"] == ["SITE-001"]
    assert cleaned["blind_site_ids"] == ["SITE-002"]
    assert cleaned["cal_blind_mutually_exclusive"] is True

    # Conflicting duplicates quarantined
    conflict_zip = _make_synthetic_zip(tmp_path / "conflict.zip", conflict=True)
    _, _, raw_c = safe_read_zip_csvs(conflict_zip)
    cleaned_c = clean_ghost_dataset(raw_c)
    assert len(cleaned_c["quarantine"]["detector_outputs.csv"]) == 3
    assert ("S1", "SP01") not in {(d["survey_id"], d["species_id"]) for d in cleaned_c["detector_outputs"]}


def test_feature_grid_no_leakage_and_baseline_excludes_zero_effort(tmp_path: Path):
    zpath = _make_synthetic_zip(tmp_path / "feat.zip")
    _, _, raw = safe_read_zip_csvs(zpath)
    cleaned = clean_ghost_dataset(raw)
    features = build_feature_grid(cleaned)

    assert len(features) == 4  # 2 sites * 1 species * 2 waves
    for f in features:
        assert "occupied" not in f

    fmap = {(f["site_id"], f["species_id"], f["wave"]): f for f in features}
    assert fmap[("SITE-001", "SP01", "W0")]["valid_detection_count"] == 1
    assert fmap[("SITE-001", "SP01", "W3")]["failed_surveys"] == 1
    assert fmap[("SITE-001", "SP01", "W3")]["valid_detection_count"] == 0
    assert fmap[("SITE-002", "SP01", "W3")]["missing_observation_count"] == 1

    baseline = evaluate_naive_baseline(cleaned, features)
    # SITE-001 W3 has zero valid visits so must be excluded from evaluation
    assert baseline["overall"]["evaluated_pairs"] == 1
    assert baseline["overall"]["excluded_no_valid_visit"] == 1
    assert baseline["overall"]["tp"] == 1


def test_pipeline_repeatable_and_api_endpoints(tmp_path: Path):
    zpath = _make_synthetic_zip(tmp_path / "api.zip")
    proc_dir = tmp_path / "processed"
    dq_path = tmp_path / "ghost_data_quality.json"
    bl_path = tmp_path / "ghost_naive_baseline.json"

    r1 = run_ghost_pipeline(
        zip_path=zpath,
        processed_dir=proc_dir,
        data_quality_output_path=dq_path,
        baseline_output_path=bl_path,
    )
    r2 = run_ghost_pipeline(
        zip_path=zpath,
        processed_dir=proc_dir,
        data_quality_output_path=dq_path,
        baseline_output_path=bl_path,
    )
    assert r1["manifest"]["counts"] == r2["manifest"]["counts"]
    assert r1["baseline"]["overall"] == r2["baseline"]["overall"]

    settings = Settings(
        sqlite_db_path=tmp_path / "test.db",
        ghost_population_zip_path=zpath,
        ghost_population_processed_dir=proc_dir,
        ghost_population_data_quality_path=dq_path,
        ghost_population_baseline_path=bl_path,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/v1/ghost/status").json()["status"] == "ready"
        ov = client.get("/api/v1/ghost/overview")
        assert ov.status_code == 200
        assert ov.json()["total_sites"] == 2
        assert ov.json()["cal_sites"] == 1
        assert ov.json()["blind_sites"] == 1

        assert client.get("/api/v1/ghost/data-quality").status_code == 200
        assert client.get("/api/v1/ghost/baseline").status_code == 200

        sites = client.get("/api/v1/ghost/sites?split=CAL&limit=10&offset=0")
        assert sites.status_code == 200
        assert sites.json()["total"] == 1

        assert client.get("/api/v1/ghost/species").json()["total"] == 1
        assert client.get("/api/v1/ghost/surveys?wave=W0").json()["total"] == 2
        feats = client.get("/api/v1/ghost/features?split=BLIND")
        assert feats.status_code == 200
        assert feats.json()["total"] == 2
        assert "occupied" not in json.dumps(feats.json())

        assert client.get("/api/v1/ghost/reports/data-quality").status_code == 200
        assert client.get("/api/v1/ghost/reports/baseline").status_code == 200
        assert client.get("/api/v1/ghost/reports/reference_occupancy_cal").status_code == 404
        assert client.get("/api/v1/ghost/sites?split=INVALID").status_code == 422


def test_api_returns_404_when_artifacts_missing(tmp_path: Path):
    settings = Settings(
        sqlite_db_path=tmp_path / "empty.db",
        ghost_population_zip_path=tmp_path / "missing.zip",
        ghost_population_processed_dir=tmp_path / "no_proc",
        ghost_population_data_quality_path=tmp_path / "no_dq.json",
        ghost_population_baseline_path=tmp_path / "no_bl.json",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/v1/ghost/status").json()["status"] == "missing"
        assert client.get("/api/v1/ghost/overview").status_code == 404
        assert client.get("/api/v1/ghost/baseline").status_code == 404
