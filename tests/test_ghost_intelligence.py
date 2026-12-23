"""Tests for Ghost Population Phase 4B-4D: occupancy, loss, bias, uncertainty, MILP optimizer & API."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from backend.core.config import get_settings
from backend.engines.ghost_intelligence_engine import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_SCHEMA_HASH,
    check_artifact_staleness,
    compute_binary_metrics,
)
from backend.engines.ghost_optimizer import (
    optimize_field_verification,
    solve_exhaustive_search,
)
from backend.main import create_app


def _assert_no_nan_inf(obj):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_inf(v)


# Clean checkouts exclude organizer inputs, derived per-site CSVs and model weights.
# Keep assertions strict whenever the dataset or any local predictions are present.
requires_local_ghost = pytest.mark.skipif(
    not get_settings().ghost_population_zip_path.exists()
    and not get_settings().ghost_population_processed_dir.exists()
    and not (get_settings().ghost_eval_dir / "ghost_occupancy_predictions.csv").exists(),
    reason="Restore the official Ghost dataset and run the preparation and training scripts",
)


@requires_local_ghost
def test_real_predictions_grid_probabilities_and_isolation():
    settings = get_settings()
    eval_dir = settings.ghost_eval_dir
    preds_path = eval_dir / "ghost_occupancy_predictions.csv"
    blind_path = eval_dir / "ghost_blind_predictions.csv"
    assert preds_path.is_file()
    assert blind_path.is_file()

    with preds_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4800

    keys = set()
    cal_rows = 0
    blind_rows = 0
    for r in rows:
        k = (r["site_id"], r["species_id"], r["wave"])
        assert k not in keys, f"Duplicate prediction key {k}"
        keys.add(k)
        p = float(r["occupancy_probability"])
        assert 0.0 <= p <= 1.0
        assert "occupied" not in r
        if r["partition"] == "CAL":
            assert r["prediction_source"] == "cal_oof"
            cal_rows += 1
        elif r["partition"] == "BLIND":
            assert r["prediction_source"] == "full_cal_fit"
            blind_rows += 1
        else:
            pytest.fail(f"Unexpected partition: {r['partition']}")

    assert cal_rows == 2400
    assert blind_rows == 2400

    with blind_path.open("r", encoding="utf-8") as fh:
        blind_only = list(csv.DictReader(fh))
    assert len(blind_only) == 2400
    assert all(r["partition"] == "BLIND" for r in blind_only)
    from backend.engines.ghost_engine import ARTIFACT_REF_CAL
    import json
    labels = json.loads((settings.ghost_population_processed_dir / ARTIFACT_REF_CAL).read_bytes())

    def grid(records):
        return {(r["site_id"], r["species_id"], r["wave"]) for r in records}

    assert grid(labels) == grid(r for r in rows if r["partition"] == "CAL")
    assert grid(blind_only) == keys - grid(labels)
    assert not ({r["site_id"] for r in labels} & {r["site_id"] for r in blind_only})


def test_no_target_or_id_leakage_in_feature_schema():
    all_cols = set(ALL_NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    for forbidden in ("site_id", "survey_id", "occupied", "target", "label"):
        assert forbidden not in all_cols


@requires_local_ghost
def test_model_serialization_reload_and_staleness_check():
    settings = get_settings()
    model_path = settings.ghost_models_dir / "ghost_occupancy_model.joblib"
    assert model_path.is_file()
    bundle = joblib.load(model_path)
    assert bundle["feature_schema_hash"] == FEATURE_SCHEMA_HASH
    assert bundle["pipeline"] is not None
    assert bundle["model_name"] in {"logistic_regression", "random_forest", "hist_gradient_boosting"}

    staleness = check_artifact_staleness(settings.ghost_population_processed_dir, settings.ghost_models_dir)
    assert staleness["is_stale"] is False


def test_json_artifacts_have_no_nan_or_infinity():
    settings = get_settings()
    eval_dir = settings.ghost_eval_dir
    for fname in (
        "ghost_model_comparison.json",
        "ghost_sampling_bias.json",
        "ghost_verification_plan.json",
        "ghost_evaluation.json",
    ):
        data = json.loads((eval_dir / fname).read_text(encoding="utf-8"))
        _assert_no_nan_inf(data)


def test_single_class_metrics_safe():
    m = compute_binary_metrics([1, 1, 1], [0.8, 0.9, 0.7])
    assert m["single_class"] is True
    assert m["roc_auc"] is None
    assert m["pr_auc"] is None
    assert m["brier_score"] is not None


def test_milp_matches_exhaustive_search_and_handles_infeasible():
    # Small deterministic fixture with 3 regions, 3 sites each (9 total -> 512 subsets)
    cands = [
        {"site_id": "N1", "region": "NORTH", "audit_cost": 2.0, "priority_score": 0.90},
        {"site_id": "N2", "region": "NORTH", "audit_cost": 3.0, "priority_score": 0.85},
        {"site_id": "N3", "region": "NORTH", "audit_cost": 1.0, "priority_score": 0.40},
        {"site_id": "C1", "region": "CENTRAL", "audit_cost": 2.0, "priority_score": 0.70},
        {"site_id": "C2", "region": "CENTRAL", "audit_cost": 2.0, "priority_score": 0.65},
        {"site_id": "C3", "region": "CENTRAL", "audit_cost": 4.0, "priority_score": 0.95},
        {"site_id": "S1", "region": "SOUTH", "audit_cost": 1.0, "priority_score": 0.50},
        {"site_id": "S2", "region": "SOUTH", "audit_cost": 3.0, "priority_score": 0.88},
        {"site_id": "S3", "region": "SOUTH", "audit_cost": 2.0, "priority_score": 0.60},
    ]
    milp_res = optimize_field_verification(
        cands, budget=12.0, min_per_region=2, regions=["NORTH", "CENTRAL", "SOUTH"]
    )
    brute_res = solve_exhaustive_search(
        cands, budget=12.0, min_per_region=2, regions=["NORTH", "CENTRAL", "SOUTH"]
    )
    assert milp_res["status"] == "optimal"
    assert milp_res["validation"]["feasible"] is True
    assert milp_res["validation"]["no_duplicate_sites"] is True
    assert milp_res["validation"]["total_cost"] <= 12.0
    assert milp_res["validation"]["total_utility"] == pytest.approx(
        brute_res["validation"]["total_utility"], abs=1e-6
    )

    # Infeasible budget
    inf_res = optimize_field_verification(
        cands, budget=3.0, min_per_region=2, regions=["NORTH", "CENTRAL", "SOUTH"]
    )
    assert inf_res["status"] == "infeasible"
    assert inf_res["validation"]["feasible"] is False
    assert inf_res["selected_sites"] == []


def test_real_verification_plan_constraints():
    settings = get_settings()
    plan = json.loads((settings.ghost_eval_dir / "ghost_verification_plan.json").read_text(encoding="utf-8"))
    assert plan["status"] == "optimal"
    v = plan["validation"]
    assert v["feasible"] is True
    assert v["no_duplicate_sites"] is True
    assert v["budget_satisfied"] is True
    assert v["regions_satisfied"] is True
    assert v["total_cost"] <= 30.0
    assert all(cnt >= 2 for cnt in v["region_counts"].values())
    assert len(plan["selected_site_ids"]) == len(set(plan["selected_site_ids"]))


@requires_local_ghost
def test_phase_4b_4d_api_endpoints_and_exports():
    app = create_app(get_settings())
    with TestClient(app) as client:
        assert client.get("/api/v1/ghost/model-comparison").status_code == 200
        ev = client.get("/api/v1/ghost/evaluation")
        assert ev.status_code == 200
        assert ev.json()["prediction_counts"]["blind_predictions"] == 2400

        occ = client.get("/api/v1/ghost/occupancy?site_id=SITE-002&species_id=SP02")
        assert occ.status_code == 200
        assert occ.json()["count"] == 4

        preds = client.get("/api/v1/ghost/predictions?partition=BLIND&limit=10")
        assert preds.status_code == 200
        assert preds.json()["total"] == 2400

        assert client.get("/api/v1/ghost/trends").status_code == 200
        ll = client.get("/api/v1/ghost/local-loss?limit=10")
        assert ll.status_code == 200
        assert ll.json()["total"] == 1200

        unc = client.get("/api/v1/ghost/uncertainty?limit=10")
        assert unc.status_code == 200
        assert unc.json()["total"] == 4800

        prio = client.get("/api/v1/ghost/priority?limit=10")
        assert prio.status_code == 200
        assert prio.json()["total"] == 60

        vp = client.get("/api/v1/ghost/verification-plan?budget=30&scope=BLIND")
        assert vp.status_code == 200
        assert vp.json()["status"] == "optimal"

        # Dynamic budget experiment (infeasible)
        vp_inf = client.get("/api/v1/ghost/verification-plan?budget=2&scope=BLIND")
        assert vp_inf.status_code == 200
        assert vp_inf.json()["status"] == "infeasible"

        # Exports
        assert client.get("/api/v1/ghost/export?artifact=predictions&format=csv").status_code == 200
        assert client.get("/api/v1/ghost/export?artifact=model-comparison&format=json").status_code == 200
        assert client.get("/api/v1/ghost/export?artifact=nonexistent&format=json").status_code == 404


def test_ghost_report_compatibility(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend.services import ghost_service as service

    monkeypatch.setattr(service.GhostPopulationService, "eval_dir", property(lambda self: tmp_path))
    settings = SimpleNamespace(ghost_population_zip_path=tmp_path/"raw.zip", ghost_population_processed_dir=tmp_path, ghost_models_dir=tmp_path)
    api = service.GhostPopulationService(settings)
    status = {"is_stale": False, "trained_at": "run1"}
    monkeypatch.setattr(service, "check_artifact_staleness", lambda *_: status)
    (tmp_path / "ghost_evaluation.json").write_text(
        '{"generated_at":"run1","dataset_zip_sha256":"abc","selected_model":"logistic_regression"}')
    assert "nested_validation" not in api.get_evaluation()
    import json
    (tmp_path / "ghost_nested_validation.json").write_text(json.dumps({
        "dataset_zip_sha256": "abc", "family": "logistic_regression",
        "training_run": "run1", "feature_schema_hash": service.FEATURE_SCHEMA_HASH, "loss_f1": 0.5,
    }))
    assert api.get_evaluation()["nested_validation"]["loss_f1"] == 0.5
    status["trained_at"] = "run2"
    assert "nested_validation" not in api.get_evaluation()
    status["trained_at"] = "run1"
    status["is_stale"] = True
    assert "nested_validation" not in api.get_evaluation()
    path = tmp_path / "ghost_sampling_bias.json"
    path.write_text('{"regional_trend_classifications":[{"trend_classification":"low_effort_explains_absence"}]}')
    assert api.get_trends()["regional_trend_classifications"][0]["trend_classification"] == (
        "lower_effort_coincides_with_decline")
    assert "explains_absence" in path.read_text()
