"""Release checks that can run without private inputs."""
import json

import pytest
from pydantic import ValidationError

from backend.engines import ghost_intelligence_engine as ghost
from backend.engines.ghost_optimizer import optimize_field_verification
from backend.schemas.fusion import ObservationContext


@pytest.mark.parametrize("cost", [None, -1, 0, float("nan"), float("inf"), True])
def test_invalid_cost(cost):
    with pytest.raises(ValueError, match="audit cost"):
        optimize_field_verification([{"audit_cost": cost, "region": "NORTH"}])


def test_infeasible_budget():
    candidates = [dict(site_id=str(i), region="NORTH", audit_cost=2) for i in range(2)]
    plan = optimize_field_verification(candidates, budget=3)
    assert plan["status"] == "infeasible" and not plan["selected_sites"]


@pytest.mark.parametrize("lat,lon", [(91, 10), (0, -181), (-91, 20), (1, 181)])
def test_gps_bounds(lat, lon):
    with pytest.raises(ValidationError):
        ObservationContext(latitude=lat, longitude=lon)


@pytest.mark.parametrize("bad", ["duplicate", "blind", "missing", "overlap"])
def test_exact_cal_partition(bad):
    sites = {"A": {"split": "CAL"}, "B": {"split": "BLIND"}}
    records = [dict(site_id=s, key=(s, "SP", "W0"), split=v["split"]) for s, v in sites.items()]
    labels = [dict(site_id="A", species_id="SP", wave="W0", occupied=1)]
    ghost.validate_partition(records, labels, sites)
    if bad == "duplicate":
        labels.append(dict(labels[0], occupied=0))
    elif bad == "blind":
        labels.append(dict(labels[0], site_id="B"))
    elif bad == "missing":
        labels.clear()
    else:
        records[1]["split"] = "CAL"
    with pytest.raises(ValueError):
        ghost.validate_partition(records, labels, sites)


def test_archive_changed_without_manifest_update(tmp_path):
    archive = tmp_path / "input.zip"
    archive.write_bytes(b"old")
    digest = ghost.sha256_file(archive)
    (tmp_path / ghost.ARTIFACT_MANIFEST).write_text(json.dumps(dict(zip_sha256=digest)))
    (tmp_path / "model_metadata.json").write_text(json.dumps(dict(
        dataset_zip_sha256=digest, feature_schema_hash=ghost.FEATURE_SCHEMA_HASH)))
    assert not ghost.check_artifact_staleness(tmp_path, tmp_path, archive)["is_stale"]
    archive.write_bytes(b"new")
    assert ghost.check_artifact_staleness(tmp_path, tmp_path, archive)["is_stale"]
