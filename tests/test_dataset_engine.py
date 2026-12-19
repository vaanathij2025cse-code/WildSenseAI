"""Ephemeral decoder fixtures and label strings only. No field observations."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from backend.core.config import Settings
from backend.core.database import init_database
from backend.engines.dataset_engine import DatasetError, prepare_splits, read_manifest, validate_rows
from backend.main import create_app
from backend.schemas.dataset import ImportRequest, SplitRequest
from backend.services.dataset_service import CatalogConflict, DatasetService


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root = tmp_path / "datasets"
    root.mkdir()
    (root / ".gitkeep").touch()
    return Settings(datasets_dir=root, sqlite_db_path=tmp_path / "test.db", api_prefix="/custom")


def annotation(i: int, **changes) -> dict:
    return {
        "modality": "tabular", "source_dataset": "unit-test", "source_record_id": str(i),
        "source_url": "https://example.invalid/fixture", "license": "test-only",
        "recording_group": f"session-{i}", "temperature": i, **changes,
    }


def write(settings, rows):
    (settings.datasets_dir / "input.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8",
    )
    return ImportRequest(manifest_path="input.jsonl")


def test_empty_directory_and_api_contract(settings):
    with TestClient(create_app(settings)) as client:
        base = "/custom/v1/datasets"
        assert client.get(base + "/status").json()["ready"] is False
        assert client.get(base + "/summary").json()["sources"] == {}
        assert client.get(base + "/quality").json()["invalid"] == 0
        assert client.post(base + "/validate").json()["errors"] == {}
        assert client.post(base + "/prepare-splits").status_code == 400
        assert client.get(base + "/samples?limit=201").status_code == 422
        assert client.post(base + "/import", json={"manifest_path": "x" * 33000}).status_code == 413
        request = write(settings, [annotation(i) for i in range(6)])
        summary = client.post(base + "/import", json=request.model_dump()).json()
        assert summary["eligible"] == 6
        result = client.post(base + "/prepare-splits", json={"seed": 9}).json()
        assert set(result["splits"]) == {"reference", "calibration", "test"}
        page = client.get(base + "/samples?modality=tabular&limit=2&offset=1").json()
        assert page["total"] == 6 and len(page["items"]) == 2
        assert page["items"][0]["source_record_id"] == "1"
        assert "temperature" not in page["items"][0]
        assert client.post(base + "/import", json=request.model_dump()).json() == result
        write(settings, [annotation(1)])
        assert client.post(base + "/import", json=request.model_dump()).status_code == 409
        assert client.get(base + "/summary").json() == result


def test_mixed_sources_raw_and_drift(settings):
    root = settings.datasets_dir
    Image.new("RGB", (32, 64)).save(root / "frame.png")
    sf.write(root / "clip.wav", np.zeros(1600), 16000)
    raw = [
        annotation(1, modality="image", relative_path="frame.png", taxon_rank="SPECIES",
                   scientific_name="  PAVO_cristatus ", common_name=" Indian  Peafowl "),
        annotation(2, modality="audio", relative_path="clip.wav", latitude="0", longitude=0),
        annotation(3, capture_timestamp="2025-01-01T05:30:00+05:30", habitat="forest"),
    ]
    init_database(settings.sqlite_db_path)
    service = DatasetService(settings)
    catalog = service.import_manifest(write(settings, raw))
    assert service.load(raw=True).annotations == raw
    assert catalog.summary().modalities == {"image": 1, "audio": 1, "tabular": 1}
    assert catalog.summary().classes["Pavo cristatus"] == 1
    image, clip, table = catalog.rows
    assert (image.width, image.height, image.common_name) == (32, 64, "indian peafowl")
    assert clip.sample_rate == 16000 and clip.latitude == 0
    assert table.capture_timestamp == "2025-01-01T00:00:00+00:00"
    assert all(len(s.sha256) == 64 for s in catalog.rows)
    assert service.split(SplitRequest()).plan is not None
    sf.write(root / "clip.wav", np.ones(1600), 16000)
    with pytest.raises(CatalogConflict):
        service.split(SplitRequest())
    changed = service.validate()
    assert changed.rows[1].errors == ["media_changed"]
    assert not changed.plan and all(not s.split for s in changed.rows)
    assert service.import_manifest(ImportRequest(
        manifest_path="input.jsonl", replace_revision=changed.revision,
    )).status().eligible == 3


def test_validation_findings(settings):
    root = settings.datasets_dir
    (root / "bad.png").write_bytes(b"invalid")
    Image.new("RGB", (1, 2)).save(root / "tiny.png")
    sf.write(root / "low.wav", np.zeros(128), 4000)
    (root / "bad.wav").write_bytes(b"invalid")
    rows = [annotation(i, modality=m, relative_path=p) for i, (m, p) in enumerate([
        ("image", "bad.png"), ("image", "tiny.png"), ("audio", "low.wav"),
        ("audio", "missing.wav"), ("audio", "bad.wav"),
    ])]
    rows.append(annotation(6, source_url="file:/private", license="unknown",
                           capture_timestamp="2025-01-01", latitude="NaN", longitude=-181,
                           recording_group="", sha256="bad", taxon_rank="species"))
    checked = validate_rows(settings, "input.jsonl", rows)
    assert [r.errors[0] for r in checked[:5]] == [
        "corrupt_media", "invalid_dimensions", "invalid_sample_rate", "missing_media", "corrupt_media",
    ]
    assert {"missing_license", "invalid_source_url", "invalid_latitude", "invalid_longitude",
            "missing_recording_group", "invalid_timestamp", "checksum_mismatch",
            "invalid_species_name"} <= set(checked[-1].errors)


@pytest.mark.parametrize("name", ["../outside.csv", "/tmp/x.csv", "C:/x.csv", "x\\y", "CON.csv", "x:ads"])
def test_unsafe_paths(settings, name):
    with pytest.raises(DatasetError):
        read_manifest(settings, name)
    with pytest.raises(DatasetError):
        validate_rows(settings, "in.csv", [annotation(1, relative_path=name, modality="audio")])


def test_csv_and_limits(settings):
    path = settings.datasets_dir / "input.csv"
    path.write_text("modality,habitat\ntabular,forest\ntabular,grassland\n")
    assert len(read_manifest(settings, path.name)) == 2
    for key in ("dataset_max_rows", "dataset_manifest_bytes"):
        with pytest.raises(DatasetError):
            read_manifest(settings.model_copy(update={key: 1}), path.name)
    path.write_text("license,license\na,b\n")
    with pytest.raises(DatasetError):
        read_manifest(settings, path.name)
    Image.new("RGB", (20, 20)).save(settings.datasets_dir / "a.png")
    raw = [annotation(0, modality="image", relative_path="a.png")]
    with pytest.raises(DatasetError):
        validate_rows(settings.model_copy(update={"dataset_batch_bytes": 2}), path.name, raw)
    assert validate_rows(settings.model_copy(update={"dataset_file_bytes": 2}), path.name, raw)[0].errors


def test_transitive_hash_and_session_groups_and_species_holdout(settings):
    # A shares bytes with B, which shares a session with C.
    Image.new("RGB", (20, 20)).save(settings.datasets_dir / "a.png")
    rows = [annotation(i, taxon_rank="species", scientific_name="Pavo cristatus") for i in range(12)]
    for i in (0, 1):
        rows[i].update(modality="image", relative_path="a.png", scientific_name="Elephas maximus")
    rows[2]["recording_group"] = rows[1]["recording_group"]
    rows[3]["scientific_name"] = "Elephas maximus"
    data = validate_rows(settings, "input.jsonl", rows)
    plan = SplitRequest(held_out_species=["ELEPHAS_MAXIMUS"])
    prepare_splits(data, plan)
    assert all(s.split == "test" for s in data[:4])
    assert {s.evaluation_group for s in data if s.scientific_name == "Elephas maximus"} == {"held_out"}
    assert {s.split for s in data} == {"reference", "calibration", "test"}
    assert "duplicate_sha256" in data[0].warnings
    reordered = validate_rows(settings, "input.jsonl", rows[::-1])
    prepare_splits(reordered, plan)
    assert {s.sample_id: s.split for s in data} == {s.sample_id: s.split for s in reordered}
    auto = prepare_splits(reordered, SplitRequest())
    assert len(auto.held_out_species) == 1
    assert all(s.split == "test" for s in reordered if s.scientific_name in auto.held_out_species)
    with pytest.raises(DatasetError):
        prepare_splits(data, SplitRequest(held_out_species=["Panthera tigris"]))


def test_conflicts_and_quarantine(settings):
    Image.new("RGB", (20, 20)).save(settings.datasets_dir / "a.png")
    raw = [annotation(i, modality="image", relative_path="a.png", biological_label=label)
           for i, label in enumerate(("noise", "biological"))]
    raw.extend([annotation(2), annotation(2)])
    init_database(settings.sqlite_db_path)
    service = DatasetService(settings)
    catalog = service.import_manifest(write(settings, raw))
    assert catalog.quality().duplicate_rows == 2
    assert catalog.quality().errors == {"conflicting_annotations": 2, "duplicate_source_id": 2}
    assert not catalog.status().ready
    assert catalog.summary().classes == {}
    with pytest.raises(DatasetError):
        service.split(SplitRequest())


def test_declared_measurements_and_input_limits(settings):
    root = settings.datasets_dir
    Image.new("RGB", (32, 16)).save(root / "frame.jpg")
    sf.write(root / "clip.wav", np.zeros(256), 16000)
    raw = [
        annotation(1, modality="image", relative_path="frame.jpg", width=64, height="16"),
        annotation(2, modality="audio", relative_path="clip.wav", sample_rate=8000),
    ]
    rows = validate_rows(settings, "in.csv", raw)
    assert [s.errors for s in rows] == [["width_mismatch"], ["sample_rate_mismatch"]]
    limited = settings.model_copy(update={"dataset_max_pixels": 256, "dataset_max_frames": 100})
    rows = validate_rows(limited, "in.csv", raw)
    assert "invalid_dimensions" in rows[0].errors
    assert "invalid_audio_size" in rows[1].errors


def test_holdout_includes_subspecies_and_ignores_supplied_splits(settings):
    raw = [annotation(i, taxon_rank="species", scientific_name="Pavo cristatus",
                      split="test", evaluation_group="held_out") for i in range(7)]
    raw[0].update(scientific_name="Panthera tigris")
    raw[1].update(scientific_name="Panthera tigris tigris", taxon_rank="subspecies")
    raw[2].update(scientific_name="Panthera tigris", taxon_rank=None)
    raw[3].update(license=None)
    rows = validate_rows(settings, "in.csv", raw)
    assert all(s.split is None and s.evaluation_group is None for s in rows)
    prepare_splits(rows, SplitRequest(held_out_species=["Panthera tigris"]))
    assert all(s.split == "test" and s.evaluation_group == "held_out" for s in rows[:3])
    assert rows[3].split is None
    assert any(s.split == "reference" for s in rows[4:])


def test_bad_manifest_keeps_previous_snapshot(settings):
    init_database(settings.sqlite_db_path)
    service = DatasetService(settings)
    request = write(settings, [annotation(0)])
    saved = service.import_manifest(request)
    path = settings.datasets_dir / request.manifest_path
    for contents in ('{"x":1,"x":2}', '{"measurement":NaN}', '[]', '', '{"data":[]}', '{'):
        path.write_text(contents)
        with pytest.raises(DatasetError):
            service.import_manifest(request.model_copy(update={"replace_revision": saved.revision}))
        assert service.load(raw=True) == saved


def test_cli_dry_run_and_empty_exit_code(settings, monkeypatch, capsys):
    from scripts.validate_dataset import main

    monkeypatch.setenv("DATASETS_DIR", str(settings.datasets_dir))
    monkeypatch.setenv("SQLITE_DB_PATH", str(settings.sqlite_db_path))
    write(settings, [annotation(1)])
    monkeypatch.setattr("sys.argv", ["validate_dataset.py", "--manifest", "input.jsonl"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["summary"]["total"] == 1
    assert not settings.sqlite_db_path.exists()
    monkeypatch.setattr("sys.argv", ["validate_dataset.py"])
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["summary"]["total"] == 0
