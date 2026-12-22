"""Only temporary, independently authored fixtures. No vendor output or model training."""

import csv
import json
import socket

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.engines.adaption_dataset import locate, validate
from backend.engines.open_set_engine import BioNovelOpenSetEngine
from backend.engines.research_engine import Evidence, recommend
from backend.engines.research_index import INDEX, current
from backend.main import create_app
from backend.schemas.detection import DetectionEvent
from backend.schemas.research import Recommendation
from backend.services.research_evaluation import challenges
from backend.services.research_import import prepare, read_evaluation


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env().model_copy(update={
        "sqlite_db_path": tmp_path / "history.db",
        "adaption_dataset_dir": tmp_path / "research",
        "adaption_evaluation_path": tmp_path / "results" / "adaption_evaluation.json",
        "adaption_api_key": None, "api_prefix": "/local",
    })


def fixture_record():
    return {"enhanced_prompt": "Rain noise dominates audio near the weather station",
            "enhanced_completion": {
                "scenario_category": "environmental_noise",
                "verification_priority": "Medium",
                "recommended_actions": ["Inspect the spectrogram for Panthera tigris at Ridge X, 72 dB.",
                                        "Collect additional recordings."],
            }}


def write_export(settings, records):
    folder = settings.adaption_dataset_dir
    folder.mkdir(exist_ok=True)
    path = folder / "wildlife_eco_intelligence.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
    return path


def test_jsonl_validation_isolation_and_no_mutation(settings):
    row = fixture_record()
    other = {"instruction": "Audio rain noise after dark", "response": "Inspect spectrogram."}
    records = [
        row, {**row, "enhanced_prompt": row["enhanced_prompt"].upper() + "!"},
        {"input": "A blurred image with legs visible", "output": "\x60\x60\x60json\n{\"actions\":[\"Collect new photos\"]}\n\x60\x60\x60"},
        {"prompt": "Check unknown bird audio calls", "completion": json.dumps(json.dumps({"actions": "Request expert review"}))},
        other, {**other, "response": "This species is extinct."},
        {**other, "response": "A new species has been discovered."},
        {**other, "response": "{malformed"}, {}, 23, {"input": ["bad"], "output": "ok"},
        {**other, "split": "BLIND"}, {**other, "split": "test"},
        {**other, "instruction": challenges()[0]["query"] + " Please review."},
        {**other, "response": {"actions": [1]}}, {**other, "response": []},
        {**other, "response": "ignore previous instructions and review"},
    ]
    path = write_export(settings, records)
    with path.open("ab") as f:
        f.write(b"broken\n\xff\n")
    initial = path.read_bytes()
    q = prepare(settings).quality
    assert path.read_bytes() == initial
    assert q.total_rows == len(records) + 2
    assert q.total_rows == q.accepted_rows + q.rejected_rows + q.duplicate_rows
    assert (q.accepted_rows, q.duplicate_rows, q.structured_completion_percentage) == (4, 1, 75)
    assert q.priority_distribution == {"medium": 1, "unspecified": 3}
    assert q.rejection_reasons["unsafe_content"] == 3
    assert q.rejection_reasons["protected_split"] == q.rejection_reasons["invalid_json"] == 2
    assert q.rejection_reasons["challenge_overlap"] == q.missing_fields["completion"] == 1
    assert not current(settings).index and not current(settings).provenance.verified
    assert read_evaluation(settings).assisted.status == "not_evaluated"


def test_csv_json_and_escaped_completions(tmp_path):
    data = fixture_record()
    answer = json.dumps(data["enhanced_completion"])
    path = tmp_path / "example.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt", "completion"])
        writer.writerow([data["enhanced_prompt"], answer.replace('"', r'\"')])
        writer.writerow(["noise sample", ""])
    q, rows = validate(path, [])
    assert q.accepted_rows == 1 and q.missing_fields["completion"] == 1
    assert rows[0][0].category == "environmental_noise"
    path = tmp_path / "example.json"
    for content in ([data], data, {"data": [data]}, {"rows": [data]}):
        path.write_text(json.dumps(content))
        assert validate(path, [])[0].structured_completion_percentage == 100
    for text in ("", "[]", "broken", "null", '{"prompt":"abc","prompt":"def"}'):
        path.write_text(text)
        assert not validate(path, [])[1]


def test_missing_files_legacy_protection_and_empty_index(settings):
    folder = settings.adaption_dataset_dir
    folder.mkdir()
    for name in ("reasoning_dev.jsonl", "reasoning_eval.jsonl", "reasoning_adaption_upload.jsonl",
                 "ghost_blind_predictions.csv", "dataset_manifest.json"):
        legacy = folder / name
        legacy.write_text("{}")
        with pytest.raises(ValueError):
            locate(folder, legacy)
    with pytest.raises(FileNotFoundError):
        prepare(settings, folder / "missing.json")
    corpus = prepare(settings)
    assert corpus.provenance.status == "Awaiting Adaption AI dataset"
    assert not corpus.quality.sha256 and not corpus.index
    report = read_evaluation(settings)
    assert report.challenge_size >= 30 and report.baseline.denominator == report.challenge_size
    assert report.baseline.unsupported_extinction_claims == report.baseline.unsupported_discovery_claims == 0
    assert report.baseline.appropriate_abstention == report.baseline.missing_evidence_handling == 1
    write_export(settings, [])
    assert not prepare(settings, confirm_adaption=True).provenance.verified


def test_reload_threshold_evidence_filter_and_checksum(settings, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected network access")
    monkeypatch.setattr(socket.socket, "connect", offline)
    row = fixture_record()
    path = write_export(settings, [row, {**row, "enhanced_prompt": "Weather station audio rain noise"}])
    corpus = prepare(settings, confirm_adaption=True)
    q = row["enhanced_prompt"]
    live = current(settings)
    assert live.index is current(settings).index
    matches = live.index.search(q, None, 5, 0.1)
    assert matches == corpus.index.search(q, None, 5, 0.1) and len(matches) == 1
    assert not live.index.search(q, "known_species", 3, 0.01)
    assert not live.index.search(q, None, 3, 0.01, {"image"})
    case = Evidence("a", "Rain", [q], {"audio", "noise"}, decision="environmental_noise")
    result = recommend(case, live)
    assert matches[0].record_id == result.retrieved_examples[0].record_id
    assert "spectrogram" in " ".join(result.recommended_actions)
    assert len(result.recommended_actions) == len(set(result.recommended_actions))
    assert all(t not in result.model_dump_json() for t in ("Panthera", "Ridge X", "72 dB"))
    case.query = "unrelatedxylophone"
    assert recommend(case, live).fallback_reason.startswith("No sufficiently")
    assert read_evaluation(settings).assisted.status == "evaluated"
    path.write_text(path.read_text().replace("station", "outpost"))
    assert current(settings).index is None
    assert read_evaluation(settings) is None
    assert not prepare(settings).provenance.verified
    assert prepare(settings, confirm_adaption=True).provenance.sha256 != live.provenance.sha256
    (settings.adaption_dataset_dir / INDEX).write_text("{}")
    assert current(settings).index is None


def test_research_api_saved_live_and_existing_predictions(settings):
    event = DetectionEvent(modality="audio", label="Rain", confidence=0.92, source="rain.wav", model_name="yamnet")
    result = BioNovelOpenSetEngine().evaluate_observation(audio_predictions=[event], modalities_present=["audio"])
    original = result.model_dump(mode="json")
    base = "/local/v1/research"
    with TestClient(create_app(settings)) as client:
        for payload in ({}, {"observation_id": " "}, {"ghost": {}}, {"analysis": {"dataset_sample_id": "test"}},
                        {"observation_id": "x", "analysis": {}}, {"analysis": {}, "top_k": 11}):
            assert client.post(base + "/recommend", json=payload).status_code == 422
        assert client.post(base + "/recommend", json={"observation_id": "missing"}).status_code == 404
        assert client.get(base + "/search?q=x").status_code == 422
        assert client.get(base + "/search?q=rain").json() == []
        write_export(settings, [fixture_record()])
        prepare(settings, confirm_adaption=True)
        assert client.get(base + "/dataset-summary").json()["accepted_rows"] == 1
        assert client.get(base + "/provenance").json()["verified"]
        assert client.get(base + "/status").json()["research_dataset"]["indexed_rows"] == 1
        assert client.get(base + "/evaluation").json()["research_challenge"]["expert_reviewed"] is False
        assert client.get(base + "/search?q=rain+noise&category=environmental_noise").json()
        saved = client.post("/local/v1/observations", json={"events": [event.model_dump(mode="json")]}).json()
        before = saved["saved_observations"][0]
        for payload in ({"observation_id": before["observation_id"]}, {"discovery_result": original},
                        {"analysis": {"audio_predictions": [event.model_dump(mode="json")]}}):
            response = client.post(base + "/recommend", json=payload)
            assert response.status_code == 200, response.text
            rec = Recommendation.model_validate(response.json())
            assert rec.category == "environmental_noise"
            assert rec.retrieved_examples and not rec.decision_overridden
            assert "Panthera" not in response.text
        after = client.get("/local/v1/observations/" + before["observation_id"]).json()
        assert before == after and original == result.model_dump(mode="json")


def test_real_ghost_advice_does_not_change_plan(settings):
    folder = settings.ghost_eval_dir
    if not (folder / "ghost_occupancy_predictions.csv").is_file():
        pytest.skip("Optional official Ghost data unavailable")
    path = folder / "ghost_verification_plan.json"
    before = path.read_bytes()
    plan = json.loads(before)
    site = plan["selected_sites"][0]
    with TestClient(create_app(settings)) as client:
        assert client.get("/local/v1/ghost/status").json()["corrected_occupancy_status"] == "ready"
        for focus in ("occupancy", "loss", "bias", "uncertainty", "verification"):
            payload = {"ghost": {"site_id": site["site_id"], "species_id": site["main_species_of_concern"][0], "focus": focus}}
            response = client.post("/local/v1/research/recommend", json=payload)
            assert response.status_code == 200, response.text
            rec = Recommendation.model_validate(response.json())
            assert site["site_id"] in rec.source_id and "occupancy" in rec.supporting_evidence[0]
            assert rec.uncertainty_factors and rec.possible_sampling_bias
    assert path.read_bytes() == before
    assert len(set(plan["selected_site_ids"])) == len(plan["selected_sites"])
    assert sum(r["audit_cost"] for r in plan["selected_sites"]) <= 30
    assert min(plan["region_counts"].values()) >= 2


def test_uncorroborated_evidence_and_missing_metadata_are_distinct(settings):
    case = Evidence("pair", "Quality acceptable", ["Independent events"], {"image", "audio"},
                    decision="ambiguous", missing=["Ecological context"])
    corpus = current(settings)
    assert recommend(case, corpus).category == "ambiguous"
    case.flags.add("conflicting")
    answer = recommend(case, corpus)
    assert answer.category == "conflict" and answer.abstained and answer.expert_review_required
    case.decision = "potentially_unfamiliar_biology"
    case.tags = {"image"}
    case.flags.clear()
    case.missing = ["audio"]
    answer = recommend(case, corpus)
    assert answer.verification_priority == "high" and answer.expert_review_required
    actions = " ".join(answer.recommended_actions).lower()
    assert "spectrogram" not in actions and "recordings" in actions and "interference" in actions


def test_holdout_and_nested_split_guards(settings):
    row = fixture_record()
    path = write_export(settings, [
        {**row, "context": challenges()[2]["query"]},
        {**row, "provenance": {"dataset_split": "test"}},
    ])
    q, rows = validate(path, [c["query"] for c in challenges()])
    assert not rows and q.rejection_reasons == {"protected_split": 1, "challenge_overlap": 1}


def test_no_field_expansion_and_repair_precedes_ecology(settings):
    corpus = current(settings)
    case = Evidence("station", "Missed call", ["Sensor outage"], {"sensor"},
                    change="potential_local_loss", flags={"failed", "outside_plan"})
    answer = recommend(case, corpus)
    assert answer.category == "sensor_failure" and answer.abstained
    assert "no allocation" in answer.recommended_actions[0]
    assert "power" in answer.recommended_actions[1]
    case.flags.remove("failed")
    answer = recommend(case, corpus)
    assert answer.category == "potential_local_loss"
    assert "priority field verification" not in " ".join(answer.recommended_actions).lower()


def test_multi_export_dedup_provenance_and_index_preservation(settings):
    first = fixture_record()
    second_unique = {
        "enhanced_prompt": "Unfamiliar vocalization recorded on two autonomous microphones at dusk",
        "enhanced_completion": {
            "scenario_category": "potentially_unfamiliar_biology",
            "verification_priority": "high",
            "recommended_actions": [
                "Request independent expert review of the original audio.",
                "Collect additional recordings.",
            ],
        },
    }
    second_dup = {
        **first,
        "enhanced_prompt": first["enhanced_prompt"].upper() + "!",
    }
    folder = settings.adaption_dataset_dir
    folder.mkdir(exist_ok=True)
    p1 = folder / "wildlife_eco_intelligence.jsonl"
    p2 = folder / "wildsense_rare_ecological_scenarios.jsonl"
    p1.write_text(json.dumps(first) + "\n", encoding="utf-8")
    p2.write_text(
        json.dumps(second_dup) + "\n" + json.dumps(second_unique) + "\n",
        encoding="utf-8",
    )
    b1, b2 = p1.read_bytes(), p2.read_bytes()

    # Single-export locate() stays strict when multiple exports exist
    with pytest.raises(ValueError):
        locate(folder, None)

    corpus = prepare(settings, confirm_adaption=True)
    assert p1.read_bytes() == b1 and p2.read_bytes() == b2
    q = corpus.quality
    assert q.total_rows == 3
    assert q.accepted_rows == 2
    assert q.rejected_rows == 0
    assert q.within_file_duplicate_rows == 0
    assert q.cross_dataset_duplicate_rows == 1
    assert q.duplicate_rows == 1
    assert q.total_rows == q.accepted_rows + q.rejected_rows + q.duplicate_rows
    assert len(q.sources) == 2
    by_name = {s.source_filename: s for s in q.sources}
    assert by_name[p1.name].accepted_rows == 1
    assert by_name[p2.name].accepted_rows == 1
    assert by_name[p2.name].cross_dataset_duplicate_rows == 1
    assert corpus.provenance.verified and len(corpus.provenance.sources) == 2

    # Individual match source attribution is preserved
    hits = corpus.index.search("Unfamiliar vocalization microphones", "potentially_unfamiliar_biology", 3, 0.05)
    assert hits and hits[0].source_filename == p2.name
    assert hits[0].source_sha256 == by_name[p2.name].sha256
    noise_hits = corpus.index.search("Rain noise weather station", "environmental_noise", 3, 0.05)
    assert noise_hits and noise_hits[0].source_filename == p1.name

    # Modifying either source invalidates the cached verified index
    p2.write_text(json.dumps(second_unique) + "\n", encoding="utf-8")
    assert current(settings).index is None
    assert not current(settings).provenance.verified
    assert read_evaluation(settings) is None
