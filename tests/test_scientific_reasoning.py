"""Deterministic tests for the Phase 4 Scientific Investigation Copilot & leakage isolation."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.engines.open_set_engine import BioNovelOpenSetEngine
from backend.main import create_app
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.discovery import DiscoveryAnalysisResponse
from backend.schemas.scientific_reasoning import (
    ReasoningCompletion,
    ReasoningDatasetRecord,
    ScientificExplainRequest,
)
from backend.services.scientific_reasoning_service import ScientificReasoningService
from scripts.prepare_adaption_dataset import validate_and_export


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env().model_copy(
        update={
            "sqlite_db_path": tmp_path / "reasoning_test.db",
            "adaption_dataset_dir": tmp_path / "adaption_reasoning",
            "adaption_evaluation_path": tmp_path / "adaption_evaluation.json",
            "adaption_api_key": None,
        }
    )


def _sample_discovery(decision_cat: str = "ambiguous") -> DiscoveryAnalysisResponse:
    engine = BioNovelOpenSetEngine()
    if decision_cat == "environmental_noise":
        return engine.evaluate_observation(
            source="rain.wav",
            modalities_present=["audio"],
            audio_predictions=[
                DetectionEvent(
                    modality=Modality.AUDIO,
                    label="Rain",
                    species=None,
                    confidence=0.92,
                    source="rain.wav",
                    model_name="yamnet-tflite",
                )
            ],
        )
    return engine.evaluate_observation(
        source="uncertain_bird.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Bird",
                species=None,
                confidence=0.80,
                source="uncertain_bird.wav",
                model_name="yamnet-tflite",
            )
        ],
    )


def test_offline_fallback_and_decision_preservation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    svc = ScientificReasoningService(cfg)

    disc = _sample_discovery("ambiguous")
    exp = svc.explain_observation(ScientificExplainRequest(discovery_result=disc))
    assert exp.reasoning_source == "local_baseline"
    assert exp.preserved_decision_category == disc.decision_category
    assert exp.provenance["decision_overridden"] is False
    assert len(exp.scientific_limitations) >= 1

    # When an Adaption-optimized artifact IS present, copilot switches to retrieval over it
    # while still never overriding BioNovel's decision or copying foreign species names.
    cfg.adaption_dataset_dir.mkdir(parents=True, exist_ok=True)
    adapted_row = {
        "record_id": "adp-ret-1",
        "prompt": "Analyze ambiguous audio observation",
        "context": {
            "decision_category": "ambiguous",
            "supported_taxonomic_rank": "none",
            "candidate_species": [{"scientific_name": "Foreign species", "taxon_rank": "species", "confidence": 0.3}],
            "modality_availability": {"modalities_analyzed": ["audio"]},
            "biological_evidence": {"has_biological_evidence": True},
        },
        "completion": {
            "decision_category": "ambiguous",
            "evidence_summary": "Abstained as ambiguous pending spectrogram review.",
            "supporting_evidence": ["Audio biological cue detected."],
            "contradicting_evidence": [],
            "uncertainty_reasons": ["Reference index unavailable."],
            "recommended_investigation": "Inspect audio spectrogram and build reference index.",
            "scientific_limitations": ["Uncalibrated policy."],
        },
        "provenance": {"origin": "adaption"},
        "synthetic_status": "synthetic_scenario",
        "scenario_group": "missing_reference",
    }
    (cfg.adaption_dataset_dir / "adapted_validated.jsonl").write_text(
        json.dumps(adapted_row) + "\n", encoding="utf-8"
    )

    exp_adp = svc.explain_observation(ScientificExplainRequest(discovery_result=disc))
    assert exp_adp.reasoning_source == "adaption_enhanced_retrieval"
    assert exp_adp.preserved_decision_category == "ambiguous"
    assert exp_adp.contributing_artifacts[0].record_id == "adp-ret-1"
    assert "foreign species" not in exp_adp.evidence_summary.lower()


def test_dataset_leakage_prevention_and_synthetic_provenance(tmp_path: Path) -> None:
    disc = _sample_discovery("environmental_noise")
    ctx = {
        "decision_category": disc.decision_category,
        "supported_taxonomic_rank": disc.supported_taxonomic_rank,
        "biological_evidence": disc.biological_evidence.model_dump(mode="json"),
        "candidate_species": [],
        "original_model_predictions": disc.original_model_predictions,
    }
    comp = ReasoningCompletion(
        decision_category="environmental_noise",
        evidence_summary="Environmental rain detected with no biological evidence.",
        supporting_evidence=["YAMNet Rain (0.92)."],
        recommended_investigation="Log background rain event.",
        scientific_limitations=["Uncalibrated policy."],
    )
    dev_rec = ReasoningDatasetRecord(
        record_id="dev-1",
        prompt="Explain environmental rain observation dev",
        context=ctx,
        completion=comp,
        provenance={"origin": "controlled_synthetic_scenario", "held_out_test_used": False},
        source_sample_ids=["sample-shared"],
        synthetic_status="synthetic_scenario",
        scenario_group="shared_group",
        split="dev",
    )
    eval_rec = ReasoningDatasetRecord(
        record_id="eval-1",
        prompt="Explain environmental rain observation eval",
        context=ctx,
        completion=comp,
        provenance={"origin": "controlled_synthetic_scenario", "held_out_test_used": False},
        source_sample_ids=["sample-shared"],
        synthetic_status="synthetic_scenario",
        scenario_group="shared_group",
        split="eval",
    )

    report = validate_and_export(
        dev_records=[dev_rec],
        eval_records=[eval_rec],
        frozen_test_sample_ids={"sample-shared"},
        output_dir=tmp_path / "ds_leak",
    )
    assert report.valid is False
    assert report.leakage_checks["dev_eval_sample_overlap"] == 1
    assert report.leakage_checks["dev_eval_scenario_group_overlap"] == 1
    assert report.leakage_checks["frozen_test_sample_leakage"] == 1


def test_research_api_endpoints_and_honest_states(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        st = client.get("/api/v1/research/status")
        assert st.status_code == 200
        assert st.json()["active_reasoning_source"] == "local_baseline"
        assert st.json()["adaption_state"] == "not_configured"

        adp = client.get("/api/v1/research/adaption/status")
        assert adp.status_code == 200
        assert adp.json()["credentials_configured"] is False
        assert adp.json()["approval_required_for_execution"] is True

        ev = client.get("/api/v1/research/evaluation")
        assert ev.status_code == 200
        assert ev.json()["adaption_enhanced_metrics"]["status"] == "not_evaluated"

        disc = _sample_discovery("environmental_noise")
        exp = client.post(
            "/api/v1/research/explain",
            json={"discovery_result": disc.model_dump(mode="json")},
        )
        assert exp.status_code == 200
        assert exp.json()["preserved_decision_category"] == "environmental_noise"
        assert exp.json()["reasoning_source"] == "local_baseline"


def test_empty_evaluation_preserves_saved_reports(tmp_path):
    from backend.services.research_import import prepare, REPORT
    cfg = _settings(tmp_path)
    saved = tmp_path / REPORT
    for path in (saved, cfg.adaption_evaluation_path):
        path.write_bytes(b"saved evidence")
    assert not prepare(cfg).provenance.verified
    assert ScientificReasoningService(cfg).run_evaluation().report_path is None
    assert saved.read_bytes() == cfg.adaption_evaluation_path.read_bytes() == b"saved evidence"
