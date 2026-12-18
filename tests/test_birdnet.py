"""Phase 5B tests for offline pretrained BirdNET V2.4 acoustic species recognition."""

from __future__ import annotations

import io
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.exceptions import ModelNotFoundError
from backend.engines.birdnet_adapter import (
    BIRDNET_SAMPLE_RATE,
    BIRDNET_WINDOW_SEC,
    BirdNetClassifier,
    get_birdnet_classifier,
    parse_birdnet_label_line,
)
from backend.engines.fusion_engine import MultimodalFusionEngine
from backend.main import create_app
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.fusion import FusionRequest, ObservationContext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIRDNET_MODEL = PROJECT_ROOT / "models" / "birdnet" / "audio-model.tflite"
BIRDNET_LABELS = PROJECT_ROOT / "models" / "birdnet" / "en_us.txt"
BIRDNET_META = PROJECT_ROOT / "models" / "birdnet" / "meta-model.tflite"
SAMPLES_DIR = PROJECT_ROOT / "sample_inputs" / "birdnet"


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 48000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = Settings.from_env()
    return base.model_copy(
        update={
            "sqlite_db_path": tmp_path / "test_birdnet.db",
            "outputs_dir": tmp_path / "outputs",
            **overrides,
        }
    )


def test_birdnet_taxonomic_label_parsing() -> None:
    """Verify scientific/common splitting and non-species exclusion."""
    peafowl = parse_birdnet_label_line(0, "Pavo cristatus_Indian Peafowl")
    assert peafowl.scientific_name == "Pavo cristatus"
    assert peafowl.common_name == "Indian Peafowl"
    assert peafowl.is_species is True

    cricket = parse_birdnet_label_line(1, "Gryllus assimilis_Gryllus assimilis")
    assert cricket.scientific_name == "Gryllus assimilis"
    assert cricket.common_name == "Gryllus assimilis"
    assert cricket.is_species is True

    for non_species_line in (
        "Dog_Dog",
        "Engine_Engine",
        "Human vocal_Human vocal",
        "Power tools_Power tools",
        "Siren_Siren",
    ):
        parsed = parse_birdnet_label_line(2, non_species_line)
        assert parsed.is_species is False
        assert parsed.scientific_name is None


def test_birdnet_missing_model_assets_and_api_503(tmp_path: Path) -> None:
    """Missing BirdNET weights raise ModelNotFoundError and return HTTP 503 cleanly."""
    missing_model = tmp_path / "missing-audio-model.tflite"
    missing_labels = tmp_path / "missing-en_us.txt"

    clf = BirdNetClassifier(model_path=missing_model, labels_path=missing_labels)
    assert clf.assets_exist() is False
    with pytest.raises(ModelNotFoundError):
        clf.load()

    settings = _make_settings(
        tmp_path,
        birdnet_model_path=missing_model,
        birdnet_labels_path=missing_labels,
        birdnet_meta_model_path=tmp_path / "missing-meta.tflite",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        status_resp = client.get("/api/v1/birdnet/status")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["available"] is False
        assert status_body["status"] == "missing_model"

        silent_wav = _make_wav_bytes(np.zeros(48000 * 3, dtype=np.float32), sample_rate=48000)
        analyze_resp = client.post(
            "/api/v1/birdnet/analyze",
            files={"file": ("silence.wav", silent_wav, "audio/wav")},
        )
        assert analyze_resp.status_code == 503


@pytest.mark.skipif(
    not (BIRDNET_MODEL.is_file() and BIRDNET_LABELS.is_file()),
    reason="Local BirdNET V2.4 weights are not installed.",
)
def test_birdnet_status_silence_timestamps_and_resampling(tmp_path: Path) -> None:
    """Verify 48 kHz resampling notice, 3.0s timestamp windows, and zero predictions on silence."""
    clf = get_birdnet_classifier(_make_settings(tmp_path))
    clf.load()
    assert clf.class_count == 6522
    assert clf.sample_rate_hz if hasattr(clf, "sample_rate_hz") else BIRDNET_SAMPLE_RATE == 48000

    # Pure silence across 6.5s -> 3 windows skipped, empty predictions
    silent_48k = np.zeros(int(BIRDNET_SAMPLE_RATE * 6.5), dtype=np.float32)
    silent_out = clf.infer_waveform(silent_48k, sample_rate=BIRDNET_SAMPLE_RATE)
    assert silent_out.predictions == []
    assert silent_out.silent_chunks_skipped == 3
    assert silent_out.chunks_processed == 0

    # Sub-48kHz audio triggers bandwidth limitation warning & 3.0s window timestamps
    sr_16k = 16000
    t = np.arange(int(sr_16k * 6.2), dtype=np.float32) / float(sr_16k)
    tone = (0.1 * np.sin(2.0 * math.pi * 2200.0 * t)).astype(np.float32)
    tone_out = clf.infer_waveform(
        tone,
        sample_rate=sr_16k,
        confidence_threshold=0.95,
        overlap_sec=1.0,
    )
    assert any("below BirdNET's native 48000 Hz" in w for w in tone_out.warnings)
    assert tone_out.window_diagnostics[0].start_sec == 0.0
    assert tone_out.window_diagnostics[0].end_sec == pytest.approx(BIRDNET_WINDOW_SEC, abs=1e-3)
    assert tone_out.window_diagnostics[1].start_sec == pytest.approx(2.0, abs=1e-3)
    assert tone_out.window_diagnostics[1].end_sec == pytest.approx(5.0, abs=1e-3)
    assert tone_out.predictions == []
    assert any("threshold" in w.lower() for w in tone_out.warnings)


@pytest.mark.skipif(
    not (BIRDNET_MODEL.is_file() and BIRDNET_LABELS.is_file() and SAMPLES_DIR.is_dir()),
    reason="Local BirdNET weights or real sample bird recordings not found.",
)
def test_birdnet_real_indian_species_inference_and_geo_filter_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real BirdNET species predictions offline and optional Western Ghats vs out-of-range geo."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    expected_targets = [
        ("indian_peafowl.wav", "audio/wav", "Pavo cristatus", "Indian Peafowl"),
        ("asian_koel.flac", "audio/flac", "Eudynamys scolopaceus", "Asian Koel"),
        ("common_myna.mp3", "audio/mpeg", "Acridotheres tristis", "Common Myna"),
        ("red_whiskered_bulbul.mp3", "audio/mpeg", "Pycnonotus jocosus", "Red-whiskered Bulbul"),
    ]

    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        status_res = client.get("/api/v1/birdnet/status")
        assert status_res.status_code == 200
        st = status_res.json()
        assert st["available"] is True
        assert st["meta_model_available"] is True
        assert st["sample_rate_hz"] == 48000
        assert st["window_sec"] == 3.0

        for fname, mime, expected_sci, expected_common in expected_targets:
            fpath = SAMPLES_DIR / fname
            if not fpath.is_file():
                continue

            resp = client.post(
                "/api/v1/birdnet/analyze",
                files={"file": (fname, fpath.read_bytes(), mime)},
                data={
                    "confidence_threshold": "0.25",
                    "top_k": "5",
                    "latitude": "11.4",
                    "longitude": "76.7",
                    "recording_date": "2025-03-15",
                },
            )
            assert resp.status_code == 200, resp.text
            payload = resp.json()
            assert payload["model_name"] == "birdnet-v2.4"
            assert payload["inference_latency_ms"] > 0.0
            assert payload["geo_filter_applied"] is True
            assert payload["geo_week"] is not None and 1 <= payload["geo_week"] <= 48

            sci_names = {p["scientific_name"] for p in payload["predictions"]}
            common_names = {p["common_name"] for p in payload["predictions"]}
            assert expected_sci in sci_names, f"{fname}: expected {expected_sci}, got {sci_names}"
            assert expected_common in common_names
            assert all(ev["modality"] == "audio" and ev["count"] == 1 for ev in payload["detection_events"])
            assert any("not the number of individual birds" in w for w in payload["warnings"])

        # Out-of-range coordinates (Antarctica) filter out Indian Peafowl when geo filter is active.
        peafowl_bytes = (SAMPLES_DIR / "indian_peafowl.wav").read_bytes()
        antarctica_resp = client.post(
            "/api/v1/birdnet/analyze",
            files={"file": ("indian_peafowl.wav", peafowl_bytes, "audio/wav")},
            data={
                "confidence_threshold": "0.50",
                "latitude": "-77.85",
                "longitude": "166.67",
                "apply_geo_filter": "true",
            },
        )
        assert antarctica_resp.status_code == 200
        ant_body = antarctica_resp.json()
        assert "Pavo cristatus" not in {p["scientific_name"] for p in ant_body["predictions"]}

        # Invalid latitude alone without longitude returns 400.
        bad_geo = client.post(
            "/api/v1/birdnet/analyze",
            files={"file": ("indian_peafowl.wav", peafowl_bytes, "audio/wav")},
            data={"latitude": "11.4"},
        )
        assert bad_geo.status_code == 400


@pytest.mark.skipif(
    not (BIRDNET_MODEL.is_file() and BIRDNET_LABELS.is_file() and (SAMPLES_DIR / "asian_koel.flac").is_file()),
    reason="Local BirdNET/YAMNet weights or asian_koel.flac missing.",
)
def test_audio_pipeline_combined_and_birdnet_modes_preserve_yamnet_embeddings(tmp_path: Path) -> None:
    """Verify combined mode emits both YAMNet (1024-D embeddings) and BirdNET species cleanly."""
    app = create_app(settings=_make_settings(tmp_path))
    koel_bytes = (SAMPLES_DIR / "asian_koel.flac").read_bytes()

    with TestClient(app) as client:
        comb_status = client.get("/api/v1/audio/status", params={"analysis_mode": "combined"})
        assert comb_status.status_code == 200
        assert comb_status.json()["species_identification_supported"] is True

        # Combined mode keeps 1024-D YAMNet embeddings AND adds BirdNET species detections.
        comb_res = client.post(
            "/api/v1/audio/analyze",
            files={"file": ("asian_koel.flac", koel_bytes, "audio/flac")},
            data={"analysis_mode": "combined", "confidence_threshold": "0.20"},
        )
        assert comb_res.status_code == 200, comb_res.text
        comb = comb_res.json()
        assert comb["classifier_mode"] == "combined"
        assert comb["recording_summary"]["embedding_dim"] == 1024
        assert len(comb["recording_summary"]["mean_embedding"]) == 1024
        assert comb["birdnet_latency_ms"] is not None
        models_used = {ev["model_name"] for ev in comb["predictions"]}
        assert "birdnet-v2.4" in models_used
        assert "yamnet-tflite" in models_used
        assert any(ev.get("species") == "Eudynamys scolopaceus" for ev in comb["predictions"])

        # Pure birdnet mode also succeeds.
        bn_res = client.post(
            "/api/v1/audio/analyze",
            files={"file": ("asian_koel.flac", koel_bytes, "audio/flac")},
            data={"analysis_mode": "birdnet", "confidence_threshold": "0.25"},
        )
        assert bn_res.status_code == 200
        assert any(ev.get("species") == "Eudynamys scolopaceus" for ev in bn_res.json()["predictions"])

        # Signal baseline remains intact.
        base_res = client.post(
            "/api/v1/audio/analyze",
            files={"file": ("asian_koel.flac", koel_bytes, "audio/flac")},
            data={"analysis_mode": "signal_baseline"},
        )
        assert base_res.status_code == 200
        assert base_res.json()["analysis_mode"] == "signal_baseline"
        assert base_res.json()["predictions"] == []


def test_birdnet_fusion_compatibility() -> None:
    """Verify BirdNET fusion with SpeciesNet, YOLO bird, YAMNet Bird, and multi-species recordings."""
    engine = MultimodalFusionEngine(
        label_mapping_path=PROJECT_ROOT / "configs" / "label_mapping.json"
    )
    ts = datetime(2025, 3, 15, 7, 30, 0, tzinfo=timezone.utc)
    ctx = ObservationContext(
        session_id="wg-01",
        sensor_zone="Nilgiris-North",
        capture_timestamp=ts,
        recording_start_timestamp=ts,
        user_confirmed_shared_session=True,
    )

    birdnet_peafowl = DetectionEvent(
        modality=Modality.AUDIO,
        label="Indian Peafowl",
        species="Pavo cristatus",
        confidence=0.89,
        source="dawn.wav",
        count=1,
        model_name="birdnet-v2.4",
        metadata={"start_sec": 0.0, "end_sec": 3.0, "canonical_concept": "bird"},
    )
    speciesnet_peafowl = DetectionEvent(
        modality=Modality.IMAGE,
        label="indian peafowl",
        species="Pavo cristatus",
        confidence=0.92,
        source="cam.jpg",
        count=1,
        model_name="speciesnet-v4.0.3a",
    )

    # 1. BirdNET + SpeciesNet same species -> corroborating
    sn_res = engine.fuse(FusionRequest(events=[speciesnet_peafowl, birdnet_peafowl], context=ctx))
    assert sn_res.total_observations == 1
    assert sn_res.observations[0].evidence_relationship == "corroborating"
    assert sn_res.observations[0].species == "Pavo cristatus"

    # 2. BirdNET + YOLO broad bird -> corroborating while preserving BirdNET species
    yolo_bird = DetectionEvent(
        modality=Modality.IMAGE,
        label="bird",
        species=None,
        confidence=0.78,
        source="cam.jpg",
        count=1,
        model_name="yolo11n",
    )
    yolo_res = engine.fuse(FusionRequest(events=[yolo_bird, birdnet_peafowl], context=ctx))
    assert yolo_res.total_observations == 1
    assert yolo_res.observations[0].evidence_relationship == "corroborating"
    assert yolo_res.observations[0].species == "Pavo cristatus"

    # 3. BirdNET species + YAMNet broad Bird -> explicit note that YAMNet is NOT independent species confirmation
    yamnet_bird = DetectionEvent(
        modality=Modality.AUDIO,
        label="Bird",
        species=None,
        confidence=0.91,
        source="dawn.wav",
        count=1,
        model_name="yamnet-tflite",
        metadata={"start_sec": 0.0, "end_sec": 0.96},
    )
    combined_res = engine.fuse(FusionRequest(events=[birdnet_peafowl, yamnet_bird], context=ctx))
    assert combined_res.total_observations == 1
    assert combined_res.observations[0].species == "Pavo cristatus"
    assert any(
        "not an independent species confirmation" in w.lower()
        for w in combined_res.observations[0].warnings
    )

    # 4. Multiple different bird species in the same recording -> remain separate, never conflicting
    birdnet_koel = DetectionEvent(
        modality=Modality.AUDIO,
        label="Asian Koel",
        species="Eudynamys scolopaceus",
        confidence=0.97,
        source="dawn.wav",
        count=1,
        model_name="birdnet-v2.4",
        metadata={"start_sec": 0.0, "end_sec": 3.0, "canonical_concept": "bird"},
    )
    multi_res = engine.fuse(
        FusionRequest(events=[speciesnet_peafowl, birdnet_peafowl, birdnet_koel], context=ctx)
    )
    assert "conflicting" not in multi_res.relationship_counts
    observed_species = {obs.species for obs in multi_res.observations if obs.species}
    assert observed_species == {"Pavo cristatus", "Eudynamys scolopaceus"}
