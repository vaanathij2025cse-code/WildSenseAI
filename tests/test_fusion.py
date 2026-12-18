"""Tests for Phase 4 multimodal evidence fusion engine, service, and API routes."""

from __future__ import annotations

import asyncio
import io
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException, UploadFile
from pydantic import ValidationError

from backend.api.routes.fusion import analyze_and_fuse, fuse_events
from backend.core.config import PROJECT_ROOT, Settings
from backend.engines.fusion_engine import MultimodalFusionEngine, get_fusion_engine
from backend.main import create_app
from backend.schemas.detection import DetectionEvent, Location, Modality
from backend.schemas.fusion import FusionRequest, ObservationContext
from backend.services.fusion_service import FusionService

BIRD_IMAGE = PROJECT_ROOT / "sample_inputs" / "bird_sample.jpg"
BIRD_AUDIO = PROJECT_ROOT / "sample_inputs" / "audio" / "bird_chirping.wav"
YOLO_WEIGHTS = PROJECT_ROOT / "models" / "yolo11n.pt"
YAMNET_WEIGHTS = PROJECT_ROOT / "models" / "yamnet" / "yamnet.tflite"
LABEL_MAPPING = PROJECT_ROOT / "configs" / "label_mapping.json"

_T0 = datetime(2026, 12, 18, 6, 30, 0, tzinfo=timezone.utc)


def _synth_event(
    *,
    modality: Modality,
    label: str,
    confidence: float,
    model_name: str,
    source: str,
    species: str | None = None,
    metadata: dict | None = None,
    location: Location | None = None,
) -> DetectionEvent:
    """Create a clearly synthetic DetectionEvent fixture for deterministic unit tests."""
    return DetectionEvent(
        modality=modality,
        label=label,
        species=species,
        confidence=confidence,
        source=source,
        location=location,
        model_name=model_name,
        metadata={"synthetic_fixture": True, **(metadata or {})},
    )


def _make_engine() -> MultimodalFusionEngine:
    return MultimodalFusionEngine(
        label_mapping_path=LABEL_MAPPING,
        default_time_window_sec=10.0,
        default_max_distance_meters=100.0,
        default_min_model_score=0.25,
    )


def test_matching_bird_visual_and_acoustic_corroborates() -> None:
    """Synthetic YOLO 'bird' + YAMNet 'Bird' in matched time/zone -> corroborating."""
    engine = _make_engine()
    vis = _synth_event(
        modality=Modality.IMAGE,
        label="bird",
        confidence=0.84,
        model_name="yolo11n",
        source="cam-01.jpg",
    )
    aud = _synth_event(
        modality=Modality.AUDIO,
        label="Bird",
        confidence=0.79,
        model_name="yamnet-tflite",
        source="mic-01.wav",
        metadata={"start_sec": 0.48, "end_sec": 1.44},
    )
    ctx = ObservationContext(
        session_id="sess-bird",
        sensor_zone="wetland-north",
        capture_timestamp=_T0,
        recording_start_timestamp=_T0,
    )
    res = engine.fuse(FusionRequest(events=[vis, aud], context=ctx))

    assert res.total_observations == 1
    obs = res.observations[0]
    assert obs.evidence_relationship == "corroborating"
    assert obs.evidence_strength == "strong"
    assert obs.canonical_label == "bird"
    assert obs.species is None
    assert obs.individual_model_scores == {"image:yolo11n": 0.84, "audio:yamnet-tflite": 0.79}
    assert obs.observation_interval.time_basis == "absolute_capture"
    assert obs.spatial_context.spatial_match_status == "matched_zone"


def test_matching_animal_exact_and_broad_parent_compatibility() -> None:
    """Dog + Bow-wow corroborates; elephant + Wild animals is compatible (broad context only)."""
    engine = _make_engine()
    ctx = ObservationContext(
        sensor_zone="savanna-gate",
        capture_timestamp=_T0,
        recording_start_timestamp=_T0,
    )

    dog_vis = _synth_event(
        modality=Modality.IMAGE, label="dog", confidence=0.88, model_name="yolo11n", source="c.jpg"
    )
    dog_aud = _synth_event(
        modality=Modality.AUDIO,
        label="Bow-wow",
        confidence=0.61,
        model_name="yamnet-tflite",
        source="m.wav",
        metadata={"start_sec": 1.0, "end_sec": 2.0},
    )
    dog_res = engine.fuse(FusionRequest(events=[dog_vis, dog_aud], context=ctx))
    assert dog_res.observations[0].evidence_relationship == "corroborating"
    assert dog_res.observations[0].canonical_label == "dog"

    ele_vis = _synth_event(
        modality=Modality.IMAGE,
        label="elephant",
        confidence=0.91,
        model_name="yolo11n",
        source="ele.jpg",
    )
    wild_aud = _synth_event(
        modality=Modality.AUDIO,
        label="Wild animals",
        confidence=0.65,
        model_name="yamnet-tflite",
        source="ele.wav",
        metadata={"start_sec": 0.0, "end_sec": 0.96},
    )
    ele_res = engine.fuse(FusionRequest(events=[ele_vis, wild_aud], context=ctx))
    assert ele_res.total_observations == 1
    assert ele_res.observations[0].evidence_relationship == "compatible"
    assert ele_res.observations[0].canonical_label == "elephant"


def test_hierarchical_audioset_and_overlapping_windows_merged() -> None:
    """Animal + Wild animals + Bird + Chirp, tweet across overlapping windows collapse to 1 cluster."""
    engine = _make_engine()
    events = [
        _synth_event(
            modality=Modality.AUDIO,
            label="Animal",
            confidence=0.90,
            model_name="yamnet-tflite",
            source="bird.wav",
            metadata={"start_sec": 0.0, "end_sec": 0.96},
        ),
        _synth_event(
            modality=Modality.AUDIO,
            label="Wild animals",
            confidence=0.86,
            model_name="yamnet-tflite",
            source="bird.wav",
            metadata={"start_sec": 0.0, "end_sec": 0.96},
        ),
        _synth_event(
            modality=Modality.AUDIO,
            label="Bird",
            confidence=0.88,
            model_name="yamnet-tflite",
            source="bird.wav",
            metadata={"start_sec": 0.48, "end_sec": 1.44},
        ),
        _synth_event(
            modality=Modality.AUDIO,
            label="Chirp, tweet",
            confidence=0.52,
            model_name="yamnet-tflite",
            source="bird.wav",
            metadata={"start_sec": 0.96, "end_sec": 1.92},
        ),
    ]
    res = engine.fuse(FusionRequest(events=events))

    assert res.total_observations == 1
    obs = res.observations[0]
    assert obs.evidence_relationship == "acoustic_only"
    assert obs.canonical_label == "bird"
    assert len(obs.supporting_evidence) == 4
    assert obs.observation_interval.relative_start_sec == 0.0
    assert obs.observation_interval.relative_end_sec == 1.92


def test_different_timestamps_and_different_sensor_zones_prevent_fusion() -> None:
    """Separate capture times (> window) or zones withhold cross-modal corroboration."""
    engine = _make_engine()
    vis = _synth_event(
        modality=Modality.IMAGE, label="bird", confidence=0.85, model_name="yolo11n", source="v.jpg"
    )
    aud = _synth_event(
        modality=Modality.AUDIO,
        label="Bird",
        confidence=0.82,
        model_name="yamnet-tflite",
        source="a.wav",
        metadata={"start_sec": 0.0, "end_sec": 0.96},
    )

    # Time gap > 10s
    time_mismatch = engine.fuse(
        FusionRequest(
            events=[vis, aud],
            vision_context=ObservationContext(sensor_zone="zone-a", capture_timestamp=_T0),
            audio_context=ObservationContext(
                sensor_zone="zone-a",
                recording_start_timestamp=_T0 + timedelta(seconds=120),
            ),
        )
    )
    assert time_mismatch.total_observations == 2
    assert set(time_mismatch.relationship_counts.keys()) == {"visual_only", "acoustic_only"}

    # Different sensor zones
    zone_mismatch = engine.fuse(
        FusionRequest(
            events=[vis, aud],
            vision_context=ObservationContext(sensor_zone="zone-north", capture_timestamp=_T0),
            audio_context=ObservationContext(sensor_zone="zone-south", recording_start_timestamp=_T0),
        )
    )
    assert zone_mismatch.total_observations == 2
    assert set(zone_mismatch.relationship_counts.keys()) == {"visual_only", "acoustic_only"}

    # Coordinates farther than max_distance_meters
    dist_mismatch = engine.fuse(
        FusionRequest(
            events=[vis, aud],
            vision_context=ObservationContext(
                latitude=11.4000, longitude=76.7000, capture_timestamp=_T0
            ),
            audio_context=ObservationContext(
                latitude=11.4100, longitude=76.7100, recording_start_timestamp=_T0
            ),
        )
    )
    assert dist_mismatch.total_observations == 2
    assert set(dist_mismatch.relationship_counts.keys()) == {"visual_only", "acoustic_only"}


def test_missing_capture_metadata_vs_confirmed_shared_session() -> None:
    """Missing metadata never assumes simultaneity; confirmed shared session allows pairing."""
    engine = _make_engine()
    vis = _synth_event(
        modality=Modality.IMAGE, label="bird", confidence=0.80, model_name="yolo11n", source="v.jpg"
    )
    aud = _synth_event(
        modality=Modality.AUDIO,
        label="Bird",
        confidence=0.75,
        model_name="yamnet-tflite",
        source="a.wav",
        metadata={"start_sec": 0.0, "end_sec": 0.96},
    )

    unconfirmed = engine.fuse(FusionRequest(events=[vis, aud]))
    assert unconfirmed.total_observations == 2
    assert set(unconfirmed.relationship_counts.keys()) == {"visual_only", "acoustic_only"}
    assert any("capture_timestamp" in w or "recording_start_timestamp" in w for w in unconfirmed.warnings)

    confirmed = engine.fuse(
        FusionRequest(
            events=[vis, aud],
            context=ObservationContext(
                session_id="manual-session-1",
                user_confirmed_shared_session=True,
            ),
        )
    )
    assert confirmed.total_observations == 1
    assert confirmed.observations[0].evidence_relationship == "corroborating"
    assert confirmed.observations[0].spatial_context.spatial_match_status == "matched_confirmed_session"


def test_unrelated_co_occurring_vs_species_conflict() -> None:
    """Unrelated labels ('person' + 'Bird') are co_occurring, never conflicting; species mismatch conflicts."""
    engine = _make_engine()
    ctx = ObservationContext(user_confirmed_shared_session=True)

    person_vis = _synth_event(
        modality=Modality.IMAGE, label="person", confidence=0.90, model_name="yolo11n", source="v.jpg"
    )
    bird_aud = _synth_event(
        modality=Modality.AUDIO,
        label="Bird",
        confidence=0.82,
        model_name="yamnet-tflite",
        source="a.wav",
        metadata={"start_sec": 0.0, "end_sec": 0.96},
    )
    co_res = engine.fuse(FusionRequest(events=[person_vis, bird_aud], context=ctx))
    assert co_res.total_observations == 1
    assert co_res.observations[0].evidence_relationship == "co_occurring"
    assert "conflicting" not in co_res.relationship_counts

    sp_vis = _synth_event(
        modality=Modality.IMAGE,
        label="cat",
        species="Panthera tigris",
        confidence=0.85,
        model_name="species-v1",
        source="v.jpg",
        metadata={"subject_id": "subject-felid-1"},
    )
    sp_aud = _synth_event(
        modality=Modality.AUDIO,
        label="Roar",
        species="Panthera pardus",
        confidence=0.80,
        model_name="bio-a1",
        source="a.wav",
        metadata={"start_sec": 0.0, "end_sec": 2.0, "subject_id": "subject-felid-1"},
    )
    conflict_res = engine.fuse(FusionRequest(events=[sp_vis, sp_aud], context=ctx))
    assert conflict_res.observations[0].evidence_relationship == "conflicting"

    # Different species in the same location/time WITHOUT shared-subject evidence are co_occurring, not conflicting.
    deer_vis = _synth_event(
        modality=Modality.IMAGE,
        label="deer",
        species="Axis axis",
        confidence=0.86,
        model_name="speciesnet",
        source="cam.jpg",
    )
    peacock_aud = _synth_event(
        modality=Modality.AUDIO,
        label="Bird",
        species="Pavo cristatus",
        confidence=0.81,
        model_name="bio-a1",
        source="mic.wav",
        metadata={"start_sec": 0.0, "end_sec": 2.0},
    )
    diff_sp_res = engine.fuse(FusionRequest(events=[deer_vis, peacock_aud], context=ctx))
    assert diff_sp_res.observations[0].evidence_relationship == "co_occurring"
    assert "conflicting" not in diff_sp_res.relationship_counts


def test_single_modality_signal_baseline_duplicates_and_low_confidence() -> None:
    """Test visual_only, acoustic_only, signal_context_only, duplicates, and low_confidence."""
    engine = _make_engine()

    # Visual-only + duplicate removal + tracked video collapse
    dup_v1 = _synth_event(
        modality=Modality.VIDEO,
        label="bird",
        confidence=0.20,  # Below 0.25 min_model_score
        model_name="yolo11n",
        source="clip.mp4",
        metadata={"track_id": 1, "frame_index": 0, "frame_timestamp_sec": 0.0},
    )
    dup_v2 = _synth_event(
        modality=Modality.VIDEO,
        label="bird",
        confidence=0.22,
        model_name="yolo11n",
        source="clip.mp4",
        metadata={"track_id": 1, "frame_index": 1, "frame_timestamp_sec": 0.2},
    )
    vis_only = engine.fuse(FusionRequest(events=[dup_v1, dup_v2]))
    assert vis_only.total_observations == 1
    assert vis_only.observations[0].evidence_relationship == "visual_only"
    assert vis_only.observations[0].low_confidence_flag is True
    assert vis_only.observations[0].evidence_strength == "low_confidence"
    assert len(vis_only.observations[0].source_event_ids) == 2

    # Acoustic-only
    frog_only = engine.fuse(
        FusionRequest(
            events=[
                _synth_event(
                    modality=Modality.AUDIO,
                    label="Frog",
                    confidence=0.92,
                    model_name="yamnet-tflite",
                    source="pond.wav",
                    metadata={"start_sec": 0.0, "end_sec": 0.96},
                )
            ]
        )
    )
    assert frog_only.observations[0].evidence_relationship == "acoustic_only"

    # Signal-baseline active vs silent without classifier predictions
    sig_active = engine.fuse(
        FusionRequest(
            events=[],
            audio_signal_summary={
                "analysis_mode": "signal_baseline",
                "duration_sec": 5.0,
                "rms_mean": 0.05,
                "spectral_centroid_mean_hz": 2200.0,
                "is_silent": False,
            },
        )
    )
    assert sig_active.observations[0].evidence_relationship == "signal_context_only"

    sig_silent = engine.fuse(
        FusionRequest(
            events=[],
            audio_signal_summary={
                "analysis_mode": "signal_baseline",
                "duration_sec": 5.0,
                "rms_mean": 0.0,
                "spectral_centroid_mean_hz": 0.0,
                "is_silent": True,
            },
        )
    )
    assert sig_silent.observations[0].evidence_relationship == "insufficient_evidence"


def test_observation_context_requires_timezone_aware_timestamps() -> None:
    """Naive timestamps and unpaired lat/lon must be rejected by ObservationContext."""
    with pytest.raises(ValidationError):
        ObservationContext(capture_timestamp=datetime(2026, 12, 18, 10, 0, 0))

    with pytest.raises(ValidationError):
        ObservationContext(latitude=11.4)


def test_fusion_api_routes_validation_and_real_end_to_end_inference(tmp_path) -> None:
    """Verify /api/v1/fusion/events, /analyze validation, and real YOLO+YAMNet fusion."""
    settings = Settings(
        yolo_model_path=YOLO_WEIGHTS,
        yamnet_model_path=YAMNET_WEIGHTS,
        fusion_label_mapping_path=LABEL_MAPPING,
        sqlite_db_path=tmp_path / "fusion_test.db",
    )
    app = create_app(settings=settings)
    paths = app.openapi()["paths"]
    assert "/api/v1/fusion/analyze" in paths
    assert "/api/v1/fusion/events" in paths

    engine = get_fusion_engine(settings)
    assert engine is get_fusion_engine(settings)
    service = FusionService(settings=settings, fusion_engine=engine)

    # Empty upload rejection -> HTTP 400
    with pytest.raises(HTTPException) as no_media_exc:
        asyncio.run(analyze_and_fuse(service=service))
    assert no_media_exc.value.status_code == 400

    # Invalid context JSON -> HTTP 422
    with pytest.raises(HTTPException) as bad_ctx_exc:
        asyncio.run(analyze_and_fuse(context_json="{bad-json", service=service))
    assert bad_ctx_exc.value.status_code == 422

    # Event fusion endpoint directly
    ev_res = fuse_events(
        request=FusionRequest(
            events=[
                _synth_event(
                    modality=Modality.IMAGE,
                    label="bird",
                    confidence=0.77,
                    model_name="yolo11n",
                    source="synth.jpg",
                )
            ]
        ),
        service=service,
    )
    assert ev_res.observations[0].evidence_relationship == "visual_only"

    # Real end-to-end YOLO11n + YAMNet inference on separate CC0/CC-BY test media
    # combined under an explicit synthetic test session (not claimed as the same real event).
    if not (BIRD_IMAGE.is_file() and BIRD_AUDIO.is_file() and YOLO_WEIGHTS.is_file() and YAMNET_WEIGHTS.is_file()):
        pytest.skip("Real sample media or local model weights not present")

    img_upload = UploadFile(filename="bird_sample.jpg", file=io.BytesIO(BIRD_IMAGE.read_bytes()))
    aud_upload = UploadFile(filename="bird_chirping.wav", file=io.BytesIO(BIRD_AUDIO.read_bytes()))
    real_res = asyncio.run(
        analyze_and_fuse(
            image=img_upload,
            audio=aud_upload,
            session_id="synthetic-e2e-pipeline-test",
            sensor_zone="test-bench",
            capture_timestamp=_T0.isoformat(),
            recording_start_timestamp=_T0.isoformat(),
            user_confirmed_shared_session=True,
            service=service,
        )
    )
    assert real_res.total_observations >= 1
    assert any(obs.evidence_relationship == "corroborating" and obs.canonical_label == "bird" for obs in real_res.observations)
    assert real_res.audio_embedding_preserved is not None
    assert real_res.audio_embedding_preserved["embedding_dim"] == 1024
    assert len(real_res.audio_embedding_preserved["mean_embedding"]) == 1024
