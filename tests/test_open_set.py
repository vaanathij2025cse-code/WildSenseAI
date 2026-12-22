"""Deterministic unit tests for the BioNovel Discovery Engine (open-set recognition)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from backend.core.config import Settings
from backend.core.database import get_db_connection, init_database
from backend.core.exceptions import InvalidMediaError
from backend.engines.open_set_engine import (
    BioNovelOpenSetEngine,
    ReferenceIndexManager,
    ReferenceIndexSnapshot,
)
from backend.schemas.analytics import AnomalyItem, AnomalyResult, EmbeddingRecord
from backend.schemas.audio import AcousticFeatures, BirdNetPredictionItem
from backend.schemas.dataset import DatasetSample
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.discovery import DiscoveryPolicyConfig
from backend.schemas.fusion import (
    FusedObservation,
    FusionResponse,
    SpatialContext,
    TimeInterval,
)
from backend.schemas.wildlife import SpeciesCandidate, WildlifeDetection


def _unit_vec(dim: int = 1024, seed: int = 1, axis: int | None = None) -> list[float]:
    if axis is not None:
        arr = np.zeros(dim, dtype=np.float64)
        arr[axis % dim] = 1.0
        return arr.tolist()
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=dim)
    return (raw / np.linalg.norm(raw)).tolist()


def _audio_features(*, is_silent: bool = False, rms_mean: float = 0.05, duration: float = 4.0) -> AcousticFeatures:
    return AcousticFeatures(
        duration_sec=duration,
        rms_mean=0.0 if is_silent else rms_mean,
        rms_max=0.0 if is_silent else rms_mean * 2.0,
        zcr_mean=0.05,
        zcr_max=0.1,
        spectral_centroid_mean_hz=1200.0,
        spectral_centroid_max_hz=2400.0,
        mfcc_mean=[0.0] * 13,
        mfcc_std=[0.1] * 13,
        mel_band_means_db=[-20.0] * 40,
        mel_db_min=-60.0,
        mel_db_max=-5.0,
        mel_db_mean=-25.0,
        n_mfcc=13,
        n_mels=40,
        is_silent=is_silent,
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env().model_copy(
        update={
            "sqlite_db_path": tmp_path / "bionovel_test.db",
            "analytics_models_dir": tmp_path / "analytics_models",
            "datasets_dir": tmp_path / "datasets",
        }
    )


def _build_reference_snapshot(tmp_path: Path) -> ReferenceIndexSnapshot:
    cfg = _settings(tmp_path)
    mgr = ReferenceIndexManager(cfg.sqlite_db_path)
    samples = [
        DatasetSample(
            sample_id="ref-peafowl-1",
            row_number=1,
            modality="audio",
            relative_path="pilot/peafowl.wav",
            source_dataset="Wikimedia",
            source_record_id="peafowl.wav",
            source_url="https://example.org/peafowl",
            license="CC BY 4.0",
            common_name="indian peafowl",
            scientific_name="Pavo cristatus",
            taxon_rank="species",
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="grp-1",
            evaluation_group="known",
            split="reference",
            sha256="hash-peafowl-1",
        ),
        DatasetSample(
            sample_id="ref-giraffe-1",
            row_number=2,
            modality="image",
            relative_path="pilot/giraffe.jpg",
            source_dataset="Snapshot Serengeti S1",
            source_record_id="giraffe.jpg",
            source_url="https://example.org/giraffe",
            license="CDLA-Permissive-1.0",
            common_name="giraffe",
            scientific_name="Giraffa camelopardalis",
            taxon_rank="species",
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="grp-2",
            evaluation_group="known",
            split="reference",
            sha256="hash-giraffe-1",
        ),
    ]
    precomputed = {"ref-peafowl-1": _unit_vec(1024, axis=0)}
    snap, _ = mgr.build_from_samples(
        samples,
        settings=cfg,
        dataset_revision=1,
        manifest_path="pilot/manifest.jsonl",
        held_out_species=["Equus quagga"],
        precomputed_audio_vectors=precomputed,
    )
    assert snap is not None
    return snap


def test_known_species_audio_and_image(tmp_path: Path) -> None:
    snap = _build_reference_snapshot(tmp_path)
    engine = BioNovelOpenSetEngine()

    # Audio-only known species
    res_aud = engine.evaluate_observation(
        source="query_peafowl.wav",
        modalities_present=["audio"],
        birdnet_predictions=[
            BirdNetPredictionItem(
                common_name="Indian Peafowl",
                scientific_name="Pavo cristatus",
                confidence=0.92,
                start_sec=0.0,
                end_sec=3.0,
                window_index=0,
                is_species=True,
                raw_label="Pavo cristatus_Indian Peafowl",
            )
        ],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(
            source="query_peafowl.wav",
            vector=_unit_vec(1024, axis=0),
        ),
        reference_snapshot=snap,
    )
    assert res_aud.decision_category == "known_species"
    assert res_aud.supported_taxonomic_rank == "species"
    assert res_aud.candidate_species[0].scientific_name == "Pavo cristatus"
    assert res_aud.reference_similarity.status == "computed"
    assert math.isclose(res_aud.reference_similarity.max_cosine_similarity or 0.0, 1.0, rel_tol=1e-4)
    assert res_aud.calibration_status.status == "uncalibrated"
    assert res_aud.calibration_status.scientific_performance_established is False

    # Image-only known species (visual embedding similarity explicitly unavailable)
    res_img = engine.evaluate_observation(
        source="query_giraffe.jpg",
        modalities_present=["image"],
        wildlife_detections=[
            WildlifeDetection(
                detection_index=0,
                category="1",
                detector_label="animal",
                detector_confidence=0.95,
                common_name="giraffe",
                scientific_name="Giraffa camelopardalis",
                taxon_rank="species",
                classification_confidence=0.96,
                is_uncertain_or_unknown=False,
            )
        ],
        image_quality={"valid": True, "width": 640, "height": 480},
        reference_snapshot=snap,
    )
    assert res_img.decision_category == "known_species"
    assert res_img.reference_similarity.visual_embedding_status == "unavailable_no_extractor"
    assert "image" in res_img.modality_availability.modalities_analyzed
    assert "audio" in res_img.modality_availability.missing_modalities


def test_environmental_noise_and_never_suppress_uncertain_bio(tmp_path: Path) -> None:
    snap = _build_reference_snapshot(tmp_path)
    engine = BioNovelOpenSetEngine()

    # Clear environmental noise
    noise_res = engine.evaluate_observation(
        source="rain.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Rain",
                species=None,
                confidence=0.94,
                source="rain.wav",
                model_name="yamnet-tflite",
            )
        ],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(source="rain.wav", vector=_unit_vec(1024, axis=5)),
        reference_snapshot=snap,
    )
    assert noise_res.decision_category == "environmental_noise"
    assert noise_res.environmental_evidence.has_environmental_evidence is True

    # Weak biological call + environmental sound must NOT be discarded as environmental_noise
    uncertain_bio = engine.evaluate_observation(
        source="faint_call_in_rain.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Rain",
                species=None,
                confidence=0.72,
                source="faint_call_in_rain.wav",
                model_name="yamnet-tflite",
            ),
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Bird",
                species=None,
                confidence=0.25,
                source="faint_call_in_rain.wav",
                model_name="yamnet-tflite",
            ),
        ],
        audio_summary_features=_audio_features(),
        reference_snapshot=snap,
    )
    assert uncertain_bio.decision_category == "ambiguous"


def test_strong_biological_novelty_and_held_out_reference_novelty(tmp_path: Path) -> None:
    snap = _build_reference_snapshot(tmp_path)
    engine = BioNovelOpenSetEngine()

    # Acoustic biological novelty: orthogonal embedding (cos ~ 0.0 < 0.60) + credible biological sound
    bio_nov = engine.evaluate_observation(
        source="unfamiliar_call.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Wild animals",
                species=None,
                confidence=0.88,
                source="unfamiliar_call.wav",
                model_name="yamnet-tflite",
            )
        ],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(source="unfamiliar_call.wav", vector=_unit_vec(1024, axis=99)),
        anomaly_result=AnomalyResult(
            status="scored",
            baseline_name="bionovel_reference",
            sample_count=19,
            min_required_samples=12,
            items=[
                AnomalyItem(
                    embedding_id="e1",
                    source="unfamiliar_call.wav",
                    decision_score=-0.12,
                    anomaly_score=0.72,
                    is_anomaly=True,
                )
            ],
            anomaly_count=1,
        ),
        reference_snapshot=snap,
    )
    assert bio_nov.decision_category == "potentially_unfamiliar_biology"
    assert bio_nov.novelty_indicators.acoustic_embedding_novelty is True
    assert bio_nov.novelty_indicators.is_globally_unknown_claimed is False
    assert math.isclose(bio_nov.novelty_indicators.reference_novelty_score or 0.0, 1.0, rel_tol=1e-4)

    # Anomaly alone WITHOUT biological evidence must NOT trigger potentially_unfamiliar_biology
    outlier_only = engine.evaluate_observation(
        source="weird_artefact.wav",
        modalities_present=["audio"],
        audio_predictions=[],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(source="weird_artefact.wav", vector=_unit_vec(1024, axis=123)),
        anomaly_result=AnomalyResult(
            status="scored",
            baseline_name="bionovel_reference",
            sample_count=19,
            min_required_samples=12,
            items=[
                AnomalyItem(
                    embedding_id="e2",
                    source="weird_artefact.wav",
                    decision_score=-0.20,
                    anomaly_score=0.85,
                    is_anomaly=True,
                )
            ],
            anomaly_count=1,
        ),
        reference_snapshot=snap,
    )
    assert outlier_only.decision_category == "ambiguous"

    # Held-out visual species (Equus quagga excluded from reference)
    zebra_res = engine.evaluate_observation(
        source="zebra.jpg",
        modalities_present=["image"],
        wildlife_detections=[
            WildlifeDetection(
                detection_index=0,
                category="1",
                detector_label="animal",
                detector_confidence=0.97,
                common_name="plains zebra",
                scientific_name="Equus quagga",
                taxon_rank="species",
                classification_confidence=0.96,
                is_uncertain_or_unknown=False,
            )
        ],
        image_quality={"valid": True, "width": 640, "height": 480},
        reference_snapshot=snap,
    )
    assert zebra_res.decision_category == "potentially_unfamiliar_biology"
    assert zebra_res.novelty_indicators.reference_taxonomic_novelty is True
    assert zebra_res.novelty_indicators.novelty_basis == "reference_taxonomic_holdout"
    assert zebra_res.novelty_indicators.is_globally_unknown_claimed is False


def test_abstention_cases_low_conf_family_conflict_missing_empty_and_incompatible(tmp_path: Path) -> None:
    snap = _build_reference_snapshot(tmp_path)
    engine = BioNovelOpenSetEngine()

    # 1. Low confidence ambiguity
    low_conf = engine.evaluate_observation(
        source="low.jpg",
        modalities_present=["image"],
        wildlife_detections=[
            WildlifeDetection(
                detection_index=0,
                category="1",
                detector_label="animal",
                detector_confidence=0.22,
                common_name="impala",
                scientific_name="Aepyceros melampus",
                taxon_rank="species",
                classification_confidence=0.21,
                is_uncertain_or_unknown=True,
            )
        ],
        reference_snapshot=snap,
    )
    assert low_conf.decision_category == "ambiguous"

    # 2. Family-level taxonomy must NEVER become known_species
    fam_res = engine.evaluate_observation(
        source="bovid.jpg",
        modalities_present=["image"],
        wildlife_detections=[
            WildlifeDetection(
                detection_index=0,
                category="1",
                detector_label="animal",
                detector_confidence=0.94,
                common_name="bovidae family",
                scientific_name="Bovidae",
                taxon_rank="family",
                classification_confidence=0.91,
                is_uncertain_or_unknown=True,
                top_k_candidates=[
                    SpeciesCandidate(
                        raw_label="uuid;mammalia;artiodactyla;bovidae;;;bovidae family",
                        common_name="bovidae family",
                        scientific_name="Bovidae",
                        taxon_rank="family",
                        confidence=0.91,
                        is_confirmed_species=False,
                    )
                ],
            )
        ],
        reference_snapshot=snap,
    )
    assert fam_res.decision_category == "ambiguous"
    assert fam_res.supported_taxonomic_rank == "family"

    # 3. High confidence conflicting evidence
    conflict = engine.evaluate_observation(
        source="conflict",
        modalities_present=["image", "audio"],
        vision_detections=[
            DetectionEvent(
                modality=Modality.IMAGE,
                label="giraffe",
                species="Giraffa camelopardalis",
                confidence=0.93,
                source="conflict.jpg",
                model_name="speciesnet-v4.0.3a",
                metadata={"taxon_rank": "species"},
            )
        ],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Indian Peafowl",
                species="Pavo cristatus",
                confidence=0.90,
                source="conflict.wav",
                model_name="birdnet-v2.4",
                metadata={"taxon_rank": "species"},
            )
        ],
        fusion_response=FusionResponse(
            total_input_events=2,
            total_observations=1,
            observations=[
                FusedObservation(
                    canonical_label="giraffe",
                    species="Giraffa camelopardalis",
                    observation_interval=TimeInterval(),
                    spatial_context=SpatialContext(),
                    evidence_relationship="conflicting",
                    evidence_strength="weak",
                    reasoning_summary="Conflicting species",
                )
            ],
        ),
        reference_snapshot=snap,
    )
    assert conflict.decision_category == "ambiguous"
    assert len(conflict.contradicting_evidence) >= 1

    # 4. No reference index & Empty reference index
    no_ref = engine.evaluate_observation(
        source="bio.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Bird",
                species=None,
                confidence=0.90,
                source="bio.wav",
                model_name="yamnet-tflite",
            )
        ],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(source="bio.wav", vector=_unit_vec(1024, axis=99)),
        reference_snapshot=None,
    )
    assert no_ref.decision_category == "ambiguous"
    assert no_ref.reference_similarity.status == "missing_reference"

    empty_snap = ReferenceIndexSnapshot(
        metadata=snap.metadata.model_copy(update={"total_entries": 0}),
        entries=[],
        acoustic_vectors=[],
        known_species_lower=frozenset(),
        visual_species_lower=frozenset(),
        acoustic_species_lower=frozenset(),
    )
    empty_ref = engine.evaluate_observation(
        source="bio.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Bird",
                species=None,
                confidence=0.90,
                source="bio.wav",
                model_name="yamnet-tflite",
            )
        ],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(source="bio.wav", vector=_unit_vec(1024, axis=99)),
        reference_snapshot=empty_snap,
    )
    assert empty_ref.decision_category == "ambiguous"
    assert empty_ref.reference_similarity.status == "empty_reference"

    # 5. Incompatible embedding model
    incompat = engine.evaluate_observation(
        source="other_model.wav",
        modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Bird",
                species=None,
                confidence=0.90,
                source="other_model.wav",
                model_name="other-audio-encoder",
            )
        ],
        audio_summary_features=_audio_features(),
        audio_embedding=EmbeddingRecord(
            source="other_model.wav",
            model_name="other-audio-encoder",
            model_version="2.0",
            embedding_dim=512,
            vector=_unit_vec(512, seed=7),
        ),
        reference_snapshot=snap,
    )
    assert incompat.decision_category == "ambiguous"
    assert incompat.reference_similarity.status == "incompatible_embedding_model"


def test_reference_excludes_duplicates_splits_and_held_out_zebra(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    mgr = ReferenceIndexManager(cfg.sqlite_db_path)
    samples = [
        # Valid reference audio
        DatasetSample(
            sample_id="ref-1",
            row_number=1,
            modality="audio",
            relative_path="a.wav",
            source_dataset="ESC-50",
            source_record_id="a.wav",
            source_url="https://example.org/a",
            license="CC0",
            common_name=None,
            scientific_name=None,
            taxon_rank=None,
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="g1",
            evaluation_group="other",
            split="reference",
            sha256="same-hash",
        ),
        # Duplicate hash in reference -> must be rejected
        DatasetSample(
            sample_id="ref-dup",
            row_number=2,
            modality="audio",
            relative_path="b.wav",
            source_dataset="ESC-50",
            source_record_id="b.wav",
            source_url="https://example.org/b",
            license="CC0",
            common_name=None,
            scientific_name=None,
            taxon_rank=None,
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="g2",
            evaluation_group="other",
            split="reference",
            sha256="same-hash",
        ),
        # Held-out zebra even if mistakenly tagged reference -> must be excluded
        DatasetSample(
            sample_id="zebra-mistagged",
            row_number=3,
            modality="image",
            relative_path="z.jpg",
            source_dataset="Serengeti",
            source_record_id="z.jpg",
            source_url="https://example.org/z",
            license="CDLA",
            common_name="plains zebra",
            scientific_name="Equus quagga",
            taxon_rank="species",
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="g3",
            evaluation_group="held_out",
            split="reference",
            sha256="hash-z",
        ),
        # Calibration & test rows -> must be excluded
        DatasetSample(
            sample_id="cal-1",
            row_number=4,
            modality="image",
            relative_path="cal.jpg",
            source_dataset="Serengeti",
            source_record_id="cal.jpg",
            source_url="https://example.org/c",
            license="CDLA",
            common_name="giraffe",
            scientific_name="Giraffa camelopardalis",
            taxon_rank="species",
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="g4",
            evaluation_group="known",
            split="calibration",
            sha256="hash-cal",
        ),
        DatasetSample(
            sample_id="test-1",
            row_number=5,
            modality="image",
            relative_path="test.jpg",
            source_dataset="Serengeti",
            source_record_id="test.jpg",
            source_url="https://example.org/t",
            license="CDLA",
            common_name="impala",
            scientific_name="Aepyceros melampus",
            taxon_rank="species",
            capture_timestamp=None,
            latitude=None,
            longitude=None,
            habitat=None,
            biological_label="biological",
            recording_group="g5",
            evaluation_group="known",
            split="test",
            sha256="hash-test",
        ),
    ]
    snap, _ = mgr.build_from_samples(
        samples,
        settings=cfg,
        dataset_revision=1,
        manifest_path="pilot/manifest.jsonl",
        held_out_species=["Equus quagga"],
        precomputed_audio_vectors={"ref-1": _unit_vec(1024, axis=0)},
    )
    assert snap is not None
    assert snap.metadata.total_entries == 1
    assert snap.metadata.rejected_duplicates == 1
    assert snap.metadata.excluded_held_out == 1
    assert snap.metadata.excluded_non_reference == 2
    assert "Equus quagga" not in snap.metadata.known_species


def test_invalid_coordinates_and_persistence_compatibility(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    init_database(cfg.sqlite_db_path)

    # Confirm all BioNovel tables coexist cleanly in the single SQLite DB
    with get_db_connection(cfg.sqlite_db_path) as conn:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    assert {
        "observations",
        "acoustic_embeddings",
        "dataset_catalog",
        "dataset_samples",
        "bionovel_reference_meta",
        "bionovel_reference_index",
    } <= tables

    engine = BioNovelOpenSetEngine(
        DiscoveryPolicyConfig(calibration_status="uncalibrated", policy_version="provisional-uncalibrated-v1")
    )
    with pytest.raises(InvalidMediaError):
        engine.evaluate_observation(
            source="bad_coords.wav",
            ecological_context={"latitude": 95.0, "longitude": 76.0},
        )
    with pytest.raises(InvalidMediaError):
        engine.evaluate_observation(
            source="unpaired_coords.wav",
            ecological_context={"latitude": 11.4, "longitude": None},
        )
