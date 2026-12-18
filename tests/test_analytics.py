"""Phase 6A tests for embedding management, similarity, anomaly detection, clustering, and biodiversity."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.exceptions import InvalidMediaError
from backend.engines.anomaly_engine import AcousticAnomalyEngine
from backend.engines.clustering_engine import AcousticClusteringEngine
from backend.engines.embedding_engine import (
    EmbeddingEngine,
    extract_yamnet_embedding_records,
    validate_and_normalize_vector,
)
from backend.engines.similarity_engine import AcousticSimilarityEngine
from backend.main import create_app
from backend.schemas.analytics import (
    AnomalyDetectRequest,
    AnomalyTrainingRequest,
    BiodiversityRequest,
    ClusterRequest,
    EmbeddingRecord,
    SimilarityRequest,
)
from backend.schemas.detection import DetectionEvent, Location, Modality
from backend.services.biodiversity_service import BiodiversityService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YAMNET_MODEL = PROJECT_ROOT / "models" / "yamnet" / "yamnet.tflite"
AUDIO_DIR = PROJECT_ROOT / "sample_inputs" / "audio"
BIRDNET_AUDIO_DIR = PROJECT_ROOT / "sample_inputs" / "birdnet"


def _synth_unit_vec(dim: int = 1024, seed: int = 0, center: np.ndarray | None = None, spread: float = 0.05) -> list[float]:
    rng = np.random.default_rng(seed)
    if center is None:
        raw = rng.normal(0.0, 1.0, size=dim)
    else:
        raw = center + rng.normal(0.0, spread, size=dim)
    unit = raw / np.linalg.norm(raw)
    return [float(x) for x in unit.tolist()]


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = Settings.from_env()
    return base.model_copy(
        update={
            "sqlite_db_path": tmp_path / "test_analytics.db",
            "analytics_models_dir": tmp_path / "analytics_models",
            **overrides,
        }
    )


def test_embedding_validation_normalization_compatibility_and_storage(tmp_path: Path) -> None:
    """Validate finite checks, dimension/model compatibility, L2 normalization, and SQLite CRUD."""
    engine = EmbeddingEngine(tmp_path / "emb.db")

    # Reject NaN / Inf and zero vectors and bad dimensions
    with pytest.raises(InvalidMediaError):
        validate_and_normalize_vector([float("nan")] * 1024, model_name="yamnet-tflite")
    with pytest.raises(InvalidMediaError):
        validate_and_normalize_vector([0.0] * 1024, model_name="yamnet-tflite")
    with pytest.raises(InvalidMediaError):
        validate_and_normalize_vector([1.0] * 512, model_name="yamnet-tflite")

    # L2 normalization + persistence
    raw_vec = [3.0, 4.0] + [0.0] * 1022
    rec = EmbeddingRecord(
        embedding_id="emb-1",
        source="clip_a.wav",
        model_name="yamnet-tflite",
        model_version="1.0",
        embedding_dim=1024,
        vector=raw_vec,
        sensor_zone="zone-a",
        labels=["Bird"],
    )
    saved = engine.save_embedding(rec)
    assert saved.normalized is True
    assert math.isclose(float(np.linalg.norm(saved.vector)), 1.0, rel_tol=1e-5)
    fetched = engine.get_embedding("emb-1")
    assert fetched is not None and fetched.source == "clip_a.wav"

    # Reject incompatible model architectures or versions
    other_model = EmbeddingRecord(
        embedding_id="emb-other",
        source="clip_b.wav",
        model_name="other-audio-model",
        model_version="1.0",
        embedding_dim=1024,
        vector=_synth_unit_vec(1024, seed=2),
    )
    with pytest.raises(InvalidMediaError, match="Incompatible embedding models"):
        engine.ensure_compatible([saved, other_model])

    other_version = rec.model_copy(update={"embedding_id": "emb-v2", "model_version": "2.0"})
    with pytest.raises(InvalidMediaError, match="Mixed embedding model versions"):
        engine.ensure_compatible([saved, other_version])


def test_cosine_similarity_ranking_duplicates_and_empty_collection(tmp_path: Path) -> None:
    """Verify cosine ranking, duplicate/metadata filtering, and empty collection safety."""
    engine = EmbeddingEngine(tmp_path / "sim.db")
    sim_engine = AcousticSimilarityEngine(engine)

    # Empty reference store returns explicit empty status cleanly
    empty_res = sim_engine.search(
        SimilarityRequest(
            query_embedding=_synth_unit_vec(1024, seed=1),
            query_source="query.wav",
        )
    )
    assert empty_res.status == "empty_reference_collection"
    assert empty_res.matches == []

    base_a = np.zeros(1024, dtype=np.float64)
    base_a[0] = 1.0
    base_b = np.zeros(1024, dtype=np.float64)
    base_b[1] = 1.0

    rec_same_src = EmbeddingRecord(
        embedding_id="dup-src",
        source="target.wav",
        sensor_zone="north",
        vector=_synth_unit_vec(1024, seed=10, center=base_a, spread=0.01),
    )
    rec_close = EmbeddingRecord(
        embedding_id="match-close",
        source="bird_match.wav",
        sensor_zone="north",
        vector=_synth_unit_vec(1024, seed=11, center=base_a, spread=0.05),
        metadata={"habitat": "wetland"},
    )
    rec_far = EmbeddingRecord(
        embedding_id="match-far",
        source="other_sound.wav",
        sensor_zone="south",
        vector=_synth_unit_vec(1024, seed=12, center=base_b, spread=0.05),
        metadata={"habitat": "forest"},
    )
    engine.save_embeddings([rec_same_src, rec_close, rec_far])

    res = sim_engine.search(
        SimilarityRequest(
            query_embedding=base_a.tolist(),
            query_source="target.wav",
            exclude_same_source=True,
            top_k=5,
        )
    )
    assert res.status == "ok"
    assert [m.embedding_id for m in res.matches] == ["match-close", "match-far"]
    assert res.matches[0].similarity_score > res.matches[1].similarity_score

    # Metadata filter isolates only matching records
    filtered_res = sim_engine.search(
        SimilarityRequest(
            query_embedding=base_a.tolist(),
            query_source="target.wav",
            sensor_zone="south",
            metadata_filters={"habitat": "forest"},
        )
    )
    assert len(filtered_res.matches) == 1
    assert filtered_res.matches[0].embedding_id == "match-far"


def test_isolation_forest_insufficient_baseline_persistence_and_scoring(tmp_path: Path) -> None:
    """Test min sample threshold, demonstration labeling, joblib persistence, and outlier detection."""
    emb_engine = EmbeddingEngine(tmp_path / "anom.db")
    models_dir = tmp_path / "anomaly_models"
    anomaly_engine = AcousticAnomalyEngine(
        models_dir=models_dir,
        embedding_engine=emb_engine,
        min_required_samples=12,
        default_contamination=0.05,
        default_random_state=42,
    )

    # Detect before training -> explicit model_not_trained
    untrained = anomaly_engine.detect(
        AnomalyDetectRequest(
            baseline_name="demo_site",
            embeddings=[EmbeddingRecord(source="probe.wav", vector=_synth_unit_vec(1024, seed=99))],
        )
    )
    assert untrained.status == "model_not_trained"

    # Train with < min_required_samples -> explicit insufficient_baseline
    small_batch = [
        EmbeddingRecord(source=f"bg_{i}.wav", vector=_synth_unit_vec(1024, seed=i))
        for i in range(6)
    ]
    insuff = anomaly_engine.train_baseline(
        AnomalyTrainingRequest(baseline_name="demo_site", embeddings=small_batch)
    )
    assert insuff.status == "insufficient_baseline"
    assert insuff.sample_count == 6
    assert anomaly_engine.list_baselines() == []

    # Train valid synthetic demonstration baseline (dense band mimicking YAMNet ReLU activations)
    center = np.zeros(1024, dtype=np.float64)
    center[:256] = 1.0
    train_vecs = [
        EmbeddingRecord(
            source=f"ambient_{i}.wav",
            vector=_synth_unit_vec(1024, seed=100 + i, center=center, spread=0.005),
        )
        for i in range(16)
    ]
    trained = anomaly_engine.train_baseline(
        AnomalyTrainingRequest(
            baseline_name="demo_site",
            embeddings=train_vecs,
            is_demonstration=True,
            notes="Synthetic cluster baseline",
        )
    )
    assert trained.status == "trained"
    assert trained.is_demonstration is True
    assert trained.baseline_metadata is not None and trained.baseline_metadata.demonstration_only is True
    assert (models_dir / "demo_site.joblib").is_file()

    # Reload via a brand-new engine instance to confirm true persistence
    reloaded_engine = AcousticAnomalyEngine(
        models_dir=models_dir,
        embedding_engine=emb_engine,
        min_required_samples=12,
    )
    inlier = EmbeddingRecord(
        source="normal.wav",
        vector=_synth_unit_vec(1024, seed=500, center=center, spread=0.003),
    )
    outlier_center = np.zeros(1024, dtype=np.float64)
    outlier_center[512:768] = 1.0
    outlier = EmbeddingRecord(
        source="unusual.wav",
        vector=_synth_unit_vec(1024, seed=501, center=outlier_center, spread=0.003),
    )
    scored = reloaded_engine.detect(
        AnomalyDetectRequest(baseline_name="demo_site", embeddings=[inlier, outlier])
    )
    assert scored.status == "scored"
    assert scored.is_demonstration is True
    assert scored.items[0].is_anomaly is False
    assert scored.items[1].is_anomaly is True
    assert scored.items[1].anomaly_score > scored.items[0].anomaly_score


def test_dbscan_clustering_noise_and_separate_pca_projection(tmp_path: Path) -> None:
    """Verify cosine DBSCAN clusters + outlier noise (-1) + separate 2D PCA coordinates."""
    emb_engine = EmbeddingEngine(tmp_path / "clust.db")
    clust_engine = AcousticClusteringEngine(emb_engine, default_eps=0.25, default_min_samples=2)

    # Fewer than 2 points -> insufficient_data
    one_point = clust_engine.cluster(
        ClusterRequest(embeddings=[EmbeddingRecord(source="single.wav", vector=_synth_unit_vec(1024, seed=1))])
    )
    assert one_point.status == "insufficient_data"

    c1 = np.zeros(1024); c1[0] = 1.0
    c2 = np.zeros(1024); c2[1] = 1.0
    c_noise = np.zeros(1024); c_noise[900] = 1.0

    recs = [
        EmbeddingRecord(source="g1_a.wav", vector=_synth_unit_vec(1024, seed=1, center=c1, spread=0.005)),
        EmbeddingRecord(source="g1_b.wav", vector=_synth_unit_vec(1024, seed=2, center=c1, spread=0.005)),
        EmbeddingRecord(source="g1_c.wav", vector=_synth_unit_vec(1024, seed=3, center=c1, spread=0.005)),
        EmbeddingRecord(source="g2_a.wav", vector=_synth_unit_vec(1024, seed=4, center=c2, spread=0.005)),
        EmbeddingRecord(source="g2_b.wav", vector=_synth_unit_vec(1024, seed=5, center=c2, spread=0.005)),
        EmbeddingRecord(source="outlier.wav", vector=c_noise.tolist()),
    ]

    result = clust_engine.cluster(ClusterRequest(embeddings=recs, eps=0.25, min_samples=2, include_pca=True))
    assert result.status == "ok"
    assert result.cluster_count == 2
    assert result.noise_count == 1
    assert len(result.pca_explained_variance_ratio) == 2
    assert all(pt.pca_x is not None and pt.pca_y is not None for pt in result.points)
    outlier_pt = next(pt for pt in result.points if pt.source == "outlier.wav")
    assert outlier_pt.cluster_id == -1 and outlier_pt.is_noise is True
    assert sum(1 for pt in result.points if pt.is_representative) == 2


def test_biodiversity_richness_shannon_simpson_and_taxonomy_exclusions() -> None:
    """Verify exact Shannon/Gini-Simpson math, duplicate audio collapse, and unknown/family exclusion."""
    service = BiodiversityService()
    ts_morning = datetime(2025, 3, 15, 6, 15, 0, tzinfo=timezone.utc)
    ts_evening = datetime(2025, 3, 15, 18, 45, 0, tzinfo=timezone.utc)

    # Insufficient when only coarse, family-level, and unknown records exist
    coarse_only = service.compute(
        BiodiversityRequest(
            events=[
                DetectionEvent(modality=Modality.IMAGE, label="bird", species=None, confidence=0.8, source="cam1.jpg", model_name="yolo11n"),
                DetectionEvent(modality=Modality.IMAGE, label="felidae", species="Felidae", confidence=0.7, source="cam2.jpg", model_name="speciesnet", metadata={"taxon_rank": "family"}),
                DetectionEvent(modality=Modality.IMAGE, label="blank", species=None, confidence=0.9, source="cam3.jpg", model_name="speciesnet"),
            ]
        )
    )
    assert coarse_only.status == "insufficient_data"
    assert coarse_only.observed_species_richness == 0
    assert coarse_only.shannon_diversity_index is None
    assert coarse_only.simpson_diversity_index is None

    # Valid species + repeated acoustic windows from same recording + excluded non-species/family/unknown
    events = [
        # 2 confirmed sightings of Pavo cristatus (one audio clip with 3 repeated windows -> collapses to 1!)
        DetectionEvent(
            modality=Modality.AUDIO,
            label="Indian Peafowl",
            species="Pavo cristatus",
            confidence=0.89,
            source="dawn.wav",
            model_name="birdnet-v2.4",
            timestamp=ts_morning,
            location=Location(zone="zone-1"),
            metadata={"start_sec": 0.0, "end_sec": 3.0},
        ),
        DetectionEvent(
            modality=Modality.AUDIO,
            label="Indian Peafowl",
            species="Pavo cristatus",
            confidence=0.91,
            source="dawn.wav",
            model_name="birdnet-v2.4",
            timestamp=ts_morning,
            location=Location(zone="zone-1"),
            metadata={"start_sec": 3.0, "end_sec": 6.0},
        ),
        DetectionEvent(
            modality=Modality.IMAGE,
            label="indian peafowl",
            species="Pavo cristatus",
            confidence=0.94,
            source="cam1.jpg",
            model_name="speciesnet",
            timestamp=ts_morning,
            location=Location(zone="zone-1"),
        ),
        # 1 sighting of Panthera tigris
        DetectionEvent(
            modality=Modality.IMAGE,
            label="tiger",
            species="Panthera tigris",
            confidence=0.96,
            source="cam2.jpg",
            model_name="speciesnet",
            timestamp=ts_evening,
            location=Location(zone="zone-2"),
        ),
        # Excluded items: family rollup, BirdNET non-species Dog, unknown
        DetectionEvent(
            modality=Modality.IMAGE,
            label="bovidae",
            species="Bovidae",
            confidence=0.75,
            source="cam3.jpg",
            model_name="speciesnet",
            timestamp=ts_evening,
            metadata={"taxon_rank": "family"},
        ),
        DetectionEvent(
            modality=Modality.AUDIO,
            label="Dog",
            species=None,
            confidence=0.80,
            source="dawn.wav",
            model_name="birdnet-v2.4",
            timestamp=ts_morning,
            metadata={"is_species": False},
        ),
        DetectionEvent(
            modality=Modality.IMAGE,
            label="unknown",
            species=None,
            confidence=0.40,
            source="cam4.jpg",
            model_name="speciesnet",
            timestamp=ts_evening,
        ),
    ]

    summary = service.compute(BiodiversityRequest(events=events))
    assert summary.status == "ok"
    assert summary.diversity_source == "model_predicted"
    # Pavo cristatus count = 2 (dawn.wav collapsed from 2 windows to 1 + cam1.jpg), Panthera tigris = 1 (total N=3)
    assert summary.observed_species_richness == 2
    assert summary.species_records_evaluated == 3
    assert summary.species_counts == {"Pavo cristatus": 2, "Panthera tigris": 1}

    p1, p2 = 2.0 / 3.0, 1.0 / 3.0
    expected_shannon = -(p1 * math.log(p1) + p2 * math.log(p2))
    expected_dom = p1 * p1 + p2 * p2
    expected_gini_simpson = 1.0 - expected_dom
    assert summary.shannon_diversity_index == pytest.approx(expected_shannon, abs=1e-5)
    assert summary.simpson_dominance_d == pytest.approx(expected_dom, abs=1e-5)
    assert summary.simpson_diversity_index == pytest.approx(expected_gini_simpson, abs=1e-5)

    assert summary.uncertain_identification_stats["duplicate_audio_windows_collapsed"] == 1
    assert summary.uncertain_identification_stats["family_or_higher_excluded"] == 1
    assert summary.uncertain_identification_stats["unknown_or_uncertain_count"] == 1
    assert summary.temporal_activity_distribution == {"06": 3, "18": 3}
    assert summary.sensor_zone_activity_distribution == {"zone-1": 2, "zone-2": 1, "unknown_zone": 3}


@pytest.mark.skipif(
    not (YAMNET_MODEL.is_file() and AUDIO_DIR.is_dir()),
    reason="Local YAMNet weights or sample audio missing.",
)
def test_real_yamnet_embeddings_analytics_endpoints_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extract genuine 1024-D YAMNet embeddings offline and run live API similarity/clustering/validation."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    settings = _make_settings(tmp_path)
    emb_engine = EmbeddingEngine(settings.sqlite_db_path)

    sample_paths: list[Path] = sorted(AUDIO_DIR.glob("*.wav"))
    if BIRDNET_AUDIO_DIR.is_dir():
        sample_paths.extend(
            p for p in sorted(BIRDNET_AUDIO_DIR.iterdir()) if p.suffix.lower() in {".wav", ".mp3", ".flac"}
        )

    extracted: list[EmbeddingRecord] = []
    for path in sample_paths:
        recs = extract_yamnet_embedding_records(
            path,
            settings=settings,
            sensor_zone="birdnet-demo" if path.parent == BIRDNET_AUDIO_DIR else "audio-demo",
        )
        extracted.extend(recs)

    assert len(extracted) >= 4
    emb_engine.save_embeddings(extracted)

    app = create_app(settings=settings)
    with TestClient(app) as client:
        st_res = client.get("/api/v1/analytics/status")
        assert st_res.status_code == 200
        st = st_res.json()
        assert st["stored_embeddings_count"] == len(extracted)
        assert st["libraries"]["scikit-learn"] != "missing"

        # Query real bird recording against remaining stored recordings
        query_rec = next((r for r in extracted if "bird" in r.source or "peafowl" in r.source), extracted[0])
        sim_res = client.post(
            "/api/v1/analytics/similarity",
            json={
                "query_embedding_id": query_rec.embedding_id,
                "top_k": 3,
                "exclude_same_source": True,
            },
        )
        assert sim_res.status_code == 200, sim_res.text
        sim_body = sim_res.json()
        assert sim_body["status"] == "ok"
        assert sim_body["reference_count"] == len(extracted) - 1
        assert len(sim_body["matches"]) >= 1

        # Cluster real extracted YAMNet embeddings
        cl_res = client.post(
            "/api/v1/analytics/cluster",
            json={"eps": 0.40, "min_samples": 2, "include_pca": True},
        )
        assert cl_res.status_code == 200, cl_res.text
        cl_body = cl_res.json()
        assert cl_body["status"] == "ok"
        assert cl_body["total_points"] == len(extracted)
        assert len(cl_body["points"]) == len(extracted)

        # Biodiversity endpoint + API validation on invalid vector
        bio_res = client.post(
            "/api/v1/analytics/biodiversity",
            json={
                "events": [
                    {
                        "modality": "audio",
                        "label": "Indian Peafowl",
                        "species": "Pavo cristatus",
                        "confidence": 0.89,
                        "source": "indian_peafowl.wav",
                        "model_name": "birdnet-v2.4",
                    }
                ]
            },
        )
        assert bio_res.status_code == 200
        assert bio_res.json()["observed_species_richness"] == 1

        bad_sim = client.post(
            "/api/v1/analytics/similarity",
            json={"query_embedding": [1.0, 2.0, 3.0], "model_name": "yamnet-tflite"},
        )
        assert bad_sim.status_code == 400
