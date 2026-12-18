"""Orchestration service for Phase 6A ML analytics and biodiversity metrics."""

from __future__ import annotations

import importlib.metadata as md
from pathlib import Path

from backend.core.config import Settings, get_settings
from backend.engines.anomaly_engine import AcousticAnomalyEngine
from backend.engines.clustering_engine import AcousticClusteringEngine
from backend.engines.embedding_engine import EmbeddingEngine
from backend.engines.similarity_engine import AcousticSimilarityEngine
from backend.schemas.analytics import (
    AnalyticsStatus,
    AnomalyDetectRequest,
    AnomalyResult,
    AnomalyTrainingRequest,
    BiodiversityRequest,
    BiodiversitySummary,
    ClusterRequest,
    ClusterResult,
    EmbeddingRecord,
    SimilarityRequest,
    SimilarityResult,
)
from backend.services.biodiversity_service import BiodiversityService


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("scikit-learn", "numpy", "scipy", "joblib"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = "missing"
    return versions


class AnalyticsService:
    """Coordinates SQLite embedding management, similarity search, anomaly, clustering, and biodiversity."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedding_engine = EmbeddingEngine(self.settings.sqlite_db_path)
        self.similarity_engine = AcousticSimilarityEngine(self.embedding_engine)
        self.anomaly_engine = AcousticAnomalyEngine(
            models_dir=self.settings.analytics_models_dir,
            embedding_engine=self.embedding_engine,
            min_required_samples=self.settings.analytics_min_anomaly_samples,
            default_contamination=self.settings.analytics_anomaly_contamination,
            default_random_state=self.settings.analytics_anomaly_random_state,
        )
        self.clustering_engine = AcousticClusteringEngine(
            self.embedding_engine,
            default_eps=self.settings.analytics_cluster_eps,
            default_min_samples=self.settings.analytics_cluster_min_samples,
        )
        self.biodiversity_service = BiodiversityService()

    def get_status(self) -> AnalyticsStatus:
        """Report installed ML runtimes, stored embedding counts, and persisted baselines."""
        counts_by_model = self.embedding_engine.count_by_model()
        total_stored = sum(counts_by_model.values())
        return AnalyticsStatus(
            offline_only=True,
            libraries=_package_versions(),
            stored_embeddings_count=total_stored,
            embedding_models_present=counts_by_model,
            persisted_anomaly_baselines=self.anomaly_engine.list_baselines(),
            config={
                "min_anomaly_samples": self.settings.analytics_min_anomaly_samples,
                "anomaly_contamination": self.settings.analytics_anomaly_contamination,
                "anomaly_random_state": self.settings.analytics_anomaly_random_state,
                "cluster_eps": self.settings.analytics_cluster_eps,
                "cluster_min_samples": self.settings.analytics_cluster_min_samples,
            },
        )

    def store_embeddings(self, records: list[EmbeddingRecord]) -> list[EmbeddingRecord]:
        """Validate, normalize, and store acoustic embeddings in SQLite."""
        return self.embedding_engine.save_embeddings(records)

    def similarity_search(self, request: SimilarityRequest) -> SimilarityResult:
        """Run cosine similarity search over normalized reference embeddings."""
        return self.similarity_engine.search(request)

    def train_anomaly_baseline(self, request: AnomalyTrainingRequest) -> AnomalyResult:
        """Train and persist an Isolation Forest acoustic baseline."""
        return self.anomaly_engine.train_baseline(request)

    def detect_anomalies(self, request: AnomalyDetectRequest) -> AnomalyResult:
        """Score embeddings using a previously trained and persisted Isolation Forest baseline."""
        return self.anomaly_engine.detect(request)

    def cluster_embeddings(self, request: ClusterRequest) -> ClusterResult:
        """Cluster normalized acoustic embeddings using DBSCAN and project 2D PCA for UI."""
        return self.clustering_engine.cluster(request)

    def compute_biodiversity(self, request: BiodiversityRequest) -> BiodiversitySummary:
        """Compute ecological diversity indices and spatio-temporal activity summaries."""
        return self.biodiversity_service.compute(request)
