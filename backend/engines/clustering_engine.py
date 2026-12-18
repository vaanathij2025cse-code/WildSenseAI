"""Unsupervised DBSCAN acoustic clustering + separate 2D PCA visualization projection."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

from backend.engines.embedding_engine import EmbeddingEngine
from backend.schemas.analytics import (
    ClusterPoint,
    ClusterRequest,
    ClusterResult,
    ClusterSummary,
)


class AcousticClusteringEngine:
    """Groups acoustic embeddings in high-D cosine space and projects separately to 2D via PCA."""

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        *,
        default_eps: float = 0.35,
        default_min_samples: int = 2,
    ) -> None:
        self.embedding_engine = embedding_engine
        self.default_eps = default_eps
        self.default_min_samples = default_min_samples

    def cluster(self, request: ClusterRequest) -> ClusterResult:
        """Cluster normalized embeddings via cosine DBSCAN; compute PCA 2D coordinates separately."""
        eps = self.default_eps if request.eps is None else request.eps
        min_samples = self.default_min_samples if request.min_samples is None else request.min_samples

        records = (
            list(request.embeddings)
            if request.embeddings is not None
            else self.embedding_engine.list_embeddings(
                model_name=request.model_name,
                model_version=request.model_version,
            )
        )

        if len(records) < 2:
            return ClusterResult(
                status="insufficient_data",
                eps=eps,
                min_samples=min_samples,
                model_name=request.model_name,
                total_points=len(records),
                cluster_count=0,
                noise_count=len(records),
                clusters=[],
                points=[
                    ClusterPoint(
                        embedding_id=r.embedding_id,
                        source=r.source,
                        observation_id=r.observation_id,
                        cluster_id=-1,
                        is_noise=True,
                        is_representative=False,
                        pca_x=0.0 if request.include_pca else None,
                        pca_y=0.0 if request.include_pca else None,
                        sensor_zone=r.sensor_zone,
                        labels=r.labels,
                    )
                    for r in records
                ],
                warnings=["At least 2 compatible embeddings are required for clustering."],
            )

        model_name, _, _, matrix = self.embedding_engine.ensure_compatible(
            records,
            expected_model_name=request.model_name,
            expected_model_version=request.model_version,
        )

        # DBSCAN runs strictly in L2-normalized high-dimensional cosine space.
        dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        cluster_labels = dbscan.fit_predict(matrix)

        # Separate 2D PCA projection for frontend scatter rendering only.
        pca_coords: list[tuple[float | None, float | None]] = [(None, None)] * len(records)
        explained_variance: list[float] = []
        if request.include_pca:
            n_components = min(2, int(matrix.shape[0]), int(matrix.shape[1]))
            pca = PCA(n_components=n_components, random_state=42)
            projected = pca.fit_transform(matrix)
            explained_variance = [round(float(v), 6) for v in pca.explained_variance_ratio_.tolist()]
            pca_coords = [
                (
                    round(float(projected[i, 0]), 6),
                    round(float(projected[i, 1]), 6) if n_components >= 2 else 0.0,
                )
                for i in range(len(records))
            ]

        unique_cluster_ids = sorted(int(cid) for cid in set(cluster_labels.tolist()) if int(cid) >= 0)
        representative_indices: set[int] = set()
        cluster_summaries: list[ClusterSummary] = []

        for cid in unique_cluster_ids:
            member_indices = [idx for idx, label in enumerate(cluster_labels) if int(label) == cid]
            member_vecs = matrix[member_indices]
            centroid = np.mean(member_vecs, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-12:
                centroid = centroid / c_norm

            cos_to_centroid = member_vecs @ centroid
            best_local_idx = int(np.argmax(cos_to_centroid))
            rep_idx = member_indices[best_local_idx]
            representative_indices.add(rep_idx)

            if len(member_indices) > 1:
                sim_matrix = np.clip(member_vecs @ member_vecs.T, -1.0, 1.0)
                triu_i, triu_j = np.triu_indices(len(member_indices), k=1)
                mean_intra_sim = float(np.mean(sim_matrix[triu_i, triu_j]))
            else:
                mean_intra_sim = 1.0

            cluster_summaries.append(
                ClusterSummary(
                    cluster_id=cid,
                    size=len(member_indices),
                    representative_embedding_id=records[rep_idx].embedding_id,
                    representative_source=records[rep_idx].source,
                    mean_intra_cosine_similarity=round(mean_intra_sim, 6),
                    sources=[records[i].source for i in member_indices],
                )
            )

        points: list[ClusterPoint] = []
        noise_count = 0
        for idx, rec in enumerate(records):
            cid = int(cluster_labels[idx])
            is_noise = cid == -1
            if is_noise:
                noise_count += 1
            px, py = pca_coords[idx]
            points.append(
                ClusterPoint(
                    embedding_id=rec.embedding_id,
                    source=rec.source,
                    observation_id=rec.observation_id,
                    cluster_id=cid,
                    is_noise=is_noise,
                    is_representative=(idx in representative_indices),
                    pca_x=px,
                    pca_y=py,
                    sensor_zone=rec.sensor_zone,
                    labels=rec.labels,
                )
            )

        warnings: list[str] = []
        if not cluster_summaries:
            warnings.append(
                "All points were classified as DBSCAN noise (-1) at the current eps/min_samples settings."
            )

        return ClusterResult(
            status="ok",
            eps=eps,
            min_samples=min_samples,
            model_name=model_name,
            total_points=len(records),
            cluster_count=len(cluster_summaries),
            noise_count=noise_count,
            clusters=cluster_summaries,
            points=points,
            pca_explained_variance_ratio=explained_variance,
            warnings=warnings,
        )
