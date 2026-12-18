"""Offline cosine similarity search over normalized acoustic embeddings."""

from __future__ import annotations

import numpy as np

from backend.core.exceptions import InvalidMediaError
from backend.engines.embedding_engine import EmbeddingEngine, YAMNET_EMBEDDING_DIM
from backend.schemas.analytics import (
    EmbeddingRecord,
    SimilarityMatch,
    SimilarityRequest,
    SimilarityResult,
)


class AcousticSimilarityEngine:
    """Performs cosine similarity retrieval over historical or caller-supplied embeddings."""

    def __init__(self, embedding_engine: EmbeddingEngine) -> None:
        self.embedding_engine = embedding_engine

    def search(self, request: SimilarityRequest) -> SimilarityResult:
        """Rank top-k reference embeddings by cosine similarity to a validated query vector."""
        query_rec: EmbeddingRecord | None = None
        query_source = request.query_source
        query_id = request.query_embedding_id

        if isinstance(request.query_embedding, EmbeddingRecord):
            query_rec, _ = self.embedding_engine.normalize_record(request.query_embedding)
            query_source = query_source or query_rec.source
            query_id = query_id or query_rec.embedding_id
        elif isinstance(request.query_embedding, list):
            inferred_dim = len(request.query_embedding)
            expected_dim = (
                YAMNET_EMBEDDING_DIM
                if request.model_name.strip().lower() == "yamnet-tflite"
                else inferred_dim
            )
            query_rec, _ = self.embedding_engine.normalize_record(
                EmbeddingRecord(
                    source=query_source or "query",
                    model_name=request.model_name,
                    model_version=request.model_version or "1.0",
                    embedding_dim=expected_dim,
                    vector=request.query_embedding,
                )
            )
            query_id = query_id or query_rec.embedding_id
        elif request.query_embedding_id:
            stored = self.embedding_engine.get_embedding(request.query_embedding_id)
            if stored is None:
                raise InvalidMediaError(
                    f"Query embedding_id '{request.query_embedding_id}' was not found in the embedding store."
                )
            query_rec, _ = self.embedding_engine.normalize_record(stored)
            query_source = query_source or query_rec.source
        else:
            raise InvalidMediaError(
                "Provide 'query_embedding' (record or vector) or 'query_embedding_id'."
            )

        candidates = (
            list(request.reference_embeddings)
            if request.reference_embeddings is not None
            else self.embedding_engine.list_embeddings(
                model_name=query_rec.model_name,
                model_version=request.model_version,
                sensor_zone=request.sensor_zone,
                level=request.level,
            )
        )

        excluded_ids = set(request.exclude_embedding_ids)
        if query_id:
            excluded_ids.add(query_id)

        filtered: list[EmbeddingRecord] = []
        for cand in candidates:
            if cand.embedding_id in excluded_ids:
                continue
            if request.exclude_same_source and query_source and cand.source == query_source:
                continue
            if request.sensor_zone and cand.sensor_zone != request.sensor_zone:
                continue
            if request.level and cand.level != request.level:
                continue
            if request.metadata_filters and any(
                cand.metadata.get(k) != v for k, v in request.metadata_filters.items()
            ):
                continue
            filtered.append(cand)

        if not filtered:
            return SimilarityResult(
                status="empty_reference_collection",
                query_source=query_source,
                query_embedding_id=query_id,
                model_name=query_rec.model_name,
                model_version=query_rec.model_version,
                reference_count=0,
                matches=[],
                warnings=[
                    "No compatible non-duplicate reference embeddings remain after filtering."
                ],
            )

        # Ensure query and all reference embeddings share the exact same model, version, and dim.
        _, _, _, aligned = self.embedding_engine.ensure_compatible(
            [query_rec, *filtered],
            expected_model_name=query_rec.model_name,
            expected_model_version=query_rec.model_version,
            expected_dim=query_rec.embedding_dim,
        )
        query_unit = aligned[0]
        ref_matrix = aligned[1:]

        scores = np.clip(ref_matrix @ query_unit, -1.0, 1.0)
        ranked_indices = np.argsort(scores)[::-1][: request.top_k]

        matches: list[SimilarityMatch] = []
        for raw_idx in ranked_indices:
            idx = int(raw_idx)
            ref = filtered[idx]
            matches.append(
                SimilarityMatch(
                    embedding_id=ref.embedding_id,
                    source=ref.source,
                    observation_id=ref.observation_id,
                    similarity_score=round(float(scores[idx]), 6),
                    level=ref.level,
                    segment_index=ref.segment_index,
                    start_sec=ref.start_sec,
                    end_sec=ref.end_sec,
                    model_name=ref.model_name,
                    model_version=ref.model_version,
                    sensor_zone=ref.sensor_zone,
                    labels=ref.labels,
                    metadata=ref.metadata,
                )
            )

        return SimilarityResult(
            status="ok",
            query_source=query_source,
            query_embedding_id=query_id,
            model_name=query_rec.model_name,
            model_version=query_rec.model_version,
            reference_count=len(filtered),
            matches=matches,
            warnings=[],
        )
