"""Acoustic embedding validation, normalization, compatibility checks, and SQLite storage."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from backend.core.database import get_db_connection
from backend.core.exceptions import InvalidMediaError

if TYPE_CHECKING:
    from backend.core.config import Settings
    from backend.schemas.analytics import EmbeddingRecord

logger = logging.getLogger("wildsense.engines.embedding")

YAMNET_MODEL_NAME = "yamnet-tflite"
YAMNET_EMBEDDING_DIM = 1024

_EMBEDDING_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS acoustic_embeddings (
    embedding_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    observation_id TEXT,
    level TEXT NOT NULL,
    segment_index INTEGER,
    start_sec REAL,
    end_sec REAL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    normalized INTEGER NOT NULL,
    vector_json TEXT NOT NULL,
    sensor_zone TEXT,
    capture_timestamp TEXT,
    labels_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON acoustic_embeddings (model_name, model_version);
CREATE INDEX IF NOT EXISTS idx_embeddings_source ON acoustic_embeddings (source);
"""


def validate_and_normalize_vector(
    vector: list[float] | np.ndarray,
    *,
    expected_dim: int | None = None,
    model_name: str | None = None,
) -> tuple[np.ndarray, float]:
    """Validate finite embedding values, check dimension, and return L2-normalized vector + norm."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise InvalidMediaError("Acoustic embedding must be a non-empty 1D vector.")
    if not np.all(np.isfinite(arr)):
        raise InvalidMediaError("Acoustic embedding contains NaN or Inf values.")

    if model_name and model_name.strip().lower() == YAMNET_MODEL_NAME and arr.size != YAMNET_EMBEDDING_DIM:
        raise InvalidMediaError(
            f"YAMNet embeddings must have dimension {YAMNET_EMBEDDING_DIM}, got {arr.size}."
        )
    if expected_dim is not None and arr.size != expected_dim:
        raise InvalidMediaError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {arr.size}."
        )

    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise InvalidMediaError("Zero-norm acoustic embedding cannot be L2-normalized safely.")

    unit = (arr / norm).astype(np.float32, copy=False)
    return unit, norm


class EmbeddingEngine:
    """Manages YAMNet and compatible acoustic embeddings with SQLite persistence."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with get_db_connection(self.db_path) as conn:
            conn.executescript(_EMBEDDING_TABLE_SQL)
            conn.commit()

    def normalize_record(self, record: EmbeddingRecord) -> tuple[EmbeddingRecord, np.ndarray]:
        """Validate record metadata, check dimension, and return L2-normalized copy + array."""
        if len(record.vector) != record.embedding_dim:
            raise InvalidMediaError(
                f"Embedding '{record.embedding_id}' vector length ({len(record.vector)}) "
                f"does not match embedding_dim ({record.embedding_dim})."
            )
        unit, _ = validate_and_normalize_vector(
            record.vector,
            expected_dim=record.embedding_dim,
            model_name=record.model_name,
        )
        normalized_record = record.model_copy(
            update={
                "normalized": True,
                "vector": [round(float(x), 7) for x in unit.tolist()],
            }
        )
        return normalized_record, unit

    def ensure_compatible(
        self,
        records: list[EmbeddingRecord],
        *,
        expected_model_name: str | None = None,
        expected_model_version: str | None = None,
        expected_dim: int | None = None,
    ) -> tuple[str, str, int, np.ndarray]:
        """Validate and L2-normalize records, rejecting mixed model architectures or dimensions."""
        if not records:
            raise InvalidMediaError("No embedding records supplied for analysis.")

        first_norm, first_vec = self.normalize_record(records[0])
        ref_model = (expected_model_name or first_norm.model_name).strip()
        ref_version = (expected_model_version or first_norm.model_version).strip()
        ref_dim = expected_dim or first_norm.embedding_dim

        vectors: list[np.ndarray] = []
        for idx, rec in enumerate(records):
            norm_rec, unit = self.normalize_record(rec)
            if norm_rec.model_name.strip() != ref_model:
                raise InvalidMediaError(
                    f"Incompatible embedding models at index {idx}: '{norm_rec.model_name}' != '{ref_model}'. "
                    "Do not compare embeddings across different model architectures."
                )
            if expected_model_version and norm_rec.model_version.strip() != ref_version:
                raise InvalidMediaError(
                    f"Incompatible embedding model versions at index {idx}: "
                    f"'{norm_rec.model_version}' != '{ref_version}'."
                )
            if norm_rec.model_version.strip() != ref_version:
                raise InvalidMediaError(
                    f"Mixed embedding model versions ({norm_rec.model_version!r} vs {ref_version!r}) "
                    "cannot be compared safely."
                )
            if norm_rec.embedding_dim != ref_dim:
                raise InvalidMediaError(
                    f"Incompatible embedding dimensions at index {idx}: "
                    f"{norm_rec.embedding_dim} != {ref_dim}."
                )
            vectors.append(unit)

        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        return ref_model, ref_version, ref_dim, matrix

    def save_embedding(self, record: EmbeddingRecord) -> EmbeddingRecord:
        """Validate, L2-normalize, and persist one embedding record to SQLite."""
        norm_rec, _ = self.normalize_record(record)
        self._init_schema()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO acoustic_embeddings (
                    embedding_id, source, observation_id, level, segment_index,
                    start_sec, end_sec, model_name, model_version, embedding_dim,
                    normalized, vector_json, sensor_zone, capture_timestamp,
                    labels_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_rec.embedding_id,
                    norm_rec.source,
                    norm_rec.observation_id,
                    norm_rec.level,
                    norm_rec.segment_index,
                    norm_rec.start_sec,
                    norm_rec.end_sec,
                    norm_rec.model_name,
                    norm_rec.model_version,
                    norm_rec.embedding_dim,
                    1 if norm_rec.normalized else 0,
                    json.dumps(norm_rec.vector),
                    norm_rec.sensor_zone,
                    norm_rec.capture_timestamp.isoformat() if norm_rec.capture_timestamp else None,
                    json.dumps(norm_rec.labels),
                    json.dumps(norm_rec.metadata),
                    norm_rec.created_at.isoformat(),
                ),
            )
            conn.commit()
        return norm_rec

    def save_embeddings(self, records: list[EmbeddingRecord]) -> list[EmbeddingRecord]:
        """Persist multiple validated embeddings atomically."""
        return [self.save_embedding(rec) for rec in records]

    def _row_to_record(self, row: Any) -> EmbeddingRecord:
        from backend.schemas.analytics import EmbeddingRecord

        cap_raw = row["capture_timestamp"]
        created_raw = row["created_at"]
        return EmbeddingRecord(
            embedding_id=row["embedding_id"],
            source=row["source"],
            observation_id=row["observation_id"],
            level=row["level"],
            segment_index=row["segment_index"],
            start_sec=row["start_sec"],
            end_sec=row["end_sec"],
            model_name=row["model_name"],
            model_version=row["model_version"],
            embedding_dim=int(row["embedding_dim"]),
            normalized=bool(row["normalized"]),
            vector=json.loads(row["vector_json"]),
            sensor_zone=row["sensor_zone"],
            capture_timestamp=datetime.fromisoformat(cap_raw) if cap_raw else None,
            labels=json.loads(row["labels_json"]),
            metadata=json.loads(row["metadata_json"]),
            created_at=(
                datetime.fromisoformat(created_raw) if created_raw else datetime.now(timezone.utc)
            ),
        )

    def get_embedding(self, embedding_id: str) -> EmbeddingRecord | None:
        """Retrieve a single persisted embedding by ID."""
        self._init_schema()
        with get_db_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM acoustic_embeddings WHERE embedding_id = ?",
                (embedding_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_embeddings(
        self,
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        sensor_zone: str | None = None,
        level: str | None = None,
        limit: int = 5000,
    ) -> list[EmbeddingRecord]:
        """List stored embeddings with optional provenance and spatial filters."""
        self._init_schema()
        clauses: list[str] = []
        params: list[Any] = []
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        if model_version:
            clauses.append("model_version = ?")
            params.append(model_version)
        if sensor_zone:
            clauses.append("sensor_zone = ?")
            params.append(sensor_zone)
        if level:
            clauses.append("level = ?")
            params.append(level)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM acoustic_embeddings {where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count_by_model(self) -> dict[str, int]:
        """Return total stored embedding counts keyed by model_name."""
        self._init_schema()
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT model_name, COUNT(*) AS cnt FROM acoustic_embeddings GROUP BY model_name"
            ).fetchall()
        return {str(row["model_name"]): int(row["cnt"]) for row in rows}


def extract_yamnet_embedding_records(
    audio_path: Path,
    *,
    settings: Settings | None = None,
    sensor_zone: str | None = None,
    include_segments: bool = False,
    source_name: str | None = None,
) -> list[EmbeddingRecord]:
    """Extract genuine L2-normalized 1024-D YAMNet recording (and optional window) embeddings."""
    from backend.core.config import get_settings
    from backend.engines.yamnet_adapter import YamnetAudioClassifier
    from backend.preprocessing.audio import load_audio_file
    from backend.schemas.analytics import EmbeddingRecord

    cfg = settings or get_settings()
    clf = YamnetAudioClassifier(
        model_path=cfg.yamnet_model_path,
        class_map_path=cfg.yamnet_class_map_path,
        default_confidence_threshold=cfg.audio_confidence_threshold,
        default_top_k=cfg.audio_top_k,
    )
    preprocessed = load_audio_file(audio_path, target_sample_rate=16000, normalize=False)
    raw = preprocessed.raw_samples if preprocessed.raw_samples is not None else preprocessed.samples
    ym_out = clf.infer_waveform(raw, sample_rate=16000)
    if ym_out.embeddings.size == 0:
        raise InvalidMediaError(f"Audio '{audio_path.name}' yielded empty YAMNet embeddings.")

    src = source_name or audio_path.name
    top_labels = list(dict.fromkeys(p.label for p in ym_out.predictions[:10]))
    pooled = np.mean(ym_out.embeddings, axis=0)
    unit_rec, _ = validate_and_normalize_vector(
        pooled, expected_dim=YAMNET_EMBEDDING_DIM, model_name=YAMNET_MODEL_NAME
    )

    records: list[EmbeddingRecord] = [
        EmbeddingRecord(
            source=src,
            level="recording",
            model_name=YAMNET_MODEL_NAME,
            model_version="1.0",
            embedding_dim=YAMNET_EMBEDDING_DIM,
            normalized=True,
            vector=[round(float(v), 7) for v in unit_rec.tolist()],
            sensor_zone=sensor_zone,
            labels=top_labels,
            metadata={
                "duration_sec": preprocessed.metadata.duration_sec,
                "windows_pooled": int(ym_out.embeddings.shape[0]),
                "inference_latency_ms": ym_out.latency_ms,
            },
        )
    ]

    if include_segments:
        for w_idx in range(int(ym_out.embeddings.shape[0])):
            w_norm = float(np.linalg.norm(ym_out.embeddings[w_idx]))
            if w_norm <= 1e-12:
                continue
            w_unit = (ym_out.embeddings[w_idx] / w_norm).astype(np.float32)
            records.append(
                EmbeddingRecord(
                    source=src,
                    level="segment",
                    segment_index=w_idx,
                    start_sec=round(w_idx * 0.48, 4),
                    end_sec=round(min(preprocessed.metadata.duration_sec, w_idx * 0.48 + 0.96), 4),
                    model_name=YAMNET_MODEL_NAME,
                    model_version="1.0",
                    embedding_dim=YAMNET_EMBEDDING_DIM,
                    normalized=True,
                    vector=[round(float(v), 7) for v in w_unit.tolist()],
                    sensor_zone=sensor_zone,
                    labels=top_labels,
                    metadata={"window_index": w_idx},
                )
            )
    return records
