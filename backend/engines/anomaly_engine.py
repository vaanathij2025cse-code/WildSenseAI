"""Offline scikit-learn Isolation Forest acoustic anomaly training & inference."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from backend.core.exceptions import InvalidMediaError
from backend.engines.embedding_engine import EmbeddingEngine
from backend.schemas.analytics import (
    AnomalyBaselineMetadata,
    AnomalyDetectRequest,
    AnomalyItem,
    AnomalyResult,
    AnomalyTrainingRequest,
)

logger = logging.getLogger("wildsense.engines.anomaly")

_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_DEMONSTRATION_SAMPLE_CAUTION_THRESHOLD = 30


def _validate_baseline_name(name: str) -> str:
    cleaned = name.strip()
    if not _SAFE_NAME_RE.match(cleaned):
        raise InvalidMediaError(
            "baseline_name must match ^[a-zA-Z0-9_-]{1,64}$ to stay filesystem-safe."
        )
    return cleaned


class AcousticAnomalyEngine:
    """Separates offline Isolation Forest reference training/persistence from anomaly scoring."""

    def __init__(
        self,
        models_dir: Path,
        embedding_engine: EmbeddingEngine,
        *,
        min_required_samples: int = 12,
        default_contamination: float = 0.05,
        default_random_state: int = 42,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.embedding_engine = embedding_engine
        self.min_required_samples = max(3, int(min_required_samples))
        self.default_contamination = default_contamination
        self.default_random_state = default_random_state

    def _model_path(self, baseline_name: str) -> Path:
        safe = _validate_baseline_name(baseline_name)
        return self.models_dir / f"{safe}.joblib"

    def _meta_path(self, baseline_name: str) -> Path:
        safe = _validate_baseline_name(baseline_name)
        return self.models_dir / f"{safe}.meta.json"

    def list_baselines(self) -> list[str]:
        """Return sorted persisted baseline names present under models_dir."""
        if not self.models_dir.is_dir():
            return []
        return sorted(p.stem for p in self.models_dir.glob("*.joblib") if p.is_file())

    def train_baseline(self, request: AnomalyTrainingRequest) -> AnomalyResult:
        """Train and persist an Isolation Forest baseline over a valid reference collection."""
        baseline_name = _validate_baseline_name(request.baseline_name)
        sample_count = len(request.embeddings)

        if sample_count < self.min_required_samples:
            return AnomalyResult(
                status="insufficient_baseline",
                baseline_name=baseline_name,
                sample_count=sample_count,
                min_required_samples=self.min_required_samples,
                is_demonstration=bool(request.is_demonstration),
                baseline_metadata=None,
                items=[],
                anomaly_count=0,
                warnings=[
                    f"Insufficient reference baseline samples ({sample_count} < {self.min_required_samples}). "
                    "Isolation Forest was NOT fitted or saved."
                ],
            )

        model_name, model_version, feature_dim, matrix = self.embedding_engine.ensure_compatible(
            request.embeddings
        )

        contamination = (
            self.default_contamination if request.contamination is None else request.contamination
        )
        random_state = (
            self.default_random_state if request.random_state is None else request.random_state
        )
        demonstration_only = bool(
            request.is_demonstration or sample_count < _DEMONSTRATION_SAMPLE_CAUTION_THRESHOLD
        )

        detector = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
            n_jobs=1,
        )
        detector.fit(matrix)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = self._model_path(baseline_name)
        meta_path = self._meta_path(baseline_name)

        meta = AnomalyBaselineMetadata(
            baseline_name=baseline_name,
            sample_count=sample_count,
            min_required_samples=self.min_required_samples,
            feature_dim=feature_dim,
            model_name=model_name,
            model_version=model_version,
            contamination=contamination,
            random_state=random_state,
            is_demonstration=bool(request.is_demonstration),
            demonstration_only=demonstration_only,
            persisted_path=str(model_path),
            trained_at=datetime.now(timezone.utc),
            notes=request.notes,
        )

        bundle: dict[str, Any] = {
            "detector": detector,
            "metadata": meta.model_dump(mode="json"),
        }
        joblib.dump(bundle, model_path)
        meta_path.write_text(json.dumps(meta.model_dump(mode="json"), indent=2), encoding="utf-8")

        warnings: list[str] = []
        if demonstration_only:
            warnings.append(
                f"Baseline '{baseline_name}' is flagged demonstration-only "
                f"(sample_count={sample_count} < {_DEMONSTRATION_SAMPLE_CAUTION_THRESHOLD} or "
                "is_demonstration=true); collect a representative site baseline for deployment."
            )

        logger.info(
            "Trained IsolationForest baseline '%s' (n=%d, dim=%d, demo_only=%s)",
            baseline_name,
            sample_count,
            feature_dim,
            demonstration_only,
        )
        return AnomalyResult(
            status="trained",
            baseline_name=baseline_name,
            sample_count=sample_count,
            min_required_samples=self.min_required_samples,
            is_demonstration=demonstration_only,
            baseline_metadata=meta,
            items=[],
            anomaly_count=0,
            warnings=warnings,
        )

    def detect(self, request: AnomalyDetectRequest) -> AnomalyResult:
        """Score embeddings against a previously trained and persisted Isolation Forest baseline."""
        baseline_name = _validate_baseline_name(request.baseline_name)
        model_path = self._model_path(baseline_name)
        if not model_path.is_file():
            return AnomalyResult(
                status="model_not_trained",
                baseline_name=baseline_name,
                sample_count=0,
                min_required_samples=self.min_required_samples,
                is_demonstration=False,
                baseline_metadata=None,
                items=[],
                anomaly_count=0,
                warnings=[
                    f"No trained anomaly baseline named '{baseline_name}' found at '{model_path}'. "
                    "Call POST /api/v1/analytics/anomaly/train with a valid reference collection first."
                ],
            )

        bundle: dict[str, Any] = joblib.load(model_path)
        detector: IsolationForest = bundle["detector"]
        meta = AnomalyBaselineMetadata.model_validate(bundle["metadata"])

        _, _, _, matrix = self.embedding_engine.ensure_compatible(
            request.embeddings,
            expected_model_name=meta.model_name,
            expected_model_version=meta.model_version,
            expected_dim=meta.feature_dim,
        )

        decisions = detector.decision_function(matrix)
        raw_samples = detector.score_samples(matrix)  # in [-1, 0], closer to -1 => more anomalous
        preds = detector.predict(matrix)  # -1 => outlier, +1 => inlier

        items: list[AnomalyItem] = []
        anomaly_count = 0
        for idx, rec in enumerate(request.embeddings):
            is_outlier = int(preds[idx]) == -1
            if is_outlier:
                anomaly_count += 1
            items.append(
                AnomalyItem(
                    embedding_id=rec.embedding_id,
                    source=rec.source,
                    observation_id=rec.observation_id,
                    decision_score=round(float(decisions[idx]), 6),
                    anomaly_score=round(float(np.clip(-raw_samples[idx], 0.0, 1.0)), 6),
                    is_anomaly=is_outlier,
                    sensor_zone=rec.sensor_zone,
                    labels=rec.labels,
                )
            )

        warnings: list[str] = []
        if meta.demonstration_only:
            warnings.append(
                f"Scoring used demonstration-only baseline '{baseline_name}' "
                f"(sample_count={meta.sample_count})."
            )

        return AnomalyResult(
            status="scored",
            baseline_name=baseline_name,
            sample_count=meta.sample_count,
            min_required_samples=meta.min_required_samples,
            is_demonstration=meta.demonstration_only,
            baseline_metadata=meta,
            items=items,
            anomaly_count=anomaly_count,
            warnings=warnings,
        )
