"""Service orchestrating persistent observations, verification, export, rules, and dashboard."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime
from typing import Any

from backend.core.config import Settings, get_settings
from backend.engines.decision_engine import DecisionEngine
from backend.repositories.alert_repository import AlertRepository
from backend.repositories.observation_repository import ObservationRepository
from backend.schemas.alert import EvaluateRulesRequest, EvaluateRulesResponse
from backend.schemas.analytics import BiodiversityRequest, BiodiversitySummary, EmbeddingRecord
from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusedObservation
from backend.schemas.observation import (
    DashboardSummaryResponse,
    DeleteObservationResponse,
    PaginatedObservationsResponse,
    PersistentObservation,
    SaveObservationRequest,
    SaveObservationResponse,
    VerifyObservationRequest,
)
from backend.services.alert_service import AlertService
from backend.services.analytics_service import AnalyticsService


def _model_availability_snapshot(settings: Settings) -> dict[str, Any]:
    """Check local model weights on disk quickly without initializing/running inference."""
    speciesnet_ready = (settings.speciesnet_model_path / "info.json").is_file() or any(
        settings.speciesnet_model_path.glob("*.pt")
    ) if settings.speciesnet_model_path.is_dir() else False
    return {
        "yolo11n": {"available": settings.yolo_model_path.is_file()},
        "yamnet": {
            "available": settings.yamnet_model_path.is_file()
            and settings.yamnet_class_map_path.is_file()
        },
        "birdnet_v2_4": {
            "available": settings.birdnet_enabled
            and settings.birdnet_model_path.is_file()
            and settings.birdnet_labels_path.is_file()
        },
        "speciesnet": {"available": settings.speciesnet_enabled and speciesnet_ready},
    }


class ObservationService:
    """High-level orchestration for observation storage, verification, export, and dashboard."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.obs_repo = ObservationRepository(self.settings.sqlite_db_path)
        self.alert_repo = AlertRepository(self.settings.sqlite_db_path)
        self.decision_engine = DecisionEngine(self.settings.decision_rules_path)
        self.alert_service = AlertService(
            settings=self.settings,
            alert_repo=self.alert_repo,
            decision_engine=self.decision_engine,
        )
        self.analytics_service = AnalyticsService(settings=self.settings)

    def save_observations(self, request: SaveObservationRequest) -> SaveObservationResponse:
        """Persist observations in SQLite and optionally evaluate active decision rules."""
        result = self.obs_repo.save_batch(request)
        if request.evaluate_rules and result.saved_observations:
            # Provide recent persisted observations in context for co-occurrence & repeat rules.
            recent_pool = self.obs_repo.list_observations(limit=200, offset=0).items
            by_id = {o.observation_id: o for o in recent_pool}
            for o in result.saved_observations:
                by_id[o.observation_id] = o

            eval_res = self.alert_service.evaluate_observations(
                result.saved_observations,
                context_observations=list(by_id.values()),
                persist_alerts=True,
                zone_history_checker=lambda sp, zone, obs_id: self.obs_repo.species_previously_seen_in_zone(
                    sp, zone, before_observation_id=obs_id
                ),
            )
            result.triggered_alert_ids = [a.alert_id for a in eval_res.created_alerts]
        return result

    def save_media_asset(
        self,
        *,
        session_id: str,
        filename: str,
        modality: str,
        sha256: str | None = None,
        byte_size: int | None = None,
        disk_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return self.obs_repo.save_media_asset(
            session_id=session_id,
            filename=filename,
            modality=modality,
            sha256=sha256,
            byte_size=byte_size,
            disk_path=disk_path,
            metadata=metadata,
        )

    def get_observation(self, observation_id: str) -> PersistentObservation | None:
        return self.obs_repo.get_observation(observation_id)

    def list_observations(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        species: str | None = None,
        taxon_rank: str | None = None,
        modality: str | None = None,
        sensor_zone: str | None = None,
        verification_status: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> PaginatedObservationsResponse:
        return self.obs_repo.list_observations(
            limit=limit,
            offset=offset,
            sort_by=sort_by,
            sort_order=sort_order,
            species=species,
            taxon_rank=taxon_rank,
            modality=modality,
            sensor_zone=sensor_zone,
            verification_status=verification_status,
            start_date=start_date,
            end_date=end_date,
        )

    def verify_observation(
        self, observation_id: str, payload: VerifyObservationRequest
    ) -> PersistentObservation | None:
        return self.obs_repo.verify_observation(observation_id, payload)

    def delete_observation(self, observation_id: str) -> DeleteObservationResponse:
        deleted, updated_alerts = self.obs_repo.delete_observation(observation_id)
        return DeleteObservationResponse(
            deleted=deleted,
            observation_id=observation_id,
            updated_alerts_count=updated_alerts,
        )

    def evaluate_rules(self, payload: EvaluateRulesRequest) -> EvaluateRulesResponse:
        """Evaluate rules over targeted or recent persisted observations."""
        pool = self.obs_repo.list_observations(limit=max(payload.limit, 200), offset=0).items
        if payload.observation_ids is not None:
            wanted = set(payload.observation_ids)
            targets = [o for o in pool if o.observation_id in wanted]
            missing = wanted - {o.observation_id for o in targets}
            for oid in missing:
                fetched = self.obs_repo.get_observation(oid)
                if fetched is not None:
                    targets.append(fetched)
        else:
            targets = pool[: payload.limit]

        return self.alert_service.evaluate_observations(
            targets,
            context_observations=pool,
            rule_ids=payload.rule_ids,
            persist_alerts=payload.persist_alerts,
            zone_history_checker=lambda sp, zone, obs_id: self.obs_repo.species_previously_seen_in_zone(
                sp, zone, before_observation_id=obs_id
            ),
        )

    def compute_persisted_biodiversity(self, *, limit: int = 2000) -> BiodiversitySummary:
        """Compute Phase 6A biodiversity summary over persisted observations (distinguishing verified vs predicted)."""
        rows = self.obs_repo.list_observations(limit=limit, offset=0).items
        events: list[DetectionEvent] = []
        verified_ids: list[str] = []
        for obs in rows:
            if obs.verification_status == "rejected":
                continue
            ev = DetectionEvent(
                event_id=obs.observation_id,
                modality=obs.primary_modality,
                label=obs.effective_label,
                species=obs.effective_species,
                confidence=obs.max_confidence,
                timestamp=obs.capture_timestamp or obs.created_at,
                source=obs.source_media_ref or obs.observation_id,
                model_name=obs.model_name,
                metadata={
                    "taxon_rank": obs.effective_taxon_rank,
                    "sensor_zone": obs.sensor_zone,
                    "uncertain": obs.verification_status == "uncertain",
                    "expert_verified": obs.verification_status == "confirmed",
                },
            )
            events.append(ev)
            if obs.verification_status == "confirmed":
                verified_ids.append(obs.observation_id)

        summary = self.analytics_service.compute_biodiversity(
            BiodiversityRequest(
                events=events,
                counting_unit="deduped_source_presence",
                expert_verified_event_ids=verified_ids,
            )
        )
        self.obs_repo.save_analytics_run(
            analysis_type="biodiversity",
            status=summary.status,
            summary=summary.model_dump(mode="json"),
        )
        return summary

    def export_observations(
        self,
        *,
        export_format: str = "json",
        species: str | None = None,
        taxon_rank: str | None = None,
        modality: str | None = None,
        sensor_zone: str | None = None,
        verification_status: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 5000,
    ) -> tuple[str, str]:
        """Serialize filtered observations as JSON or CSV string."""
        page = self.obs_repo.list_observations(
            limit=limit,
            offset=0,
            species=species,
            taxon_rank=taxon_rank,
            modality=modality,
            sensor_zone=sensor_zone,
            verification_status=verification_status,
            start_date=start_date,
            end_date=end_date,
        )
        if export_format.lower() == "csv":
            buf = io.StringIO()
            fieldnames = [
                "observation_id",
                "session_id",
                "origin_type",
                "primary_modality",
                "canonical_label",
                "model_species",
                "corrected_species",
                "effective_species",
                "effective_label",
                "effective_taxon_rank",
                "evidence_relationship",
                "max_confidence",
                "model_name",
                "sensor_id",
                "sensor_zone",
                "capture_timestamp",
                "upload_timestamp",
                "source_media_ref",
                "verification_status",
                "verified_by",
                "verified_at",
                "created_at",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            for item in page.items:
                writer.writerow(
                    {
                        "observation_id": item.observation_id,
                        "session_id": item.session_id or "",
                        "origin_type": item.origin_type,
                        "primary_modality": item.primary_modality,
                        "canonical_label": item.canonical_label,
                        "model_species": item.model_species or "",
                        "corrected_species": item.corrected_species or "",
                        "effective_species": item.effective_species or "",
                        "effective_label": item.effective_label,
                        "effective_taxon_rank": item.effective_taxon_rank or "",
                        "evidence_relationship": item.evidence_relationship,
                        "max_confidence": item.max_confidence,
                        "model_name": item.model_name,
                        "sensor_id": item.sensor_id or "",
                        "sensor_zone": item.sensor_zone or "",
                        "capture_timestamp": (
                            item.capture_timestamp.isoformat() if item.capture_timestamp else ""
                        ),
                        "upload_timestamp": item.upload_timestamp.isoformat(),
                        "source_media_ref": item.source_media_ref or "",
                        "verification_status": item.verification_status,
                        "verified_by": item.verified_by or "",
                        "verified_at": item.verified_at.isoformat() if item.verified_at else "",
                        "created_at": item.created_at.isoformat(),
                    }
                )
            return buf.getvalue(), "text/csv; charset=utf-8"

        payload = {
            "total": page.total,
            "items": [item.model_dump(mode="json") for item in page.items],
        }
        return json.dumps(payload, indent=2), "application/json; charset=utf-8"

    def get_dashboard_summary(self) -> DashboardSummaryResponse:
        """Build real database-derived platform dashboard without running model inference."""
        aggs = self.obs_repo.dashboard_aggregates()
        return DashboardSummaryResponse(
            **aggs,
            model_availability=_model_availability_snapshot(self.settings),
        )

    def persist_pipeline_outputs(
        self,
        *,
        source_pipeline: str,
        events: list[DetectionEvent] | None = None,
        fused_observations: list[FusedObservation] | None = None,
        session_id: str | None = None,
        sensor_id: str | None = None,
        sensor_zone: str | None = None,
        capture_timestamp: datetime | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        media_files: list[tuple[str, str, bytes | None, str | None]] | None = None,
        candidates_by_event_id: dict[str, Any] | None = None,
        mean_embedding: list[float] | None = None,
        embedding_source: str | None = None,
        embedding_labels: list[str] | None = None,
    ) -> SaveObservationResponse:
        """Persist outputs from Vision, Wildlife, Audio, BirdNET, or Fusion when save_result=True."""
        res = self.save_observations(
            SaveObservationRequest(
                session_id=session_id,
                source_pipeline=source_pipeline,
                sensor_id=sensor_id,
                sensor_zone=sensor_zone,
                capture_timestamp=capture_timestamp,
                latitude=latitude,
                longitude=longitude,
                events=list(events or []),
                fused_observations=list(fused_observations or []),
                candidates_by_event_id=candidates_by_event_id or {},
                evaluate_rules=True,
            )
        )
        for fname, mod, raw_bytes, disk_path in media_files or []:
            sha = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None
            bsize = len(raw_bytes) if raw_bytes is not None else None
            self.save_media_asset(
                session_id=res.session_id,
                filename=fname,
                modality=mod,
                sha256=sha,
                byte_size=bsize,
                disk_path=disk_path,
            )
        if mean_embedding and len(mean_embedding) == 1024:
            first_obs_id = res.saved_observations[0].observation_id if res.saved_observations else None
            self.analytics_service.store_embeddings(
                [
                    EmbeddingRecord(
                        source=embedding_source or source_pipeline,
                        observation_id=first_obs_id,
                        level="recording",
                        model_name="yamnet-tflite",
                        model_version="1.0",
                        embedding_dim=1024,
                        vector=mean_embedding,
                        sensor_zone=sensor_zone,
                        capture_timestamp=capture_timestamp,
                        labels=list(embedding_labels or []),
                    )
                ]
            )
        return res
