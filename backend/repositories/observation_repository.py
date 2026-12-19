"""SQLite persistence repository for observations, sessions, detections, candidates, and reviews."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.core.database import get_db_connection, init_database
from backend.core.exceptions import InvalidMediaError
from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusedObservation
from backend.schemas.observation import (
    PaginatedObservationsResponse,
    PersistentObservation,
    SaveObservationRequest,
    SaveObservationResponse,
    SpeciesCandidateRecord,
    VerificationRecord,
    VerifyObservationRequest,
)

_SORT_COLUMNS: dict[str, str] = {
    "created_at": "created_at",
    "updated_at": "updated_at",
    "capture_timestamp": "COALESCE(capture_timestamp, created_at)",
    "max_confidence": "max_confidence",
    "confidence": "max_confidence",
    "species": "COALESCE(effective_species, '')",
    "sensor_zone": "COALESCE(sensor_zone, '')",
}

# Shared definition between SQLite DashboardSummary and DecisionEngine:
# Unverified coarse/null taxonomic ranks or higher taxonomic rollups (genus/family/order/class/unknown)
# count as uncertain / requiring taxonomy review until confirmed or rejected by an expert.
UNCERTAIN_TAXON_RANKS: tuple[str, ...] = ("family", "order", "class", "genus", "unknown")


def _infer_taxon_rank(species: str | None, metadata: dict[str, Any]) -> str | None:
    raw_rank = metadata.get("taxon_rank")
    if isinstance(raw_rank, str) and raw_rank.strip():
        return raw_rank.strip().lower()
    if species and species.strip():
        tokens = species.strip().split()
        if len(tokens) >= 2 and not species.strip().lower().endswith("idae"):
            return "species"
        return "family"
    return None


def _iso_or_none(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    utc = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return utc.isoformat()


def _parse_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    return datetime.fromisoformat(val)


class ObservationRepository:
    """Manages transactional SQLite storage for sessions, detections, observations, and reviews."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        init_database(self.db_path)

    def _hydrate_observation(self, conn: sqlite3.Connection, row: sqlite3.Row) -> PersistentObservation:
        obs_id = row["observation_id"]
        cand_rows = conn.execute(
            "SELECT * FROM species_candidates WHERE observation_id = ? ORDER BY rank_order ASC",
            (obs_id,),
        ).fetchall()
        ver_rows = conn.execute(
            "SELECT * FROM verification_records WHERE observation_id = ? ORDER BY created_at ASC",
            (obs_id,),
        ).fetchall()

        candidates = [
            SpeciesCandidateRecord(
                candidate_id=c["candidate_id"],
                rank_order=int(c["rank_order"]),
                common_name=c["common_name"],
                scientific_name=c["scientific_name"],
                taxon_rank=c["taxon_rank"],
                confidence=float(c["confidence"]),
                model_name=c["model_name"],
            )
            for c in cand_rows
        ]
        history = [
            VerificationRecord(
                verification_id=v["verification_id"],
                observation_id=v["observation_id"],
                status=v["status"],
                corrected_common_name=v["corrected_common_name"],
                corrected_species=v["corrected_species"],
                corrected_taxon_rank=v["corrected_taxon_rank"],
                review_notes=v["review_notes"],
                reviewer_id=v["reviewer_id"],
                created_at=datetime.fromisoformat(v["created_at"]),
            )
            for v in ver_rows
        ]

        return PersistentObservation(
            observation_id=obs_id,
            session_id=row["session_id"],
            origin_type=row["origin_type"],
            modalities=json.loads(row["modalities_json"]),
            primary_modality=row["primary_modality"],
            canonical_label=row["canonical_label"],
            model_species=row["model_species"],
            model_common_name=row["model_common_name"],
            model_taxon_rank=row["model_taxon_rank"],
            corrected_species=row["corrected_species"],
            corrected_common_name=row["corrected_common_name"],
            corrected_taxon_rank=row["corrected_taxon_rank"],
            effective_species=row["effective_species"],
            effective_label=row["effective_label"],
            effective_taxon_rank=row["effective_taxon_rank"],
            evidence_relationship=row["evidence_relationship"],
            evidence_strength=row["evidence_strength"],
            max_confidence=float(row["max_confidence"]),
            model_scores=json.loads(row["model_scores_json"]),
            model_name=row["model_name"],
            model_version=row["model_version"],
            capture_timestamp=_parse_dt(row["capture_timestamp"]),
            upload_timestamp=datetime.fromisoformat(row["upload_timestamp"]),
            sensor_id=row["sensor_id"],
            sensor_zone=row["sensor_zone"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            source_media_ref=row["source_media_ref"],
            source_event_ids=json.loads(row["source_event_ids_json"]),
            verification_status=row["verification_status"],
            verified_by=row["verified_by"],
            verified_at=_parse_dt(row["verified_at"]),
            candidates=candidates,
            verification_history=history,
            metadata=json.loads(row["metadata_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def _upsert_sensor_zone(
        self,
        conn: sqlite3.Connection,
        zone_id: str | None,
        latitude: float | None,
        longitude: float | None,
        now_iso: str,
    ) -> None:
        if not zone_id:
            return
        conn.execute(
            """
            INSERT OR IGNORE INTO sensor_zones (
                zone_id, name, latitude, longitude, description, metadata_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, NULL, '{}', ?, ?)
            """,
            (zone_id, zone_id, latitude, longitude, now_iso, now_iso),
        )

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
        """Persist media file reference metadata on disk (never as SQLite BLOBs)."""
        now_iso = datetime.now(timezone.utc).isoformat()
        media_id = str(uuid4())
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO media_assets (
                    media_id, session_id, filename, modality, sha256, byte_size, disk_path, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    media_id,
                    session_id,
                    filename,
                    modality,
                    sha256,
                    byte_size,
                    disk_path,
                    json.dumps(metadata or {}),
                    now_iso,
                ),
            )
            conn.commit()
        return media_id

    def save_analytics_run(
        self,
        *,
        analysis_type: str,
        status: str,
        summary: dict[str, Any],
        session_id: str | None = None,
    ) -> str:
        """Persist summary output of a Phase 6A analytics execution."""
        run_id = str(uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO analytics_runs (
                    run_id, session_id, analysis_type, status, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, session_id, analysis_type, status, json.dumps(summary, default=str), now_iso),
            )
            conn.commit()
        return run_id

    def save_batch(self, request: SaveObservationRequest) -> SaveObservationResponse:
        """Persist analysis session, events, fused/standalone observations, and dedup cleanly."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        session_id = request.session_id or str(uuid4())

        saved_obs: list[PersistentObservation] = []
        superseded_ids: list[str] = []
        duplicate_skipped = 0

        with get_db_connection(self.db_path) as conn:
            self._upsert_sensor_zone(
                conn, request.sensor_zone, request.latitude, request.longitude, now_iso
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO analysis_sessions (
                    session_id, source_pipeline, sensor_id, sensor_zone, capture_timestamp,
                    upload_timestamp, request_fingerprint, context_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    session_id,
                    request.source_pipeline,
                    request.sensor_id,
                    request.sensor_zone,
                    _iso_or_none(request.capture_timestamp),
                    now_iso,
                    json.dumps(
                        {
                            "sensor_id": request.sensor_id,
                            "sensor_zone": request.sensor_zone,
                            "capture_timestamp": _iso_or_none(request.capture_timestamp),
                        }
                    ),
                    now_iso,
                ),
            )

            # Persist standardized detection events.
            fused_event_ids: set[str] = set()
            for fused in request.fused_observations:
                fused_event_ids.update(fused.source_event_ids)

            for ev in request.events:
                mod = str(ev.modality.value if hasattr(ev.modality, "value") else ev.modality).lower()
                zone = (
                    (ev.location.zone if ev.location and ev.location.zone else None)
                    or ev.metadata.get("sensor_zone")
                    or request.sensor_zone
                )
                lat = ev.location.latitude if ev.location and ev.location.latitude is not None else request.latitude
                lon = ev.location.longitude if ev.location and ev.location.longitude is not None else request.longitude
                cap_iso = _iso_or_none(
                    datetime.fromisoformat(str(ev.metadata["capture_timestamp"]).replace("Z", "+00:00"))
                    if ev.metadata.get("capture_timestamp")
                    else (request.capture_timestamp or ev.timestamp)
                )
                self._upsert_sensor_zone(conn, zone, lat, lon, now_iso)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO detection_events (
                        event_id, session_id, modality, label, species, taxon_rank, confidence,
                        model_name, model_version, source, capture_timestamp, upload_timestamp,
                        sensor_id, sensor_zone, latitude, longitude, count, event_json, dedup_key, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        session_id,
                        mod,
                        ev.label,
                        ev.species,
                        _infer_taxon_rank(ev.species, ev.metadata),
                        float(ev.confidence),
                        ev.model_name,
                        str(ev.metadata.get("model_version")) if ev.metadata.get("model_version") else None,
                        ev.source,
                        cap_iso,
                        now_iso,
                        ev.metadata.get("sensor_id") or request.sensor_id,
                        zone,
                        lat,
                        lon,
                        ev.count,
                        ev.model_dump_json(),
                        f"{session_id}|{ev.event_id}",
                        now_iso,
                    ),
                )

            # Persist FusedObservations first, superseding prior unverified standalone rows for the same events.
            for fused in request.fused_observations:
                sp = fused.species
                rank = _infer_taxon_rank(sp, fused.model_provenance)
                if rank is None:
                    for item in fused.supporting_evidence:
                        cand_rank = _infer_taxon_rank(item.species or sp, item.raw_metadata)
                        if cand_rank:
                            rank = cand_rank
                            break

                src_list = sorted(set(fused.source_event_ids))
                zone = fused.spatial_context.sensor_zone or request.sensor_zone
                lat = fused.spatial_context.latitude if fused.spatial_context.latitude is not None else request.latitude
                lon = fused.spatial_context.longitude if fused.spatial_context.longitude is not None else request.longitude
                cap_iso = _iso_or_none(
                    fused.observation_interval.start_timestamp or request.capture_timestamp
                )
                primary_mod = fused.modalities[0] if fused.modalities else "multimodal"
                max_conf = max(fused.individual_model_scores.values(), default=fused.heuristic_evidence_score or 0.0)
                model_names = ", ".join(fused.model_provenance.get("models", [])) or "multimodal-fusion"
                src_media = ", ".join(sorted({i.source for i in fused.supporting_evidence})) or None

                # Deduplicate within the SAME session/source_events, but never collapse distinct sessions.
                dedup_key = f"fused|{session_id}|{fused.canonical_label.lower()}|{(sp or '').lower()}|{','.join(src_list)}"

                existing_dup = conn.execute(
                    "SELECT * FROM observations WHERE dedup_key = ?", (dedup_key,)
                ).fetchone()
                if existing_dup is not None:
                    duplicate_skipped += 1
                    saved_obs.append(self._hydrate_observation(conn, existing_dup))
                    continue

                # Check if standalone unverified observations exist for any fused source_event_ids.
                if src_list:
                    existing_standalones = conn.execute(
                        "SELECT observation_id, source_event_ids_json FROM observations "
                        "WHERE origin_type = 'detection' AND verification_status = 'unverified'"
                    ).fetchall()
                    src_set = set(src_list)
                    for st_row in existing_standalones:
                        st_ev_ids = set(json.loads(st_row["source_event_ids_json"]))
                        if st_ev_ids & src_set:
                            conn.execute(
                                "DELETE FROM observations WHERE observation_id = ?",
                                (st_row["observation_id"],),
                            )
                            superseded_ids.append(st_row["observation_id"])

                obs_id = fused.observation_id
                self._upsert_sensor_zone(conn, zone, lat, lon, now_iso)
                conn.execute(
                    """
                    INSERT INTO observations (
                        observation_id, session_id, origin_type, modalities_json, primary_modality,
                        canonical_label, model_species, model_common_name, model_taxon_rank,
                        corrected_species, corrected_common_name, corrected_taxon_rank,
                        effective_species, effective_label, effective_taxon_rank,
                        evidence_relationship, evidence_strength, max_confidence, model_scores_json,
                        model_name, model_version, capture_timestamp, upload_timestamp,
                        sensor_id, sensor_zone, latitude, longitude, source_media_ref,
                        source_event_ids_json, dedup_key, verification_status, verified_by,
                        verified_at, fused_observation_json, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, 'fused', ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', NULL, NULL, ?, ?, ?, ?)
                    """,
                    (
                        obs_id,
                        session_id,
                        json.dumps(fused.modalities),
                        primary_mod,
                        fused.canonical_label,
                        sp,
                        fused.canonical_label,
                        rank,
                        sp,
                        fused.canonical_label,
                        rank,
                        fused.evidence_relationship,
                        fused.evidence_strength,
                        float(max_conf),
                        json.dumps(fused.individual_model_scores),
                        model_names,
                        str(fused.model_provenance.get("label_mapping_version", "1.0")),
                        cap_iso,
                        now_iso,
                        fused.spatial_context.sensor_id or request.sensor_id,
                        zone,
                        lat,
                        lon,
                        src_media,
                        json.dumps(src_list),
                        dedup_key,
                        fused.model_dump_json(),
                        json.dumps({"warnings": fused.warnings, "reasoning_summary": fused.reasoning_summary}),
                        now_iso,
                        now_iso,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM observations WHERE observation_id = ?", (obs_id,)
                ).fetchone()
                if row is not None:
                    saved_obs.append(self._hydrate_observation(conn, row))

            # Persist standalone DetectionEvents not already covered by FusedObservations in this request.
            # Collapse repeated identical acoustic windows for the same session/source/label/species into one observation!
            for ev in request.events:
                if ev.event_id in fused_event_ids:
                    continue
                mod = str(ev.modality.value if hasattr(ev.modality, "value") else ev.modality).lower()
                rank = _infer_taxon_rank(ev.species, ev.metadata)
                zone = (
                    (ev.location.zone if ev.location and ev.location.zone else None)
                    or ev.metadata.get("sensor_zone")
                    or request.sensor_zone
                )
                lat = ev.location.latitude if ev.location and ev.location.latitude is not None else request.latitude
                lon = ev.location.longitude if ev.location and ev.location.longitude is not None else request.longitude
                cap_iso = _iso_or_none(request.capture_timestamp or ev.timestamp)
                model_ver = str(ev.metadata.get("model_version")) if ev.metadata.get("model_version") else None
                track_id = ev.metadata.get("track_id")

                # Scope dedup carefully so repeated identical submissions or overlapping audio windows from the
                # same recording collapse cleanly, while preserving distinct non-audio events in one session.
                dedup_parts = [
                    "det",
                    session_id,
                    mod,
                    ev.model_name.strip().lower(),
                    ev.source,
                    ev.label.strip().lower(),
                    (ev.species or "").strip().lower(),
                ]
                if mod == "audio":
                    if zone:
                        dedup_parts.append(f"zone:{zone.strip().lower()}")
                elif track_id is not None:
                    dedup_parts.append(f"track:{track_id}")
                else:
                    dedup_parts.append(f"ev:{ev.event_id}")
                dedup_key = "|".join(dedup_parts)

                existing_dup = conn.execute(
                    "SELECT * FROM observations WHERE dedup_key = ?", (dedup_key,)
                ).fetchone()
                if existing_dup is not None:
                    # Merge event_id reference and keep max confidence within same session without duplicating row.
                    prev_ids = json.loads(existing_dup["source_event_ids_json"])
                    if ev.event_id not in prev_ids:
                        prev_ids.append(ev.event_id)
                    new_conf = max(float(existing_dup["max_confidence"]), float(ev.confidence))
                    conn.execute(
                        "UPDATE observations SET source_event_ids_json = ?, max_confidence = ?, updated_at = ? "
                        "WHERE observation_id = ?",
                        (json.dumps(prev_ids), new_conf, now_iso, existing_dup["observation_id"]),
                    )
                    duplicate_skipped += 1
                    continue

                obs_id = str(uuid4())
                rel = "acoustic_only" if mod == "audio" else ("visual_only" if mod in {"image", "video"} else "insufficient_evidence")
                strength = "strong" if ev.confidence >= 0.75 else ("moderate" if ev.confidence >= 0.45 else "low_confidence")
                scores = {f"{mod}:{ev.model_name}": round(float(ev.confidence), 4)}
                obs_meta = {
                    **ev.metadata,
                    "uncertain": bool(ev.metadata.get("uncertain", False)),
                }

                self._upsert_sensor_zone(conn, zone, lat, lon, now_iso)
                conn.execute(
                    """
                    INSERT INTO observations (
                        observation_id, session_id, origin_type, modalities_json, primary_modality,
                        canonical_label, model_species, model_common_name, model_taxon_rank,
                        corrected_species, corrected_common_name, corrected_taxon_rank,
                        effective_species, effective_label, effective_taxon_rank,
                        evidence_relationship, evidence_strength, max_confidence, model_scores_json,
                        model_name, model_version, capture_timestamp, upload_timestamp,
                        sensor_id, sensor_zone, latitude, longitude, source_media_ref,
                        source_event_ids_json, dedup_key, verification_status, verified_by,
                        verified_at, fused_observation_json, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, 'detection', ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', NULL, NULL, NULL, ?, ?, ?)
                    """,
                    (
                        obs_id,
                        session_id,
                        json.dumps([mod]),
                        mod,
                        ev.label,
                        ev.species,
                        ev.label,
                        rank,
                        ev.species,
                        ev.label,
                        rank,
                        rel,
                        strength,
                        float(ev.confidence),
                        json.dumps(scores),
                        ev.model_name,
                        model_ver,
                        cap_iso,
                        now_iso,
                        ev.metadata.get("sensor_id") or request.sensor_id,
                        zone,
                        lat,
                        lon,
                        ev.source,
                        json.dumps([ev.event_id]),
                        dedup_key,
                        json.dumps(obs_meta, default=str),
                        now_iso,
                        now_iso,
                    ),
                )

                for cand in request.candidates_by_event_id.get(ev.event_id, []):
                    conn.execute(
                        """
                        INSERT INTO species_candidates (
                            candidate_id, event_id, observation_id, rank_order, common_name,
                            scientific_name, taxon_rank, confidence, model_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cand.candidate_id,
                            ev.event_id,
                            obs_id,
                            cand.rank_order,
                            cand.common_name,
                            cand.scientific_name,
                            cand.taxon_rank,
                            cand.confidence,
                            cand.model_name,
                        ),
                    )

                row = conn.execute(
                    "SELECT * FROM observations WHERE observation_id = ?", (obs_id,)
                ).fetchone()
                if row is not None:
                    saved_obs.append(self._hydrate_observation(conn, row))

            conn.commit()

        # Re-hydrate saved_obs once more to include merged event_ids/confidences if any collapsed.
        refreshed = [self.get_observation(o.observation_id) or o for o in saved_obs]
        return SaveObservationResponse(
            session_id=session_id,
            saved_observations=refreshed,
            superseded_observation_ids=superseded_ids,
            duplicate_skipped_count=duplicate_skipped,
            triggered_alert_ids=[],
        )

    def get_observation(self, observation_id: str) -> PersistentObservation | None:
        """Fetch one observation with candidates and full verification history."""
        with get_db_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM observations WHERE observation_id = ?", (observation_id,)
            ).fetchone()
            if row is None:
                return None
            return self._hydrate_observation(conn, row)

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
        """Query filtered, sorted, paginated persisted observations."""
        order_col = _SORT_COLUMNS.get(sort_by)
        if order_col is None:
            raise InvalidMediaError(
                f"Invalid sort_by '{sort_by}'. Allowed: {', '.join(sorted(_SORT_COLUMNS))}."
            )
        norm_dir = sort_order.strip().lower()
        if norm_dir not in {"asc", "desc"}:
            raise InvalidMediaError("sort_order must be 'asc' or 'desc'.")

        clauses: list[str] = []
        params: list[Any] = []
        if species:
            clauses.append("(LOWER(effective_species) LIKE ? OR LOWER(effective_label) LIKE ?)")
            term = f"%{species.strip().lower()}%"
            params.extend([term, term])
        if taxon_rank:
            clauses.append("LOWER(effective_taxon_rank) = ?")
            params.append(taxon_rank.strip().lower())
        if modality:
            clauses.append("(LOWER(primary_modality) = ? OR LOWER(modalities_json) LIKE ?)")
            mod_clean = modality.strip().lower()
            params.extend([mod_clean, f'%"{mod_clean}"%'])
        if sensor_zone:
            clauses.append("LOWER(sensor_zone) = ?")
            params.append(sensor_zone.strip().lower())
        if verification_status:
            clauses.append("verification_status = ?")
            params.append(verification_status.strip().lower())
        if start_date:
            clauses.append("COALESCE(capture_timestamp, created_at) >= ?")
            params.append(start_date.strip())
        if end_date:
            clauses.append("COALESCE(capture_timestamp, created_at) <= ?")
            params.append(end_date.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with get_db_connection(self.db_path) as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM observations {where_sql}", tuple(params)
            ).fetchone()
            total = int(total_row["cnt"]) if total_row is not None else 0

            rows = conn.execute(
                f"SELECT * FROM observations {where_sql} "
                f"ORDER BY {order_col} {norm_dir.upper()} LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            items = [self._hydrate_observation(conn, r) for r in rows]

        return PaginatedObservationsResponse(
            total=total,
            limit=limit,
            offset=offset,
            sort_by=sort_by,
            sort_order=norm_dir,  # type: ignore[arg-type]
            items=items,
        )

    def verify_observation(
        self, observation_id: str, payload: VerifyObservationRequest
    ) -> PersistentObservation | None:
        """Apply human review without modifying raw model_* columns and append review history."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM observations WHERE observation_id = ?", (observation_id,)
            ).fetchone()
            if row is None:
                return None

            corr_common = payload.corrected_common_name or row["corrected_common_name"]
            corr_species = payload.corrected_species or row["corrected_species"]
            corr_rank = payload.corrected_taxon_rank or row["corrected_taxon_rank"]

            eff_species = corr_species if payload.corrected_species else (row["corrected_species"] or row["model_species"])
            eff_label = corr_common if payload.corrected_common_name else (row["corrected_common_name"] or row["model_common_name"] or row["canonical_label"])
            eff_rank = corr_rank or row["model_taxon_rank"]
            if corr_species and not payload.corrected_taxon_rank and not row["corrected_taxon_rank"]:
                eff_rank = _infer_taxon_rank(corr_species, {})

            conn.execute(
                """
                INSERT INTO verification_records (
                    verification_id, observation_id, status, corrected_common_name,
                    corrected_species, corrected_taxon_rank, review_notes, reviewer_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    observation_id,
                    payload.status,
                    payload.corrected_common_name,
                    payload.corrected_species,
                    payload.corrected_taxon_rank,
                    payload.review_notes,
                    payload.reviewer_id,
                    now_iso,
                ),
            )
            conn.execute(
                """
                UPDATE observations SET
                    corrected_species = ?,
                    corrected_common_name = ?,
                    corrected_taxon_rank = ?,
                    effective_species = ?,
                    effective_label = ?,
                    effective_taxon_rank = ?,
                    verification_status = ?,
                    verified_by = ?,
                    verified_at = ?,
                    updated_at = ?
                WHERE observation_id = ?
                """,
                (
                    corr_species,
                    corr_common,
                    corr_rank,
                    eff_species,
                    eff_label,
                    eff_rank,
                    payload.status,
                    payload.reviewer_id,
                    now_iso,
                    now_iso,
                    observation_id,
                ),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM observations WHERE observation_id = ?", (observation_id,)
            ).fetchone()
            return self._hydrate_observation(conn, updated) if updated else None

    def delete_observation(self, observation_id: str) -> tuple[bool, int]:
        """Delete an observation cleanly, detaching references from alerts safely."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT observation_id FROM observations WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
            if row is None:
                return False, 0

            # Detach observation_id from any referencing alerts safely without deleting alert history.
            alert_rows = conn.execute("SELECT alert_id, observation_ids_json FROM alerts").fetchall()
            updated_alerts = 0
            for a_row in alert_rows:
                obs_ids = json.loads(a_row["observation_ids_json"])
                if observation_id in obs_ids:
                    remaining = [oid for oid in obs_ids if oid != observation_id]
                    conn.execute(
                        "UPDATE alerts SET observation_ids_json = ?, updated_at = ? WHERE alert_id = ?",
                        (json.dumps(remaining), now_iso, a_row["alert_id"]),
                    )
                    updated_alerts += 1

            conn.execute("DELETE FROM observations WHERE observation_id = ?", (observation_id,))
            conn.commit()
            return True, updated_alerts

    def species_previously_seen_in_zone(
        self,
        species: str,
        sensor_zone: str,
        *,
        before_observation_id: str | None = None,
    ) -> bool:
        """Return True if a different persisted observation already recorded this species in the zone."""
        if not species or not sensor_zone:
            return False
        with get_db_connection(self.db_path) as conn:
            if before_observation_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM observations "
                    "WHERE LOWER(effective_species) = ? AND LOWER(sensor_zone) = ? AND observation_id != ?",
                    (species.strip().lower(), sensor_zone.strip().lower(), before_observation_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM observations "
                    "WHERE LOWER(effective_species) = ? AND LOWER(sensor_zone) = ?",
                    (species.strip().lower(), sensor_zone.strip().lower()),
                ).fetchone()
        return bool(row and int(row["cnt"]) > 0)

    def dashboard_aggregates(self) -> dict[str, Any]:
        """Compute pure SQLite summary metrics (zero model inference or hardcoded stats)."""
        with get_db_connection(self.db_path) as conn:
            total = int(conn.execute("SELECT COUNT(*) AS c FROM observations").fetchone()["c"])
            sp_obs = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM observations "
                    "WHERE effective_species IS NOT NULL AND TRIM(effective_species) != '' "
                    "AND effective_taxon_rank IN ('species', 'subspecies')"
                ).fetchone()["c"]
            )
            uniq_sp = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT LOWER(effective_species)) AS c FROM observations "
                    "WHERE effective_species IS NOT NULL AND TRIM(effective_species) != '' "
                    "AND effective_taxon_rank IN ('species', 'subspecies')"
                ).fetchone()["c"]
            )
            ver_obs = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM observations WHERE verification_status = 'confirmed'"
                ).fetchone()["c"]
            )
            ver_sp = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT LOWER(effective_species)) AS c FROM observations "
                    "WHERE verification_status = 'confirmed' "
                    "AND effective_species IS NOT NULL AND TRIM(effective_species) != '' "
                    "AND effective_taxon_rank IN ('species', 'subspecies')"
                ).fetchone()["c"]
            )
            unc_placeholders = ", ".join(f"'{r}'" for r in UNCERTAIN_TAXON_RANKS)
            unc_obs = int(
                conn.execute(
                    f"SELECT COUNT(*) AS c FROM observations "
                    f"WHERE verification_status = 'uncertain' "
                    f"OR (verification_status = 'unverified' AND ("
                    f"effective_taxon_rank IS NULL OR TRIM(effective_taxon_rank) = '' "
                    f"OR LOWER(effective_taxon_rank) IN ({unc_placeholders})"
                    f"))"
                ).fetchone()["c"]
            )
            open_alerts = int(
                conn.execute("SELECT COUNT(*) AS c FROM alerts WHERE status = 'open'").fetchone()["c"]
            )

            mod_rows = conn.execute(
                "SELECT primary_modality, COUNT(*) AS c FROM observations GROUP BY primary_modality"
            ).fetchall()
            zone_rows = conn.execute(
                "SELECT COALESCE(sensor_zone, 'unknown_zone') AS z, COUNT(*) AS c "
                "FROM observations GROUP BY COALESCE(sensor_zone, 'unknown_zone')"
            ).fetchall()
            activity_rows = conn.execute(
                "SELECT substr(COALESCE(capture_timestamp, created_at), 1, 10) AS day_utc, COUNT(*) AS c "
                "FROM observations GROUP BY day_utc ORDER BY day_utc DESC LIMIT 14"
            ).fetchall()
            recent_obs_rows = conn.execute(
                "SELECT * FROM observations ORDER BY created_at DESC LIMIT 10"
            ).fetchall()
            recent_alert_rows = conn.execute(
                "SELECT * FROM alerts ORDER BY created_at DESC LIMIT 10"
            ).fetchall()

            recent_obs = [self._hydrate_observation(conn, r) for r in recent_obs_rows]
            recent_alerts = [
                {
                    "alert_id": r["alert_id"],
                    "rule_id": r["rule_id"],
                    "rule_name": r["rule_name"],
                    "severity": r["severity"],
                    "title": r["title"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                }
                for r in recent_alert_rows
            ]

        return {
            "total_observations": total,
            "species_level_observations": sp_obs,
            "unique_observed_species": uniq_sp,
            "verified_species_count": ver_sp,
            "verified_observations": ver_obs,
            "uncertain_observations": unc_obs,
            "open_alerts": open_alerts,
            "observations_by_modality": {str(r["primary_modality"]): int(r["c"]) for r in mod_rows},
            "observations_by_sensor_zone": {str(r["z"]): int(r["c"]) for r in zone_rows},
            "recent_activity": [
                {"date": str(r["day_utc"]), "count": int(r["c"])} for r in activity_rows
            ],
            "recent_observations": recent_obs,
            "recent_alerts": recent_alerts,
        }
