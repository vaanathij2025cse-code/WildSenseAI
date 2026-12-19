"""SQLite repository for local alerts, duplicate suppression, and cooldown management."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.core.database import get_db_connection, init_database
from backend.schemas.alert import (
    AlertRecord,
    AlertStatusUpdateRequest,
    PaginatedAlertsResponse,
    RuleEvaluationFinding,
)


def _row_to_alert(row: sqlite3.Row) -> AlertRecord:
    return AlertRecord(
        alert_id=row["alert_id"],
        rule_id=row["rule_id"],
        rule_name=row["rule_name"],
        severity=row["severity"],
        title=row["title"],
        explanation=row["explanation"],
        recommended_action=row["recommended_action"],
        observation_ids=json.loads(row["observation_ids_json"]),
        supporting_evidence=json.loads(row["supporting_evidence_json"]),
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        acknowledged_at=(
            datetime.fromisoformat(row["acknowledged_at"]) if row["acknowledged_at"] else None
        ),
        resolved_at=datetime.fromisoformat(row["resolved_at"]) if row["resolved_at"] else None,
        updated_at=datetime.fromisoformat(row["updated_at"]),
        updated_by=row["updated_by"],
        notes=row["notes"],
    )


class AlertRepository:
    """Persists alerts, enforces duplicate suppression & cooldown windows, and updates status."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        init_database(self.db_path)

    def create_with_cooldown(
        self,
        finding: RuleEvaluationFinding,
        *,
        cooldown_sec: int,
    ) -> tuple[AlertRecord | None, bool]:
        """Insert a local alert unless suppressed by exact duplicate observation IDs or cooldown."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        obs_ids = sorted(set(finding.observation_ids))
        exact_obs_key = ",".join(obs_ids)
        zone = str(finding.supporting_evidence.get("sensor_zone") or "any")
        subject_key = str(
            finding.supporting_evidence.get("species")
            or finding.supporting_evidence.get("label")
            or "any"
        )
        dedup_sig = f"{finding.rule_id}|{zone.lower()}|{subject_key.lower()}"

        with get_db_connection(self.db_path) as conn:
            # 1. Exact same rule + exact same observation_ids already exists (never duplicate on re-evaluate).
            existing_exact = conn.execute(
                "SELECT alert_id, observation_ids_json FROM alerts WHERE rule_id = ?",
                (finding.rule_id,),
            ).fetchall()
            for r in existing_exact:
                if sorted(json.loads(r["observation_ids_json"])) == obs_ids and obs_ids:
                    return None, True

            # 2. Active cooldown window check on the same rule/zone/subject.
            if cooldown_sec > 0:
                cutoff_iso = (now_dt - timedelta(seconds=cooldown_sec)).isoformat()
                recent = conn.execute(
                    "SELECT alert_id FROM alerts "
                    "WHERE dedup_signature = ? AND created_at >= ? AND status != 'dismissed' LIMIT 1",
                    (dedup_sig, cutoff_iso),
                ).fetchone()
                if recent is not None:
                    return None, True

            alert_id = str(uuid4())
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, rule_id, rule_name, severity, title, explanation, recommended_action,
                    observation_ids_json, supporting_evidence_json, dedup_signature, status,
                    created_at, acknowledged_at, resolved_at, updated_at, updated_by, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, NULL, NULL, ?, NULL, NULL)
                """,
                (
                    alert_id,
                    finding.rule_id,
                    finding.rule_name,
                    finding.severity,
                    finding.title,
                    finding.explanation,
                    finding.recommended_action,
                    json.dumps(obs_ids),
                    json.dumps(finding.supporting_evidence, default=str),
                    dedup_sig,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return (_row_to_alert(row) if row is not None else None), False

    def get_alert(self, alert_id: str) -> AlertRecord | None:
        """Fetch a single persisted alert by ID."""
        with get_db_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return _row_to_alert(row) if row is not None else None

    def list_alerts(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        rule_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> PaginatedAlertsResponse:
        """List persisted alerts ordered newest-first with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status.strip().lower())
        if severity:
            clauses.append("severity = ?")
            params.append(severity.strip().lower())
        if rule_id:
            clauses.append("rule_id = ?")
            params.append(rule_id.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with get_db_connection(self.db_path) as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS c FROM alerts {where_sql}", tuple(params)
            ).fetchone()
            total = int(total_row["c"]) if total_row is not None else 0
            rows = conn.execute(
                f"SELECT * FROM alerts {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            items = [_row_to_alert(r) for r in rows]

        return PaginatedAlertsResponse(total=total, limit=limit, offset=offset, items=items)

    def update_status(
        self, alert_id: str, payload: AlertStatusUpdateRequest
    ) -> AlertRecord | None:
        """Transition alert status (open -> acknowledged / resolved / dismissed) with timestamps."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if row is None:
                return None

            ack_at = row["acknowledged_at"]
            res_at = row["resolved_at"]
            if payload.status == "acknowledged" and not ack_at:
                ack_at = now_iso
            elif payload.status in {"resolved", "dismissed"}:
                if not ack_at:
                    ack_at = now_iso
                res_at = now_iso
            elif payload.status == "open":
                ack_at = None
                res_at = None

            conn.execute(
                """
                UPDATE alerts SET
                    status = ?,
                    acknowledged_at = ?,
                    resolved_at = ?,
                    updated_at = ?,
                    updated_by = ?,
                    notes = COALESCE(?, notes)
                WHERE alert_id = ?
                """,
                (
                    payload.status,
                    ack_at,
                    res_at,
                    now_iso,
                    payload.updated_by,
                    payload.notes,
                    alert_id,
                ),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            return _row_to_alert(updated) if updated else None
