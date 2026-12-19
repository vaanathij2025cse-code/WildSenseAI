"""Pydantic schemas for configurable decision rules and local alert management."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

AlertSeverity = Literal["info", "low", "medium", "high"]
AlertStatus = Literal["open", "acknowledged", "resolved", "dismissed"]


class RuleCondition(BaseModel):
    """Declarative single predicate evaluated safely without dynamic code execution."""

    labels: list[str] | None = None
    species: list[str] | None = None
    taxon_ranks: list[str] | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    required_modalities: list[str] | None = None
    evidence_relationships: list[str] | None = None
    sensor_zones: list[str] | None = None
    hours_utc: list[int] | None = None
    min_anomaly_score: float | None = Field(default=None, ge=0.0, le=1.0)
    co_occurring_labels: list[str] | None = None
    co_occurrence_window_sec: float = Field(default=600.0, gt=0.0)
    same_zone_required: bool = True
    first_species_in_zone: bool | None = None
    uncertain_identification: bool | None = None
    min_repeat_count: int | None = Field(default=None, ge=2)
    repeat_window_sec: float = Field(default=600.0, gt=0.0)


class RuleConditionGroup(BaseModel):
    """Recursive AND/OR condition group containing predicates or nested sub-groups."""

    logic: Literal["AND", "OR"] = "AND"
    conditions: list[RuleCondition] = Field(default_factory=list)
    groups: list["RuleConditionGroup"] = Field(default_factory=list)


RuleConditionGroup.model_rebuild()


class DecisionRule(BaseModel):
    """Validated declarative wildlife monitoring decision rule."""

    rule_id: str = Field(..., min_length=1, max_length=80)
    name: str = Field(..., min_length=1)
    profile: Literal[
        "human_wildlife_interaction",
        "biodiversity_monitoring",
        "acoustic_monitoring",
        "multimodal_evidence",
    ]
    enabled: bool = True
    description: str
    severity: AlertSeverity = "info"
    recommended_action: str
    cooldown_sec: int = Field(default=300, ge=0)
    condition_group: RuleConditionGroup


class DecisionRulesConfig(BaseModel):
    """Top-level validated JSON rule configuration file structure."""

    schema_version: str = "1.0"
    rules: list[DecisionRule] = Field(default_factory=list)


class RulePatchRequest(BaseModel):
    """Mutable settings allowed for an existing rule profile via PATCH /api/v1/rules/{rule_id}."""

    enabled: bool | None = None
    severity: AlertSeverity | None = None
    cooldown_sec: int | None = Field(default=None, ge=0)
    recommended_action: str | None = None


class RuleEvaluationFinding(BaseModel):
    """Explainable decision finding emitted when a rule matches target observation(s)."""

    rule_id: str
    rule_name: str
    profile: str
    severity: AlertSeverity
    title: str
    explanation: str
    matched_reasons: list[str] = Field(default_factory=list)
    recommended_action: str
    observation_ids: list[str] = Field(default_factory=list)
    supporting_evidence: dict[str, Any] = Field(default_factory=dict)
    suppressed_by_cooldown: bool = False


class EvaluateRulesRequest(BaseModel):
    """Request to evaluate enabled rules over stored or specific observations."""

    observation_ids: list[str] | None = None
    rule_ids: list[str] | None = None
    persist_alerts: bool = True
    limit: int = Field(default=200, ge=1, le=2000)


class EvaluateRulesResponse(BaseModel):
    """Summary of evaluated rules, generated alerts, and cooldown suppressions."""

    evaluated_observations: int = Field(..., ge=0)
    evaluated_rules: int = Field(..., ge=0)
    findings: list[RuleEvaluationFinding] = Field(default_factory=list)
    created_alerts: list["AlertRecord"] = Field(default_factory=list)
    suppressed_count: int = Field(default=0, ge=0)


class AlertRecord(BaseModel):
    """Local persisted alert created by a triggered decision rule."""

    alert_id: str = Field(default_factory=lambda: str(uuid4()))
    rule_id: str
    rule_name: str
    severity: AlertSeverity
    title: str
    explanation: str
    recommended_action: str
    observation_ids: list[str] = Field(default_factory=list)
    supporting_evidence: dict[str, Any] = Field(default_factory=dict)
    status: AlertStatus = "open"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_by: str | None = None
    notes: str | None = None


class AlertStatusUpdateRequest(BaseModel):
    """Human review update for a local alert lifecycle status."""

    status: AlertStatus
    updated_by: str | None = None
    notes: str | None = None


class PaginatedAlertsResponse(BaseModel):
    """Paginated local alert list returned by GET /api/v1/alerts."""

    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)
    items: list[AlertRecord] = Field(default_factory=list)


EvaluateRulesResponse.model_rebuild()
