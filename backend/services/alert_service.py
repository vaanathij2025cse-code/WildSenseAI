"""Service managing declarative rule evaluation and local SQLite alert lifecycle."""

from __future__ import annotations

from backend.core.config import Settings, get_settings
from backend.engines.decision_engine import DecisionEngine
from backend.repositories.alert_repository import AlertRepository
from backend.schemas.alert import (
    AlertRecord,
    AlertStatusUpdateRequest,
    DecisionRule,
    EvaluateRulesResponse,
    PaginatedAlertsResponse,
    RuleEvaluationFinding,
    RulePatchRequest,
)
from backend.schemas.observation import PersistentObservation


class AlertService:
    """Coordinates DecisionEngine evaluation with AlertRepository persistence & cooldowns."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        alert_repo: AlertRepository | None = None,
        decision_engine: DecisionEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.alert_repo = alert_repo or AlertRepository(self.settings.sqlite_db_path)
        self.decision_engine = decision_engine or DecisionEngine(self.settings.decision_rules_path)

    def list_rules(self) -> list[DecisionRule]:
        return self.decision_engine.list_rules()

    def patch_rule(self, rule_id: str, patch: RulePatchRequest) -> DecisionRule | None:
        return self.decision_engine.patch_rule(rule_id, patch)

    def evaluate_observations(
        self,
        observations: list[PersistentObservation],
        *,
        context_observations: list[PersistentObservation] | None = None,
        rule_ids: list[str] | None = None,
        persist_alerts: bool = True,
        zone_history_checker=None,
    ) -> EvaluateRulesResponse:
        """Evaluate rules over observations and persist non-suppressed local alerts."""
        findings = self.decision_engine.evaluate(
            observations,
            context_observations=context_observations,
            rule_ids=rule_ids,
            zone_history_checker=zone_history_checker,
        )

        rules_by_id = {r.rule_id: r for r in self.decision_engine.list_rules()}
        created_alerts: list[AlertRecord] = []
        suppressed_count = 0
        final_findings: list[RuleEvaluationFinding] = []

        for finding in findings:
            rule = rules_by_id.get(finding.rule_id)
            cooldown = rule.cooldown_sec if rule is not None else 300
            if persist_alerts:
                created, suppressed = self.alert_repo.create_with_cooldown(
                    finding, cooldown_sec=cooldown
                )
                if suppressed:
                    suppressed_count += 1
                    finding = finding.model_copy(update={"suppressed_by_cooldown": True})
                elif created is not None:
                    created_alerts.append(created)
            final_findings.append(finding)

        evaluated_rules_cnt = len(
            [
                r
                for r in rules_by_id.values()
                if r.enabled and (rule_ids is None or r.rule_id in set(rule_ids))
            ]
        )
        return EvaluateRulesResponse(
            evaluated_observations=len(observations),
            evaluated_rules=evaluated_rules_cnt,
            findings=final_findings,
            created_alerts=created_alerts,
            suppressed_count=suppressed_count,
        )

    def list_alerts(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        rule_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> PaginatedAlertsResponse:
        return self.alert_repo.list_alerts(
            status=status, severity=severity, rule_id=rule_id, limit=limit, offset=offset
        )

    def get_alert(self, alert_id: str) -> AlertRecord | None:
        return self.alert_repo.get_alert(alert_id)

    def update_alert_status(
        self, alert_id: str, payload: AlertStatusUpdateRequest
    ) -> AlertRecord | None:
        return self.alert_repo.update_status(alert_id, payload)
