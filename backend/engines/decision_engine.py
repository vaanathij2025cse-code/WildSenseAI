"""Declarative, validated, zero-eval wildlife monitoring decision engine."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.core.exceptions import InvalidMediaError, WildSenseError
from backend.repositories.observation_repository import UNCERTAIN_TAXON_RANKS
from backend.schemas.alert import (
    DecisionRule,
    DecisionRulesConfig,
    RuleCondition,
    RuleConditionGroup,
    RuleEvaluationFinding,
    RulePatchRequest,
)
from backend.schemas.observation import PersistentObservation

logger = logging.getLogger("wildsense.engines.decision")

_UNCERTAIN_RANKS = frozenset(UNCERTAIN_TAXON_RANKS)
_UNCERTAIN_TERMS = frozenset({"unknown", "uncertain", "blank", "no cv result"})


def _obs_label_tokens(obs: PersistentObservation) -> set[str]:
    tokens: set[str] = set()
    for raw in (
        obs.canonical_label,
        obs.effective_label,
        obs.model_common_name,
        obs.effective_species,
        obs.model_species,
    ):
        if raw and raw.strip():
            cleaned = raw.strip().lower()
            tokens.add(cleaned)
            for part in cleaned.split("+"):
                if part.strip():
                    tokens.add(part.strip())
    for cand in obs.candidates:
        if cand.common_name.strip():
            tokens.add(cand.common_name.strip().lower())
        if cand.scientific_name and cand.scientific_name.strip():
            tokens.add(cand.scientific_name.strip().lower())
    return tokens


def _obs_time_utc(obs: PersistentObservation):
    dt = obs.capture_timestamp or obs.created_at
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _is_uncertain_observation(obs: PersistentObservation) -> bool:
    if obs.verification_status in {"confirmed", "rejected"}:
        return False
    if obs.verification_status == "uncertain":
        return True
    if bool(obs.metadata.get("uncertain", False)):
        return True
    rank = (obs.effective_taxon_rank or obs.model_taxon_rank or "").strip().lower()
    if not rank or rank in _UNCERTAIN_RANKS:
        return True
    if obs.effective_label.strip().lower() in _UNCERTAIN_TERMS:
        return True
    return False


class DecisionEngine:
    """Evaluates declarative AND/OR wildlife rules without dynamic code execution."""

    def __init__(self, rules_path: Path) -> None:
        self.rules_path = Path(rules_path)
        self._lock = threading.Lock()
        self._config = self._load_and_validate()

    def _load_and_validate(self) -> DecisionRulesConfig:
        if not self.rules_path.is_file():
            raise WildSenseError(f"Decision rules configuration not found at '{self.rules_path}'.")
        try:
            payload = json.loads(self.rules_path.read_text(encoding="utf-8"))
            return DecisionRulesConfig.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise InvalidMediaError(
                f"Invalid decision rules configuration '{self.rules_path}': {exc}"
            ) from exc

    def reload(self) -> DecisionRulesConfig:
        """Reload and validate decision rules from disk."""
        with self._lock:
            self._config = self._load_and_validate()
            return self._config

    def list_rules(self) -> list[DecisionRule]:
        """Return all configured decision rules in definition order."""
        with self._lock:
            return [r.model_copy(deep=True) for r in self._config.rules]

    def get_rule(self, rule_id: str) -> DecisionRule | None:
        """Look up one rule by rule_id."""
        with self._lock:
            for rule in self._config.rules:
                if rule.rule_id == rule_id:
                    return rule.model_copy(deep=True)
        return None

    def patch_rule(self, rule_id: str, patch: RulePatchRequest) -> DecisionRule | None:
        """Update allowed rule fields, validate, and persist back to JSON."""
        with self._lock:
            for idx, rule in enumerate(self._config.rules):
                if rule.rule_id == rule_id:
                    updates = patch.model_dump(exclude_none=True)
                    updated = rule.model_copy(update=updates)
                    # Re-validate complete config structure before persisting.
                    new_rules = list(self._config.rules)
                    new_rules[idx] = updated
                    validated = DecisionRulesConfig(
                        schema_version=self._config.schema_version,
                        rules=new_rules,
                    )
                    self.rules_path.parent.mkdir(parents=True, exist_ok=True)
                    self.rules_path.write_text(
                        json.dumps(validated.model_dump(mode="json"), indent=2) + "\n",
                        encoding="utf-8",
                    )
                    self._config = validated
                    return updated.model_copy(deep=True)
        return None

    def _eval_condition(
        self,
        cond: RuleCondition,
        obs: PersistentObservation,
        *,
        context_observations: list[PersistentObservation],
        zone_history_checker: Callable[[str, str, str], bool] | None,
    ) -> tuple[bool, list[str], list[str]]:
        """Evaluate all non-None fields of one RuleCondition conjunctively."""
        reasons: list[str] = []
        linked_ids: list[str] = []

        if cond.labels is not None:
            wanted = {l.strip().lower() for l in cond.labels}
            obs_lbls = _obs_label_tokens(obs)
            matched_lbls = sorted(wanted & obs_lbls)
            if not matched_lbls:
                return False, [], []
            reasons.append(f"label matched {matched_lbls}")

        if cond.species is not None:
            wanted_sp = {s.strip().lower() for s in cond.species}
            sp_candidates = {
                s.strip().lower()
                for s in (obs.effective_species, obs.model_species)
                if s and s.strip()
            }
            matched_sp = sorted(wanted_sp & sp_candidates)
            if not matched_sp:
                return False, [], []
            reasons.append(f"species matched {matched_sp}")

        if cond.taxon_ranks is not None:
            wanted_ranks = {r.strip().lower() for r in cond.taxon_ranks}
            obs_rank = (obs.effective_taxon_rank or obs.model_taxon_rank or "unknown").strip().lower()
            if obs_rank not in wanted_ranks:
                return False, [], []
            reasons.append(f"taxon_rank='{obs_rank}'")

        if cond.min_confidence is not None:
            if obs.max_confidence < cond.min_confidence:
                return False, [], []
            reasons.append(f"confidence={obs.max_confidence:.2f} >= {cond.min_confidence:.2f}")

        if cond.max_confidence is not None:
            if obs.max_confidence > cond.max_confidence:
                return False, [], []
            reasons.append(f"confidence={obs.max_confidence:.2f} <= {cond.max_confidence:.2f}")

        if cond.required_modalities is not None:
            obs_mods = {m.strip().lower() for m in obs.modalities}
            req_mods = {m.strip().lower() for m in cond.required_modalities}
            if not req_mods.issubset(obs_mods):
                return False, [], []
            reasons.append(f"modalities matched {sorted(req_mods)}")

        if cond.evidence_relationships is not None:
            allowed_rels = {r.strip().lower() for r in cond.evidence_relationships}
            if obs.evidence_relationship.strip().lower() not in allowed_rels:
                return False, [], []
            reasons.append(f"evidence_relationship='{obs.evidence_relationship}'")

        if cond.sensor_zones is not None:
            allowed_zones = {z.strip().lower() for z in cond.sensor_zones}
            obs_zone = (obs.sensor_zone or "").strip().lower()
            if not obs_zone or obs_zone not in allowed_zones:
                return False, [], []
            reasons.append(f"sensor_zone='{obs.sensor_zone}'")

        if cond.hours_utc is not None:
            hour = _obs_time_utc(obs).hour
            if hour not in set(cond.hours_utc):
                return False, [], []
            reasons.append(f"hour_utc={hour:02d}")

        if cond.min_anomaly_score is not None:
            raw_score = obs.metadata.get("anomaly_score")
            if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
                return False, [], []
            if float(raw_score) < cond.min_anomaly_score:
                return False, [], []
            reasons.append(f"anomaly_score={float(raw_score):.3f} >= {cond.min_anomaly_score:.2f}")

        if cond.uncertain_identification is not None:
            is_unc = _is_uncertain_observation(obs)
            if is_unc != cond.uncertain_identification:
                return False, [], []
            reasons.append(f"uncertain_identification={is_unc}")

        if cond.first_species_in_zone is not None:
            sp = obs.effective_species
            zone = obs.sensor_zone
            if not sp or not zone:
                return False, [], []
            rank = (obs.effective_taxon_rank or obs.model_taxon_rank or "").strip().lower()
            if rank not in {"species", "subspecies"}:
                return False, [], []
            seen_in_db = (
                zone_history_checker(sp, zone, obs.observation_id)
                if zone_history_checker is not None
                else False
            )
            obs_t = _obs_time_utc(obs)
            seen_earlier_in_batch = any(
                o.observation_id != obs.observation_id
                and (o.effective_species or "").strip().lower() == sp.strip().lower()
                and (o.sensor_zone or "").strip().lower() == zone.strip().lower()
                and (_obs_time_utc(o) < obs_t or (_obs_time_utc(o) == obs_t and o.observation_id < obs.observation_id))
                for o in context_observations
            )
            is_first = not (seen_in_db or seen_earlier_in_batch)
            if is_first != cond.first_species_in_zone:
                return False, [], []
            reasons.append(f"first_zone_record({sp} in {zone})={is_first}")

        if cond.co_occurring_labels is not None:
            wanted_co = {l.strip().lower() for l in cond.co_occurring_labels}
            obs_t = _obs_time_utc(obs)
            obs_zone = (obs.sensor_zone or "").strip().lower()
            matched_co: list[PersistentObservation] = []
            for other in context_observations:
                if other.observation_id == obs.observation_id:
                    continue
                if cond.same_zone_required:
                    other_zone = (other.sensor_zone or "").strip().lower()
                    if not obs_zone or obs_zone != other_zone:
                        continue
                if abs((_obs_time_utc(other) - obs_t).total_seconds()) > cond.co_occurrence_window_sec:
                    continue
                if wanted_co & _obs_label_tokens(other):
                    matched_co.append(other)
            if not matched_co:
                return False, [], []
            linked_ids.extend(o.observation_id for o in matched_co)
            reasons.append(
                f"co_occurring={sorted({o.effective_label for o in matched_co})} within {cond.co_occurrence_window_sec}s"
            )

        if cond.min_repeat_count is not None:
            obs_t = _obs_time_utc(obs)
            obs_zone = (obs.sensor_zone or "").strip().lower()
            key_lbl = (obs.effective_species or obs.effective_label).strip().lower()
            repeats = [
                other
                for other in context_observations
                if (other.effective_species or other.effective_label).strip().lower() == key_lbl
                and (other.sensor_zone or "").strip().lower() == obs_zone
                and abs((_obs_time_utc(other) - obs_t).total_seconds()) <= cond.repeat_window_sec
            ]
            if len(repeats) < cond.min_repeat_count:
                return False, [], []
            linked_ids.extend(o.observation_id for o in repeats)
            reasons.append(
                f"repeat_count={len(repeats)} >= {cond.min_repeat_count} within {cond.repeat_window_sec}s"
            )

        return bool(reasons), reasons, linked_ids

    def _eval_group(
        self,
        group: RuleConditionGroup,
        obs: PersistentObservation,
        *,
        context_observations: list[PersistentObservation],
        zone_history_checker: Callable[[str, str, str], bool] | None,
    ) -> tuple[bool, list[str], list[str]]:
        """Recursively evaluate AND/OR condition groups."""
        results: list[tuple[bool, list[str], list[str]]] = []
        for cond in group.conditions:
            results.append(
                self._eval_condition(
                    cond,
                    obs,
                    context_observations=context_observations,
                    zone_history_checker=zone_history_checker,
                )
            )
        for sub in group.groups:
            results.append(
                self._eval_group(
                    sub,
                    obs,
                    context_observations=context_observations,
                    zone_history_checker=zone_history_checker,
                )
            )

        if not results:
            return False, [], []

        if group.logic == "AND":
            if all(ok for ok, _, _ in results):
                reasons = [r for _, rs, _ in results for r in rs]
                links = [oid for _, _, lks in results for oid in lks]
                return True, reasons, links
            return False, [], []

        # OR group: pass if any child matched and gather explanations from matching children.
        matched_children = [(rs, lks) for ok, rs, lks in results if ok]
        if not matched_children:
            return False, [], []
        reasons = [r for rs, _ in matched_children for r in rs]
        links = [oid for _, lks in matched_children for oid in lks]
        return True, reasons, links

    def evaluate(
        self,
        observations: list[PersistentObservation],
        *,
        context_observations: list[PersistentObservation] | None = None,
        rule_ids: list[str] | None = None,
        zone_history_checker: Callable[[str, str, str], bool] | None = None,
    ) -> list[RuleEvaluationFinding]:
        """Evaluate enabled declarative rules against target observations and return findings."""
        if not observations:
            return []

        ctx_pool = context_observations if context_observations is not None else observations
        allowed_rule_ids = set(rule_ids) if rule_ids is not None else None
        rules = [
            r
            for r in self.list_rules()
            if r.enabled and (allowed_rule_ids is None or r.rule_id in allowed_rule_ids)
        ]

        findings: list[RuleEvaluationFinding] = []
        seen_rule_obs_sets: set[tuple[str, tuple[str, ...]]] = set()

        for rule in rules:
            for obs in observations:
                matched, reasons, linked = self._eval_group(
                    rule.condition_group,
                    obs,
                    context_observations=ctx_pool,
                    zone_history_checker=zone_history_checker,
                )
                if not matched:
                    continue

                obs_group = tuple(sorted({obs.observation_id, *linked}))
                dedup_pair = (rule.rule_id, obs_group)
                if dedup_pair in seen_rule_obs_sets:
                    continue
                seen_rule_obs_sets.add(dedup_pair)

                subject_lbl = obs.effective_species or obs.effective_label
                zone_txt = obs.sensor_zone or "unknown_zone"
                title = f"{rule.name}: {subject_lbl} ({zone_txt})"
                explanation = (
                    f"{rule.description} Triggered on '{subject_lbl}' "
                    f"[{'; '.join(dict.fromkeys(reasons))}]."
                )
                findings.append(
                    RuleEvaluationFinding(
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        profile=rule.profile,
                        severity=rule.severity,
                        title=title,
                        explanation=explanation,
                        matched_reasons=list(dict.fromkeys(reasons)),
                        recommended_action=rule.recommended_action,
                        observation_ids=list(obs_group),
                        supporting_evidence={
                            "label": obs.effective_label,
                            "species": obs.effective_species,
                            "taxon_rank": obs.effective_taxon_rank,
                            "confidence": obs.max_confidence,
                            "modalities": obs.modalities,
                            "sensor_zone": obs.sensor_zone,
                            "model_scores": obs.model_scores,
                            "matched_reasons": list(dict.fromkeys(reasons)),
                        },
                    )
                )

        return findings
