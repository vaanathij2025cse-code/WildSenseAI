"""Scientific Investigation Copilot & Adaption artifact/evaluation orchestration service."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from backend.core.config import Settings, get_settings
from backend.integrations.adaption_client import validate_reasoning_grounding
from backend.schemas.discovery import DiscoveryAnalysisResponse
from backend.schemas.scientific_reasoning import (
    AdaptionArtifactValidationSummary,
    AdaptionEvaluationResponse,
    AdaptionIntegrationState,
    AdaptionStatusResponse,
    ContributingArtifactRef,
    DatasetValidationReport,
    ReasoningCompletion,
    ReasoningDatasetRecord,
    ReasoningEvaluatorMetrics,
    ReasoningSource,
    ResearchStatusResponse,
    ScientificExplainRequest,
    ScientificExplanationResponse,
)

logger = logging.getLogger("wildsense.services.scientific_reasoning")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_DEFAULT_MANUAL_STEPS = [
    "1. Sign in at https://adaptionlabs.ai/ and open Adaptive Data -> New Dataset.",
    "2. Upload datasets/adaption_reasoning/reasoning_adaption_upload.jsonl (development records only; frozen test excluded).",
    "3. Map columns: prompt='prompt', completion='completion', context=['context'].",
    "4. Run an estimate-first optimization recipe and verify credit cost before clicking Run.",
    "5. Export the optimized dataset as JSONL and import via scripts/run_adaption_pipeline.py --mode import-artifact --artifact-file <path>.",
]


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2}


def _record_feature_text(record: dict[str, Any]) -> str:
    ctx = record.get("context") or {}
    bio = ctx.get("biological_evidence") or {}
    env = ctx.get("environmental_evidence") or {}
    mod = ctx.get("modality_availability") or {}
    nov = ctx.get("novelty_indicators") or {}
    ref = ctx.get("reference_similarity") or {}
    parts = [
        str(ctx.get("decision_category") or ""),
        str(ctx.get("supported_taxonomic_rank") or ""),
        str(record.get("scenario_group") or ""),
        " ".join(mod.get("modalities_analyzed") or []),
        str(mod.get("multimodal_relationship") or ""),
        str(ref.get("status") or ""),
        str(nov.get("novelty_basis") or ""),
        " ".join(bio.get("camera_animal_detections") or []),
        " ".join(bio.get("acoustic_biological_classes") or []),
        " ".join(env.get("natural_environmental") or []),
        " ".join(env.get("anthropogenic_or_artefact") or []),
    ]
    return " ".join(parts)


def _query_feature_text(res: DiscoveryAnalysisResponse) -> str:
    parts = [
        res.decision_category,
        res.supported_taxonomic_rank,
        " ".join(res.modality_availability.modalities_analyzed),
        res.modality_availability.multimodal_relationship or "",
        res.reference_similarity.status,
        res.novelty_indicators.novelty_basis,
        " ".join(res.biological_evidence.camera_animal_detections),
        " ".join(res.biological_evidence.acoustic_biological_classes),
        " ".join(res.environmental_evidence.natural_environmental),
        " ".join(res.environmental_evidence.anthropogenic_or_artefact),
    ]
    return " ".join(parts)


class ScientificReasoningService:
    """Grounded Scientific Investigation Copilot with Adaption artifact retrieval & offline fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def dataset_dir(self) -> Path:
        return self.settings.adaption_dataset_dir

    def _rel_display(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.settings.project_root.resolve()).as_posix()
        except ValueError:
            return path.name

    def _load_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        rows.append(item)
                except json.JSONDecodeError:
                    continue
        return rows

    def _load_manifest(self) -> DatasetValidationReport | None:
        manifest_path = self.dataset_dir / "dataset_manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            return DatasetValidationReport.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception:
            return None

    def _load_state(self) -> dict[str, Any]:
        state_path = self.dataset_dir / "adaption_state.json"
        if not state_path.is_file():
            return {}
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _resolve_integration_state(
        self,
        manifest: DatasetValidationReport | None,
        state: dict[str, Any],
        adapted_rows: list[dict[str, Any]],
    ) -> AdaptionIntegrationState:
        explicit = state.get("integration_state")
        if adapted_rows:
            if explicit == "integration_verified":
                return "integration_verified"
            return "artifact_available"
        if explicit in {
            "awaiting_approval",
            "job_running",
            "artifact_available",
            "integration_verified",
            "failed",
        }:
            return explicit  # type: ignore[return-value]
        if manifest is not None and manifest.valid:
            return "dataset_prepared"
        return "not_configured"

    def get_adaption_status(self) -> AdaptionStatusResponse:
        """Report honest Adaption integration status without exposing credentials or fake balances."""
        manifest = self._load_manifest()
        state = self._load_state()
        adapted_path = self.dataset_dir / "adapted_validated.jsonl"
        adapted_rows = self._load_jsonl(adapted_path)
        dev_path = self.dataset_dir / "reasoning_dev.jsonl"
        upload_path = self.dataset_dir / "reasoning_adaption_upload.jsonl"
        eval_path = self.dataset_dir / "reasoning_eval.jsonl"

        integration_state = self._resolve_integration_state(manifest, state, adapted_rows)
        creds = bool(self.settings.adaption_api_key)

        artifact_val: AdaptionArtifactValidationSummary | None = None
        if isinstance(state.get("artifact_validation"), dict):
            try:
                artifact_val = AdaptionArtifactValidationSummary.model_validate(
                    state["artifact_validation"]
                )
            except Exception:
                artifact_val = None

        notes: list[str] = []
        if not creds:
            notes.append(
                "ADAPTION_API_KEY is not configured; automated remote Adaption calls are inactive."
            )
        if not adapted_rows:
            notes.append(
                "The Phase 4 optimized artifact is unavailable. The independent ecological export "
                "has its own validation status."
            )

        return AdaptionStatusResponse(
            integration_state=integration_state,
            credentials_configured=creds,
            api_base_url=self.settings.adaption_api_base_url,
            dataset_prepared=bool(manifest and manifest.valid),
            dev_dataset_path=self._rel_display(dev_path) if dev_path.is_file() else None,
            adaption_upload_path=self._rel_display(upload_path) if upload_path.is_file() else None,
            eval_dataset_path=self._rel_display(eval_path) if eval_path.is_file() else None,
            original_record_count=manifest.dev_count if manifest else 0,
            eval_record_count=manifest.eval_count if manifest else 0,
            real_record_count=manifest.dev_real_count if manifest else 0,
            synthetic_record_count=manifest.dev_synthetic_count if manifest else 0,
            adaption_dataset_id=state.get("adaption_dataset_id"),
            adaption_run_id=state.get("adaption_run_id"),
            actual_operation=state.get("actual_operation"),
            job_status=state.get("job_status"),
            estimated_credits=state.get("estimated_credits"),
            actual_credits_consumed=state.get("actual_credits_consumed"),
            adapted_record_count=len(adapted_rows),
            artifact_sha256=state.get("artifact_sha256"),
            artifact_validation=artifact_val,
            approval_required_for_execution=True,
            manual_dashboard_instructions=list(_DEFAULT_MANUAL_STEPS),
            notes=notes,
        )

    def get_research_status(self) -> ResearchStatusResponse:
        """Return Scientific Investigation Copilot status, corpus sizes, and sample examples."""
        manifest = self._load_manifest()
        state = self._load_state()
        dev_rows = self._load_jsonl(self.dataset_dir / "reasoning_dev.jsonl")
        adapted_rows = self._load_jsonl(self.dataset_dir / "adapted_validated.jsonl")
        eval_rows = self._load_jsonl(self.dataset_dir / "reasoning_eval.jsonl")

        active_source: ReasoningSource = (
            "adaption_enhanced_retrieval" if adapted_rows else "local_baseline"
        )
        integ_state = self._resolve_integration_state(manifest, state, adapted_rows)

        examples: list[dict[str, Any]] = []
        pool = adapted_rows or dev_rows
        seen_cats: set[str] = set()
        for row in pool:
            cat = (row.get("completion") or {}).get("decision_category")
            if cat and cat not in seen_cats:
                seen_cats.add(cat)
                examples.append(
                    {
                        "record_id": row.get("record_id"),
                        "scenario_group": row.get("scenario_group"),
                        "synthetic_status": row.get("synthetic_status"),
                        "decision_category": cat,
                        "evidence_summary": (row.get("completion") or {}).get("evidence_summary"),
                        "recommended_investigation": (row.get("completion") or {}).get(
                            "recommended_investigation"
                        ),
                    }
                )
            if len(examples) >= 4:
                break

        return ResearchStatusResponse(
            active_reasoning_source=active_source,
            adaption_state=integ_state,
            offline_capable=True,
            dev_corpus_records=len(dev_rows),
            adapted_corpus_records=len(adapted_rows),
            eval_corpus_records=len(eval_rows),
            dataset_validation=manifest,
            evaluation_available=self.settings.adaption_evaluation_path.is_file(),
            sample_examples=examples,
            known_limitations=[
                "Retrieval-based Scientific Investigation Copilot is not a fine-tuned language model; AutoScientist fine-tuning requires >= 1,000 rows.",
                "Deterministic BioNovel OpenSetEngine decisions are authoritative and cannot be overridden by the copilot.",
                "Visual embedding similarity remains unavailable until the self-supervised visual learning phase.",
                "Frozen Phase 3 test records are strictly excluded from reasoning corpora and evaluation tuning.",
            ],
        )

    def _retrieve_relevant_records(
        self,
        res: DiscoveryAnalysisResponse,
        *,
        top_k: int = 3,
    ) -> tuple[ReasoningSource, list[tuple[dict[str, Any], float, str]]]:
        """Retrieve relevant Adaption-optimized (or local dev fallback) reasoning examples."""
        adapted_rows = self._load_jsonl(self.dataset_dir / "adapted_validated.jsonl")
        if adapted_rows:
            corpus = adapted_rows
            reasoning_source: ReasoningSource = "adaption_enhanced_retrieval"
            artifact_source = "adaption_optimized_artifact"
        else:
            corpus = self._load_jsonl(self.dataset_dir / "reasoning_dev.jsonl")
            reasoning_source = "local_baseline"
            artifact_source = "local_dev_corpus"

        if not corpus:
            return reasoning_source, []

        q_tokens = _tokenize(_query_feature_text(res))
        scored: list[tuple[dict[str, Any], float, str]] = []
        for row in corpus:
            ctx = row.get("context") or {}
            comp = row.get("completion") or {}
            r_cat = comp.get("decision_category") or ctx.get("decision_category")
            # Restrict retrieval to matching decision category to avoid copying irrelevant guidance.
            if r_cat != res.decision_category:
                continue
            r_tokens = _tokenize(_record_feature_text(row))
            if q_tokens and r_tokens:
                jacc = len(q_tokens & r_tokens) / len(q_tokens | r_tokens)
            else:
                jacc = 0.0
            # Boost exact modality/novelty match without copying foreign species
            r_mods = set((ctx.get("modality_availability") or {}).get("modalities_analyzed") or [])
            q_mods = set(res.modality_availability.modalities_analyzed)
            if r_mods and r_mods == q_mods:
                jacc = min(1.0, jacc + 0.15)
            scored.append((row, round(float(jacc), 4), artifact_source))

        scored.sort(key=lambda item: item[1], reverse=True)
        return reasoning_source, scored[:top_k]

    def explain_observation(self, request: ScientificExplainRequest) -> ScientificExplanationResponse:
        """Produce a grounded investigation explanation strictly preserving BioNovel's decision."""
        res = request.discovery_result
        reasoning_source, retrieved = self._retrieve_relevant_records(
            res, top_k=request.top_k_examples
        )

        mods = ", ".join(res.modality_availability.modalities_analyzed) or "unknown modality"
        top_cand = res.candidate_species[0] if res.candidate_species else None
        cand_sentence = (
            f"Top candidate: {top_cand.scientific_name or top_cand.common_name} "
            f"(rank={top_cand.taxon_rank}, confidence={top_cand.confidence:.2f}, model={top_cand.model_name})."
            if top_cand
            else "No species-level candidate passed reporting criteria."
        )
        primary_reason = res.decision_reasons[0] if res.decision_reasons else f"Decision: {res.decision_category}."
        evidence_summary = f"[{mods}] {primary_reason} {cand_sentence}"

        contradiction_analysis = (
            "; ".join(res.contradicting_evidence)
            if res.contradicting_evidence
            else "No cross-model, cross-modal, or ecological contradictions were detected in the supplied evidence."
        )

        expert_guidance: list[str] = [res.recommended_investigation]
        # Legacy matches remain traceable. Never propagate free-form corpus text.
        from backend.engines.research_engine import recommend
        from backend.engines.research_index import current
        from backend.services.research_evidence import discovery_evidence

        corpus = current(self.settings)
        research = recommend(discovery_evidence(res), corpus, request.top_k_examples)
        if corpus.index:
            retrieved = []
            reasoning_source = "adaption_enhanced_retrieval" if research.retrieved_examples else "local_baseline"
        expert_guidance.extend(a for a in research.recommended_actions if a not in expert_guidance)

        limitations = [
            f"Calibration status is {res.calibration_status.status} ({res.calibration_status.policy_version}); scores are not calibrated probabilities.",
        ]
        if res.reference_similarity.visual_embedding_status == "unavailable_no_extractor":
            limitations.append(
                "Visual embedding similarity is unavailable; visual novelty cannot use nearest-neighbor image embeddings."
            )
        if res.modality_availability.missing_modalities:
            limitations.append(
                f"Missing modalities ({', '.join(res.modality_availability.missing_modalities)}): absence of evidence is not evidence of absence."
            )
        if not res.modality_availability.ecological_context_present:
            limitations.append(
                "Ecological metadata (location/habitat/season) missing; site plausibility checks were skipped."
            )
        if res.novelty_indicators.reference_taxonomic_novelty:
            limitations.append(
                "Reference-level novelty indicates absence from WildSense's local reference index, not global species discovery."
            )

        contributing = [
            ContributingArtifactRef(
                record_id=str(row.get("record_id") or "unknown"),
                scenario_group=str(row.get("scenario_group") or "unknown"),
                synthetic_status=str(row.get("synthetic_status") or "unknown"),
                decision_category=res.decision_category,
                similarity_score=score,
                source=src,  # type: ignore[arg-type]
            )
            for row, score, src in retrieved
        ]

        contributing.extend(
            ContributingArtifactRef(
                record_id=hit.record_id, scenario_group=hit.category, synthetic_status="synthetic_scenario",
                decision_category=res.decision_category, similarity_score=hit.similarity,
                source="adaption_optimized_artifact",
            )
            for hit in research.retrieved_examples
        )
        return ScientificExplanationResponse(
            observation_id=res.observation_id,
            preserved_decision_category=res.decision_category,
            supported_taxonomic_rank=res.supported_taxonomic_rank,
            reasoning_source=reasoning_source,
            evidence_summary=evidence_summary,
            supporting_evidence=list(res.supporting_evidence) or list(res.decision_reasons),
            contradicting_evidence=list(res.contradicting_evidence),
            uncertainty_reasons=list(res.uncertainty_reasons)
            or ["Provisional uncalibrated policy; confirm with human review before biodiversity reporting."],
            contradiction_analysis=contradiction_analysis,
            recommended_investigation=res.recommended_investigation,
            expert_review_guidance=expert_guidance[:4],
            scientific_limitations=list(dict.fromkeys(limitations)),
            contributing_artifacts=contributing,
            provenance={
                "copilot_mode": (
                    "retrieval_over_adaption_optimized_artifact"
                    if reasoning_source == "adaption_enhanced_retrieval"
                    else "deterministic_local_baseline_with_dev_retrieval"
                ),
                "authoritative_decision_engine": "BioNovelOpenSetEngine",
                "decision_overridden": False,
                "reference_version": res.reference_version,
            },
        )

    def _evaluate_corpus(
        self,
        eval_rows: list[dict[str, Any]],
        *,
        use_adapted_only: bool,
    ) -> ReasoningEvaluatorMetrics:
        if not eval_rows:
            return ReasoningEvaluatorMetrics(
                status="not_evaluated",
                denominator=0,
                reason="Reasoning evaluation set is empty or missing.",
            )

        adapted_rows = self._load_jsonl(self.dataset_dir / "adapted_validated.jsonl")
        if use_adapted_only and not adapted_rows:
            return ReasoningEvaluatorMetrics(
                status="not_evaluated",
                denominator=0,
                reason="No real Adaption-optimized artifact has been imported yet; before-and-after comparison awaits Adaption execution.",
            )

        valid_schema = 0
        cat_consistent = 0
        grounded = 0
        unsupported_claims = 0
        contradiction_handled = 0
        contradiction_denom = 0
        uncertainty_complete = 0
        investigation_relevant = 0
        retrieval_hits = 0
        seen_summaries: set[str] = set()
        dup_count = 0

        for row in eval_rows:
            ctx = row.get("context") or {}
            expected_comp = row.get("completion") or {}
            try:
                disc = DiscoveryAnalysisResponse.model_validate(
                    {
                        **ctx,
                        "supporting_evidence": expected_comp.get("supporting_evidence", []),
                        "contradicting_evidence": expected_comp.get("contradicting_evidence", []),
                        "decision_reasons": [expected_comp.get("evidence_summary", "Decision recorded.")],
                        "uncertainty_reasons": expected_comp.get("uncertainty_reasons", []),
                        "recommended_investigation": expected_comp.get(
                            "recommended_investigation",
                            "Review observation media.",
                        ),
                    }
                )
            except Exception:
                continue

            out = self.explain_observation(ScientificExplainRequest(discovery_result=disc))
            try:
                comp = ReasoningCompletion(
                    decision_category=out.preserved_decision_category,
                    evidence_summary=out.evidence_summary,
                    supporting_evidence=out.supporting_evidence,
                    contradicting_evidence=out.contradicting_evidence,
                    uncertainty_reasons=out.uncertainty_reasons,
                    recommended_investigation=out.recommended_investigation,
                    scientific_limitations=out.scientific_limitations,
                )
                valid_schema += 1
            except Exception:
                continue

            if out.preserved_decision_category == expected_comp.get("decision_category"):
                cat_consistent += 1

            g_errs = validate_reasoning_grounding(context=ctx, completion=comp)
            if not g_errs:
                grounded += 1
            else:
                if any("species" in e or "bio" in e for e in g_errs):
                    unsupported_claims += 1

            if ctx.get("contradicting_evidence") or expected_comp.get("contradicting_evidence"):
                contradiction_denom += 1
                if out.contradicting_evidence or "contradict" in out.contradiction_analysis.lower():
                    contradiction_handled += 1

            if len(out.uncertainty_reasons) >= 1 and len(out.scientific_limitations) >= 1:
                uncertainty_complete += 1

            if len(out.recommended_investigation.strip()) >= 15:
                investigation_relevant += 1

            if out.contributing_artifacts:
                retrieval_hits += 1

            norm_sum = out.evidence_summary.strip().lower()
            if norm_sum in seen_summaries:
                dup_count += 1
            seen_summaries.add(norm_sum)

        n = len(eval_rows)
        return ReasoningEvaluatorMetrics(
            status="evaluated",
            denominator=n,
            structured_output_validity_rate=round(valid_schema / n, 4),
            category_consistency_rate=round(cat_consistent / n, 4),
            evidence_grounding_rate=round(grounded / n, 4),
            unsupported_claim_rate=round(unsupported_claims / n, 4),
            contradiction_handling_rate=(
                round(contradiction_handled / contradiction_denom, 4)
                if contradiction_denom > 0
                else 1.0
            ),
            uncertainty_completeness_rate=round(uncertainty_complete / n, 4),
            investigation_relevance_rate=round(investigation_relevant / n, 4),
            retrieval_coverage_rate=round(retrieval_hits / n, 4),
            duplicate_rate=round(dup_count / n, 4),
        )

    def run_evaluation(self, *, save_report: bool = True) -> AdaptionEvaluationResponse:
        """Evaluate baseline (and Adaption-enhanced if available) on isolated reasoning_eval.jsonl."""
        eval_path = self.dataset_dir / "reasoning_eval.jsonl"
        eval_rows = self._load_jsonl(eval_path)
        save_report = save_report and bool(eval_rows)
        manifest = self._load_manifest()

        baseline = self._evaluate_corpus(eval_rows, use_adapted_only=False)
        adapted_eval = self._evaluate_corpus(eval_rows, use_adapted_only=True)

        leakage_ok = bool(
            manifest
            and manifest.leakage_checks.get("dev_eval_sample_overlap") == 0
            and manifest.leakage_checks.get("dev_eval_scenario_group_overlap") == 0
            and manifest.leakage_checks.get("frozen_test_sample_leakage") == 0
        )

        report_rel = "evaluation/results/adaption_evaluation.json"
        eval_sha = (
            hashlib.sha256(eval_path.read_bytes()).hexdigest() if eval_path.is_file() else None
        )
        res = AdaptionEvaluationResponse(
            eval_dataset_path=self._rel_display(eval_path) if eval_path.is_file() else None,
            eval_dataset_sha256=eval_sha,
            eval_denominator=len(eval_rows),
            baseline_metrics=baseline,
            adaption_enhanced_metrics=adapted_eval,
            leakage_verified=leakage_ok,
            human_review_rubric=[
                "Verify every cited species name and confidence value matches original BioNovel model outputs.",
                "Verify higher taxonomic ranks (family/genus) and reference holdouts are never overstated as global species discoveries.",
                "Verify missing modalities, missing ecological context, and contradictions are explicitly explained.",
            ],
            scientific_limitations=[
                "Automated metrics verify schema validity, category preservation, and evidence grounding; they do not substitute for biological field accuracy.",
                "Evaluation set uses calibration-split inference and disjoint synthetic boundary scenarios; frozen Phase 3 test records are never included.",
            ],
            report_path=report_rel if save_report else None,
        )
        if save_report:
            out_path = self.settings.adaption_evaluation_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(res.model_dump(mode="json"), indent=2) + "\n",
                encoding="utf-8",
            )
        return res

    def get_evaluation(self) -> AdaptionEvaluationResponse:
        """Load saved evaluation/results/adaption_evaluation.json or compute if eval set exists."""
        eval_out = self.settings.adaption_evaluation_path
        if eval_out.is_file():
            return AdaptionEvaluationResponse.model_validate_json(
                eval_out.read_text(encoding="utf-8")
            )
        return self.run_evaluation(save_report=False)
