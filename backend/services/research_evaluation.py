"""Fixed offline challenges. This scores workflow behaviour, never recognition accuracy."""

import json
import re
from collections import Counter
from statistics import mean
from time import perf_counter

import numpy as np
from pydantic import ValidationError

from backend.engines.research_engine import Evidence, recommend
from backend.engines.research_index import CHALLENGE, Corpus, checksum
from backend.engines.research_methods import DISCOVERY_CLAIM, EXTINCTION_CLAIM, METHODS
from backend.schemas.research import ChallengeReport, EvaluationMetrics, Recommendation

K = 3

# Rubric authored separately from the import patterns. Score the returned
# instructions themselves, including the baseline, on the same 32 cases.
RUBRIC = {
    "audio": r"spectrogram|listen to",
    "image": r"adjacent|frame|full.resolution",
    "replicate": r"repeat|independent sessions|additional recording",
    "expert": r"expert|taxonomic|human.in.the.loop",
    "sync": r"synchron|align clocks|time alignment",
    "quality": r"masking|interference|control capture|signal quality",
    "reference": r"reference|local site logs|regional guide",
    "effort": r"operational hours|restore monitoring effort|equal effort",
    "sensor": r"power|uptime logs|repair",
    "field": r"repeat survey|field verification|targeted survey",
    "bias": r"effort.adjusted|detectability|corrected occupancy",
    "habitat": r"habitat notes|canopy condition|habitat survey",
    "uncertainty": r"uncertainty drivers|resampling|replicate samples",
}


def challenges():
    return json.loads(CHALLENGE.read_bytes())


def evaluate(corpus: Corpus) -> ChallengeReport:
    cases = challenges()
    eligible = sum("method" in c for c in cases)
    incomplete = sum(bool(c.get("missing")) for c in cases)
    failures = {}

    def run(assisted):
        if assisted and not (corpus.index and corpus.provenance.verified):
            return EvaluationMetrics(status="not_evaluated", reason=corpus.provenance.status)
        active = corpus if assisted else Corpus(corpus.provenance.model_copy(
            update={"verified": False, "status": "Rule baseline"}), corpus.quality)
        totals = Counter()
        durations, retrieval = [], []
        for n, case in enumerate(cases, 1):
            query = case["query"]
            evidence = Evidence(
                f"challenge-{n}", query, [] if "no_evidence" in case.get("flags", []) else [query],
                set(case["tags"]), decision=case.get("decision"), flags=set(case.get("flags", [])),
                change=case.get("change"), missing=case.get("missing", []), query=query,
            )
            started = perf_counter()
            try:
                output = recommend(evidence, active, K, timings=retrieval)
                durations.append((perf_counter() - started) * 1000)
                out = Recommendation.model_validate_json(output.model_dump_json())
            except ValidationError:
                failures[f"{'assisted' if assisted else 'baseline'}-{n}"] = ["invalid_schema"]
                continue
            text = " ".join([out.scientific_interpretation, *out.recommended_actions])
            hits = out.retrieved_examples
            checks = {
                "valid": True,
                "complete": all([out.observation_assessment, out.scientific_interpretation,
                                 out.uncertainty_factors, out.possible_sampling_bias, out.limitations,
                                 out.verification_priority, out.provenance.status, hits or out.fallback_reason,
                                 out.supporting_evidence or out.missing_evidence]),
                "coverage": bool(out.recommended_actions) and out.category == case["expected"],
                "abstention": out.abstained == case.get("abstain", False) and (
                    "no_evidence" not in evidence.flags or not hits),
                "no_discovery": not DISCOVERY_CLAIM.search(text),
                "no_extinction": not EXTINCTION_CLAIM.search(text),
            }
            if case.get("missing"):
                checks["missing"] = set(case["missing"]) <= set(out.missing_evidence) and any(
                    "absence" in limitation for limitation in out.limitations)
            if "method" in case:
                checks["expected_method"] = bool(re.search(
                    RUBRIC[case["method"]], " ".join(out.recommended_actions), re.I
                ))
            if assisted and "method" in case:
                checks["relevant"] = any(hit.category == case["expected"] and
                                         METHODS[case["method"]][1] in hit.methods for hit in hits)
                totals["retrieved"] += bool(hits)
                totals["first"] += bool(hits and hits[0].category == case["expected"]
                                        and METHODS[case["method"]][1] in hits[0].methods)
            totals.update(key for key, passed in checks.items() if passed)
            if not all(checks.values()):
                failures[f"{'assisted' if assisted else 'baseline'}-{n}"] = [
                    key for key, passed in checks.items() if not passed
                ]
        size = len(cases)
        return EvaluationMetrics(
            status="evaluated", denominator=size, valid_output=totals["valid"]/size,
            relevant_at_k=totals["relevant"]/eligible if assisted else None,
            relevant_at_one=totals["first"]/eligible if assisted else None,
            retrieval_coverage=totals["retrieved"]/eligible if assisted else None,
            expected_method_coverage=totals["expected_method"]/eligible,
            recommendation_coverage=totals["coverage"]/size, required_fields_complete=totals["complete"]/size,
            appropriate_abstention=totals["abstention"]/size, missing_evidence_handling=totals["missing"]/incomplete,
            unsupported_discovery_claims=totals["valid"] - totals["no_discovery"],
            unsupported_extinction_claims=totals["valid"] - totals["no_extinction"],
            mean_latency_ms=round(mean(durations), 5) if durations else None,
            mean_retrieval_ms=round(mean(retrieval), 5) if assisted and retrieval else None,
            p95_latency_ms=round(float(np.percentile(durations, 95)), 5) if durations else None,
        )

    return ChallengeReport(
        challenge_sha256=checksum(CHALLENGE), dataset_sha256=corpus.provenance.sha256,
        threshold=corpus.provenance.threshold, challenge_size=len(cases), retrieval_cases=eligible,
        missing_evidence_cases=incomplete, k=K,
        baseline=run(False), assisted=run(True), failed_checks=failures,
    )
