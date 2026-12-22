"""Evidence-first guidance. The model verdict and field allocation are read-only."""

from dataclasses import dataclass, field
from time import perf_counter

from backend.engines.ghost_intelligence_engine import VERIFICATION_ACTIONS
from backend.engines.open_set_engine import investigation_guidance
from backend.engines.research_index import Corpus
from backend.engines.research_methods import METHODS
from backend.schemas.research import Category, Recommendation

# Interpretation, first fallback method, review priority.
GUIDANCE = {
    "known_species": ("Check the reported identification against local records before updating a species list.", "reference", "low"),
    "potentially_unfamiliar_biology": ("The biological signal warrants review. Limited reference coverage and environmental interference can mimic novelty.", "expert", "high"),
    "environmental_noise": ("Background activity can mask a call or trigger a detector. Retain a control sample.", "quality", "low"),
    "conflict": ("Incompatible evidence may reflect different individuals, interference or unsynchronised sensors.", "sync", "high"),
    "low_quality": ("Weak or degraded input limits interpretation of diagnostic traits.", "replicate", "medium"),
    "missing_modality": ("Independent corroboration is unavailable. Preserve the single-source observation.", "replicate", "medium"),
    "ambiguous": ("Available evidence cannot resolve the identification. Keep the observation unassigned.", "review", "medium"),
    "low_effort": ("Limited monitoring can account for missed detections. Restore coverage before comparing periods.", "effort", "high"),
    "sensor_failure": ("Survey interruptions can hide activity. Resolve equipment issues before ecological interpretation.", "sensor", "high"),
    "apparent_loss": ("Missed detections may reflect changes in detectability. Check operational coverage first.", "effort", "medium"),
    "potential_local_loss": ("The trajectory warrants ecological investigation. Persistence remains possible despite a decline.", "field", "high"),
    "sampling_bias": ("Survey effort or detector changes can alter apparent richness. Regional associations cannot establish causality.", "bias", "high"),
    "habitat_disturbance": ("Habitat change is a possible driver. Compare matched sites before attributing a cause.", "habitat", "medium"),
    "verification": ("Use the optimizer allocation to direct field checks. Preserve regional coverage and the approved budget.", "field", "high"),
    "uncertainty": ("Inspect replicate variability and disagreement before drawing conclusions about presence.", "uncertainty", "medium"),
    "occupancy": ("Occupancy estimates describe possible presence and cannot establish local absence.", "bias", "medium"),
}


@dataclass
class Evidence:
    source_id: str
    assessment: str
    facts: list[str]
    tags: set[str]
    decision: str | None = None
    change: str | None = None
    flags: set[str] = field(default_factory=set)
    missing: list[str] = field(default_factory=list)
    uncertainty: list[str] = field(default_factory=list)
    bias: list[str] = field(default_factory=list)
    query: str = ""

    def category(self) -> Category:
        if self.decision:
            if "conflicting" in self.flags:
                return "conflict"
            if "degraded" in self.flags:
                return "low_quality"
            if (self.decision == "ambiguous" and self.tags & {"audio", "image"}
                    and {"audio", "image"}.intersection(self.missing)):
                return "missing_modality"
            return self.decision
        if "failed" in self.flags:
            return "sensor_failure"
        if "plan" in self.flags:
            return "verification"
        if "trend" in self.flags:
            return "sampling_bias"
        if "entropy" in self.flags:
            return "uncertainty"
        if self.change == "potential_local_loss":
            return "potential_local_loss"
        if self.change in {"temporary_non_detection", "apparent_decline_monitoring_change"}:
            return "apparent_loss"
        if "low_monitoring_effort" in self.flags:
            return "low_effort"
        if "disturbed" in self.flags:
            return "habitat_disturbance"
        return "occupancy"


def recommend(e: Evidence, corpus: Corpus, k: int = 3, *, timings: list[float] | None = None) -> Recommendation:
    category = e.category()
    interpretation, method, priority = GUIDANCE[category]
    # Do not generate a species or loss judgement when observations are insufficient.
    insufficient = not e.facts or "no_evidence" in e.flags
    abstain = insufficient or category in {"ambiguous", "low_quality", "missing_modality", "conflict", "sensor_failure"}
    missing = list(e.missing)
    if insufficient and not missing:
        missing = ["Usable observation evidence"]
    query = e.query or " ".join([e.assessment, *e.facts, *e.uncertainty, *sorted(e.tags)])
    started = perf_counter()
    hits = []
    if corpus.index and corpus.provenance.verified and not insufficient:
        hits = corpus.index.search(query, category, k, corpus.provenance.threshold, e.tags,
                                   allow_field="outside_plan" not in e.flags)
    if timings is not None:
        timings.append((perf_counter() - started) * 1000)
    fallback = None
    if not hits:
        fallback = ("Insufficient observation evidence" if insufficient else
                    corpus.provenance.status if not corpus.index else "No sufficiently similar compatible example")

    actions = []
    # Reuse the same rule functions as both missions. No free-form completion
    # or client-supplied recommendation is emitted as an instruction.
    if e.decision and not insufficient:
        if e.decision == "potentially_unfamiliar_biology" and "audio" not in e.tags:
            actions.append(METHODS["reference"][1])
        else:
            actions.append(investigation_guidance(e.decision))
    if e.change in VERIFICATION_ACTIONS and category in {"potential_local_loss", "apparent_loss"}:
        actions.append(VERIFICATION_ACTIONS[e.change])
    if insufficient and category != "sensor_failure":
        actions.append("Recover the original evidence or repeat collection before interpretation.")
    elif category != "potential_local_loss" or not actions:
        actions.append(METHODS[method][1])
    if "low_monitoring_effort" in e.flags:
        actions.insert(0, METHODS["effort"][1])
    if "failed" in e.flags or "interrupted" in e.flags:
        actions.insert(0, METHODS["sensor"][1])
    if e.decision == "potentially_unfamiliar_biology":
        actions.extend([METHODS["expert"][1], METHODS["quality"][1],
                        "Collect synchronized audio and camera recordings in independent sessions."])
    if missing and e.decision:
        actions.append("Seek additional evidence where possible (" + ", ".join(missing) + ").")
    if "outside_plan" in e.flags:
        actions = [a for a in actions if "field" not in a.lower() and "schedule" not in a.lower()]
        actions.insert(0, "Review remotely. This site has no allocation in the official field plan.")
        if category == "potential_local_loss":
            actions.append("Compare the sequence of survey records with nearby sites and review habitat change.")
    for hit in hits:
        actions.extend(hit.methods)
    return Recommendation(
        source_id=e.source_id, category=category, observation_assessment=e.assessment,
        supporting_evidence=e.facts,
        scientific_interpretation=("Withhold interpretation until usable evidence is available."
                                   if insufficient and category != "sensor_failure" else interpretation),
        uncertainty_factors=e.uncertainty or ["Independent field confirmation remains outstanding."],
        missing_evidence=missing,
        possible_sampling_bias=e.bias or ["Detection conditions and reference coverage may limit representativeness."],
        recommended_actions=list(dict.fromkeys(actions)),
        verification_priority=priority, expert_review_required=priority != "low" or abstain,
        retrieved_examples=hits, provenance=corpus.provenance, fallback_reason=fallback, abstained=abstain,
        limitations=[
            "Missing detections cannot establish absence. Novelty is relative to reference coverage.",
            "Similarity measures text overlap only. Synthetic examples provide methods, never ecological evidence.",
            ("Recognition scores retain the original model interpretation." if e.decision else
             "Advisory only. Keep the official 30-unit plan and at least two distinct sites per region."),
        ],
    )
