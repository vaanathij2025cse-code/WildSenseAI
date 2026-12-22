"""Read-only adapters for WildSense model results, SQLite history and Ghost exports."""

from backend.core.config import Settings
from backend.engines.ghost_optimizer import _validate_solution
from backend.engines.research_engine import Evidence
from backend.engines.research_methods import normalize
from backend.schemas.discovery import DiscoveryAnalysisResponse
from backend.schemas.observation import PersistentObservation
from backend.schemas.research import GhostQuery, RecommendationRequest
from backend.services.discovery_service import DiscoveryService
from backend.services.ghost_service import GhostDataNotReadyError, GhostPopulationService
from backend.services.observation_service import ObservationService


def media_tags(modalities: list[str]) -> set[str]:
    return {"image" if m in {"video", "visual", "camera"} else
            "audio" if m == "acoustic" else m for m in modalities}


def discovery_evidence(result: DiscoveryAnalysisResponse) -> Evidence:
    availability = result.modality_availability
    tags = media_tags(availability.modalities_analyzed)
    facts = list(result.supporting_evidence)
    for c in result.candidate_species[:3]:
        facts.append(f"{c.model_name} candidate {c.scientific_name or c.common_name} "
                     f"({c.taxon_rank}, model score {c.confidence})")
    missing = list(availability.missing_modalities)
    if not availability.ecological_context_present:
        missing.append("Ecological context")
    flags = set()
    if (availability.multimodal_relationship == "conflicting"
            or any(reason.startswith("Conflicting species predictions") for reason in result.uncertainty_reasons)):
        flags.add("conflicting")
    if not result.signal_quality.overall_acceptable:
        flags.add("degraded")
    if not tags and not result.candidate_species:
        flags.add("no_evidence")
    if result.environmental_evidence.has_environmental_evidence:
        tags.add("noise")
    return Evidence(
        result.observation_id, f"BioNovel · {normalize(result.decision_category)} · {result.supported_taxonomic_rank}",
        facts + result.decision_reasons, tags, decision=result.decision_category, flags=flags, missing=missing,
        uncertainty=[*result.uncertainty_reasons, *result.contradicting_evidence,
                     *result.signal_quality.quality_warnings, f"Calibration {result.calibration_status.status}"],
    )


def observation_evidence(row: PersistentObservation) -> Evidence:
    tags = media_tags(row.modalities or [row.primary_modality])
    flags = set()
    if row.evidence_relationship == "conflicting":
        flags.add("conflicting")
    if row.evidence_strength in {"weak", "low_confidence", "insufficient"}:
        flags.add("degraded")
    decision = "ambiguous"
    if row.model_species and row.model_taxon_rank in {None, "species", "subspecies"}:
        decision = "known_species"
    if normalize(row.canonical_label) in {"rain", "wind", "noise", "machinery", "thunder", "silence"}:
        decision = "environmental_noise"
        tags.add("noise")
    if row.verification_status in {"rejected", "uncertain"}:
        decision = "ambiguous"
        flags.add("degraded")
    facts = [f"{row.model_name} reported {row.model_species or row.canonical_label} "
             f"with maximum score {row.max_confidence}.",
             f"Evidence relationship {row.evidence_relationship}, strength {row.evidence_strength}."]
    if row.corrected_species:
        facts.append(f"Reviewer correction recorded separately as {row.corrected_species}.")
    return Evidence(
        row.observation_id, f"Saved observation · {row.canonical_label} · {row.verification_status}",
        facts, tags, decision=decision, flags=flags,
        missing=sorted({"image", "audio"} - tags) + ([] if row.sensor_zone else ["Site context"]),
        uncertainty=["Archive scores alone cannot establish a new identification."],
    )


def ghost_evidence(service: GhostPopulationService, q: GhostQuery) -> Evidence:
    if service.occupancy_status() != "ready":
        raise GhostDataNotReadyError("Prepare current Ghost predictions and models first")
    pair = dict(site_id=q.site_id, species_id=q.species_id, limit=1)
    wave = dict(**pair, wave=q.wave)

    def first(page):
        if not page["items"]:
            raise LookupError("No matching Ghost site, species and wave")
        return page["items"][0]

    pred = first(service.list_predictions(**wave))
    unc = first(service.list_uncertainty(**wave))
    features = first(service.list_features(**wave))
    plan = service.get_verification_plan()
    sites = service.list_sites(limit=10000)["items"]
    checks = _validate_solution(
        plan["selected_sites"], budget=30, min_per_region=2,
        regions=sorted({r["region"] for r in sites}), valid_ids={r["site_id"] for r in sites},
    )
    selected_ids = {s["site_id"] for s in plan["selected_sites"]}
    if (not checks["feasible"] or checks["total_cost"] != plan["total_cost"]
            or selected_ids != set(plan["selected_site_ids"])):
        raise GhostDataNotReadyError("Regenerate the official verification plan")
    selected = q.site_id in selected_ids
    if q.focus == "verification" and not selected:
        raise LookupError("This site is outside the official verification plan")
    flags = set(pred["quality_flags"])
    tags = {"effort"}
    if not selected:
        flags.add("outside_plan")
    missing = []
    if not features["valid_detection_count"]:
        missing.append("Operational detector visits")
        flags.add("no_evidence")
    if features["failed_surveys"]:
        tags.add("sensor")
        flags.add("interrupted")
        if features["failed_surveys"] >= features["valid_operational_surveys"]:
            flags.add("failed")
    if "high_environmental_interference" in flags:
        tags.add("noise")
    facts = [
        f"{pred['partition']} · {pred['region']} · {pred['model_name']} occupancy {pred['occupancy_probability']}.",
        pred["evidence_summary"],
        f"Failed surveys {features['failed_surveys']} of {features['total_scheduled_surveys']}.",
        f"Official plan {'selected' if selected else 'unselected'} · total cost {plan['total_cost']} of {plan['budget']}.",
    ]
    uncertainty = [f"Predictive entropy {unc['predictive_entropy']}. "
                   f"90% resampling interval {unc['ci_lower_90']} to {unc['ci_upper_90']}.",
                   *[normalize(d) for d in unc["uncertainty_drivers"]]]
    bias = [f"Monitoring effort ratio {features['operational_effort_ratio']}. "
            "Coverage and equipment changes can alter detection rates."]
    change = None
    if q.focus == "verification":
        flags.add("plan")
        site = next(r for r in plan["selected_sites"] if r["site_id"] == q.site_id)
        facts.append(f"Allocated cost {site['audit_cost']} units. Priority score {site['priority_score']}.")
    if q.focus == "uncertainty":
        flags.add("entropy")
    if q.wave == "W3":
        loss = first(service.list_local_loss(**pair))
        change = loss["change_category"]
        facts.extend([loss["evidence_explanation"], f"W0 to W3 local loss probability {loss['loss_probability']}."])
        if loss["disturbance_change"] is not None:
            facts.append(f"Disturbance index change {loss['disturbance_change']:+}.")
            if loss["disturbance_change"] > 0.1:
                flags.add("disturbed")
                tags.add("habitat")
        trend = next((r for r in service.get_trends()["regional_trend_classifications"]
                      if r["region"] == pred["region"]), None)
        if trend:
            facts.append(f"Regional richness change, observed {trend['observed_richness_delta']:+}, "
                         f"corrected {trend['corrected_richness_delta']:+}.")
            bias.append(trend["supporting_evidence"])
            if q.focus == "bias":
                flags.add("trend")
    key = f"{q.site_id} · {q.species_id} · {q.wave}"
    terms = ["survey occupancy monitoring effort", normalize(change or ""), normalize(q.focus)]
    if "low_monitoring_effort" in flags:
        terms.append("reduced coverage limited visits sampling bias")
    if "interrupted" in flags:
        terms.append("failed surveys sensor interruption")
    if "disturbed" in flags:
        terms.append("habitat disturbance")
    if "noise" in tags:
        terms.append("environmental interference")
    if "entropy" in flags:
        terms.append("uncertainty confidence interval")
    return Evidence(key, f"{key} · {q.focus}", facts, tags, query=" ".join(terms), change=change, flags=flags,
                    missing=missing, uncertainty=uncertainty, bias=bias)


def resolve_evidence(settings: Settings, request: RecommendationRequest) -> Evidence:
    if request.ghost:
        return ghost_evidence(GhostPopulationService(settings), request.ghost)
    if request.observation_id:
        row = ObservationService(settings).get_observation(request.observation_id)
        if row is None:
            raise LookupError("Saved observation not found")
        return observation_evidence(row)
    if request.analysis:
        result = DiscoveryService(settings).analyze_payload(request.analysis)
        evidence = discovery_evidence(result)
        fusion = request.analysis.fusion_response
        if fusion and any(obs.evidence_relationship == "conflicting" for obs in fusion.observations):
            evidence.flags.add("conflicting")
        if fusion and fusion.observations:
            evidence.tags.update(media_tags(fusion.modalities_analyzed))
            for obs in fusion.observations[:5]:
                evidence.tags.update(media_tags(obs.modalities))
                evidence.facts.append(f"{obs.canonical_label} · {obs.evidence_relationship} · {obs.evidence_strength}")
            evidence.flags.discard("no_evidence")
            evidence.missing = [m for m in evidence.missing if m not in evidence.tags]
        return evidence
    return discovery_evidence(request.discovery_result)
