"""Ecological biodiversity metrics computed cleanly over standardized wildlife observations."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from backend.schemas.analytics import BiodiversityRequest, BiodiversitySummary
from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusedObservation

_UNKNOWN_TERMS: frozenset[str] = frozenset(
    {
        "",
        "unknown",
        "unidentified",
        "uncertain",
        "blank",
        "no cv result",
        "none",
        "n/a",
        "vehicle",
        "human",
        "person",
    }
)

_HIGHER_TAXON_RANKS: frozenset[str] = frozenset(
    {"kingdom", "phylum", "class", "order", "family", "subfamily", "tribe", "genus"}
)


def _is_confirmed_species_name(
    species: str | None,
    label: str,
    metadata: dict[str, Any],
) -> tuple[bool, str]:
    """Classify taxonomic specificity into species_level | family_or_higher | coarse | unknown."""
    if metadata.get("is_species") is False:
        rank = str(metadata.get("taxon_rank", "")).strip().lower()
        if rank in _HIGHER_TAXON_RANKS:
            return False, "family_or_higher_level"
        return False, "coarse_or_non_species"

    norm_label = label.strip().lower()
    if norm_label in _UNKNOWN_TERMS or (species and species.strip().lower() in _UNKNOWN_TERMS):
        return False, "unknown_or_uncertain"

    if metadata.get("uncertain") is True:
        return False, "unknown_or_uncertain"

    rank = str(metadata.get("taxon_rank", "")).strip().lower()
    if rank in _HIGHER_TAXON_RANKS:
        return False, "family_or_higher_level"

    if species is None or not species.strip():
        return False, "coarse_or_non_species"

    cleaned_species = " ".join(species.strip().split())
    norm_species = cleaned_species.lower()
    if norm_species in _UNKNOWN_TERMS:
        return False, "unknown_or_uncertain"

    # Family rollups typically end in '-idae' or are uninomial without specific epithet.
    tokens = cleaned_species.split(" ")
    if len(tokens) == 1 or norm_species.endswith("idae"):
        return False, "family_or_higher_level"

    if rank in {"species", "subspecies", ""}:
        return True, "species_level"

    return False, "family_or_higher_level"


def _resolve_hour_bucket(
    *,
    event: DetectionEvent | None = None,
    fused: FusedObservation | None = None,
) -> str:
    """Resolve UTC hour bucket ('00'..'23') or 'unknown_timestamp'."""
    if fused is not None:
        ts = fused.observation_interval.start_timestamp
        if ts is None:
            return "unknown_timestamp"
        utc_ts = ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        return f"{utc_ts.hour:02d}"

    assert event is not None
    raw_cap = event.metadata.get("capture_timestamp") or event.metadata.get("recording_start_timestamp")
    ts_val: datetime | None = None
    if isinstance(raw_cap, datetime):
        ts_val = raw_cap
    elif isinstance(raw_cap, str):
        try:
            ts_val = datetime.fromisoformat(raw_cap.replace("Z", "+00:00"))
        except ValueError:
            ts_val = None
    if ts_val is None:
        ts_val = event.timestamp
    if ts_val is None:
        return "unknown_timestamp"
    utc_ts = ts_val.astimezone(timezone.utc) if ts_val.tzinfo else ts_val.replace(tzinfo=timezone.utc)
    return f"{utc_ts.hour:02d}"


class BiodiversityService:
    """Aggregates ecological diversity and spatio-temporal activity summaries cleanly."""

    def compute(self, request: BiodiversityRequest) -> BiodiversitySummary:
        """Compute species richness, Shannon H', Gini-Simpson (1-D), and activity distributions."""
        species_counts: Counter[str] = Counter()
        category_counts: Counter[str] = Counter()
        specificity_counts: Counter[str] = Counter(
            {
                "species_level": 0,
                "family_or_higher_level": 0,
                "coarse_or_non_species": 0,
                "unknown_or_uncertain": 0,
            }
        )
        modality_counts: Counter[str] = Counter()
        temporal_counts: Counter[str] = Counter()
        zone_counts: Counter[str] = Counter()

        verified_ids = set(request.expert_verified_event_ids)
        verified_flags = 0
        unverified_flags = 0
        duplicate_audio_collapsed = 0
        duplicate_video_collapsed = 0

        total_input_records = len(request.events) + len(request.fused_observations)
        deduped_units = 0

        # Deduplicate repeated acoustic windows (and repeated tracked video frames) per source.
        seen_audio_keys: set[tuple[str, str]] = set()
        seen_video_keys: set[tuple[str, str, str]] = set()

        for event in request.events:
            mod = str(event.modality.value if hasattr(event.modality, "value") else event.modality).lower()
            is_sp, bucket = _is_confirmed_species_name(event.species, event.label, event.metadata)
            tax_key = (
                " ".join(event.species.strip().split())
                if is_sp and event.species
                else event.label.strip()
            )

            if mod == "audio" and request.counting_unit == "deduped_source_presence":
                audio_key = (tax_key.lower(), event.source)
                if audio_key in seen_audio_keys:
                    duplicate_audio_collapsed += 1
                    continue
                seen_audio_keys.add(audio_key)

            if mod == "video" and request.counting_unit == "deduped_source_presence":
                track_id = str(event.metadata.get("track_id", ""))
                if track_id:
                    vid_key = (tax_key.lower(), event.source, track_id)
                    if vid_key in seen_video_keys:
                        duplicate_video_collapsed += 1
                        continue
                    seen_video_keys.add(vid_key)

            deduped_units += 1
            specificity_counts[bucket] += 1
            modality_counts[mod] += 1
            category_counts[event.label.strip()] += 1
            temporal_counts[_resolve_hour_bucket(event=event)] += 1
            zone = (
                (event.location.zone if event.location and event.location.zone else None)
                or event.metadata.get("sensor_zone")
                or "unknown_zone"
            )
            zone_counts[str(zone)] += 1

            is_verified = (
                request.all_expert_verified
                or event.event_id in verified_ids
                or bool(event.metadata.get("expert_verified", False))
            )
            if is_verified:
                verified_flags += 1
            else:
                unverified_flags += 1

            if is_sp and event.species:
                species_counts[" ".join(event.species.strip().split())] += 1

        for obs in request.fused_observations:
            # Skip signal-context-only / silent records when aggregating organism diversity.
            obs_meta: dict[str, Any] = {}
            if obs.evidence_relationship in {"signal_context_only", "insufficient_evidence"}:
                specificity_counts["unknown_or_uncertain"] += 1
                deduped_units += 1
                for m in obs.modalities:
                    modality_counts[m.lower()] += 1
                temporal_counts[_resolve_hour_bucket(fused=obs)] += 1
                zone_counts[obs.spatial_context.sensor_zone or "unknown_zone"] += 1
                unverified_flags += 1
                continue

            is_sp, bucket = _is_confirmed_species_name(obs.species, obs.canonical_label, obs_meta)
            deduped_units += 1
            specificity_counts[bucket] += 1
            for m in obs.modalities:
                modality_counts[m.lower()] += 1
            category_counts[obs.canonical_label] += 1
            temporal_counts[_resolve_hour_bucket(fused=obs)] += 1
            zone_counts[obs.spatial_context.sensor_zone or "unknown_zone"] += 1

            src_ids = set(obs.source_event_ids)
            is_verified = request.all_expert_verified or bool(src_ids & verified_ids)
            if is_verified:
                verified_flags += 1
            else:
                unverified_flags += 1

            if is_sp and obs.species:
                species_counts[" ".join(obs.species.strip().split())] += 1

        species_total = sum(species_counts.values())
        richness = len(species_counts)
        warnings: list[str] = []

        if verified_flags == 0 and unverified_flags == 0:
            diversity_source = "no_species_data"
        elif verified_flags > 0 and unverified_flags == 0:
            diversity_source = "expert_verified"
        elif verified_flags > 0:
            diversity_source = "mixed_model_and_verified"
        else:
            diversity_source = "model_predicted"

        if duplicate_audio_collapsed > 0:
            warnings.append(
                f"Collapsed {duplicate_audio_collapsed} repeated acoustic window predictions per recording "
                "source so repeated calls are not mistaken for animal abundance."
            )
        if duplicate_video_collapsed > 0:
            warnings.append(
                f"Collapsed {duplicate_video_collapsed} duplicate video track frame predictions per source."
            )

        if species_total == 0:
            warnings.append(
                "Insufficient taxonomic species-level records to compute Shannon or Simpson diversity "
                "(only coarse, family-level, unknown, or empty records were supplied)."
            )
            return BiodiversitySummary(
                status="insufficient_data",
                diversity_source=diversity_source,
                counting_unit=request.counting_unit,
                total_input_records=total_input_records,
                deduped_sampling_units=deduped_units,
                species_records_evaluated=0,
                observed_species_richness=0,
                shannon_diversity_index=None,
                simpson_diversity_index=None,
                simpson_dominance_d=None,
                species_counts={},
                taxonomic_category_counts=dict(sorted(category_counts.items())),
                species_vs_family_counts=dict(specificity_counts),
                uncertain_identification_stats={
                    "unknown_or_uncertain_count": specificity_counts["unknown_or_uncertain"],
                    "family_or_higher_excluded": specificity_counts["family_or_higher_level"],
                    "coarse_non_species_excluded": specificity_counts["coarse_or_non_species"],
                    "duplicate_audio_windows_collapsed": duplicate_audio_collapsed,
                    "duplicate_video_frames_collapsed": duplicate_video_collapsed,
                },
                modality_contributions=dict(sorted(modality_counts.items())),
                temporal_activity_distribution=dict(sorted(temporal_counts.items())),
                sensor_zone_activity_distribution=dict(sorted(zone_counts.items())),
                warnings=warnings,
            )

        probs = [count / float(species_total) for count in species_counts.values()]
        shannon = -sum(p * math.log(p) for p in probs if p > 0.0)
        dominance_d = sum(p * p for p in probs)
        gini_simpson = max(0.0, 1.0 - dominance_d)

        if richness == 1:
            warnings.append(
                "Only 1 unique species observed; Shannon H' and Gini-Simpson (1 - D) equal 0.0."
            )

        return BiodiversitySummary(
            status="ok",
            diversity_source=diversity_source,
            counting_unit=request.counting_unit,
            total_input_records=total_input_records,
            deduped_sampling_units=deduped_units,
            species_records_evaluated=species_total,
            observed_species_richness=richness,
            shannon_diversity_index=round(shannon, 6),
            simpson_diversity_index=round(gini_simpson, 6),
            simpson_dominance_d=round(dominance_d, 6),
            species_counts=dict(sorted(species_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            taxonomic_category_counts=dict(
                sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            species_vs_family_counts=dict(specificity_counts),
            uncertain_identification_stats={
                "unknown_or_uncertain_count": specificity_counts["unknown_or_uncertain"],
                "family_or_higher_excluded": specificity_counts["family_or_higher_level"],
                "coarse_non_species_excluded": specificity_counts["coarse_or_non_species"],
                "duplicate_audio_windows_collapsed": duplicate_audio_collapsed,
                "duplicate_video_frames_collapsed": duplicate_video_collapsed,
            },
            modality_contributions=dict(sorted(modality_counts.items())),
            temporal_activity_distribution=dict(sorted(temporal_counts.items())),
            sensor_zone_activity_distribution=dict(sorted(zone_counts.items())),
            warnings=warnings,
        )
