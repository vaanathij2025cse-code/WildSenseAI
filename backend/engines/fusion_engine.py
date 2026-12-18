"""Offline multimodal evidence fusion engine for WildSense AI.

Combines standardized visual detections, acoustic classifier predictions, and
signal-level acoustic features into explainable FusedObservation records while
respecting spatio-temporal boundaries, AudioSet hierarchy grouping, and
strict separation of coarse categories from taxonomic species.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.core.config import Settings, get_settings
from backend.core.exceptions import WildSenseError
from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import (
    EvidenceItem,
    EvidenceRelationship,
    EvidenceStrength,
    FusedObservation,
    FusionRequest,
    FusionResponse,
    ObservationContext,
    SpatialContext,
    TimeInterval,
)

_VISUAL_MODALITIES = frozenset({"image", "video", "thermal"})


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    earth_radius_m = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


@dataclass(frozen=True, slots=True)
class LabelResolution:
    """Resolved semantic concept and hierarchy role for a raw model label."""

    raw_label: str
    canonical_concept: str
    is_broad_context: bool
    hierarchy_group: str | None
    broad_compatible_concepts: frozenset[str] = frozenset()


class LabelMappingRegistry:
    """Loads configurable YOLO <-> YAMNet semantic mappings from JSON."""

    def __init__(self, payload: dict[str, Any], mapping_path: Path) -> None:
        self.mapping_path = mapping_path
        self.schema_version = str(payload.get("schema_version", "1.0"))
        self.vision_to_concept: dict[str, str] = {}
        self.acoustic_exact_to_concept: dict[str, str] = {}
        self.broad_parent_to_concepts: dict[str, frozenset[str]] = {}
        self.acoustic_to_hierarchy_group: dict[str, str] = {}

        for parent_label, targets in payload.get("broad_parent_labels", {}).items():
            norm_parent = str(parent_label).strip().lower()
            self.broad_parent_to_concepts[norm_parent] = frozenset(
                str(t).strip().lower() for t in targets
            )

        for group_name, labels in payload.get("acoustic_hierarchy_groups", {}).items():
            norm_group = str(group_name).strip().lower()
            for lbl in labels:
                self.acoustic_to_hierarchy_group[str(lbl).strip().lower()] = norm_group

        for concept_name, spec in payload.get("canonical_concepts", {}).items():
            norm_concept = str(concept_name).strip().lower()
            for v_lbl in spec.get("vision_labels", []):
                self.vision_to_concept[str(v_lbl).strip().lower()] = norm_concept
            for a_lbl in spec.get("exact_acoustic_labels", []):
                self.acoustic_exact_to_concept[str(a_lbl).strip().lower()] = norm_concept

    def resolve(self, raw_label: str, modality: str) -> LabelResolution:
        """Map a raw model label to a canonical concept and hierarchy metadata."""
        cleaned = raw_label.strip()
        norm = cleaned.lower()

        if modality in _VISUAL_MODALITIES:
            concept = self.vision_to_concept.get(norm, norm)
            return LabelResolution(
                raw_label=cleaned,
                canonical_concept=concept,
                is_broad_context=False,
                hierarchy_group=concept,
            )

        if modality == "audio":
            if norm in self.broad_parent_to_concepts:
                return LabelResolution(
                    raw_label=cleaned,
                    canonical_concept="wildlife_generic",
                    is_broad_context=True,
                    hierarchy_group="broad_animal_context",
                    broad_compatible_concepts=self.broad_parent_to_concepts[norm],
                )
            concept = self.acoustic_exact_to_concept.get(norm, norm)
            h_group = self.acoustic_to_hierarchy_group.get(norm, concept)
            return LabelResolution(
                raw_label=cleaned,
                canonical_concept=concept,
                is_broad_context=False,
                hierarchy_group=h_group,
            )

        return LabelResolution(
            raw_label=cleaned,
            canonical_concept=norm,
            is_broad_context=False,
            hierarchy_group=norm,
        )


@lru_cache(maxsize=8)
def load_label_mapping(mapping_path: Path) -> LabelMappingRegistry:
    """Load and cache label mapping rules from disk."""
    resolved = Path(mapping_path).resolve()
    if not resolved.is_file():
        raise WildSenseError(f"Label mapping config not found at '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise WildSenseError(f"Failed to parse label mapping JSON '{resolved}': {exc}") from exc
    return LabelMappingRegistry(payload, resolved)


def _parse_optional_iso_utc(raw_value: Any) -> datetime | None:
    """Parse an ISO-8601 string or datetime into UTC if timezone-aware."""
    if raw_value is None:
        return None
    if isinstance(raw_value, datetime):
        if raw_value.tzinfo is None or raw_value.utcoffset() is None:
            return None
        return raw_value.astimezone(timezone.utc)
    if isinstance(raw_value, str):
        try:
            parsed = datetime.fromisoformat(raw_value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    return None


@dataclass(slots=True)
class _PreparedEvent:
    event: DetectionEvent
    resolution: LabelResolution
    time_interval: TimeInterval
    sensor_id: str | None
    sensor_zone: str | None
    latitude: float | None
    longitude: float | None
    location_accuracy: float | None
    user_confirmed_shared_session: bool
    missing_time_warning: str | None = None


@dataclass(slots=True)
class _EvidenceCluster:
    modality_group: str  # "vision" or "audio"
    canonical_concept: str
    primary_label: str
    is_broad_context: bool
    broad_compatible_concepts: frozenset[str]
    hierarchy_group: str | None
    species: str | None
    max_confidence: float
    items: list[_PreparedEvent] = field(default_factory=list)
    time_interval: TimeInterval = field(default_factory=TimeInterval)
    sensor_id: str | None = None
    sensor_zone: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    location_accuracy: float | None = None
    user_confirmed_shared_session: bool = False
    warnings: list[str] = field(default_factory=list)


def _prepare_event(
    event: DetectionEvent,
    registry: LabelMappingRegistry,
    *,
    shared_ctx: ObservationContext | None,
    vision_ctx: ObservationContext | None,
    audio_ctx: ObservationContext | None,
) -> _PreparedEvent:
    modality = str(event.modality.value if hasattr(event.modality, "value") else event.modality).lower()
    ctx = (
        vision_ctx or shared_ctx
        if modality in _VISUAL_MODALITIES
        else (audio_ctx or shared_ctx if modality == "audio" else shared_ctx)
    )

    resolution = registry.resolve(event.label, modality)
    explicit_concept = event.metadata.get("canonical_concept")
    if (
        isinstance(explicit_concept, str)
        and explicit_concept.strip()
        and not resolution.is_broad_context
        and resolution.canonical_concept == event.label.strip().lower()
    ):
        norm_explicit = explicit_concept.strip().lower()
        resolution = LabelResolution(
            raw_label=resolution.raw_label,
            canonical_concept=norm_explicit,
            is_broad_context=False,
            hierarchy_group=norm_explicit,
        )

    # Spatial resolution: event.location takes precedence, then modality/shared context.
    sensor_id = event.metadata.get("sensor_id") or (ctx.sensor_id if ctx else None)
    sensor_zone = (
        (event.location.zone if event.location else None)
        or event.metadata.get("sensor_zone")
        or (ctx.sensor_zone if ctx else None)
    )
    lat = (
        event.location.latitude
        if event.location and event.location.latitude is not None
        else (ctx.latitude if ctx else None)
    )
    lon = (
        event.location.longitude
        if event.location and event.location.longitude is not None
        else (ctx.longitude if ctx else None)
    )
    acc = event.metadata.get("location_accuracy") or (ctx.location_accuracy if ctx else None)
    confirmed_shared = bool(ctx.user_confirmed_shared_session) if ctx else False

    # Temporal resolution: strictly distinguish actual capture time from API upload time.
    missing_time_warning: str | None = None
    if modality == "audio":
        rel_start = event.metadata.get("start_sec")
        rel_end = event.metadata.get("end_sec")
        rec_start = _parse_optional_iso_utc(event.metadata.get("recording_start_timestamp")) or (
            ctx.recording_start_timestamp if ctx else None
        )
        if rec_start is not None and rel_start is not None:
            start_f = float(rel_start)
            end_f = float(rel_end) if rel_end is not None else start_f
            time_interval = TimeInterval(
                start_timestamp=rec_start + timedelta(seconds=start_f),
                end_timestamp=rec_start + timedelta(seconds=end_f),
                relative_start_sec=start_f,
                relative_end_sec=end_f,
                time_basis="absolute_capture",
            )
        elif rec_start is not None:
            time_interval = TimeInterval(
                start_timestamp=rec_start,
                end_timestamp=rec_start,
                time_basis="absolute_capture",
            )
        else:
            time_interval = TimeInterval(
                relative_start_sec=float(rel_start) if rel_start is not None else None,
                relative_end_sec=float(rel_end) if rel_end is not None else None,
                time_basis=(
                    "relative_recording_offset"
                    if rel_start is not None
                    else ("confirmed_shared_session" if confirmed_shared else "unknown")
                ),
            )
            missing_time_warning = (
                "Audio recording_start_timestamp is missing; window offsets remain relative "
                "and absolute temporal alignment cannot be confirmed."
            )
    else:
        meta_capture = _parse_optional_iso_utc(event.metadata.get("capture_timestamp"))
        ctx_capture = ctx.capture_timestamp if ctx else None
        ctx_rec_start = ctx.recording_start_timestamp if ctx else None
        frame_ts = event.metadata.get("frame_timestamp_sec")

        if meta_capture is not None:
            time_interval = TimeInterval(
                start_timestamp=meta_capture,
                end_timestamp=meta_capture,
                time_basis="absolute_capture",
            )
        elif modality == "video" and ctx_rec_start is not None and frame_ts is not None:
            ts_abs = ctx_rec_start + timedelta(seconds=float(frame_ts))
            time_interval = TimeInterval(
                start_timestamp=ts_abs,
                end_timestamp=ts_abs,
                relative_start_sec=float(frame_ts),
                relative_end_sec=float(frame_ts),
                time_basis="absolute_capture",
            )
        elif ctx_capture is not None:
            time_interval = TimeInterval(
                start_timestamp=ctx_capture,
                end_timestamp=ctx_capture,
                relative_start_sec=float(frame_ts) if frame_ts is not None else None,
                relative_end_sec=float(frame_ts) if frame_ts is not None else None,
                time_basis="absolute_capture",
            )
        else:
            time_interval = TimeInterval(
                relative_start_sec=float(frame_ts) if frame_ts is not None else None,
                relative_end_sec=float(frame_ts) if frame_ts is not None else None,
                time_basis="confirmed_shared_session" if confirmed_shared else "unknown",
            )
            missing_time_warning = (
                "Visual capture_timestamp is missing; upload/processing timestamps are not "
                "assumed to represent actual capture time."
            )

    return _PreparedEvent(
        event=event,
        resolution=resolution,
        time_interval=time_interval,
        sensor_id=sensor_id,
        sensor_zone=sensor_zone,
        latitude=lat,
        longitude=lon,
        location_accuracy=acc,
        user_confirmed_shared_session=confirmed_shared,
        missing_time_warning=missing_time_warning,
    )


def _merge_time_intervals(intervals: list[TimeInterval]) -> TimeInterval:
    """Merge multiple TimeIntervals into their enclosing span."""
    abs_starts = [t.start_timestamp for t in intervals if t.start_timestamp is not None]
    abs_ends = [t.end_timestamp for t in intervals if t.end_timestamp is not None]
    rel_starts = [t.relative_start_sec for t in intervals if t.relative_start_sec is not None]
    rel_ends = [t.relative_end_sec for t in intervals if t.relative_end_sec is not None]

    basis = "unknown"
    if abs_starts:
        basis = "absolute_capture"
    elif any(t.time_basis == "relative_recording_offset" for t in intervals):
        basis = "relative_recording_offset"
    elif any(t.time_basis == "confirmed_shared_session" for t in intervals):
        basis = "confirmed_shared_session"

    return TimeInterval(
        start_timestamp=min(abs_starts) if abs_starts else None,
        end_timestamp=max(abs_ends) if abs_ends else None,
        relative_start_sec=min(rel_starts) if rel_starts else None,
        relative_end_sec=max(rel_ends) if rel_ends else None,
        time_basis=basis,
    )


def _intervals_overlap_or_close(
    a: TimeInterval, b: TimeInterval, max_gap_sec: float = 1.0
) -> bool:
    """Check whether two intervals overlap or sit within max_gap_sec."""
    if (
        a.start_timestamp is not None
        and a.end_timestamp is not None
        and b.start_timestamp is not None
        and b.end_timestamp is not None
    ):
        gap = max(
            (b.start_timestamp - a.end_timestamp).total_seconds(),
            (a.start_timestamp - b.end_timestamp).total_seconds(),
            0.0,
        )
        return gap <= max_gap_sec

    if (
        a.relative_start_sec is not None
        and a.relative_end_sec is not None
        and b.relative_start_sec is not None
        and b.relative_end_sec is not None
    ):
        gap = max(
            b.relative_start_sec - a.relative_end_sec,
            a.relative_start_sec - b.relative_end_sec,
            0.0,
        )
        return gap <= max_gap_sec

    return True


def _deduplicate_and_cluster_visual(prepared: list[_PreparedEvent]) -> list[_EvidenceCluster]:
    """Deduplicate identical visual detections and collapse video tracks into clusters."""
    seen_exact: set[tuple[Any, ...]] = set()
    track_groups: dict[tuple[str, str, int], list[_PreparedEvent]] = {}
    singles: list[_PreparedEvent] = []

    for item in prepared:
        ev = item.event
        box_key = (
            tuple(
                (round(b.x_min, 4), round(b.y_min, 4), round(b.x_max, 4), round(b.y_max, 4))
                for b in ev.bounding_boxes
            )
            if ev.bounding_boxes
            else ()
        )
        frame_idx = ev.metadata.get("frame_index")
        exact_key = (ev.source, ev.label.lower(), frame_idx, box_key, round(ev.confidence, 4))
        if exact_key in seen_exact:
            continue
        seen_exact.add(exact_key)

        track_id = ev.metadata.get("track_id")
        if track_id is not None:
            track_key = (ev.source, item.resolution.canonical_concept, int(track_id))
            track_groups.setdefault(track_key, []).append(item)
        else:
            singles.append(item)

    clusters: list[_EvidenceCluster] = []

    for items in track_groups.values():
        items.sort(key=lambda i: i.event.confidence, reverse=True)
        lead = items[0]
        species = next((i.event.species for i in items if i.event.species), None)
        warnings = list(dict.fromkeys(i.missing_time_warning for i in items if i.missing_time_warning))
        clusters.append(
            _EvidenceCluster(
                modality_group="vision",
                canonical_concept=lead.resolution.canonical_concept,
                primary_label=lead.event.label,
                is_broad_context=False,
                broad_compatible_concepts=frozenset(),
                hierarchy_group=lead.resolution.hierarchy_group,
                species=species,
                max_confidence=max(i.event.confidence for i in items),
                items=items,
                time_interval=_merge_time_intervals([i.time_interval for i in items]),
                sensor_id=lead.sensor_id,
                sensor_zone=lead.sensor_zone,
                latitude=lead.latitude,
                longitude=lead.longitude,
                location_accuracy=lead.location_accuracy,
                user_confirmed_shared_session=any(i.user_confirmed_shared_session for i in items),
                warnings=warnings,
            )
        )

    for item in singles:
        warnings = [item.missing_time_warning] if item.missing_time_warning else []
        clusters.append(
            _EvidenceCluster(
                modality_group="vision",
                canonical_concept=item.resolution.canonical_concept,
                primary_label=item.event.label,
                is_broad_context=False,
                broad_compatible_concepts=frozenset(),
                hierarchy_group=item.resolution.hierarchy_group,
                species=item.event.species,
                max_confidence=item.event.confidence,
                items=[item],
                time_interval=item.time_interval,
                sensor_id=item.sensor_id,
                sensor_zone=item.sensor_zone,
                latitude=item.latitude,
                longitude=item.longitude,
                location_accuracy=item.location_accuracy,
                user_confirmed_shared_session=item.user_confirmed_shared_session,
                warnings=warnings,
            )
        )

    return clusters


def _cluster_audio_hierarchy(prepared: list[_PreparedEvent]) -> list[_EvidenceCluster]:
    """Group overlapping AudioSet hierarchy labels & windows into unified acoustic clusters."""
    if not prepared:
        return []

    # Deduplicate identical audio events first.
    seen_exact: set[tuple[Any, ...]] = set()
    unique_items: list[_PreparedEvent] = []
    for item in prepared:
        ev = item.event
        key = (
            ev.source,
            ev.label.lower(),
            item.time_interval.relative_start_sec,
            item.time_interval.relative_end_sec,
            item.time_interval.start_timestamp,
            round(ev.confidence, 4),
        )
        if key not in seen_exact:
            seen_exact.add(key)
            unique_items.append(item)

    specific_items = [i for i in unique_items if not i.resolution.is_broad_context]
    broad_items = [i for i in unique_items if i.resolution.is_broad_context]

    def _sort_key_specific(i: _PreparedEvent) -> tuple[int, float, float]:
        t = (
            i.time_interval.relative_start_sec
            if i.time_interval.relative_start_sec is not None
            else (
                i.time_interval.start_timestamp.timestamp()
                if i.time_interval.start_timestamp is not None
                else 0.0
            )
        )
        # Process species-level identifications (e.g., BirdNET) before coarse labels (e.g., YAMNet Bird)
        # so broad acoustic labels attach as context rather than merging distinct species.
        species_priority = 0 if i.event.species else 1
        return (species_priority, t, -i.event.confidence)

    def _sort_key_broad(i: _PreparedEvent) -> tuple[float, float]:
        t = (
            i.time_interval.relative_start_sec
            if i.time_interval.relative_start_sec is not None
            else (
                i.time_interval.start_timestamp.timestamp()
                if i.time_interval.start_timestamp is not None
                else 0.0
            )
        )
        return (t, -i.event.confidence)

    specific_items.sort(key=_sort_key_specific)

    # Merge overlapping/adjacent windows of the same canonical concept within the same source/zone,
    # keeping distinct taxonomic species in separate clusters.
    clusters: list[_EvidenceCluster] = []
    for item in specific_items:
        placed = False
        for cluster in clusters:
            same_source = cluster.items[0].event.source == item.event.source
            same_zone = (cluster.sensor_zone or "").lower() == (item.sensor_zone or "").lower()
            same_concept = cluster.canonical_concept == item.resolution.canonical_concept
            same_species = (
                True
                if (not cluster.species or not item.event.species)
                else (cluster.species.strip().lower() == item.event.species.strip().lower())
            )
            if (
                same_source
                and same_zone
                and same_concept
                and same_species
                and _intervals_overlap_or_close(cluster.time_interval, item.time_interval, max_gap_sec=2.0)
            ):
                if cluster.species and not item.event.species:
                    context_note = (
                        f"Coarse acoustic label '{item.event.label}' ({item.event.model_name}) provides "
                        "broad category context only and is not an independent species confirmation."
                    )
                    if context_note not in cluster.warnings:
                        cluster.warnings.append(context_note)

                cluster.items.append(item)
                if item.event.confidence >= cluster.max_confidence and (
                    not cluster.species or item.event.species
                ):
                    cluster.primary_label = item.event.label
                cluster.max_confidence = max(cluster.max_confidence, item.event.confidence)
                if item.event.species and not cluster.species:
                    cluster.species = item.event.species
                cluster.time_interval = _merge_time_intervals(
                    [cluster.time_interval, item.time_interval]
                )
                if item.missing_time_warning and item.missing_time_warning not in cluster.warnings:
                    cluster.warnings.append(item.missing_time_warning)
                placed = True
                break

        if not placed:
            warnings = [item.missing_time_warning] if item.missing_time_warning else []
            clusters.append(
                _EvidenceCluster(
                    modality_group="audio",
                    canonical_concept=item.resolution.canonical_concept,
                    primary_label=item.event.label,
                    is_broad_context=False,
                    broad_compatible_concepts=frozenset(),
                    hierarchy_group=item.resolution.hierarchy_group,
                    species=item.event.species,
                    max_confidence=item.event.confidence,
                    items=[item],
                    time_interval=item.time_interval,
                    sensor_id=item.sensor_id,
                    sensor_zone=item.sensor_zone,
                    latitude=item.latitude,
                    longitude=item.longitude,
                    location_accuracy=item.location_accuracy,
                    user_confirmed_shared_session=item.user_confirmed_shared_session,
                    warnings=warnings,
                )
            )

    # Fold broad parent labels (e.g. Animal, Wild animals) into the single best overlapping compatible cluster.
    remaining_broad: list[_PreparedEvent] = []
    for broad in broad_items:
        best_cluster: _EvidenceCluster | None = None
        for cluster in clusters:
            same_source = cluster.items[0].event.source == broad.event.source
            compatible = cluster.canonical_concept in broad.resolution.broad_compatible_concepts
            if (
                same_source
                and compatible
                and _intervals_overlap_or_close(cluster.time_interval, broad.time_interval, max_gap_sec=1.0)
            ):
                if best_cluster is None or cluster.max_confidence > best_cluster.max_confidence:
                    best_cluster = cluster
        if best_cluster is not None:
            best_cluster.items.append(broad)
            best_cluster.time_interval = _merge_time_intervals(
                [best_cluster.time_interval, broad.time_interval]
            )
        else:
            remaining_broad.append(broad)

    # Cluster any leftover standalone broad parent labels (e.g., when only 'Wild animals' fired).
    remaining_broad.sort(key=_sort_key_broad)
    for broad in remaining_broad:
        placed = False
        for cluster in clusters:
            if (
                cluster.is_broad_context
                and cluster.items[0].event.source == broad.event.source
                and _intervals_overlap_or_close(cluster.time_interval, broad.time_interval, max_gap_sec=1.0)
            ):
                cluster.items.append(broad)
                cluster.max_confidence = max(cluster.max_confidence, broad.event.confidence)
                cluster.broad_compatible_concepts = (
                    cluster.broad_compatible_concepts | broad.resolution.broad_compatible_concepts
                )
                cluster.time_interval = _merge_time_intervals(
                    [cluster.time_interval, broad.time_interval]
                )
                placed = True
                break
        if not placed:
            warnings = [broad.missing_time_warning] if broad.missing_time_warning else []
            clusters.append(
                _EvidenceCluster(
                    modality_group="audio",
                    canonical_concept=broad.resolution.canonical_concept,
                    primary_label=broad.event.label,
                    is_broad_context=True,
                    broad_compatible_concepts=broad.resolution.broad_compatible_concepts,
                    hierarchy_group=broad.resolution.hierarchy_group,
                    species=broad.event.species,
                    max_confidence=broad.event.confidence,
                    items=[broad],
                    time_interval=broad.time_interval,
                    sensor_id=broad.sensor_id,
                    sensor_zone=broad.sensor_zone,
                    latitude=broad.latitude,
                    longitude=broad.longitude,
                    location_accuracy=broad.location_accuracy,
                    user_confirmed_shared_session=broad.user_confirmed_shared_session,
                    warnings=warnings,
                )
            )

    return clusters


def _to_evidence_item(prepared: _PreparedEvent) -> EvidenceItem:
    ev = prepared.event
    modality = str(ev.modality.value if hasattr(ev.modality, "value") else ev.modality)
    return EvidenceItem(
        event_id=ev.event_id,
        modality=modality,
        label=ev.label,
        canonical_concept=prepared.resolution.canonical_concept,
        species=ev.species,
        confidence=round(float(ev.confidence), 4),
        model_name=ev.model_name,
        source=ev.source,
        is_broad_context=prepared.resolution.is_broad_context,
        time_interval=prepared.time_interval,
        sensor_zone=prepared.sensor_zone,
        raw_metadata=dict(ev.metadata),
    )


def _individual_scores_for_items(items: list[_PreparedEvent]) -> dict[str, float]:
    """Keep each model's max confidence strictly separate by modality and model_name."""
    scores: dict[str, float] = {}
    for item in items:
        ev = item.event
        modality = str(ev.modality.value if hasattr(ev.modality, "value") else ev.modality)
        key = f"{modality}:{ev.model_name}"
        prev = scores.get(key)
        val = round(float(ev.confidence), 4)
        if prev is None or val > prev:
            scores[key] = val
    return scores


class MultimodalFusionEngine:
    """Deterministic, explainable multimodal evidence fusion engine."""

    def __init__(
        self,
        *,
        label_mapping_path: Path,
        default_time_window_sec: float = 10.0,
        default_max_distance_meters: float = 100.0,
        default_min_model_score: float = 0.25,
    ) -> None:
        self.label_mapping_path = Path(label_mapping_path)
        self.registry = load_label_mapping(self.label_mapping_path)
        self.default_time_window_sec = default_time_window_sec
        self.default_max_distance_meters = default_max_distance_meters
        self.default_min_model_score = default_min_model_score

    def _evaluate_spatio_temporal_match(
        self,
        visual: _EvidenceCluster,
        audio: _EvidenceCluster,
        *,
        time_window_sec: float,
        max_distance_meters: float,
    ) -> tuple[bool, SpatialContext, list[str]]:
        """Verify whether visual and audio evidence clusters can share an observation."""
        notes: list[str] = []
        v_zone = visual.sensor_zone.strip() if visual.sensor_zone else None
        a_zone = audio.sensor_zone.strip() if audio.sensor_zone else None

        # 1. Spatial evaluation
        distance_m: float | None = None
        spatial_ok = False
        spatial_status: Literal[
            "matched_zone",
            "matched_coordinates",
            "matched_confirmed_session",
            "different_zones",
            "distance_exceeded",
            "unknown",
        ] = "unknown"

        if v_zone and a_zone and v_zone.lower() != a_zone.lower():
            return (
                False,
                SpatialContext(
                    sensor_id=visual.sensor_id or audio.sensor_id,
                    sensor_zone=f"{v_zone} != {a_zone}",
                    spatial_match_status="different_zones",
                ),
                [f"Sensor zone mismatch ('{v_zone}' vs '{a_zone}'); cross-modal fusion withheld."],
            )

        if (
            visual.latitude is not None
            and visual.longitude is not None
            and audio.latitude is not None
            and audio.longitude is not None
        ):
            distance_m = round(
                haversine_meters(visual.latitude, visual.longitude, audio.latitude, audio.longitude),
                2,
            )
            if distance_m > max_distance_meters:
                return (
                    False,
                    SpatialContext(
                        sensor_id=visual.sensor_id or audio.sensor_id,
                        sensor_zone=v_zone or a_zone,
                        latitude=visual.latitude,
                        longitude=visual.longitude,
                        distance_meters=distance_m,
                        spatial_match_status="distance_exceeded",
                    ),
                    [
                        f"Sensor distance ({distance_m:.1f} m) exceeds max_distance_meters "
                        f"({max_distance_meters:.1f} m); cross-modal fusion withheld."
                    ],
                )
            spatial_ok = True
            spatial_status = "matched_coordinates"
        elif v_zone and a_zone and v_zone.lower() == a_zone.lower():
            spatial_ok = True
            spatial_status = "matched_zone"
        elif visual.user_confirmed_shared_session and audio.user_confirmed_shared_session:
            spatial_ok = True
            spatial_status = "matched_confirmed_session"
            notes.append("Spatial alignment accepted via explicit user_confirmed_shared_session.")
        else:
            return (
                False,
                SpatialContext(
                    sensor_id=visual.sensor_id or audio.sensor_id,
                    sensor_zone=v_zone or a_zone,
                    spatial_match_status="unknown",
                ),
                ["Missing matching sensor zone/coordinates and no confirmed shared session."],
            )

        # 2. Temporal evaluation
        v_t = visual.time_interval
        a_t = audio.time_interval
        if (
            v_t.start_timestamp is not None
            and v_t.end_timestamp is not None
            and a_t.start_timestamp is not None
            and a_t.end_timestamp is not None
        ):
            gap_sec = max(
                (a_t.start_timestamp - v_t.end_timestamp).total_seconds(),
                (v_t.start_timestamp - a_t.end_timestamp).total_seconds(),
                0.0,
            )
            if gap_sec > time_window_sec:
                return (
                    False,
                    SpatialContext(
                        sensor_id=visual.sensor_id or audio.sensor_id,
                        sensor_zone=v_zone or a_zone,
                        latitude=visual.latitude or audio.latitude,
                        longitude=visual.longitude or audio.longitude,
                        distance_meters=distance_m,
                        spatial_match_status=spatial_status,
                    ),
                    [
                        f"Capture time gap ({gap_sec:.1f}s) exceeds time_window_sec "
                        f"({time_window_sec:.1f}s); cross-modal fusion withheld."
                    ],
                )
        elif visual.user_confirmed_shared_session and audio.user_confirmed_shared_session:
            notes.append(
                "Temporal alignment accepted via explicit user_confirmed_shared_session "
                "(capture timestamps incomplete)."
            )
        else:
            return (
                False,
                SpatialContext(
                    sensor_id=visual.sensor_id or audio.sensor_id,
                    sensor_zone=v_zone or a_zone,
                    latitude=visual.latitude or audio.latitude,
                    longitude=visual.longitude or audio.longitude,
                    distance_meters=distance_m,
                    spatial_match_status=spatial_status,
                ),
                [
                    "Missing absolute capture timestamps for cross-modal alignment; "
                    "independent uploads are not assumed simultaneous."
                ],
            )

        return (
            spatial_ok,
            SpatialContext(
                sensor_id=visual.sensor_id or audio.sensor_id,
                sensor_zone=v_zone or a_zone,
                latitude=visual.latitude or audio.latitude,
                longitude=visual.longitude or audio.longitude,
                location_accuracy=visual.location_accuracy or audio.location_accuracy,
                distance_meters=distance_m,
                spatial_match_status=spatial_status,
            ),
            notes,
        )

    def _single_cluster_spatial(self, cluster: _EvidenceCluster) -> SpatialContext:
        status = (
            "matched_confirmed_session"
            if cluster.user_confirmed_shared_session
            else ("matched_zone" if cluster.sensor_zone else "unknown")
        )
        return SpatialContext(
            sensor_id=cluster.sensor_id,
            sensor_zone=cluster.sensor_zone,
            latitude=cluster.latitude,
            longitude=cluster.longitude,
            location_accuracy=cluster.location_accuracy,
            spatial_match_status=status,
        )

    def _strength_and_confidence_flags(
        self,
        relationship: EvidenceRelationship,
        scores: dict[str, float],
        min_model_score: float,
    ) -> tuple[EvidenceStrength, bool, float | None, list[str]]:
        warnings: list[str] = []
        if not scores:
            return "insufficient", False, None, warnings

        score_vals = list(scores.values())
        max_score = max(score_vals)
        min_score = min(score_vals)
        low_flag = min_score < min_model_score

        if all(s < min_model_score for s in score_vals):
            warnings.append(
                f"All model confidence scores are below min_model_score ({min_model_score:.2f})."
            )
            heuristic = round(sum(score_vals) / len(score_vals), 4)
            return "low_confidence", True, heuristic, warnings

        if low_flag:
            warnings.append(
                f"At least one contributing model score is below min_model_score ({min_model_score:.2f})."
            )

        if relationship == "corroborating":
            heuristic = round(min(1.0, 0.55 * max_score + 0.45 * min_score), 4)
            strength: EvidenceStrength = (
                "weak" if low_flag else ("strong" if max_score >= 0.5 else "moderate")
            )
        elif relationship == "compatible":
            heuristic = round(0.65 * max_score + 0.35 * min_score, 4)
            strength = "weak" if low_flag else "moderate"
        elif relationship == "co_occurring":
            heuristic = round(sum(score_vals) / len(score_vals), 4)
            strength = "weak" if low_flag else "moderate"
        elif relationship == "conflicting":
            heuristic = round(abs(max_score - min_score), 4)
            strength = "weak"
        else:
            heuristic = round(max_score, 4)
            strength = "moderate" if max_score >= 0.5 else "weak"

        return strength, low_flag, heuristic, warnings

    def fuse(self, request: FusionRequest) -> FusionResponse:
        """Fuse visual events, acoustic predictions, and signal context into FusedObservations."""
        time_window_sec = request.time_window_sec or self.default_time_window_sec
        max_distance_meters = request.max_distance_meters or self.default_max_distance_meters
        min_model_score = (
            self.default_min_model_score
            if request.min_model_score is None
            else request.min_model_score
        )

        prepared_all = [
            _prepare_event(
                ev,
                self.registry,
                shared_ctx=request.context,
                vision_ctx=request.vision_context,
                audio_ctx=request.audio_context,
            )
            for ev in request.events
        ]

        visual_prepared = [
            p
            for p in prepared_all
            if str(p.event.modality.value if hasattr(p.event.modality, "value") else p.event.modality).lower()
            in _VISUAL_MODALITIES
        ]
        audio_prepared = [
            p
            for p in prepared_all
            if str(p.event.modality.value if hasattr(p.event.modality, "value") else p.event.modality).lower()
            == "audio"
        ]

        visual_clusters = _deduplicate_and_cluster_visual(visual_prepared)
        audio_clusters = _cluster_audio_hierarchy(audio_prepared)

        observations: list[FusedObservation] = []
        matched_visual_indices: set[int] = set()
        matched_audio_indices: set[int] = set()
        global_warnings: list[str] = []

        def _build_paired_observation(
            v_idx: int,
            a_idx: int,
            relationship: EvidenceRelationship,
            spatial_ctx: SpatialContext,
            extra_notes: list[str],
            reason: str,
        ) -> FusedObservation:
            v_cl = visual_clusters[v_idx]
            a_cl = audio_clusters[a_idx]
            all_items = [*v_cl.items, *a_cl.items]
            scores = _individual_scores_for_items(all_items)
            strength, low_flag, heuristic, score_warnings = self._strength_and_confidence_flags(
                relationship, scores, min_model_score
            )
            merged_interval = _merge_time_intervals([v_cl.time_interval, a_cl.time_interval])
            if (
                merged_interval.time_basis == "unknown"
                and v_cl.user_confirmed_shared_session
                and a_cl.user_confirmed_shared_session
            ):
                merged_interval.time_basis = "confirmed_shared_session"

            species = v_cl.species or a_cl.species
            canonical = (
                f"{v_cl.canonical_concept}+{a_cl.canonical_concept}"
                if relationship == "co_occurring"
                and v_cl.canonical_concept != a_cl.canonical_concept
                else v_cl.canonical_concept
            )
            all_warnings = list(
                dict.fromkeys([*v_cl.warnings, *a_cl.warnings, *extra_notes, *score_warnings])
            )
            return FusedObservation(
                source_event_ids=[i.event.event_id for i in all_items],
                modalities=sorted(
                    {
                        str(i.event.modality.value if hasattr(i.event.modality, "value") else i.event.modality)
                        for i in all_items
                    }
                ),
                canonical_label=canonical,
                species=species,
                individual_model_scores=scores,
                heuristic_evidence_score=heuristic,
                observation_interval=merged_interval,
                spatial_context=spatial_ctx,
                evidence_relationship=relationship,
                evidence_strength=strength,
                low_confidence_flag=low_flag,
                supporting_evidence=[_to_evidence_item(i) for i in all_items],
                reasoning_summary=reason,
                warnings=all_warnings,
                model_provenance={
                    "models": sorted({i.event.model_name for i in all_items}),
                    "label_mapping_version": self.registry.schema_version,
                    "heuristic_score_note": "Heuristic ranking indicator only; not a calibrated probability.",
                },
            )

        # Pass 1: Conflicting species or exact corroborating semantic matches.
        for v_idx, v_cl in enumerate(visual_clusters):
            if v_idx in matched_visual_indices:
                continue
            for a_idx, a_cl in enumerate(audio_clusters):
                if a_idx in matched_audio_indices or a_cl.is_broad_context:
                    continue
                ok, spatial_ctx, notes = self._evaluate_spatio_temporal_match(
                    v_cl,
                    a_cl,
                    time_window_sec=time_window_sec,
                    max_distance_meters=max_distance_meters,
                )
                if not ok:
                    continue

                if (
                    v_cl.species
                    and a_cl.species
                    and v_cl.species.strip().lower() != a_cl.species.strip().lower()
                ):
                    v_sub = next(
                        (i.event.metadata.get("subject_id") for i in v_cl.items if i.event.metadata.get("subject_id") is not None),
                        None,
                    )
                    a_sub = next(
                        (i.event.metadata.get("subject_id") for i in a_cl.items if i.event.metadata.get("subject_id") is not None),
                        None,
                    )
                    same_subject = v_sub is not None and a_sub is not None and v_sub == a_sub
                    if same_subject:
                        matched_visual_indices.add(v_idx)
                        matched_audio_indices.add(a_idx)
                        observations.append(
                            _build_paired_observation(
                                v_idx,
                                a_idx,
                                "conflicting",
                                spatial_ctx,
                                notes,
                                f"Visual species '{v_cl.species}' conflicts with acoustic species "
                                f"'{a_cl.species}' for the same subject within the matched observation window.",
                            )
                        )
                        break
                    # Distinct species without shared-subject linkage fall through to co_occurring (Pass 3).
                    continue

                same_species_match = bool(
                    v_cl.species
                    and a_cl.species
                    and v_cl.species.strip().lower() == a_cl.species.strip().lower()
                )
                if same_species_match or v_cl.canonical_concept == a_cl.canonical_concept:
                    matched_visual_indices.add(v_idx)
                    matched_audio_indices.add(a_idx)
                    reason = (
                        f"Visual '{v_cl.primary_label}' ({v_cl.species}) and acoustic '{a_cl.primary_label}' "
                        f"({a_cl.species}) corroborate the same taxonomic species."
                        if same_species_match
                        else f"Visual '{v_cl.primary_label}' and acoustic '{a_cl.primary_label}' "
                        f"corroborate canonical concept '{v_cl.canonical_concept}'."
                    )
                    observations.append(
                        _build_paired_observation(
                            v_idx,
                            a_idx,
                            "corroborating",
                            spatial_ctx,
                            notes,
                            reason,
                        )
                    )
                    break

        # Pass 2: Broad parent compatibility (e.g., YOLO elephant + YAMNet Wild animals).
        for v_idx, v_cl in enumerate(visual_clusters):
            if v_idx in matched_visual_indices:
                continue
            for a_idx, a_cl in enumerate(audio_clusters):
                if a_idx in matched_audio_indices or not a_cl.is_broad_context:
                    continue
                if v_cl.canonical_concept not in a_cl.broad_compatible_concepts:
                    continue
                ok, spatial_ctx, notes = self._evaluate_spatio_temporal_match(
                    v_cl,
                    a_cl,
                    time_window_sec=time_window_sec,
                    max_distance_meters=max_distance_meters,
                )
                if not ok:
                    continue

                matched_visual_indices.add(v_idx)
                matched_audio_indices.add(a_idx)
                observations.append(
                    _build_paired_observation(
                        v_idx,
                        a_idx,
                        "compatible",
                        spatial_ctx,
                        notes,
                        f"Broad acoustic category '{a_cl.primary_label}' provides compatible "
                        f"supporting context for visual '{v_cl.primary_label}'.",
                    )
                )
                break

        # Pass 3: Unrelated non-conflicting entities in the same confirmed spatio-temporal window -> co_occurring.
        for v_idx, v_cl in enumerate(visual_clusters):
            if v_idx in matched_visual_indices:
                continue
            for a_idx, a_cl in enumerate(audio_clusters):
                if a_idx in matched_audio_indices:
                    continue
                ok, spatial_ctx, notes = self._evaluate_spatio_temporal_match(
                    v_cl,
                    a_cl,
                    time_window_sec=time_window_sec,
                    max_distance_meters=max_distance_meters,
                )
                if not ok:
                    continue

                matched_visual_indices.add(v_idx)
                matched_audio_indices.add(a_idx)
                observations.append(
                    _build_paired_observation(
                        v_idx,
                        a_idx,
                        "co_occurring",
                        spatial_ctx,
                        notes,
                        f"Visual '{v_cl.primary_label}' and acoustic '{a_cl.primary_label}' "
                        "occurred in the same matched window as distinct non-conflicting entities.",
                    )
                )
                break

        # Pass 4: Remaining unmatched visual-only and acoustic-only observations.
        # Record why cross-modal matching did not happen if another modality was present.
        mismatch_notes_by_v: dict[int, list[str]] = {}
        mismatch_notes_by_a: dict[int, list[str]] = {}
        for v_idx, v_cl in enumerate(visual_clusters):
            if v_idx in matched_visual_indices:
                continue
            for a_idx, a_cl in enumerate(audio_clusters):
                if a_idx in matched_audio_indices:
                    continue
                ok, _sp, notes = self._evaluate_spatio_temporal_match(
                    v_cl,
                    a_cl,
                    time_window_sec=time_window_sec,
                    max_distance_meters=max_distance_meters,
                )
                if not ok and notes:
                    mismatch_notes_by_v.setdefault(v_idx, []).extend(notes)
                    mismatch_notes_by_a.setdefault(a_idx, []).extend(notes)

        for v_idx, v_cl in enumerate(visual_clusters):
            if v_idx in matched_visual_indices:
                continue
            scores = _individual_scores_for_items(v_cl.items)
            strength, low_flag, heuristic, score_warnings = self._strength_and_confidence_flags(
                "visual_only", scores, min_model_score
            )
            extra = mismatch_notes_by_v.get(v_idx, [])
            if audio_clusters and not extra:
                extra = ["No matching acoustic evidence in the visual observation window."]
            elif not audio_clusters and request.audio_signal_summary is None:
                extra = ["No acoustic evidence provided; absence of audio does not imply animal absence."]
            all_warnings = list(dict.fromkeys([*v_cl.warnings, *extra, *score_warnings]))

            # If signal-baseline acoustic features exist in the same confirmed session, note them.
            signal_note = ""
            provenance: dict[str, Any] = {
                "models": sorted({i.event.model_name for i in v_cl.items}),
                "label_mapping_version": self.registry.schema_version,
            }
            if request.audio_signal_summary is not None:
                provenance["audio_signal_context"] = request.audio_signal_summary
                is_silent = bool(request.audio_signal_summary.get("is_silent", False))
                rms_val = request.audio_signal_summary.get("rms_mean")
                signal_note = (
                    f" Accompanying acoustic signal baseline is {'silent' if is_silent else 'active'} "
                    f"(rms_mean={rms_val}) without classifier predictions."
                )

            observations.append(
                FusedObservation(
                    source_event_ids=[i.event.event_id for i in v_cl.items],
                    modalities=sorted(
                        {
                            str(i.event.modality.value if hasattr(i.event.modality, "value") else i.event.modality)
                            for i in v_cl.items
                        }
                    ),
                    canonical_label=v_cl.canonical_concept,
                    species=v_cl.species,
                    individual_model_scores=scores,
                    heuristic_evidence_score=heuristic,
                    observation_interval=v_cl.time_interval,
                    spatial_context=self._single_cluster_spatial(v_cl),
                    evidence_relationship="visual_only",
                    evidence_strength=strength,
                    low_confidence_flag=low_flag,
                    supporting_evidence=[_to_evidence_item(i) for i in v_cl.items],
                    reasoning_summary=(
                        f"Visual detection '{v_cl.primary_label}' observed without corroborating "
                        f"acoustic classifier evidence.{signal_note}"
                    ),
                    warnings=all_warnings,
                    model_provenance=provenance,
                )
            )

        for a_idx, a_cl in enumerate(audio_clusters):
            if a_idx in matched_audio_indices:
                continue
            scores = _individual_scores_for_items(a_cl.items)
            strength, low_flag, heuristic, score_warnings = self._strength_and_confidence_flags(
                "acoustic_only", scores, min_model_score
            )
            extra = mismatch_notes_by_a.get(a_idx, [])
            if not visual_clusters:
                extra = [
                    *extra,
                    "No visual detections present; absence of visual detection does not imply animal absence.",
                ]
            all_warnings = list(dict.fromkeys([*a_cl.warnings, *extra, *score_warnings]))
            observations.append(
                FusedObservation(
                    source_event_ids=[i.event.event_id for i in a_cl.items],
                    modalities=["audio"],
                    canonical_label=a_cl.canonical_concept,
                    species=a_cl.species,
                    individual_model_scores=scores,
                    heuristic_evidence_score=heuristic,
                    observation_interval=a_cl.time_interval,
                    spatial_context=self._single_cluster_spatial(a_cl),
                    evidence_relationship="acoustic_only",
                    evidence_strength=strength,
                    low_confidence_flag=low_flag,
                    supporting_evidence=[_to_evidence_item(i) for i in a_cl.items],
                    reasoning_summary=(
                        f"Acoustic cluster '{a_cl.primary_label}' ({len(a_cl.items)} grouped "
                        "predictions) observed without corroborating visual evidence."
                    ),
                    warnings=all_warnings,
                    model_provenance={
                        "models": sorted({i.event.model_name for i in a_cl.items}),
                        "label_mapping_version": self.registry.schema_version,
                    },
                )
            )

        # Pass 5: Signal-baseline-only acoustic context (when no classifier predictions exist).
        if not audio_clusters and request.audio_signal_summary is not None and not visual_clusters:
            sig = request.audio_signal_summary
            is_silent = bool(sig.get("is_silent", False))
            rms_mean = sig.get("rms_mean", 0.0)
            centroid = sig.get("spectral_centroid_mean_hz", 0.0)
            duration = sig.get("duration_sec", 0.0)
            ctx = request.audio_context or request.context
            rel: EvidenceRelationship = "insufficient_evidence" if is_silent else "signal_context_only"
            strength_sig: EvidenceStrength = "insufficient" if is_silent else "weak"
            observations.append(
                FusedObservation(
                    source_event_ids=[],
                    modalities=["audio"],
                    canonical_label="silent_signal" if is_silent else "acoustic_signal_activity",
                    species=None,
                    individual_model_scores={},
                    heuristic_evidence_score=None,
                    observation_interval=TimeInterval(
                        start_timestamp=ctx.recording_start_timestamp if ctx else None,
                        end_timestamp=(
                            ctx.recording_start_timestamp + timedelta(seconds=float(duration))
                            if ctx and ctx.recording_start_timestamp and duration
                            else None
                        ),
                        relative_start_sec=0.0,
                        relative_end_sec=float(duration) if duration else None,
                        time_basis=(
                            "absolute_capture"
                            if ctx and ctx.recording_start_timestamp
                            else "relative_recording_offset"
                        ),
                    ),
                    spatial_context=SpatialContext(
                        sensor_id=ctx.sensor_id if ctx else None,
                        sensor_zone=ctx.sensor_zone if ctx else None,
                        latitude=ctx.latitude if ctx else None,
                        longitude=ctx.longitude if ctx else None,
                        location_accuracy=ctx.location_accuracy if ctx else None,
                        spatial_match_status=(
                            "matched_confirmed_session"
                            if ctx and ctx.user_confirmed_shared_session
                            else "unknown"
                        ),
                    ),
                    evidence_relationship=rel,
                    evidence_strength=strength_sig,
                    low_confidence_flag=False,
                    supporting_evidence=[],
                    reasoning_summary=(
                        "Audio clip is silent with no visual or classifier detections."
                        if is_silent
                        else f"Measured acoustic energy (rms_mean={rms_mean}, "
                        f"spectral_centroid={centroid} Hz) without trained classifier predictions."
                    ),
                    warnings=[
                        "Signal features alone cannot classify wildlife species or sound categories."
                    ],
                    model_provenance={"audio_signal_summary": sig},
                )
            )

        if not observations and not request.events and request.audio_signal_summary is None:
            global_warnings.append("No detection events or signal features provided.")

        relationship_counts: dict[str, int] = {}
        for obs in observations:
            relationship_counts[obs.evidence_relationship] = (
                relationship_counts.get(obs.evidence_relationship, 0) + 1
            )
            for w in obs.warnings:
                if w not in global_warnings:
                    global_warnings.append(w)

        modalities_analyzed = sorted(
            {
                *(str(e.modality.value if hasattr(e.modality, "value") else e.modality) for e in request.events),
                *(["audio"] if request.audio_signal_summary is not None else []),
            }
        )

        session_id = (
            (request.context.session_id if request.context else None)
            or (request.vision_context.session_id if request.vision_context else None)
            or (request.audio_context.session_id if request.audio_context else None)
        )

        return FusionResponse(
            session_id=session_id,
            modalities_analyzed=modalities_analyzed,
            total_input_events=len(request.events),
            total_observations=len(observations),
            observations=observations,
            relationship_counts=relationship_counts,
            warnings=global_warnings,
            fusion_config={
                "time_window_sec": time_window_sec,
                "max_distance_meters": max_distance_meters,
                "min_model_score": min_model_score,
                "label_mapping_version": self.registry.schema_version,
            },
        )


_fusion_cache_lock = threading.Lock()
_fusion_cache: dict[tuple[Path, float, float, float], MultimodalFusionEngine] = {}


def get_fusion_engine(settings: Settings | None = None) -> MultimodalFusionEngine:
    """Return a cached MultimodalFusionEngine instance for active settings."""
    cfg = settings or get_settings()
    key = (
        cfg.fusion_label_mapping_path.resolve(),
        cfg.fusion_time_window_sec,
        cfg.fusion_max_distance_meters,
        cfg.fusion_min_model_score,
    )
    with _fusion_cache_lock:
        engine = _fusion_cache.get(key)
        if engine is None:
            engine = MultimodalFusionEngine(
                label_mapping_path=cfg.fusion_label_mapping_path,
                default_time_window_sec=cfg.fusion_time_window_sec,
                default_max_distance_meters=cfg.fusion_max_distance_meters,
                default_min_model_score=cfg.fusion_min_model_score,
            )
            _fusion_cache[key] = engine
        return engine
