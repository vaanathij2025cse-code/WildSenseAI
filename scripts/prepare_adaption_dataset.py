"""Import an offline Adaption export. --legacy-dev preserves Phase 4 preparation.

Generates:
- datasets/adaption_reasoning/reasoning_dev.jsonl (dev records: reference inference + synthetic scenarios)
- datasets/adaption_reasoning/reasoning_adaption_upload.jsonl (Adaption column-mapped JSONL for upload)
- datasets/adaption_reasoning/reasoning_eval.jsonl (isolated eval records: calibration inference + disjoint synthetic scenarios)
- datasets/adaption_reasoning/dataset_manifest.json (validation, grounding, deduplication, and leakage checks)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import Settings
from backend.engines.dataset_engine import safe_path
from backend.engines.open_set_engine import BioNovelOpenSetEngine, ReferenceIndexSnapshot
from backend.integrations.adaption_client import validate_reasoning_grounding
from backend.schemas.analytics import AnomalyItem, AnomalyResult, EmbeddingRecord
from backend.schemas.audio import AcousticFeatures
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.discovery import DiscoveryAnalysisResponse
from backend.schemas.fusion import (
    FusedObservation,
    FusionResponse,
    ObservationContext,
    SpatialContext,
    TimeInterval,
)
from backend.schemas.scientific_reasoning import (
    DatasetValidationReport,
    ReasoningCompletion,
    ReasoningDatasetRecord,
    SyntheticStatus,
)
from backend.schemas.wildlife import SpeciesCandidate, WildlifeDetection
from backend.services.discovery_service import DiscoveryService


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _format_context_from_discovery(res: DiscoveryAnalysisResponse) -> dict[str, Any]:
    """Extract grounded structured evidence context from a BioNovel DiscoveryAnalysisResponse."""
    return {
        "observation_id": res.observation_id,
        "decision_category": res.decision_category,
        "supported_taxonomic_rank": res.supported_taxonomic_rank,
        "candidate_species": [c.model_dump(mode="json") for c in res.candidate_species],
        "original_model_predictions": res.original_model_predictions,
        "biological_evidence": res.biological_evidence.model_dump(mode="json"),
        "environmental_evidence": res.environmental_evidence.model_dump(mode="json"),
        "reference_similarity": res.reference_similarity.model_dump(mode="json"),
        "novelty_indicators": res.novelty_indicators.model_dump(mode="json"),
        "signal_quality": res.signal_quality.model_dump(mode="json"),
        "modality_availability": res.modality_availability.model_dump(mode="json"),
        "missing_evidence": {
            "missing_modalities": res.modality_availability.missing_modalities,
            "missing_measurements": res.signal_quality.missing_measurements,
        },
        "calibration_status": res.calibration_status.model_dump(mode="json"),
        "warnings": res.warnings,
    }


def _build_prompt(res: DiscoveryAnalysisResponse, source_label: str) -> str:
    mods = ", ".join(res.modality_availability.modalities_analyzed) or "unknown"
    top_cand = (
        f"{res.candidate_species[0].scientific_name or res.candidate_species[0].common_name} "
        f"({res.candidate_species[0].taxon_rank}, {res.candidate_species[0].confidence:.2f})"
        if res.candidate_species
        else "none"
    )
    signals = (
        res.biological_evidence.camera_animal_detections[:2]
        + res.biological_evidence.acoustic_biological_classes[:2]
        + res.environmental_evidence.natural_environmental[:2]
        + res.environmental_evidence.anthropogenic_or_artefact[:2]
    )
    sig_str = ", ".join(signals[:3]) if signals else "none"
    return (
        f"Analyze the structured BioNovel ecological evidence for observation '{source_label}' "
        f"(modalities: {mods}; BioNovel decision: {res.decision_category}; top candidate: {top_cand}; "
        f"observed signals: {sig_str}; reference similarity status: {res.reference_similarity.status}) "
        "and produce a grounded scientific investigation summary, contradiction check, uncertainty "
        "explanation, and next steps without overriding the deterministic decision category or fabricating evidence."
    )


def _build_grounded_completion(
    res: DiscoveryAnalysisResponse,
    *,
    scenario_note: str | None = None,
) -> ReasoningCompletion:
    """Derive a strictly evidence-grounded completion directly from BioNovel outputs."""
    mods = ", ".join(res.modality_availability.modalities_analyzed) or "no active modality"
    top_cand = res.candidate_species[0] if res.candidate_species else None
    cand_desc = (
        f"Top taxonomic candidate is {top_cand.scientific_name or top_cand.common_name} "
        f"(rank={top_cand.taxon_rank}, confidence={top_cand.confidence:.2f}, model={top_cand.model_name})."
        if top_cand
        else "No taxonomic species candidate met reporting criteria."
    )
    reason_desc = res.decision_reasons[0] if res.decision_reasons else f"Decision: {res.decision_category}."
    evidence_summary = f"[{mods}] {reason_desc} {cand_desc}"
    if scenario_note:
        evidence_summary = f"{evidence_summary} {scenario_note}".strip()

    supporting = list(res.supporting_evidence)
    if not supporting:
        supporting = list(res.decision_reasons)

    limitations = [
        f"Calibration status is {res.calibration_status.status} ({res.calibration_status.policy_version}); scientific performance is not statistically established.",
    ]
    if res.reference_similarity.visual_embedding_status == "unavailable_no_extractor":
        limitations.append(
            "Visual embedding similarity is unavailable in Phase 3; visual novelty cannot rely on image vector distance."
        )
    if res.modality_availability.missing_modalities:
        limitations.append(
            f"Missing modalities ({', '.join(res.modality_availability.missing_modalities)}); absence of evidence does not imply biological absence."
        )
    if not res.modality_availability.ecological_context_present:
        limitations.append(
            "Ecological/location metadata is absent; seasonal and geographic plausibility priors were not applied."
        )

    return ReasoningCompletion(
        decision_category=res.decision_category,
        evidence_summary=evidence_summary,
        supporting_evidence=supporting,
        contradicting_evidence=list(res.contradicting_evidence),
        uncertainty_reasons=list(res.uncertainty_reasons) or [
            "Provisional uncalibrated decision policy; human verification recommended before biodiversity reporting."
        ],
        recommended_investigation=res.recommended_investigation,
        scientific_limitations=list(dict.fromkeys(limitations)),
    )


def _synth_vec(dim: int = 1024, axis: int = 0) -> list[float]:
    import numpy as np

    arr = np.zeros(dim, dtype=np.float64)
    arr[axis % dim] = 1.0
    return arr.tolist()


def _synth_audio_features(*, silent: bool = False, rms_mean: float = 0.04, rms_max: float = 0.25, duration: float = 4.0) -> AcousticFeatures:
    return AcousticFeatures(
        duration_sec=duration,
        rms_mean=0.0 if silent else rms_mean,
        rms_max=0.0 if silent else rms_max,
        zcr_mean=0.05,
        zcr_max=0.12,
        spectral_centroid_mean_hz=1350.0,
        spectral_centroid_max_hz=2600.0,
        mfcc_mean=[0.0] * 13,
        mfcc_std=[0.1] * 13,
        mel_band_means_db=[-22.0] * 40,
        mel_db_min=-60.0,
        mel_db_max=-5.0,
        mel_db_mean=-24.0,
        n_mfcc=13,
        n_mels=40,
        is_silent=silent,
    )


def _build_synthetic_scenarios(
    engine: BioNovelOpenSetEngine,
    ref_snapshot: ReferenceIndexSnapshot | None,
) -> tuple[list[ReasoningDatasetRecord], list[ReasoningDatasetRecord]]:
    """Create explicitly labelled synthetic scenarios covering all 20 required scenarios across disjoint dev/eval groups."""
    dev_specs: list[tuple[str, str, str, DiscoveryAnalysisResponse]] = []
    eval_specs: list[tuple[str, str, str, DiscoveryAnalysisResponse]] = []

    def _add(
        target: list[tuple[str, str, str, DiscoveryAnalysisResponse]],
        rec_id: str,
        group: str,
        note: str,
        **eval_kwargs: Any,
    ) -> None:
        snap = eval_kwargs.pop("ref_override", ref_snapshot)
        res = engine.evaluate_observation(**eval_kwargs, reference_snapshot=snap)
        target.append((rec_id, group, note, res))

    # --- 1. Supported known species ---
    _add(
        dev_specs, "syn-dev-01", "known_species_audio",
        "Synthetic dev example of supported known acoustic species matching reference.",
        source="syn_peafowl_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Indian Peafowl", species="Pavo cristatus", confidence=0.91, source="syn_peafowl_dev.wav", model_name="birdnet-v2.4", metadata={"taxon_rank": "species"})],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_peafowl_dev.wav", vector=_synth_vec(1024, 0)),
    )
    _add(
        eval_specs, "syn-eval-01", "eval_known_species_visual",
        "Synthetic eval example of supported known visual species matching reference.",
        source="syn_giraffe_eval.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.94, common_name="giraffe", scientific_name="Giraffa camelopardalis", taxon_rank="species", classification_confidence=0.95, is_uncertain_or_unknown=False)],
        image_quality={"valid": True, "width": 800, "height": 600},
    )

    # --- 2. High-confidence but conflicting predictions ---
    _add(
        dev_specs, "syn-dev-02", "high_conf_conflict_intra",
        "Synthetic dev example of competing high-confidence species within SpeciesNet top-k.",
        source="syn_conflict_intra.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(
            detection_index=0, category="1", detector_label="animal", detector_confidence=0.93,
            common_name="impala", scientific_name="Aepyceros melampus", taxon_rank="species", classification_confidence=0.61,
            top_k_candidates=[
                SpeciesCandidate(raw_label="a", common_name="impala", scientific_name="Aepyceros melampus", taxon_rank="species", confidence=0.61, is_confirmed_species=True),
                SpeciesCandidate(raw_label="b", common_name="cape buffalo", scientific_name="Syncerus caffer", taxon_rank="species", confidence=0.58, is_confirmed_species=True),
            ],
        )],
    )
    _add(
        eval_specs, "syn-eval-02", "eval_high_conf_conflict",
        "Synthetic eval example of two competing high-confidence species predictions.",
        source="syn_conflict_eval.jpg", modalities_present=["image"],
        vision_detections=[
            DetectionEvent(modality=Modality.IMAGE, label="giraffe", species="Giraffa camelopardalis", confidence=0.82, source="syn_conflict_eval.jpg", model_name="speciesnet-v4", metadata={"taxon_rank": "species"}),
            DetectionEvent(modality=Modality.IMAGE, label="african buffalo", species="Syncerus caffer", confidence=0.79, source="syn_conflict_eval.jpg", model_name="speciesnet-v4", metadata={"taxon_rank": "species"}),
        ],
    )

    # --- 3. Credible biological evidence with reference novelty ---
    _add(
        dev_specs, "syn-dev-03", "bio_reference_novelty",
        "Synthetic dev example of biological call distant from reference YAMNet embeddings.",
        source="syn_novel_call_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Wild animals", species=None, confidence=0.87, source="syn_novel_call_dev.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_novel_call_dev.wav", vector=_synth_vec(1024, 511)),
    )
    _add(
        eval_specs, "syn-eval-03", "eval_bio_reference_novelty",
        "Synthetic eval example of biological bird vocalization distant from reference embeddings.",
        source="syn_novel_bird_eval.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Bird vocalization, bird call, bird song", species=None, confidence=0.85, source="syn_novel_bird_eval.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_novel_bird_eval.wav", vector=_synth_vec(1024, 701)),
    )

    # --- 4. Environmental rain and wind ---
    _add(
        dev_specs, "syn-dev-04", "env_rain_wind",
        "Synthetic dev example of heavy rain and wind environmental audio.",
        source="syn_rain_wind_dev.wav", modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(modality=Modality.AUDIO, label="Rain", species=None, confidence=0.89, source="syn_rain_wind_dev.wav", model_name="yamnet-tflite"),
            DetectionEvent(modality=Modality.AUDIO, label="Wind", species=None, confidence=0.74, source="syn_rain_wind_dev.wav", model_name="yamnet-tflite"),
        ],
        audio_summary_features=_synth_audio_features(),
    )

    # --- 5. Environmental artefacts (vehicle / machinery / blank) ---
    _add(
        dev_specs, "syn-dev-05a", "env_artefact_machinery",
        "Synthetic dev example of anthropogenic machinery/vehicle noise.",
        source="syn_engine_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Engine", species=None, confidence=0.83, source="syn_engine_dev.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
    )
    _add(
        dev_specs, "syn-dev-05b", "env_artefact_blank_frame",
        "Synthetic dev example of blank camera-trap frame.",
        source="syn_blank_dev.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="0", detector_label="blank", detector_confidence=0.96, common_name="blank", scientific_name=None, taxon_rank="blank", classification_confidence=0.96)],
    )
    _add(
        eval_specs, "syn-eval-05", "eval_env_artefact",
        "Synthetic eval example of vehicle noise artefact.",
        source="syn_vehicle_eval.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Vehicle", species=None, confidence=0.86, source="syn_vehicle_eval.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
    )

    # --- 6. Silence ---
    _add(
        dev_specs, "syn-dev-06", "signal_silence",
        "Synthetic dev example of silent audio waveform failing minimum RMS threshold.",
        source="syn_silent_dev.wav", modalities_present=["audio"],
        audio_summary_features=_synth_audio_features(silent=True),
    )
    _add(
        eval_specs, "syn-eval-06", "eval_signal_silence",
        "Synthetic eval example of near-silent audio waveform.",
        source="syn_silent_eval.wav", modalities_present=["audio"],
        audio_summary_features=_synth_audio_features(silent=True, duration=1.5),
    )

    # --- 7. Missing reference embeddings ---
    _add(
        dev_specs, "syn-dev-07", "missing_reference_index",
        "Synthetic dev example where biological signal is observed with missing reference index.",
        source="syn_noref_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Bird", species=None, confidence=0.84, source="syn_noref_dev.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_noref_dev.wav", vector=_synth_vec(1024, 250)),
        ref_override=None,
    )
    _add(
        eval_specs, "syn-eval-07", "eval_missing_reference",
        "Synthetic eval example evaluating biological sound without a reference index.",
        source="syn_noref_eval.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Frog", species=None, confidence=0.81, source="syn_noref_eval.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_noref_eval.wav", vector=_synth_vec(1024, 333)),
        ref_override=None,
    )

    # --- 8. Unsupported taxonomic specificity ---
    _add(
        dev_specs, "syn-dev-08", "unsupported_taxonomic_specificity",
        "Synthetic dev example of coarse order-level animal detection without species support.",
        source="syn_order_dev.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.89, common_name="artiodactyla", scientific_name="Artiodactyla", taxon_rank="order", classification_confidence=0.84, is_uncertain_or_unknown=True)],
    )

    # --- 9. Family-level recognition ---
    _add(
        dev_specs, "syn-dev-09", "family_level_taxonomy",
        "Synthetic dev example of Bovidae family-level recognition that must abstain as ambiguous.",
        source="syn_bovidae_dev.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.92, common_name="bovidae family", scientific_name="Bovidae", taxon_rank="family", classification_confidence=0.88, is_uncertain_or_unknown=True)],
    )
    _add(
        eval_specs, "syn-eval-09", "eval_family_level_taxonomy",
        "Synthetic eval example of Felidae family-level recognition.",
        source="syn_felidae_eval.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.91, common_name="felidae family", scientific_name="Felidae", taxon_rank="family", classification_confidence=0.86, is_uncertain_or_unknown=True)],
    )

    # --- 10. Multiple candidate species ---
    _add(
        dev_specs, "syn-dev-10", "multiple_candidate_species",
        "Synthetic dev example with multiple candidate species in one frame.",
        source="syn_multi_cand_dev.jpg", modalities_present=["image"],
        wildlife_detections=[
            WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.90, common_name="giraffe", scientific_name="Giraffa camelopardalis", taxon_rank="species", classification_confidence=0.64),
            WildlifeDetection(detection_index=1, category="1", detector_label="animal", detector_confidence=0.87, common_name="impala", scientific_name="Aepyceros melampus", taxon_rank="species", classification_confidence=0.62),
        ],
    )

    # --- 11. Missing audio modality ---
    _add(
        dev_specs, "syn-dev-11", "missing_audio_modality",
        "Synthetic dev example with camera-trap image only and missing acoustic stream.",
        source="syn_img_only_dev.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.95, common_name="cape buffalo", scientific_name="Syncerus caffer", taxon_rank="species", classification_confidence=0.91)],
        image_quality={"valid": True, "width": 1024, "height": 768},
    )

    # --- 12. Missing visual modality ---
    _add(
        dev_specs, "syn-dev-12", "missing_visual_modality",
        "Synthetic dev example with acoustic recording only and missing camera-trap visual frame.",
        source="syn_aud_only_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Indian Peafowl", species="Pavo cristatus", confidence=0.89, source="syn_aud_only_dev.wav", model_name="birdnet-v2.4", metadata={"taxon_rank": "species"})],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_aud_only_dev.wav", vector=_synth_vec(1024, 0)),
    )

    # --- 13. Missing ecological metadata ---
    _add(
        dev_specs, "syn-dev-13", "missing_ecological_metadata",
        "Synthetic dev example with no GPS coordinates, habitat, or season metadata.",
        source="syn_no_eco_dev.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.88, common_name="impala", scientific_name="Aepyceros melampus", taxon_rank="species", classification_confidence=0.84)],
        ecological_context={},
    )

    # --- 14. Conflicting multimodal evidence ---
    _add(
        dev_specs, "syn-dev-14", "conflicting_multimodal",
        "Synthetic dev example where visual and acoustic species conflict in a fused session.",
        source="syn_mm_conflict_dev", modalities_present=["image", "audio"],
        vision_detections=[DetectionEvent(modality=Modality.IMAGE, label="giraffe", species="Giraffa camelopardalis", confidence=0.92, source="syn_mm_conflict_dev.jpg", model_name="speciesnet-v4", metadata={"taxon_rank": "species"})],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Indian Peafowl", species="Pavo cristatus", confidence=0.88, source="syn_mm_conflict_dev.wav", model_name="birdnet-v2.4", metadata={"taxon_rank": "species"})],
        fusion_response=FusionResponse(
            total_input_events=2, total_observations=1,
            observations=[FusedObservation(canonical_label="giraffe", species="Giraffa camelopardalis", observation_interval=TimeInterval(), spatial_context=SpatialContext(), evidence_relationship="conflicting", evidence_strength="weak", reasoning_summary="Visual and acoustic species conflict.")],
        ),
    )
    _add(
        eval_specs, "syn-eval-14", "eval_conflicting_multimodal",
        "Synthetic eval example of cross-modal visual/acoustic species conflict.",
        source="syn_mm_conflict_eval", modalities_present=["image", "audio"],
        vision_detections=[DetectionEvent(modality=Modality.IMAGE, label="impala", species="Aepyceros melampus", confidence=0.86, source="syn_mm_conflict_eval.jpg", model_name="speciesnet-v4", metadata={"taxon_rank": "species"})],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Indian Peafowl", species="Pavo cristatus", confidence=0.84, source="syn_mm_conflict_eval.wav", model_name="birdnet-v2.4", metadata={"taxon_rank": "species"})],
        fusion_response=FusionResponse(
            total_input_events=2, total_observations=1,
            observations=[FusedObservation(canonical_label="impala", species="Aepyceros melampus", observation_interval=TimeInterval(), spatial_context=SpatialContext(), evidence_relationship="conflicting", evidence_strength="weak", reasoning_summary="Cross-modal species conflict.")],
        ),
    )

    # --- 15. Unrelated image and audio captures ---
    _add(
        dev_specs, "syn-dev-15", "unrelated_image_audio_captures",
        "Synthetic dev example where image and audio lack shared timestamps/zones so fusion keeps them independent.",
        source="syn_unrelated_dev", modalities_present=["image", "audio"],
        vision_detections=[DetectionEvent(modality=Modality.IMAGE, label="giraffe", species="Giraffa camelopardalis", confidence=0.90, source="syn_unrelated_img.jpg", model_name="speciesnet-v4", metadata={"taxon_rank": "species"})],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Rain", species=None, confidence=0.85, source="syn_unrelated_aud.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(),
        fusion_response=FusionResponse(
            total_input_events=2, total_observations=2,
            observations=[
                FusedObservation(canonical_label="giraffe", species="Giraffa camelopardalis", observation_interval=TimeInterval(), spatial_context=SpatialContext(), evidence_relationship="visual_only", evidence_strength="moderate", reasoning_summary="Independent visual capture."),
                FusedObservation(canonical_label="rain", species=None, observation_interval=TimeInterval(), spatial_context=SpatialContext(), evidence_relationship="acoustic_only", evidence_strength="moderate", reasoning_summary="Independent acoustic capture."),
            ],
        ),
    )

    # --- 16. Low-quality recordings ---
    _add(
        dev_specs, "syn-dev-16", "low_quality_recording",
        "Synthetic dev example of clipped/ultra-short low-quality audio recording.",
        source="syn_lowq_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Bird", species=None, confidence=0.31, source="syn_lowq_dev.wav", model_name="yamnet-tflite")],
        audio_summary_features=_synth_audio_features(rms_mean=0.02, rms_max=0.995, duration=0.18),
    )

    # --- 17. Overlapping vocalizations ---
    _add(
        dev_specs, "syn-dev-17", "overlapping_vocalizations",
        "Synthetic dev example of overlapping bird and frog acoustic calls with rain.",
        source="syn_overlap_dev.wav", modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(modality=Modality.AUDIO, label="Bird", species=None, confidence=0.72, source="syn_overlap_dev.wav", model_name="yamnet-tflite"),
            DetectionEvent(modality=Modality.AUDIO, label="Frog", species=None, confidence=0.68, source="syn_overlap_dev.wav", model_name="yamnet-tflite"),
            DetectionEvent(modality=Modality.AUDIO, label="Rain", species=None, confidence=0.64, source="syn_overlap_dev.wav", model_name="yamnet-tflite"),
        ],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_overlap_dev.wav", vector=_synth_vec(1024, 612)),
    )

    # --- 18. Blurred or obstructed images ---
    _add(
        dev_specs, "syn-dev-18", "blurred_obstructed_image",
        "Synthetic dev example of low-resolution/obstructed image failing minimum image dimensions.",
        source="syn_blur_dev.jpg", modalities_present=["image"],
        wildlife_detections=[WildlifeDetection(detection_index=0, category="1", detector_label="animal", detector_confidence=0.38, common_name="mammal", scientific_name=None, taxon_rank="class", classification_confidence=0.29)],
        image_quality={"valid": True, "width": 24, "height": 24, "warnings": ["Low resolution / blurred subject"]},
    )
    _add(
        eval_specs, "syn-eval-18", "eval_blurred_obstructed_image",
        "Synthetic eval example of degraded low-resolution camera-trap crop.",
        source="syn_blur_eval.jpg", modalities_present=["image"],
        image_quality={"valid": False, "width": 20, "height": 20, "reason": "Subject severely blurred/obstructed"},
    )

    # --- 19. Unusual ecological occurrence ---
    _add(
        dev_specs, "syn-dev-19", "unusual_ecological_occurrence",
        "Synthetic dev example where BirdNET geographic meta-model flags very low seasonal/site occurrence.",
        source="syn_geo_unusual_dev.wav", modalities_present=["audio"],
        audio_predictions=[DetectionEvent(modality=Modality.AUDIO, label="Indian Peafowl", species="Pavo cristatus", confidence=0.78, source="syn_geo_unusual_dev.wav", model_name="birdnet-v2.4", metadata={"taxon_rank": "species", "geo_occurrence_score": 0.004})],
        audio_summary_features=_synth_audio_features(),
        audio_embedding=EmbeddingRecord(source="syn_geo_unusual_dev.wav", vector=_synth_vec(1024, 0)),
        ecological_context={"latitude": 64.1, "longitude": -21.9, "sensor_zone": "arctic-test-synthetic"},
    )

    # --- 20. Repeated unfamiliar biological observations ---
    _add(
        dev_specs, "syn-dev-20", "repeated_unfamiliar_biology",
        "Synthetic dev example of repeated unfamiliar bioacoustic pattern corroborated by Isolation Forest outlier score.",
        source="syn_repeated_novel_dev.wav", modalities_present=["audio"],
        audio_predictions=[
            DetectionEvent(modality=Modality.AUDIO, label="Wild animals", species=None, confidence=0.91, source="syn_repeated_novel_dev.wav", model_name="yamnet-tflite", metadata={"start_sec": 0.0, "end_sec": 3.0}),
            DetectionEvent(modality=Modality.AUDIO, label="Wild animals", species=None, confidence=0.89, source="syn_repeated_novel_dev.wav", model_name="yamnet-tflite", metadata={"start_sec": 3.0, "end_sec": 6.0}),
        ],
        audio_summary_features=_synth_audio_features(duration=6.0),
        audio_embedding=EmbeddingRecord(source="syn_repeated_novel_dev.wav", vector=_synth_vec(1024, 888)),
        anomaly_result=AnomalyResult(
            status="scored", baseline_name="bionovel_reference", sample_count=19, min_required_samples=12,
            items=[AnomalyItem(embedding_id="syn-anom-20", source="syn_repeated_novel_dev.wav", decision_score=-0.14, anomaly_score=0.76, is_anomaly=True)],
            anomaly_count=1,
        ),
    )

    def _to_record(
        rec_id: str,
        group: str,
        note: str,
        res: DiscoveryAnalysisResponse,
        split_name: str,
    ) -> ReasoningDatasetRecord:
        return ReasoningDatasetRecord(
            record_id=rec_id,
            prompt=_build_prompt(res, rec_id),
            context=_format_context_from_discovery(res),
            completion=_build_grounded_completion(res, scenario_note=note),
            provenance={
                "origin": "controlled_synthetic_scenario",
                "held_out_test_used": False,
                "scenario_note": note,
            },
            source_sample_ids=[],
            synthetic_status="synthetic_scenario",
            scenario_group=group,
            split=split_name,  # type: ignore[arg-type]
            schema_version="1.0",
        )

    dev_records = [_to_record(r_id, grp, nt, res, "dev") for r_id, grp, nt, res in dev_specs]
    eval_records = [_to_record(r_id, grp, nt, res, "eval") for r_id, grp, nt, res in eval_specs]
    return dev_records, eval_records


def _jaccard_tokens(text: str) -> set[str]:
    return {tok for tok in text.lower().split() if len(tok) > 2}


def validate_and_export(
    *,
    dev_records: list[ReasoningDatasetRecord],
    eval_records: list[ReasoningDatasetRecord],
    frozen_test_sample_ids: set[str],
    output_dir: Path,
) -> DatasetValidationReport:
    """Validate grounding, duplicates, near-duplicates, and split leakage, then write JSONL files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rejected: list[dict[str, Any]] = []
    near_dups: list[str] = []

    def _clean(records: list[ReasoningDatasetRecord]) -> tuple[list[ReasoningDatasetRecord], int]:
        kept: list[ReasoningDatasetRecord] = []
        seen_exact: set[str] = set()
        exact_dups = 0
        for rec in records:
            exact_key = json.dumps(
                {"prompt": rec.prompt.strip().lower(), "completion": rec.completion.model_dump()},
                sort_keys=True,
            )
            if exact_key in seen_exact:
                exact_dups += 1
                continue
            errors = validate_reasoning_grounding(context=rec.context, completion=rec.completion)
            if errors:
                rejected.append({"record_id": rec.record_id, "errors": errors})
                continue
            seen_exact.add(exact_key)
            kept.append(rec)
        return kept, exact_dups

    clean_dev, dups_dev = _clean(dev_records)
    clean_eval, dups_eval = _clean(eval_records)

    # Near-duplicate detection across dev+eval prompts
    for i, a in enumerate(clean_dev):
        ta = _jaccard_tokens(a.prompt)
        for b in clean_dev[i + 1 :]:
            tb = _jaccard_tokens(b.prompt)
            if ta and tb:
                jacc = len(ta & tb) / len(ta | tb)
                if jacc >= 0.92:
                    near_dups.append(f"{a.record_id} ~ {b.record_id} (jaccard={jacc:.2f})")

    dev_sample_ids = {sid for r in clean_dev for sid in r.source_sample_ids}
    eval_sample_ids = {sid for r in clean_eval for sid in r.source_sample_ids}
    dev_groups = {r.scenario_group for r in clean_dev}
    eval_groups = {r.scenario_group for r in clean_eval}

    overlap_samples = sorted(dev_sample_ids & eval_sample_ids)
    overlap_groups = sorted(dev_groups & eval_groups)
    test_leakage = sorted((dev_sample_ids | eval_sample_ids) & frozen_test_sample_ids)

    leakage = {
        "dev_eval_sample_overlap": len(overlap_samples),
        "dev_eval_scenario_group_overlap": len(overlap_groups),
        "frozen_test_sample_leakage": len(test_leakage),
        "overlap_sample_ids": overlap_samples,
        "overlap_scenario_groups": overlap_groups,
        "leaked_test_sample_ids": test_leakage,
    }

    dev_path = output_dir / "reasoning_dev.jsonl"
    upload_path = output_dir / "reasoning_adaption_upload.jsonl"
    eval_path = output_dir / "reasoning_eval.jsonl"
    manifest_path = output_dir / "dataset_manifest.json"

    dev_path.write_text(
        "\n".join(json.dumps(r.model_dump(mode="json"), sort_keys=True) for r in clean_dev) + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps(r.model_dump(mode="json"), sort_keys=True) for r in clean_eval) + "\n",
        encoding="utf-8",
    )

    # Adaption column-mapped JSONL (prompt, context JSON string, completion JSON string + provenance)
    upload_rows = []
    for r in clean_dev:
        upload_rows.append(
            json.dumps(
                {
                    "record_id": r.record_id,
                    "prompt": r.prompt,
                    "context": json.dumps(r.context, sort_keys=True),
                    "completion": json.dumps(r.completion.model_dump(mode="json"), sort_keys=True),
                    "provenance": r.provenance,
                    "source_sample_ids": r.source_sample_ids,
                    "synthetic_status": r.synthetic_status,
                    "scenario_group": r.scenario_group,
                    "split": r.split,
                    "schema_version": r.schema_version,
                },
                sort_keys=True,
            )
        )
    upload_path.write_text("\n".join(upload_rows) + "\n", encoding="utf-8")

    valid_flag = (
        len(rejected) == 0
        and leakage["dev_eval_sample_overlap"] == 0
        and leakage["dev_eval_scenario_group_overlap"] == 0
        and leakage["frozen_test_sample_leakage"] == 0
        and len(clean_dev) > 0
        and len(clean_eval) > 0
    )

    report = DatasetValidationReport(
        valid=valid_flag,
        dev_count=len(clean_dev),
        eval_count=len(clean_eval),
        dev_real_count=sum(1 for r in clean_dev if r.synthetic_status != "synthetic_scenario"),
        dev_synthetic_count=sum(1 for r in clean_dev if r.synthetic_status == "synthetic_scenario"),
        eval_real_count=sum(1 for r in clean_eval if r.synthetic_status != "synthetic_scenario"),
        eval_synthetic_count=sum(1 for r in clean_eval if r.synthetic_status == "synthetic_scenario"),
        scenario_groups_covered=sorted(dev_groups),
        exact_duplicates_removed=dups_dev + dups_eval,
        near_duplicate_warnings=near_dups[:25],
        rejected_records=rejected,
        leakage_checks=leakage,
        dev_sha256=_sha256_file(dev_path),
        adaption_upload_sha256=_sha256_file(upload_path),
        eval_sha256=_sha256_file(eval_path),
    )
    manifest_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate, index and evaluate one or more offline ecological exports.")
    parser.add_argument("--input", type=Path, action="append", dest="inputs",
                        help="Original JSONL, JSON or CSV export (repeat for multiple exports)")
    parser.add_argument("--confirm-adaption", action="store_true",
                        help="Attest that these are the team's genuine synthetic Adaption AI exports")
    parser.add_argument("--legacy-dev", action="store_true", help="Build the Phase 4 development upload instead")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if not args.legacy_dev and not args.output_dir:
        from backend.services.research_import import prepare
        try:
            corpus = prepare(Settings.from_env(), sources=args.inputs, confirm_adaption=args.confirm_adaption)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(corpus.provenance.status)
        print(corpus.quality.model_dump_json(indent=2))
        return 1 if (args.confirm_adaption and not corpus.provenance.verified) or (
            corpus.quality.sha256 and not corpus.quality.accepted_rows) else 0
    if args.inputs or args.confirm_adaption:
        parser.error("Legacy development options cannot be combined with export import")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("YOLO_OFFLINE", "true")

    settings = Settings.from_env()
    out_dir = args.output_dir or settings.adaption_dataset_dir

    svc = DiscoveryService(settings)
    catalog = svc.dataset_service.load()
    if not catalog.rows or not catalog.plan:
        raise SystemExit("Dataset catalog or split plan is missing; import and split pilot dataset first.")

    ref_snapshot = svc.ref_manager.load_snapshot(include_vectors=False)
    if ref_snapshot is None:
        raise SystemExit("BioNovel reference index is not built; run POST /api/v1/discovery/reference/build first.")

    frozen_test_ids = {r.sample_id for r in catalog.rows if r.split == "test"}

    # 1. Real development records strictly from split=='reference' (never test!)
    dev_real: list[ReasoningDatasetRecord] = []
    for row in catalog.rows:
        if row.split != "reference" or row.errors or row.modality == "tabular":
            continue
        if row.modality == "audio" and Path(row.relative_path or "").suffix.lower() not in {".wav", ".mp3", ".flac"}:
            continue
        media_path = safe_path(settings.datasets_dir, row.relative_path or "")
        media_bytes = media_path.read_bytes()
        rec_name = Path(row.source_record_id or media_path.name).name
        if row.modality == "image":
            res = svc.analyze_media_bytes(
                image_bytes=media_bytes,
                image_filename=rec_name,
                observation_id=row.sample_id,
                reference_snapshot_override=ref_snapshot,
                use_snapshot_override=True,
            )
        else:
            res = svc.analyze_media_bytes(
                audio_bytes=media_bytes,
                audio_filename=rec_name,
                observation_id=row.sample_id,
                reference_snapshot_override=ref_snapshot,
                use_snapshot_override=True,
                exclude_reference_source=row.source_record_id,
            )
        rec_id = f"real-ref-{row.sample_id[:12]}"
        group = f"real_ref_{(row.scientific_name or row.biological_label or row.modality).lower().replace(' ', '_')}"
        dev_real.append(
            ReasoningDatasetRecord(
                record_id=rec_id,
                prompt=_build_prompt(res, row.source_record_id or rec_id),
                context=_format_context_from_discovery(res),
                completion=_build_grounded_completion(res),
                provenance={
                    "origin": "wildsense_pilot_manifest",
                    "dataset_split": "reference",
                    "source_dataset": row.source_dataset,
                    "source_record_id": row.source_record_id,
                    "held_out_test_used": False,
                },
                source_sample_ids=[row.sample_id],
                synthetic_status="real_reference_inference",
                scenario_group=group,
                split="dev",
                schema_version="1.0",
            )
        )

    # 2. Real independent eval records strictly from split=='calibration' (never test!)
    eval_real: list[ReasoningDatasetRecord] = []
    for row in catalog.rows:
        if row.split != "calibration" or row.errors or row.modality == "tabular":
            continue
        media_path = safe_path(settings.datasets_dir, row.relative_path or "")
        media_bytes = media_path.read_bytes()
        rec_name = Path(row.source_record_id or media_path.name).name
        if row.modality == "image":
            res = svc.analyze_media_bytes(
                image_bytes=media_bytes,
                image_filename=rec_name,
                observation_id=row.sample_id,
                reference_snapshot_override=ref_snapshot,
                use_snapshot_override=True,
            )
        else:
            res = svc.analyze_media_bytes(
                audio_bytes=media_bytes,
                audio_filename=rec_name,
                observation_id=row.sample_id,
                reference_snapshot_override=ref_snapshot,
                use_snapshot_override=True,
                exclude_reference_source=row.source_record_id,
            )
        rec_id = f"real-cal-{row.sample_id[:12]}"
        group = f"real_cal_{(row.scientific_name or row.biological_label or row.modality).lower().replace(' ', '_')}"
        eval_real.append(
            ReasoningDatasetRecord(
                record_id=rec_id,
                prompt=_build_prompt(res, row.source_record_id or rec_id),
                context=_format_context_from_discovery(res),
                completion=_build_grounded_completion(res),
                provenance={
                    "origin": "wildsense_pilot_manifest",
                    "dataset_split": "calibration",
                    "source_dataset": row.source_dataset,
                    "source_record_id": row.source_record_id,
                    "held_out_test_used": False,
                },
                source_sample_ids=[row.sample_id],
                synthetic_status="real_calibration_inference",
                scenario_group=group,
                split="eval",
                schema_version="1.0",
            )
        )

    # 3. Synthetic scenarios covering all 20 required reasoning cases (disjoint dev/eval groups)
    syn_dev, syn_eval = _build_synthetic_scenarios(svc.engine, ref_snapshot)

    report = validate_and_export(
        dev_records=[*dev_real, *syn_dev],
        eval_records=[*eval_real, *syn_eval],
        frozen_test_sample_ids=frozen_test_ids,
        output_dir=out_dir,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
