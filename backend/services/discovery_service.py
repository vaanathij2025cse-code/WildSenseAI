"""Orchestration service for the BioNovel Discovery Engine (Phase 3)."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    InvalidMediaError,
    ModelNotFoundError,
    UnsupportedDeviceError,
)
from backend.engines.anomaly_engine import AcousticAnomalyEngine
from backend.engines.dataset_engine import safe_path
from backend.engines.embedding_engine import (
    YAMNET_EMBEDDING_DIM,
    YAMNET_MODEL_NAME,
    EmbeddingEngine,
    extract_yamnet_embedding_records,
    validate_and_normalize_vector,
)
from backend.engines.fusion_engine import get_fusion_engine
from backend.engines.open_set_engine import (
    BioNovelOpenSetEngine,
    ReferenceIndexManager,
    ReferenceIndexSnapshot,
    policy_from_settings,
)
from backend.preprocessing.audio import decode_audio_bytes
from backend.preprocessing.vision import decode_image_bytes
from backend.schemas.analytics import AnomalyDetectRequest, AnomalyTrainingRequest, EmbeddingRecord
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.discovery import (
    CalibrationStatusReport,
    DiscoveryAnalysisResponse,
    DiscoveryAnalyzeRequest,
    DiscoveryEvaluateRequest,
    DiscoveryEvaluationResponse,
    DiscoveryPolicyConfig,
    DiscoveryStatusResponse,
    EvaluationMetricBlock,
    ReferenceBuildRequest,
    ReferenceBuildResponse,
)
from backend.schemas.fusion import FusionRequest, FusionResponse, ObservationContext
from backend.services.audio_service import AudioService
from backend.services.dataset_service import DatasetService
from backend.services.vision_service import VisionService
from backend.services.wildlife_service import WildlifeService

logger = logging.getLogger("wildsense.services.discovery")

_DECISION_CATEGORIES = (
    "known_species",
    "potentially_unfamiliar_biology",
    "environmental_noise",
    "ambiguous",
)


def _model_availability_snapshot(settings: Settings) -> dict[str, Any]:
    speciesnet_assets = (
        (settings.speciesnet_model_path / "info.json").is_file()
        if settings.speciesnet_model_path.is_dir()
        else False
    )
    return {
        "yolo11n": {
            "available": settings.yolo_model_path.is_file(),
            "role": "coarse_visual_detector",
        },
        "speciesnet": {
            "available": settings.speciesnet_enabled
            and speciesnet_assets
            and settings.speciesnet_python_path.is_file(),
            "role": "wildlife_taxonomy_classifier",
        },
        "yamnet": {
            "available": settings.yamnet_model_path.is_file()
            and settings.yamnet_class_map_path.is_file(),
            "embedding_dim": YAMNET_EMBEDDING_DIM,
            "role": "acoustic_context_and_embeddings",
        },
        "birdnet_v2_4": {
            "available": settings.birdnet_enabled
            and settings.birdnet_model_path.is_file()
            and settings.birdnet_labels_path.is_file(),
            "role": "avian_acoustic_species_classifier",
        },
        "visual_embeddings": {
            "available": False,
            "status": "unavailable_no_extractor",
            "scheduled_phase": "self_supervised_visual_learning",
        },
    }


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Compute a 95% Wilson score confidence interval for small-sample proportions."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


class DiscoveryService:
    """Coordinates BioNovel reference building, inference, open-set decisions, and evaluation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        vision_service: VisionService | None = None,
        wildlife_service: WildlifeService | None = None,
        audio_service: AudioService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vision_service = vision_service or VisionService(settings=self.settings)
        self.wildlife_service = wildlife_service or WildlifeService(settings=self.settings)
        self.audio_service = audio_service or AudioService(settings=self.settings)
        self.dataset_service = DatasetService(self.settings)
        self.ref_manager = ReferenceIndexManager(self.settings.sqlite_db_path)
        self.embedding_engine = EmbeddingEngine(self.settings.sqlite_db_path)
        self.anomaly_engine = AcousticAnomalyEngine(
            models_dir=self.settings.analytics_models_dir,
            embedding_engine=self.embedding_engine,
            min_required_samples=self.settings.analytics_min_anomaly_samples,
            default_contamination=self.settings.analytics_anomaly_contamination,
            default_random_state=self.settings.analytics_anomaly_random_state,
        )
        self.policy = policy_from_settings(self.settings)
        self.engine = BioNovelOpenSetEngine(policy=self.policy)

    def _calibration_count(self) -> int:
        catalog = self.dataset_service.load()
        return sum(1 for r in catalog.rows if r.split == "calibration" and not r.errors)

    def get_status(self) -> DiscoveryStatusResponse:
        """Report BioNovel readiness, persisted reference metadata, and policy configuration."""
        snapshot = self.ref_manager.load_snapshot(include_vectors=False)
        if snapshot is None:
            ref_status = "missing_reference"
        elif snapshot.metadata.total_entries == 0:
            ref_status = "empty_reference"
        else:
            ref_status = "ready"

        return DiscoveryStatusResponse(
            reference_status=ref_status,
            reference_metadata=snapshot.metadata if snapshot else None,
            calibration_status=CalibrationStatusReport(
                status=self.policy.calibration_status,
                policy_version=self.policy.policy_version,
                calibration_sample_count=self._calibration_count(),
                scientific_performance_established=False,
                thresholds=self.policy,
            ),
            available_models=_model_availability_snapshot(self.settings),
        )

    def build_reference(self, request: ReferenceBuildRequest | None = None) -> ReferenceBuildResponse:
        """Build and persist the BioNovel reference index strictly from split=='reference'."""
        req = request or ReferenceBuildRequest()
        catalog = self.dataset_service.load()
        if not catalog.rows or not catalog.plan:
            return ReferenceBuildResponse(
                status="dataset_not_ready",
                metadata=None,
                entries=[],
                warnings=[
                    "Dataset catalog is empty or splits have not been prepared. "
                    "Import a manifest and prepare splits before building the reference index."
                ],
            )

        if not req.rebuild:
            existing = self.ref_manager.load_snapshot(
                include_vectors=req.include_vectors_in_response
            )
            if existing is not None:
                return ReferenceBuildResponse(
                    status="built",
                    metadata=existing.metadata,
                    entries=existing.entries,
                    warnings=["Loaded existing persisted reference index (rebuild=false)."],
                )

        snapshot, warnings = self.ref_manager.build_from_samples(
            catalog.rows,
            settings=self.settings,
            dataset_revision=catalog.revision,
            manifest_path=catalog.path,
            held_out_species=catalog.plan.held_out_species if catalog.plan else [],
            include_vectors_in_response=req.include_vectors_in_response,
        )

        if snapshot is None:
            return ReferenceBuildResponse(
                status="empty_reference_split",
                metadata=None,
                entries=[],
                warnings=[*warnings, "No eligible reference records remained after filtering."],
            )

        anom_status: str | None = None
        if req.anomaly_baseline_name and snapshot.acoustic_vectors:
            anom_res = self.anomaly_engine.train_baseline(
                AnomalyTrainingRequest(
                    baseline_name=req.anomaly_baseline_name,
                    embeddings=snapshot.acoustic_vectors,
                    is_demonstration=len(snapshot.acoustic_vectors) < 30,
                    notes="Auto-fitted strictly on BioNovel reference split acoustic embeddings.",
                )
            )
            anom_status = anom_res.status
            warnings.extend(anom_res.warnings)

        return ReferenceBuildResponse(
            status="built",
            metadata=snapshot.metadata,
            entries=snapshot.entries,
            anomaly_baseline_status=anom_status,
            warnings=warnings,
        )

    def analyze_payload(self, request: DiscoveryAnalyzeRequest) -> DiscoveryAnalysisResponse:
        """Analyze either a dataset_sample_id (by running real inference) or precomputed detections."""
        if request.dataset_sample_id:
            catalog = self.dataset_service.load()
            sample = next(
                (r for r in catalog.rows if r.sample_id == request.dataset_sample_id),
                None,
            )
            if sample is None:
                raise InvalidMediaError(
                    f"Dataset sample_id '{request.dataset_sample_id}' not found in active catalog."
                )
            if sample.errors:
                raise InvalidMediaError(
                    f"Dataset sample '{request.dataset_sample_id}' has validation errors: {', '.join(sample.errors)}."
                )
            if sample.modality == "tabular":
                raise InvalidMediaError(
                    "Tabular ecological samples do not carry media waveforms/images for media inference."
                )
            media_path = safe_path(self.settings.datasets_dir, sample.relative_path or "")
            media_bytes = media_path.read_bytes()
            ctx = request.context or ObservationContext(
                latitude=sample.latitude,
                longitude=sample.longitude,
            )
            if sample.modality == "image":
                return self.analyze_media_bytes(
                    image_bytes=media_bytes,
                    image_filename=sample.source_record_id or media_path.name,
                    context=ctx,
                    policy_override=request.policy_override,
                    observation_id=request.observation_id,
                    exclude_reference_source=request.exclude_reference_source,
                )
            return self.analyze_media_bytes(
                audio_bytes=media_bytes,
                audio_filename=sample.source_record_id or media_path.name,
                context=ctx,
                policy_override=request.policy_override,
                observation_id=request.observation_id,
                exclude_reference_source=request.exclude_reference_source,
            )

        snapshot = self.ref_manager.load_snapshot(include_vectors=False)
        eco_ctx: dict[str, Any] = {}
        if request.context:
            eco_ctx.update(
                {
                    "sensor_id": request.context.sensor_id,
                    "sensor_zone": request.context.sensor_zone,
                    "latitude": request.context.latitude,
                    "longitude": request.context.longitude,
                }
            )
        if request.habitat:
            eco_ctx["habitat"] = request.habitat
        if request.season:
            eco_ctx["season"] = request.season

        return self.engine.evaluate_observation(
            observation_id=request.observation_id,
            source=request.source or "precomputed_payload",
            vision_detections=request.vision_detections,
            wildlife_detections=request.wildlife_detections,
            audio_predictions=request.audio_predictions,
            birdnet_predictions=request.birdnet_predictions,
            audio_summary_features=request.audio_summary_features,
            audio_embedding=request.audio_embedding,
            fusion_response=request.fusion_response,
            image_quality=request.image_quality,
            ecological_context=eco_ctx,
            reference_snapshot=snapshot,
            anomaly_result=request.anomaly_result,
            policy_override=request.policy_override,
            calibration_sample_count=self._calibration_count(),
            model_versions={"input_mode": "precomputed"},
            exclude_reference_source=request.exclude_reference_source,
        )

    def analyze_media_bytes(
        self,
        *,
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
        audio_bytes: bytes | None = None,
        audio_filename: str | None = None,
        context: ObservationContext | None = None,
        policy_override: DiscoveryPolicyConfig | None = None,
        observation_id: str | None = None,
        reference_snapshot_override: ReferenceIndexSnapshot | None = None,
        use_snapshot_override: bool = False,
        exclude_reference_source: str | None = None,
    ) -> DiscoveryAnalysisResponse:
        """Validate media, run available local models, fuse evidence, and run BioNovel open-set logic."""
        if image_bytes is None and audio_bytes is None:
            raise InvalidMediaError("At least one image or audio upload must be provided.")

        if context is not None and (context.latitude is None) != (context.longitude is None):
            raise InvalidMediaError("Both latitude and longitude must be provided together.")

        vision_events: list[DetectionEvent] = []
        wildlife_dets = []
        audio_events: list[DetectionEvent] = []
        birdnet_preds = []
        audio_features = None
        audio_embedding: EmbeddingRecord | None = None
        anomaly_result = None
        image_quality: dict[str, Any] | None = None
        warnings: list[str] = []
        model_versions: dict[str, Any] = {}
        modalities_present: list[str] = []

        # 1. Validate & run visual models
        if image_bytes is not None:
            modalities_present.append("image")
            img_name = Path(image_filename or "upload.jpg").name
            bgr = decode_image_bytes(image_bytes, filename=img_name)
            h, w = bgr.shape[:2]
            image_quality = {"valid": True, "width": int(w), "height": int(h), "warnings": []}

            if self.settings.speciesnet_enabled:
                try:
                    w_res = self.wildlife_service.analyze_image_bytes(
                        image_bytes,
                        filename=img_name,
                        latitude=context.latitude if context else None,
                        longitude=context.longitude if context else None,
                        save_annotated=False,
                    )
                    wildlife_dets.extend(w_res.wildlife_detections)
                    vision_events.extend(w_res.detections)
                    model_versions["speciesnet"] = w_res.model_provenance.get("model_version") or "v4.0.3a"
                    model_versions["megadetector"] = "v5a"
                except (ModelNotFoundError, UnsupportedDeviceError, InferenceError) as exc:
                    model_versions["speciesnet"] = f"unavailable:{type(exc).__name__}"
                    warnings.append(f"SpeciesNet unavailable during discovery analysis: {exc}")

            # Run YOLO11n if SpeciesNet produced nothing or is unavailable
            if not wildlife_dets:
                try:
                    y_res = self.vision_service.analyze_image_bytes(
                        image_bytes,
                        filename=img_name,
                        save_annotated=False,
                    )
                    vision_events.extend(y_res.detections)
                    model_versions["yolo11n"] = y_res.model_name
                except (ModelNotFoundError, UnsupportedDeviceError, InferenceError) as exc:
                    model_versions["yolo11n"] = f"unavailable:{type(exc).__name__}"
                    warnings.append(f"YOLO11n unavailable during discovery analysis: {exc}")

        # 2. Validate & run acoustic models
        if audio_bytes is not None:
            modalities_present.append("audio")
            aud_name = Path(audio_filename or "upload.wav").name
            # Validate audio decoding immediately so corrupt uploads fail with 400 InvalidMediaError.
            decode_audio_bytes(
                audio_bytes,
                filename=aud_name,
                target_sample_rate=self.settings.audio_target_sample_rate,
                normalize=False,
            )

            yamnet_ready = (
                self.settings.yamnet_model_path.is_file()
                and self.settings.yamnet_class_map_path.is_file()
            )
            birdnet_ready = (
                self.settings.birdnet_enabled
                and self.settings.birdnet_model_path.is_file()
                and self.settings.birdnet_labels_path.is_file()
            )
            chosen_mode = (
                "combined"
                if (yamnet_ready and birdnet_ready)
                else ("yamnet" if yamnet_ready else ("birdnet" if birdnet_ready else "signal_baseline"))
            )
            if chosen_mode == "signal_baseline":
                warnings.append(
                    "YAMNet and BirdNET model assets are unavailable; running signal_baseline only."
                )
            elif not yamnet_ready:
                warnings.append("YAMNet weights unavailable; 1024-D acoustic embeddings unavailable.")
            elif not birdnet_ready:
                warnings.append("BirdNET V2.4 weights unavailable; avian species classification unavailable.")

            try:
                aud_res = self.audio_service.analyze_audio_bytes(
                    audio_bytes,
                    filename=aud_name,
                    analysis_mode=chosen_mode,
                    include_embeddings=True,
                    latitude=context.latitude if context else None,
                    longitude=context.longitude if context else None,
                )
                audio_features = aud_res.summary_features
                audio_events.extend(aud_res.predictions)
                warnings.extend(aud_res.warnings)
                model_versions["audio_mode"] = chosen_mode
                if yamnet_ready:
                    model_versions["yamnet"] = "1.0"
                if birdnet_ready:
                    model_versions["birdnet"] = "V2.4"

                mean_vec = aud_res.recording_summary.mean_embedding
                if mean_vec and len(mean_vec) == YAMNET_EMBEDDING_DIM:
                    try:
                        unit, _ = validate_and_normalize_vector(
                            mean_vec,
                            expected_dim=YAMNET_EMBEDDING_DIM,
                            model_name=YAMNET_MODEL_NAME,
                        )
                        audio_embedding = EmbeddingRecord(
                            source=aud_name,
                            level="recording",
                            model_name=YAMNET_MODEL_NAME,
                            model_version="1.0",
                            embedding_dim=YAMNET_EMBEDDING_DIM,
                            normalized=True,
                            vector=[round(float(x), 7) for x in unit.tolist()],
                            labels=[s.label for s in aud_res.recording_summary.top_sounds[:5]],
                        )
                    except InvalidMediaError as exc:
                        warnings.append(f"Audio embedding validation failed: {exc}")
            except (ModelNotFoundError, InferenceError) as exc:
                model_versions["audio"] = f"unavailable:{type(exc).__name__}"
                warnings.append(f"Audio analysis fallback triggered due to missing/failing model: {exc}")

        if audio_features is None and not any(
            name in model_versions and not str(model_versions[name]).startswith("unavailable:")
            for name in ("speciesnet", "yolo11n")
        ):
            raise ModelNotFoundError("No local model or signal pipeline ran. Restore the required assets.")

        # 3. Optional Isolation Forest anomaly scoring if a compatible baseline exists
        if audio_embedding is not None:
            baselines = self.anomaly_engine.list_baselines()
            preferred = "bionovel_reference" if "bionovel_reference" in baselines else (baselines[0] if baselines else None)
            if preferred:
                try:
                    anomaly_result = self.anomaly_engine.detect(
                        AnomalyDetectRequest(baseline_name=preferred, embeddings=[audio_embedding])
                    )
                except InvalidMediaError as exc:
                    warnings.append(f"Anomaly baseline '{preferred}' skipped: {exc}")

        # 4. Multimodal Fusion when events exist
        fusion_res: FusionResponse | None = None
        all_events = [*vision_events, *audio_events]
        if all_events or audio_features is not None:
            sig_summary = (
                {
                    "analysis_mode": model_versions.get("audio_mode", "unknown"),
                    "duration_sec": audio_features.duration_sec,
                    "rms_mean": audio_features.rms_mean,
                    "rms_max": audio_features.rms_max,
                    "spectral_centroid_mean_hz": audio_features.spectral_centroid_mean_hz,
                    "is_silent": audio_features.is_silent,
                }
                if audio_features
                else None
            )
            fusion_res = get_fusion_engine(self.settings).fuse(
                FusionRequest(
                    events=all_events,
                    context=context,
                    audio_signal_summary=sig_summary,
                )
            )

        snapshot = (
            reference_snapshot_override
            if use_snapshot_override
            else self.ref_manager.load_snapshot(include_vectors=False)
        )
        eco_ctx = (
            {
                "sensor_id": context.sensor_id,
                "sensor_zone": context.sensor_zone,
                "latitude": context.latitude,
                "longitude": context.longitude,
            }
            if context
            else {}
        )
        src_name = Path(image_filename or audio_filename or "upload").name

        return self.engine.evaluate_observation(
            observation_id=observation_id,
            source=src_name,
            modalities_present=modalities_present,
            vision_detections=vision_events,
            wildlife_detections=wildlife_dets,
            audio_predictions=audio_events,
            birdnet_predictions=birdnet_preds,
            audio_summary_features=audio_features,
            audio_embedding=audio_embedding,
            fusion_response=fusion_res,
            image_quality=image_quality,
            ecological_context=eco_ctx,
            reference_snapshot=snapshot,
            anomaly_result=anomaly_result,
            policy_override=policy_override,
            calibration_sample_count=self._calibration_count(),
            model_versions=model_versions,
            extra_warnings=warnings,
            exclude_reference_source=exclude_reference_source,
        )

    def evaluate(self, request: DiscoveryEvaluateRequest | None = None) -> DiscoveryEvaluationResponse:
        """Run scientific open-set evaluation on calibration or test split without tuning on test."""
        req = request or DiscoveryEvaluateRequest()
        catalog = self.dataset_service.load()
        if not catalog.rows or not catalog.plan:
            raise InvalidMediaError(
                "Dataset catalog or split plan is missing; import manifest and prepare splits first."
            )

        # Ensure reference index is built strictly from reference split only.
        snapshot = self.ref_manager.load_snapshot(include_vectors=False)
        if snapshot is None:
            build_res = self.build_reference(ReferenceBuildRequest(rebuild=True))
            if build_res.status != "built":
                raise InvalidMediaError("Failed to build BioNovel reference index for evaluation.")
            snapshot = self.ref_manager.load_snapshot(include_vectors=False)

        target_rows = [r for r in catalog.rows if r.split == req.split and not r.errors]
        policy = req.policy_override or self.policy

        outcomes: list[dict[str, Any]] = []
        evaluable_truth_pairs: list[tuple[str, str, dict[str, Any]]] = []
        unlabelled_bio_outcomes: list[dict[str, Any]] = []

        for row in target_rows:
            if row.modality == "tabular":
                continue
            media_path = safe_path(self.settings.datasets_dir, row.relative_path or "")
            media_bytes = media_path.read_bytes()
            rec_name = Path(row.source_record_id or media_path.name).name

            if row.modality == "image":
                res = self.analyze_media_bytes(
                    image_bytes=media_bytes,
                    image_filename=rec_name,
                    policy_override=policy,
                    observation_id=row.sample_id,
                    reference_snapshot_override=snapshot,
                    use_snapshot_override=True,
                    exclude_reference_source=row.source_record_id,
                )
            else:
                res = self.analyze_media_bytes(
                    audio_bytes=media_bytes,
                    audio_filename=rec_name,
                    policy_override=policy,
                    observation_id=row.sample_id,
                    reference_snapshot_override=snapshot,
                    use_snapshot_override=True,
                    exclude_reference_source=row.source_record_id,
                )

            expected: str | None = None
            eval_note: str | None = None
            if row.evaluation_group == "held_out":
                expected = "potentially_unfamiliar_biology"
                eval_note = f"Held-out taxon '{row.scientific_name}' (visual reference-level novelty)."
            elif row.biological_label == "noise":
                expected = "environmental_noise"
            elif row.biological_label == "ambiguous":
                expected = "ambiguous"
            elif row.evaluation_group == "known" and row.taxon_rank in {"species", "subspecies"}:
                expected = "known_species"
            elif row.biological_label == "biological":
                eval_note = (
                    "Biological recording without species_name in manifest; excluded from 4-class "
                    "species/unknown accuracy ground truth to avoid inventing an acoustic holdout."
                )

            top_cand = res.candidate_species[0].scientific_name if res.candidate_species else None
            row_record = {
                "sample_id": row.sample_id,
                "source_record_id": row.source_record_id,
                "modality": row.modality,
                "evaluation_group": row.evaluation_group,
                "manifest_scientific_name": row.scientific_name,
                "manifest_biological_label": row.biological_label,
                "expected_category": expected,
                "predicted_category": res.decision_category,
                "top_candidate_species": top_cand,
                "supported_taxonomic_rank": res.supported_taxonomic_rank,
                "novelty_basis": res.novelty_indicators.novelty_basis,
                "max_cosine_similarity": res.reference_similarity.max_cosine_similarity,
                "reference_novelty_score": res.novelty_indicators.reference_novelty_score,
                "note": eval_note,
                "decision_reasons": res.decision_reasons,
            }
            outcomes.append(row_record)
            if expected is not None:
                evaluable_truth_pairs.append((expected, res.decision_category, row_record))
            else:
                unlabelled_bio_outcomes.append(row_record)

        # Compute confusion matrix & metrics strictly over records with unambiguous 4-class truth
        confusion: dict[str, dict[str, int]] = {
            exp: {pred: 0 for pred in _DECISION_CATEGORIES} for exp in _DECISION_CATEGORIES
        }
        for exp, pred, _ in evaluable_truth_pairs:
            confusion[exp][pred] += 1

        per_class: dict[str, dict[str, Any]] = {}
        f1_values: list[float] = []
        for cls in _DECISION_CATEGORIES:
            tp = confusion[cls][cls]
            fp = sum(confusion[other][cls] for other in _DECISION_CATEGORIES if other != cls)
            fn = sum(confusion[cls][other] for other in _DECISION_CATEGORIES if other != cls)
            support = tp + fn
            prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
            rec = round(tp / support, 4) if support > 0 else None
            f1 = (
                round(2 * prec * rec / (prec + rec), 4)
                if (prec is not None and rec is not None and (prec + rec) > 0)
                else (0.0 if support > 0 else None)
            )
            if support > 0 and f1 is not None:
                f1_values.append(f1)
            per_class[cls] = {
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "recall_ci_95": _wilson_ci(tp, support) if support > 0 else None,
                "f1": f1,
            }

        macro_f1 = round(sum(f1_values) / len(f1_values), 4) if f1_values else None

        # Experiment breakdowns
        experiments: dict[str, EvaluationMetricBlock] = {}

        # 1. Known-species recognition
        known_rows = [r for exp, _, r in evaluable_truth_pairs if exp == "known_species"]
        known_correct = sum(1 for r in known_rows if r["predicted_category"] == "known_species")
        experiments["known_species_recognition"] = EvaluationMetricBlock(
            status="evaluated" if known_rows else "not_evaluated",
            denominator=len(known_rows),
            reason=None if known_rows else "No known_species ground-truth samples in split.",
            metrics={
                "correct": known_correct,
                "accuracy": round(known_correct / len(known_rows), 4) if known_rows else None,
                "ci_95": _wilson_ci(known_correct, len(known_rows)),
            },
        )

        # 2. Environmental noise rejection
        noise_rows = [r for exp, _, r in evaluable_truth_pairs if exp == "environmental_noise"]
        noise_correct = sum(1 for r in noise_rows if r["predicted_category"] == "environmental_noise")
        experiments["environmental_noise_rejection"] = EvaluationMetricBlock(
            status="evaluated" if noise_rows else "not_evaluated",
            denominator=len(noise_rows),
            reason=None if noise_rows else "No noise samples in split.",
            metrics={
                "correct": noise_correct,
                "accuracy": round(noise_correct / len(noise_rows), 4) if noise_rows else None,
                "ci_95": _wilson_ci(noise_correct, len(noise_rows)),
            },
        )

        # 3. Four-category decision outcomes
        total_eval = len(evaluable_truth_pairs)
        total_correct = sum(1 for exp, pred, _ in evaluable_truth_pairs if exp == pred)
        experiments["four_category_outcomes"] = EvaluationMetricBlock(
            status="evaluated" if total_eval else "not_evaluated",
            denominator=total_eval,
            reason=(
                "Evaluated on records with 4-class ground truth; unlabelled ESC-50 biological clips "
                f"({len(unlabelled_bio_outcomes)}) are reported separately."
                if total_eval
                else "Insufficient labelled records."
            ),
            metrics={
                "correct": total_correct,
                "accuracy": round(total_correct / total_eval, 4) if total_eval else None,
                "macro_f1": macro_f1,
                "unlabelled_biological_records": len(unlabelled_bio_outcomes),
            },
        )

        # 4. Visual reference-level unfamiliarity (held-out Equus quagga)
        held_rows = [r for r in outcomes if r["evaluation_group"] == "held_out"]
        held_flagged = sum(
            1 for r in held_rows if r["predicted_category"] == "potentially_unfamiliar_biology"
        )
        experiments["visual_reference_level_unfamiliarity"] = EvaluationMetricBlock(
            status="evaluated" if held_rows else "not_evaluated",
            denominator=len(held_rows),
            reason=(
                "Evaluates reference-level exclusion of Equus quagga relative to the reference index "
                "(pretrained SpeciesNet recognizes Equus quagga globally; this does not test global species discovery)."
                if held_rows
                else "No held-out visual species group in this split."
            ),
            metrics={
                "flagged_as_potentially_unfamiliar": held_flagged,
                "reference_novelty_recall": round(held_flagged / len(held_rows), 4) if held_rows else None,
                "ci_95": _wilson_ci(held_flagged, len(held_rows)),
                "visual_embedding_similarity_status": "unavailable_no_extractor",
            },
        )

        # 5. Acoustic unknown-species evaluation — explicitly NOT evaluated!
        experiments["acoustic_unknown_species"] = EvaluationMetricBlock(
            status="not_evaluated",
            denominator=0,
            reason="No defensible held-out acoustic species group exists in the current pilot dataset.",
            metrics={},
        )

        # Unknown-detection & false-known acceptance rate
        unk_tp = sum(
            1 for exp, pred, _ in evaluable_truth_pairs
            if exp == "potentially_unfamiliar_biology" and pred == "potentially_unfamiliar_biology"
        )
        unk_fp = sum(
            1 for exp, pred, _ in evaluable_truth_pairs
            if exp != "potentially_unfamiliar_biology" and pred == "potentially_unfamiliar_biology"
        )
        unk_fn = sum(
            1 for exp, pred, _ in evaluable_truth_pairs
            if exp == "potentially_unfamiliar_biology" and pred != "potentially_unfamiliar_biology"
        )
        unk_prec = round(unk_tp / (unk_tp + unk_fp), 4) if (unk_tp + unk_fp) > 0 else None
        unk_rec = round(unk_tp / (unk_tp + unk_fn), 4) if (unk_tp + unk_fn) > 0 else None
        unk_f1 = (
            round(2 * unk_prec * unk_rec / (unk_prec + unk_rec), 4)
            if (unk_prec is not None and unk_rec is not None and (unk_prec + unk_rec) > 0)
            else None
        )
        non_known_rows = [
            (exp, pred) for exp, pred, _ in evaluable_truth_pairs if exp != "known_species"
        ]
        false_known = sum(1 for _, pred in non_known_rows if pred == "known_species")
        fkar = round(false_known / len(non_known_rows), 4) if non_known_rows else None

        # 6-8. Controlled software robustness & ablation checks (explicitly separated from real inference)
        if req.run_robustness_checks:
            experiments.update(self._run_controlled_robustness_checks(target_rows, snapshot, policy))

        if req.save_report and not evaluable_truth_pairs:
            raise InvalidMediaError("No labelled media for this split. Saved results are unchanged.")
        report_rel = "evaluation/results/open_set_evaluation.json"
        response = DiscoveryEvaluationResponse(
            split=req.split,
            dataset_revision=catalog.revision,
            reference_version=snapshot.metadata.index_id if snapshot else None,
            calibration_status=CalibrationStatusReport(
                status=policy.calibration_status,
                policy_version=policy.policy_version,
                calibration_sample_count=self._calibration_count(),
                scientific_performance_established=False,
                thresholds=policy,
            ),
            total_records_evaluated=len(outcomes),
            experiments=experiments,
            confusion_matrix=confusion,
            per_class_metrics=per_class,
            macro_f1=macro_f1,
            unknown_detection={
                "scope": "reference_level_visual_holdout_only",
                "denominator": unk_tp + unk_fn,
                "precision": unk_prec,
                "recall": unk_rec,
                "f1": unk_f1,
            },
            false_known_acceptance_rate={
                "denominator": len(non_known_rows),
                "false_known_count": false_known,
                "rate": fkar,
                "ci_95": _wilson_ci(false_known, len(non_known_rows)),
            },
            per_sample_outcomes=outcomes,
            scientific_limitations=[
                f"Small sample size: only {len(outcomes)} media records in '{req.split}' split.",
                "No defensible held-out acoustic species group exists; acoustic unknown-species generalization is not evaluated.",
                "Visual embedding similarity is unavailable in Phase 3; visual novelty relies on taxonomic exclusion from the reference index.",
                "Calibration status is uncalibrated; thresholds follow a provisional policy.",
                "Reference-level novelty on held-out Equus quagga does not establish global unknown-species discovery.",
            ],
            report_path=report_rel if req.save_report else None,
        )

        if req.save_report:
            out_path = self.settings.project_root / report_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(response.model_dump(mode="json"), indent=2) + "\n",
                encoding="utf-8",
            )

        return response

    def _run_controlled_robustness_checks(
        self,
        target_rows: list[Any],
        snapshot: ReferenceIndexSnapshot | None,
        policy: DiscoveryPolicyConfig,
    ) -> dict[str, EvaluationMetricBlock]:
        """Run missing-reference, single-modality, conflicting-model, and low-confidence checks."""
        blocks: dict[str, EvaluationMetricBlock] = {}

        # Single-modality robustness on real split subsets
        img_count = sum(1 for r in target_rows if r.modality == "image")
        aud_count = sum(1 for r in target_rows if r.modality == "audio")
        blocks["single_modality_robustness"] = EvaluationMetricBlock(
            status="evaluated" if (img_count or aud_count) else "not_evaluated",
            denominator=img_count + aud_count,
            reason="All current pilot test/calibration media rows are single-modality (no paired audio+image session).",
            metrics={"image_only_records": img_count, "audio_only_records": aud_count},
        )

        # Missing-reference check (software check with empty/None reference)
        sample_bio_event = DetectionEvent(
            modality=Modality.AUDIO,
            label="Bird",
            species=None,
            confidence=0.88,
            source="software_check_missing_ref.wav",
            model_name="yamnet-tflite",
        )
        missing_ref_res = self.engine.evaluate_observation(
            source="software_check_missing_ref.wav",
            modalities_present=["audio"],
            audio_predictions=[sample_bio_event],
            reference_snapshot=None,
            policy_override=policy,
            model_versions={"check_type": "controlled_software_check"},
        )
        blocks["missing_reference_behavior"] = EvaluationMetricBlock(
            status="evaluated",
            denominator=1,
            reason="Controlled software check: biological signal without species ID and no reference index must abstain as ambiguous.",
            metrics={
                "check_type": "controlled_software_check",
                "decision_category": missing_ref_res.decision_category,
                "reference_status": missing_ref_res.reference_similarity.status,
                "passed": missing_ref_res.decision_category == "ambiguous",
            },
        )

        # Conflicting-model check (synthetic deterministic software unit check)
        conflict_events = [
            DetectionEvent(
                modality=Modality.IMAGE,
                label="giraffe",
                species="Giraffa camelopardalis",
                confidence=0.91,
                source="synthetic_conflict.jpg",
                model_name="speciesnet-v4.0.3a",
                metadata={"taxon_rank": "species"},
            ),
            DetectionEvent(
                modality=Modality.AUDIO,
                label="Indian Peafowl",
                species="Pavo cristatus",
                confidence=0.89,
                source="synthetic_conflict.wav",
                model_name="birdnet-v2.4",
                metadata={"taxon_rank": "species"},
            ),
        ]
        conflict_res = self.engine.evaluate_observation(
            source="synthetic_conflict",
            modalities_present=["image", "audio"],
            vision_detections=[conflict_events[0]],
            audio_predictions=[conflict_events[1]],
            reference_snapshot=snapshot,
            policy_override=policy,
            model_versions={"check_type": "synthetic_deterministic_software_check"},
        )
        blocks["conflicting_model_behavior"] = EvaluationMetricBlock(
            status="evaluated",
            denominator=1,
            reason="Synthetic software check (not real inference): high-confidence conflicting species must abstain as ambiguous.",
            metrics={
                "check_type": "synthetic_deterministic_software_check",
                "decision_category": conflict_res.decision_category,
                "contradicting_evidence_count": len(conflict_res.contradicting_evidence),
                "passed": conflict_res.decision_category == "ambiguous",
            },
        )

        # Low-confidence ambiguous check (synthetic deterministic software check)
        low_conf_event = DetectionEvent(
            modality=Modality.IMAGE,
            label="impala",
            species="Aepyceros melampus",
            confidence=0.22,
            source="synthetic_low_conf.jpg",
            model_name="speciesnet-v4.0.3a",
            metadata={"taxon_rank": "species"},
        )
        low_conf_res = self.engine.evaluate_observation(
            source="synthetic_low_conf.jpg",
            modalities_present=["image"],
            vision_detections=[low_conf_event],
            reference_snapshot=snapshot,
            policy_override=policy,
            model_versions={"check_type": "synthetic_deterministic_software_check"},
        )
        blocks["low_confidence_ambiguity"] = EvaluationMetricBlock(
            status="evaluated",
            denominator=1,
            reason="Synthetic software check (not real inference): low-confidence prediction must abstain as ambiguous.",
            metrics={
                "check_type": "synthetic_deterministic_software_check",
                "decision_category": low_conf_res.decision_category,
                "passed": low_conf_res.decision_category == "ambiguous",
            },
        )

        return blocks
