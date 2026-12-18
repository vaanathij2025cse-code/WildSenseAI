"""Service layer for BirdNET V2.4 offline avian acoustic species identification."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InvalidMediaError, ModelNotFoundError
from backend.engines.birdnet_adapter import (
    BIRDNET_CODE_LICENSE,
    BIRDNET_MODEL_VERSION,
    BIRDNET_SAMPLE_RATE,
    BIRDNET_WEIGHTS_LICENSE,
    BIRDNET_WINDOW_SEC,
    BirdNetClassifier,
    get_birdnet_classifier,
)
from backend.preprocessing.audio import decode_native_mono_audio, get_supported_audio_extensions
from backend.schemas.audio import (
    BirdNetAnalysisResponse,
    BirdNetModelStatus,
    BirdNetPredictionItem,
)
from backend.schemas.detection import DetectionEvent, Modality

logger = logging.getLogger("wildsense.services.birdnet")

_COUNT_WARNING = (
    "Repeated BirdNET detections across time windows indicate recurring vocal activity, "
    "not the number of individual birds present."
)


class BirdNetService:
    """Coordinates BirdNET V2.4 audio decoding, 48 kHz inference, and event formatting."""

    def __init__(
        self,
        settings: Settings | None = None,
        classifier: BirdNetClassifier | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.classifier = classifier or get_birdnet_classifier(self.settings)

    def _display_path(self, path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            return str(path.resolve().relative_to(self.settings.project_root.resolve())).replace(
                "\\", "/"
            )
        except Exception:
            return str(path)

    def get_status(self) -> BirdNetModelStatus:
        """Inspect local BirdNET V2.4 model assets, metadata model, and runtime readiness."""
        supported_formats = get_supported_audio_extensions()
        available = self.settings.birdnet_enabled and self.classifier.assets_exist()
        if not self.settings.birdnet_enabled:
            status_str = "disabled"
            detail = "BirdNET V2.4 is disabled by configuration (BIRDNET_ENABLED=false)."
        elif not self.classifier.assets_exist():
            status_str = "missing_model"
            detail = (
                f"BirdNET V2.4 assets missing at '{self._display_path(self.classifier.model_path)}' "
                f"or '{self._display_path(self.classifier.labels_path)}'."
            )
        else:
            status_str = "ready"
            detail = "BirdNET V2.4 offline TFLite acoustic species classifier is ready."

        return BirdNetModelStatus(
            engine_name=self.classifier.adapter_name,
            model_version=BIRDNET_MODEL_VERSION,
            enabled=self.settings.birdnet_enabled,
            available=available,
            species_identification_supported=True,
            model_path=self._display_path(self.classifier.model_path) or str(self.classifier.model_path),
            labels_path=self._display_path(self.classifier.labels_path) or str(self.classifier.labels_path),
            meta_model_path=self._display_path(self.classifier.meta_model_path),
            meta_model_available=self.classifier.meta_model_exists(),
            runtime=self.classifier.runtime_name,
            class_count=self.classifier.class_count,
            sample_rate_hz=BIRDNET_SAMPLE_RATE,
            window_sec=BIRDNET_WINDOW_SEC,
            overlap_sec=self.settings.birdnet_overlap_sec,
            supported_formats=supported_formats,
            weights_license=BIRDNET_WEIGHTS_LICENSE,
            code_license=BIRDNET_CODE_LICENSE,
            offline_only=True,
            status=status_str,
            detail=detail,
        )

    def analyze_audio_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        overlap_sec: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        recording_date: date | None = None,
        apply_geo_filter: bool = True,
        include_non_species: bool = False,
    ) -> BirdNetAnalysisResponse:
        """Decode original audio bytes and run BirdNET V2.4 at native/48 kHz sample rate."""
        if not self.settings.birdnet_enabled:
            raise ModelNotFoundError("BirdNET V2.4 is disabled in configuration.")

        self.classifier.load()
        mono_wav, original_sr, audio_metadata = decode_native_mono_audio(data, filename=filename)

        conf_thresh = (
            self.settings.birdnet_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        resolved_top_k = self.settings.birdnet_top_k if top_k is None else top_k
        resolved_overlap = self.settings.birdnet_overlap_sec if overlap_sec is None else overlap_sec
        source_name = source or Path(filename).name

        output = self.classifier.infer_waveform(
            mono_wav,
            sample_rate=original_sr,
            confidence_threshold=conf_thresh,
            top_k=resolved_top_k,
            overlap_sec=resolved_overlap,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            apply_geo_filter=apply_geo_filter,
            include_non_species=include_non_species,
        )

        # Reflect actual BirdNET target sample rate in returned metadata while keeping original_sr intact.
        resolved_metadata = audio_metadata.model_copy(
            update={"target_sample_rate_hz": BIRDNET_SAMPLE_RATE}
        )

        pred_items: list[BirdNetPredictionItem] = []
        detection_events: list[DetectionEvent] = []

        for pred in output.predictions:
            meta = dict(pred.metadata)
            start_sec = float(meta.get("start_sec", 0.0))
            end_sec = float(meta.get("end_sec", 0.0))
            window_idx = int(meta.get("window_index", 0))
            common_name = str(meta.get("common_name", pred.label))
            scientific_name = meta.get("scientific_name")
            is_species = bool(meta.get("is_species", True))
            geo_score = meta.get("geo_occurrence_score")
            raw_label = str(meta.get("raw_birdnet_label", pred.label))

            pred_items.append(
                BirdNetPredictionItem(
                    common_name=common_name,
                    scientific_name=scientific_name,
                    confidence=pred.confidence,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    window_index=window_idx,
                    is_species=is_species,
                    geo_occurrence_score=float(geo_score) if geo_score is not None else None,
                    raw_label=raw_label,
                )
            )
            detection_events.append(
                DetectionEvent(
                    modality=Modality.AUDIO,
                    label=common_name,
                    species=scientific_name,
                    confidence=pred.confidence,
                    source=source_name,
                    count=1,
                    model_name=self.classifier.adapter_name,
                    metadata=meta,
                )
            )

        warnings = list(output.warnings)
        if detection_events:
            warnings.append(_COUNT_WARNING)

        return BirdNetAnalysisResponse(
            source=source_name,
            model_name=self.classifier.adapter_name,
            model_version=BIRDNET_MODEL_VERSION,
            audio_metadata=resolved_metadata,
            confidence_threshold=conf_thresh,
            top_k=resolved_top_k,
            overlap_sec=resolved_overlap,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            geo_filter_applied=output.geo_filter_applied,
            geo_week=output.geo_week,
            inference_latency_ms=output.latency_ms,
            windows_analyzed=output.chunks_processed,
            silent_windows_skipped=output.silent_chunks_skipped,
            predictions=pred_items,
            detection_events=detection_events,
            uncertain_top_candidate=output.uncertain_top_candidate,
            model_provenance=self.classifier.provenance(),
            warnings=warnings,
        )

    def analyze_audio_file(
        self,
        audio_path: Path,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        overlap_sec: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        recording_date: date | None = None,
        apply_geo_filter: bool = True,
        include_non_species: bool = False,
    ) -> BirdNetAnalysisResponse:
        """Load a local audio file and run BirdNET V2.4 inference."""
        if not audio_path.is_file():
            raise InvalidMediaError(f"Audio file does not exist: {audio_path}")
        return self.analyze_audio_bytes(
            audio_path.read_bytes(),
            filename=audio_path.name,
            source=source or audio_path.name,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            overlap_sec=overlap_sec,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            apply_geo_filter=apply_geo_filter,
            include_non_species=include_non_species,
        )
