"""Acoustic intelligence orchestration service for audio preprocessing and analysis."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.exceptions import ModelNotFoundError
from backend.engines.acoustic_engine import (
    AcousticEngine,
    classify_signal_activity,
    get_acoustic_engine,
)
from backend.engines.birdnet_adapter import BirdNetClassifier, get_birdnet_classifier
from backend.engines.yamnet_adapter import YamnetAudioClassifier
from backend.preprocessing.audio import (
    PreprocessedAudio,
    decode_audio_bytes,
    decode_native_mono_audio,
    extract_acoustic_features,
    load_audio_file,
    segment_audio,
)
from backend.schemas.audio import (
    AcousticModelStatus,
    AudioAnalysisResponse,
    AudioSegmentAnalysis,
    RecordingSoundSummary,
    SoundSummaryItem,
)
from backend.schemas.detection import DetectionEvent, Modality

logger = logging.getLogger("wildsense.services.audio")

_BASELINE_NOTICE = (
    "Signal analysis baseline only: measurable acoustic features (MFCC, Mel spectrogram, "
    "RMS, ZCR, spectral centroid) cannot identify wildlife species without a trained "
    "bioacoustic classifier adapter."
)
_YAMNET_NOTICE = (
    "Pretrained YAMNet (521 AudioSet classes) active: predictions represent general "
    "acoustic and environmental sound labels, not fine-grained wildlife species."
)
_SPECIES_CLASSIFIER_NOTICE = (
    "Pretrained BirdNET V2.4 acoustic species classifier is active (48 kHz, 3.0s windows). "
    "Repeated detections across windows indicate call frequency, not individual bird count."
)
_COMBINED_NOTICE = (
    "Combined YAMNet (16 kHz AudioSet environmental context + 1024-D embeddings) and "
    "BirdNET V2.4 (48 kHz avian species recognition) active. Repeated bird call detections "
    "do not represent individual bird counts."
)


def _build_recording_summary(
    predictions: list[DetectionEvent],
    *,
    latency_ms: float | None,
    embedding_batches: list[np.ndarray],
    include_embeddings: bool,
) -> RecordingSoundSummary:
    """Aggregate window/segment predictions and optional embeddings into a recording summary."""
    grouped: dict[str, list[DetectionEvent]] = defaultdict(list)
    for event in predictions:
        grouped[event.label].append(event)

    items: list[SoundSummaryItem] = []
    for label, events in grouped.items():
        confs = [float(e.confidence) for e in events]
        starts = [float(e.metadata.get("start_sec", 0.0)) for e in events]
        ends = [float(e.metadata.get("end_sec", 0.0)) for e in events]
        items.append(
            SoundSummaryItem(
                label=label,
                max_confidence=round(max(confs), 4),
                mean_confidence=round(sum(confs) / len(confs), 4),
                occurrences=len(events),
                first_seen_sec=round(min(starts), 4),
                last_seen_sec=round(max(ends), 4),
            )
        )

    items.sort(key=lambda item: (item.max_confidence, item.occurrences), reverse=True)

    embedding_dim: int | None = None
    mean_embedding: list[float] | None = None
    valid_batches = [b for b in embedding_batches if b.ndim == 2 and b.shape[0] > 0 and b.shape[1] > 0]
    if valid_batches:
        stacked = np.vstack(valid_batches)
        embedding_dim = int(stacked.shape[1])
        if include_embeddings:
            pooled = np.mean(stacked, axis=0)
            mean_embedding = [round(float(v), 5) for v in pooled.tolist()]

    return RecordingSoundSummary(
        total_predictions=len(predictions),
        unique_labels=len(items),
        top_sounds=items,
        inference_latency_ms=round(latency_ms, 3) if latency_ms is not None else None,
        embedding_dim=embedding_dim,
        mean_embedding=mean_embedding,
    )


class AudioService:
    """Coordinates audio preprocessing, feature extraction, segmentation, and inference."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: AcousticEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._explicit_engine = engine
        self.engine = engine or get_acoustic_engine(self.settings)

    def _resolve_engine(self, analysis_mode: str | None = None) -> AcousticEngine:
        if analysis_mode is None or self._explicit_engine is not None:
            return self.engine
        return get_acoustic_engine(self.settings, analysis_mode=analysis_mode)

    def _resolved_mode(self, analysis_mode: str | None = None) -> str:
        return (analysis_mode or self.settings.audio_analysis_mode or "auto").strip().lower()

    def get_status(self, *, analysis_mode: str | None = None) -> AcousticModelStatus:
        """Return current acoustic engine and local classifier status."""
        mode = self._resolved_mode(analysis_mode)
        base_status = self._resolve_engine(mode).get_status()
        if mode != "combined":
            return base_status

        birdnet = get_birdnet_classifier(self.settings)
        if not self.settings.birdnet_enabled or not birdnet.assets_exist():
            return base_status.model_copy(
                update={
                    "engine_name": f"{base_status.engine_name}+{birdnet.adapter_name}",
                    "classifier_available": False,
                    "species_identification_supported": False,
                    "model_exists": False,
                    "status": "missing_model",
                    "detail": (
                        f"Combined acoustic mode requires both YAMNet and BirdNET V2.4 assets; "
                        f"BirdNET enabled={self.settings.birdnet_enabled}, assets_exist={birdnet.assets_exist()}."
                    ),
                }
            )
        if base_status.status != "ready_classifier":
            return base_status

        return base_status.model_copy(
            update={
                "engine_name": f"{base_status.engine_name}+{birdnet.adapter_name}",
                "classifier_available": True,
                "species_identification_supported": True,
                "status": "ready_classifier",
                "detail": (
                    "Combined offline acoustic mode ready: YAMNet (16 kHz AudioSet + 1024-D embeddings) "
                    "and BirdNET V2.4 (48 kHz avian species classification)."
                ),
            }
        )

    def _analyze_preprocessed(
        self,
        preprocessed: PreprocessedAudio,
        *,
        source_name: str,
        engine: AcousticEngine,
        resolved_mode: str = "auto",
        native_waveform: np.ndarray | None = None,
        native_sample_rate: int | None = None,
        segment_duration_sec: float | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        include_embeddings: bool = True,
        latitude: float | None = None,
        longitude: float | None = None,
        recording_date: date | None = None,
        apply_geo_filter: bool = True,
    ) -> AudioAnalysisResponse:
        """Extract features, segment audio, and run optional classifier predictions."""
        model_status = self.get_status(analysis_mode=resolved_mode)
        if model_status.status == "missing_model":
            raise ModelNotFoundError(model_status.detail)
        engine.ensure_ready()

        seg_duration = (
            self.settings.audio_segment_duration_sec
            if segment_duration_sec is None
            else segment_duration_sec
        )
        conf_thresh = (
            self.settings.audio_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        resolved_top_k = self.settings.audio_top_k if top_k is None else top_k
        sr = preprocessed.metadata.target_sample_rate_hz
        raw_full = preprocessed.raw_samples if preprocessed.raw_samples is not None else preprocessed.samples

        summary_features = extract_acoustic_features(
            preprocessed.samples,
            sr,
            raw_samples=raw_full,
            n_mfcc=self.settings.audio_n_mfcc,
            n_mels=self.settings.audio_n_mels,
            silence_rms_threshold=self.settings.audio_silence_rms_threshold,
        )

        raw_segments = segment_audio(
            preprocessed.samples,
            sr,
            segment_duration_sec=seg_duration,
            raw_samples=raw_full,
        )

        segment_analyses: list[AudioSegmentAnalysis] = []
        predictions: list[DetectionEvent] = []
        embedding_batches: list[np.ndarray] = []
        total_latency_ms: float = 0.0
        birdnet_latency_ms: float | None = None
        measured_latency = False
        warnings: list[str] = []

        for seg in raw_segments:
            seg_raw = seg.raw_samples if seg.raw_samples is not None else seg.samples
            seg_features = extract_acoustic_features(
                seg.samples,
                sr,
                raw_samples=seg_raw,
                n_mfcc=self.settings.audio_n_mfcc,
                n_mels=self.settings.audio_n_mels,
                silence_rms_threshold=self.settings.audio_silence_rms_threshold,
            )
            activity, band_hint = classify_signal_activity(
                seg_features,
                silence_rms_threshold=self.settings.audio_silence_rms_threshold,
            )
            segment_analyses.append(
                AudioSegmentAnalysis(
                    segment_index=seg.segment_index,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    duration_sec=seg.duration_sec,
                    signal_activity=activity,
                    spectral_band_hint=band_hint,
                    features=seg_features,
                )
            )

            # Use unnormalized raw_samples for pretrained YAMNet inference (16 kHz + embeddings).
            if isinstance(engine.classifier, YamnetAudioClassifier):
                if not seg_features.is_silent:
                    ym_out = engine.classifier.infer_waveform(
                        seg_raw,
                        sample_rate=sr,
                        confidence_threshold=conf_thresh,
                        top_k=resolved_top_k,
                        offset_sec=seg.start_sec,
                        clip_duration_sec=seg.duration_sec,
                        segment_index=seg.segment_index,
                    )
                    total_latency_ms += ym_out.latency_ms
                    measured_latency = True
                    if ym_out.embeddings.size > 0:
                        embedding_batches.append(ym_out.embeddings)
                    for pred in ym_out.predictions:
                        predictions.append(
                            DetectionEvent(
                                modality=Modality.AUDIO,
                                label=pred.label,
                                species=pred.species,
                                confidence=round(max(0.0, min(1.0, float(pred.confidence))), 4),
                                source=source_name,
                                count=1,
                                model_name=pred.model_name,
                                metadata={
                                    "segment_index": seg.segment_index,
                                    "sample_rate_hz": sr,
                                    **pred.metadata,
                                },
                            )
                        )
            elif not isinstance(engine.classifier, BirdNetClassifier):
                predictions.extend(
                    engine.predict_segment(
                        seg_raw,
                        sr,
                        seg_features,
                        source=source_name,
                        segment_index=seg.segment_index,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        confidence_threshold=conf_thresh,
                        top_k=resolved_top_k,
                    )
                )

        run_birdnet = resolved_mode in {"birdnet", "combined"} or isinstance(
            engine.classifier, BirdNetClassifier
        )
        if run_birdnet:
            if isinstance(engine.classifier, BirdNetClassifier):
                birdnet = engine.classifier
            else:
                birdnet = get_birdnet_classifier(self.settings)

            bn_wav = native_waveform if native_waveform is not None else raw_full
            bn_sr = native_sample_rate if native_sample_rate is not None else sr
            bn_thresh = (
                self.settings.birdnet_confidence_threshold
                if confidence_threshold is None
                else confidence_threshold
            )
            bn_top_k = self.settings.birdnet_top_k if top_k is None else top_k

            bn_out = birdnet.infer_waveform(
                bn_wav,
                sample_rate=bn_sr,
                confidence_threshold=bn_thresh,
                top_k=bn_top_k,
                latitude=latitude,
                longitude=longitude,
                recording_date=recording_date,
                apply_geo_filter=apply_geo_filter,
            )
            birdnet_latency_ms = bn_out.latency_ms
            total_latency_ms += bn_out.latency_ms
            measured_latency = True
            warnings.extend(bn_out.warnings)
            for pred in bn_out.predictions:
                predictions.append(
                    DetectionEvent(
                        modality=Modality.AUDIO,
                        label=pred.label,
                        species=pred.species,
                        confidence=round(max(0.0, min(1.0, float(pred.confidence))), 4),
                        source=source_name,
                        count=1,
                        model_name=pred.model_name,
                        metadata=dict(pred.metadata),
                    )
                )
            if any(p.species is not None for p in bn_out.predictions):
                warnings.append(
                    "Repeated BirdNET species detections across windows indicate call frequency, "
                    "not individual bird count."
                )

        if model_status.analysis_mode == "signal_baseline":
            notice = _BASELINE_NOTICE
        elif resolved_mode == "combined":
            notice = _COMBINED_NOTICE
        elif model_status.species_identification_supported:
            notice = _SPECIES_CLASSIFIER_NOTICE
        else:
            notice = _YAMNET_NOTICE

        recording_summary = _build_recording_summary(
            predictions,
            latency_ms=total_latency_ms if measured_latency else None,
            embedding_batches=embedding_batches,
            include_embeddings=include_embeddings,
        )

        return AudioAnalysisResponse(
            source=source_name,
            analysis_mode=model_status.analysis_mode,
            classifier_mode=resolved_mode,
            notice=notice,
            audio_metadata=preprocessed.metadata,
            summary_features=summary_features,
            segment_duration_sec=seg_duration,
            segments_count=len(segment_analyses),
            segments=segment_analyses,
            model_status=model_status,
            confidence_threshold=(
                conf_thresh if model_status.analysis_mode == "pretrained_classifier" else None
            ),
            top_k=resolved_top_k if model_status.analysis_mode == "pretrained_classifier" else None,
            birdnet_latency_ms=birdnet_latency_ms,
            warnings=warnings,
            recording_summary=recording_summary,
            predictions=predictions,
        )

    def analyze_audio_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        source: str | None = None,
        target_sample_rate: int | None = None,
        segment_duration_sec: float | None = None,
        normalize: bool | None = None,
        analysis_mode: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        include_embeddings: bool = True,
        latitude: float | None = None,
        longitude: float | None = None,
        recording_date: date | None = None,
        apply_geo_filter: bool = True,
    ) -> AudioAnalysisResponse:
        """Decode, preprocess, and analyze uploaded WAV/MP3/FLAC bytes."""
        resolved_mode = self._resolved_mode(analysis_mode)
        engine = self._resolve_engine(resolved_mode)
        status = self.get_status(analysis_mode=resolved_mode)
        if status.status == "missing_model":
            raise ModelNotFoundError(status.detail)
        engine.ensure_ready()

        sr = (
            self.settings.audio_target_sample_rate
            if target_sample_rate is None
            else target_sample_rate
        )
        do_normalize = self.settings.audio_normalize if normalize is None else normalize
        preprocessed = decode_audio_bytes(
            data,
            filename=filename,
            target_sample_rate=sr,
            normalize=do_normalize,
        )

        native_wav: np.ndarray | None = None
        native_sr: int | None = None
        if resolved_mode in {"birdnet", "combined"} or isinstance(
            engine.classifier, BirdNetClassifier
        ):
            native_wav, native_sr, _ = decode_native_mono_audio(data, filename=filename)

        return self._analyze_preprocessed(
            preprocessed,
            source_name=source or Path(filename).name,
            engine=engine,
            resolved_mode=resolved_mode,
            native_waveform=native_wav,
            native_sample_rate=native_sr,
            segment_duration_sec=segment_duration_sec,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            include_embeddings=include_embeddings,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            apply_geo_filter=apply_geo_filter,
        )

    def analyze_audio_file(
        self,
        audio_path: Path,
        *,
        source: str | None = None,
        target_sample_rate: int | None = None,
        segment_duration_sec: float | None = None,
        normalize: bool | None = None,
        analysis_mode: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        include_embeddings: bool = True,
        latitude: float | None = None,
        longitude: float | None = None,
        recording_date: date | None = None,
        apply_geo_filter: bool = True,
    ) -> AudioAnalysisResponse:
        """Load, preprocess, and analyze a local WAV/MP3/FLAC file."""
        resolved_mode = self._resolved_mode(analysis_mode)
        engine = self._resolve_engine(resolved_mode)
        status = self.get_status(analysis_mode=resolved_mode)
        if status.status == "missing_model":
            raise ModelNotFoundError(status.detail)
        engine.ensure_ready()

        sr = (
            self.settings.audio_target_sample_rate
            if target_sample_rate is None
            else target_sample_rate
        )
        do_normalize = self.settings.audio_normalize if normalize is None else normalize
        preprocessed = load_audio_file(
            audio_path,
            target_sample_rate=sr,
            normalize=do_normalize,
        )

        native_wav: np.ndarray | None = None
        native_sr: int | None = None
        if resolved_mode in {"birdnet", "combined"} or isinstance(
            engine.classifier, BirdNetClassifier
        ):
            native_wav, native_sr, _ = decode_native_mono_audio(
                audio_path.read_bytes(), filename=audio_path.name
            )

        return self._analyze_preprocessed(
            preprocessed,
            source_name=source or audio_path.name,
            engine=engine,
            resolved_mode=resolved_mode,
            native_waveform=native_wav,
            native_sample_rate=native_sr,
            segment_duration_sec=segment_duration_sec,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            include_embeddings=include_embeddings,
            latitude=latitude,
            longitude=longitude,
            recording_date=recording_date,
            apply_geo_filter=apply_geo_filter,
        )
