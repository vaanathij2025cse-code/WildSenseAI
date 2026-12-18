"""Acoustic intelligence orchestration service for audio preprocessing and analysis."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from backend.core.config import Settings, get_settings
from backend.engines.acoustic_engine import (
    AcousticEngine,
    classify_signal_activity,
    get_acoustic_engine,
)
from backend.engines.yamnet_adapter import YamnetAudioClassifier
from backend.preprocessing.audio import (
    PreprocessedAudio,
    decode_audio_bytes,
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
_SPECIES_CLASSIFIER_NOTICE = "Pretrained acoustic species classifier adapter is active."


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

    def get_status(self, *, analysis_mode: str | None = None) -> AcousticModelStatus:
        """Return current acoustic engine and local classifier status."""
        return self._resolve_engine(analysis_mode).get_status()

    def _analyze_preprocessed(
        self,
        preprocessed: PreprocessedAudio,
        *,
        source_name: str,
        engine: AcousticEngine,
        segment_duration_sec: float | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        include_embeddings: bool = True,
    ) -> AudioAnalysisResponse:
        """Extract features, segment audio, and run optional classifier predictions."""
        model_status = engine.ensure_ready()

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
        measured_latency = False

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

            # Use unnormalized raw_samples for pretrained classifier inference.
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
            else:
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

        if model_status.analysis_mode == "signal_baseline":
            notice = _BASELINE_NOTICE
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
    ) -> AudioAnalysisResponse:
        """Decode, preprocess, and analyze uploaded WAV/MP3/FLAC bytes."""
        engine = self._resolve_engine(analysis_mode)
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
        return self._analyze_preprocessed(
            preprocessed,
            source_name=source or Path(filename).name,
            engine=engine,
            segment_duration_sec=segment_duration_sec,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            include_embeddings=include_embeddings,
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
    ) -> AudioAnalysisResponse:
        """Load, preprocess, and analyze a local WAV/MP3/FLAC file."""
        engine = self._resolve_engine(analysis_mode)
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
        return self._analyze_preprocessed(
            preprocessed,
            source_name=source or audio_path.name,
            engine=engine,
            segment_duration_sec=segment_duration_sec,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            include_embeddings=include_embeddings,
        )
