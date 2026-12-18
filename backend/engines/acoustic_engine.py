"""Modular acoustic inference engine and offline signal analysis baseline.

Acoustic signal features (MFCC, Mel spectrogram, RMS, ZCR, spectral centroid)
measure physical signal characteristics and cannot identify wildlife species
on their own. Real species or bioacoustic event predictions require plugging in
a trained classifier (e.g., BirdNET, YAMNet, or a fine-tuned audio model) via
the AcousticClassifierAdapter interface with local weights.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InferenceError, ModelNotFoundError
from backend.preprocessing.audio import get_supported_audio_extensions
from backend.schemas.audio import AcousticFeatures, AcousticModelStatus
from backend.schemas.detection import DetectionEvent, Modality

logger = logging.getLogger("wildsense.engines.acoustic")


@dataclass(frozen=True, slots=True)
class AcousticPrediction:
    """Structured prediction emitted by a trained acoustic classifier adapter."""

    label: str
    confidence: float
    model_name: str
    species: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AcousticClassifierProtocol(Protocol):
    """Protocol for pluggable pretrained wildlife/bioacoustic classifiers."""

    @property
    def adapter_name(self) -> str: ...

    @property
    def supports_species(self) -> bool: ...

    @property
    def model_path(self) -> Path | None: ...

    def load(self) -> None: ...

    def classify_segment(
        self,
        segment_audio: np.ndarray,
        sample_rate: int,
        features: AcousticFeatures,
        context: dict[str, Any] | None = None,
    ) -> list[AcousticPrediction]: ...


class AcousticClassifierAdapter(ABC):
    """Abstract base class for BirdNET, YAMNet, or custom wildlife audio classifiers."""

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        """Identifier for the pretrained classifier backend (e.g., 'birdnet-v2.4')."""

    @property
    def supports_species(self) -> bool:
        """Whether this classifier emits fine-grained biological species labels."""
        return True

    @property
    def model_path(self) -> Path | None:
        """Optional local filesystem path to pretrained model weights."""
        return None

    def load(self) -> None:
        """Load local weights once into memory without downloading from the network."""
        if self.model_path is not None and not self.model_path.is_file():
            raise ModelNotFoundError(
                f"Configured acoustic model weights not found at '{self.model_path}'. "
                "Automatic downloads are disabled for offline execution."
            )

    @abstractmethod
    def classify_segment(
        self,
        segment_audio: np.ndarray,
        sample_rate: int,
        features: AcousticFeatures,
        context: dict[str, Any] | None = None,
    ) -> list[AcousticPrediction]:
        """Classify an audio segment and return predictions, or [] if none pass threshold."""


def classify_signal_activity(
    features: AcousticFeatures,
    *,
    silence_rms_threshold: float = 1e-4,
    active_rms_threshold: float = 0.02,
) -> tuple[Literal["silent", "low_energy", "active"], str]:
    """Compute objective, non-species signal activity and spectral band hints."""
    if features.is_silent or features.rms_mean <= silence_rms_threshold:
        return "silent", "silent"

    activity: Literal["silent", "low_energy", "active"] = (
        "active" if features.rms_mean >= active_rms_threshold else "low_energy"
    )
    centroid = features.spectral_centroid_mean_hz
    if centroid < 800.0:
        band_hint = "low_frequency_dominant (<800 Hz)"
    elif centroid <= 3000.0:
        band_hint = "mid_band_dominant (800-3000 Hz)"
    else:
        band_hint = "high_frequency_dominant (>3000 Hz)"
    return activity, band_hint


class AcousticEngine:
    """Coordinates offline signal baseline analysis and optional pretrained classifiers."""

    BASELINE_ENGINE_NAME = "acoustic-signal-baseline"

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        classifier: AcousticClassifierProtocol | None = None,
        target_sample_rate: int = 16000,
        segment_duration_sec: float = 5.0,
        silence_rms_threshold: float = 1e-4,
        project_root: Path | None = None,
    ) -> None:
        self.configured_model_path = Path(model_path) if model_path is not None else None
        self.classifier = classifier
        self.target_sample_rate = target_sample_rate
        self.segment_duration_sec = segment_duration_sec
        self.silence_rms_threshold = silence_rms_threshold
        self.project_root = project_root
        self._load_lock = threading.Lock()
        self._loaded = False

    def _display_model_path(self) -> str | None:
        path = self.classifier.model_path if self.classifier is not None else self.configured_model_path
        if path is None:
            return None
        if self.project_root is not None:
            try:
                return path.resolve().relative_to(self.project_root.resolve()).as_posix()
            except ValueError:
                return str(path)
        return str(path)

    def get_status(self) -> AcousticModelStatus:
        """Inspect configured local model state and supported runtime capabilities."""
        supported_formats = get_supported_audio_extensions()
        display_path = self._display_model_path()

        if self.classifier is not None:
            clf_path = self.classifier.model_path or self.configured_model_path
            model_configured = clf_path is not None
            assets_ok_fn = getattr(self.classifier, "assets_exist", None)
            if callable(assets_ok_fn):
                model_exists = bool(assets_ok_fn())
            else:
                model_exists = clf_path.is_file() if clf_path is not None else True

            runtime_name = getattr(self.classifier, "runtime_name", None)
            class_count = getattr(self.classifier, "class_count", None)

            if model_configured and not model_exists:
                return AcousticModelStatus(
                    engine_name=self.classifier.adapter_name,
                    analysis_mode="pretrained_classifier",
                    classifier_available=False,
                    species_identification_supported=False,
                    model_configured=True,
                    model_path=display_path,
                    model_exists=False,
                    status="missing_model",
                    runtime=runtime_name,
                    class_count=class_count,
                    supported_formats=supported_formats,
                    target_sample_rate_hz=self.target_sample_rate,
                    segment_duration_sec=self.segment_duration_sec,
                    offline_only=True,
                    detail=(
                        f"Configured acoustic model assets not found at '{display_path}'. "
                        "Place weights locally for offline execution."
                    ),
                )

            return AcousticModelStatus(
                engine_name=self.classifier.adapter_name,
                analysis_mode="pretrained_classifier",
                classifier_available=True,
                species_identification_supported=self.classifier.supports_species,
                model_configured=model_configured,
                model_path=display_path,
                model_exists=model_exists,
                status="ready_classifier",
                runtime=runtime_name,
                class_count=class_count,
                supported_formats=supported_formats,
                target_sample_rate_hz=self.target_sample_rate,
                segment_duration_sec=self.segment_duration_sec,
                offline_only=True,
                detail=f"Pretrained classifier adapter '{self.classifier.adapter_name}' is ready.",
            )

        if self.configured_model_path is not None:
            exists = self.configured_model_path.is_file()
            if not exists:
                return AcousticModelStatus(
                    engine_name=self.BASELINE_ENGINE_NAME,
                    analysis_mode="signal_baseline",
                    classifier_available=False,
                    species_identification_supported=False,
                    model_configured=True,
                    model_path=display_path,
                    model_exists=False,
                    status="missing_model",
                    supported_formats=supported_formats,
                    target_sample_rate_hz=self.target_sample_rate,
                    segment_duration_sec=self.segment_duration_sec,
                    offline_only=True,
                    detail=(
                        f"AUDIO_MODEL_PATH points to '{display_path}', which does not exist locally."
                    ),
                )

            return AcousticModelStatus(
                engine_name=self.BASELINE_ENGINE_NAME,
                analysis_mode="signal_baseline",
                classifier_available=False,
                species_identification_supported=False,
                model_configured=True,
                model_path=display_path,
                model_exists=True,
                status="adapter_required",
                supported_formats=supported_formats,
                target_sample_rate_hz=self.target_sample_rate,
                segment_duration_sec=self.segment_duration_sec,
                offline_only=True,
                detail=(
                    f"Local model file found at '{display_path}', but no AcousticClassifierAdapter "
                    "implementation (e.g., BirdNET/YAMNet) is attached."
                ),
            )

        return AcousticModelStatus(
            engine_name=self.BASELINE_ENGINE_NAME,
            analysis_mode="signal_baseline",
            classifier_available=False,
            species_identification_supported=False,
            model_configured=False,
            model_path=None,
            model_exists=False,
            status="ready_baseline",
            supported_formats=supported_formats,
            target_sample_rate_hz=self.target_sample_rate,
            segment_duration_sec=self.segment_duration_sec,
            offline_only=True,
            detail=(
                "Running offline acoustic signal analysis baseline (no trained wildlife "
                "classifier configured; species predictions are omitted)."
            ),
        )

    def ensure_ready(self) -> AcousticModelStatus:
        """Validate model availability offline and load attached classifier once."""
        status = self.get_status()
        if status.status == "missing_model":
            raise ModelNotFoundError(status.detail)
        if status.status == "adapter_required":
            raise InferenceError(status.detail)

        if self.classifier is not None and not self._loaded:
            with self._load_lock:
                if not self._loaded:
                    try:
                        self.classifier.load()
                        self._loaded = True
                    except ModelNotFoundError:
                        raise
                    except Exception as exc:
                        raise InferenceError(
                            f"Failed to load acoustic classifier '{self.classifier.adapter_name}': {exc}"
                        ) from exc

        return status

    def predict_segment(
        self,
        segment_audio: np.ndarray,
        sample_rate: int,
        features: AcousticFeatures,
        *,
        source: str,
        segment_index: int,
        start_sec: float,
        end_sec: float,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
    ) -> list[DetectionEvent]:
        """Run attached classifier on a segment, or return [] in signal baseline mode."""
        if self.classifier is None:
            return []

        self.ensure_ready()
        try:
            raw_predictions = self.classifier.classify_segment(
                segment_audio,
                sample_rate,
                features,
                context={
                    "source": source,
                    "segment_index": segment_index,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "confidence_threshold": confidence_threshold,
                    "top_k": top_k,
                },
            )
        except ModelNotFoundError:
            raise
        except Exception as exc:
            raise InferenceError(f"Acoustic classification failed: {exc}") from exc

        events: list[DetectionEvent] = []
        for pred in raw_predictions:
            score = max(0.0, min(1.0, float(pred.confidence)))
            metadata = {
                "segment_index": segment_index,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "sample_rate_hz": sample_rate,
                **pred.metadata,
            }
            events.append(
                DetectionEvent(
                    modality=Modality.AUDIO,
                    label=pred.label,
                    species=pred.species,
                    confidence=round(score, 4),
                    source=source,
                    count=1,
                    model_name=pred.model_name,
                    metadata=metadata,
                )
            )
        return events


_engine_cache_lock = threading.Lock()
_engine_cache: dict[tuple[Any, ...], AcousticEngine] = {}


def _build_yamnet_classifier(cfg: Settings) -> AcousticClassifierProtocol:
    from backend.engines.yamnet_adapter import YamnetAudioClassifier

    return YamnetAudioClassifier(
        model_path=cfg.yamnet_model_path,
        class_map_path=cfg.yamnet_class_map_path,
        default_confidence_threshold=cfg.audio_confidence_threshold,
        default_top_k=cfg.audio_top_k,
    )


def _build_birdnet_classifier(cfg: Settings) -> AcousticClassifierProtocol:
    from backend.engines.birdnet_adapter import get_birdnet_classifier

    return get_birdnet_classifier(cfg)


def get_acoustic_engine(
    settings: Settings | None = None,
    *,
    analysis_mode: str | None = None,
) -> AcousticEngine:
    """Return a cached AcousticEngine instance for the active configuration and mode."""
    cfg = settings or get_settings()
    mode = (analysis_mode or cfg.audio_analysis_mode or "auto").strip().lower()
    allowed_modes = {"auto", "yamnet", "birdnet", "combined", "signal_baseline"}
    if mode not in allowed_modes:
        raise InferenceError(
            f"Unsupported audio analysis mode '{mode}'. "
            f"Allowed: {', '.join(sorted(allowed_modes))}."
        )

    model_key = cfg.acoustic_model_path.resolve() if cfg.acoustic_model_path else None
    yamnet_key = cfg.yamnet_model_path.resolve()
    class_map_key = cfg.yamnet_class_map_path.resolve()
    birdnet_key = cfg.birdnet_model_path.resolve()
    birdnet_labels_key = cfg.birdnet_labels_path.resolve()
    cache_key = (
        mode,
        model_key,
        yamnet_key,
        class_map_key,
        birdnet_key,
        birdnet_labels_key,
        cfg.audio_target_sample_rate,
        cfg.audio_segment_duration_sec,
        cfg.audio_confidence_threshold,
        cfg.audio_top_k,
        cfg.birdnet_confidence_threshold,
        cfg.birdnet_top_k,
    )

    with _engine_cache_lock:
        engine = _engine_cache.get(cache_key)
        if engine is not None:
            return engine

        classifier: AcousticClassifierProtocol | None = None
        configured_path: Path | None = None

        if mode == "signal_baseline":
            classifier = None
            configured_path = None
        elif mode == "yamnet" or mode == "combined":
            classifier = _build_yamnet_classifier(cfg)
            configured_path = cfg.yamnet_model_path
        elif mode == "birdnet":
            classifier = _build_birdnet_classifier(cfg)
            configured_path = cfg.birdnet_model_path
        else:
            # 'auto': honor explicit AUDIO_MODEL_PATH first, else use local YAMNet if present.
            if cfg.acoustic_model_path is not None:
                configured_path = cfg.acoustic_model_path
            elif cfg.yamnet_model_path.is_file() and cfg.yamnet_class_map_path.is_file():
                classifier = _build_yamnet_classifier(cfg)
                configured_path = cfg.yamnet_model_path

        engine = AcousticEngine(
            model_path=configured_path,
            classifier=classifier,
            target_sample_rate=cfg.audio_target_sample_rate,
            segment_duration_sec=cfg.audio_segment_duration_sec,
            silence_rms_threshold=cfg.audio_silence_rms_threshold,
            project_root=cfg.project_root,
        )
        _engine_cache[cache_key] = engine
        return engine
