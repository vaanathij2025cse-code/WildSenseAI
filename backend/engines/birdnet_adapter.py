"""Pretrained BirdNET V2.4 TFLite adapter implementing AcousticClassifierProtocol."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import librosa
import numpy as np

from backend.core.exceptions import InferenceError, InvalidMediaError, ModelNotFoundError
from backend.engines.acoustic_engine import AcousticClassifierAdapter, AcousticPrediction
from backend.schemas.audio import AcousticFeatures

if TYPE_CHECKING:
    from backend.core.config import Settings

logger = logging.getLogger("wildsense.engines.birdnet")

BIRDNET_MODEL_VERSION = "V2.4"
BIRDNET_SAMPLE_RATE = 48000
BIRDNET_WINDOW_SEC = 3.0
BIRDNET_WINDOW_SAMPLES = BIRDNET_SAMPLE_RATE * 3  # 144,000 float32 samples
BIRDNET_SOURCE_DOI = "https://zenodo.org/records/15050749"
BIRDNET_CODE_LICENSE = "MIT (birdnet-team/BirdNET-Analyzer)"
BIRDNET_WEIGHTS_LICENSE = "CC BY-NC-SA 4.0 (Non-Commercial ShareAlike)"

# Exact 11 non-species environmental/anthropogenic classes in BirdNET V2.4 en_us.txt.
NON_SPECIES_CLASSES: frozenset[str] = frozenset(
    {
        "Dog",
        "Engine",
        "Environmental",
        "Fireworks",
        "Gun",
        "Human non-vocal",
        "Human vocal",
        "Human whistle",
        "Noise",
        "Power tools",
        "Siren",
    }
)


@dataclass(frozen=True, slots=True)
class BirdNetLabel:
    """Parsed BirdNET V2.4 class entry separating scientific and common names."""

    index: int
    raw_label: str
    scientific_name: str | None
    common_name: str
    is_species: bool


@dataclass(slots=True)
class BirdNetWindowDiagnostics:
    """Top raw score info for a single 3.0s BirdNET analysis window."""

    window_index: int
    start_sec: float
    end_sec: float
    is_silent: bool
    top_raw_label: str | None = None
    top_raw_confidence: float | None = None


@dataclass(slots=True)
class BirdNetInferenceOutput:
    """Complete output from BirdNET V2.4 inference over an audio waveform."""

    predictions: list[AcousticPrediction]
    latency_ms: float
    chunks_processed: int
    silent_chunks_skipped: int
    sample_rate_hz: int = BIRDNET_SAMPLE_RATE
    window_sec: float = BIRDNET_WINDOW_SEC
    overlap_sec: float = 0.0
    geo_filter_applied: bool = False
    geo_week: int | None = None
    uncertain_top_candidate: dict[str, Any] | None = None
    window_diagnostics: list[BirdNetWindowDiagnostics] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_birdnet_label_line(index: int, raw_line: str) -> BirdNetLabel:
    """Parse one `Scientific name_Common Name` line from BirdNET en_us.txt."""
    cleaned = raw_line.strip()
    if "_" in cleaned:
        sci_part, common_part = cleaned.split("_", 1)
        sci_part = sci_part.strip()
        common_part = common_part.strip()
    else:
        sci_part = cleaned
        common_part = cleaned

    is_non_species = (
        common_part in NON_SPECIES_CLASSES
        or sci_part in NON_SPECIES_CLASSES
        or cleaned in NON_SPECIES_CLASSES
    )
    return BirdNetLabel(
        index=index,
        raw_label=cleaned,
        scientific_name=None if is_non_species else sci_part,
        common_name=common_part,
        is_species=not is_non_species,
    )


def load_birdnet_labels(labels_path: Path) -> list[BirdNetLabel]:
    """Load and parse BirdNET V2.4 label definitions from a local text file."""
    if not labels_path.is_file():
        raise ModelNotFoundError(
            f"BirdNET labels file not found at '{labels_path}'. "
            "Automatic downloads are disabled for offline execution."
        )

    try:
        lines = [
            line.strip()
            for line in labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except Exception as exc:
        raise InferenceError(f"Failed to read BirdNET labels file '{labels_path}': {exc}") from exc

    if not lines:
        raise InferenceError(f"BirdNET labels file '{labels_path}' is empty.")

    return [parse_birdnet_label_line(idx, line) for idx, line in enumerate(lines)]


def compute_birdnet_week(recording_date: date | None) -> float:
    """Convert an optional recording date into BirdNET's 1..48 week index or -1.0 (year-round)."""
    if recording_date is None:
        return -1.0
    day_of_year = recording_date.timetuple().tm_yday
    week = max(1, min(48, math.ceil(day_of_year * 48.0 / 366.0)))
    return float(week)


def flat_sigmoid(logits: np.ndarray, sensitivity: float = 1.0) -> np.ndarray:
    """Convert BirdNET logits to confidence values in (0, 1) using clipped sigmoid."""
    clipped = np.clip(logits.astype(np.float64, copy=False), -15.0, 15.0)
    return (1.0 / (1.0 + np.exp(-float(sensitivity) * clipped))).astype(np.float32)


class BirdNetClassifier(AcousticClassifierAdapter):
    """Offline CPU inference adapter for pretrained BirdNET V2.4 TFLite models."""

    def __init__(
        self,
        model_path: Path,
        labels_path: Path,
        meta_model_path: Path | None = None,
        *,
        default_confidence_threshold: float = 0.25,
        default_top_k: int = 5,
        default_sensitivity: float = 1.0,
        default_meta_threshold: float = 0.03,
        default_overlap_sec: float = 0.0,
        silence_rms_threshold: float = 1e-4,
    ) -> None:
        self._model_path = Path(model_path)
        self._labels_path = Path(labels_path)
        self._meta_model_path = Path(meta_model_path) if meta_model_path is not None else None
        self.default_confidence_threshold = default_confidence_threshold
        self.default_top_k = default_top_k
        self.default_sensitivity = default_sensitivity
        self.default_meta_threshold = default_meta_threshold
        self.default_overlap_sec = default_overlap_sec
        self.silence_rms_threshold = silence_rms_threshold

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._audio_interpreter: Any = None
        self._audio_input_index: int = 0
        self._audio_output_index: int = 0
        self._meta_interpreter: Any = None
        self._meta_input_index: int = 0
        self._meta_output_index: int = 0
        self._labels: list[BirdNetLabel] = []

    @property
    def adapter_name(self) -> str:
        return "birdnet-v2.4"

    @property
    def runtime_name(self) -> str:
        return "ai-edge-litert"

    @property
    def supports_species(self) -> bool:
        return True

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def labels_path(self) -> Path:
        return self._labels_path

    @property
    def meta_model_path(self) -> Path | None:
        return self._meta_model_path

    @property
    def class_count(self) -> int | None:
        return len(self._labels) if self._labels else None

    @property
    def is_loaded(self) -> bool:
        return self._audio_interpreter is not None

    @property
    def is_meta_loaded(self) -> bool:
        return self._meta_interpreter is not None

    def assets_exist(self) -> bool:
        """Return True when required BirdNET TFLite model weights and labels exist locally."""
        return self._model_path.is_file() and self._labels_path.is_file()

    def meta_model_exists(self) -> bool:
        """Return True when the optional BirdNET V2.4 geographic meta-model exists locally."""
        return self._meta_model_path is not None and self._meta_model_path.is_file()

    def provenance(self) -> dict[str, Any]:
        """Return model provenance and licensing metadata."""
        return {
            "model_name": self.adapter_name,
            "model_version": BIRDNET_MODEL_VERSION,
            "runtime": self.runtime_name,
            "source_url": BIRDNET_SOURCE_DOI,
            "code_license": BIRDNET_CODE_LICENSE,
            "weights_license": BIRDNET_WEIGHTS_LICENSE,
            "sample_rate_hz": BIRDNET_SAMPLE_RATE,
            "window_sec": BIRDNET_WINDOW_SEC,
            "window_samples": BIRDNET_WINDOW_SAMPLES,
            "model_path": str(self._model_path),
            "labels_path": str(self._labels_path),
            "meta_model_path": str(self._meta_model_path) if self._meta_model_path else None,
            "meta_model_available": self.meta_model_exists(),
            "class_count": len(self._labels) if self._labels else None,
        }

    def load(self) -> None:
        """Load local BirdNET V2.4 TFLite interpreter(s) and labels once, thread-safely."""
        if self._audio_interpreter is not None:
            return

        with self._load_lock:
            if self._audio_interpreter is not None:
                return

            if not self._model_path.is_file():
                raise ModelNotFoundError(
                    f"BirdNET V2.4 model weights not found at '{self._model_path}'. "
                    "Automatic downloads are disabled for offline execution."
                )
            labels = load_birdnet_labels(self._labels_path)

            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as exc:
                raise InferenceError(
                    "BirdNET runtime 'ai-edge-litert' is not installed in the active environment."
                ) from exc

            try:
                audio_interp = Interpreter(model_path=str(self._model_path))
                in_details = audio_interp.get_input_details()
                out_details = audio_interp.get_output_details()
                if not in_details or not out_details:
                    raise InferenceError("BirdNET TFLite model exposes invalid input/output tensors.")

                audio_in_idx = int(in_details[0]["index"])
                audio_out_idx = int(out_details[0]["index"])
                for detail in out_details:
                    shape = [int(dim) for dim in detail.get("shape", ())]
                    if shape and shape[-1] == len(labels):
                        audio_out_idx = int(detail["index"])
                        break

                meta_interp: Any = None
                meta_in_idx = 0
                meta_out_idx = 0
                if self._meta_model_path is not None and self._meta_model_path.is_file():
                    meta_interp = Interpreter(model_path=str(self._meta_model_path))
                    meta_in_details = meta_interp.get_input_details()
                    meta_out_details = meta_interp.get_output_details()
                    if meta_in_details and meta_out_details:
                        meta_in_idx = int(meta_in_details[0]["index"])
                        meta_out_idx = int(meta_out_details[0]["index"])
                    else:
                        meta_interp = None

                self._labels = labels
                self._audio_interpreter = audio_interp
                self._audio_input_index = audio_in_idx
                self._audio_output_index = audio_out_idx
                self._meta_interpreter = meta_interp
                self._meta_input_index = meta_in_idx
                self._meta_output_index = meta_out_idx
                logger.info(
                    "Loaded BirdNET %s TFLite model from '%s' (%d classes, meta_model=%s)",
                    BIRDNET_MODEL_VERSION,
                    self._model_path,
                    len(labels),
                    meta_interp is not None,
                )
            except (ModelNotFoundError, InferenceError):
                raise
            except Exception as exc:
                raise InferenceError(f"Failed to initialize BirdNET TFLite interpreter: {exc}") from exc

    def _prepare_waveform(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convert audio to 48 kHz mono float32 without upsampling from downsampled proxies."""
        if sample_rate <= 0:
            raise InvalidMediaError(f"Invalid audio sample rate: {sample_rate}")
        if waveform.size == 0:
            raise InferenceError("Cannot run BirdNET inference on an empty waveform.")

        mono = (
            np.mean(waveform, axis=1, dtype=np.float32)
            if waveform.ndim == 2
            else waveform.reshape(-1).astype(np.float32, copy=False)
        )
        if sample_rate != BIRDNET_SAMPLE_RATE:
            mono = librosa.resample(
                mono, orig_sr=sample_rate, target_sr=BIRDNET_SAMPLE_RATE
            ).astype(np.float32, copy=False)

        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)

    def _predict_geo_occurrences(
        self,
        latitude: float,
        longitude: float,
        recording_date: date | None,
    ) -> tuple[np.ndarray, int]:
        """Query BirdNET V2.4 geographic meta-model for species occurrence probabilities."""
        if self._meta_interpreter is None:
            raise ModelNotFoundError(
                f"BirdNET geographic meta-model not found at '{self._meta_model_path}'. "
                "Automatic downloads are disabled for offline execution."
            )
        if not (-90.0 <= latitude <= 90.0):
            raise InvalidMediaError(f"Latitude must be between -90 and 90, got {latitude}.")
        if not (-180.0 <= longitude <= 180.0):
            raise InvalidMediaError(f"Longitude must be between -180 and 180, got {longitude}.")

        week = compute_birdnet_week(recording_date)
        geo_input = np.array([[float(latitude), float(longitude), week]], dtype=np.float32)

        with self._infer_lock:
            self._meta_interpreter.resize_tensor_input(
                self._meta_input_index, [1, 3], strict=True
            )
            self._meta_interpreter.allocate_tensors()
            self._meta_interpreter.set_tensor(self._meta_input_index, geo_input)
            self._meta_interpreter.invoke()
            geo_probs = np.array(
                self._meta_interpreter.get_tensor(self._meta_output_index), copy=True
            )[0]

        return geo_probs, int(week)

    def _slice_windows(
        self,
        wav_48k: np.ndarray,
        *,
        overlap_sec: float,
        offset_sec: float,
        actual_duration_sec: float,
    ) -> tuple[list[np.ndarray], list[tuple[int, float, float, bool]]]:
        """Split 48 kHz mono audio into 3.0s (144,000-sample) zero-padded analysis chunks."""
        if overlap_sec < 0.0 or overlap_sec >= BIRDNET_WINDOW_SEC:
            raise InvalidMediaError(
                f"BirdNET overlap_sec must be in [0.0, {BIRDNET_WINDOW_SEC}), got {overlap_sec}."
            )

        step_samples = max(
            1, int(round((BIRDNET_WINDOW_SEC - overlap_sec) * BIRDNET_SAMPLE_RATE))
        )
        total_samples = int(wav_48k.shape[0])
        max_end_sec = offset_sec + actual_duration_sec

        chunks: list[np.ndarray] = []
        meta: list[tuple[int, float, float, bool]] = []

        start = 0
        win_idx = 0
        while start < total_samples:
            end = min(total_samples, start + BIRDNET_WINDOW_SAMPLES)
            segment = wav_48k[start:end]
            rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64)))) if segment.size else 0.0
            is_silent = rms < self.silence_rms_threshold

            if segment.shape[0] < BIRDNET_WINDOW_SAMPLES:
                padded = np.zeros(BIRDNET_WINDOW_SAMPLES, dtype=np.float32)
                padded[: segment.shape[0]] = segment
                chunk = padded
            else:
                chunk = segment

            win_start = round(offset_sec + (start / float(BIRDNET_SAMPLE_RATE)), 4)
            win_end = round(
                min(max_end_sec, offset_sec + (end / float(BIRDNET_SAMPLE_RATE))),
                4,
            )
            if win_end < win_start:
                win_end = win_start

            chunks.append(chunk)
            meta.append((win_idx, win_start, win_end, is_silent))
            win_idx += 1

            if end >= total_samples:
                break
            start += step_samples

        return chunks, meta

    def infer_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = BIRDNET_SAMPLE_RATE,
        *,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        sensitivity: float | None = None,
        overlap_sec: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        recording_date: date | None = None,
        apply_geo_filter: bool = True,
        geo_threshold: float | None = None,
        include_non_species: bool = False,
        offset_sec: float = 0.0,
        clip_duration_sec: float | None = None,
        segment_index: int | None = None,
    ) -> BirdNetInferenceOutput:
        """Run BirdNET V2.4 over an audio waveform (resampled cleanly to 48 kHz)."""
        self.load()
        wav_48k = self._prepare_waveform(waveform, sample_rate)

        conf_thresh = (
            self.default_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        k = self.default_top_k if top_k is None else top_k
        sens = self.default_sensitivity if sensitivity is None else sensitivity
        overlap = self.default_overlap_sec if overlap_sec is None else overlap_sec
        meta_thresh = self.default_meta_threshold if geo_threshold is None else geo_threshold

        actual_duration = (
            clip_duration_sec
            if clip_duration_sec is not None
            else round(wav_48k.shape[0] / float(BIRDNET_SAMPLE_RATE), 4)
        )

        warnings: list[str] = []
        if sample_rate < BIRDNET_SAMPLE_RATE:
            warnings.append(
                f"Input audio sample rate ({sample_rate} Hz) is below BirdNET's native "
                f"{BIRDNET_SAMPLE_RATE} Hz; high-frequency bird vocalizations above "
                f"{sample_rate // 2} Hz cannot be recovered by resampling."
            )

        if (latitude is None) != (longitude is None):
            raise InvalidMediaError(
                "Both latitude and longitude must be provided together for BirdNET geographic filtering."
            )

        geo_scores: np.ndarray | None = None
        geo_week: int | None = None
        geo_used = False
        if latitude is not None and longitude is not None:
            if self.meta_model_exists():
                geo_scores, geo_week = self._predict_geo_occurrences(
                    latitude, longitude, recording_date
                )
                geo_used = True
            else:
                warnings.append(
                    "Latitude/longitude provided, but BirdNET meta-model.tflite is unavailable; "
                    "running acoustic-only species scoring."
                )

        chunks, chunk_meta = self._slice_windows(
            wav_48k,
            overlap_sec=overlap,
            offset_sec=offset_sec,
            actual_duration_sec=actual_duration,
        )

        active_indices = [idx for idx, (_, _, _, is_silent) in enumerate(chunk_meta) if not is_silent]
        silent_skipped = len(chunk_meta) - len(active_indices)
        if not active_indices:
            warnings.append(
                "All audio windows were below the silence RMS threshold; no BirdNET predictions emitted."
            )
            return BirdNetInferenceOutput(
                predictions=[],
                latency_ms=0.0,
                chunks_processed=0,
                silent_chunks_skipped=silent_skipped,
                overlap_sec=overlap,
                geo_filter_applied=bool(geo_used and apply_geo_filter),
                geo_week=geo_week,
                window_diagnostics=[
                    BirdNetWindowDiagnostics(
                        window_index=w_idx,
                        start_sec=w_start,
                        end_sec=w_end,
                        is_silent=True,
                    )
                    for w_idx, w_start, w_end, _ in chunk_meta
                ],
                warnings=warnings,
            )

        batch = np.stack([chunks[idx] for idx in active_indices], axis=0).astype(np.float32)

        with self._infer_lock:
            self._audio_interpreter.resize_tensor_input(
                self._audio_input_index,
                [int(batch.shape[0]), BIRDNET_WINDOW_SAMPLES],
                strict=True,
            )
            self._audio_interpreter.allocate_tensors()
            self._audio_interpreter.set_tensor(self._audio_input_index, batch)

            t0 = time.perf_counter()
            self._audio_interpreter.invoke()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            logits = np.array(
                self._audio_interpreter.get_tensor(self._audio_output_index), copy=True
            )

        confidences = flat_sigmoid(logits, sensitivity=sens)
        active_row_map = {chunk_idx: batch_row for batch_row, chunk_idx in enumerate(active_indices)}

        predictions: list[AcousticPrediction] = []
        diagnostics: list[BirdNetWindowDiagnostics] = []
        best_uncertain: tuple[float, BirdNetLabel, float, float, float | None] | None = None

        for chunk_idx, (w_idx, w_start, w_end, is_silent) in enumerate(chunk_meta):
            if is_silent:
                diagnostics.append(
                    BirdNetWindowDiagnostics(
                        window_index=w_idx,
                        start_sec=w_start,
                        end_sec=w_end,
                        is_silent=True,
                    )
                )
                continue

            row_scores = confidences[active_row_map[chunk_idx]]
            ranked_indices = np.argsort(row_scores)[::-1]

            top_idx = int(ranked_indices[0])
            top_score = float(row_scores[top_idx])
            top_label = self._labels[top_idx]
            diagnostics.append(
                BirdNetWindowDiagnostics(
                    window_index=w_idx,
                    start_sec=w_start,
                    end_sec=w_end,
                    is_silent=False,
                    top_raw_label=top_label.raw_label,
                    top_raw_confidence=round(top_score, 4),
                )
            )

            top_geo_prob = float(geo_scores[top_idx]) if geo_scores is not None else None
            if top_label.is_species and (
                best_uncertain is None or top_score > best_uncertain[0]
            ):
                best_uncertain = (top_score, top_label, w_start, w_end, top_geo_prob)

            emitted_for_window = 0
            for raw_cls_idx in ranked_indices:
                cls_idx = int(raw_cls_idx)
                score = float(row_scores[cls_idx])
                if score < conf_thresh:
                    break

                label_entry = self._labels[cls_idx]
                if not label_entry.is_species and not include_non_species:
                    continue

                geo_prob: float | None = (
                    round(float(geo_scores[cls_idx]), 4) if geo_scores is not None else None
                )
                if (
                    geo_prob is not None
                    and apply_geo_filter
                    and label_entry.is_species
                    and geo_prob < meta_thresh
                ):
                    continue

                meta: dict[str, Any] = {
                    "window_index": w_idx,
                    "start_sec": w_start,
                    "end_sec": w_end,
                    "class_index": cls_idx,
                    "raw_birdnet_label": label_entry.raw_label,
                    "common_name": label_entry.common_name,
                    "scientific_name": label_entry.scientific_name,
                    "is_species": label_entry.is_species,
                    "canonical_concept": "bird" if label_entry.is_species else None,
                    "taxonomy": "birdnet_v2_4",
                    "model_version": BIRDNET_MODEL_VERSION,
                    "sample_rate_hz": BIRDNET_SAMPLE_RATE,
                    "window_sec": BIRDNET_WINDOW_SEC,
                    "inference_latency_ms": latency_ms,
                }
                if segment_index is not None:
                    meta["segment_index"] = segment_index
                if geo_prob is not None:
                    meta["geo_occurrence_score"] = geo_prob
                    meta["geo_week"] = geo_week
                    meta["geo_filter_applied"] = apply_geo_filter
                    if geo_prob < meta_thresh:
                        meta["geo_plausibility"] = "unlikely_for_location_or_date"
                    else:
                        meta["geo_plausibility"] = "plausible_for_location_or_date"

                predictions.append(
                    AcousticPrediction(
                        label=label_entry.common_name,
                        species=label_entry.scientific_name,
                        confidence=round(score, 4),
                        model_name=self.adapter_name,
                        metadata=meta,
                    )
                )
                emitted_for_window += 1
                if emitted_for_window >= k:
                    break

        uncertain_top_candidate: dict[str, Any] | None = None
        if not predictions:
            if best_uncertain is not None:
                score, top_lbl, w_start, w_end, top_geo_prob = best_uncertain
                uncertain_top_candidate = {
                    "common_name": top_lbl.common_name,
                    "scientific_name": top_lbl.scientific_name,
                    "raw_label": top_lbl.raw_label,
                    "confidence": round(score, 4),
                    "start_sec": w_start,
                    "end_sec": w_end,
                    "geo_occurrence_score": round(top_geo_prob, 4) if top_geo_prob is not None else None,
                    "status": "uncertain_or_filtered",
                }
            warnings.append(
                f"No BirdNET species predictions met confidence threshold >= {conf_thresh:.2f}"
                + (
                    f" and geographic filter >= {meta_thresh:.2f}"
                    if geo_used and apply_geo_filter
                    else ""
                )
                + "; returning empty confirmed predictions without guessing a species."
            )

        return BirdNetInferenceOutput(
            predictions=predictions,
            latency_ms=latency_ms,
            chunks_processed=len(active_indices),
            silent_chunks_skipped=silent_skipped,
            overlap_sec=overlap,
            geo_filter_applied=bool(geo_used and apply_geo_filter),
            geo_week=geo_week,
            uncertain_top_candidate=uncertain_top_candidate,
            window_diagnostics=diagnostics,
            warnings=warnings,
        )

    def classify_segment(
        self,
        segment_audio: np.ndarray,
        sample_rate: int,
        features: AcousticFeatures,
        context: dict[str, Any] | None = None,
    ) -> list[AcousticPrediction]:
        """Classify a non-silent segment (preferring native/48 kHz waveform when supplied in context)."""
        if features.is_silent:
            return []

        ctx = context or {}
        wav = ctx.get("birdnet_waveform", segment_audio)
        sr = int(ctx.get("birdnet_sample_rate", sample_rate))
        offset_sec = float(ctx.get("start_sec", 0.0))
        end_sec = ctx.get("end_sec")
        clip_duration = (
            max(0.0, float(end_sec) - offset_sec) if end_sec is not None else features.duration_sec
        )

        output = self.infer_waveform(
            wav,
            sample_rate=sr,
            confidence_threshold=ctx.get("confidence_threshold"),
            top_k=ctx.get("top_k"),
            latitude=ctx.get("latitude"),
            longitude=ctx.get("longitude"),
            recording_date=ctx.get("recording_date"),
            apply_geo_filter=bool(ctx.get("apply_geo_filter", True)),
            overlap_sec=ctx.get("overlap_sec"),
            offset_sec=offset_sec,
            clip_duration_sec=clip_duration,
            segment_index=ctx.get("segment_index"),
        )
        return output.predictions


_classifier_cache_lock = threading.Lock()
_classifier_cache: dict[tuple[Path, Path, Path | None, float, int, float, float, float, float], BirdNetClassifier] = {}


def get_birdnet_classifier(settings: Settings | None = None) -> BirdNetClassifier:
    """Return a cached BirdNetClassifier instance configured from application settings."""
    from backend.core.config import get_settings

    cfg = settings or get_settings()
    key = (
        cfg.birdnet_model_path.resolve(),
        cfg.birdnet_labels_path.resolve(),
        cfg.birdnet_meta_model_path.resolve() if cfg.birdnet_meta_model_path else None,
        cfg.birdnet_confidence_threshold,
        cfg.birdnet_top_k,
        cfg.birdnet_sensitivity,
        cfg.birdnet_meta_threshold,
        cfg.birdnet_overlap_sec,
        cfg.audio_silence_rms_threshold,
    )
    with _classifier_cache_lock:
        classifier = _classifier_cache.get(key)
        if classifier is None:
            classifier = BirdNetClassifier(
                model_path=cfg.birdnet_model_path,
                labels_path=cfg.birdnet_labels_path,
                meta_model_path=cfg.birdnet_meta_model_path,
                default_confidence_threshold=cfg.birdnet_confidence_threshold,
                default_top_k=cfg.birdnet_top_k,
                default_sensitivity=cfg.birdnet_sensitivity,
                default_meta_threshold=cfg.birdnet_meta_threshold,
                default_overlap_sec=cfg.birdnet_overlap_sec,
                silence_rms_threshold=cfg.audio_silence_rms_threshold,
            )
            _classifier_cache[key] = classifier
        return classifier
