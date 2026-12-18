"""Pretrained Google YAMNet TFLite adapter implementing AcousticClassifierProtocol."""

from __future__ import annotations

import csv
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from backend.core.exceptions import InferenceError, ModelNotFoundError
from backend.engines.acoustic_engine import AcousticClassifierAdapter, AcousticPrediction
from backend.schemas.audio import AcousticFeatures

logger = logging.getLogger("wildsense.engines.yamnet")

YAMNET_SAMPLE_RATE = 16000
YAMNET_WINDOW_SEC = 0.96
YAMNET_HOP_SEC = 0.48


@dataclass(slots=True)
class YamnetInferenceOutput:
    """Raw YAMNet window predictions, 1024-D embeddings, and inference latency."""

    predictions: list[AcousticPrediction]
    embeddings: np.ndarray
    latency_ms: float


def load_yamnet_class_map(class_map_path: Path) -> dict[int, str]:
    """Load the official 521-class AudioSet index -> display_name mapping CSV."""
    if not class_map_path.is_file():
        raise ModelNotFoundError(
            f"YAMNet class map CSV not found at '{class_map_path}'. "
            "Automatic downloads are disabled for offline execution."
        )

    mapping: dict[int, str] = {}
    try:
        with class_map_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                idx = int(row["index"])
                display_name = str(row["display_name"]).strip()
                if display_name:
                    mapping[idx] = display_name
    except Exception as exc:
        raise InferenceError(f"Failed to parse YAMNet class map '{class_map_path}': {exc}") from exc

    if not mapping:
        raise InferenceError(f"YAMNet class map '{class_map_path}' is empty.")
    return mapping


class YamnetAudioClassifier(AcousticClassifierAdapter):
    """Offline CPU inference adapter for Google's pretrained YAMNet TFLite model."""

    def __init__(
        self,
        model_path: Path,
        class_map_path: Path,
        *,
        default_confidence_threshold: float = 0.20,
        default_top_k: int = 3,
        ignore_silence_label: bool = True,
    ) -> None:
        self._model_path = Path(model_path)
        self._class_map_path = Path(class_map_path)
        self.default_confidence_threshold = default_confidence_threshold
        self.default_top_k = default_top_k
        self.ignore_silence_label = ignore_silence_label

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._interpreter: Any = None
        self._input_index: int = 0
        self._scores_index: int = 0
        self._embeddings_index: int | None = None
        self._class_names: dict[int, str] = {}

    @property
    def adapter_name(self) -> str:
        return "yamnet-tflite"

    @property
    def runtime_name(self) -> str:
        return "ai-edge-litert"

    @property
    def supports_species(self) -> bool:
        # AudioSet/YAMNet emits general sound categories (e.g. Bird, Frog, Rain), not taxonomic species.
        return False

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def class_map_path(self) -> Path:
        return self._class_map_path

    @property
    def class_count(self) -> int | None:
        return len(self._class_names) if self._class_names else None

    @property
    def is_loaded(self) -> bool:
        return self._interpreter is not None

    def assets_exist(self) -> bool:
        """Return True when both local TFLite weights and class map CSV exist on disk."""
        return self._model_path.is_file() and self._class_map_path.is_file()

    def load(self) -> None:
        """Load local YAMNet TFLite interpreter and class map once in a thread-safe manner."""
        if self._interpreter is not None:
            return

        with self._load_lock:
            if self._interpreter is not None:
                return

            if not self._model_path.is_file():
                raise ModelNotFoundError(
                    f"YAMNet TFLite weights not found at '{self._model_path}'. "
                    "Automatic downloads are disabled for offline execution."
                )
            class_names = load_yamnet_class_map(self._class_map_path)

            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as exc:
                raise InferenceError(
                    "YAMNet runtime 'ai-edge-litert' is not installed in the active environment."
                ) from exc

            try:
                interpreter = Interpreter(model_path=str(self._model_path))
                input_details = interpreter.get_input_details()
                output_details = interpreter.get_output_details()

                if not input_details:
                    raise InferenceError("YAMNet TFLite model exposes no input tensors.")

                input_index = int(input_details[0]["index"])
                scores_index: int | None = None
                embeddings_index: int | None = None
                num_classes = len(class_names)

                for detail in output_details:
                    shape = [int(dim) for dim in detail.get("shape", ())]
                    if shape and shape[-1] == num_classes:
                        scores_index = int(detail["index"])
                    elif shape and shape[-1] == 1024:
                        embeddings_index = int(detail["index"])

                if scores_index is None:
                    scores_index = int(output_details[0]["index"])

                self._class_names = class_names
                self._input_index = input_index
                self._scores_index = scores_index
                self._embeddings_index = embeddings_index
                self._interpreter = interpreter
                logger.info(
                    "Loaded YAMNet TFLite model from '%s' (%d classes)",
                    self._model_path,
                    len(class_names),
                )
            except (ModelNotFoundError, InferenceError):
                raise
            except Exception as exc:
                raise InferenceError(f"Failed to initialize YAMNet TFLite interpreter: {exc}") from exc

    def _prepare_waveform(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convert audio to 16 kHz mono float32 in [-1.0, 1.0] as required by YAMNet."""
        if waveform.size == 0:
            raise InferenceError("Cannot run YAMNet inference on an empty waveform.")

        mono = (
            np.mean(waveform, axis=1, dtype=np.float32)
            if waveform.ndim == 2
            else waveform.reshape(-1).astype(np.float32, copy=False)
        )
        if sample_rate != YAMNET_SAMPLE_RATE:
            mono = librosa.resample(
                mono, orig_sr=sample_rate, target_sr=YAMNET_SAMPLE_RATE
            ).astype(np.float32, copy=False)

        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)

    def infer_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = YAMNET_SAMPLE_RATE,
        *,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        offset_sec: float = 0.0,
        clip_duration_sec: float | None = None,
        segment_index: int | None = None,
    ) -> YamnetInferenceOutput:
        """Run YAMNet over a 16 kHz mono waveform and emit timestamped predictions & embeddings."""
        self.load()
        wav = self._prepare_waveform(waveform, sample_rate)

        conf_thresh = (
            self.default_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        k = self.default_top_k if top_k is None else top_k
        actual_duration = (
            clip_duration_sec
            if clip_duration_sec is not None
            else round(wav.shape[0] / float(YAMNET_SAMPLE_RATE), 4)
        )
        max_end_sec = offset_sec + actual_duration

        with self._infer_lock:
            self._interpreter.resize_tensor_input(
                self._input_index, [int(wav.shape[0])], strict=True
            )
            self._interpreter.allocate_tensors()
            self._interpreter.set_tensor(self._input_index, wav)

            t0 = time.perf_counter()
            self._interpreter.invoke()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            scores = np.array(self._interpreter.get_tensor(self._scores_index), copy=True)
            embeddings = (
                np.array(self._interpreter.get_tensor(self._embeddings_index), copy=True)
                if self._embeddings_index is not None
                else np.empty((scores.shape[0], 0), dtype=np.float32)
            )

        predictions: list[AcousticPrediction] = []
        embedding_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.shape[1] > 0 else None

        for win_idx in range(int(scores.shape[0])):
            row_scores = scores[win_idx]
            ranked_indices = np.argsort(row_scores)[::-1]

            win_start = round(offset_sec + win_idx * YAMNET_HOP_SEC, 4)
            win_end = round(min(max_end_sec, offset_sec + win_idx * YAMNET_HOP_SEC + YAMNET_WINDOW_SEC), 4)
            if win_end < win_start:
                win_end = win_start

            emitted_for_window = 0
            for raw_cls_idx in ranked_indices:
                cls_idx = int(raw_cls_idx)
                score = float(row_scores[cls_idx])
                if score < conf_thresh:
                    break

                label = self._class_names.get(cls_idx, f"class_{cls_idx}")
                if self.ignore_silence_label and label.lower() == "silence":
                    continue

                meta: dict[str, Any] = {
                    "window_index": win_idx,
                    "start_sec": win_start,
                    "end_sec": win_end,
                    "class_index": cls_idx,
                    "taxonomy": "audioset_yamnet",
                    "inference_latency_ms": latency_ms,
                }
                if segment_index is not None:
                    meta["segment_index"] = segment_index
                if embedding_dim is not None:
                    meta["embedding_dim"] = embedding_dim

                predictions.append(
                    AcousticPrediction(
                        label=label,
                        species=None,  # AudioSet labels are acoustic event classes, not wildlife species.
                        confidence=round(score, 4),
                        model_name=self.adapter_name,
                        metadata=meta,
                    )
                )
                emitted_for_window += 1
                if emitted_for_window >= k:
                    break

        return YamnetInferenceOutput(
            predictions=predictions,
            embeddings=embeddings,
            latency_ms=latency_ms,
        )

    def classify_segment(
        self,
        segment_audio: np.ndarray,
        sample_rate: int,
        features: AcousticFeatures,
        context: dict[str, Any] | None = None,
    ) -> list[AcousticPrediction]:
        """Classify a non-silent audio segment using YAMNet 0.96s / 0.48s windows."""
        if features.is_silent:
            return []

        ctx = context or {}
        offset_sec = float(ctx.get("start_sec", 0.0))
        end_sec = ctx.get("end_sec")
        clip_duration = (
            max(0.0, float(end_sec) - offset_sec) if end_sec is not None else features.duration_sec
        )

        output = self.infer_waveform(
            segment_audio,
            sample_rate=sample_rate,
            confidence_threshold=ctx.get("confidence_threshold"),
            top_k=ctx.get("top_k"),
            offset_sec=offset_sec,
            clip_duration_sec=clip_duration,
            segment_index=ctx.get("segment_index"),
        )
        return output.predictions
