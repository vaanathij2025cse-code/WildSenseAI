"""Ultralytics YOLO11 nano object detection engine with singleton reuse."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    ModelNotFoundError,
    UnsupportedDeviceError,
)
from backend.schemas.detection import BoundingBox, DetectionEvent, Modality

logger = logging.getLogger("wildsense.engines.yolo")


def resolve_device(requested_device: str) -> str:
    """Resolve 'auto', 'cpu', or CUDA/MPS device strings against hardware availability."""
    cleaned = (requested_device or "auto").strip().lower()

    if cleaned == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    if cleaned == "cpu":
        return "cpu"

    if cleaned == "cuda" or cleaned.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise UnsupportedDeviceError(
                f"Device '{requested_device}' requested, but CUDA is not available on this host."
            )
        if ":" in cleaned:
            index = int(cleaned.split(":", 1)[1])
            if index < 0 or index >= torch.cuda.device_count():
                raise UnsupportedDeviceError(
                    f"CUDA device index {index} out of range (count={torch.cuda.device_count()})."
                )
        return cleaned

    if cleaned == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise UnsupportedDeviceError("MPS device requested, but MPS is not available.")
        return "mps"

    raise UnsupportedDeviceError(f"Unsupported inference device specification: '{requested_device}'")


class YoloDetectionEngine:
    """Thread-safe wrapper around Ultralytics YOLO11 weights loaded once from disk."""

    def __init__(
        self,
        weights_path: Path,
        device: str = "auto",
        default_confidence: float = 0.25,
        default_iou: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.requested_device = device
        self.device = resolve_device(device)
        self.default_confidence = default_confidence
        self.default_iou = default_iou
        self.imgsz = imgsz
        self.model_name = self.weights_path.stem or "yolo11n"

        self._model: Any = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True once the underlying YOLO model has been loaded into memory."""
        return self._model is not None

    def load(self) -> Any:
        """Load local YOLO weights once in a thread-safe manner for offline inference."""
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            if not self.weights_path.is_file():
                raise ModelNotFoundError(
                    f"Local YOLO weights not found at '{self.weights_path}'. "
                    "Download or place yolo11n.pt locally for offline execution."
                )

            try:
                from ultralytics import YOLO

                logger.info(
                    "Loading YOLO model from '%s' on device '%s'",
                    self.weights_path,
                    self.device,
                )
                model = YOLO(str(self.weights_path))
                self._model = model
                return self._model
            except Exception as exc:  # pragma: no cover - defensive guard
                raise InferenceError(f"Failed to load YOLO model: {exc}") from exc

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        source: str,
        modality: Modality = Modality.IMAGE,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[DetectionEvent]:
        """Run object detection on a BGR OpenCV frame and emit DetectionEvent records."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise InferenceError("Cannot run inference on an empty image frame.")

        conf = self.default_confidence if confidence_threshold is None else confidence_threshold
        iou = self.default_iou if iou_threshold is None else iou_threshold
        model = self.load()

        try:
            with self._infer_lock:
                results = model.predict(
                    source=frame_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:
            raise InferenceError(f"YOLO inference failed: {exc}") from exc

        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        height, width = frame_bgr.shape[:2]
        names = getattr(result, "names", None) or getattr(model, "names", {})
        events: list[DetectionEvent] = []

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for raw_xyxy, raw_conf, raw_cls in zip(xyxy_list, conf_list, cls_list):
            cls_id = int(raw_cls)
            label = str(names.get(cls_id, f"class_{cls_id}")) if isinstance(names, dict) else str(cls_id)
            score = max(0.0, min(1.0, float(raw_conf)))

            x1, y1, x2, y2 = [float(coord) for coord in raw_xyxy]
            norm_box = BoundingBox(
                x_min=max(0.0, min(1.0, x1 / width)),
                y_min=max(0.0, min(1.0, y1 / height)),
                x_max=max(0.0, min(1.0, x2 / width)),
                y_max=max(0.0, min(1.0, y2 / height)),
                label=label,
                confidence=round(score, 4),
                normalized=True,
            )

            metadata: dict[str, Any] = {
                "class_id": cls_id,
                "bbox_xyxy_px": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "device": self.device,
                "coarse_label_source": "yolo11_pretrained",
            }
            if extra_metadata:
                metadata.update(extra_metadata)

            events.append(
                DetectionEvent(
                    modality=modality,
                    label=label,
                    species=None,  # Left None unless a dedicated SpeciesClassifierAdapter populates it.
                    confidence=round(score, 4),
                    source=source,
                    count=1,
                    bounding_boxes=[norm_box],
                    model_name=self.model_name,
                    metadata=metadata,
                )
            )

        return events


_engine_cache_lock = threading.Lock()
_engine_cache: dict[tuple[Path, str, int], YoloDetectionEngine] = {}


def get_yolo_engine(settings: Settings | None = None) -> YoloDetectionEngine:
    """Return a cached YoloDetectionEngine singleton for the configured model & device."""
    cfg = settings or get_settings()
    resolved_device = resolve_device(cfg.cv_device)
    cache_key = (cfg.yolo_model_path.resolve(), resolved_device, cfg.cv_imgsz)

    with _engine_cache_lock:
        engine = _engine_cache.get(cache_key)
        if engine is None:
            engine = YoloDetectionEngine(
                weights_path=cfg.yolo_model_path,
                device=resolved_device,
                default_confidence=cfg.cv_confidence_threshold,
                default_iou=cfg.cv_iou_threshold,
                imgsz=cfg.cv_imgsz,
            )
            _engine_cache[cache_key] = engine
        return engine
