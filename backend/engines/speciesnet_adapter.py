"""Offline Google SpeciesNet wildlife recognition adapter and persistent worker bridge."""

from __future__ import annotations

import atexit
import json
import logging
import os
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from backend.core.config import PROJECT_ROOT, Settings, get_settings
from backend.core.exceptions import (
    InferenceError,
    ModelNotFoundError,
    UnsupportedDeviceError,
)
from backend.engines.species_adapter import SpeciesClassifierAdapter, SpeciesPrediction
from backend.schemas.detection import BoundingBox, DetectionEvent, Modality
from backend.schemas.wildlife import SpeciesCandidate, WildlifeDetection, WildlifeModelStatus

logger = logging.getLogger("wildsense.engines.speciesnet")

_WORKER_SCRIPT = Path(__file__).resolve().with_name("speciesnet_worker.py")

_COARSE_KEYWORDS = frozenset({"blank", "animal", "vehicle", "no cv result", "unknown"})


@dataclass(frozen=True, slots=True)
class ParsedTaxon:
    """Structured taxonomic breakdown of a 7-part SpeciesNet label string."""

    raw_label: str
    common_name: str | None
    scientific_name: str | None
    taxon_rank: Literal[
        "species",
        "genus",
        "family",
        "order",
        "class",
        "coarse_category",
        "blank",
        "unknown",
    ]
    is_confirmed_species: bool
    is_uncertain_or_unknown: bool


def parse_speciesnet_taxonomy(raw_label: str | None) -> ParsedTaxon:
    """Parse `<uuid>;<class>;<order>;<family>;<genus>;<species>;<common_name>` safely."""
    if not raw_label or not raw_label.strip():
        return ParsedTaxon(
            raw_label=raw_label or "",
            common_name=None,
            scientific_name=None,
            taxon_rank="unknown",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )

    parts = [part.strip() for part in raw_label.split(";")]
    while len(parts) < 7:
        parts.append("")

    _uuid, cls_name, order_name, family_name, genus, species_ep, common = parts[:7]
    common_clean = common or None
    low_common = (common or "").lower()

    if low_common == "blank":
        return ParsedTaxon(
            raw_label=raw_label,
            common_name="blank",
            scientific_name=None,
            taxon_rank="blank",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )

    if "no cv result" in raw_label.lower() or low_common == "unknown":
        return ParsedTaxon(
            raw_label=raw_label,
            common_name="unknown",
            scientific_name=None,
            taxon_rank="unknown",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )

    if low_common in {"animal", "vehicle"} and not any(
        (cls_name, order_name, family_name, genus, species_ep)
    ):
        return ParsedTaxon(
            raw_label=raw_label,
            common_name=common_clean,
            scientific_name=None,
            taxon_rank="coarse_category",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )

    if genus and species_ep and genus.lower() not in _COARSE_KEYWORDS and species_ep.lower() not in _COARSE_KEYWORDS:
        sci_name = f"{genus.capitalize()} {species_ep.lower()}"
        return ParsedTaxon(
            raw_label=raw_label,
            common_name=common_clean,
            scientific_name=sci_name,
            taxon_rank="species",
            is_confirmed_species=True,
            is_uncertain_or_unknown=False,
        )

    if genus:
        return ParsedTaxon(
            raw_label=raw_label,
            common_name=common_clean or genus.capitalize(),
            scientific_name=genus.capitalize(),
            taxon_rank="genus",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )
    if family_name:
        return ParsedTaxon(
            raw_label=raw_label,
            common_name=common_clean or f"{family_name.capitalize()} family",
            scientific_name=family_name.capitalize(),
            taxon_rank="family",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )
    if order_name:
        return ParsedTaxon(
            raw_label=raw_label,
            common_name=common_clean or order_name.capitalize(),
            scientific_name=order_name.capitalize(),
            taxon_rank="order",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )
    if cls_name:
        return ParsedTaxon(
            raw_label=raw_label,
            common_name=common_clean or cls_name.capitalize(),
            scientific_name=cls_name.capitalize(),
            taxon_rank="class",
            is_confirmed_species=False,
            is_uncertain_or_unknown=True,
        )

    return ParsedTaxon(
        raw_label=raw_label,
        common_name=common_clean,
        scientific_name=None,
        taxon_rank="coarse_category",
        is_confirmed_species=False,
        is_uncertain_or_unknown=True,
    )


def _detector_filename_from_info(detector_field: str) -> str:
    """Replicate SpeciesNet ModelInfo URL-to-filename conversion for local validation."""
    if detector_field.startswith("http://") or detector_field.startswith("https://"):
        return (
            detector_field.replace("://", "___")
            .replace("/", "_")
            .replace(":", "_")
        )
    return detector_field


@dataclass(slots=True)
class SpeciesNetRunResult:
    """Parsed detections, standardized DetectionEvents, latency, and provenance."""

    wildlife_detections: list[WildlifeDetection]
    detection_events: list[DetectionEvent]
    inference_latency_ms: float
    model_provenance: dict[str, Any]
    device_used: str


class SpeciesNetEngine:
    """Offline SpeciesNet engine using a persistent isolated worker process."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        model_path: Path,
        worker_python: Path,
        device: str = "auto",
        default_confidence_threshold: float = 0.20,
        default_top_k: int = 5,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.enabled = enabled
        self.model_path = Path(model_path)
        self.worker_python = Path(worker_python)
        self.requested_device = (device or "auto").strip().lower()
        self.default_confidence_threshold = default_confidence_threshold
        self.default_top_k = default_top_k
        self.project_root = project_root

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._worker_meta: dict[str, Any] = {}

    def _display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return str(path)

    def _inspect_local_assets(self) -> tuple[bool, str | None, str | None, str]:
        info_path = self.model_path / "info.json"
        if not self.model_path.is_dir() or not info_path.is_file():
            return (
                False,
                None,
                None,
                f"Local SpeciesNet model directory or info.json missing at '{self._display_path(self.model_path)}'.",
            )

        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, None, None, f"Invalid SpeciesNet info.json: {exc}"

        required_files = [
            info.get("classifier"),
            info.get("classifier_labels"),
            _detector_filename_from_info(str(info.get("detector", ""))),
            info.get("taxonomy"),
            info.get("geofence"),
        ]
        missing = [name for name in required_files if not name or not (self.model_path / str(name)).is_file()]
        if missing:
            return (
                False,
                info.get("version"),
                info.get("type"),
                f"Missing local SpeciesNet asset files in '{self._display_path(self.model_path)}': {', '.join(missing)}",
            )

        return True, info.get("version"), info.get("type"), "Local SpeciesNet model assets verified."

    def get_status(self) -> WildlifeModelStatus:
        """Inspect local SpeciesNet weights and isolated worker runtime availability."""
        display_model = self._display_path(self.model_path)
        display_py = self._display_path(self.worker_python) if self.worker_python.exists() else None
        assets_ok, version, model_type, asset_detail = self._inspect_local_assets()
        runtime_ok = self.worker_python.is_file() and _WORKER_SCRIPT.is_file()

        if not self.enabled:
            return WildlifeModelStatus(
                enabled=False,
                model_available=assets_ok,
                runtime_available=runtime_ok,
                status="disabled",
                model_version=version,
                model_type=model_type,
                model_path=display_model,
                device=self.requested_device,
                worker_python=display_py,
                detail="SpeciesNet wildlife recognition is disabled via SPECIESNET_ENABLED=false.",
            )

        if not assets_ok:
            return WildlifeModelStatus(
                enabled=True,
                model_available=False,
                runtime_available=runtime_ok,
                status="missing_model",
                model_version=version,
                model_type=model_type,
                model_path=display_model,
                device=self.requested_device,
                worker_python=display_py,
                detail=asset_detail,
            )

        if not runtime_ok:
            return WildlifeModelStatus(
                enabled=True,
                model_available=True,
                runtime_available=False,
                status="runtime_unavailable",
                model_version=version,
                model_type=model_type,
                model_path=display_model,
                device=self.requested_device,
                worker_python=display_py,
                detail=f"SpeciesNet isolated worker runtime not found at '{self._display_path(self.worker_python)}'.",
            )

        return WildlifeModelStatus(
            enabled=True,
            model_available=True,
            runtime_available=True,
            status="ready",
            model_version=version,
            model_type=model_type,
            model_path=display_model,
            device=self._worker_meta.get("classifier_device", self.requested_device),
            worker_python=display_py,
            detail=f"SpeciesNet v{version or 'unknown'} ({model_type or 'ensemble'}) + MegaDetector v5a ready offline.",
        )

    def _ensure_worker_locked(self) -> None:
        if not self.enabled:
            raise InferenceError("SpeciesNet wildlife recognition is disabled (SPECIESNET_ENABLED=false).")

        if self.requested_device not in {"auto", "cpu"} and not self.requested_device.startswith("cuda"):
            raise UnsupportedDeviceError(
                f"Unsupported SpeciesNet device '{self.requested_device}'. Allowed: auto, cpu, cuda."
            )

        assets_ok, _v, _t, asset_detail = self._inspect_local_assets()
        if not assets_ok:
            raise ModelNotFoundError(asset_detail)

        if not self.worker_python.is_file() or not _WORKER_SCRIPT.is_file():
            raise InferenceError(
                f"SpeciesNet worker runtime missing at '{self.worker_python}'."
            )

        if self._proc is not None and self._proc.poll() is None:
            return

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        self._proc = subprocess.Popen(
            [
                str(self.worker_python),
                str(_WORKER_SCRIPT),
                "--model-dir",
                str(self.model_path.resolve()),
                "--device",
                self.requested_device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            raise InferenceError(f"SpeciesNet worker failed to start: {stderr_out.strip()}")

        ready_payload = json.loads(ready_line)
        if not ready_payload.get("ready"):
            err = ready_payload.get("error", "Unknown initialization error")
            self.close()
            if "CUDA" in err:
                raise UnsupportedDeviceError(err)
            raise InferenceError(f"SpeciesNet worker initialization failed: {err}")

        self._worker_meta = dict(ready_payload.get("meta", {}))
        logger.info(
            "Started persistent SpeciesNet worker (version=%s, device=%s, load_ms=%s)",
            self._worker_meta.get("model_version"),
            self._worker_meta.get("classifier_device"),
            self._worker_meta.get("load_latency_ms"),
        )

    def warm_up(self) -> WildlifeModelStatus:
        """Start the persistent worker and verify offline model loading."""
        with self._lock:
            self._ensure_worker_locked()
        return self.get_status()

    def predict_image_file(
        self,
        image_path: Path,
        *,
        source_name: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        country: str | None = None,
        admin1_region: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> SpeciesNetRunResult:
        """Run MegaDetector + SpeciesNet offline on an image file."""
        conf_thresh = (
            self.default_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        resolved_top_k = self.default_top_k if top_k is None else top_k
        source = source_name or image_path.name

        req_payload = {
            "filepath": str(image_path.resolve()),
            "top_k": resolved_top_k,
            "detection_threshold": max(0.05, min(0.5, conf_thresh)),
            "country": country,
            "admin1_region": admin1_region,
            "latitude": latitude,
            "longitude": longitude,
        }

        with self._lock:
            self._ensure_worker_locked()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps(req_payload) + "\n")
            self._proc.stdin.flush()
            raw_resp = self._proc.stdout.readline().strip()
            if not raw_resp:
                # Worker exited unexpectedly; reset handle and surface clean error.
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                self._proc = None
                raise InferenceError(f"SpeciesNet worker terminated unexpectedly: {stderr_out.strip()}")

        resp = json.loads(raw_resp)
        if not resp.get("ok"):
            raise InferenceError(f"SpeciesNet inference error: {resp.get('error', 'unknown')}")

        latency_ms = float(resp.get("inference_latency_ms", 0.0))
        predictions = (resp.get("result") or {}).get("predictions") or []
        pred_entry = predictions[0] if predictions else {}
        if pred_entry.get("failures"):
            raise InferenceError(f"SpeciesNet reported internal failures: {pred_entry['failures']}")

        raw_dets = pred_entry.get("detections") or []
        wildlife_dets: list[WildlifeDetection] = []
        canonical_events: list[DetectionEvent] = []
        device_used = str(self._worker_meta.get("classifier_device", "cpu"))
        model_version = str(pred_entry.get("model_version") or self._worker_meta.get("model_version") or "4.0.3a")

        for idx, det in enumerate(raw_dets):
            det_conf = max(0.0, min(1.0, float(det.get("conf", 0.0))))
            if det_conf < conf_thresh:
                continue

            raw_bbox = det.get("bbox")
            bbox: BoundingBox | None = None
            if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
                # MegaDetector / SpeciesNet bbox format is [x_min, y_min, width, height] normalized.
                bx, by, bw, bh = [float(v) for v in raw_bbox]
                x_min = max(0.0, min(1.0, bx))
                y_min = max(0.0, min(1.0, by))
                x_max = max(x_min, min(1.0, bx + bw))
                y_max = max(y_min, min(1.0, by + bh))
                bbox = BoundingBox(
                    x_min=round(x_min, 5),
                    y_min=round(y_min, 5),
                    x_max=round(x_max, 5),
                    y_max=round(y_max, 5),
                    label=str(det.get("label", "animal")),
                    confidence=round(det_conf, 4),
                    normalized=True,
                )

            raw_cls = det.get("raw_classifications") or {}
            raw_classes = raw_cls.get("classes") or []
            raw_scores = raw_cls.get("scores") or []
            candidates: list[SpeciesCandidate] = []
            for cls_str, cls_score in list(zip(raw_classes, raw_scores))[:resolved_top_k]:
                parsed_c = parse_speciesnet_taxonomy(cls_str)
                candidates.append(
                    SpeciesCandidate(
                        raw_label=cls_str,
                        common_name=parsed_c.common_name,
                        scientific_name=parsed_c.scientific_name,
                        taxon_rank=parsed_c.taxon_rank,
                        confidence=round(max(0.0, min(1.0, float(cls_score))), 4),
                        is_confirmed_species=parsed_c.is_confirmed_species,
                    )
                )

            proc_cls = det.get("processed_classification") or {}
            proc_raw_label = proc_cls.get("class")
            proc_score = (
                round(max(0.0, min(1.0, float(proc_cls["score"]))), 4)
                if proc_cls.get("score") is not None
                else None
            )
            proc_source = proc_cls.get("source")

            if proc_raw_label:
                parsed_main = parse_speciesnet_taxonomy(proc_raw_label)
                final_conf = proc_score if proc_score is not None else det_conf
            elif candidates:
                top_c = candidates[0]
                parsed_main = parse_speciesnet_taxonomy(top_c.raw_label)
                final_conf = top_c.confidence
            else:
                parsed_main = ParsedTaxon(
                    raw_label=str(det.get("label", "animal")),
                    common_name=str(det.get("label", "animal")),
                    scientific_name=None,
                    taxon_rank="coarse_category",
                    is_confirmed_species=False,
                    is_uncertain_or_unknown=True,
                )
                final_conf = det_conf

            if final_conf < conf_thresh:
                uncertain = True
            else:
                uncertain = parsed_main.is_uncertain_or_unknown

            det_label = str(det.get("label", "animal"))
            if det_label.lower() in {"human", "vehicle"} and not parsed_main.is_confirmed_species:
                uncertain = False

            wildlife_dets.append(
                WildlifeDetection(
                    detection_index=idx,
                    category=str(det.get("category", "1")),
                    detector_label=det_label,
                    detector_confidence=round(det_conf, 4),
                    bounding_box=bbox,
                    common_name=parsed_main.common_name,
                    scientific_name=parsed_main.scientific_name,
                    taxon_rank=parsed_main.taxon_rank,
                    classification_confidence=proc_score if proc_score is not None else (candidates[0].confidence if candidates else None),
                    is_uncertain_or_unknown=uncertain,
                    top_k_candidates=candidates,
                    prediction_source=proc_source,
                    raw_classification=proc_raw_label,
                )
            )

            # Skip pure 'blank' entries when emitting wildlife DetectionEvents.
            if parsed_main.taxon_rank == "blank":
                continue

            event_label = parsed_main.common_name or det_label
            event_species = parsed_main.scientific_name if parsed_main.is_confirmed_species else None
            event_conf = proc_score if proc_score is not None else det_conf

            canonical_events.append(
                DetectionEvent(
                    modality=Modality.IMAGE,
                    label=event_label,
                    species=event_species,
                    confidence=round(event_conf, 4),
                    source=source,
                    count=1,
                    bounding_boxes=[bbox] if bbox is not None else [],
                    model_name=f"speciesnet-{model_version}",
                    metadata={
                        "detector": "MegaDetector v5a",
                        "detector_label": det_label,
                        "detector_confidence": round(det_conf, 4),
                        "taxon_rank": parsed_main.taxon_rank,
                        "scientific_name": parsed_main.scientific_name,
                        "common_name": parsed_main.common_name,
                        "is_confirmed_species": parsed_main.is_confirmed_species,
                        "is_uncertain_or_unknown": uncertain,
                        "prediction_source": proc_source,
                        "inference_latency_ms": latency_ms,
                        "top_k_candidates": [c.model_dump() for c in candidates],
                    },
                )
            )

        provenance = {
            "model_name": "speciesnet",
            "model_version": model_version,
            "model_type": self._worker_meta.get("model_type"),
            "detector": "MegaDetector v5a (md_v5a.0.1.pt)",
            "device": device_used,
            "offline_only": True,
            "model_path": self._display_path(self.model_path),
            "load_latency_ms": self._worker_meta.get("load_latency_ms"),
        }

        return SpeciesNetRunResult(
            wildlife_detections=wildlife_dets,
            detection_events=canonical_events,
            inference_latency_ms=latency_ms,
            model_provenance=provenance,
            device_used=device_used,
        )

    def close(self) -> None:
        """Terminate the persistent worker process cleanly."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("__QUIT__\n")
                proc.stdin.flush()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class SpeciesNetCropClassifierAdapter(SpeciesClassifierAdapter):
    """Adapter implementing SpeciesClassifierAdapter using a shared SpeciesNetEngine."""

    def __init__(self, engine: SpeciesNetEngine) -> None:
        self.engine = engine

    @property
    def adapter_name(self) -> str:
        return "speciesnet"

    def classify(
        self,
        crop_bgr: np.ndarray,
        coarse_label: str,
        context: dict[str, Any] | None = None,
    ) -> SpeciesPrediction | None:
        """Classify a cropped BGR region via SpeciesNet without fabricating unconfirmed species."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
        try:
            if not cv2.imwrite(str(tmp_path), crop_bgr):
                return None
            ctx = context or {}
            res = self.engine.predict_image_file(
                tmp_path,
                country=ctx.get("country"),
                admin1_region=ctx.get("admin1_region"),
                latitude=ctx.get("latitude"),
                longitude=ctx.get("longitude"),
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        for det in res.wildlife_detections:
            if det.scientific_name and det.taxon_rank == "species":
                conf = det.classification_confidence or det.detector_confidence
                return SpeciesPrediction(
                    species=det.scientific_name,
                    confidence=conf,
                    adapter_name=self.adapter_name,
                    metadata={
                        "common_name": det.common_name,
                        "taxon_rank": det.taxon_rank,
                        "prediction_source": det.prediction_source,
                    },
                )
        return None


_speciesnet_lock = threading.Lock()
_speciesnet_cache: dict[tuple[bool, Path, Path, str, float, int], SpeciesNetEngine] = {}


def get_speciesnet_engine(settings: Settings | None = None) -> SpeciesNetEngine:
    """Return a cached SpeciesNetEngine singleton for the active settings."""
    cfg = settings or get_settings()
    key = (
        cfg.speciesnet_enabled,
        cfg.speciesnet_model_path.resolve(),
        cfg.speciesnet_python_path.resolve(),
        cfg.speciesnet_device,
        cfg.speciesnet_confidence_threshold,
        cfg.speciesnet_top_k,
    )
    with _speciesnet_lock:
        engine = _speciesnet_cache.get(key)
        if engine is None:
            engine = SpeciesNetEngine(
                enabled=cfg.speciesnet_enabled,
                model_path=cfg.speciesnet_model_path,
                worker_python=cfg.speciesnet_python_path,
                device=cfg.speciesnet_device,
                default_confidence_threshold=cfg.speciesnet_confidence_threshold,
                default_top_k=cfg.speciesnet_top_k,
                project_root=cfg.project_root,
            )
            _speciesnet_cache[key] = engine
            atexit.register(engine.close)
        return engine
