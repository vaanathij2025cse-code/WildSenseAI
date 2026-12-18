"""Tests for WildSense AI Phase 2 computer vision engine and routes."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi import HTTPException, UploadFile

from backend.api.routes.vision import analyze_image, analyze_video
from backend.core.config import PROJECT_ROOT, Settings
from backend.core.exceptions import InvalidMediaError, ModelNotFoundError, UnsupportedDeviceError
from backend.engines.species_adapter import SpeciesClassifierAdapter, SpeciesPrediction
from backend.engines.tracker import SimpleIOUTracker
from backend.engines.yolo_engine import YoloDetectionEngine, get_yolo_engine, resolve_device
from backend.preprocessing.vision import decode_image_bytes, draw_detections
from backend.schemas.detection import BoundingBox, DetectionEvent, Modality
from backend.services.vision_service import VisionService

SAMPLE_IMAGE = PROJECT_ROOT / "sample_inputs" / "sample_bus.jpg"
LOCAL_WEIGHTS = PROJECT_ROOT / "models" / "yolo11n.pt"


class _StubSpeciesAdapter(SpeciesClassifierAdapter):
    @property
    def adapter_name(self) -> str:
        return "stub-species-adapter"

    def classify(
        self,
        crop_bgr: np.ndarray,
        coarse_label: str,
        context: dict | None = None,
    ) -> SpeciesPrediction | None:
        if coarse_label == "person":
            return SpeciesPrediction(
                species="Homo sapiens",
                confidence=0.88,
                adapter_name=self.adapter_name,
            )
        return None


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (40, 120, 80)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_decode_image_bytes_validates_formats_and_corrupt_data() -> None:
    """JPG, JPEG, and PNG decode cleanly; unsupported or corrupt files fail."""
    png_bytes = _make_png_bytes()
    decoded = decode_image_bytes(png_bytes, filename="frame.PNG")
    assert decoded.shape == (64, 64, 3)

    with pytest.raises(InvalidMediaError):
        decode_image_bytes(png_bytes, filename="frame.bmp")

    with pytest.raises(InvalidMediaError):
        decode_image_bytes(b"", filename="empty.jpg")

    with pytest.raises(InvalidMediaError):
        decode_image_bytes(b"not-a-jpeg", filename="corrupt.jpeg")

    with pytest.raises(InvalidMediaError):
        decode_image_bytes(b"\xff\xd8\xff\x00\x01corrupt", filename="broken.jpg")


def test_simple_iou_tracker_tracks_across_frames() -> None:
    """Tracker preserves track IDs across overlapping detections of the same label."""
    tracker = SimpleIOUTracker(iou_threshold=0.3, max_age=2)

    frame0 = [
        DetectionEvent(
            modality=Modality.VIDEO,
            label="person",
            confidence=0.9,
            source="clip.mp4",
            bounding_boxes=[BoundingBox(x_min=0.1, y_min=0.1, x_max=0.3, y_max=0.4)],
            model_name="yolo11n",
        )
    ]
    frame1 = [
        DetectionEvent(
            modality=Modality.VIDEO,
            label="person",
            confidence=0.85,
            source="clip.mp4",
            bounding_boxes=[BoundingBox(x_min=0.12, y_min=0.11, x_max=0.32, y_max=0.41)],
            model_name="yolo11n",
        ),
        DetectionEvent(
            modality=Modality.VIDEO,
            label="bus",
            confidence=0.8,
            source="clip.mp4",
            bounding_boxes=[BoundingBox(x_min=0.5, y_min=0.2, x_max=0.9, y_max=0.8)],
            model_name="yolo11n",
        ),
    ]

    tracker.update(0, frame0)
    tracker.update(1, frame1)

    assert frame0[0].metadata["track_id"] == 1
    assert frame1[0].metadata["track_id"] == 1
    assert frame1[1].metadata["track_id"] == 2

    summaries = tracker.summaries()
    assert len(summaries) == 2
    assert summaries[0].frame_hits == 2
    assert summaries[1].frame_hits == 1


def test_missing_weights_and_unavailable_device_raise_domain_errors(tmp_path: Path) -> None:
    """Offline missing weights and invalid device strings must fail with explicit errors."""
    missing_engine = YoloDetectionEngine(weights_path=tmp_path / "missing.pt", device="cpu")
    with pytest.raises(ModelNotFoundError):
        missing_engine.load()

    if not torch.cuda.is_available():
        with pytest.raises(UnsupportedDeviceError):
            resolve_device("cuda")


def test_yolo_singleton_reuse_and_real_image_inference(tmp_path: Path) -> None:
    """YOLO11n should load once, reuse the instance, detect objects, and annotate image."""
    if not LOCAL_WEIGHTS.is_file() or not SAMPLE_IMAGE.is_file():
        pytest.skip("Local yolo11n.pt or sample_bus.jpg not present")

    settings = Settings(
        yolo_model_path=LOCAL_WEIGHTS,
        outputs_dir=tmp_path / "outputs",
        cv_device="cpu",
        cv_confidence_threshold=0.25,
    )

    engine_a = get_yolo_engine(settings)
    engine_b = get_yolo_engine(settings)
    assert engine_a is engine_b

    service = VisionService(settings=settings, engine=engine_a)
    result = service.analyze_image_file(SAMPLE_IMAGE, output_dir=tmp_path / "out_img")

    assert engine_a.is_loaded is True
    assert result.total_count > 0
    assert sum(result.counts_by_label.values()) == result.total_count
    assert result.annotated_image_path is not None
    assert Path(result.annotated_image_path).is_file()
    assert all(det.species is None for det in result.detections)
    assert all(det.model_name == "yolo11n" for det in result.detections)

    # Confidence threshold filtering must restrict detections at very high threshold.
    strict_result = service.analyze_image_file(
        SAMPLE_IMAGE,
        confidence_threshold=0.99,
        save_annotated=False,
    )
    assert strict_result.total_count <= result.total_count


def test_species_adapter_is_replaceable(tmp_path: Path) -> None:
    """A custom SpeciesClassifierAdapter should populate species independently of YOLO."""
    if not LOCAL_WEIGHTS.is_file() or not SAMPLE_IMAGE.is_file():
        pytest.skip("Local yolo11n.pt or sample_bus.jpg not present")

    settings = Settings(yolo_model_path=LOCAL_WEIGHTS, outputs_dir=tmp_path / "outputs")
    service = VisionService(settings=settings, species_adapter=_StubSpeciesAdapter())
    result = service.analyze_image_file(SAMPLE_IMAGE, save_annotated=False)

    assert result.species_adapter == "stub-species-adapter"
    person_events = [d for d in result.detections if d.label == "person"]
    assert person_events
    assert all(d.species == "Homo sapiens" for d in person_events)


def test_video_extraction_and_tracking_real_frames(tmp_path: Path) -> None:
    """Video pipeline should extract frames, detect objects, track IDs, and render output."""
    if not LOCAL_WEIGHTS.is_file() or not SAMPLE_IMAGE.is_file():
        pytest.skip("Local yolo11n.pt or sample_bus.jpg not present")

    base_img = cv2.imread(str(SAMPLE_IMAGE))
    assert base_img is not None
    h, w = base_img.shape[:2]

    video_path = tmp_path / "sample_clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    for shift in range(4):
        shifted = np.roll(base_img, shift * 6, axis=1)
        writer.write(shifted)
    writer.release()

    settings = Settings(
        yolo_model_path=LOCAL_WEIGHTS,
        outputs_dir=tmp_path / "outputs",
        video_frame_stride=1,
        video_max_frames=10,
    )
    service = VisionService(settings=settings)
    video_res = service.analyze_video_file(video_path, output_dir=tmp_path / "out_vid")

    assert video_res.frames_processed == 4
    assert video_res.unique_track_count >= 1
    assert video_res.total_detections_across_frames >= video_res.unique_track_count
    assert all("track_id" in d.metadata for d in video_res.detections)
    if video_res.annotated_video_path:
        assert Path(video_res.annotated_video_path).is_file()


def test_vision_api_route_handlers_and_error_mapping(tmp_path: Path) -> None:
    """Route handlers should process valid uploads and return 400 on invalid media."""
    if not LOCAL_WEIGHTS.is_file() or not SAMPLE_IMAGE.is_file():
        pytest.skip("Local yolo11n.pt or sample_bus.jpg not present")

    settings = Settings(yolo_model_path=LOCAL_WEIGHTS, outputs_dir=tmp_path / "outputs")
    service = VisionService(settings=settings)

    valid_upload = UploadFile(
        filename="sample_bus.jpg",
        file=io.BytesIO(SAMPLE_IMAGE.read_bytes()),
    )
    response = asyncio.run(
        analyze_image(
            file=valid_upload,
            confidence_threshold=0.3,
            source="cam-api-test",
            save_annotated=False,
            service=service,
        )
    )
    assert response.source == "cam-api-test"
    assert response.total_count > 0

    bad_upload = UploadFile(filename="bad.txt", file=io.BytesIO(b"hello"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(analyze_image(file=bad_upload, service=service))
    assert exc_info.value.status_code == 400

    bad_video = UploadFile(filename="bad.mp4", file=io.BytesIO(b"not a video"))
    with pytest.raises(HTTPException) as vid_exc:
        asyncio.run(analyze_video(file=bad_video, service=service))
    assert vid_exc.value.status_code == 400
    assert draw_detections(np.zeros((16, 16, 3), dtype=np.uint8), []).shape == (16, 16, 3)
