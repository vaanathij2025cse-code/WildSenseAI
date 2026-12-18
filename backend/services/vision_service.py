"""Computer vision orchestration service for image and video analysis."""

from __future__ import annotations

import logging
import tempfile
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InvalidMediaError
from backend.engines.species_adapter import NoOpSpeciesClassifier, SpeciesClassifierAdapter
from backend.engines.tracker import SimpleIOUTracker
from backend.engines.yolo_engine import YoloDetectionEngine, get_yolo_engine
from backend.preprocessing.vision import (
    AnnotatedVideoWriter,
    crop_detection_region,
    decode_image_bytes,
    draw_detections,
    inspect_video_file,
    iter_video_frames,
    load_image_file,
    save_annotated_image,
    validate_video_extension,
)
from backend.schemas.detection import DetectionEvent, Modality
from backend.schemas.vision import ImageAnalysisResponse, ImageDimensions, VideoAnalysisResponse

logger = logging.getLogger("wildsense.services.vision")


def _format_output_path(path: Path, project_root: Path) -> str:
    """Return a clean relative path when inside project_root, else fallback to string."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path)


class VisionService:
    """Coordinates preprocessing, object detection, tracking, and optional species classification."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: YoloDetectionEngine | None = None,
        species_adapter: SpeciesClassifierAdapter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_yolo_engine(self.settings)
        self.species_adapter: SpeciesClassifierAdapter = (
            species_adapter or NoOpSpeciesClassifier()
        )

    def _apply_species_adapter(
        self,
        image_bgr: np.ndarray,
        detections: list[DetectionEvent],
    ) -> None:
        """Enrich detections using the configured replaceable species adapter when active."""
        if isinstance(self.species_adapter, NoOpSpeciesClassifier):
            return

        for event in detections:
            crop = crop_detection_region(image_bgr, event)
            if crop is None:
                continue
            prediction = self.species_adapter.classify(
                crop_bgr=crop,
                coarse_label=event.label,
                context={"confidence": event.confidence, "source": event.source},
            )
            if prediction is not None:
                event.species = prediction.species
                event.metadata["species_confidence"] = round(prediction.confidence, 4)
                event.metadata["species_adapter"] = prediction.adapter_name
                if prediction.metadata:
                    event.metadata["species_metadata"] = prediction.metadata

    def _analyze_decoded_image(
        self,
        image_bgr: np.ndarray,
        *,
        source_name: str,
        confidence_threshold: float | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> ImageAnalysisResponse:
        """Run detection, optional species enrichment, and OpenCV annotation on a BGR image."""
        conf = (
            self.settings.cv_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        detections = self.engine.predict_frame(
            image_bgr,
            source=source_name,
            modality=Modality.IMAGE,
            confidence_threshold=conf,
        )
        self._apply_species_adapter(image_bgr, detections)

        counts = dict(sorted(Counter(event.label for event in detections).items()))
        annotated_path_str: str | None = None

        if save_annotated:
            annotated_bgr = draw_detections(image_bgr, detections)
            target_dir = output_dir or (self.settings.outputs_dir / "images")
            saved_path = save_annotated_image(annotated_bgr, target_dir, source_name)
            annotated_path_str = _format_output_path(saved_path, self.settings.project_root)

        height, width = image_bgr.shape[:2]
        return ImageAnalysisResponse(
            source=source_name,
            model_name=self.engine.model_name,
            device=self.engine.device,
            confidence_threshold=conf,
            image_dimensions=ImageDimensions(width=width, height=height),
            total_count=len(detections),
            counts_by_label=counts,
            detections=detections,
            annotated_image_path=annotated_path_str,
            species_adapter=self.species_adapter.adapter_name,
        )

    def analyze_image_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> ImageAnalysisResponse:
        """Validate, decode, and analyze uploaded JPG/JPEG/PNG image bytes."""
        image_bgr = decode_image_bytes(data, filename=filename)
        return self._analyze_decoded_image(
            image_bgr,
            source_name=source or filename,
            confidence_threshold=confidence_threshold,
            save_annotated=save_annotated,
            output_dir=output_dir,
        )

    def analyze_image_file(
        self,
        image_path: Path,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> ImageAnalysisResponse:
        """Read and analyze a local JPG/JPEG/PNG image file."""
        image_bgr = load_image_file(image_path)
        return self._analyze_decoded_image(
            image_bgr,
            source_name=source or image_path.name,
            confidence_threshold=confidence_threshold,
            save_annotated=save_annotated,
            output_dir=output_dir,
        )

    def analyze_video_file(
        self,
        video_path: Path,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        frame_stride: int | None = None,
        max_frames: int | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> VideoAnalysisResponse:
        """Extract frames from a video, run YOLO11 detection, and track objects across frames."""
        conf = (
            self.settings.cv_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        stride = self.settings.video_frame_stride if frame_stride is None else frame_stride
        limit = self.settings.video_max_frames if max_frames is None else max_frames
        source_name = source or video_path.name

        video_meta = inspect_video_file(video_path)
        tracker = SimpleIOUTracker(
            iou_threshold=self.settings.video_tracker_iou_threshold,
            max_age=self.settings.video_tracker_max_age,
        )

        annotated_path: Path | None = None
        writer: AnnotatedVideoWriter | None = None
        if save_annotated:
            target_dir = output_dir or (self.settings.outputs_dir / "videos")
            annotated_path = target_dir / f"{video_path.stem}_annotated_{uuid4().hex[:8]}.mp4"
            effective_fps = video_meta.fps if video_meta.fps > 0.0 else 25.0
            output_fps = max(1.0, effective_fps / stride)
            writer = AnnotatedVideoWriter(
                annotated_path,
                fps=output_fps,
                width=video_meta.width,
                height=video_meta.height,
            )

        all_detections: list[DetectionEvent] = []
        frames_processed = 0

        try:
            for frame in iter_video_frames(video_path, frame_stride=stride, max_frames=limit):
                frame_detections = self.engine.predict_frame(
                    frame.image_bgr,
                    source=source_name,
                    modality=Modality.VIDEO,
                    confidence_threshold=conf,
                    extra_metadata={
                        "frame_index": frame.frame_index,
                        "frame_timestamp_sec": frame.timestamp_sec,
                    },
                )
                self._apply_species_adapter(frame.image_bgr, frame_detections)
                tracker.update(frame.frame_index, frame_detections)
                all_detections.extend(frame_detections)
                frames_processed += 1

                if writer is not None and writer.is_open:
                    annotated_frame = draw_detections(frame.image_bgr, frame_detections)
                    writer.write(annotated_frame)
        finally:
            if writer is not None:
                writer.close()

        annotated_video_path_str: str | None = None
        if annotated_path is not None and annotated_path.is_file() and annotated_path.stat().st_size > 0:
            annotated_video_path_str = _format_output_path(annotated_path, self.settings.project_root)

        tracks = tracker.summaries()
        counts_by_label = dict(sorted(Counter(track.label for track in tracks).items()))

        return VideoAnalysisResponse(
            source=source_name,
            model_name=self.engine.model_name,
            device=self.engine.device,
            confidence_threshold=conf,
            fps=video_meta.fps,
            total_frames_in_video=video_meta.total_frames,
            frames_processed=frames_processed,
            frame_stride=stride,
            unique_track_count=len(tracks),
            total_detections_across_frames=len(all_detections),
            counts_by_label=counts_by_label,
            tracks=tracks,
            detections=all_detections,
            annotated_video_path=annotated_video_path_str,
            species_adapter=self.species_adapter.adapter_name,
        )

    def analyze_video_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        frame_stride: int | None = None,
        max_frames: int | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> VideoAnalysisResponse:
        """Persist uploaded video bytes to a temporary file, analyze it, and clean up."""
        ext = validate_video_extension(filename)
        if not data:
            raise InvalidMediaError("Uploaded video file is empty.")

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
            tmp_file.write(data)
            tmp_path = Path(tmp_file.name)

        try:
            return self.analyze_video_file(
                tmp_path,
                source=source or filename,
                confidence_threshold=confidence_threshold,
                frame_stride=frame_stride,
                max_frames=max_frames,
                save_annotated=save_annotated,
                output_dir=output_dir,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
