"""Image and video preprocessing, frame extraction, and OpenCV annotation utilities."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from backend.core.exceptions import InvalidMediaError
from backend.schemas.detection import DetectionEvent

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# High-contrast BGR palette cycled per class/track for readable OpenCV annotations.
_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (64, 200, 96),
    (255, 178, 56),
    (68, 138, 255),
    (186, 85, 211),
    (0, 215, 255),
    (102, 194, 165),
)


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Basic metadata extracted from an opened video stream."""

    fps: float
    total_frames: int
    width: int
    height: int


@dataclass(slots=True)
class ExtractedFrame:
    """A single sampled video frame and its stream position."""

    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray


def validate_image_extension(filename: str | Path) -> str:
    """Verify the filename has a supported JPG, JPEG, or PNG extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise InvalidMediaError(f"Unsupported image format '{ext or 'none'}'. Allowed: {allowed}")
    return ext


def validate_video_extension(filename: str | Path) -> str:
    """Verify the filename has a supported video container extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        raise InvalidMediaError(f"Unsupported video format '{ext or 'none'}'. Allowed: {allowed}")
    return ext


def decode_image_bytes(data: bytes, filename: str = "image.jpg") -> np.ndarray:
    """Validate and decode raw JPG/JPEG/PNG bytes into a BGR OpenCV ndarray."""
    validate_image_extension(filename)

    if not data:
        raise InvalidMediaError("Uploaded image file is empty.")

    if not (data.startswith(_JPEG_MAGIC) or data.startswith(_PNG_MAGIC)):
        raise InvalidMediaError("File signature does not match a valid JPEG or PNG image.")

    buffer = np.frombuffer(data, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise InvalidMediaError("Failed to decode image bytes with OpenCV.")

    return image_bgr


def load_image_file(image_path: Path) -> np.ndarray:
    """Read and decode a local JPG, JPEG, or PNG image file."""
    if not image_path.is_file():
        raise InvalidMediaError(f"Image file does not exist: {image_path}")
    validate_image_extension(image_path)
    return decode_image_bytes(image_path.read_bytes(), filename=image_path.name)


def crop_detection_region(image_bgr: np.ndarray, event: DetectionEvent) -> np.ndarray | None:
    """Extract the primary bounding box crop from an image for downstream adapters."""
    if not event.bounding_boxes:
        return None

    height, width = image_bgr.shape[:2]
    box = event.bounding_boxes[0]
    if box.normalized:
        x1 = max(0, min(width - 1, int(round(box.x_min * width))))
        y1 = max(0, min(height - 1, int(round(box.y_min * height))))
        x2 = max(0, min(width, int(round(box.x_max * width))))
        y2 = max(0, min(height, int(round(box.y_max * height))))
    else:
        x1 = max(0, min(width - 1, int(round(box.x_min))))
        y1 = max(0, min(height - 1, int(round(box.y_min))))
        x2 = max(0, min(width, int(round(box.x_max))))
        y2 = max(0, min(height, int(round(box.y_max))))

    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2]


def draw_detections(
    image_bgr: np.ndarray,
    detections: Sequence[DetectionEvent],
) -> np.ndarray:
    """Render bounding boxes, labels, confidence scores, and optional track IDs on a copy."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]

    for idx, event in enumerate(detections):
        if not event.bounding_boxes:
            continue

        track_id = event.metadata.get("track_id")
        color_idx = int(track_id) if isinstance(track_id, int) else idx
        color = _PALETTE_BGR[color_idx % len(_PALETTE_BGR)]

        for box in event.bounding_boxes:
            if box.normalized:
                x1 = max(0, min(width - 1, int(round(box.x_min * width))))
                y1 = max(0, min(height - 1, int(round(box.y_min * height))))
                x2 = max(0, min(width - 1, int(round(box.x_max * width))))
                y2 = max(0, min(height - 1, int(round(box.y_max * height))))
            else:
                x1 = max(0, min(width - 1, int(round(box.x_min))))
                y1 = max(0, min(height - 1, int(round(box.y_min))))
                x2 = max(0, min(width - 1, int(round(box.x_max))))
                y2 = max(0, min(height - 1, int(round(box.y_max))))

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            display_label = event.species or event.label
            prefix = f"#{track_id} " if track_id is not None else ""
            caption = f"{prefix}{display_label} {event.confidence:.2f}"

            (text_w, text_h), baseline = cv2.getTextSize(
                caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_top = max(0, y1 - text_h - baseline - 6)
            label_bottom = label_top + text_h + baseline + 6
            label_right = min(width - 1, x1 + text_w + 8)

            cv2.rectangle(canvas, (x1, label_top), (label_right, label_bottom), color, -1)
            cv2.putText(
                canvas,
                caption,
                (x1 + 4, label_bottom - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

    return canvas


def save_annotated_image(
    annotated_bgr: np.ndarray,
    output_dir: Path,
    source_name: str,
) -> Path:
    """Save an annotated BGR image to output_dir and return its Path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source_name).stem or "image"
    ext = Path(source_name).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        ext = ".jpg"

    out_path = output_dir / f"{stem}_annotated_{uuid4().hex[:8]}{ext}"
    if not cv2.imwrite(str(out_path), annotated_bgr):
        raise InvalidMediaError(f"Failed to write annotated image to {out_path}")
    return out_path


def inspect_video_file(video_path: Path) -> VideoMetadata:
    """Read basic stream metadata from a video file and validate readability."""
    if not video_path.is_file():
        raise InvalidMediaError(f"Video file does not exist: {video_path}")
    validate_video_extension(video_path)

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise InvalidMediaError(f"Unable to open video file: {video_path.name}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 0.0
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = max(0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = max(0, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        if width == 0 or height == 0:
            raise InvalidMediaError(f"Video stream has invalid dimensions: {video_path.name}")
        return VideoMetadata(fps=fps, total_frames=total_frames, width=width, height=height)
    finally:
        cap.release()


def iter_video_frames(
    video_path: Path,
    frame_stride: int = 5,
    max_frames: int = 120,
) -> Iterator[ExtractedFrame]:
    """Yield sampled BGR frames from a video file using OpenCV VideoCapture."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")
    if max_frames < 1:
        raise ValueError("max_frames must be >= 1")

    meta = inspect_video_file(video_path)
    effective_fps = meta.fps if meta.fps > 0.0 else 25.0

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise InvalidMediaError(f"Unable to open video file: {video_path.name}")

        frame_index = 0
        yielded = 0
        while yielded < max_frames:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if frame_index % frame_stride == 0:
                timestamp_sec = round(frame_index / effective_fps, 4)
                yield ExtractedFrame(
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    image_bgr=frame_bgr,
                )
                yielded += 1

            frame_index += 1

        if frame_index == 0:
            raise InvalidMediaError(f"Video contains no readable frames: {video_path.name}")
    finally:
        cap.release()


class AnnotatedVideoWriter:
    """Best-effort OpenCV MP4 video writer for annotated video frames."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        self.is_open = bool(self._writer.isOpened())

    def write(self, frame_bgr: np.ndarray) -> None:
        """Write a single BGR frame if the underlying writer opened successfully."""
        if self.is_open:
            self._writer.write(frame_bgr)

    def close(self) -> None:
        """Release the OpenCV VideoWriter resource."""
        self._writer.release()

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
