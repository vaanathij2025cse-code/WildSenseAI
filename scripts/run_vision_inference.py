"""Standalone CLI script to run WildSense AI YOLO11n inference offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import Settings
from backend.core.exceptions import WildSenseError
from backend.core.logging_config import setup_logging
from backend.preprocessing.vision import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from backend.services.vision_service import VisionService


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for standalone image/video inference."""
    parser = argparse.ArgumentParser(
        description="Run WildSense AI YOLO11n object detection on an image or video."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to an input JPG/JPEG/PNG image or MP4/AVI/MOV/MKV/WEBM video.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "image", "video"),
        default="auto",
        help="Input media mode (default: inferred from file extension).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to local YOLO weights (defaults to configured YOLO_MODEL_PATH).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold in [0.0, 1.0].",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device: 'auto', 'cpu', 'cuda', or 'cuda:0'.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="Video only: process every Nth frame.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Video only: maximum number of sampled frames to process.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write annotated output media.",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Skip saving annotated output image/video.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the JSON prediction result.",
    )
    return parser


def _resolve_mode(input_path: Path, requested_mode: str) -> str:
    if requested_mode != "auto":
        return requested_mode
    ext = input_path.suffix.lower()
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return "image"
    if ext in SUPPORTED_VIDEO_EXTENSIONS:
        return "video"
    raise WildSenseError(
        f"Cannot infer media mode for extension '{ext or 'none'}'. Specify --mode image|video."
    )


def main(argv: list[str] | None = None) -> int:
    """Execute standalone vision inference and print structured JSON output."""
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    setup_logging(settings.log_level)

    overrides = {}
    if args.weights is not None:
        overrides["yolo_model_path"] = args.weights
    if args.device is not None:
        overrides["cv_device"] = args.device
    if overrides:
        settings = settings.model_copy(update=overrides)

    if args.conf is not None and not (0.0 <= args.conf <= 1.0):
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 2

    try:
        mode = _resolve_mode(args.input, args.mode)
        service = VisionService(settings=settings)
        if mode == "image":
            result = service.analyze_image_file(
                args.input,
                confidence_threshold=args.conf,
                save_annotated=not args.no_annotate,
                output_dir=args.output_dir,
            )
        else:
            result = service.analyze_video_file(
                args.input,
                confidence_threshold=args.conf,
                frame_stride=args.frame_stride,
                max_frames=args.max_frames,
                save_annotated=not args.no_annotate,
                output_dir=args.output_dir,
            )
    except WildSenseError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload_json = result.model_dump_json(indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload_json, encoding="utf-8")

    print(payload_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
