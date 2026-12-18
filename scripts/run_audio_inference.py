"""Standalone CLI script to run WildSense AI offline acoustic preprocessing and YAMNet inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import Settings
from backend.core.exceptions import WildSenseError
from backend.core.logging_config import setup_logging
from backend.services.audio_service import AudioService


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for standalone acoustic analysis."""
    parser = argparse.ArgumentParser(
        description="Run WildSense AI offline acoustic analysis and YAMNet classification."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to an input WAV, MP3, or FLAC audio file.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "yamnet", "signal_baseline"),
        default=None,
        help="Analysis mode override ('auto', 'yamnet', or 'signal_baseline').",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Classifier confidence threshold in [0.0, 1.0].",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum predictions per analysis window.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Target sample rate in Hz (default: configured AUDIO_TARGET_SAMPLE_RATE, 16000).",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=None,
        help="Segment duration in seconds (default: configured AUDIO_SEGMENT_DURATION_SEC, 5.0).",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Enable peak amplitude normalization for DSP features (raw waveform still used for YAMNet).",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Omit 1024-D pooled recording embeddings from JSON output.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional path to local YAMNet TFLite weights.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON analysis output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute offline acoustic analysis and print structured JSON output."""
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    setup_logging(settings.log_level)

    if args.model_path is not None:
        settings = settings.model_copy(update={"yamnet_model_path": args.model_path})
    if args.sample_rate is not None and args.sample_rate < 1000:
        print("Error: --sample-rate must be >= 1000 Hz.", file=sys.stderr)
        return 2
    if args.segment_duration is not None and args.segment_duration <= 0.0:
        print("Error: --segment-duration must be > 0.", file=sys.stderr)
        return 2
    if args.conf is not None and not (0.0 <= args.conf <= 1.0):
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 2
    if args.top_k is not None and args.top_k < 1:
        print("Error: --top-k must be >= 1.", file=sys.stderr)
        return 2

    try:
        service = AudioService(settings=settings)
        result = service.analyze_audio_file(
            args.input,
            target_sample_rate=args.sample_rate,
            segment_duration_sec=args.segment_duration,
            normalize=True if args.normalize else None,
            analysis_mode=args.mode,
            confidence_threshold=args.conf,
            top_k=args.top_k,
            include_embeddings=not args.no_embeddings,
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
