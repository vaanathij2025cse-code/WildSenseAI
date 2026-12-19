"""Comprehensive offline readiness & end-to-end model verification checker."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _check_file(rel: str) -> tuple[bool, str]:
    p = PROJECT_ROOT / rel
    if p.is_file():
        return True, f"{p.stat().st_size:,} bytes"
    return False, "MISSING"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify WildSense AI offline readiness.")
    parser.add_argument(
        "--verify-inference",
        action="store_true",
        help="Run actual offline CPU inference across all 5 pretrained models with proxy-blocked network.",
    )
    parser.add_argument("--image", default="wildlife/bengal_tiger.jpg", help="Image relative to sample_inputs")
    parser.add_argument("--audio", default="birdnet/indian_peafowl.wav", help="Recording relative to sample_inputs")
    args = parser.parse_args()

    from backend.core.config import Settings
    from backend.core.database import check_database_health, init_database

    settings = Settings.from_env()
    checks: list[tuple[str, bool, str]] = []

    # 1. Model Weights & Taxonomies
    model_files = [
        ("YOLO11n weights", "models/yolo11n.pt"),
        ("YAMNet TFLite", "models/yamnet/yamnet.tflite"),
        ("YAMNet Class Map", "models/yamnet/yamnet_class_map.csv"),
        ("BirdNET V2.4 Audio TFLite", "models/birdnet/audio-model.tflite"),
        ("BirdNET V2.4 Meta TFLite", "models/birdnet/meta-model.tflite"),
        ("BirdNET V2.4 Labels", "models/birdnet/en_us.txt"),
        ("SpeciesNet Classifier", "models/speciesnet/always_crop_99710272_22x8_v12_epoch_00148.pt"),
        ("SpeciesNet Taxonomy", "models/speciesnet/taxonomy_release.20260609.txt"),
        ("SpeciesNet Geofence", "models/speciesnet/geofence_release.20260609.json"),
        ("SpeciesNet Info", "models/speciesnet/info.json"),
        ("SpeciesNet Labels", "models/speciesnet/always_crop_99710272_22x8_v12_epoch_00148.labels.20260609.txt"),
        (
            "MegaDetector v5a",
            "models/speciesnet/https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt",
        ),
    ]
    for name, rel in model_files:
        ok, detail = _check_file(rel)
        checks.append((name, ok, detail))

    # 2. Isolated environments & Python packages
    checks.append(("Main Python (.venv)", (PROJECT_ROOT / ".venv/Scripts/python.exe").is_file(), "present"))
    checks.append(
        ("SpeciesNet Env (.venv_speciesnet)", settings.speciesnet_python_path.is_file(), str(settings.speciesnet_python_path))
    )

    for pkg in ("fastapi", "uvicorn", "ultralytics", "torch", "cv2", "librosa", "soundfile", "ai_edge_litert", "sklearn", "joblib", "scipy", "numpy"):
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            checks.append((f"Python module '{pkg}'", True, str(ver)))
        except Exception as exc:
            checks.append((f"Python module '{pkg}'", False, str(exc)))

    # 3. Frontend & Configs & SQLite & Sample Media
    checks.append(("Frontend node_modules", (PROJECT_ROOT / "frontend/node_modules").is_dir(), "installed"))
    checks.append(("Frontend dist/index.html", _check_file("frontend/dist/index.html")[0], _check_file("frontend/dist/index.html")[1]))
    for cfg in ("configs/label_mapping.json", "configs/decision_rules.json"):
        ok, det = _check_file(cfg)
        if ok:
            try:
                json.loads((PROJECT_ROOT / cfg).read_text(encoding="utf-8"))
            except Exception as exc:
                ok, det = False, f"Invalid JSON: {exc}"
        checks.append((f"Config {cfg}", ok, det))

    init_database(settings.sqlite_db_path)
    db_ok, db_msg = check_database_health(settings.sqlite_db_path)
    checks.append(("SQLite Database", db_ok, f"{settings.sqlite_db_path.name} ({db_msg})"))

    samples_count = sum(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".wav", ".mp3", ".flac", ".mp4"}
                        for p in settings.sample_inputs_dir.rglob("*"))
    checks.append(("Local Sample Media", samples_count >= 5, f"{samples_count} media files"))

    # Optional real offline inference check across ALL 5 models
    if args.verify_inference:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:9"
        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"

        from backend.services.audio_service import AudioService
        from backend.services.birdnet_service import BirdNetService
        from backend.services.vision_service import VisionService
        from backend.services.wildlife_service import WildlifeService

        from backend.engines.dataset_engine import safe_path

        probe_image = safe_path(settings.sample_inputs_dir, args.image)
        probe_audio = safe_path(settings.sample_inputs_dir, args.audio)
        if not probe_image.is_file() or not probe_audio.is_file():
            parser.error("Missing probe files. Supply --image and --audio relative to sample_inputs.")

        y_res = VisionService(settings).analyze_image_bytes(probe_image.read_bytes(), filename=probe_image.name, save_annotated=False)
        checks.append(("Offline Inference: YOLO11n", y_res.total_count >= 0, f"{y_res.total_count} objects"))

        w_res = WildlifeService(settings).analyze_image_bytes(probe_image.read_bytes(), filename=probe_image.name, save_annotated=False)
        checks.append(("Offline Inference: MegaDetector+SpeciesNet", w_res.total_detections >= 1, f"{w_res.total_detections} wildlife ({w_res.inference_latency_ms} ms)"))

        a_res = AudioService(settings).analyze_audio_bytes(probe_audio.read_bytes(), filename=probe_audio.name, analysis_mode="yamnet")
        checks.append(("Offline Inference: YAMNet", len(a_res.predictions) >= 1, f"{len(a_res.predictions)} predictions, emb={a_res.recording_summary.embedding_dim}-D"))

        b_res = BirdNetService(settings).analyze_audio_bytes(probe_audio.read_bytes(), filename=probe_audio.name, confidence_threshold=0.25)
        checks.append(("Offline Inference: BirdNET V2.4", len(b_res.predictions) >= 1, f"top={b_res.predictions[0].scientific_name if b_res.predictions else 'none'} ({b_res.inference_latency_ms} ms)"))

    print("\n=== WildSense AI Offline Readiness Report ===")
    failed = 0
    for label, passed, detail in checks:
        tag = "PASS" if passed else "FAIL"
        if not passed:
            failed += 1
        print(f"[{tag}] {label:42s} | {detail}")

    print(f"\nSummary: {len(checks) - failed}/{len(checks)} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
