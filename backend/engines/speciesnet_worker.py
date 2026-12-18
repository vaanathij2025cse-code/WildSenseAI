"""Persistent offline inference worker for Google SpeciesNet.

Runs inside the isolated .venv_speciesnet environment so the main WildSense AI
environment avoids package downgrades or OpenCV collisions while still reusing
a single loaded SpeciesNet + MegaDetector instance across requests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Enforce strict offline mode for hub/cache libraries before importing speciesnet.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _load_model(model_dir: Path, device: str) -> tuple[Any, dict[str, Any]]:
    import torch

    if device.strip().lower() == "cpu":
        # Hide CUDA when CPU execution is explicitly requested.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif device.strip().lower().startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{device}' for SpeciesNet, but CUDA is unavailable."
        )

    from speciesnet import SpeciesNet

    t0 = time.perf_counter()
    model = SpeciesNet(str(model_dir))
    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
    meta = {
        "model_version": info.get("version"),
        "model_type": info.get("type"),
        "detector_device": getattr(model.detector, "device", "cpu"),
        "classifier_device": getattr(model.classifier, "device", "cpu"),
        "load_latency_ms": load_ms,
    }
    return model, meta


def _predict_one(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    filepath = str(payload["filepath"])
    top_k = int(payload.get("top_k", 5))
    det_thresh = float(payload.get("detection_threshold", 0.1))
    country = payload.get("country") or None
    admin1_region = payload.get("admin1_region") or None
    latitude = payload.get("latitude")
    longitude = payload.get("longitude")

    instance: dict[str, Any] = {"filepath": filepath}
    if country:
        instance["country"] = str(country)
    if admin1_region:
        instance["admin1_region"] = str(admin1_region)
    if latitude is not None and longitude is not None:
        instance["latitude"] = float(latitude)
        instance["longitude"] = float(longitude)

    t0 = time.perf_counter()
    result = model.predict(
        instances_dict={"instances": [instance]},
        country=country,
        admin1_region=admin1_region,
        run_mode="single_thread",
        detection_threshold_for_classification=det_thresh,
        max_classifications_per_detection=top_k,
    )
    infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "inference_latency_ms": infer_ms,
        "result": result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WildSense SpeciesNet offline JSONL worker.")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", type=str)
    args = parser.parse_args(argv)

    try:
        model, meta = _load_model(args.model_dir, args.device)
        sys.stdout.write(json.dumps({"ready": True, "meta": meta}) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stdout.write(json.dumps({"ready": False, "error": str(exc)}) + "\n")
        sys.stdout.flush()
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        if line == "__QUIT__":
            break
        try:
            req = json.loads(line)
            resp = _predict_one(model, req)
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
