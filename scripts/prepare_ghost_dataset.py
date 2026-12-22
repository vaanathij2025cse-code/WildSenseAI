"""Reproducible CLI to ingest, clean, aggregate, and baseline the Ghost Population dataset (Phase 4A).

Usage (Windows PowerShell):
    .\\.venv\\Scripts\\python.exe scripts\\prepare_ghost_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import get_settings
from backend.services.ghost_service import GhostPopulationService


def main() -> int:
    settings = get_settings()
    service = GhostPopulationService(settings)
    print(f"Source ZIP : {service.zip_path}")
    print(f"Processed  : {service.processed_dir}")
    print(f"DQ Report  : {service.data_quality_path}")
    print(f"Baseline   : {service.baseline_path}")

    result = service.prepare()
    manifest = result["manifest"]
    baseline = result["baseline"]
    loss = baseline["local_loss_w0_w3"]

    print("\n=== INGESTION SUMMARY ===")
    print(f"ZIP SHA-256 : {manifest['zip_sha256']}")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"CAL/BLIND mutually exclusive: {manifest['cal_blind_mutually_exclusive']}")

    print("\n=== WAVE BASELINE (CAL ONLY) ===")
    for w, m in baseline["by_wave"].items():
        print(
            f"  {w}: detected={m['detected_pairs']}, occupied={m['occupied_pairs']}, "
            f"eval={m['evaluated_pairs']}/{m['total_pairs']}, "
            f"acc={m['accuracy']}, f1={m['f1_score']}, fpr={m['false_positive_rate']}, fnr={m['false_negative_rate']}"
        )

    print("\n=== LOCAL LOSS W0 -> W3 (CAL ONLY) ===")
    print(
        f"  actual={loss['actual_local_losses']}, apparent={loss['apparent_local_losses']}, "
        f"correct={loss['correctly_identified_losses']}, "
        f"precision={loss['local_loss_precision']}, recall={loss['local_loss_recall']}"
    )

    warnings = result["data_quality"]["warnings"]
    if warnings:
        print("\n=== WARNINGS ===")
        for w in warnings:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
