"""Inspect a local manifest without importing, or revalidate the SQLite catalogue."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import Settings
from backend.core.database import init_database
from backend.engines.dataset_engine import DatasetError, read_manifest, species_key, validate_rows
from backend.services.dataset_service import Catalog, DatasetService


def audit(catalog: Catalog) -> dict:
    rows = [r for r in catalog.rows if not r.errors]
    hashes, sessions = defaultdict(set), defaultdict(set)
    held = set(catalog.plan.held_out_species or []) if catalog.plan else set()
    for row in rows:
        hashes[row.sha256].add(row.split)
        sessions[row.recording_group.casefold()].add(row.split)
    return {
        "licenses": Counter(r.license for r in rows),
        "species_count": len({species_key(r) for r in rows if r.taxon_rank in {"species", "subspecies"}}),
        "partitions": {
            name: {
                "modalities": Counter(r.modality for r in rows if r.split == name),
                "labels": Counter(r.biological_label or "unlabelled" for r in rows if r.split == name),
                "evaluation_groups": Counter(r.evaluation_group for r in rows if r.split == name),
            } for name in ("reference", "calibration", "test")
        } if catalog.plan else {},
        "leakage": {
            "shared_hashes": sum(len(v) > 1 for v in hashes.values()),
            "shared_sessions": sum(len(v) > 1 for v in sessions.values()),
            "withheld_outside_test": sum(species_key(r) in held and r.split != "test" for r in rows),
            "unassigned": sum(r.split is None for r in rows),
        } if catalog.plan else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", help="CSV or JSONL relative to DATASETS_DIR (dry run)")
    args = parser.parse_args()
    settings = Settings.from_env()
    try:
        if args.manifest:
            raw = read_manifest(settings, args.manifest)
            rows = validate_rows(settings, args.manifest, raw)
            catalog = Catalog(0, args.manifest, None, rows, raw)
        else:
            init_database(settings.sqlite_db_path)
            catalog = DatasetService(settings).validate()
    except DatasetError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    quality = catalog.quality()
    report = audit(catalog)
    print(json.dumps({
        **report,
        "summary": catalog.summary().model_dump(),
        "quality": quality.model_dump(),
        "invalid_rows": [r.row_number for r in catalog.rows if r.errors],
    }, indent=2))
    return int(not catalog.rows or quality.invalid > 0 or any((report["leakage"] or {}).values()))


if __name__ == "__main__":
    raise SystemExit(main())
