"""Inspect a local manifest without importing, or revalidate the SQLite catalogue."""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import Settings
from backend.core.database import init_database
from backend.engines.dataset_engine import DatasetError, read_manifest, validate_rows
from backend.services.dataset_service import Catalog, DatasetService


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
    print(json.dumps({
        "summary": catalog.summary().model_dump(),
        "quality": quality.model_dump(),
        "invalid_rows": [r.row_number for r in catalog.rows if r.errors],
    }, indent=2))
    return int(not catalog.rows or quality.invalid > 0)


if __name__ == "__main__":
    raise SystemExit(main())
