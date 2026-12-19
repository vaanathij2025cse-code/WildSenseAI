"""Acquire the reviewed pilot list. No HTTP or catalogue writes by default."""

import argparse
import hashlib
import json
import random
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from backend.core.config import Settings
from backend.core.database import init_database
from backend.engines.dataset_engine import DatasetError, safe_path, validate_rows
from backend.schemas.dataset import ImportRequest, SplitRequest
from backend.services.dataset_service import DatasetService

MIB = 1024 ** 2
MANIFEST = "pilot/manifest.jsonl"


def candidates(config):
    for item in config["esc"]:
        file = item["file"]
        url = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/" + file
        label = item["category"]
        yield url, dict(
            source_dataset="ESC-50", source_record_id=file, source_url=url,
            license="CC BY 3.0" if item["esc10"] else "CC BY-NC 3.0",
            recording_group="freesound:" + item["source"], modality="audio",
            biological_label="noise" if label in {"wind", "rain", "sea_waves"} else "biological",
            category=label, original_credit=item["attribution"], fold=item["fold"],
        )
    for item in config["commons"]:
        url = item["url"]
        file = url.split("/")[-1]
        yield url, dict(
            source_dataset="Wikimedia Commons", source_record_id=unquote(file),
            source_url="https://commons.wikimedia.org/wiki/File:" + file,
            license=item["license"], creator=item["author"], biological_label="biological",
            scientific_name=item["species"], common_name=item["name"], taxon_rank="species",
            modality="image" if file.lower().endswith(".jpg") else "audio",
            recording_group="commons:" + item["author"],
        )
    for item in config["serengeti"]:
        url = ("https://lilawildlife.blob.core.windows.net/lila-wildlife/"
               "snapshotserengeti-unzipped/" + item["file"])
        yield url, dict(
            source_dataset="Snapshot Serengeti S1", source_record_id=item["file"], source_url=url,
            license="CDLA-Permissive-1.0", modality="image", sequence_id=item["sequence"],
            recording_group=item["sequence"], camera=item["station"], local_time=item["local_time"],
            sequence_labels=item["labels"], common_name=item["name"], scientific_name=item["species"],
            taxon_rank="species" if item["species"] else None,
            biological_label="biological" if item["species"] else "ambiguous",
        )
    # Selected public CC0 fields from a frozen occurrence response. No media rights implied.
    for item in config["gbif"]:
        if "/publicdomain/zero/1.0/" not in item["license"]:
            raise ValueError("Only reviewed CC0 occurrences are supported")
        yield None, dict(
            source_dataset="GBIF", source_record_id=str(item["key"]),
            source_url=f"https://www.gbif.org/occurrence/{item['key']}", license="CC0 1.0",
            modality="tabular", scientific_name=item["species"], taxon_rank="species",
            biological_label="biological", dataset_key=item["datasetKey"],
            country=item["countryCode"], state=item["stateProvince"], event_date=item["eventDate"],
            basis=item["basisOfRecord"], recording_group="gbif:" + item["datasetKey"] + ":" + item["eventDate"][:10],
        )


class Downloader:
    def __init__(self, root, budget, file_limit, pins):
        self.root, self.remaining, self.limit = root, budget, file_limit
        self.pins = pins
        self.lock = Lock()

    def fetch(self, candidate):
        url, row = candidate
        if not url:
            return row, "metadata"
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc not in {
            "raw.githubusercontent.com", "upload.wikimedia.org", "lilawildlife.blob.core.windows.net"
        }:
            raise ValueError("Unreviewed host")
        key = hashlib.sha256(url.encode()).hexdigest()
        name = "pilot/media/" + key + Path(parsed.path).suffix.lower()
        path = safe_path(self.root, name)
        row = dict(row, relative_path=name, download_url=url)
        cached = path.is_file()
        if cached and path.stat().st_size > self.limit:
            return None, "cache exceeds limit"
        try:
            data = path.read_bytes() if cached else self.download(url)
            sha = hashlib.sha256(data).hexdigest()
            if not data or self.pins.get(url) != sha:
                return None, "empty or checksum mismatch"
            if not cached:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    tmp = Path(f.name)
                    f.write(data)
                try:
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            return dict(row, sha256=sha), "cached" if cached else "downloaded"
        except (OSError, ValueError) as exc:
            return None, str(exc)[:180]

    def download(self, url):
        for attempt in range(3):
            try:
                with requests.get(url, timeout=(10, 35), stream=True, allow_redirects=False,
                                  headers={"User-Agent": "WildSenseAI/0.1 (local research pilot)"}) as r:
                    if r.status_code != 200:
                        if r.status_code in {500, 502, 503, 504}:
                            r.raise_for_status()
                        raise ValueError(f"HTTP {r.status_code}")
                    if "html" in r.headers.get("Content-Type", ""):
                        raise ValueError("Unexpected HTML")
                    if int(r.headers.get("Content-Length", 0)) > self.limit:
                        raise ValueError("File exceeds limit")
                    data = bytearray()
                    for chunk in r.iter_content(65536):
                        with self.lock:
                            self.remaining -= len(chunk)
                            if self.remaining < 0:
                                raise ValueError("Transfer budget exhausted")
                        if len(data) + len(chunk) > self.limit:
                            raise ValueError("File exceeds limit")
                        data.extend(chunk)
                    return data
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def stage_demo(settings, catalog):
    """Stage one reference WAV per category and a sequence-labelled camera frame."""
    picked = set()
    for sample, raw in zip(catalog.rows, catalog.annotations, strict=True):
        if sample.split != "reference" or sample.errors:
            continue
        if sample.modality == "audio" and sample.relative_path.endswith(".wav"):
            key = raw.get("category", sample.scientific_name)
            folder = "audio" if raw.get("category") else "pilot"
        elif sample.modality == "image" and sample.common_name == "giraffe":
            key, folder = "giraffe", "pilot"
        else:
            continue
        if key in picked:
            continue
        picked.add(key)
        dest = safe_path(settings.sample_inputs_dir, folder + "/" + Path(sample.source_record_id).name)
        data = safe_path(settings.datasets_dir, sample.relative_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sample.sha256:
            raise DatasetError("Media changed during staging")
        dest.parent.mkdir(exist_ok=True, parents=True)
        for path, content in [(dest.with_suffix(dest.suffix + ".json"),
                               json.dumps(raw, indent=2).encode()), (dest, data)]:
            if path.exists():
                if path.read_bytes() != content:
                    raise DatasetError("Demo destination already contains different content")
                continue
            with path.open("xb") as f:
                f.write(content)
        print("Reference demo:", dest.relative_to(settings.sample_inputs_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--max-mib", type=int, default=48)
    parser.add_argument("--approve-large", action="store_true")
    parser.add_argument("--import-data", action="store_true")
    parser.add_argument("--stage-demo", action="store_true")
    parser.add_argument("--replace-revision", type=int)
    args = parser.parse_args()
    if args.stage_demo and not args.import_data:
        parser.error("--stage-demo requires --import-data")
    if not 1 <= args.limit <= 300 or not 1 <= args.max_mib <= 512:
        parser.error("Use 1–300 rows and 1–512 MiB")
    if args.max_mib > 48 and not args.approve_large:
        parser.error("Large transfers require explicit approval")
    settings = Settings.from_env()
    config = json.loads((ROOT / "configs/dataset_sources.json").read_text(encoding="utf8"))
    seed = config["seed"] if args.seed is None else args.seed
    if not 0 <= seed <= 2147483647:
        parser.error("Invalid seed")
    plan = list(candidates(config))
    if any(url and url not in config["sha256"] for url, _ in plan):
        parser.error("Missing reviewed source digest")
    random.Random(seed).shuffle(plan)
    plan = plan[:args.limit]
    print(json.dumps(dict(seed=seed, candidates=len(plan), max_mib=args.max_mib, dry_run=not args.download)))
    if not args.download:
        return 0
    root = settings.datasets_dir
    manifest = safe_path(root, MANIFEST)
    safe_path(root, "pilot/media").mkdir(exist_ok=True, parents=True)
    downloader = Downloader(root, args.max_mib * MIB, min(8 * MIB, settings.dataset_file_bytes),
                            config["sha256"])
    rows, seen = [], set()
    failures = 0
    log = safe_path(root, "pilot/acquisition.jsonl")
    with log.open("a", encoding="utf8") as f, ThreadPoolExecutor(max_workers=3) as pool:
        for (_, source), (row, result) in zip(plan, pool.map(downloader.fetch, plan)):
            sha = row.get("sha256") if row else None
            if not row:
                failures += 1
            elif sha and sha in seen:
                result = "duplicate"
            else:
                seen.add(sha)
                rows.append(row)
            print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), seed=seed,
                                  id=source["source_record_id"], url=source["source_url"],
                                  license=source["license"], status=result, sha256=sha)), file=f, flush=True)
    print(json.dumps(dict(rows=len(rows), failures=failures, remaining=downloader.remaining)))
    if failures or not rows:
        print("Incomplete acquisition. See pilot/acquisition.jsonl. Existing manifest retained.")
        return 1
    checked = validate_rows(settings, MANIFEST, rows)
    if any(s.errors for s in checked):
        print([(s.source_record_id, s.errors) for s in checked if s.errors])
        return 1
    content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if len(content.encode()) > settings.dataset_manifest_bytes:
        raise DatasetError("Manifest too large")
    if manifest.exists() and manifest.read_text(encoding="utf8") != content:
        raise DatasetError("Archive the existing pilot manifest before changing the selection")
    if not manifest.exists():
        with manifest.open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
    if args.import_data:
        init_database(settings.sqlite_db_path)
        service = DatasetService(settings)
        service.import_manifest(ImportRequest(manifest_path=MANIFEST, replace_revision=args.replace_revision))
        catalog = service.split(SplitRequest(seed=config["split_seed"], held_out_species=config["holdouts"]))
        print(catalog.summary().model_dump_json())
        if args.stage_demo:
            stage_demo(settings, catalog)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DatasetError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
