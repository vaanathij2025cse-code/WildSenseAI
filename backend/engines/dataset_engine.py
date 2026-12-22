"""Local manifest parsing, normalization and bounded media validation."""

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from PIL import Image

from backend.core.config import Settings
from backend.schemas.dataset import DatasetSample, SplitRequest

Annotation = dict[str, str | float | int | bool | None]
MISSING = {"", "na", "n/a", "none", "null", "unknown", "unreported", "-"}
RANKS = {"subspecies", "species", "genus", "family", "order", "class", "phylum", "kingdom"}
MEDIA = {".wav": "audio", ".flac": "audio", ".mp3": "audio", ".ogg": "audio",
         ".jpg": "image", ".jpeg": "image", ".png": "image"}


class DatasetError(ValueError):
    """A manifest or split request cannot be processed as submitted."""


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def safe_path(root: Path, name: str) -> Path:
    parts = name.split("/")
    if (not name or len(name) > 512 or re.search(r'[\x00-\x1f\\:*?"<>|]', name)
            or any(part in {"", ".", ".."} or part.endswith((" ", "."))
                   or PureWindowsPath(part).is_reserved() for part in parts)):
        raise DatasetError("Unsafe relative path")
    try:
        base = root.resolve()
        target = base.joinpath(*parts).resolve()
        if not target.is_relative_to(base):
            raise DatasetError("Path escapes dataset directory")
        return target
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetError("Unsafe relative path") from exc


def _object(pairs: list[tuple[str, object]]) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise DatasetError("Duplicate annotation key")
    return dict(pairs)


def read_manifest(settings: Settings, name: str) -> list[Annotation]:
    path = safe_path(settings.datasets_dir, name)
    try:
        if path.suffix.lower() not in {".csv", ".jsonl"} or not path.is_file():
            raise DatasetError("Expected a local CSV or JSONL manifest")
        with path.open("rb") as f:
            contents = f.read(settings.dataset_manifest_bytes + 1)
        if len(contents) > settings.dataset_manifest_bytes:
            raise DatasetError("Manifest byte limit exceeded")
        stream = io.StringIO(contents.decode("utf-8-sig"), newline="")
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream, strict=True)
            keys = reader.fieldnames or []
            if not keys or len(set(keys)) != len(keys):
                raise DatasetError("Missing or duplicate CSV headers")
            rows = iter(reader)
        else:
            rows = (json.loads(line, object_pairs_hook=_object) for line in stream if line.strip())
        result = []
        for number, row in enumerate(rows, 1):
            if number > settings.dataset_max_rows:
                raise DatasetError("Manifest row limit exceeded")
            if not isinstance(row, dict) or not row or len(row) > 100:
                raise DatasetError(f"Expected 1–100 fields at record {number}")
            for key, value in row.items():
                if (not key or len(key) > 100 or key.strip() != key
                        or isinstance(value, (dict, list))
                        or isinstance(value, float) and not math.isfinite(value)
                        or len(str(value)) > 2048):
                    raise DatasetError(f"Invalid field at record {number}")
                (key + str(value)).encode("utf8")
            result.append(row)
        if not result:
            raise DatasetError("Manifest contains no records")
        return result
    except DatasetError:
        raise
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        raise DatasetError("Unable to read UTF-8 manifest or malformed record") from exc


def text(value: object) -> str | None:
    clean = " ".join(str(value).split())
    return None if clean.casefold() in MISSING else clean


def taxon(value: str) -> str:
    return " ".join(value.replace("_", " ").split()).capitalize()


def normalize(raw: Annotation, number: int, manifest: str) -> DatasetSample:
    errors, warnings = [], []
    fields = {key: text(raw.get(key)) for key in (
        "source_dataset", "source_record_id", "license", "source_url", "common_name",
        "scientific_name", "taxon_rank", "habitat", "biological_label", "recording_group",
    )}
    for key in ("source_dataset", "source_record_id", "license", "source_url", "recording_group"):
        if not fields[key]:
            errors.append("missing_" + key)
    url = fields["source_url"]
    if url:
        try:
            parsed = urlsplit(url)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or parsed.username is not None or " " in url or parsed.port == 0):
                raise ValueError
        except ValueError:
            errors.append("invalid_source_url")
            fields["source_url"] = None
    if fields["license"] and fields["license"].casefold() in {"unspecified", "unlicensed", "tbd"}:
        errors.append("unverified_license")
    for key in ("taxon_rank", "biological_label", "common_name"):
        if fields[key]:
            fields[key] = fields[key].casefold()
    scientific = fields["scientific_name"]
    rank = fields["taxon_rank"]
    if scientific:
        scientific = fields["scientific_name"] = taxon(scientific)
        if not rank:
            warnings.append("missing_taxon_rank")
    else:
        warnings.append("missing_scientific_name")
    if rank and rank not in RANKS:
        errors.append("invalid_taxon_rank")
    if rank in {"species", "subspecies"}:
        words = scientific.split() if scientific else []
        expected = 2 if rank == "species" else 3
        if (len(words) != expected or len(scientific) > 160
                or any(not re.fullmatch(r"[a-zA-Z][a-z-]+", word) for word in words)
                or any(word in {"sp", "spp", "unknown"} for word in words[1:])):
            errors.append("invalid_species_name")
    if not fields["biological_label"]:
        warnings.append("missing_biological_label")
    if not fields["habitat"]:
        warnings.append("missing_habitat")

    timestamp = text(raw.get("capture_timestamp"))
    if timestamp:
        try:
            dt = datetime.fromisoformat(timestamp)
            if dt.tzinfo is None:
                raise ValueError
            timestamp = dt.astimezone(timezone.utc).isoformat()
        except (ValueError, OverflowError):
            errors.append("invalid_timestamp")
            timestamp = None
    else:
        warnings.append("missing_capture_timestamp")
    coords = {}
    for key, limit in (("latitude", 90), ("longitude", 180)):
        value = text(raw.get(key))
        try:
            coord = float(value) if value else None
            if coord is not None and not -limit <= coord <= limit:
                raise ValueError
            coords[key] = coord
        except ValueError:
            errors.append("invalid_" + key)
            coords[key] = None
    if None in coords.values():
        if all(v is None for v in coords.values()):
            warnings.append("missing_location")
        else:
            errors.append("incomplete_location")

    path = str(raw.get("relative_path") or "").strip()
    modality = (text(raw.get("modality")) or MEDIA.get(Path(path).suffix.lower(), "")).lower()
    if modality not in {"audio", "image", "tabular"}:
        errors.append("invalid_modality")
        modality = None
    if path and len(path) > 512:
        raise DatasetError("Relative path exceeds 512 characters")
    if modality == "tabular":
        if path and path != manifest:
            errors.append("tabular_path_must_match_manifest")
        path = manifest
    elif not path:
        errors.append("missing_relative_path")
    identity = [fields["source_dataset"], fields["source_record_id"]]
    sample = DatasetSample(
        sample_id=digest(identity), row_number=number, modality=modality, relative_path=path or None,
        capture_timestamp=timestamp, errors=errors, warnings=warnings, **fields, **coords,
    )
    if modality == "tabular":
        excluded = {"sample_id", "relative_path", "source_dataset", "source_record_id", "source_url",
                    "license", "recording_group", "evaluation_group", "split", "sha256", "modality"}
        # Hash normalized content independently of source IDs and split instructions.
        payload = {k: v for k, v in raw.items() if k not in excluded and text(v)}
        for key in (*fields, *coords, "capture_timestamp"):
            if key in payload:
                payload[key] = getattr(sample, key)
        if not payload:
            sample.errors.append("empty_tabular_record")
        else:
            sample.sha256 = digest(payload)
    return sample


def inspect_media(sample: DatasetSample, data: bytes, settings: Settings) -> None:
    sample.sha256 = hashlib.sha256(data).hexdigest()
    try:
        if sample.modality == "image":
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
                sample.width, sample.height = image.size
                if min(image.size) < 16 or image.width * image.height > settings.dataset_max_pixels:
                    sample.errors.append("invalid_dimensions")
                    return
                image.verify()
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
                image.load()
        else:
            with sf.SoundFile(io.BytesIO(data)) as audio:
                if audio.format not in {"WAV", "WAVEX", "FLAC", "MP3", "OGG"}:
                    sample.errors.append("unsupported_media")
                    return
                sample.sample_rate = audio.samplerate
                if not 8000 <= audio.samplerate <= 192000:
                    sample.errors.append("invalid_sample_rate")
                    return
                if not 1 <= audio.frames <= settings.dataset_max_frames or audio.channels > 8:
                    sample.errors.append("invalid_audio_size")
                    return
                decoded = 0
                for block in audio.blocks(blocksize=32768, dtype="float32"):
                    decoded += len(block)
                    if decoded > audio.frames or not np.isfinite(block).all():
                        raise ValueError
                if decoded != audio.frames:
                    raise ValueError
    except (OSError, RuntimeError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError):
        sample.errors.append("corrupt_media")


def validate_rows(settings: Settings, manifest: str, annotations: list[Annotation]) -> list[DatasetSample]:
    if len(annotations) > settings.dataset_max_rows:
        raise DatasetError("Catalogue exceeds configured row limit")
    remaining = settings.dataset_batch_bytes
    samples = []
    by_hash = defaultdict(list)
    by_identity = defaultdict(list)
    for number, raw in enumerate(annotations, 1):
        sample = normalize(raw, number, manifest)
        samples.append(sample)
        by_identity[sample.sample_id].append(sample)
        if sample.relative_path:
            path = safe_path(settings.datasets_dir, sample.relative_path)
        if sample.modality in {"audio", "image"} and sample.relative_path:
            try:
                if MEDIA.get(path.suffix.lower()) != sample.modality:
                    sample.errors.append("unsupported_media")
                elif not path.is_file():
                    sample.errors.append("missing_media")
                elif path.stat().st_size > settings.dataset_file_bytes:
                    sample.errors.append("file_too_large")
                else:
                    with path.open("rb") as f:
                        data = f.read(min(remaining, settings.dataset_file_bytes) + 1)
                    remaining -= len(data)
                    if remaining < 0:
                        raise DatasetError("Batch byte limit exceeded")
                    if len(data) > settings.dataset_file_bytes:
                        sample.errors.append("file_too_large")
                    else:
                        inspect_media(sample, data, settings)
                        for key in ("sample_rate", "width", "height"):
                            measured = getattr(sample, key)
                            declared = text(raw.get(key))
                            if measured and declared and str(measured) != declared:
                                sample.errors.append(key + "_mismatch")
            except OSError:
                sample.errors.append("unreadable_media")
        expected = text(raw.get("sha256"))
        if expected and expected.lower() != sample.sha256:
            sample.errors.append("checksum_mismatch")
        if sample.sha256:
            by_hash[sample.sha256].append(sample)
    for group in by_identity.values():
        if len(group) > 1:
            for sample in group:
                sample.errors.append("duplicate_source_id")
                sample.sample_id = digest([sample.sample_id, sample.row_number])
    for group in by_hash.values():
        if len(group) > 1:
            conflict = any(len({getattr(s, key) for s in group if getattr(s, key)}) > 1
                           for key in ("scientific_name", "biological_label", "taxon_rank"))
            for sample in group:
                sample.warnings.append("duplicate_sha256")
                if conflict:
                    sample.errors.append("conflicting_annotations")
    return samples


def components(samples: list[DatasetSample]) -> list[list[DatasetSample]]:
    """Union transitive hash/session links before allocating any partition."""
    parents = list(range(len(samples)))

    def root(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for i, row in enumerate(samples):
        for key in (("sha", row.sha256), ("session", row.recording_group.casefold())):
            parents[root(i)] = root(owners.setdefault(key, i))
    groups = defaultdict(list)
    for i, row in enumerate(samples):
        groups[root(i)].append(row)
    return list(groups.values())


def species_key(sample: DatasetSample) -> str | None:
    """Keep subspecies and rankless variants of a withheld binomial out of reference."""
    if not sample.scientific_name:
        return None
    return " ".join(sample.scientific_name.split()[:2])


def prepare_splits(samples: list[DatasetSample], request: SplitRequest) -> SplitRequest:
    """Pin withheld species to test and anchor every known species in reference."""
    valid = [row for row in samples if not row.errors]
    groups = components(valid)
    if len(groups) < 3:
        raise DatasetError("Need at least three independent eligible groups")

    def order(group: list[DatasetSample]) -> str:
        return digest([request.seed, sorted(s.sample_id for s in group)])

    groups.sort(key=order)
    species = {species_key(s) for s in valid if s.taxon_rank in {"species", "subspecies"}}
    if request.held_out_species is None:
        # Prefer withholding fewer independent groups to preserve calibration capacity.
        coverage = Counter(name for group in groups for name in {species_key(s) for s in group})
        ranked = sorted(species, key=lambda name: (coverage[name], digest([request.seed, name])))
        count = min(100, max(1, len(ranked) // 5))
        held = set(ranked[:count]) if len(ranked) >= 2 else set()
    else:
        held = {taxon(name) for name in request.held_out_species}
        if not held <= species or (species and held == species):
            raise DatasetError("Holdouts must be eligible species and leave a known species")
    assigned = {}
    for i, group in enumerate(groups):
        if any(species_key(s) in held for s in group):
            assigned[i] = "test"

    remaining = species - held
    for i, group in enumerate(groups):
        if i in assigned:
            continue
        names = {species_key(s) for s in group if s.taxon_rank in {"species", "subspecies"}}
        if names & remaining:
            assigned[i] = "reference"
            remaining -= names
    if remaining:
        raise DatasetError("Session links prevent reference coverage. Review holdouts")
    free = [i for i in range(len(groups)) if i not in assigned]
    if "reference" not in assigned.values() and free:
        assigned[free.pop()] = "reference"
    if "test" not in assigned.values() and free:
        assigned[free.pop()] = "test"
    if not free:
        raise DatasetError("Insufficient independent groups after reserving reference and test")
    target = max(1, round(len(groups) * 0.2))
    for i in free[:target]:
        assigned[i] = "calibration"
    extra_test = max(0, target - list(assigned.values()).count("test"))
    for j, i in enumerate(free[target:]):
        assigned[i] = "test" if j < extra_test else "reference"

    for i, group in enumerate(groups):
        for sample in group:
            sample.split = assigned[i]
            if species_key(sample) in held:
                sample.evaluation_group = "held_out"
            elif sample.taxon_rank in {"species", "subspecies"}:
                sample.evaluation_group = "known"
            else:
                sample.evaluation_group = "unlabelled" if not sample.biological_label else "other"
    return request.model_copy(update={"held_out_species": sorted(held)})
