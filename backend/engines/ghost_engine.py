"""Deterministic offline engine for the Ghost Population bonus mission (Phase 4A).

Handles:
1. Safe ZIP ingestion with allowlist, path traversal guard, resource limits, and SHA-256.
2. Deterministic scientific data cleaning retaining raw values, cleaned values, and flags.
3. Strict CAL/BLIND isolation (labels stored separately from features).
4. Reproducible site-species-wave feature aggregation without target or future-wave leakage.
5. Naive CAL-only detection baseline evaluation (including W0 -> W3 local loss analysis).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_CSV_FILES: tuple[str, ...] = (
    "sites.csv",
    "species.csv",
    "surveys.csv",
    "detector_outputs.csv",
    "habitat_by_wave.csv",
    "reference_occupancy.csv",
)

EXPECTED_UNIQUE_COUNTS: dict[str, int] = {
    "sites.csv": 120,
    "species.csv": 10,
    "habitat_by_wave.csv": 480,
    "surveys.csv": 5760,
    "detector_outputs.csv": 57600,
    "reference_occupancy.csv": 2400,
}

REQUIRED_COLUMNS = {
    "detector_outputs.csv": "survey_id species_id reported_detection model_score event_count".split(),
    "habitat_by_wave.csv": "site_id wave canopy_fraction fragmentation disturbance_index water_availability".split(),
    "reference_occupancy.csv": "site_id species_id wave occupied".split(),
    "sites.csv": "site_id region elevation_m initial_canopy initial_isolation audit_cost".split(),
    "species.csv": "species_id guild audio_suitability camera_suitability conservation_weight".split(),
    "surveys.csv": "survey_id site_id wave replicate modality scheduled_minutes active_minutes noise_index obstruction_index rain_index firmware time_of_day".split(),
}

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-"}
TRUE_TOKENS = {"1", "1.0", "true", "t", "yes", "y"}
FALSE_TOKENS = {"0", "0.0", "false", "f", "no", "n"}

# Processed artifact filenames (under processed_dir)
ARTIFACT_MANIFEST = "manifest.json"
ARTIFACT_SITES = "sites_clean.json"
ARTIFACT_SPECIES = "species_clean.json"
ARTIFACT_HABITAT = "habitat_clean.json"
ARTIFACT_SURVEYS = "surveys_clean.json"
ARTIFACT_DETECTOR = "detector_outputs_clean.json"
ARTIFACT_REF_CAL = "reference_occupancy_cal.json"
ARTIFACT_FEATURES = "features_grid.json"
ARTIFACT_QUARANTINE = "quarantined_records.json"


class GhostIngestionError(ValueError):
    """Raised when a Ghost Population ZIP archive or CSV fails validation."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_id(raw: str | None) -> str:
    if raw is None:
        return ""
    return re.sub(r"\s+", "", raw.strip()).upper()


def _normalize_lower(raw: str | None) -> str:
    if raw is None:
        return ""
    return re.sub(r"\s+", "_", raw.strip().lower())


def _is_missing_token(raw: str | None) -> bool:
    if raw is None:
        return True
    return raw.strip().lower() in MISSING_TOKENS


def _parse_float(raw: str | None) -> tuple[float | None, str | None]:
    """Return (value, flag) where flag is None if valid, 'missing', or 'non_numeric'."""
    if _is_missing_token(raw):
        return None, "missing"
    text = raw.strip()  # type: ignore[union-attr]
    try:
        val = float(text)
    except ValueError:
        return None, "non_numeric"
    if not math.isfinite(val):
        return None, "non_numeric"
    return val, None


def _parse_score_01(raw: str | None) -> tuple[float | None, list[str]]:
    """Parse a model score in [0, 1], supporting percentage formatting like '52.3%'."""
    flags: list[str] = []
    if _is_missing_token(raw):
        return None, ["model_score_missing"]
    text = raw.strip()  # type: ignore[union-attr]
    if text.endswith("%"):
        flags.append("model_score_percentage_converted")
        num_text = text[:-1].strip()
        try:
            val = float(num_text) / 100.0
        except ValueError:
            return None, ["model_score_non_numeric"]
    else:
        try:
            val = float(text)
        except ValueError:
            return None, ["model_score_non_numeric"]
    if not math.isfinite(val):
        return None, ["model_score_non_numeric"]
    if val < 0.0 or val > 1.0:
        flags.append("model_score_out_of_range")
        return None, flags
    return round(val, 6), flags


def _parse_bool_detection(raw: str | None) -> tuple[int | None, list[str]]:
    """Parse mixed boolean reported_detection into 0/1 or None (never coerces missing to 0)."""
    if _is_missing_token(raw):
        return None, ["reported_detection_missing"]
    text = raw.strip().lower()  # type: ignore[union-attr]
    if text in TRUE_TOKENS:
        if text not in {"0", "1"}:
            return 1, ["reported_detection_bool_normalized"]
        return 1, []
    if text in FALSE_TOKENS:
        if text not in {"0", "1"}:
            return 0, ["reported_detection_bool_normalized"]
        return 0, []
    return None, ["reported_detection_invalid"]


def _parse_unit_index(raw: str | None, field: str) -> tuple[float | None, list[str]]:
    val, err = _parse_float(raw)
    if err == "missing":
        return None, [f"{field}_missing"]
    if err == "non_numeric" or val is None:
        return None, [f"{field}_non_numeric"]
    if val < 0.0 or val > 1.0:
        return None, [f"{field}_out_of_range"]
    return round(val, 6), []


def _parse_non_negative_int(raw: str | None, field: str) -> tuple[int | None, list[str]]:
    val, err = _parse_float(raw)
    if err == "missing":
        return None, [f"{field}_missing"]
    if err == "non_numeric" or val is None:
        return None, [f"{field}_non_numeric"]
    if val < 0:
        return None, [f"{field}_negative"]
    if not val.is_integer():
        return None, [f"{field}_fractional"]
    return int(val), []


def safe_read_zip_csvs(
    zip_path: Path,
    *,
    max_zip_bytes: int = 52428800,
    max_uncompressed_bytes: int = 104857600,
    max_files: int = 20,
    max_csv_rows: int = 250000,
) -> tuple[str, dict[str, str], dict[str, list[dict[str, str]]]]:
    """Safely inspect and read the 6 expected CSV files from the official ZIP without extracting arbitrarily."""
    if not zip_path.is_file():
        raise GhostIngestionError(f"ZIP archive not found: {zip_path}")

    zip_size = zip_path.stat().st_size
    if zip_size == 0:
        raise GhostIngestionError("ZIP archive is empty.")
    if zip_size > max_zip_bytes:
        raise GhostIngestionError(
            f"ZIP archive exceeds configured limit ({zip_size} > {max_zip_bytes} bytes)."
        )

    zip_digest = sha256_file(zip_path)
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise GhostIngestionError(f"Corrupted ZIP archive: {exc}") from exc

    file_checksums: dict[str, str] = {}
    raw_tables: dict[str, list[dict[str, str]]] = {}

    with zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise GhostIngestionError(
                f"ZIP contains too many entries ({len(infos)} > {max_files})."
            )

        total_uncompressed = 0
        found_names: dict[str, zipfile.ZipInfo] = {}

        for info in infos:
            member_name = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            # Path traversal guard
            if (
                member_name.startswith("/")
                or member_name.startswith("..")
                or "/../" in member_name
                or ":" in member_name
            ):
                raise GhostIngestionError(f"Unsafe path detected inside ZIP: {info.filename}")

            base = Path(member_name).name
            if base not in EXPECTED_CSV_FILES:
                raise GhostIngestionError(f"Unexpected file inside ZIP archive: {info.filename}")
            if base in found_names:
                raise GhostIngestionError(f"Duplicate CSV entry inside ZIP archive: {base}")

            total_uncompressed += info.file_size
            if total_uncompressed > max_uncompressed_bytes:
                raise GhostIngestionError(
                    f"Uncompressed ZIP size exceeds limit ({total_uncompressed} > {max_uncompressed_bytes} bytes)."
                )
            found_names[base] = info

        missing = [f for f in EXPECTED_CSV_FILES if f not in found_names]
        if missing:
            raise GhostIngestionError(f"ZIP archive missing required CSV files: {missing}")

        for name in EXPECTED_CSV_FILES:
            try:
                raw_bytes = zf.read(found_names[name])
                file_checksums[name] = sha256_bytes(raw_bytes)
                reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig")), strict=True)
                columns = [c.strip() for c in (reader.fieldnames or [])]
                if not all(columns) or len(set(columns)) != len(columns):
                    raise GhostIngestionError(f"Blank or duplicate CSV header in {name}")
                missing_columns = sorted(set(REQUIRED_COLUMNS[name]) - set(columns))
                if missing_columns:
                    raise GhostIngestionError(f"Missing columns in {name}: {missing_columns}")
                reader.fieldnames = columns
                identifiers = [c for c in REQUIRED_COLUMNS[name] if c.endswith("_id") or c == "wave"]
                rows: list[dict[str, str]] = []
                for row in reader:
                    if len(rows) >= max_csv_rows:
                        raise GhostIngestionError(f"CSV {name} exceeds row limit ({max_csv_rows}).")
                    if None in row or None in row.values():
                        raise GhostIngestionError(f"Invalid field count in {name} line {reader.line_num}")
                    if any(_is_missing_token(row[c]) for c in identifiers):
                        raise GhostIngestionError(f"Empty key in {name} line {reader.line_num}")
                    rows.append(row)
                if not rows:
                    raise GhostIngestionError(f"No data rows in {name}")
            except (UnicodeDecodeError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
                raise GhostIngestionError(f"Cannot read {name} as a UTF-8 CSV") from exc
            raw_tables[name] = rows

    return zip_digest, file_checksums, raw_tables


def _deduplicate_by_key(
    records: list[dict[str, Any]],
    key_fn,
    canonical_fn,
    *,
    table_name: str,
    quarantine_bucket: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Collapse equivalent duplicates after normalization; quarantine conflicting duplicates.

    Returns (deduplicated_records, collapsed_extra_rows, conflicting_key_count).
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[key_fn(rec)].append(rec)

    kept: list[dict[str, Any]] = []
    collapsed = 0
    conflicts = 0
    for key, group in groups.items():
        if len(group) == 1:
            kept.append(group[0])
            continue
        signatures = {canonical_fn(item) for item in group}
        if len(signatures) == 1:
            rep = dict(group[0])
            flags = list(rep.get("quality_flags", []))
            flags.append(f"duplicate_collapsed_x{len(group)}")
            rep["quality_flags"] = flags
            kept.append(rep)
            collapsed += len(group) - 1
        else:
            conflicts += 1
            for item in group:
                q_item = dict(item)
                q_item["quarantine_reason"] = f"conflicting_duplicate_in_{table_name}"
                q_item["duplicate_key"] = list(key)
                quarantine_bucket.append(q_item)
    return kept, collapsed, conflicts


def clean_ghost_dataset(
    raw_tables: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    """Run deterministic cleaning rules on all 6 CSV tables."""
    rule_counts: dict[tuple[str, str], int] = Counter()
    rule_desc: dict[tuple[str, str], str] = {}
    quarantine: dict[str, list[dict[str, Any]]] = {k: [] for k in EXPECTED_CSV_FILES}
    missing_counts: dict[str, dict[str, int]] = {k: Counter() for k in EXPECTED_CSV_FILES}  # type: ignore[assignment]
    invalid_fks: dict[str, int] = {}

    def bump(table: str, rule: str, desc: str, n: int = 1) -> None:
        key = (table, rule)
        rule_counts[key] += n
        rule_desc[key] = desc

    # 1. sites.csv
    sites_parsed: list[dict[str, Any]] = []
    for r in raw_tables["sites.csv"]:
        flags: list[str] = []
        raw_sid = r.get("site_id", "")
        sid = _normalize_id(raw_sid)
        if raw_sid != sid:
            flags.append("site_id_normalized")
            bump("sites.csv", "id_normalization", "Trimmed whitespace and uppercased identifiers.")
        raw_reg = r.get("region", "")
        region = raw_reg.strip().upper()
        if raw_reg != region:
            flags.append("region_normalized")
            bump("sites.csv", "region_normalization", "Normalized region casing and whitespace.")
        elev, err = _parse_float(r.get("elevation_m"))
        if err:
            missing_counts["sites.csv"]["elevation_m"] += 1
            flags.append(f"elevation_m_{err}")
        canopy, cflags = _parse_unit_index(r.get("initial_canopy"), "initial_canopy")
        flags.extend(cflags)
        if "initial_canopy_missing" in cflags:
            missing_counts["sites.csv"]["initial_canopy"] += 1
        iso, iflags = _parse_unit_index(r.get("initial_isolation"), "initial_isolation")
        flags.extend(iflags)
        if "initial_isolation_missing" in iflags:
            missing_counts["sites.csv"]["initial_isolation"] += 1
        cost, err = _parse_float(r.get("audit_cost"))
        if err or (cost is not None and cost <= 0):
            if err == "missing":
                missing_counts["sites.csv"]["audit_cost"] += 1
            cost = None
            flags.append("audit_cost_invalid")
            bump("sites.csv", "audit_cost_invalid", "Non-positive or invalid audit cost set to null.")
        sites_parsed.append(
            {
                "site_id": sid,
                "region": region,
                "elevation_m": elev,
                "initial_canopy": canopy,
                "initial_isolation": iso,
                "audit_cost": cost,
                "raw_values": dict(r),
                "quality_flags": flags,
            }
        )
    sites_clean, sites_dup, sites_conf = _deduplicate_by_key(
        sites_parsed,
        lambda x: (x["site_id"],),
        lambda x: (x["region"], x["elevation_m"], x["initial_canopy"], x["initial_isolation"], x["audit_cost"]),
        table_name="sites.csv",
        quarantine_bucket=quarantine["sites.csv"],
    )
    if sites_dup:
        bump("sites.csv", "duplicate_collapsed", "Equivalent duplicate site rows collapsed.", sites_dup)
    valid_site_ids = {s["site_id"] for s in sites_clean}

    # 2. species.csv
    species_parsed: list[dict[str, Any]] = []
    for r in raw_tables["species.csv"]:
        flags = []
        raw_sp = r.get("species_id", "")
        spid = _normalize_id(raw_sp)
        if raw_sp != spid:
            flags.append("species_id_normalized")
            bump("species.csv", "id_normalization", "Trimmed whitespace and uppercased identifiers.")
        guild = _normalize_lower(r.get("guild"))
        audio_s, aflags = _parse_unit_index(r.get("audio_suitability"), "audio_suitability")
        cam_s, cflags = _parse_unit_index(r.get("camera_suitability"), "camera_suitability")
        flags.extend(aflags + cflags)
        cw, err = _parse_float(r.get("conservation_weight"))
        if err or (cw is not None and cw <= 0):
            cw = None
            flags.append("conservation_weight_invalid")
        species_parsed.append(
            {
                "species_id": spid,
                "guild": guild,
                "audio_suitability": audio_s,
                "camera_suitability": cam_s,
                "conservation_weight": cw,
                "raw_values": dict(r),
                "quality_flags": flags,
            }
        )
    species_clean, sp_dup, sp_conf = _deduplicate_by_key(
        species_parsed,
        lambda x: (x["species_id"],),
        lambda x: (x["guild"], x["audio_suitability"], x["camera_suitability"], x["conservation_weight"]),
        table_name="species.csv",
        quarantine_bucket=quarantine["species.csv"],
    )
    valid_species_ids = {s["species_id"] for s in species_clean}

    # 3. habitat_by_wave.csv
    hab_parsed: list[dict[str, Any]] = []
    hab_fk_bad = 0
    for r in raw_tables["habitat_by_wave.csv"]:
        flags = []
        raw_sid = r.get("site_id", "")
        sid = _normalize_id(raw_sid)
        raw_w = r.get("wave", "")
        wave = _normalize_id(raw_w)
        if raw_sid != sid or raw_w != wave:
            flags.append("id_or_wave_normalized")
            bump("habitat_by_wave.csv", "id_wave_normalization", "Normalized site_id/wave whitespace and casing.")
        if sid not in valid_site_ids:
            hab_fk_bad += 1
            q = {"raw_values": dict(r), "quarantine_reason": "invalid_site_id_fk", "site_id": sid, "wave": wave}
            quarantine["habitat_by_wave.csv"].append(q)
            continue

        row_clean: dict[str, Any] = {"site_id": sid, "wave": wave}
        for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
            val, vflags = _parse_unit_index(r.get(col), col)
            row_clean[col] = val
            flags.extend(vflags)
            if f"{col}_missing" in vflags:
                missing_counts["habitat_by_wave.csv"][col] += 1
                bump("habitat_by_wave.csv", "missing_habitat_index", "Empty/NA/NULL habitat indices retained as null.")
            if f"{col}_out_of_range" in vflags:
                bump("habitat_by_wave.csv", "habitat_index_out_of_range", "Habitat indices outside [0, 1] set to null and flagged.")
        row_clean["raw_values"] = dict(r)
        row_clean["quality_flags"] = flags
        hab_parsed.append(row_clean)
    invalid_fks["habitat_by_wave.csv"] = hab_fk_bad
    hab_clean, hab_dup, hab_conf = _deduplicate_by_key(
        hab_parsed,
        lambda x: (x["site_id"], x["wave"]),
        lambda x: (x["canopy_fraction"], x["fragmentation"], x["disturbance_index"], x["water_availability"]),
        table_name="habitat_by_wave.csv",
        quarantine_bucket=quarantine["habitat_by_wave.csv"],
    )
    if hab_dup:
        bump("habitat_by_wave.csv", "duplicate_collapsed", "Equivalent duplicate habitat rows collapsed after normalization.", hab_dup)

    # 4. reference_occupancy.csv (CAL ground truth — kept isolated)
    ref_parsed: list[dict[str, Any]] = []
    ref_fk_bad = 0
    for r in raw_tables["reference_occupancy.csv"]:
        flags = []
        sid = _normalize_id(r.get("site_id"))
        spid = _normalize_id(r.get("species_id"))
        wave = _normalize_id(r.get("wave"))
        if sid not in valid_site_ids or spid not in valid_species_ids:
            ref_fk_bad += 1
            quarantine["reference_occupancy.csv"].append(
                {"raw_values": dict(r), "quarantine_reason": "invalid_fk"}
            )
            continue
        occ, oflags = _parse_bool_detection(r.get("occupied"))
        if occ is None:
            quarantine["reference_occupancy.csv"].append(
                {"raw_values": dict(r), "quarantine_reason": "invalid_occupied_label"}
            )
            continue
        flags.extend(oflags)
        ref_parsed.append(
            {"site_id": sid, "species_id": spid, "wave": wave, "occupied": occ, "quality_flags": flags}
        )
    invalid_fks["reference_occupancy.csv"] = ref_fk_bad
    ref_clean, ref_dup, ref_conf = _deduplicate_by_key(
        ref_parsed,
        lambda x: (x["site_id"], x["species_id"], x["wave"]),
        lambda x: (x["occupied"],),
        table_name="reference_occupancy.csv",
        quarantine_bucket=quarantine["reference_occupancy.csv"],
    )

    # Derive CAL / BLIND strictly from reference_occupancy.csv
    cal_site_ids = sorted({r["site_id"] for r in ref_clean})
    cal_set = set(cal_site_ids)
    blind_site_ids = sorted(valid_site_ids - cal_set)
    overlap = cal_set & set(blind_site_ids)
    for s in sites_clean:
        s["split"] = "CAL" if s["site_id"] in cal_set else "BLIND"

    # 5. surveys.csv
    srv_parsed: list[dict[str, Any]] = []
    srv_fk_bad = 0
    for r in raw_tables["surveys.csv"]:
        flags = []
        raw_srvid = r.get("survey_id", "")
        srvid = _normalize_id(raw_srvid)
        raw_sid = r.get("site_id", "")
        sid = _normalize_id(raw_sid)
        raw_w = r.get("wave", "")
        wave = _normalize_id(raw_w)
        raw_mod = r.get("modality", "")
        modality = _normalize_lower(raw_mod)
        raw_fw = r.get("firmware", "")
        firmware = _normalize_id(raw_fw)
        raw_tod = r.get("time_of_day", "")
        tod = _normalize_lower(raw_tod)

        if (
            raw_srvid != srvid
            or raw_sid != sid
            or raw_w != wave
            or raw_mod != modality
            or raw_fw != firmware
            or raw_tod != tod
        ):
            flags.append("categorical_or_id_normalized")
            bump("surveys.csv", "id_categorical_normalization", "Normalized whitespace and casing on survey identifiers and categorical fields.")

        if sid not in valid_site_ids:
            srv_fk_bad += 1
            quarantine["surveys.csv"].append(
                {"raw_values": dict(r), "quarantine_reason": "invalid_site_id_fk"}
            )
            continue

        rep_val, rep_err = _parse_float(r.get("replicate"))
        replicate = int(round(rep_val)) if (rep_val is not None and rep_err is None and rep_val > 0) else None

        sched, s_err = _parse_float(r.get("scheduled_minutes"))
        if s_err or sched is None or sched <= 0:
            if s_err == "missing":
                missing_counts["surveys.csv"]["scheduled_minutes"] += 1
            sched = None
            flags.append("scheduled_minutes_invalid")
            bump("surveys.csv", "scheduled_minutes_invalid", "Non-positive or missing scheduled_minutes flagged.")

        active, a_err = _parse_float(r.get("active_minutes"))
        effort_status = "valid_operational"
        if a_err == "missing":
            missing_counts["surveys.csv"]["active_minutes"] += 1
            active = None
            flags.append("active_minutes_missing")
            effort_status = "missing_effort"
            bump("surveys.csv", "active_minutes_missing", "Missing active_minutes retained as null; excluded from valid baseline visits.")
        elif a_err == "non_numeric" or active is None:
            active = None
            flags.append("active_minutes_non_numeric")
            effort_status = "invalid_duration"
            bump("surveys.csv", "active_minutes_invalid", "Non-numeric active_minutes flagged.")
        elif active < 0:
            flags.append("active_minutes_negative")
            active = None
            effort_status = "invalid_duration"
            bump("surveys.csv", "active_minutes_negative", "Negative active_minutes set to null and marked invalid_duration.")
        elif active == 0:
            flags.append("zero_active_minutes")
            effort_status = "failed_zero_effort"
            bump("surveys.csv", "zero_active_minutes", "Surveys with active_minutes == 0 classified as failed_zero_effort.")
        elif sched is not None and active > sched:
            flags.append("active_exceeds_scheduled")
            effort_status = "invalid_active_gt_scheduled"
            bump("surveys.csv", "active_exceeds_scheduled", "Surveys where active_minutes > scheduled_minutes flagged and excluded from valid visits.")

        noise, nflags = _parse_unit_index(r.get("noise_index"), "noise_index")
        obstr, oflags = _parse_unit_index(r.get("obstruction_index"), "obstruction_index")
        rain, rflags = _parse_unit_index(r.get("rain_index"), "rain_index")
        for fld, flist in (("noise_index", nflags), ("obstruction_index", oflags), ("rain_index", rflags)):
            flags.extend(flist)
            if f"{fld}_missing" in flist:
                missing_counts["surveys.csv"][fld] += 1
                bump("surveys.csv", "missing_env_index", "Empty/NA/NULL environmental indices retained as null.")
            if f"{fld}_out_of_range" in flist:
                bump("surveys.csv", "env_index_out_of_range", "Environmental indices outside [0, 1] set to null and flagged.")

        srv_parsed.append(
            {
                "survey_id": srvid,
                "site_id": sid,
                "split": "CAL" if sid in cal_set else "BLIND",
                "wave": wave,
                "replicate": replicate,
                "modality": modality or None,
                "scheduled_minutes": sched,
                "active_minutes": active,
                "effort_status": effort_status,
                "noise_index": noise,
                "obstruction_index": obstr,
                "rain_index": rain,
                "firmware": firmware or None,
                "time_of_day": tod or None,
                "raw_values": dict(r),
                "quality_flags": flags,
            }
        )
    invalid_fks["surveys.csv"] = srv_fk_bad
    surveys_clean, srv_dup, srv_conf = _deduplicate_by_key(
        srv_parsed,
        lambda x: (x["survey_id"],),
        lambda x: (
            x["site_id"],
            x["wave"],
            x["replicate"],
            x["modality"],
            x["scheduled_minutes"],
            x["active_minutes"],
            x["noise_index"],
            x["obstruction_index"],
            x["rain_index"],
            x["firmware"],
            x["time_of_day"],
        ),
        table_name="surveys.csv",
        quarantine_bucket=quarantine["surveys.csv"],
    )
    if srv_dup:
        bump("surveys.csv", "duplicate_collapsed", "Equivalent duplicate survey rows collapsed after normalization.", srv_dup)
    valid_survey_ids = {s["survey_id"] for s in surveys_clean}

    # 6. detector_outputs.csv
    det_parsed: list[dict[str, Any]] = []
    det_fk_bad = 0
    for r in raw_tables["detector_outputs.csv"]:
        flags = []
        raw_srvid = r.get("survey_id", "")
        srvid = _normalize_id(raw_srvid)
        raw_sp = r.get("species_id", "")
        spid = _normalize_id(raw_sp)
        if raw_srvid != srvid or raw_sp != spid:
            flags.append("id_normalized")
            bump("detector_outputs.csv", "id_normalization", "Trimmed whitespace and uppercased survey_id/species_id.")

        if srvid not in valid_survey_ids or spid not in valid_species_ids:
            det_fk_bad += 1
            quarantine["detector_outputs.csv"].append(
                {"raw_values": dict(r), "quarantine_reason": "invalid_fk", "survey_id": srvid, "species_id": spid}
            )
            continue

        rep_det, dflags = _parse_bool_detection(r.get("reported_detection"))
        flags.extend(dflags)
        if "reported_detection_missing" in dflags:
            missing_counts["detector_outputs.csv"]["reported_detection"] += 1
            bump("detector_outputs.csv", "reported_detection_missing", "Missing reported_detection retained as null (never coerced to 0).")
        if "reported_detection_bool_normalized" in dflags:
            bump("detector_outputs.csv", "boolean_normalized", "Normalized string booleans (true/false/yes/no) to 1/0.")
        if "reported_detection_invalid" in dflags:
            bump("detector_outputs.csv", "reported_detection_invalid", "Unrecognized reported_detection set to null and flagged.")

        score, sflags = _parse_score_01(r.get("model_score"))
        flags.extend(sflags)
        if "model_score_missing" in sflags:
            missing_counts["detector_outputs.csv"]["model_score"] += 1
            bump("detector_outputs.csv", "model_score_missing", "Empty/NA/NULL model_score retained as null.")
        if "model_score_percentage_converted" in sflags:
            bump("detector_outputs.csv", "percentage_score_converted", "Converted percentage-formatted model_score (e.g. 52.3%) to [0, 1].")
        if "model_score_out_of_range" in sflags:
            bump("detector_outputs.csv", "model_score_out_of_range", "Out-of-range model_score (<0 or >1) set to null and flagged.")

        ev, eflags = _parse_non_negative_int(r.get("event_count"), "event_count")
        flags.extend(eflags)
        if "event_count_missing" in eflags:
            missing_counts["detector_outputs.csv"]["event_count"] += 1
            bump("detector_outputs.csv", "event_count_missing", "Empty/NA/NULL event_count retained as null.")
        if "event_count_negative" in eflags:
            bump("detector_outputs.csv", "event_count_negative", "Negative event_count set to null and flagged.")

        if "event_count_fractional" in eflags:
            bump("detector_outputs.csv", "event_count_fractional", "Fractional event count retained as null.")
        det_parsed.append(
            {
                "survey_id": srvid,
                "species_id": spid,
                "reported_detection": rep_det,
                "model_score": score,
                "event_count": ev,
                "raw_values": dict(r),
                "quality_flags": flags,
            }
        )
    invalid_fks["detector_outputs.csv"] = det_fk_bad
    det_clean, det_dup, det_conf = _deduplicate_by_key(
        det_parsed,
        lambda x: (x["survey_id"], x["species_id"]),
        lambda x: (x["reported_detection"], x["model_score"], x["event_count"]),
        table_name="detector_outputs.csv",
        quarantine_bucket=quarantine["detector_outputs.csv"],
    )
    if det_dup:
        bump("detector_outputs.csv", "duplicate_collapsed", "Equivalent duplicate detector rows collapsed after normalization.", det_dup)

    def make_check(table: str, unique_rows: int, dup_collapsed: int, conf_keys: int) -> dict[str, Any]:
        exp = EXPECTED_UNIQUE_COUNTS.get(table)
        return {
            "table": table,
            "raw_rows": len(raw_tables[table]),
            "unique_rows": unique_rows,
            "duplicate_rows_collapsed": dup_collapsed,
            "conflicting_duplicate_keys": conf_keys,
            "quarantined_rows": len(quarantine[table]),
            "expected_unique_rows": exp,
            "matches_expectation": (unique_rows == exp) if exp is not None else None,
        }

    table_checks = [
        make_check("sites.csv", len(sites_clean), sites_dup, sites_conf),
        make_check("species.csv", len(species_clean), sp_dup, sp_conf),
        make_check("habitat_by_wave.csv", len(hab_clean), hab_dup, hab_conf),
        make_check("surveys.csv", len(surveys_clean), srv_dup, srv_conf),
        make_check("detector_outputs.csv", len(det_clean), det_dup, det_conf),
        make_check("reference_occupancy.csv", len(ref_clean), ref_dup, ref_conf),
    ]

    cleaning_rules = [
        {
            "table": table,
            "rule": rule,
            "affected_records": count,
            "description": rule_desc[(table, rule)],
        }
        for (table, rule), count in sorted(rule_counts.items())
    ]

    warnings: list[str] = []
    if overlap:
        warnings.append(f"CAL/BLIND overlap detected: {sorted(overlap)}")
    for tc in table_checks:
        if tc["matches_expectation"] is False:
            warnings.append(
                f"{tc['table']}: unique_rows={tc['unique_rows']} differs from audit expectation={tc['expected_unique_rows']}."
            )
        if tc["conflicting_duplicate_keys"] > 0:
            warnings.append(
                f"{tc['table']}: {tc['conflicting_duplicate_keys']} conflicting duplicate keys quarantined."
            )

    return {
        "sites": sorted(sites_clean, key=lambda x: x["site_id"]),
        "species": sorted(species_clean, key=lambda x: x["species_id"]),
        "habitat": sorted(hab_clean, key=lambda x: (x["site_id"], x["wave"])),
        "surveys": sorted(surveys_clean, key=lambda x: x["survey_id"]),
        "detector_outputs": sorted(det_clean, key=lambda x: (x["survey_id"], x["species_id"])),
        "reference_occupancy_cal": sorted(
            ref_clean, key=lambda x: (x["site_id"], x["species_id"], x["wave"])
        ),
        "quarantine": quarantine,
        "cal_site_ids": cal_site_ids,
        "blind_site_ids": blind_site_ids,
        "cal_blind_mutually_exclusive": len(overlap) == 0,
        "table_checks": table_checks,
        "cleaning_rules": cleaning_rules,
        "missing_value_counts": {k: dict(v) for k, v in missing_counts.items()},
        "invalid_foreign_keys": invalid_fks,
        "warnings": warnings,
    }


def _safe_mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _is_valid_survey_visit(survey: dict[str, Any]) -> bool:
    sched = survey.get("scheduled_minutes")
    active = survey.get("active_minutes")
    return (
        survey.get("effort_status") == "valid_operational"
        and sched is not None
        and active is not None
        and 0 < active <= sched
    )


def build_feature_grid(cleaned: dict[str, Any]) -> list[dict[str, Any]]:
    """Build reproducible (site_id, species_id, wave) feature grid without any target or future-wave leakage."""
    sites_map = {s["site_id"]: s for s in cleaned["sites"]}
    species_map = {sp["species_id"]: sp for sp in cleaned["species"]}
    hab_map = {(h["site_id"], h["wave"]): h for h in cleaned["habitat"]}

    # Determine waves purely from operational surveys and habitat records (never from labels)
    waves = sorted(
        {s["wave"] for s in cleaned["surveys"] if s.get("wave")}
        | {h["wave"] for h in cleaned["habitat"] if h.get("wave")}
    )

    surveys_by_site_wave: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    survey_by_id: dict[str, dict[str, Any]] = {}
    for srv in cleaned["surveys"]:
        surveys_by_site_wave[(srv["site_id"], srv["wave"])].append(srv)
        survey_by_id[srv["survey_id"]] = srv

    det_by_pair: dict[tuple[str, str], dict[str, Any]] = {
        (d["survey_id"], d["species_id"]): d for d in cleaned["detector_outputs"]
    }

    features: list[dict[str, Any]] = []
    for site_id in sorted(sites_map.keys()):
        site = sites_map[site_id]
        for wave in waves:
            srvs = surveys_by_site_wave.get((site_id, wave), [])
            hab = hab_map.get((site_id, wave))

            total_sched_surveys = len(srvs)
            valid_srvs = [s for s in srvs if _is_valid_survey_visit(s)]
            failed_srvs = [s for s in srvs if s.get("effort_status") == "failed_zero_effort"]

            sched_mins = [s["scheduled_minutes"] for s in srvs if s.get("scheduled_minutes") is not None]
            active_mins = [s["active_minutes"] for s in srvs if s.get("active_minutes") is not None]
            total_sched_min = round(sum(sched_mins), 2) if sched_mins else None
            total_active_min = round(sum(active_mins), 2) if active_mins else None
            effort_ratio = (
                round(total_active_min / total_sched_min, 6)
                if (total_sched_min is not None and total_sched_min > 0 and total_active_min is not None)
                else None
            )

            noise_vals = [s["noise_index"] for s in srvs if s.get("noise_index") is not None]
            obstr_vals = [s["obstruction_index"] for s in srvs if s.get("obstruction_index") is not None]
            rain_vals = [s["rain_index"] for s in srvs if s.get("rain_index") is not None]
            fw_dist = dict(sorted(Counter(s["firmware"] for s in srvs if s.get("firmware")).items()))
            tod_dist = dict(sorted(Counter(s["time_of_day"] for s in srvs if s.get("time_of_day")).items()))
            srv_quality_issues = sum(len(s.get("quality_flags", [])) for s in srvs)

            for species_id in sorted(species_map.keys()):
                sp = species_map[species_id]

                valid_det_count = 0
                pos_det_count = 0
                missing_obs_count = 0
                audio_valid = 0
                audio_pos = 0
                cam_valid = 0
                cam_pos = 0
                valid_scores: list[float] = []
                valid_events: list[int] = []
                det_quality_issues = 0

                for srv in srvs:
                    det = det_by_pair.get((srv["survey_id"], species_id))
                    if det is None:
                        missing_obs_count += 1
                        continue
                    det_quality_issues += len(det.get("quality_flags", []))
                    is_valid_visit = _is_valid_survey_visit(srv)
                    rep_det = det.get("reported_detection")
                    if is_valid_visit and rep_det is not None:
                        valid_det_count += 1
                        if rep_det == 1:
                            pos_det_count += 1
                        if srv.get("modality") == "audio":
                            audio_valid += 1
                            if rep_det == 1:
                                audio_pos += 1
                        elif srv.get("modality") == "camera":
                            cam_valid += 1
                            if rep_det == 1:
                                cam_pos += 1
                    elif rep_det is None:
                        missing_obs_count += 1

                    if is_valid_visit and det.get("model_score") is not None:
                        valid_scores.append(det["model_score"])
                    if is_valid_visit and det.get("event_count") is not None:
                        valid_events.append(det["event_count"])

                canopy = hab.get("canopy_fraction") if hab else None
                frag = hab.get("fragmentation") if hab else None
                disturb = hab.get("disturbance_index") if hab else None
                water = hab.get("water_availability") if hab else None

                missing_indicators = {
                    "habitat_missing": hab is None,
                    "canopy_fraction_missing": canopy is None,
                    "fragmentation_missing": frag is None,
                    "disturbance_index_missing": disturb is None,
                    "water_availability_missing": water is None,
                    "noise_index_missing": len(noise_vals) == 0,
                    "obstruction_index_missing": len(obstr_vals) == 0,
                    "rain_index_missing": len(rain_vals) == 0,
                    "no_valid_detection_visits": valid_det_count == 0,
                    "no_valid_model_scores": len(valid_scores) == 0,
                }

                features.append(
                    {
                        "site_id": site_id,
                        "region": site["region"],
                        "split": site["split"],
                        "species_id": species_id,
                        "guild": sp["guild"],
                        "wave": wave,
                        "conservation_weight": sp["conservation_weight"],
                        "audio_suitability": sp["audio_suitability"],
                        "camera_suitability": sp["camera_suitability"],
                        "total_scheduled_surveys": total_sched_surveys,
                        "valid_operational_surveys": len(valid_srvs),
                        "failed_surveys": len(failed_srvs),
                        "missing_observation_count": missing_obs_count,
                        "total_scheduled_minutes": total_sched_min,
                        "total_active_minutes": total_active_min,
                        "operational_effort_ratio": effort_ratio,
                        "valid_detection_count": valid_det_count,
                        "positive_detection_count": pos_det_count,
                        "detection_rate": (
                            round(pos_det_count / valid_det_count, 6) if valid_det_count > 0 else None
                        ),
                        "mean_valid_model_score": _safe_mean(valid_scores),
                        "max_valid_model_score": round(max(valid_scores), 6) if valid_scores else None,
                        "event_count_sum": float(sum(valid_events)) if valid_events else None,
                        "event_count_mean": (
                            round(sum(valid_events) / len(valid_events), 6) if valid_events else None
                        ),
                        "audio_valid_detections": audio_valid,
                        "audio_positive_detections": audio_pos,
                        "audio_detection_rate": (
                            round(audio_pos / audio_valid, 6) if audio_valid > 0 else None
                        ),
                        "camera_valid_detections": cam_valid,
                        "camera_positive_detections": cam_pos,
                        "camera_detection_rate": (
                            round(cam_pos / cam_valid, 6) if cam_valid > 0 else None
                        ),
                        "noise_index_mean": _safe_mean(noise_vals),
                        "obstruction_index_mean": _safe_mean(obstr_vals),
                        "rain_index_mean": _safe_mean(rain_vals),
                        "firmware_distribution": fw_dist,
                        "time_of_day_distribution": tod_dist,
                        "canopy_fraction": canopy,
                        "fragmentation": frag,
                        "disturbance_index": disturb,
                        "water_availability": water,
                        "elevation_m": site["elevation_m"],
                        "initial_isolation": site["initial_isolation"],
                        "audit_cost": site["audit_cost"],
                        "quality_issue_count": srv_quality_issues + det_quality_issues,
                        "missingness_indicators": missing_indicators,
                    }
                )
    return features


def _compute_cls_metrics(pairs: list[tuple[int | None, int]]) -> dict[str, Any]:
    """Compute binary classification metrics from (y_pred_or_none, y_true) pairs."""
    total = len(pairs)
    eval_pairs = [(p, t) for p, t in pairs if p is not None]
    excluded = total - len(eval_pairs)
    tp = sum(1 for p, t in eval_pairs if p == 1 and t == 1)
    tn = sum(1 for p, t in eval_pairs if p == 0 and t == 0)
    fp = sum(1 for p, t in eval_pairs if p == 1 and t == 0)
    fn = sum(1 for p, t in eval_pairs if p == 0 and t == 1)
    n = len(eval_pairs)

    acc = round((tp + tn) / n, 6) if n > 0 else None
    prec = round(tp / (tp + fp), 6) if (tp + fp) > 0 else None
    rec = round(tp / (tp + fn), 6) if (tp + fn) > 0 else None
    f1 = (
        round(2 * prec * rec / (prec + rec), 6)
        if (prec is not None and rec is not None and (prec + rec) > 0)
        else None
    )
    tnr = tn / (tn + fp) if (tn + fp) > 0 else None
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    bal_acc = round((tpr + tnr) / 2.0, 6) if (tpr is not None and tnr is not None) else None
    fpr = round(fp / (fp + tn), 6) if (fp + tn) > 0 else None
    fnr = round(fn / (fn + tp), 6) if (fn + tp) > 0 else None

    return {
        "evaluated_pairs": n,
        "excluded_no_valid_visit": excluded,
        "total_pairs": total,
        "coverage": round(n / total, 6) if total > 0 else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "detected_pairs": sum(1 for p, _ in eval_pairs if p == 1),
        "occupied_pairs": sum(1 for _, t in eval_pairs if t == 1),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "balanced_accuracy": bal_acc,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
    }


def evaluate_naive_baseline(
    cleaned: dict[str, Any],
    features: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate naive any-valid-visit detection baseline strictly on CAL labels."""
    feat_map = {(f["site_id"], f["species_id"], f["wave"]): f for f in features}
    ref_cal = cleaned["reference_occupancy_cal"]

    all_pairs: list[tuple[int | None, int]] = []
    by_wave_pairs: dict[str, list[tuple[int | None, int]]] = defaultdict(list)
    by_region_pairs: dict[str, list[tuple[int | None, int]]] = defaultdict(list)
    by_species_pairs: dict[str, list[tuple[int | None, int]]] = defaultdict(list)

    pred_lookup: dict[tuple[str, str], dict[str, tuple[int | None, int]]] = defaultdict(dict)

    for rec in ref_cal:
        key = (rec["site_id"], rec["species_id"], rec["wave"])
        feat = feat_map.get(key)
        y_true = int(rec["occupied"])
        if feat is None or feat["valid_detection_count"] == 0:
            y_pred: int | None = None
        else:
            y_pred = 1 if feat["positive_detection_count"] > 0 else 0

        all_pairs.append((y_pred, y_true))
        by_wave_pairs[rec["wave"]].append((y_pred, y_true))
        by_region_pairs[feat["region"] if feat else "UNKNOWN"].append((y_pred, y_true))
        by_species_pairs[rec["species_id"]].append((y_pred, y_true))
        pred_lookup[(rec["site_id"], rec["species_id"])][rec["wave"]] = (y_pred, y_true)

    # Local losses from W0 -> W3
    actual_losses = 0
    apparent_losses = 0
    correct_losses = 0
    false_apparent = 0
    missed_actual = 0
    loss_eval = 0
    loss_excl = 0

    for _pair, wmap in pred_lookup.items():
        if "W0" not in wmap or "W3" not in wmap:
            loss_excl += 1
            continue
        p0, t0 = wmap["W0"]
        p3, t3 = wmap["W3"]
        if p0 is None or p3 is None:
            loss_excl += 1
            continue
        loss_eval += 1
        act_loss = t0 == 1 and t3 == 0
        app_loss = p0 == 1 and p3 == 0
        if act_loss:
            actual_losses += 1
        if app_loss:
            apparent_losses += 1
        if act_loss and app_loss:
            correct_losses += 1
        elif app_loss and not act_loss:
            false_apparent += 1
        elif act_loss and not app_loss:
            missed_actual += 1

    loss_prec = round(correct_losses / apparent_losses, 6) if apparent_losses > 0 else None
    loss_rec = round(correct_losses / actual_losses, 6) if actual_losses > 0 else None

    # Monitoring effort trends by wave (across all sites, no labels involved)
    effort_by_wave: dict[str, dict[str, Any]] = {}
    srvs_by_wave: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for srv in cleaned["surveys"]:
        srvs_by_wave[srv["wave"]].append(srv)
    for w in sorted(srvs_by_wave.keys()):
        ws = srvs_by_wave[w]
        sched = sum(s["scheduled_minutes"] for s in ws if s.get("scheduled_minutes") is not None)
        active = sum(s["active_minutes"] for s in ws if s.get("active_minutes") is not None)
        failed = sum(1 for s in ws if s.get("effort_status") == "failed_zero_effort")
        valid = sum(1 for s in ws if _is_valid_survey_visit(s))
        effort_by_wave[w] = {
            "total_surveys": len(ws),
            "valid_operational_surveys": valid,
            "failed_zero_effort_surveys": failed,
            "total_scheduled_minutes": round(sched, 2),
            "total_active_minutes": round(active, 2),
            "effort_ratio": round(active / sched, 6) if sched > 0 else None,
        }

    return {
        "namespace": "ghost_population",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_evaluated": "CAL",
        "method": "naive_any_valid_visit_detection",
        "note": (
            "Naive detection baseline evaluated strictly on supplied CAL labels. "
            "Observations with zero valid operational visits are excluded and reported in coverage. "
            "Corrected occupancy modeling is pending Phase 4B."
        ),
        "overall": _compute_cls_metrics(all_pairs),
        "local_loss_w0_w3": {
            "wave_start": "W0",
            "wave_end": "W3",
            "evaluated_site_species_pairs": loss_eval,
            "excluded_pairs": loss_excl,
            "actual_local_losses": actual_losses,
            "apparent_local_losses": apparent_losses,
            "correctly_identified_losses": correct_losses,
            "false_apparent_losses": false_apparent,
            "missed_actual_losses": missed_actual,
            "local_loss_precision": loss_prec,
            "local_loss_recall": loss_rec,
        },
        "by_wave": {w: _compute_cls_metrics(by_wave_pairs[w]) for w in sorted(by_wave_pairs.keys())},
        "by_region": {r: _compute_cls_metrics(by_region_pairs[r]) for r in sorted(by_region_pairs.keys())},
        "by_species": {sp: _compute_cls_metrics(by_species_pairs[sp]) for sp in sorted(by_species_pairs.keys())},
        "monitoring_effort_by_wave": effort_by_wave,
    }


def _strip_raw(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "raw_values"} for r in records]


def run_ghost_pipeline(
    *,
    zip_path: Path,
    processed_dir: Path,
    data_quality_output_path: Path,
    baseline_output_path: Path,
    max_zip_bytes: int = 52428800,
    max_uncompressed_bytes: int = 104857600,
    max_files: int = 20,
    max_csv_rows: int = 250000,
) -> dict[str, Any]:
    """Execute the full idempotent Phase 4A pipeline and persist artifacts."""
    zip_sha, file_checksums, raw_tables = safe_read_zip_csvs(
        zip_path,
        max_zip_bytes=max_zip_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_files=max_files,
        max_csv_rows=max_csv_rows,
    )
    cleaned = clean_ghost_dataset(raw_tables)
    features = build_feature_grid(cleaned)
    baseline = evaluate_naive_baseline(cleaned, features)

    generated_at = datetime.now(timezone.utc).isoformat()
    data_quality_report = {
        "namespace": "ghost_population",
        "generated_at": generated_at,
        "zip_filename": zip_path.name,
        "zip_sha256": zip_sha,
        "file_checksums": file_checksums,
        "tables": cleaned["table_checks"],
        "cleaning_rules": cleaned["cleaning_rules"],
        "missing_value_counts": cleaned["missing_value_counts"],
        "invalid_foreign_keys": cleaned["invalid_foreign_keys"],
        "quarantined_counts": {k: len(v) for k, v in cleaned["quarantine"].items()},
        "cal_blind_isolation": {
            "cal_sites": len(cleaned["cal_site_ids"]),
            "blind_sites": len(cleaned["blind_site_ids"]),
            "mutually_exclusive": cleaned["cal_blind_mutually_exclusive"],
            "derivation": "CAL membership derived strictly from sites present in reference_occupancy.csv; BLIND is the complement.",
            "labels_stored_separately": True,
        },
        "warnings": cleaned["warnings"],
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    data_quality_output_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_output_path.parent.mkdir(parents=True, exist_ok=True)

    (processed_dir / ARTIFACT_SITES).write_text(
        json.dumps(_strip_raw(cleaned["sites"]), indent=2), encoding="utf-8"
    )
    (processed_dir / ARTIFACT_SPECIES).write_text(
        json.dumps(_strip_raw(cleaned["species"]), indent=2), encoding="utf-8"
    )
    (processed_dir / ARTIFACT_HABITAT).write_text(
        json.dumps(_strip_raw(cleaned["habitat"]), indent=2), encoding="utf-8"
    )
    (processed_dir / ARTIFACT_SURVEYS).write_text(
        json.dumps(_strip_raw(cleaned["surveys"]), indent=2), encoding="utf-8"
    )
    (processed_dir / ARTIFACT_DETECTOR).write_text(
        json.dumps(_strip_raw(cleaned["detector_outputs"])), encoding="utf-8"
    )
    # Reference labels stored strictly in their own CAL-only artifact
    (processed_dir / ARTIFACT_REF_CAL).write_text(
        json.dumps(cleaned["reference_occupancy_cal"], indent=2), encoding="utf-8"
    )
    (processed_dir / ARTIFACT_FEATURES).write_text(
        json.dumps(features), encoding="utf-8"
    )
    (processed_dir / ARTIFACT_QUARANTINE).write_text(
        json.dumps(cleaned["quarantine"], indent=2), encoding="utf-8"
    )

    manifest = {
        "namespace": "ghost_population",
        "phase": "4A",
        "generated_at": generated_at,
        "zip_filename": zip_path.name,
        "zip_sha256": zip_sha,
        "file_checksums": file_checksums,
        "counts": {
            "sites": len(cleaned["sites"]),
            "species": len(cleaned["species"]),
            "habitat": len(cleaned["habitat"]),
            "surveys": len(cleaned["surveys"]),
            "detector_outputs": len(cleaned["detector_outputs"]),
            "reference_occupancy_cal": len(cleaned["reference_occupancy_cal"]),
            "feature_grid_rows": len(features),
            "cal_sites": len(cleaned["cal_site_ids"]),
            "blind_sites": len(cleaned["blind_site_ids"]),
        },
        "cal_blind_mutually_exclusive": cleaned["cal_blind_mutually_exclusive"],
    }
    (processed_dir / ARTIFACT_MANIFEST).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    data_quality_output_path.write_text(
        json.dumps(data_quality_report, indent=2), encoding="utf-8"
    )
    baseline_output_path.write_text(
        json.dumps(baseline, indent=2), encoding="utf-8"
    )

    return {
        "manifest": manifest,
        "data_quality": data_quality_report,
        "baseline": baseline,
    }
