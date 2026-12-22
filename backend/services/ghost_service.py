"""Service layer for the Ghost Population bonus mission (Phase 4A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.engines.ghost_engine import (
    ARTIFACT_FEATURES,
    ARTIFACT_MANIFEST,
    ARTIFACT_SITES,
    ARTIFACT_SPECIES,
    ARTIFACT_SURVEYS,
    run_ghost_pipeline,
    sha256_file,
)


class GhostDataNotReadyError(FileNotFoundError):
    """Raised when processed Ghost Population artifacts have not been built yet."""


class GhostPopulationService:
    """Read-only query and offline preparation service for ghost_population."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cache: dict[str, tuple[float, Any]] = {}

    @property
    def zip_path(self) -> Path:
        return self.settings.ghost_population_zip_path

    @property
    def processed_dir(self) -> Path:
        return self.settings.ghost_population_processed_dir

    @property
    def data_quality_path(self) -> Path:
        return self.settings.ghost_population_data_quality_path

    @property
    def baseline_path(self) -> Path:
        return self.settings.ghost_population_baseline_path

    def _load_json(self, path: Path) -> Any:
        if not path.is_file():
            raise GhostDataNotReadyError(f"Ghost Population artifact not found: {path.name}")
        mtime = path.stat().st_mtime
        key = str(path.resolve())
        cached = self._cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        self._cache[key] = (mtime, data)
        return data

    def prepare(self) -> dict[str, Any]:
        """Run the idempotent Phase 4A pipeline using configured paths and limits."""
        result = run_ghost_pipeline(
            zip_path=self.zip_path,
            processed_dir=self.processed_dir,
            data_quality_output_path=self.data_quality_path,
            baseline_output_path=self.baseline_path,
            max_zip_bytes=self.settings.ghost_max_zip_bytes,
            max_uncompressed_bytes=self.settings.ghost_max_uncompressed_bytes,
            max_files=self.settings.ghost_max_files,
            max_csv_rows=self.settings.ghost_max_csv_rows,
        )
        self._cache.clear()
        return result

    def get_status(self) -> dict[str, Any]:
        zip_present = self.zip_path.is_file()
        manifest_present = (self.processed_dir / ARTIFACT_MANIFEST).is_file()
        features_present = (self.processed_dir / ARTIFACT_FEATURES).is_file()
        dq_present = self.data_quality_path.is_file()
        bl_present = self.baseline_path.is_file()
        processed_ok = manifest_present and features_present

        zip_sha: str | None = None
        if manifest_present:
            try:
                manifest = self._load_json(self.processed_dir / ARTIFACT_MANIFEST)
                zip_sha = manifest.get("zip_sha256")
            except Exception:
                zip_sha = None
        elif zip_present:
            try:
                zip_sha = sha256_file(self.zip_path)
            except Exception:
                zip_sha = None

        if processed_ok and dq_present and bl_present:
            status = "ready"
            message = "Ghost Population dataset ingested, cleaned, and naive CAL baseline ready."
        elif zip_present:
            status = "raw_only"
            message = (
                "Raw ZIP archive detected. Run scripts/prepare_ghost_dataset.py to build processed artifacts."
            )
        else:
            status = "missing"
            message = "Ghost Population raw ZIP archive not found in datasets/ghost_population/raw/."

        return {
            "namespace": "ghost_population",
            "phase": "4A",
            "status": status,
            "zip_present": zip_present,
            "zip_sha256": zip_sha,
            "processed_artifacts_present": processed_ok,
            "data_quality_report_present": dq_present,
            "baseline_report_present": bl_present,
            "corrected_occupancy_status": "pending_phase_4b",
            "offline_only": True,
            "message": message,
        }

    def get_overview(self) -> dict[str, Any]:
        manifest = self._load_json(self.processed_dir / ARTIFACT_MANIFEST)
        sites = self._load_json(self.processed_dir / ARTIFACT_SITES)
        surveys = self._load_json(self.processed_dir / ARTIFACT_SURVEYS)

        regions_map: dict[str, dict[str, int]] = {}
        for s in sites:
            reg = s["region"]
            bucket = regions_map.setdefault(
                reg, {"region": reg, "total_sites": 0, "cal_sites": 0, "blind_sites": 0}
            )
            bucket["total_sites"] += 1
            if s["split"] == "CAL":
                bucket["cal_sites"] += 1
            else:
                bucket["blind_sites"] += 1

        waves = sorted({s["wave"] for s in surveys if s.get("wave")})
        valid_srvs = sum(1 for s in surveys if s.get("effort_status") == "valid_operational")
        failed_srvs = sum(1 for s in surveys if s.get("effort_status") == "failed_zero_effort")
        counts = manifest["counts"]

        return {
            "namespace": "ghost_population",
            "zip_sha256": manifest["zip_sha256"],
            "total_sites": counts["sites"],
            "total_species": counts["species"],
            "total_regions": len(regions_map),
            "waves": waves,
            "cal_sites": counts["cal_sites"],
            "blind_sites": counts["blind_sites"],
            "cal_blind_mutually_exclusive": manifest["cal_blind_mutually_exclusive"],
            "unique_surveys": counts["surveys"],
            "valid_operational_surveys": valid_srvs,
            "failed_surveys": failed_srvs,
            "unique_detector_outputs": counts["detector_outputs"],
            "unique_habitat_records": counts["habitat"],
            "reference_occupancy_labels": counts["reference_occupancy_cal"],
            "feature_grid_rows": counts["feature_grid_rows"],
            "regions": [regions_map[k] for k in sorted(regions_map.keys())],
            "corrected_occupancy_status": "pending_phase_4b",
        }

    def get_data_quality(self) -> dict[str, Any]:
        return self._load_json(self.data_quality_path)

    def get_baseline(self) -> dict[str, Any]:
        return self._load_json(self.baseline_path)

    def list_sites(
        self,
        *,
        region: str | None = None,
        split: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        sites = self._load_json(self.processed_dir / ARTIFACT_SITES)
        filtered = sites
        if region:
            reg_u = region.strip().upper()
            filtered = [s for s in filtered if s["region"] == reg_u]
        if split:
            sp_u = split.strip().upper()
            filtered = [s for s in filtered if s["split"] == sp_u]
        total = len(filtered)
        return {"total": total, "limit": limit, "offset": offset, "items": filtered[offset : offset + limit]}

    def list_species(self, *, guild: str | None = None) -> dict[str, Any]:
        species = self._load_json(self.processed_dir / ARTIFACT_SPECIES)
        filtered = species
        if guild:
            g_l = guild.strip().lower()
            filtered = [sp for sp in filtered if sp["guild"] == g_l]
        return {"total": len(filtered), "items": filtered}

    def list_surveys(
        self,
        *,
        site_id: str | None = None,
        wave: str | None = None,
        modality: str | None = None,
        effort_status: str | None = None,
        split: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        surveys = self._load_json(self.processed_dir / ARTIFACT_SURVEYS)
        filtered = surveys
        if site_id:
            sid_u = site_id.strip().upper()
            filtered = [s for s in filtered if s["site_id"] == sid_u]
        if wave:
            w_u = wave.strip().upper()
            filtered = [s for s in filtered if s["wave"] == w_u]
        if modality:
            m_l = modality.strip().lower()
            filtered = [s for s in filtered if (s.get("modality") or "") == m_l]
        if effort_status:
            e_l = effort_status.strip().lower()
            filtered = [s for s in filtered if (s.get("effort_status") or "") == e_l]
        if split:
            sp_u = split.strip().upper()
            filtered = [s for s in filtered if s["split"] == sp_u]
        total = len(filtered)
        return {"total": total, "limit": limit, "offset": offset, "items": filtered[offset : offset + limit]}

    def list_features(
        self,
        *,
        site_id: str | None = None,
        species_id: str | None = None,
        wave: str | None = None,
        region: str | None = None,
        split: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        features = self._load_json(self.processed_dir / ARTIFACT_FEATURES)
        filtered = features
        if site_id:
            sid_u = site_id.strip().upper()
            filtered = [f for f in filtered if f["site_id"] == sid_u]
        if species_id:
            spid_u = species_id.strip().upper()
            filtered = [f for f in filtered if f["species_id"] == spid_u]
        if wave:
            w_u = wave.strip().upper()
            filtered = [f for f in filtered if f["wave"] == w_u]
        if region:
            reg_u = region.strip().upper()
            filtered = [f for f in filtered if f["region"] == reg_u]
        if split:
            sp_u = split.strip().upper()
            filtered = [f for f in filtered if f["split"] == sp_u]
        total = len(filtered)
        return {"total": total, "limit": limit, "offset": offset, "items": filtered[offset : offset + limit]}

    def get_permitted_report_path(self, report_name: str) -> Path | None:
        mapping = {
            "data-quality": self.data_quality_path,
            "baseline": self.baseline_path,
        }
        return mapping.get(report_name.strip().lower())
