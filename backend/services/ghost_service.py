"""Service layer for the Ghost Population bonus mission (Phase 4A)."""

from __future__ import annotations

import csv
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
from backend.engines.ghost_intelligence_engine import FEATURE_SCHEMA_HASH, check_artifact_staleness
from backend.engines.ghost_optimizer import (
    compute_site_priorities,
    load_optimization_config,
    optimize_field_verification,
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

    def occupancy_status(self) -> str:
        if not all((self.eval_dir / f"ghost_{name}.csv").is_file()
                   for name in ("occupancy_predictions", "local_loss", "uncertainty")):
            return "pending_phase_4b"
        check = check_artifact_staleness(self.processed_dir, self.settings.ghost_models_dir, self.zip_path)
        return "stale" if check["is_stale"] else "ready"

    def get_status(self) -> dict[str, Any]:
        zip_present = self.zip_path.is_file()
        manifest_present = (self.processed_dir / ARTIFACT_MANIFEST).is_file()
        features_present = (self.processed_dir / ARTIFACT_FEATURES).is_file()
        dq_present = self.data_quality_path.is_file()
        bl_present = self.baseline_path.is_file()
        processed_ok = manifest_present and features_present
        corrected = self.occupancy_status()

        zip_sha: str | None = None
        if manifest_present:
            try:
                manifest = self._load_json(self.processed_dir / ARTIFACT_MANIFEST)
                zip_sha = manifest.get("zip_sha256")
            except Exception:
                zip_sha = None
        if zip_present:
            try:
                actual = sha256_file(self.zip_path)
                processed_ok = processed_ok and actual == zip_sha
                zip_sha = actual
            except OSError:
                processed_ok = False
                zip_sha = None

        if zip_present and processed_ok and dq_present and bl_present:
            status = "ready"
            message = "Ghost Population dataset ingested, cleaned, and naive CAL baseline ready."
            if corrected == "ready":
                message = "Ghost occupancy, local change and uncertainty estimates are available."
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
            "phase": "4D" if corrected == "ready" else "4A",
            "status": status,
            "zip_present": zip_present,
            "zip_sha256": zip_sha,
            "processed_artifacts_present": processed_ok,
            "data_quality_report_present": dq_present,
            "baseline_report_present": bl_present,
            "corrected_occupancy_status": corrected,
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
            "corrected_occupancy_status": self.occupancy_status(),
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
        eval_dir = self.settings.ghost_eval_dir
        mapping = {
            "data-quality": self.data_quality_path,
            "baseline": self.baseline_path,
            "model-comparison": eval_dir / "ghost_model_comparison.json",
            "evaluation": eval_dir / "ghost_evaluation.json",
            "sampling-bias": eval_dir / "ghost_sampling_bias.json",
            "verification-plan": eval_dir / "ghost_verification_plan.json",
        }
        return mapping.get(report_name.strip().lower())

    @property
    def eval_dir(self) -> Path:
        return self.settings.ghost_eval_dir

    def _load_csv_rows(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            raise GhostDataNotReadyError(f"Ghost Population artifact not found: {path.name}")
        mtime = path.stat().st_mtime
        key = f"csv::{path.resolve()}"
        cached = self._cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                parsed: dict[str, Any] = {}
                for k, v in r.items():
                    if v is None or v == "":
                        parsed[k] = None
                    elif v.startswith("{") or v.startswith("["):
                        try:
                            parsed[k] = json.loads(v)
                        except json.JSONDecodeError:
                            parsed[k] = v
                    else:
                        try:
                            fv = float(v)
                            parsed[k] = int(fv) if (fv.is_integer() and "." not in v and "e" not in v.lower()) else fv
                        except ValueError:
                            parsed[k] = v
                rows.append(parsed)
        self._cache[key] = (mtime, rows)
        return rows

    def _filter_sort_page(
        self,
        rows: list[dict[str, Any]],
        *,
        region: str | None = None,
        species_id: str | None = None,
        site_id: str | None = None,
        wave: str | None = None,
        partition: str | None = None,
        change_category: str | None = None,
        sort_by: str | None = None,
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        filtered = rows
        if region:
            u = region.strip().upper()
            filtered = [r for r in filtered if str(r.get("region", "")).upper() == u]
        if species_id:
            u = species_id.strip().upper()
            filtered = [r for r in filtered if str(r.get("species_id", "")).upper() == u]
        if site_id:
            u = site_id.strip().upper()
            filtered = [r for r in filtered if str(r.get("site_id", "")).upper() == u]
        if wave:
            u = wave.strip().upper()
            filtered = [r for r in filtered if str(r.get("wave", "")).upper() == u]
        if partition:
            u = partition.strip().upper()
            filtered = [
                r
                for r in filtered
                if str(r.get("partition", r.get("split", ""))).upper() == u
            ]
        if change_category:
            u = change_category.strip().lower()
            filtered = [r for r in filtered if str(r.get("change_category", "")).lower() == u]

        if sort_by and filtered and sort_by in filtered[0]:
            rev = sort_dir.strip().lower() == "desc"
            filtered = sorted(
                filtered,
                key=lambda x: (x.get(sort_by) is None, x.get(sort_by) if x.get(sort_by) is not None else 0),
                reverse=rev,
            )

        total = len(filtered)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": filtered[offset : offset + limit],
        }

    def get_model_comparison(self) -> dict[str, Any]:
        data = dict(self._load_json(self.eval_dir / "ghost_model_comparison.json"))
        data["staleness"] = check_artifact_staleness(self.processed_dir, self.settings.ghost_models_dir, self.zip_path)
        return data

    def get_evaluation(self) -> dict[str, Any]:
        data = dict(self._load_json(self.eval_dir / "ghost_evaluation.json"))
        data["staleness"] = check_artifact_staleness(self.processed_dir, self.settings.ghost_models_dir, self.zip_path)
        data.pop("nested_validation", None)
        path = self.eval_dir / "ghost_nested_validation.json"
        if path.is_file() and not data["staleness"]["is_stale"]:
            audit = self._load_json(path)
            if (data.get("generated_at")
                    and data["generated_at"] == data["staleness"].get("trained_at")
                    and audit.get("training_run") == data["generated_at"]
                    and audit.get("dataset_zip_sha256") == data.get("dataset_zip_sha256")
                    and audit.get("family") == data.get("selected_model")
                    and audit.get("feature_schema_hash") == FEATURE_SCHEMA_HASH):
                data["nested_validation"] = audit
        return data

    def get_trends(self) -> dict[str, Any]:
        data = dict(self._load_json(self.eval_dir / "ghost_sampling_bias.json"))
        # Keep original local evaluation artifacts intact.
        data["regional_trend_classifications"] = [
            dict(row, trend_classification="lower_effort_coincides_with_decline")
            if row["trend_classification"] == "low_effort_explains_absence" else row
            for row in data["regional_trend_classifications"]
        ]
        return data

    def list_predictions(
        self,
        *,
        region: str | None = None,
        species_id: str | None = None,
        site_id: str | None = None,
        wave: str | None = None,
        partition: str | None = None,
        sort_by: str | None = None,
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        rows = self._load_csv_rows(self.eval_dir / "ghost_occupancy_predictions.csv")
        return self._filter_sort_page(
            rows,
            region=region,
            species_id=species_id,
            site_id=site_id,
            wave=wave,
            partition=partition,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )

    def get_occupancy_summary(
        self,
        *,
        site_id: str | None = None,
        species_id: str | None = None,
        region: str | None = None,
        partition: str | None = None,
    ) -> dict[str, Any]:
        rows = self._load_csv_rows(self.eval_dir / "ghost_occupancy_predictions.csv")
        filtered = self._filter_sort_page(
            rows,
            site_id=site_id,
            species_id=species_id,
            region=region,
            partition=partition,
            limit=10000,
            offset=0,
        )["items"]
        probs = [float(r["occupancy_probability"]) for r in filtered if r.get("occupancy_probability") is not None]
        raw_det = [int(r["raw_detected_flag"]) for r in filtered if r.get("raw_detected_flag") is not None]
        by_wave: dict[str, list[dict[str, Any]]] = {}
        for r in filtered:
            by_wave.setdefault(str(r["wave"]), []).append(r)
        wave_summary = {}
        for w in sorted(by_wave.keys()):
            wl = by_wave[w]
            wp = [float(x["occupancy_probability"]) for x in wl if x.get("occupancy_probability") is not None]
            wd = [int(x["raw_detected_flag"]) for x in wl if x.get("raw_detected_flag") is not None]
            wave_summary[w] = {
                "count": len(wl),
                "mean_occupancy_probability": round(sum(wp) / len(wp), 4) if wp else None,
                "predicted_present_count": sum(1 for x in wl if x.get("predicted_presence") == 1),
                "raw_detected_count": sum(wd),
            }
        return {
            "count": len(filtered),
            "mean_occupancy_probability": round(sum(probs) / len(probs), 4) if probs else None,
            "predicted_present_count": sum(1 for r in filtered if r.get("predicted_presence") == 1),
            "raw_detected_count": sum(raw_det),
            "by_wave": wave_summary,
        }

    def list_local_loss(
        self,
        *,
        region: str | None = None,
        species_id: str | None = None,
        site_id: str | None = None,
        partition: str | None = None,
        change_category: str | None = None,
        sort_by: str | None = "loss_probability",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        rows = self._load_csv_rows(self.eval_dir / "ghost_local_loss.csv")
        page = self._filter_sort_page(
            rows,
            region=region,
            species_id=species_id,
            site_id=site_id,
            partition=partition,
            change_category=change_category,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        cat_counts: dict[str, int] = {}
        for r in rows:
            c = str(r.get("change_category", "unknown"))
            cat_counts[c] = cat_counts.get(c, 0) + 1
        page["category_counts"] = cat_counts
        return page

    def list_uncertainty(
        self,
        *,
        region: str | None = None,
        species_id: str | None = None,
        site_id: str | None = None,
        wave: str | None = None,
        partition: str | None = None,
        sort_by: str | None = "predictive_entropy",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        rows = self._load_csv_rows(self.eval_dir / "ghost_uncertainty.csv")
        return self._filter_sort_page(
            rows,
            region=region,
            species_id=species_id,
            site_id=site_id,
            wave=wave,
            partition=partition,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )

    def get_priority_list(
        self,
        *,
        region: str | None = None,
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        plan = self._load_json(self.eval_dir / "ghost_verification_plan.json")
        cands = plan.get("all_candidate_priorities", [])
        if region:
            u = region.strip().upper()
            cands = [c for c in cands if c.get("region") == u]
        return {
            "total": len(cands),
            "limit": limit,
            "offset": offset,
            "candidate_scope": plan.get("candidate_scope", "BLIND"),
            "config": plan.get("config", {}),
            "items": cands[offset : offset + limit],
        }

    def get_verification_plan(
        self,
        *,
        budget: float | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        base_plan = self._load_json(self.eval_dir / "ghost_verification_plan.json")
        cfg = base_plan.get("config") or load_optimization_config(self.settings.ghost_optimization_config_path)
        official_budget = float(cfg.get("official_budget", 30))
        default_scope = str(cfg.get("default_candidate_scope", "BLIND")).upper()

        req_budget = official_budget if budget is None else float(budget)
        req_scope = default_scope if not scope else scope.strip().upper()

        if abs(req_budget - official_budget) < 1e-9 and req_scope == default_scope:
            return base_plan

        # Re-run exact MILP only (no model retraining!) for dashboard budget/scope experiments
        sites = self._load_json(self.processed_dir / ARTIFACT_SITES)
        species = self._load_json(self.processed_dir / ARTIFACT_SPECIES)
        species_map = {sp["species_id"]: sp for sp in species}
        features = self._load_json(self.processed_dir / ARTIFACT_FEATURES)
        predictions = self._load_csv_rows(self.eval_dir / "ghost_occupancy_predictions.csv")
        local_losses = self._load_csv_rows(self.eval_dir / "ghost_local_loss.csv")
        uncertainty_rows = self._load_csv_rows(self.eval_dir / "ghost_uncertainty.csv")
        priorities = compute_site_priorities(
            sites,
            predictions,
            local_losses,
            uncertainty_rows,
            features,
            species_map,
            cfg,
            candidate_scope=req_scope,
        )
        plan = optimize_field_verification(
            priorities,
            budget=req_budget,
            min_per_region=int(cfg.get("min_sites_per_region", 2)),
            regions=cfg.get("regions", ["CENTRAL", "NORTH", "SOUTH"]),
            candidate_scope=req_scope,
        )
        plan["config"] = cfg
        plan["all_candidate_priorities"] = priorities
        return plan

    def get_export_path(self, artifact: str, fmt: str = "json") -> tuple[Path, str] | None:
        key = artifact.strip().lower()
        f = fmt.strip().lower()
        mapping: dict[tuple[str, str], tuple[Path, str]] = {
            ("data-quality", "json"): (self.data_quality_path, "application/json"),
            ("baseline", "json"): (self.baseline_path, "application/json"),
            ("model-comparison", "json"): (self.eval_dir / "ghost_model_comparison.json", "application/json"),
            ("evaluation", "json"): (self.eval_dir / "ghost_evaluation.json", "application/json"),
            ("sampling-bias", "json"): (self.eval_dir / "ghost_sampling_bias.json", "application/json"),
            ("verification-plan", "json"): (self.eval_dir / "ghost_verification_plan.json", "application/json"),
            ("verification-plan", "csv"): (self.eval_dir / "ghost_verification_plan.csv", "text/csv"),
            ("predictions", "csv"): (self.eval_dir / "ghost_occupancy_predictions.csv", "text/csv"),
            ("blind-predictions", "csv"): (self.eval_dir / "ghost_blind_predictions.csv", "text/csv"),
            ("local-loss", "csv"): (self.eval_dir / "ghost_local_loss.csv", "text/csv"),
            ("uncertainty", "csv"): (self.eval_dir / "ghost_uncertainty.csv", "text/csv"),
        }
        return mapping.get((key, f))
