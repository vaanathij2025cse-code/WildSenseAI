"""Local release inventory. No download, paid request, training or database changes."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def valid_plan(plan):
    """The BLIND release uses the mission budget cap and regional minima."""
    try:
        selected = plan["selected_sites"]
        ids = {s["site_id"] for s in selected}
        regions = ("CENTRAL", "NORTH", "SOUTH")
        costs = [float(s["audit_cost"]) for s in selected]
        total = math.fsum(costs)
        return (plan["status"] == "optimal" and plan["candidate_scope"] == "BLIND"
                and plan["validation"]["feasible"] is True and plan["budget"] == 30
                and all(ids) and len(selected) == len(ids)
                and all(s["split"] == "BLIND" and s["region"] in regions for s in selected)
                and all(sum(s["region"] == region for s in selected) >= 2 for region in regions)
                and all(math.isfinite(c) and c > 0 for c in costs)
                and total <= 30 and math.isclose(total, float(plan["total_cost"]), abs_tol=1e-8))
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def inspect():
    from backend.api.routes.pilot import status
    from backend.core.config import get_settings
    from backend.engines.research_index import current
    from backend.services.ghost_service import GhostPopulationService

    cfg = get_settings()
    pilot = status(cfg)
    corpus = current(cfg).provenance
    ghost = GhostPopulationService(cfg)
    plan_ok = False
    if ghost.occupancy_status() == "ready":
        plan_ok = valid_plan(ghost.get_verification_plan())
    checks = {
        "frontend": (ROOT / "frontend/dist/index.html").is_file(),
        "pilot_manifest": (cfg.datasets_dir / "pilot/manifest.jsonl").is_file(),
        "pilot_index_and_encoder": pilot["ready"],
        "ghost_zip": cfg.ghost_population_zip_path.is_file(),
        "ghost_official_plan": plan_ok,
        "adaption_verified": corpus.verified and corpus.indexed_rows > 0,
        **pilot["models"],
    }
    if pilot["ready"]:
        from backend.engines.dataset_engine import safe_path
        items = json.loads((ROOT/"outputs/discovery_v2/catalog.json").read_bytes())
        checks["pilot_media"] = bool(items) and all(
            safe_path(cfg.datasets_dir, row["path"]).is_file() for row in items.values())
    return dict(checks=checks, indexed_examples=corpus.indexed_rows if corpus.verified else 0,
                mode="assets present" if all(checks.values()) else "source only or partial",
                guidance="See docs/ASSET_RESTORATION.md. Presence checks do not prove inference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-full", action="store_true")
    opts = parser.parse_args()
    try:
        result = inspect()
    except ImportError as error:
        raise SystemExit(f"Missing dependency {error.name}. See docs/INSTALLATION.md.") from None
    print(json.dumps(result, indent=2))
    sys.exit(int(opts.require_full and not all(result["checks"].values())))
