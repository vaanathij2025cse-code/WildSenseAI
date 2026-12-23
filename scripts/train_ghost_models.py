"""Reproducible CLI to train, validate, and generate all Ghost Population Phase 4B-4D artifacts.

Usage (Windows PowerShell):
    .\\.venv\\Scripts\\python.exe scripts\\train_ghost_models.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import get_settings
from backend.engines.ghost_intelligence_engine import run_ghost_intelligence_pipeline


def main() -> int:
    settings = get_settings()
    t0 = time.perf_counter()
    print(f"Processed dir : {settings.ghost_population_processed_dir}")
    print(f"Models dir    : {settings.ghost_models_dir}")
    print(f"Eval dir      : {settings.ghost_eval_dir}")
    print(f"Opt config    : {settings.ghost_optimization_config_path}")

    from backend.engines.ghost_engine import ARTIFACT_MANIFEST, sha256_file
    manifest = json.loads((settings.ghost_population_processed_dir / ARTIFACT_MANIFEST).read_bytes())
    if manifest["zip_sha256"] != sha256_file(settings.ghost_population_zip_path):
        raise SystemExit("Archive changed. Prepare the dataset again.")
    res = run_ghost_intelligence_pipeline(
        processed_dir=settings.ghost_population_processed_dir,
        models_dir=settings.ghost_models_dir,
        eval_dir=settings.ghost_eval_dir,
        optimization_config_path=settings.ghost_optimization_config_path,
        n_bootstrap=30,
    )
    elapsed = time.perf_counter() - t0
    ev = res["evaluation"]
    comp = res["model_comparison"]
    vp = res["verification_plan"]

    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Selected model (lowest Brier): {comp['selected_model']}")
    print("\n=== MODEL COMPARISON (CAL OUT-OF-FOLD, GroupKFold-5 by site_id) ===")
    for name, info in comp["models"].items():
        m = info["cal_oof_metrics"]
        print(
            f"  {name:24s} brier={m.get('brier_score')} logloss={m.get('log_loss')} "
            f"roc={m.get('roc_auc')} pr={m.get('pr_auc')} acc={m.get('accuracy')} "
            f"f1={m.get('f1_score')} cal={info.get('calibration_applied')}"
        )

    print("\n=== PREDICTIONS ===")
    print(json.dumps(ev["prediction_counts"], indent=2))

    print("\n=== LOCAL LOSS W0->W3 (CAL OOF) ===")
    le = ev["local_loss_evaluation"]
    sm = le["supervised_loss_cal_oof"]
    print(
        f"  supervised(thr={le['selected_threshold']}): P={sm['precision']} R={sm['recall']} "
        f"F1={sm['f1_score']} PR-AUC={sm['pr_auc']} Brier={sm['brier_score']}"
    )
    dm = le["marginal_decline_score_cal"]
    print(
        f"  marginal_decline(0.5): P={dm['precision']} R={dm['recall']} F1={dm['f1_score']} PR-AUC={dm['pr_auc']}"
    )
    print(
        f"  Phase 4A naive ref:    P={le['phase_4a_naive_baseline_reference']['precision']} "
        f"R={le['phase_4a_naive_baseline_reference']['recall']}"
    )

    print("\n=== REGIONAL SAMPLING BIAS TRENDS (W0 -> W3) ===")
    for tc in res["sampling_bias"]["regional_trend_classifications"]:
        print(
            f"  {tc['region']:8s} obs_delta={tc['observed_richness_delta']:+.2f} "
            f"corr_delta={tc['corrected_richness_delta']:+.2f} -> {tc['trend_classification']}"
        )

    print("\n=== UNCERTAINTY ===")
    print(json.dumps(ev["uncertainty_summary"], indent=2))

    print("\n=== FIELD VERIFICATION PLAN (EXACT MILP) ===")
    print(f"  Status         : {vp['status']}")
    print(f"  Total cost     : {vp['total_cost']} / {vp['budget']} (remaining: {vp['remaining_budget']})")
    print(f"  Total utility  : {vp['total_utility']}")
    print(f"  Region counts  : {vp['region_counts']}")
    print(f"  Selected ({len(vp['selected_site_ids'])}): {vp['selected_site_ids']}")
    print(f"  Feasible       : {vp['validation']['feasible']}")
    print(f"  Greedy compare : {json.dumps(vp['greedy_comparison'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
