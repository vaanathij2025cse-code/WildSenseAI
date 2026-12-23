"""Exact constrained field-verification optimizer for The Ghost Population (Module 6).

Maximizes total normalized site priority utility subject to:
  - sum(audit_cost[i] * x[i]) <= budget   (official default: 30)
  - sum(x[i] for i in region) >= min_per_region (official default: 2 per region)
  - x[i] in {0, 1} (no duplicate sites)

Uses scipy.optimize.milp for exact integer linear optimization, plus a feasible
greedy baseline for comparison and an exhaustive-search helper for small unit tests.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp


def _minmax_norm(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo <= 1e-12:
        return [0.5 if hi > 0 else 0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def load_optimization_config(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0",
        "official_budget": 30,
        "min_sites_per_region": 2,
        "regions": ["CENTRAL", "NORTH", "SOUTH"],
        "default_candidate_scope": "BLIND",
        "random_seed": 42,
        "utility_weights": {
            "prediction_uncertainty": 0.25,
            "potential_local_loss": 0.25,
            "conservation_weight": 0.15,
            "sampling_bias_risk": 0.15,
            "monitoring_coverage_gap": 0.10,
            "expected_info_value": 0.10,
        },
    }


def compute_site_priorities(
    sites: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    local_losses: list[dict[str, Any]],
    uncertainty_rows: list[dict[str, Any]],
    features: list[dict[str, Any]],
    species_map: dict[str, dict[str, Any]],
    config: dict[str, Any],
    candidate_scope: str = "BLIND",
) -> list[dict[str, Any]]:
    """Compute explainable non-label priority scores for eligible sites.

    Never reads ground-truth occupancy labels for BLIND (or CAL) utility scores.
    """
    scope = candidate_scope.strip().upper()
    if scope == "BLIND":
        eligible = [s for s in sites if s.get("split") == "BLIND"]
    elif scope == "CAL":
        eligible = [s for s in sites if s.get("split") == "CAL"]
    else:
        eligible = list(sites)

    preds_by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in predictions:
        preds_by_site[p["site_id"]].append(p)

    loss_by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lrow in local_losses:
        loss_by_site[lrow["site_id"]].append(lrow)

    unc_by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for u in uncertainty_rows:
        unc_by_site[u["site_id"]].append(u)

    feat_by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in features:
        feat_by_site[f["site_id"]].append(f)

    raw_rows: list[dict[str, Any]] = []
    for s in sorted(eligible, key=lambda x: x["site_id"]):
        sid = s["site_id"]
        sp_preds = preds_by_site.get(sid, [])
        sp_losses = loss_by_site.get(sid, [])
        sp_unc = unc_by_site.get(sid, [])
        sp_feats = feat_by_site.get(sid, [])

        # Component 1: prediction uncertainty (mean normalized entropy + bootstrap width)
        ent_vals = [float(u.get("predictive_entropy", 0.0)) for u in sp_unc]
        ci_vals = [float(u.get("ci_width_90", 0.0)) for u in sp_unc]
        raw_unc = float(np.mean(ent_vals) + np.mean(ci_vals)) if ent_vals else 0.0

        # Component 2: potential local loss (sum of top-weighted W0->W3 loss probabilities)
        loss_probs = [float(lr.get("loss_probability", lr.get("decline_score", 0.0))) for lr in sp_losses]
        raw_loss = float(np.mean(loss_probs)) if loss_probs else 0.0

        # Component 3: conservation weight weighted by expected occupancy & loss risk
        cons_scores: list[float] = []
        species_concern: list[tuple[float, str]] = []
        for lr in sp_losses:
            sp_id = lr["species_id"]
            cw = float(species_map.get(sp_id, {}).get("conservation_weight") or 1.0)
            lp = float(lr.get("loss_probability", lr.get("decline_score", 0.0)))
            pw0 = float(lr.get("occ_prob_start", 0.0))
            val = cw * (0.6 * lp + 0.4 * pw0)
            cons_scores.append(val)
            species_concern.append((val + 0.25 * float(lr.get("decline_score", 0.0)), sp_id))
        raw_cons = float(np.mean(cons_scores)) if cons_scores else 0.0
        species_concern.sort(reverse=True)
        top_species = [sp_id for _, sp_id in species_concern[:3]]

        # Component 4: sampling-bias risk (mean |raw_any_det - occupancy_probability| across site-species-wave)
        bias_gaps: list[float] = []
        for p in sp_preds:
            raw_det = p.get("raw_detected_flag")
            if raw_det is not None:
                bias_gaps.append(abs(float(raw_det) - float(p["occupancy_probability"])))
        raw_bias = float(np.mean(bias_gaps)) if bias_gaps else 0.0

        # Component 5: monitoring coverage gap (1 - mean operational effort ratio + missing fraction)
        efforts = [
            float(f["operational_effort_ratio"])
            for f in sp_feats
            if f.get("operational_effort_ratio") is not None
        ]
        failed = sum(int(f.get("failed_surveys", 0)) for f in sp_feats)
        total_srv = sum(int(f.get("total_scheduled_surveys", 0)) for f in sp_feats)
        miss_rate = (failed / total_srv) if total_srv > 0 else 1.0
        raw_gap = (1.0 - float(np.mean(efforts)) if efforts else 1.0) * 0.7 + miss_rate * 0.3

        # Component 6: expected information value (uncertainty * conservation relevance)
        raw_info = raw_unc * (1.0 + raw_cons)

        # Unknown costs cannot support a budget guarantee.
        try:
            cost = validated_cost(s.get("audit_cost"))
        except ValueError:
            continue

        raw_rows.append(
            {
                "site_id": sid,
                "region": s["region"],
                "split": s.get("split", "BLIND"),
                "audit_cost": cost,
                "raw_components": {
                    "prediction_uncertainty": round(raw_unc, 6),
                    "potential_local_loss": round(raw_loss, 6),
                    "conservation_weight": round(raw_cons, 6),
                    "sampling_bias_risk": round(raw_bias, 6),
                    "monitoring_coverage_gap": round(raw_gap, 6),
                    "expected_info_value": round(raw_info, 6),
                },
                "main_species_of_concern": top_species,
            }
        )

    comp_names = list(config.get("utility_weights", {}).keys())
    normed: dict[str, list[float]] = {}
    for c in comp_names:
        normed[c] = _minmax_norm([r["raw_components"].get(c, 0.0) for r in raw_rows])

    weights = config.get("utility_weights", {})
    w_sum = sum(float(v) for v in weights.values()) or 1.0

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        comps = {c: round(normed[c][idx], 6) for c in comp_names}
        score = sum((float(weights[c]) / w_sum) * normed[c][idx] for c in comp_names)
        score = round(float(score), 6)
        top_drivers = sorted(comps.items(), key=lambda kv: kv[1] * float(weights.get(kv[0], 0.0)), reverse=True)[:2]
        driver_text = ", ".join(f"{k.replace('_', ' ')} ({v:.2f})" for k, v in top_drivers)
        sp_text = ", ".join(row["main_species_of_concern"]) if row["main_species_of_concern"] else "none"
        results.append(
            {
                "site_id": row["site_id"],
                "region": row["region"],
                "split": row["split"],
                "audit_cost": row["audit_cost"],
                "priority_score": score,
                "utility_per_cost": round(score / row["audit_cost"], 6),
                "priority_components": comps,
                "raw_components": row["raw_components"],
                "main_species_of_concern": row["main_species_of_concern"],
                "scientific_reasoning": (
                    f"Prioritized for {driver_text}; top species of concern: {sp_text}. "
                    f"Utility derived without ground-truth labels."
                ),
            }
        )

    results.sort(key=lambda x: (-x["priority_score"], x["audit_cost"], x["site_id"]))
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank
    return results


def _validate_solution(
    selected: list[dict[str, Any]],
    *,
    budget: float,
    min_per_region: int,
    regions: list[str],
    valid_ids: set[str],
) -> dict[str, Any]:
    ids = [s["site_id"] for s in selected]
    no_dups = len(ids) == len(set(ids))
    all_exist = all(sid in valid_ids for sid in ids)
    total_cost = round(sum(float(s["audit_cost"]) for s in selected), 4)
    region_counts = {r: sum(1 for s in selected if s["region"] == r) for r in regions}
    budget_ok = total_cost <= budget + 1e-9
    regions_ok = all(region_counts[r] >= min_per_region for r in regions)
    return {
        "feasible": no_dups and all_exist and budget_ok and regions_ok,
        "no_duplicate_sites": no_dups,
        "all_sites_exist": all_exist,
        "budget_satisfied": budget_ok,
        "regions_satisfied": regions_ok,
        "total_cost": total_cost,
        "remaining_budget": round(budget - total_cost, 4),
        "total_utility": round(sum(float(s["priority_score"]) for s in selected), 6),
        "selected_count": len(selected),
        "region_counts": region_counts,
    }


def solve_greedy_baseline(
    candidates: list[dict[str, Any]],
    *,
    budget: float = 30.0,
    min_per_region: int = 2,
    regions: list[str] | None = None,
) -> dict[str, Any]:
    """Feasible greedy baseline: first satisfy region minimums using lowest cost-per-utility, then fill."""
    for candidate in candidates:
        validated_cost(candidate.get("audit_cost"))
    req_regions = regions or sorted({c["region"] for c in candidates})
    chosen_ids: set[str] = set()
    chosen: list[dict[str, Any]] = []
    spent = 0.0

    # Step 1: satisfy min_per_region using cheapest feasible sites (tie-break by higher utility)
    for reg in req_regions:
        reg_cands = sorted(
            [c for c in candidates if c["region"] == reg],
            key=lambda x: (x["audit_cost"], -x["priority_score"], x["site_id"]),
        )
        picked = 0
        for c in reg_cands:
            if picked >= min_per_region:
                break
            if spent + c["audit_cost"] <= budget + 1e-9:
                chosen.append(c)
                chosen_ids.add(c["site_id"])
                spent += c["audit_cost"]
                picked += 1

    # Step 2: greedily add best utility_per_cost remaining sites within budget
    remaining = sorted(
        [c for c in candidates if c["site_id"] not in chosen_ids],
        key=lambda x: (-x["priority_score"] / x["audit_cost"], -x["priority_score"], x["site_id"]),
    )
    for c in remaining:
        if spent + c["audit_cost"] <= budget + 1e-9:
            chosen.append(c)
            chosen_ids.add(c["site_id"])
            spent += c["audit_cost"]

    validation = _validate_solution(
        chosen,
        budget=budget,
        min_per_region=min_per_region,
        regions=req_regions,
        valid_ids={c["site_id"] for c in candidates},
    )
    return {
        "method": "greedy_baseline",
        "selected_sites": sorted(chosen, key=lambda x: (-x["priority_score"], x["site_id"])),
        "validation": validation,
    }


def solve_exhaustive_search(
    candidates: list[dict[str, Any]],
    *,
    budget: float = 30.0,
    min_per_region: int = 2,
    regions: list[str] | None = None,
) -> dict[str, Any]:
    """Exact brute-force solver for small unit-test fixtures (n <= 18)."""
    if len(candidates) > 18:
        raise ValueError("Exhaustive search is only intended for small test fixtures (n <= 18).")
    for candidate in candidates:
        validated_cost(candidate.get("audit_cost"))
    req_regions = regions or sorted({c["region"] for c in candidates})
    best_util = -1.0
    best_subset: list[dict[str, Any]] = []
    for r in range(len(candidates) + 1):
        for comb in itertools.combinations(candidates, r):
            cost = sum(float(c["audit_cost"]) for c in comb)
            if cost > budget + 1e-9:
                continue
            rc = {reg: sum(1 for c in comb if c["region"] == reg) for reg in req_regions}
            if any(rc[reg] < min_per_region for reg in req_regions):
                continue
            util = sum(float(c["priority_score"]) for c in comb)
            if util > best_util + 1e-12:
                best_util = util
                best_subset = list(comb)
    validation = _validate_solution(
        best_subset,
        budget=budget,
        min_per_region=min_per_region,
        regions=req_regions,
        valid_ids={c["site_id"] for c in candidates},
    )
    return {
        "method": "exhaustive_search",
        "feasible": bool(best_subset) or min_per_region == 0,
        "selected_sites": best_subset,
        "validation": validation,
    }


def validated_cost(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive audit cost")
    return float(value)


def optimize_field_verification(
    candidates: list[dict[str, Any]],
    *,
    budget: float = 30.0,
    min_per_region: int = 2,
    regions: list[str] | None = None,
    candidate_scope: str = "BLIND",
) -> dict[str, Any]:
    """Solve the exact constrained site-selection problem using scipy.optimize.milp."""
    for candidate in candidates:
        validated_cost(candidate.get("audit_cost"))
    req_regions = regions or sorted({c["region"] for c in candidates})
    n = len(candidates)

    # Check trivial feasibility
    if budget < 0 or n == 0:
        return {
            "solver": "scipy.optimize.milp",
            "status": "infeasible",
            "message": "Budget must be non-negative and candidate pool must be non-empty.",
            "budget": budget,
            "min_sites_per_region": min_per_region,
            "candidate_scope": candidate_scope,
            "candidate_count": n,
            "selected_sites": [],
            "validation": _validate_solution(
                [], budget=budget, min_per_region=min_per_region, regions=req_regions, valid_ids=set()
            ),
            "greedy_comparison": None,
        }

    # Check minimum required cost per region
    min_possible_cost = 0.0
    for reg in req_regions:
        rcosts = sorted(float(c["audit_cost"]) for c in candidates if c["region"] == reg)
        if len(rcosts) < min_per_region:
            return {
                "solver": "scipy.optimize.milp",
                "status": "infeasible",
                "message": f"Region {reg} has only {len(rcosts)} eligible sites (need {min_per_region}).",
                "budget": budget,
                "min_sites_per_region": min_per_region,
                "candidate_scope": candidate_scope,
                "candidate_count": n,
                "selected_sites": [],
                "validation": _validate_solution(
                    [],
                    budget=budget,
                    min_per_region=min_per_region,
                    regions=req_regions,
                    valid_ids={c["site_id"] for c in candidates},
                ),
                "greedy_comparison": None,
            }
        min_possible_cost += sum(rcosts[:min_per_region])

    if min_possible_cost > budget + 1e-9:
        return {
            "solver": "scipy.optimize.milp",
            "status": "infeasible",
            "message": (
                f"Budget {budget} is insufficient to cover {min_per_region} sites per region "
                f"(minimum feasible cost is {min_possible_cost})."
            ),
            "budget": budget,
            "min_sites_per_region": min_per_region,
            "candidate_scope": candidate_scope,
            "candidate_count": n,
            "selected_sites": [],
            "validation": _validate_solution(
                [],
                budget=budget,
                min_per_region=min_per_region,
                regions=req_regions,
                valid_ids={c["site_id"] for c in candidates},
            ),
            "greedy_comparison": None,
        }

    # Objective: minimize -utility (tie-break very slightly toward lower cost)
    costs = np.array([float(c["audit_cost"]) for c in candidates], dtype=float)
    utils = np.array([float(c["priority_score"]) for c in candidates], dtype=float)
    c_obj = -utils + 1e-9 * costs

    constraints = [
        LinearConstraint(costs.reshape(1, -1), lb=-np.inf, ub=float(budget))
    ]
    for reg in req_regions:
        row = np.array([1.0 if c["region"] == reg else 0.0 for c in candidates], dtype=float)
        constraints.append(LinearConstraint(row.reshape(1, -1), lb=float(min_per_region), ub=np.inf))

    res = milp(
        c=c_obj,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=constraints,
    )

    if not res.success or res.x is None:
        return {
            "solver": "scipy.optimize.milp",
            "status": "infeasible",
            "message": f"MILP solver did not find a feasible optimum: {res.message}",
            "budget": budget,
            "min_sites_per_region": min_per_region,
            "candidate_scope": candidate_scope,
            "candidate_count": n,
            "selected_sites": [],
            "validation": _validate_solution(
                [],
                budget=budget,
                min_per_region=min_per_region,
                regions=req_regions,
                valid_ids={c["site_id"] for c in candidates},
            ),
            "greedy_comparison": None,
        }

    selected_idx = [i for i in range(n) if res.x[i] >= 0.5]
    selected = sorted([candidates[i] for i in selected_idx], key=lambda x: (-x["priority_score"], x["site_id"]))
    validation = _validate_solution(
        selected,
        budget=budget,
        min_per_region=min_per_region,
        regions=req_regions,
        valid_ids={c["site_id"] for c in candidates},
    )

    greedy = solve_greedy_baseline(
        candidates, budget=budget, min_per_region=min_per_region, regions=req_regions
    )
    greedy_val = greedy["validation"]
    util_gain = round(validation["total_utility"] - greedy_val["total_utility"], 6)

    return {
        "solver": "scipy.optimize.milp",
        "status": "optimal",
        "message": "Exact optimal solution found under budget and regional constraints.",
        "budget": budget,
        "min_sites_per_region": min_per_region,
        "candidate_scope": candidate_scope,
        "candidate_count": n,
        "total_cost": validation["total_cost"],
        "remaining_budget": validation["remaining_budget"],
        "total_utility": validation["total_utility"],
        "region_counts": validation["region_counts"],
        "selected_site_ids": [s["site_id"] for s in selected],
        "selected_sites": selected,
        "validation": validation,
        "greedy_comparison": {
            "greedy_total_utility": greedy_val["total_utility"],
            "greedy_total_cost": greedy_val["total_cost"],
            "greedy_selected_count": greedy_val["selected_count"],
            "greedy_feasible": greedy_val["feasible"],
            "exact_utility_gain_over_greedy": util_gain,
            "greedy_site_ids": [s["site_id"] for s in greedy["selected_sites"]],
        },
    }
