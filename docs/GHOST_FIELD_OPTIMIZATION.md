# Ghost Population Field-Verification Optimization (Module 6)

Configuration file: [ghost_optimization.json](../configs/ghost_optimization.json)  
Solver: **`scipy.optimize.milp`** (exact mixed-integer linear programming).

## Objective & Constraints
- **Official budget:** `30` resource units (`sum(audit_cost[i] * x[i]) <= 30`).
- **Regional coverage:** at least `2` distinct sites from each of `CENTRAL`, `NORTH`, and `SOUTH`.
- **Decision variables:** binary `x[i] in {0, 1}` (no duplicate sites).
- **Candidate scope:** `BLIND` sites by default (`60` eligible sites) so independent field verification targets unlabelled sites. Configurable to `ALL` via `?scope=ALL`.
- **Zero ground-truth leakage:** priority utility is computed purely from normalized non-label components:
  - `prediction_uncertainty`: `0.25`
  - `potential_local_loss`: `0.25`
  - `conservation_weight`: `0.15`
  - `sampling_bias_risk`: `0.15`
  - `monitoring_coverage_gap`: `0.10`
  - `expected_info_value`: `0.10`

## Official Optimal Result
- **Status:** `optimal` (feasible = `true`)
- **Total cost:** `30.0 / 30.0` (remaining: `0.0`)
- **Total utility:** **`9.518975`** (feasible greedy baseline: `9.501161`, exact MILP gain: **`+0.017814`**)
- **Selected sites (`20`):**
  - `CENTRAL` (`6`): `SITE-001`, `SITE-040`, `SITE-041`, `SITE-073`, `SITE-074`, `SITE-113`
  - `NORTH` (`9`): `SITE-004`, `SITE-015`, `SITE-026`, `SITE-039`, `SITE-044`, `SITE-047`, `SITE-062`, `SITE-077`, `SITE-114`
  - `SOUTH` (`5`): `SITE-009`, `SITE-031`, `SITE-088`, `SITE-096`, `SITE-099`
- Full site-level components and scientific reasoning: [ghost_verification_plan.json](../evaluation/results/ghost_verification_plan.json) and [ghost_verification_plan.csv](../evaluation/results/ghost_verification_plan.csv).
