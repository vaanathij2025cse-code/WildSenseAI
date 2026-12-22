# Ghost Population Cleaning & Baseline Audit Report (Phase 4A)

- **Source ZIP SHA-256:** `cc5dfdde8e29bfee61c97bd6eaff807b1d61e50f390a42802ff867a7c0db2fe6`
- **Machine-readable reports:**
  - `evaluation/results/ghost_data_quality.json`
  - `evaluation/results/ghost_naive_baseline.json`

## Structural Verification

| Table | Raw Rows | Unique Rows | Collapsed Equivalent Dups | Conflicts | Quarantined |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sites.csv` | 120 | 120 | 0 | 0 | 0 |
| `species.csv` | 10 | 10 | 0 | 0 | 0 |
| `habitat_by_wave.csv` | 492 | 480 | 12 | 0 | 0 |
| `surveys.csv` | 5,864 | 5,760 | 104 | 0 | 0 |
| `detector_outputs.csv` | 58,637 | 57,600 | 1,037 | 0 | 0 |
| `reference_occupancy.csv` | 2,400 | 2,400 | 0 | 0 | 0 |

## CAL / BLIND Isolation

- **CAL sites:** 60 (20 per region: CENTRAL, NORTH, SOUTH)
- **BLIND sites:** 60 (20 per region: CENTRAL, NORTH, SOUTH)
- **Mutually exclusive:** `true`
- Reference labels are persisted solely in `datasets/ghost_population/processed/reference_occupancy_cal.json` and excluded from `features_grid.json` and all public download endpoints.

## Naive Baseline Summary (CAL Only)

| Wave | Detected Pairs | Occupied Pairs | Evaluated / Total | Accuracy | F1 | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W0 | 400 | 310 | 600 / 600 | 0.810 | 0.839 | 0.352 | 0.039 |
| W1 | 405 | 315 | 600 / 600 | 0.793 | 0.828 | 0.375 | 0.054 |
| W2 | 417 | 289 | 600 / 600 | 0.720 | 0.762 | 0.476 | 0.069 |
| W3 | 401 | 279 | 600 / 600 | 0.657 | 0.697 | 0.511 | 0.151 |

**W0 → W3 Local Losses (CAL):**
- Actual local losses: **101**
- Apparent local losses: **120**
- Correctly identified losses: **47**
- Local loss precision: **0.3917**
- Local loss recall: **0.4653**

These figures reproduce the independent audit verbatim without any hardcoding.
