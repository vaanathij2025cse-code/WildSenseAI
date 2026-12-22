# Ghost Population Model Evaluation Report (Phases 4B–4D)

Machine-readable sources:
- [ghost_model_comparison.json](../evaluation/results/ghost_model_comparison.json)
- [ghost_evaluation.json](../evaluation/results/ghost_evaluation.json)
- [ghost_sampling_bias.json](../evaluation/results/ghost_sampling_bias.json)

## 1. Occupancy Model Comparison (CAL Out-of-Fold · `GroupKFold-5` by `site_id`)

Primary selection metric: **Brier score** (lower is better).

| Model | Brier | Log Loss | ROC-AUC | PR-AUC | Accuracy | F1 | Sigmoid Calibrated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `naive_baseline` (eligible visits) | 0.2550 | 3.5230 | 0.7460 | 0.6651 | 0.7450 | 0.7827 | No |
| **`logistic_regression` ★** | **0.0949** | **0.3020** | **0.9420** | **0.9498** | **0.8667** | **0.8629** | No (raw slightly better) |
| `hist_gradient_boosting` | 0.0955 | 0.3086 | 0.9393 | 0.9467 | 0.8679 | 0.8629 | Yes |
| `random_forest` | 0.0983 | 0.3184 | 0.9349 | 0.9445 | 0.8650 | 0.8594 | Yes |

- **Selected model:** `logistic_regression` (Brier reduction **`0.1601`** vs. naive baseline, accuracy gain **`+12.2 percentage points`**).
- **Predictions generated:** `4,800` total (`2,400` CAL out-of-fold, `2,400` BLIND full-CAL fit).

## 2. Local Species Loss Detection (`W0 → W3`, CAL OOF)

| Method | Precision | Recall | F1 | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 4A naive baseline ref | 0.3917 | 0.4653 | — | — | — |
| Marginal decline score (`p(W0)*(1-p(W3))`, thr=0.5) | 0.6239 | 0.6733 | 0.6476 | 0.7248 | — |
| Supervised transition model (`GroupKFold-5`, thr=0.25) | **0.6083** | **0.7228** | **0.6606** | **0.7180** | 0.0801 |

## 3. Regional Sampling-Bias Trends (`W0 → W3`, All Sites)

| Region | Raw Richness Δ | Corrected Expected Δ | Classification |
| --- | ---: | ---: | --- |
| `CENTRAL` | -0.80 | -1.28 | `lower_effort_coincides_with_decline` |
| `NORTH` | -1.10 | -0.41 | `lower_effort_coincides_with_decline` |
| `SOUTH` | +1.32 | -0.31 | `detection_increases_occupancy_declines` |

## 4. Uncertainty Summary (30 Site-Level Bootstraps)
- Mean normalized predictive entropy: **0.3935** (P90: **0.9297**)
- Mean 90% bootstrap percentile CI width: **0.1202**
- Top uncertainty drivers: `low_monitoring_effort` (2,780), `conflicting_detector_evidence` (1,845), `high_model_disagreement` (302), `high_environmental_interference` (20).


## Interpreting the CAL scores

The original comparison is for development. The threshold of 0.25 maximized F1 on the same predictions used to report it. The original sigmoid comparison reused scores from models that could have seen other folds' labels. The selected logistic model uses raw probabilities.

Run `python -m scripts.audit_ghost_validation` for a separate check of the fixed logistic family. Each of five outer folds withholds complete sites. Four inner folds generate training probabilities for the sigmoid fit and transition features. The transition model selects its threshold by grouped validation within the outer training sites. Only then are outer outcomes scored. This checks calibration and threshold tuning conditional on the previously chosen family. Model selection still needs independent evaluation.
