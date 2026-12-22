# Ghost Population Methodology (Phases 4B–4D)

## 1. Problem Formulation
WildSense AI estimates the probability of species presence across all `(site_id, species_id, wave)` combinations under uneven survey effort, sensor firmware shifts, and environmental interference:

$$P(\text{occupied} = 1 \mid \text{observations}, \text{survey effort}, \text{interference}, \text{habitat}, \text{sensor metadata})$$

**Important scientific disclosure:** This implementation is a **supervised detection-aware probabilistic estimator** enhanced with cross-fitted visit-level conditional detection and false-positive likelihood-ratio features. It is **not** a Bayesian/MCMC hierarchical occupancy model (e.g., MacKenzie et al. 2002 Gibbs/HMC solver).

## 2. Site-grouped development protocol
- **Training/validation pool:** Strictly the **60 labelled CAL sites** (`2,400` rows).
- **Holdout/prediction pool:** **60 unlabelled BLIND sites** (`2,400` rows) never used for imputation, scaling, encoding, feature fitting, calibration, hyperparameter selection, or model choice.
- **Grouping:** Deterministic `GroupKFold(n_splits=5)` grouped strictly by `site_id` so all species and waves of a site remain in the same fold.
- **Identifiers excluded:** `site_id`, `survey_id`, and `occupied` are never passed as predictive features.
- **Preprocessing:** `SimpleImputer(strategy="median")`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` fit strictly inside each training fold.
- **Cross-fitted visit-level detection models:** Inside each outer fold, inner 3-fold site-grouped cross-fitting trains `P(det=1 | occupied=1, x_visit)` and `P(det=1 | occupied=0, x_visit)` logistic models to produce aggregated log-likelihood ratio (`visit_llr_sum`, `visit_llr_mean`), expected detections, and excess detections without leaking training labels into the outer estimator.

## 3. Probability Calibration & Uncertainty
- **Calibration:** Out-of-fold Platt (sigmoid) scaling is tested per model family and retained **only** if it improves Brier score.
- **Uncertainty:** Normalized predictive entropy $H(p) \in [0, 1]$, 30-repetition **site-level bootstrap** resampling complete CAL sites with replacement (reporting 5th–95th percentile variability intervals), and inter-model disagreement std across Logistic Regression, Random Forest, and HistGradientBoosting.
- **Limitation:** Bootstrap percentile intervals reflect CAL site-resampling variability and are not guaranteed finite-sample frequentist coverage intervals.

## 4. Local Species Loss & Misleading Trends
- **Local loss definition (W0→W3):** True local loss = `occupied(W0) == 1 AND occupied(W3) == 0`.
- **Two distinct quantities reported:**
  1. `decline_score = p(W0) * (1 - p(W3))` — explicitly labeled a **marginal decline score**, not an assumption-free joint probability.
  2. `loss_probability` — predicted by a separate site-grouped `GroupKFold(5)` supervised transition classifier trained on CAL `(site, species)` pairs.
- Species are never classified as *extinct*; outputs use *potential local disappearance* / *potential local loss*.
- **Expected species richness** = $\sum_{s} P(\text{occupied}_{i,s,w}=1)$ compared against raw detector richness and (on CAL only) actual richness. Statistical associations are explicitly distinguished from proven causation.

## 5. Reproduction (Windows PowerShell)
```powershell
Set-Location E:\WildlifeAI\WildSenseAI
.\.venv\Scripts\python.exe scripts\prepare_ghost_dataset.py
.\.venv\Scripts\python.exe scripts\train_ghost_models.py
```


## Interpreting the CAL scores

The original comparison is for development. The threshold of 0.25 maximized F1 on the same predictions used to report it. The original sigmoid comparison reused scores from models that could have seen other folds' labels. The selected logistic model uses raw probabilities.

Run `python -m scripts.audit_ghost_validation` for a separate check of the fixed logistic family. Each of five outer folds withholds complete sites. Four inner folds generate training probabilities for the sigmoid fit and transition features. The transition model selects its threshold by grouped validation within the outer training sites. Only then are outer outcomes scored. This checks calibration and threshold tuning conditional on the previously chosen family. Model selection still needs independent evaluation.
