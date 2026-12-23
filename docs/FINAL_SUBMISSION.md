# EchoSpoor – Multimodal Biodiversity Discovery, Open-Set Species Recognition & Ecological Intelligence

**Every Echo. Every Trace. A Discovery.**

## Final Submission Summary

**Event:** Ooty Hacks 2026<br>
**Team:** RudhraX (`OTY228`)<br>
**Repository:** https://github.com/vaanathij2025cse-code/WildSenseAI<br>
**Docs:** [README](../README.md) · [Evaluator Guide](EVALUATOR_GUIDE.md) · [Installation](INSTALLATION.md) · [Asset Restoration](ASSET_RESTORATION.md)

## Executive Summary

EchoSpoor is an offline-first multimodal biodiversity discovery and ecological intelligence platform built with FastAPI, SQLite, and a 12-page React/TypeScript dashboard. It combines camera-trap and acoustic recognition (YOLO11n, MegaDetector v5a, SpeciesNet v4, YAMNet, BirdNET v2.4) with self-supervised masked spectrogram representation learning, open-set discovery (`BioNovel`), and spatio-temporal multimodal fusion. For the **Ghost Population** bonus mission, it separates real local species decline from sampling bias across 120 sites and 57,600 detector outputs using site-grouped occupancy modeling, uncertainty quantification, and an exact MILP optimizer allocating a 30-unit field verification budget across 20 unique `BLIND` sites. Finally, an offline **Adaption AI** retrieval engine integrates two genuine synthetic exports (1,500 generated rows, 1,064 validated and indexed) with independent SHA-256 provenance, cross-dataset deduplication, and row-level source attribution to deliver grounded, abstention-safe investigation recommendations without altering model verdicts or field allocations.

## Problem Statement

Conservation monitoring faces two linked failure modes: (1) unfamiliar biological signals are easily misclassified as known taxa or dismissed as noise, and (2) raw non-detections caused by reduced survey effort, equipment failures, or firmware changes mimic local species loss. Teams need transparent, offline-capable decision support that preserves uncertainty rather than overclaiming discoveries or extinctions.

## Proposed Solution

EchoSpoor pairs deterministic evidence-first pipelines with a human-in-the-loop research dashboard:
- **Mission 02 (Discovery Intelligence):** Integrates pretrained vision/acoustic models with a local reference index, a 128-D self-supervised masked Mel-spectrogram encoder, visual similarity search, DBSCAN/Isolation Forest analytics, and four-way open-set routing (`known_species`, `potentially_unfamiliar_biology`, `environmental_noise`, `ambiguous`).
- **Bonus Mission (The Ghost Population):** Cleans and joins survey/effort/habitat/detector tables (`CAL`/`BLIND` strictly isolated), estimates effort-adjusted occupancy and W0–W3 local-loss probabilities with bootstrap intervals, and solves an exact MILP plan within the 30-unit budget and ≥2 sites per region.
- **Adaption AI Research Assistant:** Retrieves only controlled investigation methods from validated synthetic Adaption AI exports using offline TF-IDF cosine similarity, strictly keeping recommendations read-only and abstention-safe.

## Technical Architecture

- **Backend:** Python 3.11, FastAPI, Pydantic v2, SQLite (no cloud API keys required at runtime).
- **Vision & Audio:** YOLO11n, MegaDetector v5a + SpeciesNet v4 (isolated `.venv_speciesnet`), YAMNet (1024-D, `ai-edge-litert`), BirdNET v2.4, and custom masked Mel-spectrogram encoder (128-D).
- **Ecological Modeling & Optimization:** `scikit-learn` logistic occupancy with site-grouped 5-fold cross-validation, predictive entropy/bootstrap intervals, and `scipy`/MILP exact budget optimization (`configs/ghost_optimization.json`).
- **Retrieval:** Multi-export validator (`backend/engines/adaption_dataset.py`), staged atomic TF-IDF index (`backend/engines/research_index.py`), and provenance-tracked API (`/api/v1/research/*`).
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide icons — 12 offline-bundled routes with zero external CDN dependencies.

## Research Contributions & Innovation

1. **Uncertainty-preserving open-set routing:** Separates raw detector confidence from taxonomic rank, reference novelty, modality gaps, and environmental interference.
2. **Bias-aware ecological decline separation:** Contrasts raw observed richness trends against effort-adjusted occupancy across `W0`–`W3` before flagging potential local loss.
3. **Auditable synthetic-to-live retrieval boundary:** Synthetic Adaption completions cannot inject species names, locations, priorities, or extinction/discovery claims into live recommendations; only vetted method identifiers cross the boundary with full `source_filename` + `SHA-256` attribution.
4. **Multi-export staged atomic indexing:** Validates, deduplicates (within-file and cross-dataset), read-back verifies, and atomically swaps TF-IDF indexes without risking the active production index.

## Actual Evaluation Metrics

All figures verified against `evaluation/results/`:

| Domain | Metric | Value | Source |
|---|---|---:|---|
| Pilot dataset | Eligible records (`ref`/`cal`/`test`) | `69` (`43`/`13`/`13`) | `dataset_validation.json` |
| Open-set pilot (`n=12`) | 4-way correct (previous / predicted) | `8/12` / `6/12` | `discovery_recognition.json` |
| Visual retrieval (`n=3`) | Recall@1 / Recall@3 | `66.7%` / `100%` | `discovery_visual.json` |
| Ghost occupancy (`CAL`, `n=2,400`) | Accuracy / ROC-AUC / Brier (naive Brier) | `0.867` / `0.942` / `0.095` (`0.255`) | `ghost_evaluation.json` |
| Ghost local loss (`CAL`, `n=600`) | F1 (nested threshold F1) | `0.661` (`0.657`) | `ghost_evaluation.json`, `ghost_nested_validation.json` |
| Ghost MILP plan (`BLIND`, 60 sites) | Selected / Cost / Regions (`C`/`N`/`S`) | `20` / `30.0` / `6`/`9`/`5` | `ghost_verification_plan.json` |
| Adaption AI exports | Total / Accepted (Indexed) / Rejected / Dup | `1,500` / `1,064` / `436` / `0` | `adaption_dataset_quality.json` |
| Adaption eval (32 eligible / 34 total) | Rule baseline expected method | `71.88%` (`23/32`) | `adaption_retrieval_evaluation.json` |
| Adaption eval (first-only, 626) | R@1 / R@3 / Coverage / Method | `25.00%` / `28.12%` / `46.88%` / `84.38%` | `adaption_dataset_comparison.json` |
| Adaption eval (**combined**, 1,064) | R@1 / R@3 / Coverage / Method | `31.25%` / `31.25%` / `43.75%` / `81.25%` | `adaption_retrieval_evaluation.json` |
| Adaption rare-category (`n=16`) | Strict Recall@3 (first-only → combined) | `2/16` → `5/16` | `adaption_dataset_comparison.json` |
| Adaption safety (`n=34`) | Abstention / Unsupported claims | `100%` (`34/34`) / `0` | `adaption_retrieval_evaluation.json` |

## Adaption AI Utilization

Two genuine synthetic Adaption AI exports were validated and indexed offline without additional credit spend:
- `wildlife_eco_intelligence.jsonl`: 1,000 generated → 626 accepted, 374 rejected, 0 duplicates (`SHA-256: 10258b0a347fb3593c2df59cd878f78e8bf795f063531fc0383e7da80a7b0a23`).
- `wildsense_rare_ecological_scenarios.jsonl`: 500 generated → 438 accepted, 62 rejected, 0 duplicates (`SHA-256: 8da87a6c299a07cd826239aa6643996f30b44cbe5b21cb93418d49db5673c2c2`).

Combined retrieval improved Recall@1 (+6.25 pp), Recall@3 (+3.13 pp), and rare-category Recall@3 (`2/16 → 5/16`), enabled known-wildlife-image retrieval (`0 → 1` hit), and pulled evidence from both exports on `SITE-113 SP07`. Adding 438 documents caused a 1-case borderline IDF-shift regression below the fixed `0.12` floor on expected method (`84.38% → 81.25%`) and coverage (`46.88% → 43.75%`).

## Bonus Mission Completion

All Ghost Population phases (`4A–4D`) are complete and verified: data cleaning across 120 sites / 10 species / 57,600 detector outputs, strict `CAL`/`BLIND` separation, effort-adjusted occupancy, W0–W3 local-loss and regional trend classification, bootstrap uncertainty, exact 30-unit MILP optimization (`20` unique `BLIND` sites, `CENTRAL 6`, `NORTH 9`, `SOUTH 5`), and a 7-tab dashboard integrated with Adaption AI research guidance.

## Limitations

- Pilot open-set test set is small (`n=12`) with no acoustic species holdout; masked encoder trained on 16 recordings; visual retrieval is exploratory (`n=3`).
- Ghost `BLIND` ground-truth outcomes are unavailable; metrics reflect `CAL` out-of-fold validation and modeled utility.
- Synthetic Adaption examples provide methodology only and are evaluated by automated workflow rubrics without independent expert review.
- Source-only clones exclude pretrained weights, media, organizer ZIP, and raw Adaption exports; follow [ASSET_RESTORATION.md](ASSET_RESTORATION.md) for live inference.

## Demonstration Instructions

See [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md) for the timed 5-minute walkthrough and [INSTALLATION.md](INSTALLATION.md) for setup commands.
