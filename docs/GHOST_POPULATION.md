# Ghost Population Bonus Mission — Phase 4A

**Namespace:** `ghost_population` (independent of the core EchoSpoor pilot benchmark and Phase 3 BioNovel test set).<br>
**Mission Source:** `docs/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf` (*THE GHOST POPULATION — Sampling-Bias Correction & Ecological Intelligence*).  
**Processing Mode:** 100% offline.

## Scope Completed in Phase 4A

1. Safe ZIP ingestion with allowlist, path traversal guard, resource limits, and SHA-256 verification.
2. Deterministic scientific cleaning retaining quality flags and separating equivalent duplicate collapse from conflicting duplicate quarantine.
3. Strict `CAL` / `BLIND` isolation derived from `reference_occupancy.csv`. Reference labels are stored in a separate artifact (`reference_occupancy_cal.json`) and never attached to the feature grid.
4. Reproducible `(site_id, species_id, wave)` feature grid (`4,800` rows) without target or future-wave leakage.
5. Naive CAL-only detection baseline (positive reported detection in any valid visit where `0 < active_minutes <= scheduled_minutes` and `reported_detection` is valid).
6. FastAPI endpoints under `/api/v1/ghost/*` and React dashboard page at `/ghost`.

## Follow-up verification

Phases 4B through 4D now produce site-grouped CAL results, BLIND occupancy estimates, local change, uncertainty and an optimized field plan. The [Phase 5 audit](PHASE_5_GAP_AUDIT.md) records reproduction results and limits. Use the [research assistant](RESEARCH_RECOMMENDATION_ENGINE.md) for read-only follow-up.

## Reproduction (Windows PowerShell)

```powershell
Set-Location E:\WildlifeAI\WildSenseAI
.\.venv\Scripts\python.exe scripts\prepare_ghost_dataset.py
.\.venv\Scripts\python.exe scripts\train_ghost_models.py
```

Outputs generated (gitignored processed data + tracked evaluation summaries):
- `datasets/ghost_population/processed/*.json`
- `evaluation/results/ghost_data_quality.json`
- `evaluation/results/ghost_naive_baseline.json`
