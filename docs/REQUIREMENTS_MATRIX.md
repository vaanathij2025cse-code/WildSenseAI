# OOTY HACKS 2026 · Mission 02 · Beyond the Canopy

**Phase 5 evidence update** · Both pages of the supplied Mission 02 PDF and the one-page Ghost Population directive were checked locally on 22 December 2026. Detailed findings, measurements and priorities are in the [submission audit](PHASE_5_GAP_AUDIT.md). IDs below are local traceability IDs. The team specified mandatory Adaption use separately from the two briefs.

**Status** · Present covers a working path with execution evidence. Partial identifies limited functionality or missing validation. Gap identifies a missing capability. Unmeasured indicates a missing benchmark. Proposed artifacts use a plus sign. Historical evidence is distinct from current runs.

## Problem, objectives and outcome (§§1, 2, 7)

| ID and requirement | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| 1/7 Unified discovery with incomplete evidence and scientific insights | backend/main.py, backend/services/discovery_service.py, frontend/src/pages/AnalyzePage.tsx | Partial | Synchronized paired multimodal field benchmarks | Replay known, withheld, noisy and incomplete cases through BioNovel Discovery Engine | test_open_set.py, test_discovery_api.py, evaluation/results/open_set_evaluation.json |
| 2.1 Multimodal AI | backend/engines/fusion_engine.py | Partial | Ecological integration in C1–4 | Compare matched and mismatched events | test_fusion.py |
| 2.2 Acoustic processing | backend/preprocessing/audio.py | Present | Validate field conditions in B2–3 | Decode and segment clips at multiple rates | test_audio.py |
| 2.3 Self-supervised learning | backend/engines/representations.py | Present | Masked Mel reconstruction on 16 training recordings. See discovery_training.json | Trace training objective and evaluate held-out retrieval | +representation-card.md |
| 2.4 Open-set recognition | backend/engines/open_set_engine.py, backend/services/discovery_service.py, backend/api/routes/discovery.py | Partial | Verified visual embeddings & independent acoustic species holdouts | Withhold species, verify 4-way abstention and reference isolation | test_open_set.py, test_discovery_api.py, evaluation/results/open_set_evaluation.json |
| 2.5 Unsupervised clustering | backend/engines/clustering_engine.py | Present | Extend acoustic coverage per D3 | Recover repeated groups and isolate outliers | test_analytics.py |
| 2.6 Explainable AI | backend/engines/fusion_engine.py, backend/engines/decision_engine.py, backend/services/scientific_reasoning_service.py | Partial | Verify the ecological export and run expert review | Ground explanations in BioNovel outputs without overriding decisions | test_fusion.py, test_scientific_reasoning.py, test_research_assistant.py, evaluation/results/adaption_retrieval_evaluation.json |

## Dataset environment (§3)

Phase 2B imported 69 eligible records from the [source register](DATASET_SOURCES.md) and ran [reference inference](RUNTIME_VERIFICATION.md). See [split checks](../evaluation/results/dataset_validation.json) and [predictions](../evaluation/results/pilot_inference.json). The [dataset card](DATASET_CARD.md) explains the limits of this pilot. The subsequent [Phase 3 test report](../evaluation/results/open_set_evaluation.json) records provisional open-set outcomes. Phase 5 preserves this benchmark unchanged.

| ID and requirement | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| 3.1 Wildlife recordings | backend/services/audio_service.py | Present | Expand species-labelled recordings beyond two calls | Decode WAV, FLAC and MP3 with duration preserved | test_audio.py, +clips.csv |
| 3.2 Camera traps | backend/services/wildlife_service.py | Present | Validate more camera sites and frame-level labels | Process occupied and empty frames | test_wildlife.py, +frames.json |
| 3.3 Acoustic features | backend/engines/embedding_engine.py | Partial | External feature format mapping | Round-trip dimensioned feature rows with IDs | test_analytics.py |
| 3.4 Environmental noise | backend/engines/yamnet_adapter.py | Partial | Mixed-signal controls beyond 15 noise recordings | Compare rain alone with rain plus calls | +noise.csv |
| 3.5 Species references and taxonomy | backend/engines/dataset_engine.py, backend/engines/speciesnet_adapter.py | Partial | Resolve synonyms against an authoritative release | Normalize case, underscores and subspecies without inferring rank | test_dataset_engine.py, test_wildlife.py |
| 3.6 Ecological and environmental metadata | backend/schemas/dataset.py, backend/schemas/fusion.py | Partial | Join weather and habitat by site and time | Preserve raw measures, validate coordinates and normalize UTC | test_dataset_engine.py, +joined.csv |
| 3.7 Incomplete, inconsistent, unlabelled, imbalanced and misleading data | backend/services/dataset_service.py, frontend/src/pages/DatasetsPage.tsx | Partial | Evaluate background decoys and real class imbalance | Inspect missing fields, invalid rows, duplicate groups and eligible classes | test_dataset_engine.py, evaluation/results/dataset_validation.json |

## Core technical requirements (§4)

| ID and requirement | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| A1 Audio, image and tabular processing | backend/engines/dataset_engine.py, backend/api/routes/datasets.py | Present | Repeat on organizer records when available | Import a mixed batch, decode media and trace tabular rows to raw annotations | test_dataset_engine.py, docs/DATASET_CARD.md, evaluation/results/dataset_validation.json |
| A2 Missing values, duplicates and inconsistent annotations | backend/engines/dataset_engine.py, backend/services/dataset_service.py | Present | Review source conflicts with experts | Quarantine conflicting labels and repeated IDs, preserve raw fields and repeat import without duplication | test_dataset_engine.py, docs/DATASET_CARD.md, evaluation/results/dataset_validation.json |
| A3 Biological features | backend/engines/acoustic_engine.py, backend/engines/yamnet_adapter.py | Partial | Validate discriminative visual and acoustic features | Compare same-species retrieval against background controls | test_audio.py, +retrieval.csv |
| A4 Independent ecological sources | backend/engines/fusion_engine.py | Partial | Join external ecology by site and time | Match valid pairs only and preserve unmatched rows | test_fusion.py, +joins.csv |
| B1 Known species by voice and image | backend/engines/birdnet_adapter.py, backend/engines/speciesnet_adapter.py | Present | Measure independent performance beyond reference probes | Compare ranked names with reference labels for both modalities | test_birdnet.py, test_wildlife.py, evaluation/results/pilot_inference.json |
| B2 Overlapping sounds and multiple animals | backend/engines/birdnet_adapter.py, backend/engines/tracker.py | Partial | Validate simultaneous calls and distinct individuals | Recover two mixed callers and two animals without counting repeated frames | test_vision.py, +overlap.json |
| B3 Separate noise and biology | backend/preprocessing/audio.py, backend/engines/yamnet_adapter.py | Partial | Validate mixed-signal separation beyond silence and class tags | Check noise-only rejection and call retention as interference rises | +snr.csv |
| B4 Low quality, blur and occlusion | backend/preprocessing/vision.py, backend/preprocessing/audio.py | Partial | Quality assessment and abstention | Degrade matched clips and images and inspect confidence and abstentions | +degradation.csv |
| C1 Acoustic, visual and ecological combination | backend/services/fusion_service.py | Partial | Integrate environmental covariates beyond location and time | Compare matched evidence with and without habitat | test_fusion.py, +fusion.json |
| C2 Resolve conflicting predictions | backend/engines/fusion_engine.py | Partial | Validate tie handling and adjudication beyond conflict flags | Contradict two species and inspect retained evidence and disposition | test_fusion.py |
| C3 Missing modalities | backend/engines/fusion_engine.py | Partial | Measure reliability under dropout | Remove each modality and verify standalone evidence without false corroboration | test_fusion.py, +dropout.csv |
| C4 Ecological plausibility | backend/engines/speciesnet_worker.py, backend/engines/birdnet_adapter.py | Partial | Validate geographic and seasonal filters against habitats | Compare in-range, out-of-range and absent metadata | test_birdnet.py, +range.json |
| D1 Unlabelled representations | backend/engines/yamnet_adapter.py | Partial | 128-D masked Mel and 256-D supervised YOLO demonstrated. Broader generalization pending | Retrieve similar unlabelled clips and images with hidden labels for scoring | +retrieval.csv |
| D2 Recurring biological patterns | backend/engines/similarity_engine.py, backend/engines/clustering_engine.py | Partial | Validate recurrence across sessions and sites | Group recurrences across days while excluding duplicates | test_analytics.py, evaluation/results/pilot_inference.json, +recurrence.csv |
| D3 Cluster unfamiliar audio and visuals | backend/engines/clustering_engine.py | Partial | Pilot DBSCAN and unknown review available. Need independent cluster labels | Cluster withheld taxa in both modalities and inspect memberships | +members.csv |
| D4 Biological similarity versus artefacts | backend/engines/discovery_experiments.py | Partial | Three SNRs measured. Control recorder and habitat effects | Compare same caller across devices against different callers on one device | +controls.csv |
| E1 Known species | backend/engines/open_set_engine.py, backend/engines/speciesnet_adapter.py, backend/engines/birdnet_adapter.py | Partial | Larger independent calibration & known test sets | Measure retained correct names alongside unknowns | test_open_set.py, evaluation/results/open_set_evaluation.json |
| E2 Potentially unfamiliar biology | backend/engines/open_set_engine.py, backend/engines/anomaly_engine.py | Partial | Acoustic species holdouts and improved visual validation | Separate biological novelty from statistical outliers and noise | test_open_set.py, evaluation/results/open_set_evaluation.json |
| E3 Noise and false detections | backend/engines/open_set_engine.py, backend/engines/yamnet_adapter.py | Partial | Mixed-signal and false-positive noise controls | Run empty frames, false triggers and nonbiological recordings | test_open_set.py, evaluation/results/open_set_evaluation.json |
| E4 Ambiguous or weak evidence | backend/engines/open_set_engine.py, backend/engines/fusion_engine.py | Partial | Statistical threshold calibration on larger calibration split | Distinguish degraded/conflicting samples from clean unfamiliar biology | test_open_set.py, evaluation/results/open_set_evaluation.json |
| E5 Avoid forced known classifications | backend/engines/open_set_engine.py, backend/engines/speciesnet_adapter.py, backend/engines/birdnet_adapter.py | Present | Expanded out-of-reference species coverage | Withhold species and verify zero false-known acceptance | test_open_set.py, evaluation/results/open_set_evaluation.json |
| F1 Distribution and unusual ecology | backend/services/biodiversity_service.py, backend/engines/anomaly_engine.py | Partial | Site and season baselines for ecological deviations | Compare observed richness by zone and flag a planted shift | test_analytics.py, +shift.csv |
| F2 Habitat and environmental evaluation | backend/engines/birdnet_adapter.py | Partial | Apply habitat and measured conditions beyond seasonal priors | Vary habitat alone and inspect rationale with missing-data control | +habitat.json |
| F3 Scores and evidence explanations | backend/engines/fusion_engine.py, backend/engines/decision_engine.py | Partial | Calibrate scores and connect reasons to original media | Trace scores, conflicts and rule triggers to events | test_fusion.py, +trace.json |
| F4 Scientific investigation priorities | configs/decision_rules.json, backend/services/alert_service.py, backend/services/scientific_reasoning_service.py | Partial | Verify the ecological export and evaluate mixed-queue ranking | Review explanations and verify evidence grounding | test_persistence_decision.py, test_scientific_reasoning.py, test_research_assistant.py, evaluation/results/adaption_retrieval_evaluation.json |

## Interactive dashboard (§5)

| ID and requirement | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| 5.1 Species results | frontend/src/pages/WildlifePage.tsx, frontend/src/pages/AcousticPage.tsx | Present | Expand independent media checks | Match displayed species and ranks against API responses | +species.png |
| 5.2 Signals and spectrograms | frontend/src/components/AudioWaveformPlayer.tsx | Partial | Interactive pilot log-Mel spectrogram available. Extend to arbitrary uploads | Seek to a known call and compare both views at the same time | +signal.png |
| 5.3 Camera-trap observations | frontend/src/pages/WildlifePage.tsx | Present | Expand multi-animal checks | Inspect a multi-animal image and compare detections with API | +camera.png |
| 5.4 Unknown biological clusters | frontend/src/pages/AnomaliesPage.tsx | Partial | Isolate unfamiliar biological groups in acoustic projection and add visual evidence | Select a cluster and trace members to withheld media | +clusters.png |
| 5.5 Biodiversity trends and ecological correlations | frontend/src/pages/BiodiversityPage.tsx | Partial | Connect activity summaries with ecological covariates | Compare site trends with known environmental variation | +trends.png |
| 5.6 Confidence and scientific priorities | frontend/src/pages/ObservationsPage.tsx, frontend/src/pages/AlertsPage.tsx | Partial | Validate cross-record priority ranking | Inspect confidence and reasons in a prioritized queue | +priorities.png |

## Evaluation (§6)

Use independent labelled references and disjoint recording sessions for evaluation. Record per-class sample counts, including rare taxa. Preserve a separate withheld-species split. A passing unit test alone cannot establish field accuracy.

| ID and criterion | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| 6.1 Known accuracy | backend/engines/dataset_engine.py, backend/services/discovery_service.py | Partial | Larger independent labelled records (current test known denominator N=3) | Reserve reference coverage and report top-1 accuracy and macro F1 on frozen test rows | test_dataset_engine.py, evaluation/results/open_set_evaluation.json |
| 6.2 Unknown detection | backend/engines/open_set_engine.py, backend/engines/dataset_engine.py | Partial | Independent visual and acoustic holdout taxa | Verify species, session and hash isolation, then measure reference novelty recall and false-known rate | test_open_set.py, evaluation/results/open_set_evaluation.json |
| 6.3 Multimodal integration | tests/test_fusion.py | Unmeasured | Paired benchmark | Compare joint, single, mismatched and missing-source results | +ablation.csv |
| 6.4 Noise resilience and uncertainty | tests/test_audio.py, tests/test_fusion.py | Unmeasured | Controlled degradation and calibration | Plot accuracy and abstention against signal quality | +robustness.csv |
| 6.5 Biological clustering quality | tests/test_analytics.py | Unmeasured | Independent expert groups | Compare assignments with expert labels using adjusted Rand index and report outlier rate | +clusters.csv |
| 6.6 Explainability and scientific reasoning | backend/engines/decision_engine.py, backend/services/scientific_reasoning_service.py | Partial | Run a genuine assisted comparison and independent reviewer assessment | Measure schema validity, grounding, contradiction & uncertainty coverage | test_scientific_reasoning.py, test_research_assistant.py, evaluation/results/adaption_retrieval_evaluation.json |
| 6.7 Functionality and innovation | backend/main.py, frontend/src/App.tsx | Unmeasured | Reproducible integrated comparison | Replay a complete discovery case and document improvements over known-only classification | +demo.md |


## Bonus Mission — The Ghost Population (Sampling-Bias Correction & Ecological Intelligence)

| ID and requirement | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| GP-1 Safe ingestion & SHA-256 checksums | backend/engines/ghost_engine.py, scripts/prepare_ghost_dataset.py | Present | None for Phase 4A | Reject traversal, unexpected files, corrupt archives and size limits | tests/test_ghost_population.py, evaluation/results/ghost_data_quality.json |
| GP-2 Deterministic cleaning & duplicate handling | backend/engines/ghost_engine.py | Present | None for Phase 4A | Collapse equivalent dups, quarantine conflicts, never coerce missing to 0 | tests/test_ghost_population.py, docs/GHOST_CLEANING_REPORT.md |
| GP-3 Strict CAL/BLIND isolation | backend/engines/ghost_engine.py | Present | Maintain isolation when changing features | Verify 60 CAL / 60 BLIND mutually exclusive and no `occupied` in features | tests/test_ghost_population.py |
| GP-4 Reproducible feature grid (site, species, wave) | backend/engines/ghost_engine.py | Present | Retain fold-specific CAL preprocessing | 4,800 rows covering 120×10×4 without target or future-wave leakage | tests/test_ghost_population.py, docs/GHOST_DATA_DICTIONARY.md |
| GP-5 Naive CAL-only baseline & W0→W3 loss audit | backend/engines/ghost_engine.py | Present | None for Phase 4A | Reproduce W0–W3 detected/occupied counts and 101/120/47 local losses | evaluation/results/ghost_naive_baseline.json |
| GP-6 Backend API & offline dashboard | backend/api/routes/ghost.py, frontend/src/pages/GhostPopulationPage.tsx | Present | Continue cross-device UI checks | Verify `/api/v1/ghost/*` endpoints and frontend build | tests/test_ghost_population.py |
| GP-7 Bias-corrected occupancy modeling across all waves | backend/engines/ghost_intelligence_engine.py, scripts/train_ghost_models.py | Present | Supervised detection-aware estimator (not Bayesian MCMC) | GroupKFold-5 by site_id, Brier selection, CAL OOF & 2,400 BLIND preds | tests/test_ghost_intelligence.py, evaluation/results/ghost_model_comparison.json, evaluation/results/ghost_evaluation.json |
| GP-8 Field-verification optimizer (budget 30, min 2/region) | backend/engines/ghost_optimizer.py, configs/ghost_optimization.json | Present | None | Exact MILP vs exhaustive fixture & constraint checks | tests/test_ghost_intelligence.py, evaluation/results/ghost_verification_plan.json |
| GP-9 Local loss, bias and uncertainty | backend/engines/ghost_intelligence_engine.py | Present | External validation and interval coverage | Reproduce 1,200 changes, 12 region-wave summaries and 4,800 uncertainty rows | ghost_evaluation.json, ghost_sampling_bias.json, PHASE_5_GAP_AUDIT.md |

## Research and mandatory Adaption use

| ID and requirement | Existing source | Status | Missing work | Acceptance test | Evidence artifact |
|---|---|---|---|---|---|
| R1 Offline import and provenance | scripts/prepare_adaption_dataset.py, backend/engines/adaption_dataset.py | Present | Monitor changes to the verified two-field export schema | Parse malformed, escaped, CSV, JSONL and JSON inputs without modifying originals | test_research_assistant.py, adaption_dataset_quality.json |
| R2 Actual Adaption use | backend/services/research_import.py | Present | 626 indexed from 1,000 team-supplied rows. Retain vendor evidence separately | Verify origin, checksum, accepted rows and real example IDs | adaption_integration_status.json |
| R3 Scientific guidance for both missions | backend/engines/research_engine.py, frontend/src/components/ResearchPanel.tsx | Partial | Expert validation and broader retrieval coverage | Review actual media, saved records and Ghost cases without changing predictions or allocations | test_research_assistant.py, PHASE_5_GAP_AUDIT.md |
| R4 Independent retrieval evaluation | evaluation/research_challenge.json, backend/services/research_evaluation.py | Partial | Both arms evaluated. Relevant top-three matches in 9/32 eligible cases. Expert review pending | Compare the same 34 cases and measure relevant methods at 3 | adaption_retrieval_evaluation.json |

See [Phase 6 evidence and commands](DISCOVERY_INTELLIGENCE.md) and [export audit](ADAPTION_AI_INTEGRATION.md).
