# BioNovel Discovery Engine — Implementation Plan (Phase 3)

## 1. Initial Code Audit Summary

Inspection of the local `feature/beyond-the-canopy` repository (commit `54a2eaa`) confirmed:

1. **Pydantic Schemas**: Canonical contracts exist in `backend/schemas/detection.py` (`DetectionEvent`, `Modality`, `BoundingBox`, `Location`), `backend/schemas/wildlife.py` (`SpeciesCandidate`, `WildlifeDetection`, `WildlifeAnalysisResponse`), `backend/schemas/audio.py` (`AudioAnalysisResponse`, `AcousticFeatures`, `BirdNetAnalysisResponse`, `BirdNetPredictionItem`), `backend/schemas/fusion.py` (`ObservationContext`, `FusedObservation`, `FusionResponse`), `backend/schemas/analytics.py` (`EmbeddingRecord`, `SimilarityResult`, `AnomalyResult`), and `backend/schemas/dataset.py` (`DatasetSample`, `DatasetSummary`, `SplitRequest`).
2. **Dataset Manifest & Splits**: `datasets/pilot/manifest.jsonl` and `backend/engines/dataset_engine.py` / `backend/services/dataset_service.py` persist 69 eligible records in SQLite (`dataset_catalog`, `dataset_samples`): `reference` (43), `calibration` (13), and `test` (13), with all 6 *Equus quagga* (plains zebra) sequences held out in `test` (`evaluation_group="held_out"`).
3. **YAMNet Embedding Persistence**: `backend/engines/embedding_engine.py` (`EmbeddingEngine`, `extract_yamnet_embedding_records`, `validate_and_normalize_vector`) extracts and L2-normalizes 1024-D `yamnet-tflite` (`1.0`) embeddings and stores them in SQLite `acoustic_embeddings`. `AcousticSimilarityEngine` and `AcousticAnomalyEngine` enforce strict model name, version, and dimension compatibility.
4. **SpeciesNet Output Structure**: `backend/engines/speciesnet_adapter.py` (`parse_speciesnet_taxonomy`, `SpeciesNetEngine`) parses 7-part labels into `SpeciesCandidate` and `WildlifeDetection` with explicit `taxon_rank` (`species`, `genus`, `family`, `order`, `class`, `coarse_category`, `blank`, `unknown`), `is_confirmed_species`, `is_uncertain_or_unknown`, MegaDetector v5a bounding boxes, and `DetectionEvent` objects. No verified visual embedding vector is emitted by YOLO11n, MegaDetector v5a, or SpeciesNet.
5. **BirdNET Output Structure**: `backend/engines/birdnet_adapter.py` (`BirdNetClassifier`, `NON_SPECIES_CLASSES`) runs at 48 kHz in 3.0s windows, separating taxonomic species (`is_species=True`) from 11 non-species classes (`Dog`, `Engine`, `Environmental`, `Fireworks`, `Gun`, `Human non-vocal`, `Human vocal`, `Human whistle`, `Noise`, `Power tools`, `Siren`), and optionally applies geographic occurrence filtering via `meta-model.tflite`.
6. **Fusion Evidence & Relationships**: `backend/engines/fusion_engine.py` (`MultimodalFusionEngine`) fuses events using `configs/label_mapping.json`, enforcing strict spatial/temporal alignment (no silent assumption of simultaneous uploads) and keeping per-model scores separate (`individual_model_scores`).
7. **SQLite Schema**: `backend/core/database.py` manages 12 existing tables in `data/wildsense.db`. We will extend `_SCHEMA_SQL` non-destructively with `bionovel_reference_index` and `bionovel_reference_meta` (and reuse `acoustic_embeddings` for 1024-D YAMNet vectors), without introducing a second database.
8. **Service & Route Integration**: `backend/main.py` registers all routers under `settings.api_prefix` (`/api`). We will add `backend/api/routes/discovery.py` with prefix `/v1/discovery` -> `/api/v1/discovery/*`.

## 2. Implementation Architecture

- **`backend/core/config.py`**: Add configurable BioNovel open-set policy defaults (`discovery_*` fields) and environment variable parsing; expose `configs/bionovel_policy.json` or typed policy metadata.
- **`backend/core/database.py`**: Add `bionovel_reference_index` and `bionovel_reference_meta` tables non-destructively.
- **`backend/schemas/discovery.py`**: Typed Pydantic v2 contracts for:
  - `DecisionCategory = Literal["known_species", "potentially_unfamiliar_biology", "environmental_noise", "ambiguous"]`
  - `ReferenceEntry`, `ReferenceBuildRequest`, `ReferenceBuildResponse`
  - `DiscoveryPolicyConfig`, `DiscoveryAnalyzeRequest`, `DiscoveryAnalysisResponse`
  - `DiscoveryEvaluateRequest`, `DiscoveryEvaluationResponse`, `DiscoveryStatusResponse`
- **`backend/engines/open_set_engine.py`**:
  - `ReferenceIndexManager`: Builds reproducible reference indices from `split == "reference"` only; excludes `calibration`, `test`, and `held_out` (`Equus quagga`) records; deduplicates by `source_hash` and `sample_id`; extracts and persists 1024-D YAMNet embeddings via `EmbeddingEngine` for supported audio files; records image/tabular taxonomic reference coverage while explicitly marking visual embedding similarity as `unavailable`.
  - `BioNovelOpenSetEngine`: Evaluates 7 explicit evidence pillars (known species evidence, biological evidence, reference similarity, environmental evidence, signal quality, multimodal evidence, ecological context) using configurable thresholds without averaging incompatible scores into fake probabilities. Enforces conservative scientific abstention (`ambiguous`) on weak/conflicting/missing-reference/low-quality/family-only evidence.
- **`backend/services/discovery_service.py`**: Orchestrates `status`, `reference/build`, `analyze` (accepting raw media uploads, local dataset samples, or precomputed inference outputs), and `evaluate` (running split-aware experiments on `calibration` or `test` without ever using `test` labels for threshold selection, saving `evaluation/results/open_set_evaluation.json`).
- **`backend/api/routes/discovery.py`**: Implements:
  - `GET /api/v1/discovery/status`
  - `POST /api/v1/discovery/analyze`
  - `POST /api/v1/discovery/reference/build`
  - `POST /api/v1/discovery/evaluate`
- **Frontend Integration**: Extend `frontend/src/types/api.ts`, `frontend/src/services/apiClient.ts`, `frontend/src/pages/AnalyzePage.tsx` (BioNovel Open-Set Decision panel), and `frontend/src/pages/DatasetsPage.tsx` (Discovery Reference & Evaluation status card).
- **Tests & Documentation**: `tests/test_open_set.py`, `tests/test_discovery_api.py`, `docs/OPEN_SET_METHODOLOGY.md`, updates to `docs/REQUIREMENTS_MATRIX.md`, `docs/DATASET_CARD.md`, and `README.md`.
