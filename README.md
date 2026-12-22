# WildSense AI

**Multimodal Biodiversity Discovery & Ecological Intelligence**

Start with the [local product demonstration](docs/PRODUCT_DEMO.md) for live uploads, interactive reference comparisons, scientific reports and the browser verification command. The [demo picker](http://127.0.0.1:8000/analyze#demo) runs local inference on selected pilot media.

[Phase 6 discovery laboratory and reproduction commands](docs/DISCOVERY_INTELLIGENCE.md) cover masked acoustic training, noise experiments, visual similarity, candidate groups and the [Adaption comparison](docs/ADAPTION_AI_INTEGRATION.md). The original recognition workflow remains active.

WildSense AI is a local FastAPI and SQLite application with a twelve-page React and TypeScript dashboard. It processes images, sampled video frames and audio, correlates evidence by time and place, and stores observations for review. Saved records support verification, exports, configurable alerts and biodiversity summaries.

YOLO11n detects broad object classes. MegaDetector and SpeciesNet handle camera-trap images. YAMNet provides sound categories and acoustic embeddings, and BirdNET v2.4 produces species candidates. Similarity search, DBSCAN and Isolation Forest help inspect recordings. An outlier or cluster alone does not establish an unfamiliar species.

## AI Research Assistant · Phase 5–8

Open [Research](http://127.0.0.1:8000/research) for evidence-based guidance from SQLite observations and the Ghost field plan. The same review is available in media, discovery and ecological result panels. Without genuine ecological exports the assistant shows **Awaiting Adaption AI dataset** and uses offline rules. The earlier development corpus is separate.

The importer supports multiple genuine Adaption AI exports simultaneously with independent provenance, SHA-256 verification, within-file and cross-dataset deduplication, staged atomic index replacement, and per-record source attribution:

- `wildlife_eco_intelligence.jsonl`: 1,000 rows → 626 accepted, 374 rejected, 0 duplicates
- `wildsense_rare_ecological_scenarios.jsonl`: 500 rows → 438 accepted, 62 rejected, 0 duplicates
- Combined offline TF-IDF index: 1,500 rows → **1,064 accepted**, 436 rejected, 0 duplicates (0 cross-dataset)

```powershell
# Validate all local exports in datasets/adaption_reasoning/ and write challenge reports
.\.venv\Scripts\python.exe scripts\prepare_adaption_dataset.py
# After checking that the team's original exports are genuine and synthetic
.\.venv\Scripts\python.exe scripts\prepare_adaption_dataset.py --confirm-adaption
# Or explicitly select specific exports (repeatable --input)
.\.venv\Scripts\python.exe scripts\prepare_adaption_dataset.py `
  --input datasets\adaption_reasoning\wildlife_eco_intelligence.jsonl `
  --input datasets\adaption_reasoning\wildsense_rare_ecological_scenarios.jsonl `
  --confirm-adaption
.\.venv\Scripts\python.exe scripts\demo_adaption.py
# With the official Ghost data prepared
.\.venv\Scripts\python.exe scripts\demo_adaption.py --ghost SITE-113 SP07
```

Place verified `wildlife_eco_intelligence` / `wildsense_rare_ecological_scenarios` JSONL, JSON or CSV exports under `datasets/adaption_reasoning/` or pass `--input` (repeatable). The command makes no network calls. See [verified import and installation](docs/ADAPTION_AI_INTEGRATION.md), [API and challenge protocol](docs/RESEARCH_RECOMMENDATION_ENGINE.md) and [submission gaps](docs/PHASE_5_GAP_AUDIT.md).

## Start here

- [Baseline audit](docs/BASELINE_AUDIT.md) records the tested environment, results and limitations.
- [Mission 02 requirements](docs/REQUIREMENTS_MATRIX.md) separates current functionality from competition gaps.
- [Asset restoration](docs/ASSET_RESTORATION.md) covers the ignored files needed for inference. See the [model inventory](docs/MODEL_INVENTORY.md) for hashes and license notices, including YOLO11n AGPL and BirdNET weight restrictions.
- [Demo guide](docs/DEMO_GUIDE.md) and [configuration notes](docs/HACKATHON_ADAPTATION.md) describe the prepared environment.

## Windows development setup

Use Python 3.11 and Node.js 22 or later with npm. Run in PowerShell from the repository root. Dependency installation needs package registry access or a prepared cache. The following setup does not fetch weights.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests -q -rs
Push-Location frontend
npm ci
npm run build
Pop-Location
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Visit [the dashboard](http://127.0.0.1:8000/), [health](http://127.0.0.1:8000/api/health) and [API docs](http://127.0.0.1:8000/docs). Without a build the root returns API status. For live UI editing, run `npm run dev` in `frontend/` in a second terminal. Vite proxies `/api` to port 8000. The production build uses Vite. Check types separately with `npx --no-install tsc --noEmit` in that directory.

Defaults are in [backend settings](backend/core/config.py). For local overrides copy [.env.example](.env.example) or [frontend/.env.example](frontend/.env.example) to the adjacent `.env` if absent. No API key is required. Keep credentials out of templates, logs and all browser settings including `VITE_*`. Keep the server on loopback as the API has no login.

Startup initializes `data/wildsense.db` with tables and indexes if absent. Back up existing databases before schema changes. There is no versioned upgrade runner. The test suite uses temporary storage and skips asset-dependent cases on a clean clone. For an initial audio check without models use `signal_baseline`.

## Dataset Intelligence

Open `/datasets` to inspect the local catalogue. The [Phase 2B pilot](docs/DATASET_ACQUISITION.md) has 69 eligible records from four public sources and 43 reference, 13 calibration and 13 test rows. All five model integrations ran locally. See [runtime verification](docs/RUNTIME_VERIFICATION.md), the [dataset card](docs/DATASET_CARD.md) and [source register](docs/DATASET_SOURCES.md). The aggregate evidence is tracked. A fresh checkout begins empty because the media, weights and SQLite database are ignored.

```powershell
.\.venv\Scripts\python.exe scripts/acquire_dataset.py --dry-run
.\.venv\Scripts\python.exe scripts/validate_dataset.py
```

Review the acquisition guide before downloading or replacing a catalogue. Historical CLI examples below refer to the original demonstration pack. Use the guide's reference probes for the new pilot.

## API and CLI examples

### Vision Endpoints & CLI
- `POST /api/analyze/image` (multipart `file`, optional `confidence_threshold`, `source`, `save_annotated`)
- `POST /api/analyze/video` (multipart `file`, optional `confidence_threshold`, `frame_stride`, `max_frames`, `save_annotated`)
- Standalone script:
  ```powershell
  python scripts\run_vision_inference.py --input sample_inputs\sample_bus.jpg --conf 0.25
  ```

### Acoustic Endpoints & CLI
- `GET /api/v1/audio/status` — inspect active acoustic classifier (`yamnet-tflite` or `signal_baseline`), runtime (`ai-edge-litert`), supported formats, and configured sample rate/segment duration.
- `POST /api/v1/audio/analyze` — upload `.wav`, `.mp3`, or `.flac` audio (supports `analysis_mode`, `confidence_threshold`, `top_k`, `segment_duration_sec`, `include_embeddings`):
  ```powershell
  curl.exe -F "file=@sample_inputs/audio/frog_call.wav" http://127.0.0.1:8000/api/v1/audio/analyze
  ```
- Standalone script:
  ```powershell
  python scripts\run_audio_inference.py --input sample_inputs\audio\bird_chirping.wav --conf 0.20 --top-k 3
  ```

### Wildlife Species Recognition Endpoints (Phase 5A: Google SpeciesNet)
- `GET /api/v1/wildlife/status` — inspect local `models/speciesnet/` assets (`v4.0.3a` + MegaDetector `v5a`) and `.venv_speciesnet` worker availability.
- `POST /api/v1/wildlife/analyze` — identify wildlife species in an uploaded image with optional `country` (ISO Alpha-3, e.g. `IND`), `admin1_region`, `latitude`, `longitude`, `confidence_threshold`, and `top_k`:
  ```powershell
  curl.exe -F "file=@sample_inputs/wildlife/bengal_tiger.jpg" -F "country=IND" http://127.0.0.1:8000/api/v1/wildlife/analyze
  ```
- SpeciesNet runs inside an isolated `.venv_speciesnet` environment so `setuptools` and `opencv-python` in `.venv` are never downgraded or overwritten.

### Multimodal Fusion Endpoints
- `POST /api/v1/fusion/analyze` — upload optional `image`, `video`, and/or `audio` along with `ObservationContext` (`session_id`, `sensor_zone`, timezone-aware `capture_timestamp` / `recording_start_timestamp`, coordinates, or `user_confirmed_shared_session`):
  ```powershell
  curl.exe -F "image=@sample_inputs/bird_sample.jpg" -F "audio=@sample_inputs/audio/bird_chirping.wav" -F "sensor_zone=wetland-north" -F "capture_timestamp=2026-12-18T06:30:00Z" -F "recording_start_timestamp=2026-12-18T06:30:00Z" http://127.0.0.1:8000/api/v1/fusion/analyze
  ```
- `POST /api/v1/fusion/events` — fuse precomputed standardized `DetectionEvent` JSON payloads.
- Semantic mappings live in [configs/label_mapping.json](configs/label_mapping.json) and can be edited without code changes.

### BirdNET Avian Acoustic Species Endpoints (Phase 5B: BirdNET V2.4)
- `GET /api/v1/birdnet/status` — inspect local `models/birdnet/` V2.4 weights (`audio-model.tflite`, `en_us.txt`, `meta-model.tflite`), runtime (`ai-edge-litert`), and MIT / CC BY-NC-SA 4.0 license separation.
- `POST /api/v1/birdnet/analyze` — identify bird species from `.wav`, `.mp3`, or `.flac` audio at `48 kHz` (`3.0 s` windows) with optional `confidence_threshold`, `top_k`, `overlap_sec`, `latitude`, `longitude`, and `recording_date`:
  ```powershell
  curl.exe -F "file=@sample_inputs/birdnet/indian_peafowl.wav" -F "latitude=11.4" -F "longitude=76.7" -F "recording_date=2025-03-15" http://127.0.0.1:8000/api/v1/birdnet/analyze
  ```
- Audio modes on `/api/v1/audio/analyze` & `/api/v1/audio/status`: `auto`, `yamnet` (16 kHz AudioSet + 1024-D embeddings), `birdnet` (48 kHz BirdNET V2.4 species), `combined` (both models in parallel while keeping 1024-D embeddings), and `signal_baseline`.

### Acoustic Modes, Limitations & Licensing
- **YAMNet (`auto` / `yamnet`):** Runs local Google YAMNet (`models/yamnet/yamnet.tflite`, 521 AudioSet classes, Apache-2.0) on CPU via `ai-edge-litert`. Predictions are timestamped (`0.96 s` window / `0.48 s` hop) with pooled `1024`-D embeddings and measured inference latency. AudioSet labels are general acoustic/environmental categories (`species` remains `null`).
- **BirdNET V2.4 (`birdnet` / `/api/v1/birdnet/*`):** Runs local BirdNET V2.4 (`models/birdnet/audio-model.tflite`, `6,522` classes across birds and 11 non-species classes) via `ai-edge-litert` at `48,000 Hz` in `3.0 s` windows. **Important License Note:** `BirdNET-Analyzer` code is MIT-licensed, while the pretrained weights carry noncommercial restrictions. See the [license discrepancy](docs/MODEL_INVENTORY.md) before sharing.
- **Combined Mode (`combined`):** Runs YAMNet (`16 kHz` + `1024`-D embeddings) and BirdNET (`48 kHz` decoded directly from original audio) together without letting broad YAMNet `Bird` labels claim independent species confirmation or conflating repeated call detections with individual bird counts.
- **Signal Baseline (`signal_baseline`):** Pass `analysis_mode=signal_baseline` (API) or `--mode signal_baseline` (CLI) to extract DSP features without running any classifier (`predictions: []`).
- **Offline Safeguard:** Missing local YAMNet/BirdNET weights or `AUDIO_MODEL_PATH` targets fail explicitly with HTTP `503` (`ModelNotFoundError`) and never trigger network downloads at inference time.

### Advanced ML & Biodiversity Analytics Endpoints (Phase 6A)
- `GET /api/v1/analytics/status` — inspect `scikit-learn`/`numpy`/`scipy`/`joblib` versions, stored embedding counts, and persisted anomaly baselines.
- `POST /api/v1/analytics/similarity` — cosine similarity search over L2-normalized `1024`-D YAMNet embeddings with metadata filters and duplicate source exclusion.
- `POST /api/v1/analytics/anomaly/train` & `POST /api/v1/analytics/anomaly/detect` — separate `IsolationForest` baseline fitting (`joblib` persistence, explicit `insufficient_baseline` & `demonstration_only` safety flags) and outlier scoring.
- `POST /api/v1/analytics/cluster` — high-dimensional cosine `DBSCAN` clustering paired with a strictly separate `2D PCA` visualization projection.
- `POST /api/v1/analytics/biodiversity` — observed species richness, Shannon $H'$, Gini-Simpson $(1 - D)$, and spatio-temporal activity summaries over deduplicated species-level records (excluding unknowns, higher taxa, coarse labels, and repeated audio windows).

### Persistent Observations, Decision Rules, Alerts & Dashboard (Phase 6B)
- **Persist Pipeline Outputs:** Pass `save_result=true` (with optional `sensor_zone` and `session_id`) to `/api/analyze/image`, `/api/analyze/video`, `/api/v1/wildlife/analyze`, `/api/v1/audio/analyze`, `/api/v1/birdnet/analyze`, or `/api/v1/fusion/analyze`.
- **Observations & Verification:** `GET/POST /api/v1/observations`, `GET /api/v1/observations/export?format=csv|json`, `GET/DELETE /api/v1/observations/{observation_id}`, `PATCH /api/v1/observations/{observation_id}/verify` (stores corrections and review history separately without altering original model predictions).
- **Rules & Alerts:** `GET /api/v1/rules`, `POST /api/v1/rules/evaluate`, `PATCH /api/v1/rules/{rule_id}`, `GET /api/v1/alerts`, `GET /api/v1/alerts/{alert_id}`, `PATCH /api/v1/alerts/{alert_id}/status`. Rules live in [configs/decision_rules.json](configs/decision_rules.json); speculative high-risk rules ship disabled by default.
- **Dashboard Summary:** `GET /api/v1/dashboard/summary` aggregates SQLite observations, alerts, and disk model readiness without triggering inference.

### BioNovel Discovery Engine (Phase 3 Open-Set Recognition)
- `GET /api/v1/discovery/status` — inspect reference index status, model availability, visual embedding availability (`unavailable_no_extractor`), and provisional uncalibrated threshold policy.
- `POST /api/v1/discovery/reference/build` — build a reproducible SQLite reference index strictly from `split == "reference"` (excluding calibration, test, duplicates, and held-out *Equus quagga*).
- `POST /api/v1/discovery/analyze` (and `POST /api/v1/discovery/analyze/media`) — classify observations into `known_species`, `potentially_unfamiliar_biology`, `environmental_noise`, or `ambiguous` with full supporting/contradicting evidence, uncertainty reasons, and investigation guidance.
- `POST /api/v1/discovery/evaluate` — evaluate the open-set engine on `calibration` or `test` splits and write `evaluation/results/open_set_evaluation.json`. See [OPEN_SET_METHODOLOGY.md](docs/OPEN_SET_METHODOLOGY.md) and [BIONOVEL_IMPLEMENTATION.md](docs/BIONOVEL_IMPLEMENTATION.md).

### Scientific Investigation Copilot & Adaption AI Integration (Phase 4)
- `GET /api/v1/research/status`, `GET /api/v1/research/adaption/status`, `POST /api/v1/research/explain`, `GET /api/v1/research/evaluation` — retrieval-grounded Scientific Investigation Copilot (`local_baseline` offline fallback or `adaption_enhanced_retrieval` over validated Adaption-optimized artifacts).
- **Dataset & Credit-Safe Pipeline:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/prepare_adaption_dataset.py --legacy-dev
  .\.venv\Scripts\python.exe scripts/run_adaption_pipeline.py --mode dry-run
  ```
- See [ADAPTION_INTEGRATION.md](docs/ADAPTION_INTEGRATION.md) and [SCIENTIFIC_REASONING_METHODOLOGY.md](docs/SCIENTIFIC_REASONING_METHODOLOGY.md). Credit-consuming Adaption operations remain gated behind explicit user approval.

## Frontend dashboard
- **Pages (`/`, `/datasets`, `/analyze`, `/wildlife`, `/acoustic`, `/biodiversity`, `/anomalies`, `/observations`, `/alerts`, `/research`, `/ghost`, `/settings`):** Modular React + Vite + Tailwind CSS + Recharts + Lucide UI connected to FastAPI via [frontend/src/services/apiClient.ts](frontend/src/services/apiClient.ts).
- **Hackathon Adaptability:** Toggle enabled routes, labels, default monitoring profiles, confidence thresholds, and feature flags from [frontend/src/config/appConfig.ts](frontend/src/config/appConfig.ts) without rewriting page logic.
- **Offline Assets:** Uses system typography, bundled Lucide SVG icons, client-side Web Audio waveform decoding, and local licensed sample media served via `/api/v1/media/samples/*` and `/api/v1/media/outputs/*` (zero external CDNs).

## Prepared Windows demo

After restoring assets and building the frontend, run `.\start_wildsense.bat --no-browser`. Omit the flag to open the dashboard automatically. The launcher checks a subset of assets and port 8000 before starting Uvicorn, then polls health. See `logs/` for output. Use `.\stop_wildsense.bat` after checking that the PID in `data/wildsense_pids.json` still belongs to this server.

Review [the backup script](scripts/backup_project.ps1) before use. Its snapshots can contain sensitive observation data, local assets and compiled frontend settings. Keep them private and store datasets separately.


## Bonus Mission: The Ghost Population (Phases 4A–4D)

Independent offline ecological intelligence namespace (`ghost_population`) for sampling-bias correction, local species loss detection, uncertainty quantification, and exact MILP field-verification optimization.

**Windows PowerShell Reproduction:**
```powershell
Set-Location E:\WildlifeAI\WildSenseAI
.\.venv\Scripts\python.exe scripts\prepare_ghost_dataset.py
.\.venv\Scripts\python.exe scripts\train_ghost_models.py
```

Documentation:
- [docs/GHOST_POPULATION.md](docs/GHOST_POPULATION.md)
- [docs/GHOST_CLEANING_REPORT.md](docs/GHOST_CLEANING_REPORT.md)
- [docs/GHOST_METHODOLOGY.md](docs/GHOST_METHODOLOGY.md)
- [docs/GHOST_MODEL_EVALUATION.md](docs/GHOST_MODEL_EVALUATION.md)
- [docs/GHOST_FIELD_OPTIMIZATION.md](docs/GHOST_FIELD_OPTIMIZATION.md)
