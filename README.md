# WildSense AI

A modular multimodal wildlife intelligence platform foundation built with **Python 3.11+**, **FastAPI**, **React + Vite**, and **SQLite**.

> **Current Phases:** Phase 1 (Foundation), Phase 2 (YOLO11n + OpenCV Computer Vision), Phase 3A/3B (Acoustic Preprocessing + Pretrained YAMNet TFLite Classifier), Phase 4 (Multimodal Evidence Fusion), and Phase 5A (Google SpeciesNet Wildlife Recognition) are implemented. No problem-specific risk scoring or frontend UI redesign is included yet.

## Project Structure

```text
WildSense-AI/
├── backend/
│   ├── api/
│   │   └── routes/
│   │       ├── audio.py         # GET /api/v1/audio/status, POST /api/v1/audio/analyze
│   │       ├── fusion.py        # POST /api/v1/fusion/analyze, POST /api/v1/fusion/events
│   │       ├── health.py        # GET /api/health endpoint
│   │       ├── vision.py        # POST /api/analyze/image, POST /api/analyze/video
│   │       └── wildlife.py      # GET /api/v1/wildlife/status, POST /api/v1/wildlife/analyze
│   ├── core/
│   │   ├── config.py            # Centralized env-backed Settings
│   │   ├── database.py          # SQLite connection & health utilities
│   │   ├── exceptions.py        # Domain error types
│   │   └── logging_config.py    # Centralized logging setup
│   ├── decision/                # Future problem-specific decision/risk rules
│   ├── engines/
│   │   ├── acoustic_engine.py   # Acoustic signal baseline & classifier protocol
│   │   ├── fusion_engine.py     # Multimodal evidence fusion & hierarchy grouping
│   │   ├── species_adapter.py   # Replaceable vision species adapter
│   │   ├── speciesnet_adapter.py# Offline SpeciesNet worker bridge & taxonomy parser
│   │   ├── speciesnet_worker.py # Isolated .venv_speciesnet JSON-lines inference worker
│   │   ├── tracker.py           # SimpleIOUTracker for video frames
│   │   ├── yamnet_adapter.py    # Offline Google YAMNet TFLite adapter (ai-edge-litert)
│   │   └── yolo_engine.py       # Offline YOLO11n singleton engine
│   ├── preprocessing/
│   │   ├── audio.py             # Audio decoding, resampling, segmentation, features
│   │   └── vision.py            # Image/video decoding, annotation, frame extraction
│   ├── schemas/
│   │   ├── audio.py             # AudioMetadata, AcousticFeatures, AudioAnalysisResponse
│   │   ├── detection.py         # Canonical DetectionEvent Pydantic schema
│   │   ├── fusion.py            # ObservationContext, FusedObservation, FusionResponse
│   │   ├── health.py            # HealthResponse & DatabaseHealth schemas
│   │   ├── vision.py            # ImageAnalysisResponse & VideoAnalysisResponse
│   │   └── wildlife.py          # WildlifeModelStatus & WildlifeAnalysisResponse
│   ├── services/
│   │   ├── audio_service.py     # Acoustic pipeline orchestration
│   │   ├── fusion_service.py    # Multimodal upload & event fusion orchestration
│   │   ├── vision_service.py    # Computer vision pipeline orchestration
│   │   └── wildlife_service.py  # Standalone SpeciesNet wildlife service
│   └── main.py                  # FastAPI app factory & lifespan hooks
├── configs/
│   └── label_mapping.json       # Configurable YOLO <-> YAMNet semantic mappings
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── HealthBadge.jsx  # Live backend health indicator
│   │   ├── pages/
│   │   │   └── DashboardPage.jsx
│   │   ├── services/
│   │   │   └── apiClient.js     # API client wrapper for /api/*
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── models/                      # Local model weights (gitignored except .gitkeep)
├── datasets/                    # Local datasets (gitignored except .gitkeep)
├── sample_inputs/               # Sample test media (gitignored except .gitkeep)
├── tests/                       # Pytest suite
├── docs/
│   └── architecture.md          # Modular design notes
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Windows Setup Instructions (PowerShell)

### Prerequisites
- **Python 3.11** (or compatible 3.11+ interpreter)
- **Node.js 18+** and **npm**

### 1. Backend Setup

From the repository root (`WildSense-AI`):

```powershell
# Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install backend dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Configure environment variables
Copy-Item .env.example .env
```

Start the FastAPI backend:

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Verify the health endpoint in another PowerShell terminal or browser:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup (React + Vite)

In a new PowerShell terminal:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000` by default.

### 3. Running Tests

From the repository root with your virtual environment active:

```powershell
pytest -v
```

### 4. Computer Vision & Acoustic API / CLI Usage

#### Vision Endpoints & CLI
- `POST /api/analyze/image` (multipart `file`, optional `confidence_threshold`, `source`, `save_annotated`)
- `POST /api/analyze/video` (multipart `file`, optional `confidence_threshold`, `frame_stride`, `max_frames`, `save_annotated`)
- Standalone script:
  ```powershell
  python scripts\run_vision_inference.py --input sample_inputs\sample_bus.jpg --conf 0.25
  ```

#### Acoustic Endpoints & CLI
- `GET /api/v1/audio/status` — inspect active acoustic classifier (`yamnet-tflite` or `signal_baseline`), runtime (`ai-edge-litert`), supported formats, and configured sample rate/segment duration.
- `POST /api/v1/audio/analyze` — upload `.wav`, `.mp3`, or `.flac` audio (supports `analysis_mode`, `confidence_threshold`, `top_k`, `segment_duration_sec`, `include_embeddings`):
  ```powershell
  curl.exe -F "file=@sample_inputs/audio/frog_call.wav" http://127.0.0.1:8000/api/v1/audio/analyze
  ```
- Standalone script:
  ```powershell
  python scripts\run_audio_inference.py --input sample_inputs\audio\bird_chirping.wav --conf 0.20 --top-k 3
  ```

#### Wildlife Species Recognition Endpoints (Phase 5A: Google SpeciesNet)
- `GET /api/v1/wildlife/status` — inspect local `models/speciesnet/` assets (`v4.0.3a` + MegaDetector `v5a`) and `.venv_speciesnet` worker availability.
- `POST /api/v1/wildlife/analyze` — identify wildlife species in an uploaded image with optional `country` (ISO Alpha-3, e.g. `IND`), `admin1_region`, `latitude`, `longitude`, `confidence_threshold`, and `top_k`:
  ```powershell
  curl.exe -F "file=@sample_inputs/wildlife/bengal_tiger.jpg" -F "country=IND" http://127.0.0.1:8000/api/v1/wildlife/analyze
  ```
- SpeciesNet runs inside an isolated `.venv_speciesnet` environment so `setuptools` and `opencv-python` in `.venv` are never downgraded or overwritten.

#### Multimodal Fusion Endpoints
- `POST /api/v1/fusion/analyze` — upload optional `image`, `video`, and/or `audio` along with `ObservationContext` (`session_id`, `sensor_zone`, timezone-aware `capture_timestamp` / `recording_start_timestamp`, coordinates, or `user_confirmed_shared_session`):
  ```powershell
  curl.exe -F "image=@sample_inputs/bird_sample.jpg" -F "audio=@sample_inputs/audio/bird_chirping.wav" -F "sensor_zone=wetland-north" -F "capture_timestamp=2026-12-18T06:30:00Z" -F "recording_start_timestamp=2026-12-18T06:30:00Z" http://127.0.0.1:8000/api/v1/fusion/analyze
  ```
- `POST /api/v1/fusion/events` — fuse precomputed standardized `DetectionEvent` JSON payloads.
- Semantic mappings live in [configs/label_mapping.json](file:///C:/Users/Vaanathi/WildSense-AI/configs/label_mapping.json) and can be edited without code changes.

#### BirdNET Avian Acoustic Species Endpoints (Phase 5B: BirdNET V2.4)
- `GET /api/v1/birdnet/status` — inspect local `models/birdnet/` V2.4 weights (`audio-model.tflite`, `en_us.txt`, `meta-model.tflite`), runtime (`ai-edge-litert`), and MIT / CC BY-NC-SA 4.0 license separation.
- `POST /api/v1/birdnet/analyze` — identify bird species from `.wav`, `.mp3`, or `.flac` audio at `48 kHz` (`3.0 s` windows) with optional `confidence_threshold`, `top_k`, `overlap_sec`, `latitude`, `longitude`, and `recording_date`:
  ```powershell
  curl.exe -F "file=@sample_inputs/birdnet/indian_peafowl.wav" -F "latitude=11.4" -F "longitude=76.7" -F "recording_date=2025-03-15" http://127.0.0.1:8000/api/v1/birdnet/analyze
  ```
- Audio modes on `/api/v1/audio/analyze` & `/api/v1/audio/status`: `auto`, `yamnet` (16 kHz AudioSet + 1024-D embeddings), `birdnet` (48 kHz BirdNET V2.4 species), `combined` (both models in parallel while keeping 1024-D embeddings), and `signal_baseline`.

#### Acoustic Modes, Limitations & Licensing
- **YAMNet (`auto` / `yamnet`):** Runs local Google YAMNet (`models/yamnet/yamnet.tflite`, 521 AudioSet classes, Apache-2.0) on CPU via `ai-edge-litert`. Predictions are timestamped (`0.96 s` window / `0.48 s` hop) with pooled `1024`-D embeddings and measured inference latency. AudioSet labels are general acoustic/environmental categories (`species` remains `null`).
- **BirdNET V2.4 (`birdnet` / `/api/v1/birdnet/*`):** Runs local BirdNET V2.4 (`models/birdnet/audio-model.tflite`, `6,522` classes across birds and 11 non-species classes) via `ai-edge-litert` at `48,000 Hz` in `3.0 s` windows. **Important License Note:** `BirdNET-Analyzer` code is MIT-licensed, whereas pretrained BirdNET V2.4 weights are licensed under **CC BY-NC-SA 4.0** (non-commercial restriction).
- **Combined Mode (`combined`):** Runs YAMNet (`16 kHz` + `1024`-D embeddings) and BirdNET (`48 kHz` decoded directly from original audio) together without letting broad YAMNet `Bird` labels claim independent species confirmation or conflating repeated call detections with individual bird counts.
- **Signal Baseline (`signal_baseline`):** Pass `analysis_mode=signal_baseline` (API) or `--mode signal_baseline` (CLI) to extract DSP features without running any classifier (`predictions: []`).
- **Offline Safeguard:** Missing local YAMNet/BirdNET weights or `AUDIO_MODEL_PATH` targets fail explicitly with HTTP `503` (`ModelNotFoundError`) and never trigger network downloads at inference time.

#### Advanced ML & Biodiversity Analytics Endpoints (Phase 6A)
- `GET /api/v1/analytics/status` — inspect `scikit-learn`/`numpy`/`scipy`/`joblib` versions, stored embedding counts, and persisted anomaly baselines.
- `POST /api/v1/analytics/similarity` — cosine similarity search over L2-normalized `1024`-D YAMNet embeddings with metadata filters and duplicate source exclusion.
- `POST /api/v1/analytics/anomaly/train` & `POST /api/v1/analytics/anomaly/detect` — separate `IsolationForest` baseline fitting (`joblib` persistence, explicit `insufficient_baseline` & `demonstration_only` safety flags) and outlier scoring.
- `POST /api/v1/analytics/cluster` — high-dimensional cosine `DBSCAN` clustering paired with a strictly separate `2D PCA` visualization projection.
- `POST /api/v1/analytics/biodiversity` — observed species richness, Shannon $H'$, Gini-Simpson $(1 - D)$, and spatio-temporal activity summaries over deduplicated species-level records (excluding unknowns, higher taxa, coarse labels, and repeated audio windows).

#### Persistent Observations, Decision Rules, Alerts & Dashboard (Phase 6B)
- **Persist Pipeline Outputs:** Pass `save_result=true` (with optional `sensor_zone` and `session_id`) to `/api/analyze/image`, `/api/analyze/video`, `/api/v1/wildlife/analyze`, `/api/v1/audio/analyze`, `/api/v1/birdnet/analyze`, or `/api/v1/fusion/analyze`.
- **Observations & Verification:** `GET/POST /api/v1/observations`, `GET /api/v1/observations/export?format=csv|json`, `GET/DELETE /api/v1/observations/{observation_id}`, `PATCH /api/v1/observations/{observation_id}/verify` (stores corrections and review history separately without altering original model predictions).
- **Rules & Alerts:** `GET /api/v1/rules`, `POST /api/v1/rules/evaluate`, `PATCH /api/v1/rules/{rule_id}`, `GET /api/v1/alerts`, `GET /api/v1/alerts/{alert_id}`, `PATCH /api/v1/alerts/{alert_id}/status`. Rules live in [configs/decision_rules.json](file:///C:/Users/Vaanathi/WildSense-AI/configs/decision_rules.json); speculative high-risk rules ship disabled by default.
- **Dashboard Summary:** `GET /api/v1/dashboard/summary` aggregates SQLite observations, alerts, and disk model readiness without triggering inference.

### 5. Frontend Dashboard (Phase 7)
- **Pages (`/`, `/analyze`, `/wildlife`, `/acoustic`, `/biodiversity`, `/anomalies`, `/observations`, `/alerts`, `/settings`):** Modular React + Vite + Tailwind CSS + Recharts + Lucide UI connected cleanly to all FastAPI endpoints via [frontend/src/services/apiClient.ts](file:///C:/Users/Vaanathi/WildSense-AI/frontend/src/services/apiClient.ts).
- **Hackathon Adaptability:** Toggle enabled routes, labels, default monitoring profiles, confidence thresholds, and feature flags from [frontend/src/config/appConfig.ts](file:///C:/Users/Vaanathi/WildSense-AI/frontend/src/config/appConfig.ts) without rewriting page logic.
- **Offline Assets:** Uses system typography, bundled Lucide SVG icons, client-side Web Audio waveform decoding, and local licensed sample media served via `/api/v1/media/samples/*` and `/api/v1/media/outputs/*` (zero external CDNs).

### 6. One-Click Startup, Offline Verification & Backup (Phase 8)
- **One-Click Local Startup:** Double-click or run `start_wildsense.bat` to verify all models/environments (`scripts/check_environment.ps1`), launch FastAPI serving both the API and built `frontend/dist` SPA on `http://127.0.0.1:8000`, and open the UI cleanly. Run `stop_wildsense.bat` to stop only tracked WildSense processes.
- **Offline Verification:** Run `.\.venv\Scripts\python.exe scripts\check_offline_readiness.py --verify-inference` for a complete PASS/FAIL report across all 5 models, environments, configs, SQLite, and offline CPU inference.
- **Project Backup:** Run `powershell -ExecutionPolicy Bypass -File scripts\backup_project.ps1` to snapshot source, `frontend/dist`, `frontend/package-lock.json`, models, configs, `pip freeze` locks, and a consistent SQLite online backup (secrets excluded).
- **Guides:** See [docs/DEMO_GUIDE.md](file:///C:/Users/Vaanathi/WildSense-AI/docs/DEMO_GUIDE.md), [docs/HACKATHON_ADAPTATION.md](file:///C:/Users/Vaanathi/WildSense-AI/docs/HACKATHON_ADAPTATION.md), and [docs/MODEL_INVENTORY.md](file:///C:/Users/Vaanathi/WildSense-AI/docs/MODEL_INVENTORY.md).
