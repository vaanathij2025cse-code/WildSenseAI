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

#### Acoustic Modes, Limitations & Integrating a Wildlife Species Classifier
- **YAMNet (`auto` / `yamnet`):** Runs local Google YAMNet (`models/yamnet/yamnet.tflite`, 521 AudioSet classes, Apache-2.0) on CPU via `ai-edge-litert`. Predictions are timestamped (`0.96 s` window / `0.48 s` hop) with pooled `1024`-D embeddings and measured inference latency. AudioSet labels are general acoustic/environmental categories (`species` remains `null`).
- **Signal Baseline (`signal_baseline`):** Pass `analysis_mode=signal_baseline` (API) or `--mode signal_baseline` (CLI) to extract DSP features without running any classifier (`predictions: []`).
- **Offline Safeguard:** Missing local YAMNet weights or `AUDIO_MODEL_PATH` targets fail explicitly with HTTP `503` (`ModelNotFoundError`) and never trigger network downloads at inference time.
- **Integrating BirdNET or a Custom Species Model:** Subclass `AcousticClassifierAdapter` in `backend/engines/acoustic_engine.py` (with `supports_species=True`), place local weights inside `models/`, and wire it into `get_acoustic_engine()`.
