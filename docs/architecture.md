# WildSense AI — Architecture Overview

WildSense AI is structured as a modular multimodal wildlife intelligence platform designed to adapt rapidly during a 24-hour hackathon without rewriting core plumbing.

## Core Design Principles

1. **Modality-Agnostic Event Contract (`backend/schemas/detection.py`)**  
   Every inference engine (vision, bioacoustics, thermal, sensor fusion, text) normalizes its output into a shared `DetectionEvent` Pydantic model containing modality, label, optional species, confidence, UTC timestamp, source, optional location, optional count, bounding boxes, model name, and extensible metadata.

2. **Strict Separation of Concerns**
   - `backend/preprocessing/`: Input decoding, frame extraction, audio resampling, and normalization.
   - `backend/engines/`: Model loading and inference adapters that emit `DetectionEvent` records.
   - `backend/decision/`: Cross-modal fusion, thresholding, deduplication, and alert rules.
   - `backend/services/`: End-to-end orchestration and SQLite persistence.
   - `backend/api/routes/`: Thin FastAPI HTTP endpoints delegating to services.
   - `backend/core/`: Centralized configuration (`config.py`), logging (`logging_config.py`), and SQLite utilities (`database.py`).

3. **Relative Paths & Environment-Driven Config**  
   All workspace paths (`models/`, `datasets/`, `sample_inputs/`, `data/wildsense.db`) resolve relative to the repository root unless overridden via environment variables.

## Phase 2 & Phase 3 Modality Separation

- **Computer Vision (`backend/engines/yolo_engine.py`, `backend/engines/species_adapter.py`)**:  
  Pretrained YOLO11n (`models/yolo11n.pt`) emits coarse COCO classes with `species=None`; fine-grained species classification is isolated behind `SpeciesClassifierAdapter`.
- **Acoustic Intelligence (`backend/preprocessing/audio.py`, `backend/engines/acoustic_engine.py`, `backend/engines/yamnet_adapter.py`)**:  
  Audio preprocessing decodes WAV/MP3/FLAC, converts to mono, resamples to 16 kHz, computes silence and absolute RMS energy on the unnormalized waveform (`raw_samples`), and extracts segment-level MFCC, Mel spectrogram, RMS, ZCR, and spectral centroid features.
  - **YAMNet Classifier Mode (`yamnet-tflite`)**: Uses official Google `models/yamnet/yamnet.tflite` + `yamnet_class_map.csv` via `ai-edge-litert` on CPU (0.96 s window / 0.48 s hop), emitting timestamped AudioSet detections, recording summaries, inference latency, and 1024-D embeddings.
  - **Signal Baseline Mode (`signal_baseline`)**: Preserved as a standalone feature-extraction mode with `predictions=[]`.
  - **Species Separation**: AudioSet/YAMNet labels represent general acoustic events (`species=None`, `species_identification_supported=False`). Fine-grained species ID requires plugging in a dedicated wildlife classifier (e.g., BirdNET) implementing `AcousticClassifierProtocol`.

## Phase 4 Multimodal Evidence Fusion

- **Fusion Engine (`backend/engines/fusion_engine.py`, `configs/label_mapping.json`)**:  
  Aligns visual detections and acoustic evidence across configurable time windows (`FUSION_TIME_WINDOW_SEC`), sensor zones, and Haversine distances (`FUSION_MAX_DISTANCE_METERS`).
  - **AudioSet Hierarchy Grouping**: Collapses overlapping hierarchical AudioSet classes (`Animal`, `Wild animals`, `Bird`, `Chirp, tweet`) and overlapping `0.96 s`/`0.48 s` windows into one canonical acoustic observation while preserving raw events in `supporting_evidence`.
  - **Context Honesty**: Enforces timezone-aware `capture_timestamp` / `recording_start_timestamp`, never confuses upload time with capture time, and never assumes independent uploads are simultaneous without matching metadata or `user_confirmed_shared_session=true`.
  - **Embedding Preservation**: Retains `1024`-D YAMNet embeddings separately in `audio_embedding_preserved` without averaging them with visual features.

## Phase 5A Wildlife Species Recognition (Google SpeciesNet)

- **Isolated Runtime (`backend/engines/speciesnet_worker.py`, `.venv_speciesnet`)**:  
  `speciesnet 5.0.6` pins `setuptools<82` and `yolov5<7.0.12` (which pulls `opencv-python-headless`). To prevent downgrading or colliding with `.venv`, SpeciesNet runs inside an isolated `.venv_speciesnet` Python 3.13 environment as a persistent offline JSON-lines worker (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) loading `models/speciesnet/` once.
- **Taxonomic Honesty (`backend/engines/speciesnet_adapter.py`)**:  
  Parses the 7-part SpeciesNet label format (`<uuid>;<class>;<order>;<family>;<genus>;<species>;<common_name>`). Only species-rank classifications populate `DetectionEvent.species`; family/class rollups (e.g., `Bovidae`, `Felidae`, `Elephantidae`) and `blank`/`no cv result` stay marked as non-species or uncertain (`species=None`).
- **Standalone Wildlife Endpoint (`POST /api/v1/wildlife/analyze`, `GET /api/v1/wildlife/status`)**:  
  Uses SpeciesNet's bundled MegaDetector v5a + EfficientNet V2 M classifier directly on full images, recovering wildlife missed or misclassified by YOLO11n COCO while emitting standardized `DetectionEvent` objects for Phase 4 fusion.
