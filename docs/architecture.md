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

## Phase 5B Avian Acoustic Species Recognition (BirdNET V2.4)

- **Native TFLite Integration (`backend/engines/birdnet_adapter.py`)**:  
  Loads official BirdNET V2.4 `audio-model.tflite` (`48 kHz`, `3.0 s` / `144,000`-sample windows, `6,522` classes), `en_us.txt`, and `meta-model.tflite` directly in `.venv` via `ai-edge-litert` (same CPU TFLite runtime as YAMNet, requiring zero `.venv` / `.venv_speciesnet` changes).
- **Sample-Rate Preservation & Taxonomy Separation**:  
  Decodes original audio directly for `48 kHz` BirdNET input (`decode_native_mono_audio`) rather than upsampling `16 kHz` YAMNet waveforms. Separates `Scientific name_Common Name` entries while masking the 11 non-species labels (`Dog`, `Engine`, `Environmental`, `Fireworks`, `Gun`, `Human non-vocal`, `Human vocal`, `Human whistle`, `Noise`, `Power tools`, `Siren`) as `species=None`.
- **Three Acoustic Classifier Modes & Combined Preservation**:  
  Supports `yamnet`, `birdnet`, and `combined` (plus `auto` and `signal_baseline`), keeping YAMNet's `1024`-D embeddings intact and exposing dedicated `GET /api/v1/birdnet/status` and `POST /api/v1/birdnet/analyze` endpoints with optional geographic/seasonal filtering (`latitude`, `longitude`, `recording_date`).
- **License Separation**:  
  `BirdNET-Analyzer` source code is MIT-licensed; pretrained BirdNET V2.4 model weights are **CC BY-NC-SA 4.0** (non-commercial).

## Phase 6A Advanced ML & Biodiversity Analytics

- **Embedding Store & Compatibility (`backend/engines/embedding_engine.py`)**:  
  Validates finite vectors, enforces dimension and model/version matching (`1024`-D `yamnet-tflite`), applies L2 normalization, and stores recording/segment embeddings in SQLite (`acoustic_embeddings` table).
- **Similarity, Anomaly & Clustering (`backend/engines/similarity_engine.py`, `anomaly_engine.py`, `clustering_engine.py`)**:  
  Provides cosine similarity retrieval over historical embeddings, persisted `scikit-learn` `IsolationForest` baselines (with strict `ANALYTICS_MIN_ANOMALY_SAMPLES` enforcement and `demonstration_only` flagging), and high-D cosine `DBSCAN` clustering paired with a strictly separate `2D PCA` visualization projection.
- **Ecological Biodiversity Analytics (`backend/services/biodiversity_service.py`)**:  
  Computes observed species richness, Shannon $H'$, and Gini-Simpson $(1 - D)$ exclusively over deduplicated binomial species records (excluding unknowns, higher taxa, coarse labels, and repeated acoustic windows), exposed via `/api/v1/analytics/*`.

## Phase 6B Persistence, Declarative Decision Engine & Human Verification

- **Transactional SQLite Schema (`backend/core/database.py`, `backend/repositories/`)**:  
  Stores `sensor_zones`, `analysis_sessions`, `media_assets` (disk paths/checksums, never BLOBs), `detection_events`, `observations`, `species_candidates`, append-only `verification_records`, `analytics_runs`, `alerts`, and `acoustic_embeddings` with foreign keys and query indexes. Raw model taxonomy columns (`model_species`, `model_common_name`, `model_taxon_rank`) are immutable once saved; human reviews write separate `corrected_*` columns and audit history rows.
- **Deduplication Without Cross-Session Merging**:  
  Duplicate observations in the same session or re-submitted identical requests deduplicate via `dedup_key`, while distinct capture sessions containing identical media files remain separate. Subsequent fusion of stored detections supersedes unverified standalone observation rows cleanly so dashboard counts never double-count.
- **Declarative Safe Decision Engine (`backend/engines/decision_engine.py`, `configs/decision_rules.json`)**:  
  Evaluates validated JSON rules with nested `AND`/`OR` groups (no `eval`/`exec`) across HWI, biodiversity, acoustic disturbance/anomaly, and multimodal profiles, feeding `AlertService` cooldown suppression and status lifecycle (`open` → `acknowledged` → `resolved`/`dismissed`).
