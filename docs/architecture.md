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
