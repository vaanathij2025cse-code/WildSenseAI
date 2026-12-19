# WildSense AI — Hackathon Adaptation Guide

WildSense AI separates reusable AI inference engines from problem-specific rules, label mappings, and frontend presentation so you can adapt cleanly within 30 minutes once tomorrow's prompt is revealed.

---

## 1. Repository Architecture Overview

- `backend/core/`: Centralized settings (`config.py`), SQLite non-destructive schema (`database.py`), domain exceptions (`exceptions.py`), logging.
- `backend/preprocessing/`: Vision image/video decoding & acoustic `16 kHz` + native `48 kHz` decoding (`audio.py`).
- `backend/engines/`: Replaceable inference adapters (`yolo_engine.py`, `tracker.py`, `speciesnet_adapter.py`, `yamnet_adapter.py`, `birdnet_adapter.py`, `fusion_engine.py`, `decision_engine.py`, `embedding_engine.py`, `similarity_engine.py`, `anomaly_engine.py`, `clustering_engine.py`).
- `backend/repositories/` & `backend/services/`: SQLite transactions (`observation_repository.py`, `alert_repository.py`), biodiversity metrics (`biodiversity_service.py`), orchestration (`analytics_service.py`, `fusion_service.py`, `observation_service.py`).
- `backend/api/routes/`: FastAPI endpoints + static output/sample media serving + built frontend SPA serving.
- `configs/`: Zero-code JSON rule and mapping files (`decision_rules.json`, `label_mapping.json`).
- `frontend/src/`: TypeScript UI (`config/appConfig.ts`, `services/apiClient.ts`, 9 modular pages).

---

## 2. Model Selection Guide

| Need | Engine / Route | Strengths & Limits |
| :--- | :--- | :--- |
| Fast COCO objects (humans, vehicles, dogs, generic birds) | YOLO11n (`/api/analyze/image`, `/video`) | Fast CPU (`~50–150 ms`), bounding boxes + video IoU tracks; **80 COCO classes only** (`species=null`) |
| General wildlife species outside COCO | MegaDetector v5a + SpeciesNet (`/api/v1/wildlife/analyze`) | Recovers tigers, leopards, gaur, deer, primates, tahr; returns species/family/class rank + optional geofence; slower CPU (`~2–6 s`) |
| Environmental acoustics & ML feature vectors | YAMNet (`/api/v1/audio/analyze`) | `521` AudioSet events (`0.96 s` windows) + `1024`-D embeddings for similarity/clustering/anomaly; coarse categories (`species=null`) |
| Avian species identification | BirdNET V2.4 (`/api/v1/birdnet/analyze`) | `6,421` bird species at `48 kHz` (`3.0 s` windows) + geo meta-model; weights are **CC BY-NC-SA 4.0** (non-commercial) |

---

## 3. Quick Configuration Files to Edit Tomorrow

1. **Frontend UI, Navigation & Feature Flags:** [`frontend/src/config/appConfig.ts`](../frontend/src/config/appConfig.ts)
   - Toggle `enabled: true|false` per page (`overview`, `analyze`, `wildlife`, `acoustic`, `biodiversity`, `anomalies`, `observations`, `alerts`, `settings`).
   - Change `appName`, `tagline`, `defaultAnalysisMode` (`fast` | `wildlife_discovery` | `deep_analysis`), `defaultSensorZone`, `defaultConfidenceThreshold`, and `features` flags.
   - Rebuild production bundle after frontend edits: `cd frontend && npm run build`.
2. **Decision Rules & Alerts:** [`configs/decision_rules.json`](../configs/decision_rules.json) (or point `DECISION_RULES_PATH` in `.env` to a new file).
   - Enable/disable rules (`"enabled": true`), change `"severity"`, `"cooldown_sec"`, `"sensor_zones"`, `"species"`, `"labels"`, `"min_anomaly_score"`, `"hours_utc"`, or nested `"AND"`/`"OR"` condition groups—then edit live via `PATCH /api/v1/rules/{rule_id}` or restart.
3. **Cross-Modal Label Mappings:** [`configs/label_mapping.json`](../configs/label_mapping.json) (or `FUSION_LABEL_MAPPING_PATH` in `.env`).
   - Add new canonical concepts mapping visual labels (`YOLO` / `SpeciesNet`) to `exact_acoustic_labels` (`YAMNet`) and `broad_parent_labels` without touching Python fusion code.
4. **Thresholds & Paths:** [`.env`](../.env.example) (`CV_CONFIDENCE_THRESHOLD`, `SPECIESNET_CONFIDENCE_THRESHOLD`, `AUDIO_CONFIDENCE_THRESHOLD`, `BIRDNET_CONFIDENCE_THRESHOLD`, `FUSION_TIME_WINDOW_SEC`, `ANALYTICS_MIN_ANOMALY_SAMPLES`, `ANALYTICS_CLUSTER_EPS`).

---

## 4. API Endpoint Reference (All Under `API_PREFIX=/api`)

- **Health & Media:** `GET /api/health`, `GET /api/v1/media/samples`, `GET /api/v1/media/samples/{path}`, `GET /api/v1/media/outputs/{path}`
- **Vision & Wildlife:** `POST /api/analyze/image`, `POST /api/analyze/video`, `GET /api/v1/wildlife/status`, `POST /api/v1/wildlife/analyze`
- **Audio & BirdNET:** `GET /api/v1/audio/status`, `POST /api/v1/audio/analyze`, `GET /api/v1/birdnet/status`, `POST /api/v1/birdnet/analyze`
- **Fusion:** `POST /api/v1/fusion/analyze`, `POST /api/v1/fusion/events`
- **ML & Biodiversity:** `GET /api/v1/analytics/status`, `GET|POST /api/v1/analytics/embeddings`, `POST /api/v1/analytics/similarity`, `POST /api/v1/analytics/anomaly/train`, `POST /api/v1/analytics/anomaly/detect`, `POST /api/v1/analytics/cluster`, `POST /api/v1/analytics/biodiversity`
- **Persistence, Rules, Alerts & Dashboard:** `GET|POST /api/v1/observations`, `GET /api/v1/observations/export`, `GET|DELETE /api/v1/observations/{id}`, `PATCH /api/v1/observations/{id}/verify`, `GET /api/v1/alerts`, `GET /api/v1/alerts/{id}`, `PATCH /api/v1/alerts/{id}/status`, `GET /api/v1/rules`, `POST /api/v1/rules/evaluate`, `PATCH /api/v1/rules/{id}`, `GET /api/v1/dashboard/summary`

---

## 5. Rapid Adaptation Strategies by Problem Statement

1. **Human-Wildlife Interaction (HWI) Monitoring:**
   - Enable `hwi_human_wildlife_cooccurrence` and `hwi_wildlife_vehicle_cooccurrence` in `configs/decision_rules.json`; customize `sensor_zones` (e.g., `corridor-north`, `village-buffer`) and `co_occurrence_window_sec`; set `defaultAnalysisMode: "deep_analysis"` in `appConfig.ts`.
2. **Wildlife Species Discovery:**
   - Keep `defaultAnalysisMode: "wildlife_discovery"`, add country/region defaults (`IND`) in `WildlifePage.tsx`, and enable `bio_first_species_in_zone` + `bio_uncertain_taxonomy_review` for rapid biologist triage in `/alerts`.
3. **Acoustic Biodiversity Monitoring:**
   - Route uploads to `/acoustic` (`combined` mode), highlight `/biodiversity` (`Richness`, `Shannon H'`, `Gini-Simpson 1-D`) and `POST /api/v1/birdnet/analyze` geo-filtered windows; hide unused video widgets cleanly via `appConfig.ts`.
4. **Forest Disturbance Monitoring:**
   - Enable `acoustic_chainsaw_sound` (`Chainsaw`, `Sawing`, `Power tools`, `Engine` + `Vehicle` in `label_mapping.json`) alongside `yolo11n` vehicle/person detections and `IsolationForest` anomaly scoring (`min_anomaly_score`). Always label alerts for **verification**, not proof of illegal activity.
5. **Endangered Species Monitoring:**
   - Edit `bio_species_of_interest.condition_group.conditions[0].species` in `configs/decision_rules.json` with target binomials (e.g., *Nilgiritragus hylocrius*, *Panthera tigris*, *Elephas maximus*) and enable email/export workflows on `/observations`.
6. **Wildlife Movement / Corridor Analysis:**
   - Use YOLO video tracking (`/api/analyze/video`) + multi-zone spatial timestamps across `/observations`, adding corridor origin/destination grouping in `BiodiversityService` or a custom `AnalyticsService` method.
7. **Unknown Acoustic Pattern Discovery:**
   - Extract `1024`-D YAMNet embeddings via `/v1/audio/analyze`, tune `ANALYTICS_CLUSTER_EPS` / `min_samples` in `/anomalies` (`DBSCAN + 2D PCA`), inspect cluster centroids, and attach human review notes rather than auto-naming clusters.

---

## 6. Adding a New Page or Metric

- **New Page:** Create `frontend/src/pages/CustomPage.tsx`, register a new key in `frontend/src/config/appConfig.ts` (`navigation`), and map it inside `PAGE_ELEMENTS` in `frontend/src/App.tsx` + `PAGE_ICONS` in `Layout.tsx`.
- **New Analytics Metric:** Add a Pydantic response field in `backend/schemas/analytics.py` and computation inside `backend/services/biodiversity_service.py` or a new engine under `backend/engines/`.
