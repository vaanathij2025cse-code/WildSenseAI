# Adaption AI Integration — WildSense AI (Phase 4)

## 1. Purpose and Scope

WildSense AI uses **Adaption Labs** (`https://docs.adaptionlabs.ai/`) strictly for **scientific reasoning dataset optimization and grounding support** powering the **Scientific Investigation Copilot** (`/research` and `/api/v1/research/*`).

- Adaption does **not** replace YOLO11n, MegaDetector v5a, SpeciesNet v4.0.3a, YAMNet, or BirdNET V2.4.
- Adaption does **not** override the deterministic **BioNovel Open-Set Engine** (`known_species`, `potentially_unfamiliar_biology`, `environmental_noise`, `ambiguous`).
- No claim is made that Adaption retrained any vision or bioacoustic model.

---

## 2. Official Adaption Workflow Verified from `docs.adaptionlabs.ai`

1. **Authentication**: Bearer token via environment variable `ADAPTION_API_KEY` against base URL `https://api.prod.adaptionlabs.ai` (`ADAPTION_API_BASE_URL`). Never committed to source control.
2. **Dataset Upload**:
   - `POST /api/v1/datasets/upload/initiate` (`name`, `file_format="jsonl"`) → presigned `upload_url` + `dataset_id`
   - `PUT <upload_url>` with UTF-8 JSONL bytes
   - `POST /api/v1/datasets/upload/complete`
3. **Column Mapping (`ADAPTION_COLUMN_MAPPING`)**:
   ```json
   {
     "prompt": "prompt",
     "completion": "completion",
     "context": ["context"]
   }
   ```
4. **Pre-Flight Cost Estimation (Credit Safety)**:
   - `POST /api/v1/datasets/{dataset_id}/adapt` with `"estimate": true` returns `estimated_credits_consumed` and `estimated_minutes` without charging credits.
5. **Approval-Gated Execution**:
   - `AdaptionClient.run_adaptation(..., approved=True)` and `scripts/run_adaption_pipeline.py --mode execute --approve` enforce explicit authorization before calling `POST /api/v1/datasets/{dataset_id}/adapt` with `"estimate": false`.
6. **Artifact Export & Validation**:
   - `GET /api/v1/datasets/{dataset_id}/download?fileFormat=jsonl`
   - Validated locally via `validate_exported_adaption_jsonl(...)` before ingestion into `datasets/adaption_reasoning/adapted_validated.jsonl`.

### Why Fine-Tuning (AutoScientist) Is Not Launched in Phase 4
Official `docs.adaptionlabs.ai` specifications require a minimum of **1,000 effective rows** for SFT (`12,000` for DPO; `10,000` for Gemma ≥26B / Qwen ≥35B / NVIDIA) and `create_autoscientist_run` has no inline `estimate=True` dry-run mode. Therefore, Phase 4 targets **Adaptive Data optimization** over the pilot reasoning dataset and pairs it with retrieval-based grounding.

---

## 3. Credit Usage & Current Authorization State

- **Available Referral Credits**: `1,250` credits per participant registration (cannot be queried when `ADAPTION_API_KEY` is unconfigured).
- **Actual Credits Spent in Phase 4**: `0` (zero).
- **Current Integration State**: `dataset_prepared` (awaiting `ADAPTION_API_KEY` and explicit user approval to upload/estimate/run on Adaption).

### Manual Dashboard Workflow (If Running Without CLI Credentials)
1. Sign in at `https://adaptionlabs.ai/` and navigate to **Adaptive Data → New Dataset**.
2. Upload `datasets/adaption_reasoning/reasoning_adaption_upload.jsonl` (development records only; frozen Phase 3 `test` split is strictly excluded).
3. Map columns: `prompt = prompt`, `completion = completion`, `context = [context]`.
4. Run an **estimate** first and confirm credit cost before executing optimization.
5. Export the optimized artifact as `.jsonl` and import + validate locally:
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_adaption_pipeline.py --mode import-artifact --artifact-file path\to\exported.jsonl --dataset-id <id> --run-id <run>
   ```

---

## 4. Artifact Provenance & Rejection Rules

Every imported Adaption artifact is checked by `validate_exported_adaption_jsonl`:
- Rejects malformed JSON, missing `prompt`/`context`/`completion`/`provenance`, and duplicate records.
- Rejects records with `decision_category` mismatches relative to `context`.
- Rejects claims of global new-species discovery (`"proves a new species"`).
- Rejects unsupported species mentions not present in `context` or `known_species` claims when `supported_taxonomic_rank` is not `species`/`subspecies`.
- Rejects biological decisions when `biological_evidence.has_biological_evidence == false`.
- Records `dataset_id`, `run_id`, `operation`, input/output/accepted/rejected/synthetic counts, `credits_consumed`, and SHA-256 hash in `datasets/adaption_reasoning/adaption_state.json`.
