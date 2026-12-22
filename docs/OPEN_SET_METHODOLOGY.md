# BioNovel Open-Set Recognition Methodology (Phase 3)

## 1. Overview and Scientific Posture

The **BioNovel Discovery Engine** classifies each wildlife/environmental observation into one of four conservative categories:

1. `known_species` — Species-level biological evidence supported above threshold without conflicts, matching the documented reference database (or explicitly marked when no reference index has been built).
2. `potentially_unfamiliar_biology` — Credible biological evidence paired with documented novelty relative to the project's reference database (`reference_taxonomic_holdout` or `acoustic_embedding_distance`).
3. `environmental_noise` — Non-biological environmental sounds, mechanical artefacts, or blank/non-biological visual frames supported by positive environmental/artefact evidence and no competing biological signal.
4. `ambiguous` — Conservative abstention whenever evidence is weak, models/modalities conflict, taxonomic resolution stops above species (e.g. genus/family/order/class), signal quality is inadequate, required reference coverage is missing/incompatible, or biological origin and novelty cannot both be established.

**Key Scientific Guardrails**:
- Reference novelty is **not** global new-species discovery (`is_globally_unknown_claimed` is always `false`). A species withheld from the project's reference index (e.g., *Equus quagga*) may still be recognized by globally pretrained models (SpeciesNet).
- Model confidence, acoustic cosine similarity, reference novelty score, and Isolation Forest anomaly score are kept strictly separate and are never averaged into a fake calibrated probability.
- Low classifier confidence alone never triggers `potentially_unfamiliar_biology`, and never suppresses a weak biological call into `environmental_noise`.
- Isolation Forest anomaly detection alone is insufficient without credible biological evidence and compatible reference comparison.

---

## 2. Reference Set Definition & Model Compatibility

- **Split Isolation**: `ReferenceIndexManager` (`backend/engines/open_set_engine.py`) builds `bionovel_reference_index` and `bionovel_reference_meta` in `data/wildsense.db` strictly from `split == "reference"` rows. Rows in `calibration`, `test`, or `evaluation_group == "held_out"` (including *Equus quagga*) are explicitly excluded.
- **Deduplication & Determinism**: Rows are sorted deterministically by `(modality, sample_id, row_number)`, deduplicated by `sample_id` and `sha256`, and assigned a deterministic SHA-256 `build_fingerprint`.
- **Acoustic Embeddings**: Reuses 1024-dimensional L2-normalized `yamnet-tflite` (`1.0`) recording embeddings stored in `acoustic_embeddings` (`EmbeddingEngine`). Incompatible model names, versions, or dimensions are rejected (`incompatible_embedding_model`).
- **Pilot Reference Counts (Revision 3)**:
  - Total reference entries: `43` (`26` non-reference calibration/test records excluded; `0` duplicates; `0` invalid).
  - `19` acoustic WAV entries with 1024-D YAMNet embeddings (`Asian_Koel.ogg` skipped for inference because `audio_service` restricts inference decoding to `.wav`/`.mp3`/`.flac`, while its taxonomic record is preserved).
  - `14` visual reference entries (*Giraffa camelopardalis*, *Aepyceros melampus*, *Syncerus caffer*, plus 2 ambiguous).
  - `9` tabular GBIF occurrence reference entries.
  - `9` known reference species (excluding held-out *Equus quagga*).
- **Visual Embedding Limitation**: YOLO11n, MegaDetector v5a, and SpeciesNet v4.0.3a do not provide a validated visual embedding extractor. Visual embedding similarity is explicitly reported as `unavailable_no_extractor` and is scheduled for the upcoming self-supervised visual learning phase. Visual novelty in Phase 3 relies on documented taxonomic exclusion from the reference index (`reference_taxonomic_holdout`).

---

## 3. Mathematical Decision Method

Let:
- $S_{\text{sp}}$ be the set of distinct species-level (`species` or `subspecies`) candidates from SpeciesNet and BirdNET with confidence $c_s \in [0, 1]$.
- $c_{\text{bio}} = \max(\text{biological evidence confidences})$ across MegaDetector animal detections, YOLO animal classes, BirdNET species, and biological AudioSet classes.
- $c_{\text{env}} = \max(\text{environmental/artefact confidences})$ across natural weather/water/wind classes, anthropogenic noise classes, and visual `blank`/`vehicle` detections.
- For an L2-normalized query YAMNet vector $\mathbf{q} \in \mathbb{R}^{1024}$ and compatible L2-normalized reference matrix $R \in \mathbb{R}^{N \times 1024}$:
  $$\text{sim}_{\max}(\mathbf{q}, R) = \max_{i=1..N} (\mathbf{q}^\top \mathbf{r}_i), \qquad \text{novelty}_{\text{ref}}(\mathbf{q}, R) = \operatorname{clip}\bigl(1 - \text{sim}_{\max}(\mathbf{q}, R), 0, 1\bigr)$$

### Decision Rules (in Evaluation Order)
1. **Signal Quality Gate**: If all present modalities fail minimum quality checks (e.g., silent audio with $\text{RMS} < \tau_{\text{rms}}$ or duration $< 0.25\,\text{s}$, or invalid/undersized image) $\rightarrow$ `ambiguous`.
2. **Conflict / Incompatibility Gate**: If multimodal fusion reports `conflicting`, or two distinct species candidates satisfy $(c_1 \ge \tau_{\text{sp}} \land c_2 \ge \tau_{\text{sp}})$ or $(c_1 \ge \tau_{\text{sp}} \land (c_1 - c_2) < \Delta_{\text{margin}})$ $\rightarrow$ `ambiguous`.
3. **Species-Level Candidate ($c_1 \ge \tau_{\text{sp}}$)**:
   - If reference index is ready and $s_1 \in \mathcal{K}_{\text{ref}}$ $\rightarrow$ `known_species` (rank `species`).
   - If reference index is ready and $s_1 \notin \mathcal{K}_{\text{ref}}$ $\rightarrow$ `potentially_unfamiliar_biology` (`novelty_basis = "reference_taxonomic_holdout"`).
   - If reference index is missing/empty: `known_species` with explicit unverified-reference warning if `require_reference_for_known=false`, else `ambiguous`.
4. **Credible Non-Species Biological Evidence ($c_{\text{bio}} \ge \tau_{\text{bio}}$ without confirmed species)**:
   - If reference index is missing/empty $\rightarrow$ `ambiguous`.
   - If audio-only with compatible YAMNet similarity $\text{sim}_{\max} < \tau_{\text{nov}}$ and not overridden by dominant environmental noise $\rightarrow$ `potentially_unfamiliar_biology` (`novelty_basis = "acoustic_embedding_distance"`).
   - If audio-only with $\text{sim}_{\max} \ge \tau_{\text{nov}}$ (close to reference space without species ID) $\rightarrow$ `ambiguous`.
   - If visual or family/genus-level detection (e.g., `Bovidae` family) $\rightarrow$ `ambiguous` (higher rank never promoted; visual embedding similarity unavailable).
5. **Environmental Noise**: If $c_{\text{env}} \ge \tau_{\text{env}}$ and no competing biological trace ($c_{\text{bio}} < 0.20$) $\rightarrow$ `environmental_noise`; if weak biological trace ($0.20 \le c_{\text{bio}} < \tau_{\text{bio}}$) co-occurs $\rightarrow$ `ambiguous`.
6. **Fallback**: Otherwise $\rightarrow$ `ambiguous`.

---

## 4. Threshold Policy & Calibration Data

- **Policy Version**: `provisional-uncalibrated-v1` (`calibration_status = "uncalibrated"`, `scientific_performance_established = false`).
- **Configurable Defaults** (`backend/core/config.py`):
  - `DISCOVERY_KNOWN_SPECIES_CONFIDENCE = 0.50`
  - `DISCOVERY_KNOWN_SPECIES_MARGIN = 0.10`
  - `DISCOVERY_BIOLOGICAL_EVIDENCE_CONFIDENCE = 0.35`
  - `DISCOVERY_ENVIRONMENTAL_NOISE_CONFIDENCE = 0.40` (adjusted from `0.50` to `0.40` using `calibration` clip `5-179496-B-16.wav` where YAMNet scored `0.4144` with zero biological detections; `test` labels were never inspected for tuning)
  - `DISCOVERY_NOVELTY_SIMILARITY_THRESHOLD = 0.60`
  - `DISCOVERY_ANOMALY_SCORE_THRESHOLD = 0.60`
  - `AUDIO_SILENCE_RMS_THRESHOLD = 0.0001`
  - `DISCOVERY_MIN_IMAGE_DIM = 32`
- **Calibration Limitations**: The calibration split contains only 13 records (9 audio, 4 images, 0 held-out species), which is insufficient for statistical calibration or Platt/isotonic probability fitting.

---

## 5. Evaluation Summary & Denominators

Evaluation output is stored in `evaluation/results/open_set_evaluation.json` (executed against frozen `test` split, `N = 13` records):

- **Visual Reference-Level Unfamiliarity (Held-Out *Equus quagga*)**: `6 / 6` (`1.0`, 95% Wilson CI `[0.6097, 1.0]`). Measures reference-set exclusion only; SpeciesNet recognizes *Equus quagga* globally.
- **Known-Species Recognition (`test` split `known` images)**: `0 / 3` (`0.0`, CI `[0.0, 0.5615]`). All 3 test images abstained conservatively as `ambiguous` (`S1_E02_R4_PICT0053.JPG` yielded no detections above threshold, `S1_D06_R2_PICT0311.JPG` stopped at `Bovidae` family rank, and `S1_E05_R4_PICT0593.JPG` had competing species candidates).
- **Environmental Noise Rejection (`test` split `noise` audio)**: `1 / 2` (`0.5`, CI `[0.0945, 0.9055]`). `1-61252-A-11.wav` was rejected as `environmental_noise`; `5-217186-C-16.wav` (wind) triggered a BirdNET `Canis lupus` prediction and was conservatively abstained as `ambiguous`.
- **False-Known Acceptance Rate**: `0 / 9` (`0.0`, CI `[0.0, 0.2992]`) across all non-known test records.
- **Acoustic Unknown-Species Evaluation**: `not_evaluated` (`denominator = 0`). No defensible held-out acoustic species group exists in the current pilot dataset.
- **Unlabelled ESC-50 Biological Test Clip**: `5-187201-A-4.wav` (`1` record) is reported separately from 4-class ground truth so no synthetic acoustic holdout is invented.

---

## 6. Reproduction Instructions

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:YOLO_OFFLINE = 'true'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

# 1. Start API (or call service directly)
# 2. Build reference index strictly from reference split
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/discovery/reference/build' -Method Post -ContentType application/json -Body '{}'

# 3. Inspect status and thresholds
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/discovery/status'

# 4. Run frozen test evaluation and write evaluation/results/open_set_evaluation.json
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/discovery/evaluate' -Method Post -ContentType application/json -Body '{"split":"test","save_report":true,"run_robustness_checks":true}'

# 5. Run BioNovel unit and API tests
& $py -m pytest tests/test_open_set.py tests/test_discovery_api.py -v --tb=short
```
