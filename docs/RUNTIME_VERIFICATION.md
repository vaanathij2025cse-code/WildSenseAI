# Phase 2B runtime verification · 20 December 2026

Tested local Windows checkout on feature/beyond-the-canopy, starting at f72c78fc5cf10cbec570ed2f5b4c381c9f587037. The existing main Python environment, SQLite data and frontend dependencies were available. The original Vaanathi project path was absent. The three asset folders initially contained only placeholders. No organizer archive was present. No hosted inference, paid training or Adaption AI credits were used.

## Input evidence

- The first acquisition attempted 74 candidates. Five Wikimedia files returned HTTP 429. The incomplete batch did not publish a manifest. The [reviewed configuration](../configs/dataset_sources.json) retains the 60 successfully fetched media objects (32,654,553 bytes) and nine CC0 projected occurrence records. The manifest was rebuilt from verified cache entries with no additional media transfer. The initial rate-limit retries were subsequently removed. Replaying the final downloader retained the same revision and original bytes.
- [Validation JSON](../evaluation/results/dataset_validation.json) records 69 eligible rows, 10 species names, 0 invalid rows, 0 duplicate groups and 0 shared hashes or declared sessions. The [dataset card](DATASET_CARD.md) details 34 missing scientific names and absent canonical coordinates, habitat and timestamps. The 43/13/13 partitions are small and imbalanced. All six plains zebra groups are in test. No audio species holdout or independent site benchmark is claimed.
- Source-specific licenses and access limitations are in the [source register](DATASET_SOURCES.md). The original media were neither modified nor committed. Eight reference files were copied byte-for-byte with sidecars into the sample picker. The Asian koel OGG is validated by the dataset engine. The acoustic inference service still accepts WAV, FLAC and MP3, so the OGG was excluded from inference.
- [Model inventory](MODEL_INVENTORY.md) and [restoration commands](DATASET_ACQUISITION.md) cover official sources. All 12 model files verified. The first Zenodo file request failed and its official record API succeeded. The isolated Python 3.11 worker passed uv pip check across 99 installed packages after resolving the incompatible contourpy pin. No changes to the five model architectures or factory.

## Reference-only CPU inference

[Full probe output](../evaluation/results/pilot_inference.json) includes inputs, predictions, warnings and elapsed milliseconds. Timings are wall time around service calls under concurrent local workload, including lazy initialization. Separate readiness probes measure different portions of the pipeline. Scores describe individual predictions. No threshold was tuned or test accuracy calculated.

| Probe | Measured result |
|---|---|
| YOLO11n | Giraffe 0.9047 on first frame, 12,748.87 ms. On the other two frames it predicted horse and cow. |
| MegaDetector v5a and SpeciesNet 4.0.3a | Giraffe 0.9937, impala 0.9541 and African buffalo up to 0.9616. First call including worker startup 183,077.56 ms. Following calls 11,568.40 and 17,432.10 ms. One additional detection was only mammal. |
| BirdNET v2.4 | Pavo cristatus in five windows from a single WAV in 3,850.09 ms. Repeated windows do not measure abundance. |
| YAMNet | Nineteen reference WAVs yielded 1,024-dimensional embeddings. A rain recording returned Rain 0.951 in 1,814.93 ms. A wind recording returned Explosion 0.7152 and a frog recording returned Speech 0.8006. Treat noisy class labels with caution. |
| Similarity | Peafowl query's nearest other clip was 4-187769-A-14.wav (chirping birds), cosine 0.516247 in 67.12 ms. This score does not establish species identity. |
| DBSCAN | Default cosine radius 0.35 and minimum 2 produced three clusters and five outliers among 19 vectors in 192.54 ms. No novelty claim. |
| Fusion | Six input detections produced one visual-only and one acoustic-only observation in 7.07 ms. Independent sources lacked shared zone, coordinates, timestamps and session confirmation. The engine correctly avoided corroboration. A genuine synchronized pair remains unavailable. |

## Checks and reproducibility

Run from the root after [acquisition and model setup](DATASET_ACQUISITION.md).

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:YOLO_OFFLINE = 'true'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $py scripts/acquire_dataset.py --dry-run
& $py scripts/validate_dataset.py
& $py -m pytest tests/test_dataset_engine.py tests/test_acquire_dataset.py -q --tb=short
& $py -m pytest tests -q -rs --tb=short
Push-Location frontend
.\node_modules\.bin\tsc.cmd --noEmit
npm.cmd run build
Pop-Location
& $py scripts/restore_models.py
& $py scripts/check_offline_readiness.py
& $py scripts/check_offline_readiness.py --verify-inference --image pilot/S1_D04_R4_PICT0120.JPG --audio pilot/Pavo+cristatus.wav
& $py scripts/verify_pilot.py
```

- Validation exited 0. Focused dataset and downloader tests passed 18/18. Full suite passed 63, skipped 10 and failed 0. Five warnings concern corrupt-input decoder fallback and deprecated dependencies. TypeScript exited 0 and Vite transformed 2,884 modules. The 888.98 kB minified JavaScript bundle exceeded the 500 kB warning threshold.
- Readiness passed 32/32 presence and environment checks and 36/36 with CPU inference. The additional classifier-label check covers a previous omission. Offline flags and loopback HTTP(S) proxies were used during inference. This was not a physically disconnected network test.
- Headless Chrome with Playwright Core ran against a temporary local Uvicorn server on port 8729. Loaded /datasets, compared rendered source, modality, class, warning and split counts to the live summary and quality endpoints, checked first-row ID, provider and license against samples, paged forward, filtered findings and refreshed. No page errors. Import and split writes used the existing services. No hardcoded frontend statistics.
- Of the original 13 skips, three now execute (real YAMNet analytics, class-map validation and BirdNET model checks). Ten still require historic fixtures. Audio needs named frog, bird, rain and dog WAVs (two tests). BirdNET needs the original birdnet folder and Asian koel FLAC (two). Fusion needs bird_sample.jpg and bird_chirping.wav (one). Vision needs sample_bus.jpg (four). Wildlife needs the tiger and Nilgiri tahr pair (one). No new skip conditions or filename substitutions were introduced.

This is an operational pilot. The [requirements matrix](REQUIREMENTS_MATRIX.md) keeps scientific evaluation unmeasured. Organizer data, synchronized field evidence, additional independently recorded Indian taxa and verified source-session metadata remain priorities.
