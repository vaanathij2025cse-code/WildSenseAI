# Phase 2B · Reproduce the public pilot

Run in PowerShell from the repository root after [main environment setup](../README.md). The active checkout is a local Windows worktree at `E:\WildlifeAI\WildSenseAI`. The original `C:\Users\Vaanathi\WildSense-AI` was unavailable. No organizer archive was found in the repository or the available attachment. The current public pilot is separate from any future organizer evaluation.

## Import the reviewed selection

Review [sources and licenses](DATASET_SOURCES.md) before downloading. The [source list](../configs/dataset_sources.json) pins 60 media URLs and SHA-256 values, nine public occurrence projections and two seeds. Seed 42 orders the frozen selection for acquisition. Seed 2671 allocates splits. Replaying this list does not depend on live search ordering.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/acquire_dataset.py --dry-run
& $py scripts/acquire_dataset.py --download --import-data --stage-demo
& $py scripts/validate_dataset.py
```

- Default and dry run read configuration without network or catalogue writes. Use `--download` alone to build the ignored manifest. The HTTP transfer budget defaults to 48 MiB, with 8 MiB maximum per media file. A larger budget requires prior approval and `--approve-large --max-mib N` up to 512 MiB. Three workers fetch individual files from the reviewed hosts. Network errors and selected server failures receive up to two retries with exponential backoff. Authentication errors and rate limits stop that item. Do not evade restrictions.
- Local files are keyed by the URL digest. Media bytes must match the pinned content digest, including on cache hits. Repeated content is skipped. Inspect `datasets/pilot/acquisition.jsonl` for UTC times, source URLs, licenses, outcome and digests. On acquisition failure, verified files stay cached and no partial manifest is published. Investigate mismatches before retrying. An interrupted transfer may leave a temporary file which is never treated as verified.
- Use `--limit N` or `--seed N` for a smaller exploratory selection in a separate DATASETS_DIR. A subset may not support the registered holdout. Do not import it over the benchmark. The script refuses to overwrite a changed manifest. Archive the old files and database first. Replacing a different active catalogue additionally needs `--replace-revision N` matching GET status. Import and split preparation are separate service transactions.
- `--stage-demo` copies unchanged reference WAVs and one giraffe frame with JSON provenance sidecars into the ignored sample_inputs tree. No augmented observations are created. Retain the manifest, sidecars and source notices. The original historical sample pack is separate.

## Restore verified model assets

If the original workstation becomes available, copy verified models from its models directory with the same paths using the [checksum guide](ASSET_RESTORATION.md). Keep any historic datasets, virtual environments and sample attribution files separate. Do not overwrite the active pilot. Recreate environments on the target machine.

The following public downloads require approval before execution. This run was authorized. Use existing staged archives when available. The [inventory](MODEL_INVENTORY.md) lists the extracted byte counts, SHA-256 digests and notices. Source sizes below describe the downloaded files.

| Staged name | Release | Bytes | Notice |
|---|---|---:|---|
| yolo | [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | 5,613,764 | AGPL-3.0 |
| yam and map | [Google YAMNet](https://www.kaggle.com/models/google/yamnet/tfLite/tflite) and [TensorFlow class map](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) | 14,220,537 and 14,096 | Apache-2.0 |
| birdzip | [Kahl, Connor and Klinck, BirdNET v2.4](https://zenodo.org/records/15050749) | 76,822,925 | Noncommercial, see notice discrepancy in inventory |
| sn | [Google SpeciesNet crop classifier](https://github.com/google/cameratrapai) | 209,008,825 | Apache-2.0 |
| md | [MegaDetector v5a](https://github.com/agentmorris/MegaDetector/releases/tag/v5.0) | 280,767,041 | MIT per inventory |

```powershell
$stage = 'data/phase2b'
New-Item -ItemType Directory -Force -Path $stage | Out-Null
$releases = @{
  yolo = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
  yam = 'https://www.kaggle.com/api/v1/models/google/yamnet/tfLite/tflite/1/download'
  map = 'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv'
  birdzip = 'https://zenodo.org/api/records/15050749/files/BirdNET_v2.4_tflite.zip/content'
  sn = 'https://www.kaggle.com/api/v1/models/google/speciesnet/pyTorch/v4.0.3a/1/download'
  md = 'https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.1.pt'
}
foreach ($key in $releases.Keys) {
  $file = Join-Path $stage $key
  if (!(Test-Path -LiteralPath $file)) {
    curl.exe --fail --location --retry 2 --max-filesize 281000000 --output "$file.part" $releases[$key]
    if ($LASTEXITCODE) { throw "Download failed for $key" }
    Move-Item -LiteralPath "$file.part" -Destination $file
  }
}
& $py scripts/restore_models.py
if ($LASTEXITCODE) { throw 'Asset verification failed' }
```

The restore script operates offline. It checks archive digests, extracts only recognized files, checks installed bytes and refuses mismatching existing files. The original BirdNET record's published MD5 was verified before calculating the missing SHA-256. Do not execute unverified weights.

## Isolated worker and inference

The supplied requirements-speciesnet-lock.txt pins contourpy 1.4.0, which requires Python 3.12 or newer. This run used Python 3.11 with the same model package versions and resolved compatible transitive dependencies. Use a new worker environment only when absent.

```powershell
if (!(Test-Path .venv_speciesnet/Scripts/python.exe)) { uv venv --python 3.11 .venv_speciesnet }
uv pip install --python .venv_speciesnet/Scripts/python.exe speciesnet==5.0.6 torch==2.16.0 torchvision==0.29.2 setuptools==81.0.0
uv pip check --offline --python .venv_speciesnet/Scripts/python.exe
$env:YOLO_OFFLINE = 'true'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $py scripts/check_offline_readiness.py --verify-inference --image pilot/S1_D04_R4_PICT0120.JPG --audio pilot/Pavo+cristatus.wav
& $py scripts/verify_pilot.py
```

The last command records machine-dependent timings in evaluation/results/pilot_inference.json. It selects reference records only. Review any changes before committing. See [runtime verification](RUNTIME_VERIFICATION.md) for measured outcomes.
