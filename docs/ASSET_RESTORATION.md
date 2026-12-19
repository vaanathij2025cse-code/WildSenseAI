# Restore a local WildSense installation

Only placeholders ship in `models/`, `sample_inputs/` and `datasets/`. Work from the repository root with an authorized offline backup or a separately acquired, trusted copy of the exact release. Preserve filenames, attribution files and release metadata. Keep weights, private coordinates and third-party media outside Git. A clone is enough for the unit suite after installing dependencies.

## Verify before loading

Stage files outside the tracked tree. All 12 model SHA-256 values in the [inventory](MODEL_INVENTORY.md) were checked against official releases in Phase 2B. See [reproduction commands](DATASET_ACQUISITION.md) for the exact archives and verified Python 3.11 environment.

Use this PowerShell function for each file, supplying the expected size and digest from the trusted record. The example checks YOLO in a sibling staging directory. A mismatch stops verification. Check provenance and release version before replacing anything. Only load trusted PyTorch and joblib files.

```powershell
function Test-WildSenseAsset([string]$Path, [long]$Bytes, [string]$Sha256) {
    if ($Sha256 -notmatch '^[0-9a-fA-F]{64}$') { throw "Invalid reference digest for $Path" }
    $file = Get-Item -LiteralPath $Path -ErrorAction Stop
    if ($file.Length -ne $Bytes) { throw "Size mismatch for $Path" }
    $actual = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($actual -ne $Sha256) { throw "Digest mismatch for $Path" }
    $file.FullName
}
Test-WildSenseAsset '../staging/models/yolo11n.pt' 5613764 '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
```

Copy only verified files to the following destinations. The notices here summarize the repository inventory. Retain upstream notices and check the terms for the actual release before redistribution.

| Destination | Required contents and inventory reference |
|---|---|
| `models/yolo11n.pt` | Ultralytics YOLO11n release, §1.1, AGPL-3.0 notice |
| `models/speciesnet/` | All six §1.2 files for SpeciesNet v4.0.3a and MegaDetector v5a. Preserve the encoded detector filename and dated labels, taxonomy and geofence referenced by info.json. Apache-2.0 and MIT notices respectively |
| `models/yamnet/` | TFLite release 1 and matching 521-class CSV, §1.3, Apache-2.0 notice |
| `models/birdnet/` | Zenodo 15050749 v2.4 audio model, en_us.txt and seasonal meta model, §1.4. MIT code and noncommercial weights have different terms. Review the Zenodo notice discrepancy in the inventory |

Use the [main setup](../README.md) first. Install the worker separately as described in [acquisition](DATASET_ACQUISITION.md). The original frozen worker lock contains packages requiring Python 3.12. Do not install it into the main environment.

## Restore recordings, images and datasets

1. Restore `sample_inputs/wildlife/`, `sample_inputs/audio/` and `sample_inputs/birdnet/` using §2 of the inventory. Recover each local ATTRIBUTION.md with creator, original source ID, license and modifications. The inference check specifically reads `wildlife/bengal_tiger.jpg` and `birdnet/indian_peafowl.wav`.
2. Vision and fusion tests also reference `sample_inputs/sample_bus.jpg` and `sample_inputs/bird_sample.jpg`. These lack inventory entries. Recover their original rights and hashes before use. Leave unavailable fixtures absent. Renaming substitutes would invalidate expected detections.
3. Restore `datasets/` separately from the data owner. The backup script omits it. No canonical dataset manifest, split or sample checksums are tracked. Keep original relative paths and annotations. Compare each file with the provider manifest when available and record any unverifiable items. The baseline does not import a dataset automatically.
4. Record verified sources, versions, licenses and permissions beside a private checksum snapshot. This creates a reference for future drift only. Store the snapshot independently of the working copy.

```powershell
Get-ChildItem models,sample_inputs,datasets -Recurse -File -Exclude .gitkeep |
    ForEach-Object {
        [pscustomobject]@{
            Path = Resolve-Path -Relative -LiteralPath $_.FullName
            Bytes = $_.Length
            SHA256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
        }
    } | Export-Csv -NoTypeInformation -Path ../wildsense-assets.csv
git ls-files models sample_inputs datasets
```

Only the three placeholders should be tracked. With the frontend built and all assets verified, run the following from the root on the prepared Windows machine.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check_environment.ps1
.\.venv\Scripts\python.exe scripts/check_offline_readiness.py
.\.venv\Scripts\python.exe scripts/check_offline_readiness.py --verify-inference
.\.venv\Scripts\python.exe -m pytest tests -q -rs
```

The first two checks inspect presence and environment health. Neither authenticates weights. The Python checker now includes the separate SpeciesNet classifier labels. Use the [pilot probe arguments](DATASET_ACQUISITION.md) if the historical tiger and peafowl files are missing.
