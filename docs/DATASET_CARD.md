# EchoSpoor local dataset card

## Purpose and current inventory

The [Phase 2B pilot](DATASET_ACQUISITION.md) imported 69 eligible records from four public sources. It contains 32 recordings, 28 photographs and nine ecological rows, with 69 distinct hashes. Ten scientific species names occur across all modalities. Thirty ESC-50 clips and four mixed-label camera sequences have no scientific name. They are not automatically unknown species. A clean Git checkout still has no media or database. See the [source register](DATASET_SOURCES.md) and [validation output](../evaluation/results/dataset_validation.json).

| Partition | Audio | Images | Tabular | Total | Noise | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 20 | 14 | 9 | 43 | 10 | 2 |
| Calibration | 9 | 4 | 0 | 13 | 3 | 1 |
| Test | 3 | 10 | 0 | 13 | 2 | 1 |

The last two columns are subsets. All six plains zebra (*Equus quagga*) sequences were explicitly held out because zebra has the same coverage as the three other single-label camera classes. This avoids the default preference for rare classes. Seed 42 initially yielded just one calibration image. Before inference, a metadata-only search selected split seed 2671 for coverage of the three known camera classes, both biological and noise audio, and ambiguous records in every partition, with at least two noise clips per partition and the peafowl WAV in reference. No scores or thresholds were involved. No augmentation was applied.

Validation found zero shared hashes, zero shared declared recording groups and no held-out species outside test. Different sequences may share a station. Different files may share an undocumented source session. Independence beyond recorded group identifiers and hashes is unverified. No geographically independent test, held-out audio taxon or ecological test set exists here. All 69 rows lack canonical habitat, exact coordinate pairs and timezone-qualified capture times. Available locality and local date fields remain in raw metadata. This limits ecological and spatiotemporal conclusions.

## Import and review

Use one UTF-8 CSV with headers or JSONL with one flat object per line. Combine sources into one manifest before importing. Paths are relative to `DATASETS_DIR` (default `datasets/`), even when the manifest is in a subdirectory. Use forward slashes. No remote retrieval, recursive scan or implicit sample discovery. The path must resolve inside that root. Absolute, parent, drive, device and alternate-stream paths are rejected. Use a trusted local directory whose contents cannot be changed by untrusted users during validation.

A CSV header for preparing a manifest follows. Add one record per sample. Extra scalar measurement columns, units and original annotation IDs are preserved in the raw row.

```csv
modality,relative_path,source_dataset,source_record_id,source_url,license,common_name,scientific_name,taxon_rank,capture_timestamp,latitude,longitude,habitat,biological_label,recording_group
```

1. Verify permissions and source identifiers. Keep originals outside the working catalogue. Run a dry check from the project root, replacing the path with an actual manifest.
2. Start the existing API as described in the [README](../README.md). Use Dataset Intelligence at `/datasets` or the PowerShell sequence below. Review excluded rows, warnings and duplicate counts before splitting.
3. Export or archive the source manifest, validation output, seed, actual holdout list, per-row assignments and Git revision with the study. Keep the test partition sealed for final evaluation.

```powershell
.\.venv\Scripts\python.exe scripts/validate_dataset.py --manifest inventory.csv
$base = 'http://127.0.0.1:8000/api/v1/datasets'
Invoke-RestMethod "$base/status"
Invoke-RestMethod "$base/import" -Method Post -ContentType application/json -Body '{"manifest_path":"inventory.csv"}'
Invoke-RestMethod "$base/validate" -Method Post
Invoke-RestMethod "$base/quality"
Invoke-RestMethod "$base/samples?issues_only=true&offset=0&limit=50"
Invoke-RestMethod "$base/prepare-splits" -Method Post -ContentType application/json -Body '{"seed":42}'
Invoke-RestMethod "$base/summary"
```

The CLI exits 0 for a nonempty catalogue with no excluded rows, 1 for empty or invalid rows, and 2 for rejected input. Warnings alone do not fail it. Without `--manifest`, it initializes SQLite and revalidates stored annotations against current media. With the option, it inspects the file without database writes.

## Canonical fields and quality policy

| Fields | Interpretation |
|---|---|
| sample_id, row_number | Generated SHA-256 over the normalized source dataset and record ID pair. Duplicate IDs are all excluded and disambiguated by row. Row numbers start at 1 after the header. |
| modality, relative_path | audio or image may be inferred from extension. Use tabular for inline ecological records, with path blank or matching the manifest. Its locator is manifest plus row number. |
| source_dataset, source_record_id, source_url, license | Required provenance. Use stable string IDs and an HTTP(S) source page without credentials. Missing or placeholder terms are flagged. License authority requires human review. |
| common_name, scientific_name, taxon_rank | Normalize spacing, case and scientific-name underscores. Species require a binomial, subspecies a trinomial. Rank is never inferred. No external synonym or taxonomy resolution. |
| capture_timestamp, latitude, longitude, habitat | Offset-aware ISO timestamps become UTC. Supply both coordinates or neither. Valid bounds are ±90 and ±180 inclusive. Malformed values are errors. Missing context raises warnings. |
| biological_label | Source-supplied category, normalized to lower case. Missing labels remain null. A missing name does not establish novelty. |
| recording_group | Required global session ID. Give all crops, segments and derivatives of a session the same ID, including cross-source copies. Case and whitespace variants are grouped. |
| evaluation_group, split | Generated during preparation. Source assignments are ignored. Excluded rows remain unassigned. |
| sha256 | Hash of original media bytes. Tabular rows hash sorted JSON content after normalization, excluding empty values, IDs, provenance, session and allocation fields. A supplied digest is checked. |
| sample_rate, width, height | Decoder measurements. Optional supplied integers must match. |
| errors, warnings | Errors exclude a row. Warnings retain it for inspection. These arrays are part of each sample response. |

Empty strings and placeholders including NA, N/A, null and unknown are treated as missing in normalized fields. Source scalars remain in separate SQLite annotation JSON. Extra tabular columns remain raw and are not joined to media automatically. CSV scalar strings and JSON numbers can hash differently. Preserve measurement types and units across files.

JPEG and PNG frames are decoded with Pillow, with both sides at least 16 pixels. WAV, FLAC, MP3 and OGG are decoded in blocks with SoundFile, checking finite samples, positive frame counts, 8–192 kHz and up to eight channels. Missing or corrupt media are excluded. Identical hashes with divergent scientific names, ranks or biological labels exclude all affected rows. Other duplicates are flagged and retained together. **Counts are rows, not individuals.** Choose a representative per duplicate set before estimating biological prevalence or computing weighted metrics.

## Storage, endpoints and bounds

SQLite stores one active revision in dataset_catalog and separate canonical_json and annotation_json columns in dataset_samples. Importing the identical snapshot preserves splits. Changing an existing catalogue requires `replace_revision` matching GET status. Replacement atomically supersedes all stored rows and the plan. Preserve source files independently. The UI requests confirmation. Malformed manifests and unsafe paths abort import. Individual invalid records remain reviewable. Concurrent conflicting writes return HTTP 409.

GET status describes catalogue availability. GET summary counts modalities and named sources across imported rows. Classes, unique hashes and splits cover eligible rows only. Classes prefer scientific name, then biological label, then unlabelled. GET quality counts errors, warnings and duplicate groups. Duplicate rows count copies after the first. GET samples supports offset, limit (1–200), modality, split and issues_only. It returns canonical rows without raw annotations. POST validate checks stored rows, not edits to the original manifest. Changes invalidate prior assignments. Changed media are quarantined until explicit reimport. POST prepare-splits revalidates before assigning.

| Setting | Default |
|---|---:|
| DATASET_MAX_ROWS | 5,000 |
| DATASET_MANIFEST_BYTES | 4,194,304 |
| DATASET_FILE_BYTES | 33,554,432 |
| DATASET_BATCH_BYTES | 536,870,912 |
| DATASET_MAX_PIXELS | 20,000,000 |
| DATASET_MAX_FRAMES | 14,400,000 |

Configure through the root environment. Control requests are limited to 32 KiB. Manifest rows allow up to 100 scalar fields, keys up to 100 characters, values up to 2,048 characters and paths up to 512 characters. Validation counts bytes read for every media reference. The catalogue is intended for bounded local batches. Large collections require a separate ingestion strategy and independent leakage checks across catalogues.

## Evaluation protocol

1. Exclude rows with errors. Build connected components using shared hashes or recording groups, including transitive links. Seeded hashing of sorted component IDs determines a stable order independent of input order.
2. Supply `held_out_species` as an array of normalized scientific binomials to pre-register withheld species. An empty array disables withholding. When omitted and at least two eligible species exist, the default withholds one fifth rounded down, at least one and at most 100. Species present in fewer components are selected first, with seeded tie breaking. This favors rare species and may bias scores. Report that choice or pre-register an independent list.
3. Pin every component containing a withheld binomial, including subspecies and matching unranked names, to test. Reserve reference coverage for each remaining ranked species. Aim for 20% each of **groups** in calibration and test, with the remainder in reference. Constraints take precedence over proportions. If these partitions cannot all be populated, preparation fails. Review session links and the holdout list. Never split a session to hit a target.
4. Review held_out, known, other and unlabelled assignments. A test group may contain both known and withheld taxa. A catalogue with no withheld species cannot establish open-set performance. Reference-level withholding cannot establish that a pretrained model has never encountered a taxon.
5. Use reference to build the comparison set and calibration alone to tune thresholds. Freeze the protocol and evaluate test once. The local API exposes assignments for auditing and does not enforce researcher access separation. Phase 3 BioNovel open-set evaluation on the frozen 13-record test split is recorded in [open_set_evaluation.json](../evaluation/results/open_set_evaluation.json) and documented in [OPEN_SET_METHODOLOGY.md](OPEN_SET_METHODOLOGY.md); acoustic unknown-species evaluation remains `not_evaluated` because no held-out acoustic species group exists, and calibration remains `uncalibrated` due to the small (13-record) calibration partition.
