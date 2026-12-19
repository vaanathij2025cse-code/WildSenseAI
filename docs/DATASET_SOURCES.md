# Dataset sources and custody

## Current sources

There are **no imported sources** in the local catalogue. The inspected datasets and sample_inputs directories held only Git placeholders. No competition archive, field survey, source manifest or attributable recording was available for this phase. No external dataset was fetched.

The [model inventory](MODEL_INVENTORY.md) describes historical models and sample references. Its Wikimedia Commons, ESC-50/Freesound, and Xeno-canto references are restoration leads only. They do not establish possession of the files, permission for a new use, or independent evaluation coverage. Model label maps and detector outputs do not constitute ground truth. The ephemeral files in [dataset tests](../tests/test_dataset_engine.py) exercise codecs and metadata rules only. They never enter the working catalogue.

## Intake checklist

- Obtain an authorized copy and retain the provider release ID, acquisition date, source page, original manifest, checksums, author, attribution text and applicable license or research agreement. Record access, redistribution and derivative restrictions at the correct granularity. Do not infer a recording license from a dataset name.
- Preserve the original ID as source_record_id within a stable source_dataset namespace. For derived segments issue distinct row IDs and carry the original ID, offsets and transformation history as extra columns. Assign a common recording_group to all derivatives and linked sessions. Use distinct globally unique IDs for unrelated surveys.
- Supply the provider landing page in source_url. Do not store signed URLs, keys or private credentials. Validation checks presence and basic syntax locally. Verify rights and attribution manually before scientific use.
- Preserve raw taxonomic names, identification method, reviewer, reference taxonomy release, survey effort, sensor, timezone, measurement units and uncertainty. Map fields to the [canonical header](DATASET_CARD.md) without filling gaps with model guesses. Retain noise controls and unlabelled records with their true provenance.
- Restrict precise coordinates and sensitive species locations to authorized users. Keep the API on loopback. Raw annotations, canonical records and backups may contain sensitive data. Redact before sharing results.
- Compare source hashes before import. Run the dry validator, inspect conflicts, confirm duplicate families, and review class and session coverage. Archive independent snapshots before replacement. SQLite preserves parsed raw fields for the active manifest, not byte-exact originals or historical revisions.
- Keep media and original manifests in ignored storage. Follow [asset restoration](ASSET_RESTORATION.md) for checksums and separate dataset backups. Re-run validation if any local media changes.

Use GET `/api/v1/datasets/summary` for named source counts and GET `/api/v1/datasets/samples` for canonical per-record provenance. A missing source identifier appears as a quality error and is omitted from the named source histogram.
