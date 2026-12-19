# Dataset sources and custody

## Current sources

The [frozen selection](../configs/dataset_sources.json) contains 69 real records. The [acquisition guide](DATASET_ACQUISITION.md) reproduces their import. External files remain ignored. The selected licenses apply per source. Do not redistribute the combined pilot as uniformly licensed.

| Source | Included | Evidence and scope |
|---|---:|---|
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 30 WAV | Five original dataset clips each for frogs, chirping birds, dogs, rain, wind and sea waves. 15 ESC-10 subset files under CC BY 3.0 and 15 other ESC-50 files under CC BY-NC 3.0. Preserve the [clip-level credits](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) in the config. |
| [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) | 28 JPEG | Swanson et al., [Scientific Data 2015](https://doi.org/10.1038/sdata.2015.26), University of Minnesota Lion Center. [CDLA Permissive 1.0](https://cdla.dev/permissive-1-0/). Six sequences each of giraffe, impala, buffalo and plains zebra plus four sequences with multiple category annotations. |
| Wikimedia Commons | 2 recordings | Pamela Rasmussen, AVoCet 17702, [Indian peafowl WAV](https://commons.wikimedia.org/wiki/File:Pavo%2Bcristatus.wav) and Philip Eapen, [Asian koel OGG](https://commons.wikimedia.org/wiki/File:Asian_Koel.ogg), Kochi. Both pages list [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original bytes retained. |
| [GBIF](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7) | 9 occurrence rows | CC0 1.0 iNaturalist research-grade records from Kerala. No associated media downloaded. Keys, source links, state, country, event dates, record basis and species are retained. Precise coordinates and observer identifiers are omitted. |

Selection details

- Piczak, K. J. (2015), [ESC dataset](https://doi.org/10.7910/DVN/YDEPUT). Reviewed original source identifiers against the provider license file and selected distinct Freesound IDs. Use the same source key for all takes and derivatives. Categories are broad acoustic labels. The 15 environmental clips provide noise controls, not verified absence of other sounds.
- Used the [season 1 annotation index](https://lilawildlife.blob.core.windows.net/lila-wildlife/snapshotserengeti-v-2-0/SnapshotSerengetiS01.json.zip) and [LILA taxonomy mapping](https://lila.science/public/lila-taxonomy-mapping_release.csv). The convenience sample comes from the early annotation block with distinct stations within each class. Selected one frame per sequence. Sequence labels may not describe an individual frame. The mixed group indicates ambiguous attribution to a single taxon, not measured blur. Local timestamps lack offsets. Station codes are not coordinates.
- [GBIF source query](https://api.gbif.org/v1/occurrence/search?country=IN&stateProvince=Kerala&license=CC0_1_0&limit=30&taxonKey=212) was projected to selected records and frozen by ID. The date within the provider dataset is a conservative grouping proxy. Native media rights do not follow from the occurrence license. GBIF accepted-name lookups supported [peafowl](https://api.gbif.org/v1/species/match?name=Pavo%20cristatus) and [koel](https://api.gbif.org/v1/species/match?name=Eudynamys%20scolopaceus).
- [Xeno-canto API](https://xeno-canto.org/explore/api) requires a verified account key. No key was used. Wikimedia returned HTTP 429 for three additional photographs and two recordings. Those were excluded without circumventing rate limits. No organizer data was available. The pilot cannot represent Nilgiris-wide biodiversity.

Historical sample filenames in the [model inventory](MODEL_INVENTORY.md) are separate from this selection. Test fixtures are ephemeral and excluded from the catalogue.

## Intake checklist

- Obtain an authorized copy and retain the provider release ID, acquisition date, source page, original manifest, checksums, author, attribution text and applicable license or research agreement. Record access, redistribution and derivative restrictions at the correct granularity. Do not infer a recording license from a dataset name.
- Preserve the original ID as source_record_id within a stable source_dataset namespace. For derived segments issue distinct row IDs and carry the original ID, offsets and transformation history as extra columns. Assign a common recording_group to all derivatives and linked sessions. Use distinct globally unique IDs for unrelated surveys.
- Supply the provider landing page in source_url. Do not store signed URLs, keys or private credentials. Validation checks presence and basic syntax locally. Verify rights and attribution manually before scientific use.
- Preserve raw taxonomic names, identification method, reviewer, reference taxonomy release, survey effort, sensor, timezone, measurement units and uncertainty. Map fields to the [canonical header](DATASET_CARD.md) without filling gaps with model guesses. Retain noise controls and unlabelled records with their true provenance.
- Restrict precise coordinates and sensitive species locations to authorized users. Keep the API on loopback. Raw annotations, canonical records and backups may contain sensitive data. Redact before sharing results.
- Compare source hashes before import. Run the dry validator, inspect conflicts, confirm duplicate families, and review class and session coverage. Archive independent snapshots before replacement. SQLite preserves parsed raw fields for the active manifest, not byte-exact originals or historical revisions.
- Keep media and original manifests in ignored storage. Follow [asset restoration](ASSET_RESTORATION.md) for checksums and separate dataset backups. Re-run validation if any local media changes.

Use GET `/api/v1/datasets/summary` for named source counts and GET `/api/v1/datasets/samples` for canonical per-record provenance. A missing source identifier appears as a quality error and is omitted from the named source histogram.
