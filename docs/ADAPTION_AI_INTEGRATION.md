# Adaption AI and the ecological investigation export

## Submission status

The team supplied `wildlife_eco_intelligence.jsonl`. Its SHA-256 matched the download. Attribution is based on team confirmation. No signed provider receipt or credit usage was verified. The original file, local receipt and index stay private. The 54 development and 22 evaluation examples from Phase 4 remain separate.

All 1,000 rows used enhanced_prompt and enhanced_completion. The final index contains 626 structured records across 13 mapped categories. The importer flagged 319 records for content review, excluded 45 for protected markers, rejected five invalid completions and found no approved method in five. These are filter decisions. Some rejected rows may contain benign cautions. The initial filter admitted 452 rows. Recognizing explicit negations recovered 174 rows without changing retrieval settings. The index is skewed toward high priority (552/626) and habitat disturbance (238/626).

The first accepted instruction returned `eco-e86ac1344baad0c0` at 0.996018 in the diagnostic. The separate SITE-113 SP07 loss review used rules because no compatible example cleared 0.12. The [evaluation](../evaluation/results/adaption_retrieval_evaluation.json) excludes diagnostic self-searches.

The local feature works without a key. The importer, demo, research APIs and challenge evaluator make no vendor requests. Keep the earlier [Phase 4 workflow](ADAPTION_INTEGRATION.md) separate. Use `scripts/prepare_adaption_dataset.py --legacy-dev` only to regenerate that earlier development corpus on a restored pilot installation.

## Reproduce on Windows

For an existing checkout, start at the repository root. A new checkout requires the local Phase 5 commit to have been shared by the team. The following setup uses Python 3.11, Node 22 or newer and registry access or a prepared package cache.

```powershell
git clone --branch feature/beyond-the-canopy https://github.com/vaanathij2025cse-code/WildSenseAI.git
Set-Location .\WildSenseAI
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
Push-Location frontend
npm.cmd ci
npx.cmd --no-install tsc --noEmit
npm.cmd run build
Pop-Location
& $py scripts\prepare_adaption_dataset.py
& $py -m pytest tests -q -rs
& $py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [Research](http://127.0.0.1:8000/research). Without data the baseline runs independently. The UI can inspect saved observations once created. For media inference restore [models and assets](ASSET_RESTORATION.md). For [Ghost](http://127.0.0.1:8000/ghost) place the organizer ZIP at `datasets\ghost_population\raw\PS2_THE_GHOST_POPULATION_Datasets_Final.zip`, then run `& $py scripts\prepare_ghost_dataset.py` followed by `& $py scripts\train_ghost_models.py`. These commands regenerate local Ghost artifacts. Back up any work you intend to keep before regenerating.

## From generation to verified local use

1. The team generates synthetic ecological investigation instructions in Adaption AI. Use scenarios spanning both missions, with observation context in the prompt and a category, uncertainty, priority and investigation actions in the completion. Keep test recordings, real field records, BLIND data and the independent challenge set out of the generation input. Follow the team's authorization for any chargeable operation.
2. Download the original JSONL, JSON or CSV. Keep the vendor receipt or dashboard evidence privately. Check the source, dataset name, actual mapping and a sample of records against the download before confirming origin. The current download uses enhanced_prompt and enhanced_completion.
3. Put one export with `wildlife_eco_intelligence` in its filename under `datasets\adaption_reasoning`. An explicit `--input` selects an alternative filename or location. Multiple matching files require explicit selection. The importer reads the original in place. Keep it available locally.
4. Running without confirmation validates, indexes and reports an unattributed file while keeping recommendations on rules. After verifying origin, the team can validate and activate in one command. The flag is an operator attestation tied to a locally checked SHA-256. It does not authenticate a provider signature. Repeat confirmation for changed content. The importer reuses a valid attestation for unchanged bytes.

```powershell
Set-Location E:\WildlifeAI\WildSenseAI
$py = '.\.venv\Scripts\python.exe'
& $py scripts\prepare_adaption_dataset.py --confirm-adaption
# Or select a specific verified export
& $py scripts\prepare_adaption_dataset.py --input .\datasets\adaption_reasoning\wildlife_eco_intelligence.jsonl --confirm-adaption
& $py scripts\demo_adaption.py
& $py scripts\demo_adaption.py --ghost SITE-113 SP07
```

The demo searches the first validated instruction to prove index readback. A self-match is a diagnostic and excluded from evaluation. `--ghost` adds a live record from restored Ghost data. `--observation-id` can select an existing SQLite record instead. Without an active export the demo reports its status and can still produce conservative live guidance.

## Validation and custody

- Inputs are UTF-8 with optional BOM. JSON may be one record, an array or a `data`, `rows`, `examples` or `records` wrapper. JSONL skips empty lines and isolates invalid lines. An unreadable JSON document counts as one invalid record because its row boundaries are unknown. Limits are 32 MiB, 25,000 rows, 128 KiB per record and 16,000 prompt characters.
- Prompt precedence is `enhanced_prompt`, `prompt`, `instruction`, `input`. With instruction plus input the context is appended. Completion precedence is `enhanced_completion`, `completion`, `response`, `output`. Bounded decoding supports JSON objects, escaped strings, fenced JSON and plain text with a recognized method. Unknown types or structures fail closed. `backend/engines/adaption_dataset.py` lists accepted action fields.
- Normalized duplicate prompts are counted separately from rejects. The first valid record wins. Counts reconcile as accepted + rejected + duplicates. Structured percentage uses accepted rows. Missing-field counts are for inspectable fields and can overlap. Category may be inferred from the prompt. Unspecified priorities never drive live priority.
- Only approved method identifiers and normalized retrieval features enter the index. Matching occurs after split and challenge checks. No completion is executed or displayed verbatim. Keep source, receipt, index and per-site CSVs out of Git. Public reports contain aggregate checks and the source basename and checksum. Review filenames before publication.
- The ignored `adaption_import.json` receipt points at the source and binds the index checksum. `adaption_tfidf.json` stores the sparse matrix, vocabulary, IDF and sanitized metadata. Changes to source, index or challenge invalidate use. Re-run preparation after updating settings or inputs. Default configuration uses `ADAPTION_DATASET_DIR` and the directory containing `ADAPTION_EVALUATION_PATH`.

## Outputs

| Report in `evaluation/results` | Contents |
|---|---|
| `adaption_dataset_quality.json` | Filename, SHA-256, row accounting, distributions, missing fields and reject reasons |
| `adaption_integration_status.json` | Local verification state, origin, checksums, index version and threshold |
| `adaption_retrieval_evaluation.json` | Independent comparison, denominators, latencies and failed checks |

See [retrieval and evaluation](RESEARCH_RECOMMENDATION_ENGINE.md) and the [submission audit](PHASE_5_GAP_AUDIT.md). Never claim competition credit from fixture tests or from a prepared upload alone.
