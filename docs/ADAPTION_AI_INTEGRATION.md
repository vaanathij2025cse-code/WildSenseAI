# Adaption AI and the ecological investigation export

## Submission status

The team supplied `wildlife_eco_intelligence.jsonl`. Its SHA-256 matched the download. Attribution is based on team confirmation. No signed provider receipt or credit usage was verified. The original file, local receipt and index stay private. The 54 development and 22 evaluation examples from Phase 4 remain separate.

All 1,000 rows used enhanced_prompt and enhanced_completion. The final index contains 626 structured records across 13 mapped categories. The importer flagged 319 records for content review, excluded 45 for protected markers, rejected five invalid completions and found no approved method in five. These are filter decisions. Some rejected rows may contain benign cautions. The initial filter admitted 452 rows. Recognizing explicit negations recovered 174 rows without changing retrieval settings. The index is skewed toward high priority (552/626) and habitat disturbance (238/626).

Before the ecological index update, the first accepted instruction returned `eco-e86ac1344baad0c0` at 0.996018 in the diagnostic. The separate SITE-113 SP07 loss review used rules because no compatible example cleared 0.12. The [evaluation](../evaluation/results/adaption_retrieval_evaluation.json) excludes diagnostic self-searches.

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

## Phase 6 before and after

The user reported platform metrics for wildlife_eco_intelligence of 1,000 generated rows, quality 9.5, grade A and diversity 0.12. These describe the synthetic dataset. They do not measure scientific accuracy. The UI ties these values to the matching export digest.

The [original screen replay](../evaluation/results/adaption_claim_audit.json) recovered 452 accepted and 548 rejected. Of 494 flagged rows, 175 contained only explicit cautions under the revised claim rule. One of these lacked an approved method, leaving 174 recovered rows. All 319 remaining flags contain some caution language somewhere. Scope is uncertain, so these remain excluded for review. Across flagged records the original rule matched confirmed absence 433 times and extinction 108 times. Occurrences can overlap. Disappearance, habitat destruction, animal conflict, unknown species and uncertainty alone do not trigger that rule. Explicit unsupported declarations still fail even alongside a disclaimer. The protected split screen is unchanged and all 45 exclusions remain in force.

The active 626 rows include 552 high, 69 medium and 5 low priority. [Category counts](../evaluation/results/adaption_dataset_quality.json) include habitat disturbance 238, conflict 109, sampling bias 77, occupancy 63, environmental noise 49, sensor failure 44, known species 14, low quality 10, apparent loss 7, low effort 5, ambiguous 4, unfamiliar biology 3 and uncertainty 3. No direct potential-local-loss example survived. Synthetic priority cannot change official allocations.

| Run | First relevant | Relevant in top three | Any hit | Expected method | Mean retrieval |
|---|---:|---:|---:|---:|---:|
| Rules | n/a | n/a | n/a | 23/32 | n/a |
| Original 452 | 5/32 | 6/32 | 9/32 | 26/32 | 6.34 ms |
| Revised filter 626 | 5/32 | 6/32 | 9/32 | 26/32 | 2.21 ms |
| Ecological index 626 | 8/32 | 9/32 | 15/32 | 27/32 | 36.92 ms |

See the [replays](../evaluation/results/adaption_before_v2.json) and [current report](../evaluation/results/adaption_retrieval_evaluation.json). Query-level Recall@1 and @3 use exact category plus expected method. The benchmark lacks exhaustive row relevance labels. Related categories receive no strict relevance credit. All arms met the abstention rubric on 34/34 cases with zero flagged discovery or extinction claims. Measurements on this machine include varying CPU load. The same authored cases were reused, excluded from fitting and never added to the index. Reserve new cases for independent confirmation.

The [project replay](../evaluation/results/adaption_project_examples.json) lists evidence, rule actions, synthetic IDs, methods added and fallback reasons. Nine of 32 pilot audio cases retrieved additional methods. All 28 camera images and 23 audio cases fell back. Five organizer-synthetic Ghost cases retrieved compatible methods. Examples include the following.

| Record | Outcome |
|---|---|
| Audio 17947b54 and 72a2680e | Repeat observations with capture metadata |
| Audio dafa4606 and 529705b5 | Independent repeats for noise assessment |
| Audio fb01aeba | No compatible example, retained rules |
| SITE-113 SP07 | Two occupancy and one sampling-bias hits. Added comparable repeat survey, uncertainty review and effort-adjusted comparison |
| SITE-001 SP01 | Added comparison of raw detections and adjusted occupancy |
| SITE-041 SP04 | Added repeat survey within plan |

The demo leaves predictions intact. Retrieval provides controlled methods only. Image retrieval for guidance and manual review of rejected prose remain open. Reproduce using the [laboratory commands](DISCOVERY_INTELLIGENCE.md).
