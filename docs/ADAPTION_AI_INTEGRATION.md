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
3. Put verified exports (`wildlife_eco_intelligence` and/or `wildsense_rare_ecological_scenarios`) under `datasets\adaption_reasoning`. Repeatable `--input` flags select alternative filenames or locations. The importer reads each original file in place without modifying it and keeps every file's provenance independent.
4. Running without confirmation validates, indexes and reports unattributed files while keeping recommendations on rules. After verifying origin, the team can validate and activate in one command. The flag is an operator attestation tied to each locally checked SHA-256 (and the combined SHA-256). It does not authenticate a provider signature. Repeat confirmation for changed content. The importer reuses valid attestations for unchanged bytes.

```powershell
Set-Location E:\WildlifeAI\WildSenseAI
$py = '.\.venv\Scripts\python.exe'
& $py scripts\prepare_adaption_dataset.py --confirm-adaption
# Or explicitly select one or more verified exports
& $py scripts\prepare_adaption_dataset.py `
  --input .\datasets\adaption_reasoning\wildlife_eco_intelligence.jsonl `
  --input .\datasets\adaption_reasoning\wildsense_rare_ecological_scenarios.jsonl `
  --confirm-adaption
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
| `adaption_dataset_quality.json` | Combined and per-source filenames, SHA-256 checksums, row accounting, cross-dataset deduplication, distributions, missing fields and reject reasons |
| `adaption_integration_status.json` | Local verification state, combined and per-source origin/checksums, index version and threshold |
| `adaption_retrieval_evaluation.json` | Independent comparison, denominators, latencies and failed checks |
| `adaption_dataset_comparison.json` | Rules vs. first export only vs. second export only vs. combined comparison and scenario verification |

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

## Phase 8 multi-export integration (two genuine Adaption AI exports)

A second genuine export (`wildsense_rare_ecological_scenarios.jsonl`) targeting unfamiliar biological observations, apparent species loss, low monitoring effort, scientific uncertainty, and known species recognition was inspected, preserved unchanged, validated independently, deduplicated within-file and cross-dataset, and indexed alongside `wildlife_eco_intelligence.jsonl`. No additional AI credits were used, no validation rules were weakened, and no frozen recognition benchmark or Ghost Population prediction was altered.

### Per-export and combined accounting

| Export | Bytes | SHA-256 | Total | Accepted | Rejected | Within-file dup | Cross-dataset dup | Structured % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `wildlife_eco_intelligence.jsonl` | 3,950,361 | `10258b0a347fb3593c2df59cd878f78e8bf795f063531fc0383e7da80a7b0a23` | 1,000 | 626 | 374 | 0 | 0 | 100.0% |
| `wildsense_rare_ecological_scenarios.jsonl` | 1,524,298 | `8da87a6c299a07cd826239aa6643996f30b44cbe5b21cb93418d49db5673c2c2` | 500 | 438 | 62 | 0 | 0 | 100.0% |
| **Combined** | — | `c2ab9c16353ec4e4df48b61cc1c3268db8d912fccf07ad70e522a1a8c84eb655` | **1,500** | **1,064** | **436** | **0** | **0** | **100.0%** |

Both exports use `enhanced_prompt` and `enhanced_completion` on every row. Rejection reasons across the second export were `unsafe_content` 32, `protected_split` 17, `no_safe_method` 12, and `invalid_completion` 1 (combined totals: `unsafe_content` 351, `protected_split` 62, `no_safe_method` 17, `invalid_completion` 6; zero missing inspectable fields). No platform quality/grade/diversity score was reported for the second export, so none is attributed to it.

Combined category distribution (1,064 accepted): `uncertainty` 281 (+278), `habitat_disturbance` 238, `conflict` 109, `potentially_unfamiliar_biology` 88 (+85), `sampling_bias` 79 (+2), `occupancy` 63, `environmental_noise` 49, `apparent_loss` 46 (+39), `sensor_failure` 44, `known_species` 28 (+14), `low_effort` 25 (+20), `low_quality` 10, `ambiguous` 4. Priorities: high 951, medium 107, low 6.

### Independent 34-scenario evaluation comparison

Challenge set SHA-256 `de11953fdf79f8f360942993ba1eb23c64a37399086a35156eea5ca2928f6cee` (unchanged, 32 retrieval cases, 9 missing-evidence cases, K=3, threshold 0.12).

| Configuration | Indexed | Recall@1 | Recall@3 | Coverage | Expected method | Abstention | Unsupported claims | Mean retrieval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-based | 0 | n/a | n/a | n/a | 23/32 (71.88%) | 34/34 (100%) | 0 | n/a |
| First dataset only | 626 | 8/32 (25.00%) | 9/32 (28.12%) | 15/32 (46.88%) | 27/32 (84.38%) | 34/34 (100%) | 0 | 5.63 ms |
| Second dataset only | 438 | 4/32 (12.50%) | 5/32 (15.62%) | 8/32 (25.00%) | 24/32 (75.00%) | 34/34 (100%) | 0 | 4.52 ms |
| **Combined (retained)** | **1,064** | **10/32 (31.25%)** | **10/32 (31.25%)** | **14/32 (43.75%)** | **26/32 (81.25%)** | **34/34 (100%)** | **0** | **2.17 ms** |

First-only and second-only latencies are from the isolated staging comparison; combined production latency (`2.17 ms` mean retrieval, `3.33 ms` p95) is from `evaluation/results/adaption_retrieval_evaluation.json`. Hit source attribution across the 34 challenge cases for the combined run: 13 hits from `wildlife_eco_intelligence.jsonl` and 10 hits from `wildsense_rare_ecological_scenarios.jsonl`.

### Image-specific, rare-category, and targeted scenario findings

- **Rare-category retrieval (16 challenge cases):** strict Recall@3 improved from **2/16 → 5/16** (gaining case 4 `potentially_unfamiliar_biology`, case 21 `apparent_loss`, and case 22 `apparent_loss`), while retrieved count held at 8/16 and expected-method match held at 14/16.
- **Image-specific challenge retrieval (8 challenge cases):** stayed flat at 3/8 retrieved and 2/8 strict Recall@3. However, the standalone **known wildlife image** probe moved from fallback (`0 hits`) to `eco-a09da31fe06bc561` (`known_species`, cosine `0.191072`, `wildsense_rare_ecological_scenarios.jsonl`).
- **Borderline IDF-shift regressions:** adding 438 documents shifted TF-IDF weights slightly below the fixed 0.12 floor on case 8 (`environmental_noise`, wind gusts — expected method dropped 27/32 → 26/32) and case 17 (`low_effort`, shortened monitoring hours — coverage dropped 15/32 → 14/32). Case 25 (`sampling_bias`) retained one hit (`eco-b6faee655d074a06`, `0.12681`) and still satisfied `expected_method` via rules.
- **Targeted scenario checks:**
  - `SITE-113 SP07` (`potential_local_loss`): retrieved from **both** exports — `eco-bef18335fa648fcc` (`low_effort`, `0.308464`, `wildsense_rare_ecological_scenarios.jsonl`) and `eco-d53458bf211afede` (`occupancy`, `0.248429`, `wildlife_eco_intelligence.jsonl`).
  - Known wildlife image: `0 hits` → `eco-a09da31fe06bc561` (`known_species`, `0.191072`, `wildsense_rare_ecological_scenarios.jsonl`).
  - Unfamiliar biological observation: cosine `0.139684` → `0.302056` (`eco-e8af61ef69784afd`, `potentially_unfamiliar_biology`, `wildsense_rare_ecological_scenarios.jsonl`).
  - Environmental noise: retained top 3 `environmental_noise` hits from `wildlife_eco_intelligence.jsonl` (`0.190478`, `0.187584`, `0.140133`).
  - Low-effort monitoring: cosine `0.18366` → `0.241056` (`eco-7afbf7b71c8527a9` and `eco-dc91f5722edd5e21`, `wildsense_rare_ecological_scenarios.jsonl`).
  - Apparent local species loss: cosine `0.150224` → `0.196466` (`eco-f8e0e0382415fd31` and `eco-90a7123faf0609ba`, `wildsense_rare_ecological_scenarios.jsonl`).

**Production decision:** Retain the **combined 1,064-example index**. The substantive gains in Recall@1 (+6.25 pp), Recall@3 (+3.13 pp), rare-category Recall@3 (2/16 → 5/16), known wildlife image retrieval, and targeted scenario relevance outweigh the 1-case borderline IDF-shift regression on expected-method coverage and retrieval coverage, while preserving 100% abstention and 0 unsupported claims. See [adaption_dataset_comparison.json](../evaluation/results/adaption_dataset_comparison.json).
