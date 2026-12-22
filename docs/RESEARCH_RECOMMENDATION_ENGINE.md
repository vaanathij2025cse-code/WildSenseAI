# Research recommendation engine

## How decisions reach the dashboard

The recommendation API has one read-only entry point for each type of evidence. The multimodal analyzer passes the BioNovel response directly. The acoustic and wildlife pages pass precomputed detections through the existing discovery service. Saved observations are looked up in SQLite with the original model values and any editor corrections clearly separated. The research page and Ghost tabs join a site, species and wave to current prediction, uncertainty, effort, local-loss, regional trend and official plan records. Earlier waves omit full-period outcomes.

The assistant assigns an **investigation category**, separate from the model decision. For example, conflict can take priority over missing modalities. Poor quality, ambiguous evidence and equipment failure can trigger abstention from interpretation while still yielding actions. A sensor check takes precedence when visits fail. A provisional maintenance heuristic flags failure when failed surveys are at least as numerous as operational surveys, with at least one failure. Other interruptions still trigger a log check. A positive disturbance change above 0.1 prompts habitat review when higher-priority flags are absent. These routing rules require field validation.

The optimizer remains solely responsible for allocation. No recommendation updates SQLite, fits a recognition model, modifies an occupancy probability, adds a visit, changes cost or reorders the plan. Outside-plan guidance directs review to existing records. Only the official plan is used for live review. Budget and scope experiments are separate.

## Retrieval and safety

1. Parse an explicitly selected or uniquely named synthetic export as described in the [integration guide](ADAPTION_AI_INTEGRATION.md). The pipeline excludes legacy upload files, protected split markers, Ghost identifiers, missing context, unsafe claims and records without usable investigation methods. Identifier and similarity checks are safeguards and cannot establish provenance for deliberately mislabeled text.
2. Generate `eco-` IDs from the first 16 hex digits of the normalized instruction SHA-256. Resolve the category from the record label or recognized prompt terms. Extract allowed methods from affirmative clauses. Scientific names, numbers, locations, priority and conclusions in example text cannot enter recommendation prose. Examples only select from locally written investigation methods.
3. Fit scikit-learn TF-IDF once on accepted prompts enriched with controlled ecological concepts. Use sublinear term frequency, English stop words, at most 40,000 features and L2 normalization. Store a JSON representation of the sparse matrix and vectorizer. Never load a pickled dataset. The backend caches a verified index across requests, keyed by local file signatures. It checks SHA-256 on load and when file metadata changes. The local directory and operator receipt are trust boundaries.
4. Score the query using cosine similarity. Prefer the same scenario category and allow only compatible neighboring categories with shared evidence. Discard incompatible media and disjoint evidence tags when supplied, skip methods requiring unavailable modalities and suppress repetitive methods. Stable input order breaks ties. Default `RESEARCH_MIN_SIMILARITY=0.12` and K=3 are provisional search settings. No tuning against test outcomes was performed.
5. Merge compatible methods with the deterministic guidance, keep priority and review requirements evidence-driven, and return IDs, scores and provenance. If the corpus is missing, unverified, changed or irrelevant, the response explains the fallback. With no usable evidence the engine skips retrieval. The assistant makes no claims of discovery or extinction. Similarity is unrelated to ecological or recognition probability.

## API

Default base path is `/api/v1/research`. The existing FastAPI `API_PREFIX` replaces `/api`. Use loopback as the application has no authentication.

| Method and suffix | Purpose |
|---|---|
| GET `/status` | Current `research_dataset` plus legacy readiness |
| GET `/dataset-summary` | Current validation statistics |
| GET `/provenance` | Origin, integrity, version, number indexed, threshold |
| GET `/search?q=rain%20noise&category=environmental_noise&top_k=3` | Synthetic method summaries only. Category optional, K 1–10. Empty on fallback |
| POST `/recommend` | Provide exactly one of `observation_id`, `discovery_result`, `analysis` or `ghost` plus optional `top_k` |
| GET `/evaluation` | The current `research_challenge` alongside the earlier Phase 4 report. Absent or stale comparisons return null |
| POST `/explain` and GET `/adaption/status` | Compatible Phase 4 interfaces. Phase 4 development counts do not measure ecological export use |

`analysis` uses the precomputed fields from `DiscoveryAnalyzeRequest`. Dataset sample execution and policy overrides are excluded. Invalid combinations return 422, absent records return 404 and missing Ghost prerequisites return 503. Ghost focus can be `occupancy`, `loss`, `bias`, `uncertainty` or `verification`. Full-period reviews require W3. See [schemas](../backend/schemas/research.py).

```powershell
$api = 'http://127.0.0.1:8000/api/v1'
Invoke-RestMethod "$api/research/provenance"
(Invoke-RestMethod "$api/research/evaluation").research_challenge
$body = @{ghost=@{site_id='SITE-113';species_id='SP07';wave='W3';focus='loss'}} | ConvertTo-Json
Invoke-RestMethod "$api/research/recommend" -Method Post -ContentType 'application/json' -Body $body
```

## Independent challenge protocol

[34 authored scenarios](../evaluation/research_challenge.json) span known detections, reference novelty, noise, conflicting evidence, low quality, missing modalities, ambiguity, limited effort, failures, temporary non-detection, potential loss, biased trends, habitat disturbance, audits, uncertainty and occupancy. Each `expected` field identifies the investigation category. `method` specifies the target workflow for 32 cases. Two insufficient-evidence cases require no retrieval. Nine cases explicitly name missing evidence.

The challenge set never enters TF-IDF fitting. The import rejects normalized token overlap with a challenge at Jaccard ≥ 0.75 or containment ≥ 90% of challenge tokens with at least five shared. It screens the instruction, action and serialized record. This cannot detect all paraphrases. The evaluation passes only the described evidence and upstream decision or flags to the engine. Neither expected method nor expected category is supplied to search. Protected pilot and BLIND data take no part in this comparison.

- **A** runs the rule path, reusing BioNovel and Ghost verification guidance with the common safety and prioritization rules. **B** runs the same path plus verified retrieval. A uses no index. B stays unevaluated without an active export.
- **Relevance at K** counts eligible queries with the target category and method in at least one of the top K hits. Coverage measures any hit. Both use 32 as denominator. Expected-method coverage independently checks the final actions by a fixed keyword rubric for both arms. See [scorer](../backend/services/research_evaluation.py).
- **Output and safety** check Pydantic round-trip validation, non-empty required explanations, action presence with the expected category, correct abstention or retention, handling named missing evidence with an absence caveat, and lexical scans for discovery and extinction assertions. Rates use all scenarios except the nine-case missing-evidence check. The latency timer covers in-memory guidance, separately timing search. It excludes startup, indexing, API transport and recognition.
- **Interpretation** is limited to automated behavior under supplied upstream evidence. High schema compliance can coexist with poor field relevance. These results cannot establish expert acceptance, causal effects, classification accuracy, or success on hidden competition labels. Future reviewers should independently grade case relevance, missing alternatives, evidence fidelity and feasibility of proposed field actions.


## Historical export-backed run before ecological indexing

The fixed 0.12 threshold yielded matches on 9/32 eligible queries and relevant top-three results on 6/32. Expected methods appeared in 23/32 rule outputs and 26/32 assisted outputs. Cases 8, 9 and 28 gained the expected method. Their top retrieved IDs were `eco-f7c50143587c3ff1`, `eco-4ea7ebfa2bcf6c15` and `eco-07ee78272363ddea`. All 34 responses in each arm passed structure checks. The automated rubric flagged zero unsupported discovery or extinction claims. These are small-sample workflow checks without expert review.

## Ecological index v2 and multi-export support (Phase 8)

The current word TF-IDF vectorizer removes numeric tokens and repeats controlled ecological concept tokens three times on both sides. It uses prompt content only. Ghost query construction expresses survey effort, occupancy, change and available flags. Exact categories rank first. Adjacent categories need two shared concepts including a diagnostic concept beyond modality or survey. The receiving category restricts transferable methods. Field budget and media checks still apply. Conservative lexical matching keeps the 0.12 floor and avoids character-fragment matches on identifiers.

Phase 8 extends the importer (`backend/engines/adaption_dataset.py`, `backend/services/research_import.py`) and offline index (`backend/engines/research_index.py`) to ingest multiple genuine Adaption AI exports simultaneously (`wildlife_eco_intelligence.jsonl` and `wildsense_rare_ecological_scenarios.jsonl`). Each export retains its independent filename, SHA-256 checksum, validation report, and row-level provenance (`source_filename` and `source_sha256` on every indexed `Example` and returned `Match`). Within-file and cross-dataset deduplication run before indexing. New indexes are staged to a temporary file and verified with read-back and source-checksum checks before atomically replacing `adaption_tfidf.json`, preserving the previous working index on any error. See [multi-export results and comparison](ADAPTION_AI_INTEGRATION.md).
