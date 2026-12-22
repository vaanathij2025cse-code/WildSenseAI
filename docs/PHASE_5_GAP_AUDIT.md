# Submission audit · 22 December 2026

Scope covers both pages of the supplied Mission 02 Beyond the Canopy brief, the one-page Ghost Population bonus directive, the [requirements matrix](REQUIREMENTS_MATRIX.md) and the team's mandatory Adaption requirement. Source PDFs remain local. Evidence is separated below by what was executed and what still requires scientific validation.

## Submission blockers and priorities

1. **Adaption integration verified locally.** The team-supplied export matched its download and 626 of 1,000 rows were indexed. Retain vendor job evidence privately for submission. The [import review](ADAPTION_AI_INTEGRATION.md) documents exclusions and limitations. Improve relevance on new development cases and reserve a fresh holdout before tuning.
2. **Acoustic self-supervision demonstrated.** The [masked reconstruction pilot](SELF_SUPERVISED_LEARNING.md) needs broader device and site holdouts. Visual retrieval uses a supervised backbone.
3. **Recognition and field validity are limited.** Expand independent known-species testing, add acoustic species holdouts, synchronized camera/audio pairs and background controls. Freeze development thresholds before evaluation. Arrange expert assessment of retrieval and suspected losses. Include a private asset restoration plan for judges.
4. **Pilot exploration implemented.** The [interactive laboratory](DISCOVERY_INTELLIGENCE.md) supports both media types. A fresh open-set benchmark and cross-device validation remain priorities.

## Evidence by requirement

| Area | Finding | Remaining evidence |
|---|---|---|
| Preprocessing and dataset quality | Working mixed catalogue, split and duplicate checks. Recorded pilot has 69 eligible records, 43 reference, 13 calibration and 13 test. No shared session or hash across splits. | Limited species audio, missing habitat metadata and no synchronized test pairs. Validate mixed noise, blur, overlap, decoys and unequal coverage. |
| Species recognition and open set | Live CPU runs used YOLO11n, MegaDetector, SpeciesNet, YAMNet and BirdNET on reference media. BioNovel returns four decisions including abstention. | **Partial**. Prior frozen test scored 0/3 known, 1/2 noise and 6/6 visual reference holdouts. Four-way accuracy was 8/12, macro F1 0.50. One unlabelled clip excluded. Thresholds remain provisional. |
| Unknown biology and artefacts | Reference mixtures, visual and acoustic cosine DBSCAN, PCA and nearest-reference exploration run locally. | Four groups per modality are descriptive. Masked Mel decisions changed in 8/9 mixtures at 0 dB. Independent biological recurrence remains unverified. |
| Multimodal fusion and ecological plausibility | Independent reference audio and image stayed separate in the live fusion call. Tests cover conflicts and missing inputs. | **Partial**. A shared site and time, independent weather and habitat covariates, paired ablation and calibrated uncertainty still need measurements. Conflicting evidence can be deferred for review. |
| Investigation and explainability | Operational saved observation, acoustic, image, discovery, fusion and Ghost guidance, reasons and provenance. 34 independent scenarios produced structurally valid rule outputs and correct abstention behavior. Expected method appeared in 23/32 eligible outputs. Nine missing-evidence cases passed. No unsupported discovery or extinction assertions flagged. | **Partial**. These automated checks assume the supplied upstream evidence. Assisted guidance covered 27/32 expected methods. Retrieval returned hits for 15/32 and a relevant top-three hit for 9/32. Mean retrieval time was 36.92 ms in this run. Expert review and cross-mission ranking validation remain open. |
| Dashboard and offline operation | TypeScript and Vite passed. Chrome visited 12 routes and all seven Ghost tabs, exercised live media and saved record review, plus five Ghost review contexts. Research fit a 390 px screen. | Offline after dependencies, local models and restricted assets are restored. Ten original media-dependent tests skipped. No independent laptop installation or zero-network operating-system audit. Vite warned about the roughly 992 kB minified main bundle. |

The updated local suite passed 108 tests with 10 skips. An isolated source export without private data or weights passed 95 with 17 skips using the installed interpreter and dependencies. The additional skips include real Ghost artifact checks, which ran against the full installation.

## Ghost Population verification

**Implemented and reproduced locally.** The real processed grid was run again in an isolated output directory. All five resulting CSVs matched the local originals byte for byte. Tests verified unique keys, valid probabilities, prediction sources, score ranges and plan constraints. The app reads the official plan without retraining.

- The 120 sites comprise 60 CAL and 60 BLIND. There are 4,800 occupancy and uncertainty rows across 10 species and four waves, including 2,400 BLIND estimates. CAL uses five folds grouped by site. BLIND predictions come from fitting on CAL. The model input excludes the target and site ID.
- CAL out-of-fold Brier scores were 0.254999 naive, 0.094854 logistic, 0.098327 random forest and 0.095457 histogram gradient boosting. Selected logistic ROC AUC was 0.941997, accuracy 0.866667. The selected model uses no additional sigmoid calibration.
- W0–W3 produced 1,200 local-change rows including 276 potential losses across both partitions. Development CAL loss precision was 0.608333, recall 0.722772 and F1 0.660633 at the selected threshold 0.25. Southern raw richness rose 1.325 while corrected richness fell 0.3087. Northern and Central effort declined. These are associations. No causal attribution or confirmed disappearance follows.
- Thirty site bootstrap replicates gave mean 90% interval width 0.120173. The exact optimizer selected 20 distinct BLIND sites for 30/30 units, Central 6, North 9, South 5. All regions meet the minimum two. The model is a supervised proxy for occupancy. Interval coverage, the effect of calibration/model selection and local-loss threshold selection on the same CAL predictions, and hidden BLIND outcomes remain unverified.

See [frozen open-set outcomes](../evaluation/results/open_set_evaluation.json), [pilot validation](../evaluation/results/dataset_validation.json), [CAL model comparison](../evaluation/results/ghost_model_comparison.json), [Ghost evaluation](../evaluation/results/ghost_evaluation.json), [bias report](../evaluation/results/ghost_sampling_bias.json), [official plan](../evaluation/results/ghost_verification_plan.json) and [independent guidance checks](../evaluation/results/adaption_retrieval_evaluation.json).


## Offline pilot and skipped tests

The offline run used the original reference partition, local weights, offline model flags and a copy of SQLite. BirdNET detected Indian Peafowl in five windows (peak 0.9585). YAMNet produced 19 recording embeddings. YOLO11n detected giraffe (0.9047) and misclassified an impala as horse (0.3467). MegaDetector v5a located animals and SpeciesNet 4.0.3a returned giraffe, impala (0.9541) and African buffalo. YOLO classified the buffalo as cattle. The wildlife pipeline reports combined outputs. No per-stage accuracy estimate follows from these few cases. Fusion left the independent sources unpaired.

The ten skips concern absent test media. All five model runtimes executed with available weights. Paths below are relative to the sample input directory.

| Suite | Skips | Missing fixtures |
|---|---:|---|
| Vision | 4 | sample_bus.jpg |
| Audio | 2 | audio/frog_call.wav, bird_chirping.wav, rain_environment.wav, dog_bark.wav in the audio folder |
| BirdNET | 2 | birdnet/indian_peafowl.wav, asian_koel.flac, common_myna.mp3, red_whiskered_bulbul.mp3 in the birdnet folder |
| Fusion | 1 | bird_sample.jpg and audio/bird_chirping.wav |
| Wildlife | 1 | wildlife/bengal_tiger.jpg and wildlife/nilgiri_tahr.jpg |

Keep the missing fixture tests separate from the reference-media checks. Do not rename unrelated media to make a fixture pass.


## Nested validation and dashboard check

The [fixed-family check](../evaluation/results/ghost_nested_validation.json) covers 60 distinct outer test sites, 2,400 occupancy rows and 600 site-species transitions. Training-only thresholds were 0.25, 0.40, 0.25, 0.30 and 0.25. Pooled precision was 0.633028, recall 0.683168 and F1 0.657143. Brier was 0.094854 raw and 0.094666 with sigmoid scaling. This small observed difference does not establish superiority. The earlier choice of family still used CAL. See the [methodology](GHOST_METHODOLOGY.md) for scope.

A headless Chrome run against the built dashboard and local API confirmed the model comparison, 12.17 percentage point improvement, nested metrics, regional table and 20-site plan. Actual field visits remain unverified. TypeScript and Vite passed with a bundle size warning (983 kB).

## Phase 6 follow-up

Chrome rendered the acoustic, wildlife and research views with the prepared pilot. [Open-set v2](OPEN_SET_RECOGNITION.md) retained one of three known cases but only two of six local holdouts. Keep the original production decision path. The scored subset is small and previously observed. The [export-backed review](ADAPTION_AI_INTEGRATION.md) documents real audio and synthetic Ghost outcomes separately.
