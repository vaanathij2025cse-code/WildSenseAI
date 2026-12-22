# Scientific Reasoning Copilot Methodology (Phase 4)

## 1. Architecture & Offline Fallback

The **Scientific Investigation Copilot** (`backend/services/scientific_reasoning_service.py`) transforms structured BioNovel outputs (`DiscoveryAnalysisResponse`) into grounded explanations, contradiction analyses, uncertainty explanations, and investigation guidance:

- **Adaption-Enhanced Mode (`adaption_enhanced_retrieval`)**: Activated only when a validated Adaption artifact exists at `datasets/adaption_reasoning/adapted_validated.jsonl`. Retrieves top-$k$ matching records by `decision_category`, modality overlap, and evidence token similarity.
- **Local Baseline Fallback (`local_baseline`)**: Operates fully offline when no Adaption artifact is available, using deterministic evidence assembly plus retrieval over the validated local development corpus (`datasets/adaption_reasoning/reasoning_dev.jsonl`).

**Strict Guarantees**:
- The copilot is explicitly identified as **retrieval-based grounding**, never as a fine-tuned language model.
- `preserved_decision_category` always equals the authoritative `BioNovelOpenSetEngine` decision.
- Retrieval never copies foreign taxonomic species names from another scenario into the current observation's explanation.

---

## 2. Reasoning Dataset & Leakage Prevention

Generated deterministically by `scripts/prepare_adaption_dataset.py`:
- **Development Set (`reasoning_dev.jsonl` / `reasoning_adaption_upload.jsonl`)**: Combines real BioNovel inference outputs from `split == "reference"` with explicitly labelled synthetic boundary scenarios covering all 20 required scenarios (`known_species_audio`, `high_conf_conflict_intra`, `bio_reference_novelty`, `env_rain_wind`, `env_artefact_machinery`, `env_artefact_blank_frame`, `signal_silence`, `missing_reference_index`, `unsupported_taxonomic_specificity`, `family_level_taxonomy`, `multiple_candidate_species`, `missing_audio_modality`, `missing_visual_modality`, `missing_ecological_metadata`, `conflicting_multimodal`, `unrelated_image_audio_captures`, `low_quality_recording`, `overlapping_vocalizations`, `blurred_obstructed_image`, `unusual_ecological_occurrence`, `repeated_unfamiliar_biology`).
- **Independent Evaluation Set (`reasoning_eval.jsonl`)**: Combines real BioNovel inference outputs from `split == "calibration"` with strictly disjoint synthetic evaluation `scenario_group`s. Never uploaded to Adaption.
- **Frozen Phase 3 Test Isolation**: The 13-record Phase 3 `test` split (including held-out *Equus quagga*) is never read, referenced, or leaked into either `reasoning_dev.jsonl` or `reasoning_eval.jsonl`.

---

## 3. Before-and-After Evaluation Methodology

Evaluated by `ScientificReasoningService.run_evaluation()` and saved to `evaluation/results/adaption_evaluation.json`:
- **Metrics**: `structured_output_validity_rate`, `category_consistency_rate`, `evidence_grounding_rate`, `unsupported_claim_rate`, `contradiction_handling_rate`, `uncertainty_completeness_rate`, `investigation_relevance_rate`, `retrieval_coverage_rate`, and `duplicate_rate`.
- **Honest Reporting**: Automated validators verify schema compliance, decision preservation, and evidence grounding; they do not establish biological accuracy. Until a real Adaption optimization artifact is imported, `adaption_enhanced_metrics.status` is explicitly reported as `not_evaluated`.
