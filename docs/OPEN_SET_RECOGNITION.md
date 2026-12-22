# Exploratory open-set comparison

The [original frozen run](../evaluation/results/open_set_evaluation.json) remains the primary report. Its three known-image failures involved weak signal, family-only taxonomy without visual similarity, and conflicting predictions. The [YOLO-only experiment](../evaluation/results/discovery_yolo_ablation.json) scored 2/12. The [combined pilot](../evaluation/results/discovery_recognition.json) uses independently cached SpeciesNet and MegaDetector outputs. This is a previously inspected benchmark. The experiment is separate from production.

| Scored outcomes | Original | Combined pilot |
|---|---:|---:|
| Known retained | 0/3 | 1/3 |
| Local holdout detected | 6/6 | 2/6 |
| Noise | 1/2 | 2/2 |
| Ambiguous | 1/1 | 1/1 |
| False known | 0/9 | 0/9 |
| Overall | 8/12 | 6/12 |
| Macro F1 across four target categories | 0.500 | 0.571 |

An unlabelled audio record stays in the output and outside the denominator. Insufficient evidence counts as a miss for labelled records. Known rejection was 2/3. No valid held-out acoustic species group exists. The six visually unfamiliar cases are one locally withheld taxon. They cannot estimate broad novelty recall. Do not replace the original workflow on the strength of the F1 change.

For each modality, the provisional similarity floor is the lower quartile of nearest reference similarity for leave-one-out references and calibration queries (image 0.8481, audio 0.6528). Test items never enter the pool. The classifier and detector cutoffs 0.70 and 0.45 are engineering guards without statistical calibration. High-confidence species outside the local index need corroborating detection or weak local visual support with strong classifier evidence. Multiple strong taxa cause abstention. Ranking compares the most confident wildlife detection against the YOLO crop, which may be a different animal. Generic YOLO labels can be misleading. Environmental similarity triggers a noise warning. The audio branch defers species decisions given inadequate reference coverage.
