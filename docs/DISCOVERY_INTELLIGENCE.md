# Offline discovery laboratory

Restore the private pilot, frozen split, local weights, SpeciesNet environment and the original Adaption export as described in the project setup. Run from the repository root.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts\prepare_discovery_intelligence.py --threads 2 --epochs 12
& $py scripts\audit_adaption_claims.py
& $py scripts\prepare_adaption_dataset.py --confirm-adaption
& $py scripts\discovery_advice.py
& $py scripts\demo_adaption.py --ghost SITE-113 SP07
& $py -m pytest tests -q
Push-Location frontend
.\node_modules\.bin\tsc.cmd --noEmit
npm.cmd run build
Pop-Location
& $py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Only confirm a verified team export. Advice replay needs the Ghost artifacts and the prepared pilot. The server never fits an encoder. Visit /acoustic, /wildlife and /research. Select points or filter groups, inspect nearest references, click a spectrogram location to seek, and compare synthetic advice against the original evidence.

## Representations and retrieval

The pilot uses supervised YOLO11n layer 9 pooled features (256 dimensions), YAMNet (1024) and [masked reconstruction](SELF_SUPERVISED_LEARNING.md) (128). Image inference uses the top eligible animal crop at least 16 pixels on each side or the whole RGB frame. YOLO preprocessing uses a 416 pixel target. Unit-normalized vectors stay in distinct spaces. The private NPZ is keyed by sample ID. Exact duplicate hash checks precede extraction. Only labelled image references enter the visual search. Self matches are excluded. [Visual retrieval](../evaluation/results/discovery_visual.json) returned the correct taxon at ranks 3, 1 and 1 on three known queries (Recall@1 2/3, Recall@3 3/3, MRR 0.778). Background and site similarity can confound these scores.

## Group interpretation

[Cosine DBSCAN](../evaluation/results/discovery_clusters.json) uses two minimum samples, audio radius .35 and image radius one minus median development neighbor similarity. Each modality has four groups, with 3 acoustic and 4 visual outliers. All observations participate, including references and test media, for descriptive exploration only. PCA axes show the first two components. Neither clusters nor PCA feed classification or training. The representative maximizes mean within-group similarity. Rank adds up to three additional source groups and the count of locally unfamiliar decisions, then subtracts one for each observation with warnings. The ranking is a review heuristic. Repeated group IDs and near duplicates cannot establish independent individuals.

## Local API

Under /api/v1/discovery use GET representation-status, clusters?kind=audio or image, robustness, evaluation, and pilot-media/{sample_id}. POST acoustic-similarity or visual-similarity with JSON containing sample_id and optional k (1 to 12). Search covers prepared pilot queries. Arbitrary uploads continue through the existing analyzers. The status and cached indexes depend on local artifacts. Keep this pilot service on localhost. See [recognition](OPEN_SET_RECOGNITION.md) and [robustness](ROBUSTNESS_EVALUATION.md) before interpreting results.
