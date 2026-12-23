# Five minutes with WildSense AI

WildSense helps an observer decide what to investigate when a recording is unfamiliar or a species stops appearing in survey data. Without assets, open [the standalone results page](../public-demo/index.html) locally or use the [illustrated tour](../README.md#screenshots), [aggregate results](../evaluation/results/final_summary.json) and [case evidence](../evaluation/results/adaption_project_examples.json). Live analysis requires [restoration](ASSET_RESTORATION.md) in advance.

Install Python 3.11, uv and Node with npm, then [install dependencies and build](INSTALLATION.md). From the repository root in PowerShell run

```powershell
.\.venv\Scripts\python.exe scripts/check_readiness.py
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Run `python -m pytest tests -q -rs` to see asset skips, including historical bus, wildlife and audio fixtures. Use `python scripts/check_readiness.py --require-full` on a restored installation and `python scripts/check_product.py` with local Chrome. For a clean installation, check the separate home badges and open /saved-results. Analyse accepts local uploads without a pilot. The timed steps below require restored assets.

Start at http://127.0.0.1:8000/ and check http://127.0.0.1:8000/api/health. The server entry point is `backend/main.py`. All paths below use this server. Allow extra time for cold CPU inference.

| Time | What to do | What to check |
|---|---|---|
| 0–1 min | Open `/analyze#demo`. Use the camera trap or upload a permitted JPEG in Fast Mode. | Inspect the box and nearest crops. Background similarity can mislead. |
| 1–2 min | Reset and try rain or peafowl audio. Seek in the spectrogram. | Compare masked audio and YAMNet neighbors. Noise may obscure calls. |
| 2–3 min | Inspect the unfamiliar zebra example and prepared groups in `/wildlife` and `/acoustic`. | A reference holdout can still be familiar to a pretrained classifier. New files do not join the frozen groups. |
| 3–4 min | Visit `/ghost`. Compare SOUTH richness changes, then inspect CENTRAL SITE-113 SP07 across W0–W3. | Observed and adjusted trends diverge. The BLIND loss estimate needs field confirmation. |
| 4–5 min | Check `/ghost?tab=verification`, request guidance for the case and inspect `/research`. | Check 20 sites, 30 units, regional minimum two. Follow synthetic example IDs into methods. No match leaves rule guidance. |

For the independent command-line check run `.\.venv\Scripts\python.exe scripts/demo_adaption.py --ghost SITE-113 SP07`. With both genuine Adaption exports restored (`1,064` indexed examples from `1,500` generated rows across `wildlife_eco_intelligence.jsonl` and `wildsense_rare_ecological_scenarios.jsonl`), inspect the returned example IDs and fallback reason. A rule-only response is possible without a verified match. The two-export evaluation matched 26/32 eligible methods against 23/32 with rules and retrieved relevant top-three examples for 10/32. The historical first export alone matched 27/32 methods. See [FINAL_SUBMISSION.md](FINAL_SUBMISSION.md), [asset restoration](ASSET_RESTORATION.md) for the ZIP workflow, and [the comparison](../evaluation/results/adaption_dataset_comparison.json) / [evaluation](../evaluation/results/adaption_retrieval_evaluation.json) for the 34 fixed cases. Method coverage measures a rubric. The original pilot scored 8/12 four-way and 0/3 known. The experimental variant scored 6/12 and 1/3 known. No BLIND accuracy or confirmed field discoveries are available.
