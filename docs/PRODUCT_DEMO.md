# WildSense AI local demonstration

Run in PowerShell on the restored Windows workstation.

```powershell
Set-Location E:\WildlifeAI\WildSenseAI
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [Overview](http://127.0.0.1:8000/). The FastAPI server serves the built frontend and its API. Keep the demonstration on localhost. The availability check looks for local assets. A successful inference provides stronger evidence than file presence.

## Suggested walkthrough

1. Start at **Explore Demo**. Select the camera-trap image and run Fast Mode. Review the crop-based matches alongside the annotated detection. Nearest images can share habitat or light conditions while showing different animals. For species-level candidates choose Wildlife Discovery or Deep Analysis before running. SpeciesNet startup on CPU can take several minutes.
2. Reset and select the peafowl call or rain recording. Run the selected mode. Click the spectrogram to seek. Inspect acoustic windows and listen to individual references. The 128-dimensional masked representation and 1,024-dimensional YAMNet vectors have separate neighbors. Click **Generate recommendations** to inspect qualifying examples or the rule fallback.
3. Try an unfamiliar image. The zebra is a local reference holdout. A pretrained model may recognize it. The prepared groups under Wildlife Discovery and Acoustic Laboratory are exploratory benchmark views. The live workflow never assigns a new upload to a frozen cluster.
4. Open Ghost Population. Compare the SOUTH observed and expected richness changes. The SITE-113 / SP07 example is in CENTRAL. Follow W0 through W3 and request guidance. BLIND estimates lack reference outcomes. The Field Verification tab shows the official 30-unit plan and allows exploratory comparisons.
5. Open AI Research Assistant. Review the fixed evaluation, synthetic import receipt, rejection reasons and investigation method comparison. A recommendation match measures adherence to an automated method rubric. It cannot establish biological or ecological accuracy.

## Data handling

The unified analyser accepts image, audio and video through the existing local workflows. Without shared-session confirmation it processes files separately. Replace a file to clear the confirmation. Capture details should be entered separately when observations have different metadata. Demo selection clears other files and disables saving. Existing annotated output generation is independent of observation saving.

The new POST endpoints under /api/v1/discovery/query/image and /api/v1/discovery/query/audio accept a single multipart file named file. The upload is closed after a bounded read. Limits are 24 MiB and 24 million pixels for JPEG or PNG and 64 MiB for WAV, MP3 or FLAC. Reference audio comparisons analyze up to 30 seconds at 16 kHz. The existing video flow has a 100 MiB picker limit. Search excludes byte-identical reference files. Re-encoding can still produce near duplicates. A whole-frame comparison is labelled when no animal crop is available. The index and trained weights remain read-only.

Download observation JSON or CSV, or use browser print on the result. The compact reports omit raw media, absolute source paths, embedding vectors and location fields. Disable browser page headers and footers when sharing printed output. Separately review any historic archive export before sharing.

## Verification

```powershell
Set-Location E:\WildlifeAI\WildSenseAI
.\.venv\Scripts\python.exe -m pytest tests -q
Push-Location frontend
.\node_modules\.bin\tsc.cmd --noEmit
npm.cmd run build
Pop-Location
.\.venv\Scripts\python.exe scripts\check_product.py
```

Chrome verification uses the installed Chrome executable, a temporary profile, a fresh SQLite archive and port 18094. Set CHROME_PATH for a different local Chrome installation. The browser test uses the websockets Python package. Screenshots are written to outputs/phase7 and stay local. The empty demonstration archive explains the zero history counts in the overview screenshot. The optional full reference rebuild is documented in [Discovery Intelligence](DISCOVERY_INTELLIGENCE.md) and is unnecessary on the prepared machine.

Deployment requires the private pilot media, prepared index and checkpoint, pretrained weights and separate SpeciesNet environment, synthetic survey artifacts, original Adaption export and local receipt. Build frontend/dist after cloning. Frozen production decisions, ecological reports and the benchmark limitations remain as documented in [the scientific audit](PHASE_5_GAP_AUDIT.md).
