# WildSense AI — Live Demonstration Guide

All demonstrations below run **100% offline** on Windows CPU using locally stored model weights (`models/`) and licensed open sample media (`sample_inputs/`). Never fabricate model outputs or claim synthetic combinations represent the same physical wildlife event.

---

## Demo A — Computer Vision (`bengal_tiger.jpg`)

**Objective:** Show why generic COCO object detectors fail on wildlife and why MegaDetector + SpeciesNet are essential.

1. Navigate to **`/wildlife`** (`Wildlife Discovery`).
2. Click **Use Licensed Sample** → select **`bengal_tiger.jpg`** (*Panthera tigris tigris*, CC BY-SA 4.0).
3. Ensure **Compare alongside YOLO11n COCO** is checked (optional: enter ISO code `IND` or leave global).
4. Click **Identify Wildlife**.
5. **What to highlight:**
   - **YOLO11n (`80` COCO classes):** Has no `tiger` class — typically either misses the tiger or misclassifies it as a coarse COCO proxy (`cat` or `dog`) with `species=null`.
   - **MegaDetector v5a + SpeciesNet v4.0.3a:** Detects `animal` bounding box and classifies at species rank (`Panthera tigris` / tiger) with ranked top-k candidates and taxonomic rank badge (`species`).

---

## Demo B — Acoustic Intelligence (`indian_peafowl.wav`)

**Objective:** Contrast broad AudioSet sound categories (YAMNet) with taxonomic bird species identification (BirdNET V2.4).

1. Navigate to **`/acoustic`** (`Acoustic Laboratory`).
2. Click **Use Licensed Sample** → select **`indian_peafowl.wav`** (*Pavo cristatus*, CC BY-SA 3.0).
3. Observe the locally decoded Web Audio PCM waveform player (click anywhere on the waveform to seek and play).
4. Select **Combined (YAMNet + BirdNET V2.4)**, set threshold `0.20`, optionally enter Western Ghats coordinates (`11.4`, `76.7`), and click **Analyze Audio**.
5. **What to highlight:**
   - **YAMNet (`16 kHz`, `0.96 s`/`0.48 s` windows):** Emits broad classes (`Animal`, `Fowl`, `Livestock, farm animals, working animals`) with `species=null` and pools a `1024`-D embedding.
   - **BirdNET V2.4 (`48 kHz`, `3.0 s` windows):** Emits timestamped binomial species predictions (*Pavo cristatus* / Indian Peafowl) and seasonal geographic plausibility via `meta-model.tflite`.
   - Remind judges that repeated detection windows reflect **vocal call frequency**, never individual bird counts.

---

## Demo C — Multimodal Evidence Fusion (`bird_sample.jpg` + `bird_chirping.wav`)

> **Important Transparency Note:** `bird_sample.jpg` and `bird_chirping.wav` are **two separate licensed media files combined into a synthetic demonstration session** — never claim they were recorded simultaneously in nature.

1. Navigate to **`/analyze`** (`Multimodal Analyzer`).
2. Upload **`bird_sample.jpg`** (image) and **`bird_chirping.wav`** (audio).
3. **Run 1 — Without shared-session or matching timestamp confirmation:**
   - Leave `Confirm shared observation session` **unchecked** and timestamps blank.
   - Run **Fast Mode** (or **Deep Analysis Mode**).
   - **Expected behavior:** The fusion engine refuses to invent temporal/spatial agreement and keeps them as separate `visual_only` and `acoustic_only` observations with an explicit missing-metadata warning.
4. **Run 2 — Explicit shared-session confirmation:**
   - Set matching `Sensor Zone` (`wetland-north`), matching capture timestamps, or check **Confirm shared observation session**.
   - Re-run analysis.
   - **Expected behavior:** Produces a unified **`corroborating`** observation linking visual `bird` (`yolo11n`) with acoustic `Bird` (`yamnet-tflite`) and transparent separate model confidence scores + reasoning summary.

---

## Demo D — Advanced ML (`YAMNet 1024-D` Similarity, Clustering & Anomaly Baseline)

1. In **`/acoustic`** (or via **`/analyze`** Deep Mode), analyze 4–8 sample audio files (`bird_chirping.wav`, `red_whiskered_bulbul.mp3`, `asian_koel.flac`, `common_myna.mp3`, `indian_peafowl.wav`, `frog_call.wav`, `dog_bark.wav`, `rain_environment.wav`) with **Save observations & store 1024-D YAMNet embedding** checked.
2. Navigate to **`/anomalies`** (`Anomaly Explorer`).
3. **Similarity Retrieval:** Pick `bird_chirping.wav` and click **Search Neighbors** → returns genuine cosine similarity matches (`red_whiskered_bulbul.mp3`, `asian_koel.flac`, etc.).
4. **Unsupervised Clustering & Separate PCA:** Adjust `eps` (`0.35` or `0.50`) and `min_samples=2`, then click **Run DBSCAN + PCA** → displays normalized high-D cosine clusters (`cluster_id`), outlier/noise points (`-1`, red), representative centroids, and a strictly separate 2D PCA scatter plot. Clusters never invent species names automatically.
5. **Anomaly Baseline Governance:**
   - Trying to train a baseline with `< 12` recordings returns an explicit **`insufficient_baseline`** status (no weak model is persisted).
   - Only when `>= 12` reference embeddings are available does `IsolationForest` train and mark the baseline explicitly as **`demonstration_only: true`** (`< 30` reference clips), scoring statistical distance without claiming poaching or new species.

---

## Demo E — Decision Intelligence, Alert Lifecycle & Human Verification

1. Analyze **`indian_peafowl.wav`** with **Save observations & evaluate rules** checked in zone `wetland-north`.
2. Navigate to **`/alerts`** (`Alerts & Verification`).
3. Inspect triggered local rules (`bio_species_of_interest`, `bio_first_species_in_zone`, `hwi_monitored_zone_wildlife`) with their matched conditions and recommended actions.
4. Enter a local reviewer tag, click **Acknowledge** on an alert, then review an observation → **Confirm** or correct taxonomy → original raw model prediction remains immutable under `/observations` detail view while verified metrics update live on **`/`** (`Overview Dashboard`).
