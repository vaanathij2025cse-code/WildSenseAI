# WildSense AI — Model & Sample Data Provenance Inventory

The twelve sizes and SHA-256 digests below were checked against the official files in Phase 2B. Historical performance estimates and sample references are separate from [measured pilot results](RUNTIME_VERIFICATION.md).

---

## 1. Pretrained AI Models (`models/`)

### 1.1 YOLO11n (`Ultralytics`)
- **Model Name / Version:** `yolo11n` (`models/yolo11n.pt`)
- **Source:** Ultralytics YOLO11 official release
- **Local Path:** `models/yolo11n.pt`
- **File Size:** `5,613,764` bytes
- **SHA-256:** `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- **License:** Ultralytics code & weights are **AGPL-3.0** (commercial closed-source distribution requires an Ultralytics Enterprise license).
- **Input / Output:** BGR/RGB images (`imgsz=640`) or sampled video frames → `80` COCO object labels (`bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`, `person`, `car`, `truck`, etc.), normalized boxes, `species=None`.
- **CPU Performance & Limits:** Fast (`~50–150 ms`/image on CPU); cannot distinguish wild species outside its 80 COCO classes.

### 1.2 MegaDetector v5a & Google SpeciesNet v4.0.3a
- **Repository:** `https://github.com/google/cameratrapai` (`speciesnet==5.0.6`)
- **Environment:** Isolated `.venv_speciesnet` persistent offline JSON-lines worker (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)
- **Licenses:**
  - **SpeciesNet code & classifier weights (`v4.0.3a`):** **Apache License 2.0**
  - **MegaDetector v5a weights (`md_v5a.0.1.pt`):** **MIT License** (`https://github.com/agentmorris/MegaDetector`)
- **Downloaded Files (`models/speciesnet/`):**

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `always_crop_99710272_22x8_v12_epoch_00148.pt` (SpeciesNet v4.0.3a) | 224,393,837 | `d099632044e92a0446869e06e5eb282e24706d5266b4acf5b42f5f23e2b50ade` |
| `https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt` (MegaDetector v5a) | 280,767,041 | `fe3e90e4b1955821ab7c1f88b446dc0c8cb25e109fdd1872916a55305294a5ef` |
| `geofence_release.20260609.json` | 6,264,811 | `27a88e932e411f73a4937c935fe36cf61a9060a1c488f4c69ade3f19eb8507d1` |
| `taxonomy_release.20260609.txt` | 357,417 | `4bd5d1a85a63857f557d487c5d86c0911173c59b34977ebc0ee909484ce277f2` |
| `always_crop_99710272_22x8_v12_epoch_00148.labels.20260609.txt` | 255,693 | `e0c41415d9b29dfd6d2e2494205d1197d28595cc6f69cb129495f9827155547e` |
| `info.json` | 410 | `037133d121d48a5cd53884cdee01374564f32e2cc6f1375ffb39a9bc1cf6000a` |

- **Input / Output:** Full RGB image + optional ISO Alpha-3 country / lat-lon geofence → `animal`/`human`/`vehicle` boxes + 7-level taxonomy (`species`, `genus`, `family`, `order`, `class`, or `blank`/`no cv result`).
- **CPU Performance & Limits:** Higher latency (`~2–6 s`/image on CPU); family/class rollups are marked non-species until human verification.

### 1.3 Google YAMNet (`ai-edge-litert`)
- **Model Name / Version:** `yamnet-tflite` (AudioSet 521)
- **Source:** TensorFlow Hub / Kaggle (`yamnet/tflite/1`) + TensorFlow Models Research class map
- **Licenses:** **Apache License 2.0** (Google / TensorFlow Models)
- **Downloaded Files (`models/yamnet/`):**

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `yamnet.tflite` | 16,096,668 | `141fba1cdaae842c816f28edc4937e8b4f0af4c8df21862ccc6b52dc567993c3` |
| `yamnet_class_map.csv` | 14,096 | `cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2` |

- **Input / Output:** `16,000 Hz` mono `float32` (`0.96 s` windows / `0.48 s` hop) → `521` AudioSet event classes (`species=None`) + `1024`-D embeddings.
- **CPU Performance & Limits:** Very fast (`~20–120 ms`); AudioSet labels are general sound categories, not wildlife species.

### 1.4 BirdNET V2.4 (`ai-edge-litert`)
- **Model Name / Version:** `birdnet-v2.4` (Zenodo `DOI: 10.5281/zenodo.15050749`)
- **Source:** `https://zenodo.org/records/15050749/files/BirdNET_v2.4_tflite.zip`
- **Licenses (STRICT SEPARATION):**
  - **Code (`birdnet-team/BirdNET-Analyzer` & `birdnet`):** **MIT License**
  - **Pretrained weights** — the [Zenodo record](https://zenodo.org/records/15050749) metadata lists CC BY-NC 4.0. This repository previously recorded CC BY-NC-SA 4.0. Keep noncommercial use and attribution, retain the more restrictive share-alike notice pending clarification and verify terms with the authors before redistribution. The archive MD5 matched the published `c13f7fd28a5f7a3b092cd993087f93f7`. The meta-model SHA-256 below was recalculated from the verified original archive.
- **Downloaded Files (`models/birdnet/`):**

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `audio-model.tflite` | 51,726,412 | `55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c` |
| `meta-model.tflite` | 29,526,096 | `33aea6d21cc887d2414e9596d2531a480a3e5f4770c22aa257f217fb757d4653` |
| `en_us.txt` | 259,740 | `b50b77b7c3dfe40cd637e8cccdca0173a0a4ddee8867b830ff3c1a566f477f16` |

- **Input / Output:** `48,000 Hz` mono `float32` in `3.0 s` (`144,000`-sample) windows → `6,522` classes (`6,421` birds, ~`90` other vocal fauna, `11` non-species classes explicitly masked from `species`), plus optional `[lat, lon, week]` seasonal occurrence filtering.
- **CPU Performance & Limits:** `~165–280 ms` for 3–6s clips, `~2.0–2.8 s` for 1–2 min clips; repeated window detections indicate call frequency, not animal abundance.

---

## 2. Licensed Sample Media Attribution (`sample_inputs/`)

- **Wildlife Images (`sample_inputs/wildlife/` — Wikimedia Commons):**
  - `asian_elephant.jpg` (*Elephas maximus*, **CC BY-SA 4.0**), `bengal_tiger.jpg` (*Panthera tigris tigris*, **CC BY-SA 4.0**), `indian_leopard.jpg` (*Panthera pardus fusca*, **CC BY 4.0**), `nilgiri_tahr.jpg` (*Nilgiritragus hylocrius*, **CC BY-SA 3.0**), `chital_deer.jpg` (*Axis axis*, **CC BY-SA 4.0**), `bonnet_macaque.jpg` (*Macaca radiata*, **CC BY-SA 4.0**). Restore the local attribution file `sample_inputs/wildlife/ATTRIBUTION.md`.
- **Environmental Audio (`sample_inputs/audio/` — ESC-50 / Freesound):**
  - `bird_chirping.wav` (**CC BY 3.0**), `frog_call.wav` (**CC BY 3.0**), `rain_environment.wav` (**CC0**), `dog_bark.wav` (**CC0**). Restore the local attribution file `sample_inputs/audio/ATTRIBUTION.md`.
- **Indian Avian Recordings (`sample_inputs/birdnet/` — Wikimedia Commons / Xeno-canto):**
  - `asian_koel.flac` (*Eudynamys scolopaceus*, **CC BY-SA 4.0**), `common_myna.mp3` (*Acridotheres tristis*, XC508591, **CC BY-SA 4.0**), `red_whiskered_bulbul.mp3` (*Pycnonotus jocosus*, XC538779, **CC BY-SA 4.0**), `indian_peafowl.wav` (*Pavo cristatus*, **CC BY-SA 3.0**). Restore the local attribution file `sample_inputs/birdnet/ATTRIBUTION.md`.
