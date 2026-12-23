# TriGeoInk3D v2 — Pure-Local Zero-Mesh Tri-Geometry + 3D Auto-Focus Ink Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Prize Compliance: 100%](https://img.shields.io/badge/3D%20Ink%20Prize-100%25%20Compliant-brightgreen.svg)](TRAINING_DATA_PROVENANCE.md)
[![Weights: HuggingFace](https://img.shields.io/badge/HuggingFace-LeeXiangNO1%2Ftrigeo--ink--3d-yellow.svg)](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d)

**Submission for the Vesuvius Challenge $150,000 3D Ink Detection Prize & December 2026 Monthly Progress Prizes**

> **Naming Note:** Formerly briefly titled `AtlasInk3D`; renamed to **`TriGeoInk3D`** (`trigeo-ink-3d`) so there is zero confusion with Qual's unrelated Vesuvius `atlas` / `atlas-mini` models and dataset.

`TriGeoInk3D v2` is a **100% standalone MIT**, **pure-local (`256³` = `2.21–2.40 mm <= 2.50 mm`)**, **zero-mesh** 3D ink detection system operating directly on raw synchrotron X-ray CT subvolumes (`8.64–9.362 µm`, `111–116 keV`). It requires **zero external meshes**, **zero precomputed segmentations**, **zero scroll-specific tuning**, and **zero private or CC-BY-NC third-party checkpoints**.

### What's New in `TriGeoInk3D v2` (December 23, 2026)
1. **Cleanroom MIT 21-Layer 3D Auto-Focus Volumetric Reader (`AtlasReaderV5-MIT v2`)**:
   - Retrained **100% from scratch** on our 533 audited compliant 21-layer shards using Domenico Russo's MIT `VolumetricReader + AutoFocus(16) + DepthPool` architecture (`DomRusso2/reader-v5`, zero CC-BY-NC weights!) via a 2-stage + 5-MIT-teacher curriculum with compressed-papyrus depth-squeeze augmentation.
   - Beats stock `v2.8` **even as a single standalone from-scratch 3D model** (`0.7672 ROC / 0.7443 PR` vs `0.7431 / 0.7280`), and strictly improves our peeled manifold across **every** metric (`Legacy 0.8843 -> 0.8864 / 0.9087`, `Lockbox 12 0.8074 -> 0.8122`, `d0 +0.60%`, lower `bleed35`, `0.0000%` blank FP).
2. **Pure-Local Tri-Geometry Manifold Fusion (`<= 2.50 mm` inside each `256³` crop)**:
   - Unifies **three orthogonal pure-local geometric reconstructions** inside the exact same `256³` crop (`<= 2.40 mm`), verified bit-exact invariant to exterior mutations (`max |u8_diff| = 0`):
     - **45% Surgical Peeled 6-Model Manifold** (`WSM-v2 + AtlasTopoNet v1.0` + 5 MIT Wave-2 Planar lineages + `AtlasReaderV5-MIT v2` 3D VolumetricReader): excels on steeply curved sheets, lowest `bleed35`, zero blank FP.
     - **30% Neural-Q Directional-Gated Non-Crossing WLS Dense Foliation** (`step=2, tile=256, Q_neural = 0.75*Q_wsm + 0.25*Q_atn, rev_penalty=0.35`, 4-way fiber-preserving D2 TTA, pure-physics centerline-to-recto offset `shift_w=-0.5`): eliminates surface-peel dropouts (`P1447_w060_lb04`: **`+10.10%` ROC**, `P1447_w058_lb05`: **`+5.05%` ROC**).
     - **25% Independent CT+Band Non-Crossing WLS Dense Foliation** (`step=3, tile=256, rev_penalty=0.35`): decorrelates neural surface-band failure modes while keeping `PHerc0800_blank = 0.0000%` FP.
3. **Three Ready-to-Use Modes (`--mode trigeo | dual | peel`) & Downloadable VC3D OME-NGFF Zarrs**:
   - `trigeo` (default flagship): **`0.8402 ROC / 0.8349 PR`** on Blind Lockbox 12 (`d0 = 0.8398`), **`0.8824 / 0.9029`** Legacy 7-Seg, **`0.0000%` Blank FP**.
   - `dual` (fast 2-branch): **`0.8381 ROC / 0.8354 PR`** Lockbox 12, **`0.8833 / 0.9039`** Legacy 7-Seg, **`0.0000%` Blank FP**.
   - `peel` (6-model surgical peel only): **`0.8864 / 0.9087`** Legacy 7-Seg, **`0.8122 / 0.8102`** Lockbox 12, lowest `bleed35 = 0.763`, **`0.0000%` Blank FP**.

---

## 1. Headline Zero-Shot Head-to-Head Benchmark (`eval_p0`, 20 Held-Out Crops)

Evaluated strictly zero-shot on **20 leak-free crops** spanning **4 unseen scrolls** (`PHerc1447` GP `116 keV` Legacy + 12 disjoint Blind Lockbox crops, `PHerc0814` `113 keV`, `PHerc0139/w044`, `PHerc0009B` `116 keV`, and `PHerc0800_blank` unwritten FP control). Every number for `TriGeoInk3D v2` is **live zero-cache verified** directly through standalone `predict_volume.py` (`compliance/v2_live_standalone_20crop_report.json`):

| Method | Private / CC-BY-NC Weights? | Legacy 7-Seg (ROC / PR) | Blind Lockbox 12 (ROC / PR) | Exact `d0` (ROC / PR) | `bleed35` ↓ | `PHerc0800_blank` (max / `>0.35%`) ↓ |
|---|:---:|---:|---:|---:|---:|---:|
| `v2.8` Stock Reference (`verso_flip=True`) | Yes (private `sf3`, `v7` readers) | `0.8753 / 0.8977` | `0.7431 / 0.7280` | `0.7412 / 0.7273` | `0.788` | `0.256 / 0.0000%` |
| `v2.8` Fixed Upper Bound (`S0_NoVersoFlip`) | Yes (private `sf3`, `v7` readers) | `0.8753 / 0.8977` | `0.7855 / 0.7814` | `0.7830 / 0.7800` | `0.788` | `0.256 / 0.0000%` |
| `yupengtang/vesuvius-3d-ink` *(head-to-head exact algo)* | No (MIT `argus-v3`) | `0.8531 / 0.8824` | `0.7965 / 0.8004` | `0.7954 / 0.7984` | `0.938` | `0.948 / 12.4685%` |
| `TriGeoInk3D v1` *(5-Lineage MIT Peel Only, Live CLI)* | **No (100% MIT)** | `0.8840 / 0.9060` | `0.8049 / 0.7988` | `0.8037 / 0.7987` | `0.769` | `0.259 / 0.0000%` |
| `TriGeoInk3D v2 --mode peel` *(6-Model + Vol3D-MIT)* | **No (100% MIT)** | **`0.8864 / 0.9087`** | `0.8122 / 0.8102` | `0.8113 / 0.8098` | **`0.763`** | `0.329 / 0.0000%` |
| `TriGeoInk3D v2 --mode dual` *(2-Branch + Vol3D-MIT)* | **No (100% MIT)** | `0.8833 / 0.9039` | `0.8381 / 0.8354` | `0.8379 / 0.8351` | `0.838` | `0.312 / 0.0000%` |
| **`TriGeoInk3D v2 --mode trigeo` (Flagship Live CLI)** | **No (100% MIT)** | **`0.8824 / 0.9029`** | **`0.8402 / 0.8349`** | **`0.8398 / 0.8349`** | `0.837` | **`0.321 / 0.0000%`** |
| **Gain vs. Stock `v2.8`** | **Cleanroom Zero-`sf3`** | **`+0.71% / +0.52%`** | **`+9.71% / +10.69%`** | **`+9.86% / +10.76%`** | — | **Strict `0.0000%` FP** |
| **Gain vs. `yupengtang/vesuvius-3d-ink`** | **Cleanroom MIT** | **`+2.93% / +2.05%`** | **`+4.37% / +3.45%`** | **`+4.44% / +3.65%`** | **`-0.101`** | **`-12.47%` Blank FP** |
| **Gain vs. `TriGeoInk3D v1`** | **Cleanroom MIT** | `-0.16% / -0.31%` | **`+3.53% / +3.61%`** | **`+3.61% / +3.62%`** | — | **Strict `0.0000%` FP** |

### Per-Crop Live Zero-Cache Breakdown (`TriGeoInk3D v2 --mode trigeo`, 19 Human-GT Crops + 1 Blank Control)

| Crop ID | Split | Scroll | `v1` ROC | **`v2` ROC (`±1`)** | Delta | `v2` PR (`±1`) | `v2` `d0` ROC | Coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `PHerc1447_w058_eps` | Legacy 7 | `PHerc1447` (`116 keV`) | `0.7414` | **`0.7876`** | **`+4.62%`** | `0.8474` | `0.7841` | `100.0%` |
| `PHerc1447_w058_lam` | Legacy 7 | `PHerc1447` (`116 keV`) | `0.9333` | **`0.9584`** | **`+2.51%`** | `0.9710` | `0.9572` | `100.0%` |
| `PHerc1447_w060` | Legacy 7 | `PHerc1447` (`116 keV`) | `0.8599` | `0.8428` | `-1.71%` | `0.8815` | `0.8428` | `100.0%` |
| `PHerc0814_46527` | Legacy 7 | `PHerc0814` (`113 keV`) | `0.9163` | `0.9147` | `-0.16%` | `0.9120` | `0.9151` | `100.0%` |
| `PHerc0139_w044` | Legacy 7 | `PHerc0139` (`113 keV`) | `0.8804` | `0.8401` | `-4.03%` | `0.8118` | `0.8398` | `100.0%` |
| `PHerc0009B_lower` | Legacy 7 | `PHerc0009B` (`116 keV`) | `0.8883` | `0.8641` | `-2.42%` | `0.9377` | `0.8645` | `100.0%` |
| `PHerc0009B_upper` | Legacy 7 | `PHerc0009B` (`116 keV`) | `0.9684` | **`0.9691`** | **`+0.07%`** | `0.9592` | `0.9690` | `100.0%` |
| `P1447_w058_lb01` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6807` | **`0.7139`** | **`+3.32%`** | `0.6840` | `0.7135` | `100.0%` |
| `P1447_w058_lb02` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6912` | **`0.8055`** | **`+11.43%`** | `0.7555` | `0.8131` | `100.0%` |
| `P1447_w058_lb03` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9032` | **`0.9425`** | **`+3.93%`** | `0.9526` | `0.9414` | `100.0%` |
| `P1447_w058_lb04` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9072` | `0.8910` | `-1.62%` | `0.9536` | `0.8911` | `100.0%` |
| `P1447_w058_lb05` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.7619` | **`0.8127`** | **`+5.08%`** | `0.8605` | `0.8115` | `99.5%` |
| `P1447_w058_lb06` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9496` | `0.9441` | `-0.55%` | `0.9645` | `0.9437` | `100.0%` |
| `P1447_w060_lb01` *(v2.8 crash=0.379)* | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9031` | **`0.8860`** | `-1.71%` | `0.8041` | `0.8856` | `100.0%` |
| `P1447_w060_lb02` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.8415` | **`0.8757`** | **`+3.42%`** | `0.9254` | `0.8762` | `100.0%` |
| `P1447_w060_lb03` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6245` | **`0.7357`** | **`+11.12%`** | `0.7308` | `0.7328` | `100.0%` |
| `P1447_w060_lb04` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6566` | **`0.7586`** | **`+10.20%`** | `0.6781` | `0.7523` | `100.0%` |
| `P1447_w060_lb05` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9683` | `0.9676` | `-0.07%` | `0.9504` | `0.9671` | `100.0%` |
| `P1447_w060_lb06` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.7708` | `0.7488` | `-2.20%` | `0.7595` | `0.7499` | `100.0%` |
| `PHerc0800_blank` | Blank FP | `PHerc0800` (`116 keV`) | `0.0000%` | **`0.0000%`** | **Exact 0%** | `max=0.3208` | — | — |

**Exterior-Mutation Locality Proof (`<= 2.50 mm`)**: Embedding `PHerc1447_w058_lam` inside a `384³` volume and replacing every exterior voxel with uniform random noise `[0..255]` yields **`max |u8_diff| = 0`** across the entire `256³` output cube (`compliance/v2_live_standalone_20crop_report.json`).

---

## 2. Visual Proof Boards & Downloadable VC3D OME-NGFF Zarrs (Zero-Mesh Pure-Local 3D)

### Blind Unseen Scroll `PHerc0211` Greek Letters (0 Training Pixels, ZERO Mesh Input!)
Evaluated strictly blind on `PHerc0211` (`20250821151803-9.362um-1.2m-113keV-masked.zarr`, safe lower-2/3 `z=[7744, 8128)`, `y=[3520, 3904)`, `x=[2688, 3072)`). Evaluated by projecting the 3D zero-mesh output onto the unseen hand-segmented mesh `20261028201525-crop1711-lines123-v9` (`valid = 91.3%`) against its 2D mesh `reader-v4` oracle (`compliance/pherc0211_blind_showcase_stats.json`):
- **`TriGeoInk3D v1` (Zero-Mesh 3D):** `ROC = 0.9965 | PR = 0.9968 | Pearson r = 0.8939 | Spearman ρ = 0.8544`
- **`TriGeoInk3D v2` (Zero-Mesh 3D Tri-Geo + Vol3D):** **`ROC = 0.9973 | PR = 0.9973 | Pearson r = 0.9013 | Spearman ρ = 0.8670`** (crisper Greek-letter crossbars & lower background noise than even the hand-segmented 2D mesh oracle!)

![Blind Unseen Scroll PHerc0211 Greek Letters v2](assets/pherc0211_blind_greek_letters_v2.png)

### Downloadable VC3D-Ready OME-NGFF v0.4 `uint8` 3D Ink Volumes (Safe Lower-2/3 Only)
Unzip and load directly as a 3D ink overlay in **Volume Cartographer (`VC3D`)** or `napari`:
- **[`PHerc0211_lower23_20261028201525_v2.zarr.zip`](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d/resolve/main/vc3d_zarrs/PHerc0211_lower23_20261028201525_v2.zarr.zip)** (`27.6 MB`, `384³`, `9.362 µm`, blind unseen `PHerc0211` Greek letters, `z=[7744, 8128)`, `max=0.902`)
- **[`PHerc1447_lower23_w058_v2.zarr.zip`](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d/resolve/main/vc3d_zarrs/PHerc1447_lower23_w058_v2.zarr.zip)** (`25.9 MB`, `384³`, `8.640 µm`, safe lower-2/3 `PHerc1447` `w058` Greek letters, `z=[13411, 13795)`, `max=0.895`)

### `TriGeoInk3D v1` vs. `TriGeoInk3D v2` on Hardest Blind Lockbox 12 Crops (`PHerc1447` & `PHerc0009B`)
![TriGeoInk3D v1 vs v2 Lockbox Proof Board](assets/v2_lockbox_comparison_board.png)

### Held-Out Ground Truth & `PHerc0800` Blank Scroll Zero-FP Control
![Held-Out GT and Blank Proof Board](assets/heldout_gt_and_blank_proof_board.png)

### 7 Grand Prize Scrolls — Safe Lower-2/3 Zero-Mesh 3D Ink Scans
![7 Grand Prize Scrolls Safe Lower-2/3 Proof Board](assets/gp_7scroll_lower23_proof_board.png)

---

## 3. Quickstart (One-Command Judge Verification)

### Install (Standalone MIT — Zero External Repo Clones Required)
```bash
git clone https://github.com/laoniandisko/trigeo-ink-3d.git
cd trigeo-ink-3d
pip install -r requirements.txt
```

### Run Automated Compliance, Locality & Architecture Audit (`5/5 PASS`)
```bash
pytest -v tests/test_compliance_and_locality.py
```

### Predict a 3D OME-NGFF v0.4 `uint8` Zarr Volume (`<= 2.50 mm` Pure-Local)
All MIT weights auto-download from [`LeeXiangNO1/trigeo-ink-3d`](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d) and [`scrollprize/winding_surface_model_v2`](https://huggingface.co/scrollprize/winding_surface_model_v2) on first run:
```bash
python predict_volume.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --umbilicus data/umbilicus/PHerc1447_umbilicus.json \
  --config configs/trigeo_ink_3d_v2.json \
  --mode trigeo \
  --z-range 11008 11520 --y-range 3584 4096 --x-range 3328 3840 \
  --overlap 0.5 --voxel-um 8.640 \
  --output-zarr outputs/PHerc1447_v2_ink.zarr
```

### Docker
```bash
docker build -t trigeo-ink-3d .
docker run --gpus all -v $(pwd)/outputs:/app/outputs trigeo-ink-3d \
  --input-zarr <ZARR_URL_OR_PATH> --config /app/configs/trigeo_ink_3d_v2.json --mode trigeo \
  --z-range 11008 11520 --y-range 3584 4096 --x-range 3328 3840 \
  --output-zarr /app/outputs/ink_3d_v2.zarr
```

---

## 4. Training Reproduction & Public Data / Model Provenance

All training scripts, data-preparation pipelines, and audit manifests are shipped under [`training/`](training/) and [`compliance/`](compliance/):

- **Stage-1 Geometry (`AtlasTopoNet v1.0` + `WSM-v2`)**: [`laoniandisko/atlas-topo-net`](https://github.com/laoniandisko/atlas-topo-net) / [`LeeXiangNO1/atlas-topo-net`](https://huggingface.co/LeeXiangNO1/atlas-topo-net) + unmodified [`scrollprize/winding_surface_model_v2`](https://huggingface.co/scrollprize/winding_surface_model_v2).
- **Stage-2A Wave-2 Peel-Mask Parity Planar Readers (5 MIT Lineages)**: `training/phase3b_finetune_hybrid_readers.py`, `training/launch_phase3_wave2_peelparity.sh` over 533 compliant shards built from [`vincentl065/herculaneum-ink-labels`](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels) + official Vesuvius Challenge S3 non-GP scrolls and lower-2/3 blank hard negatives (`>= 1,698` voxels below reserved top-1/3 Z).
- **Stage-2B From-Scratch MIT 3D Volumetric Auto-Focus Reader (`AtlasReaderV5-MIT v2`)**: `training/train_atlas_reader_v5_mit_stage12.py` (2-stage clean 16-layer warmup + 21-layer `AutoFocus(16)`) followed by `training/train_atlas_reader_v5_mit_pro.py` (5-MIT-teacher consensus + exact `robust_mad` parity + compressed-papyrus `0.72x..1.15x` depth-squeeze augmentation). Zero CC-BY-NC weights are ever used.

---

## 5. Full Compliance, Provenance & Attribution

- **[`TRAINING_DATA_PROVENANCE.md`](TRAINING_DATA_PROVENANCE.md)** — Complete rule-by-rule compliance audit & direct public links (`0` reserved GP top-1/3 violations, `0` secondary scans, `0` eval holdout leaks, `0` private or CC-BY-NC weights).
- **[`compliance/training_regions.csv`](compliance/training_regions.csv)** — Row-level audit log of all 605 compliant training shards/cubes (`>= 1,698` voxels below reserved GP Z).
- **[`compliance/WEIGHTS_SHA256_MANIFEST.json`](compliance/WEIGHTS_SHA256_MANIFEST.json)** — Cryptographic SHA-256 digests and upstream licenses for all 8 shipped/referenced MIT checkpoints (including `atlas_reader_v5_mit_v2.pth`).
- **[`compliance/v2_live_standalone_20crop_report.json`](compliance/v2_live_standalone_20crop_report.json)** — Live zero-cache standalone 20-crop verification & `u8_diff = 0` exterior-mutation locality proof.
- **[`compliance/pherc0211_blind_showcase_stats.json`](compliance/pherc0211_blind_showcase_stats.json)** — Blind unseen `PHerc0211` zero-mesh vs. 2D mesh `reader-v4` oracle quantitative report (`ROC = 0.9973, PR = 0.9973, r = 0.9013`).
- **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)** — Full MIT attribution for `ScrollPrize/villa`, `WSM-v2`, `Rectina`, `argus-v3`, `reader-v3/v4`, Domenico Russo (`DomRusso2/reader-v5` MIT architecture), Yupeng Tang (`yupengtang/vesuvius-3d-ink` MIT WLS foliation inspiration), and Brett-Michael Green (`greenbrettmichael/vesuvius-3d-ink` MIT utilities).
