# AtlasInk3D — Pure-Local Zero-Mesh 3D Ink Detection for Herculaneum Scrolls

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Prize Compliance: 100%](https://img.shields.io/badge/3D%20Ink%20Prize-100%25%20Compliant-brightgreen.svg)](TRAINING_DATA_PROVENANCE.md)
[![Weights: HuggingFace](https://img.shields.io/badge/HuggingFace-LeeXiangNO1%2Fatlas--ink--3d-yellow.svg)](https://huggingface.co/LeeXiangNO1/atlas-ink-3d)

**Submission for the Vesuvius Challenge $150,000 3D Ink Detection Prize**

`AtlasInk3D` is a **100% standalone MIT**, **pure-local (`256³` = `2.21–2.40 mm <= 2.50 mm`)**, **zero-mesh** 3D ink detection pipeline operating directly on raw synchrotron X-ray CT subvolumes (`8.64–9.362 µm`, `111–116 keV`). It requires **zero external meshes**, **zero precomputed segmentations**, **zero scroll-specific tuning**, and **zero private third-party checkpoints**.

---

## 1. Headline Zero-Shot Benchmark Results (`eval_p0`, 20 Held-Out Crops)

Evaluated strictly zero-shot on **20 leak-free crops** spanning **4 unseen scrolls** (`PHerc1447` GP `116 keV` Legacy + 12 disjoint Blind Lockbox crops, `PHerc0814` `113 keV`, `PHerc0139/w044`, `PHerc0009B` `116 keV`, and `PHerc0800_blank` FP control). All metrics follow exact `eval_p0` protocol (`±1 vox` recto mean, exact `d0` center surface, off-sheet `bleed35` ratio at `±3..5 vox`, and blank-scroll FP rate `>0.35`):

| Method | Private `sf3` / `v2.8` Weights? | Legacy 7-Seg (ROC / PR) | Blind Lockbox 12 (ROC / PR) | Exact `d0` (ROC / PR) | `bleed35` ↓ | `PHerc0800_blank` (max / `>0.35%`) ↓ |
|---|:---:|---:|---:|---:|---:|---:|
| `v2.8` Stock Reference (`verso_flip=True`) | Yes (private `sf3`, `v7` readers) | `0.8753 / 0.8977` | `0.7431 / 0.7280` | `0.7412 / 0.7273` | `0.788` | `0.256 / 0.0000%` |
| `v2.8` Fixed Upper Bound (`S0_NoVersoFlip`) | Yes (private `sf3`, `v7` readers) | `0.8753 / 0.8977` | `0.7855 / 0.7814` | `0.7830 / 0.7800` | `0.788` | `0.256 / 0.0000%` |
| **`AtlasInk3D v1` (Ours, 5-Lineage MIT — Live Standalone CLI)** | **NO (0% private weights)** | **`0.8840 / 0.9060`** | **`0.8049 / 0.7988`** | **`0.8037 / 0.7987`** | **`0.769`** | **`0.259 / 0.0000%`** |
| **Gain vs. Stock `v2.8`** | **Cleanroom Zero-`sf3`** | **`+0.87% / +0.83%`** | **`+6.18% / +7.08%`** | **`+6.25% / +7.14%`** | **`-0.019`** | **Strict `0.0000%` FP** |
| **Gain vs. Fixed `v2.8` Upper Bound** | **Cleanroom Zero-`sf3`** | **`+0.87% / +0.83%`** | **`+1.94% / +1.74%`** | **`+2.07% / +1.87%`** | **`-0.019`** | **Strict `0.0000%` FP** |

### Per-Crop Zero-Shot Breakdown (`AtlasInk3D v1` Live Zero-Cache Standalone `predict_volume.py`, 19 Human-GT Crops + 1 Blank Control)

| Crop ID | Split | Scroll | ROC (`±1`) | PR (`±1`) | `d0` ROC | `d0` PR | `bleed35` ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| `PHerc1447_w058_eps` | Legacy 7 | `PHerc1447` (`116 keV`) | `0.7414` | `0.8363` | `0.7368` | `0.8351` | `0.706` |
| `PHerc1447_w058_lam` | Legacy 7 | `PHerc1447` (`116 keV`) | `0.9333` | `0.9556` | `0.9294` | `0.9526` | `0.666` |
| `PHerc1447_w060` | Legacy 7 | `PHerc1447` (`116 keV`) | `0.8599` | `0.8950` | `0.8601` | `0.8951` | `0.648` |
| `PHerc0814_46527` | Legacy 7 | `PHerc0814` (`113 keV`) | `0.9163` | `0.9171` | `0.9170` | `0.9185` | `0.680` |
| `PHerc0139_w044` | Legacy 7 | `PHerc0139` (`113 keV`) | `0.8804` | `0.8355` | `0.8793` | `0.8331` | `0.674` |
| `PHerc0009B_lower` | Legacy 7 | `PHerc0009B` (`116 keV`) | `0.8883` | `0.9470` | `0.8888` | `0.9477` | `0.656` |
| `PHerc0009B_upper` | Legacy 7 | `PHerc0009B` (`116 keV`) | `0.9684` | `0.9553` | `0.9681` | `0.9555` | `0.646` |
| `P1447_w058_lb01` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6807` | `0.6909` | `0.6810` | `0.6888` | `0.668` |
| `P1447_w058_lb02` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6912` | `0.6735` | `0.6987` | `0.6777` | `0.880` |
| `P1447_w058_lb03` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9032` | `0.9180` | `0.8977` | `0.9165` | `0.683` |
| `P1447_w058_lb04` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9072` | `0.9609` | `0.9061` | `0.9606` | `0.659` |
| `P1447_w058_lb05` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.7619` | `0.8135` | `0.7545` | `0.8080` | `0.693` |
| `P1447_w058_lb06` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9496` | `0.9698` | `0.9485` | `0.9691` | `0.664` |
| `P1447_w060_lb01` *(v2.8 verso-flip crash = 0.3794)* | Lockbox 12 | `PHerc1447` (`116 keV`) | **`0.9031`** | **`0.8122`** | **`0.9068`** | **`0.8177`** | `0.700` |
| `P1447_w060_lb02` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.8415` | `0.9058` | `0.8404` | `0.9058` | `0.693` |
| `P1447_w060_lb03` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6245` | `0.5408` | `0.6216` | `0.5389` | `1.072` |
| `P1447_w060_lb04` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.6566` | `0.5667` | `0.6501` | `0.5656` | `1.194` |
| `P1447_w060_lb05` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.9683` | `0.9499` | `0.9650` | `0.9469` | `0.681` |
| `P1447_w060_lb06` | Lockbox 12 | `PHerc1447` (`116 keV`) | `0.7708` | `0.7840` | `0.7740` | `0.7894` | `0.644` |
| `PHerc0800_blank` | Blank FP | `PHerc0800` (`116 keV`) | — | — | — | — | `max=0.259, >0.35=0.0000%` |

---

## 2. Key Technical Innovations

1. **Zero-`sf3` Surgical Geometry (`WSM-v2` + `AtlasTopoNet v1.0` + Exception-1 Umbilicus Polarity)**:
   - Completely replaces private signed-normal heads with cleared `WSM-v2` + our open-source MIT `AtlasTopoNet v1.0` (`surgical_atn_wsm_band`: rescues thick-ink surface dropouts and carves inter-sheet valleys without thickening clean ridges) + Exception-1 umbilicus radial geometry & CT papyrus-to-air physical polarity.
   - Surface audit on 19 GT crops: improves normal alignment `|cos|` from `0.9769 -> 0.9849` (`+0.0080`), reduces dropout `15.76% -> 15.67%`, and eliminates catastrophic verso-flip failures (`P1447_w060_lb01`: `0.3794 -> 0.9031`).
   - Numba-accelerated sub-voxel sheet peeler (`peel_sheets_enhanced`, `~15x` faster linking).
2. **Peel-Mask Parity Training & Zero-Border Shortcut Elimination**:
   - Diagnosed and fixed a critical domain-shift failure mode in 2.5D peeled-sheet fine-tuning: standard labeled crops contain `0%` zero borders while real peeled sheets contain `40–65%` zero borders, causing naive hard-negative fine-tuning to learn a zero-border shortcut (`-10%` ROC drop on unseen scrolls).
   - Applying a pool of 132 real peeled-sheet masks identically to BOTH positive and hard-negative training slabs in exact inference order (`DoG -> peel_mask -> robust_mad`), combined with `12%` explicit reversed-depth negatives and PU-preserving L2-anchored fine-tuning (`label_smooth=0.5`, `anchor_l2=2e-2`), slashed blank-scroll FPs (`1.71% -> 0.0000%`) while boosting cross-scroll generalization across all 5 reader families.
3. **5-Lineage Non-Veto Power-Mean (`p = 0.35`) Fusion**:
   - Fuses one model from each of the 5 cleared Vesuvius reader lineages (`m6_raw`, `w2_m4pu_ep02`, `w2_arg_ep02`, `w2_rv3_ep08`, `w2_v4pu_ep04`) via power-mean `p=0.35`, capturing high `116 keV` recall without geometric-mean veto collapse on faint ink strokes, followed by Voronoi-weighted tapered 3D splatting.
4. **Honest Stage-3 3D Refiner Ablation (`AtlasInkRefiner3D`)**:
   - We implemented and trained 4 variants of a residual 6-channel `256³` 3D UNet (`AtlasInkRefiner3D`) across 72 compliant `256³` cubes (`PHerc0139`, `PHerc0841`, `PHerc0268`). While Stage-3 lowered `bleed35` (`0.767 -> 0.721`) and `PHerc0800_blank` (`0.268 -> 0.044`), training a 3D UNet exclusively on `9.362 µm / 113 keV` labeled cubes slightly overfitted 113 keV CT texture on zero-shot `8.64 µm / 116 keV` `PHerc1447` (`LB12` `0.8074 -> 0.8027` at `alpha=0.35`). Our automated Pareto gate therefore ships the cleaner, higher-accuracy pure Stage-2 5-lineage ensemble as `AtlasInk3D v1` while keeping the `AtlasInkRefiner3D` codebase available for future multi-energy 3D training.

---

## 3. Visual Proof Boards (Zero-Mesh 3D Inference)

### Held-Out Ground Truth vs. `AtlasInk3D v1` & `PHerc0800` Blank Control
![Held-Out GT and Blank Proof Board](assets/heldout_gt_and_blank_proof_board.png)

### 7 Grand Prize Scrolls — Safe Lower-2/3 Zero-Mesh 3D Ink Scans
![7 Grand Prize Scrolls Safe Lower-2/3 Proof Board](assets/gp_7scroll_lower23_proof_board.png)

---

## 4. Quickstart (One-Command Judge Verification)

### Install (Standalone MIT — Zero External Repo Clones Required)
```bash
git clone https://github.com/laoniandisko/atlas-ink-3d.git
cd atlas-ink-3d
pip install -r requirements.txt
```

### Run Automated Compliance & Locality Audit
```bash
pytest -v tests/test_compliance_and_locality.py
```

### Predict a 3D OME-NGFF v0.4 `uint8` Zarr Volume (`<= 2.50 mm` Pure-Local)
Weights auto-download from [`LeeXiangNO1/atlas-ink-3d`](https://huggingface.co/LeeXiangNO1/atlas-ink-3d) and [`scrollprize/winding_surface_model_v2`](https://huggingface.co/scrollprize/winding_surface_model_v2) on first run:
```bash
python predict_volume.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --umbilicus data/umbilicus/PHerc1447_umbilicus.json \
  --config configs/atlas_ink_3d_v1.json \
  --z-range 13411 13795 --y-range 2389 2773 --x-range 2788 3172 \
  --overlap 0.5 --voxel-um 8.640 \
  --output-zarr outputs/PHerc1447_roi_ink.zarr
```

### Docker
```bash
docker build -t atlas-ink-3d .
docker run --gpus all -v $(pwd)/outputs:/app/outputs atlas-ink-3d \
  --input-zarr <ZARR_URL_OR_PATH> --config /app/configs/atlas_ink_3d_v1.json \
  --z-range 9600 9984 --y-range 3584 3968 --x-range 3584 3968 \
  --output-zarr /app/outputs/ink_3d.zarr
```

---

## 5. Training Reproduction & Public Training Data Links

All training scripts, data-preparation pipelines, and audit manifests are included under [`training/`](training/) and [`compliance/`](compliance/):

- **Stage-1 Geometry (`AtlasTopoNet v1.0`)**: Open-source training code & weights in [`laoniandisko/atlas-topo-net`](https://github.com/laoniandisko/atlas-topo-net) / [`LeeXiangNO1/atlas-topo-net`](https://huggingface.co/LeeXiangNO1/atlas-topo-net) (built on [`scrollprize/g256_compassrope_qknorm_step_781000`](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000)), paired with unmodified [`scrollprize/winding_surface_model_v2`](https://huggingface.co/scrollprize/winding_surface_model_v2).
- **Stage-2 Wave-2 Peel-Mask Parity Training** (`training/phase3b_finetune_hybrid_readers.py`, `training/phase3_train_convnext25d.py`, `training/launch_phase3_wave2_peelparity.sh`):
  1. Build compliant non-GP training shards from [`vincentl065/herculaneum-ink-labels`](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels) (`training/phase2_build_vincent_corpus.py`) and official Vesuvius Challenge Open Data S3 volumes (`training/phase2_s3_corpus_builder.py`, `training/phase2b_fit_physics_and_hardneg.py`), enforcing `compliance/firewall.py` (`>= 1,698` voxels below reserved GP top-1/3).
  2. Download cleared MIT reader foundations: [`evilaliv3/rectina`](https://huggingface.co/evilaliv3/rectina) (`M6`, `M4`), [`ruiconte/argus-v3`](https://huggingface.co/ruiconte/argus-v3), [`domenicor046/reader-v3`](https://huggingface.co/domenicor046/reader-v3), and [`domenicor046/reader-v4`](https://huggingface.co/domenicor046/reader-v4).
  3. Launch Wave-2 Peel-Mask Parity L2-anchored fine-tuning:
     ```bash
     bash training/launch_phase3_wave2_peelparity.sh
     ```
- **Stage-3 3D Refiner Ablation** (`training/phase4_build_refiner_cubes.py`, `training/phase4_train_refiner3d.py`) & **End-to-End Verification** (`training/phase4_locality_and_zarr_test.py`, `training/verify_live_predict_volume_20crops.py`).

---

## 6. Full Compliance, Provenance & Attribution

- **[`TRAINING_DATA_PROVENANCE.md`](TRAINING_DATA_PROVENANCE.md)** — Complete rule-by-rule compliance audit & direct links to every public dataset and upstream model (`0` reserved GP top-1/3 violations, `0` secondary scans, `0` eval holdout leaks, `0` private weights).
- **[`compliance/training_regions.csv`](compliance/training_regions.csv)** — Row-level audit log of all 605 compliant training shards/cubes with explicit margins (`>= 1,698` voxels below reserved GP Z).
- **[`compliance/WEIGHTS_SHA256_MANIFEST.json`](compliance/WEIGHTS_SHA256_MANIFEST.json)** — Cryptographic SHA-256 digests and upstream licenses for every shipped weight file.
- **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)** — Full MIT attribution for cleared Vesuvius Challenge foundation models and open-source utilities.
