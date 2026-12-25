# TriGeoInk3D v3 — Pure-Local Zero-Mesh Dual-Physics 3D Ink Detection, OpenReaderV5-MIT & Open3DInk-Volumes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Prize Compliance: 100% Zero-Leak](https://img.shields.io/badge/3D%20Ink%20Prize-100%25%20Zero--Leak%20MIT-brightgreen.svg)](TRAINING_DATA_PROVENANCE.md)
[![Weights: HuggingFace](https://img.shields.io/badge/HuggingFace-LeeXiangNO1%2Ftrigeo--ink--3d-yellow.svg)](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d)
[![Volumes: Open3DInk](https://img.shields.io/badge/Dataset-LeeXiangNO1%2Fopen--3d--ink--volumes-orange.svg)](https://huggingface.co/datasets/LeeXiangNO1/open-3d-ink-volumes)

**Dual-Track Release for the Vesuvius Challenge December 2026 Monthly Progress Prize & $150,000 3D Ink Detection Prize**

`TriGeoInk3D v3` is a **100% MIT**, **100% zero-leak**, **pure-local (`256³` = `2.21–2.40 mm <= 2.50 mm`)**, **zero-mesh** 3D ink detection system and open community infrastructure suite. It runs directly on raw synchrotron X-ray CT subvolumes (`8.64–9.37 µm`, `111–116 keV`) with **zero external meshes**, **zero scroll-specific tuning**, and **zero CC-BY-NC or private third-party weights**.

---

## Visual Proof — 6-Scroll Zero-Shot 3D Ink Master Gallery & Animated Documentary Short Film

`TriGeoInk3D v3` recovers carbon ink across **6 unseen Herculaneum scrolls** (`113 keV` & `116 keV`, cylindrical wraps + compressed folded sheets + blind Grand Prize lockbox + blank negative control) purely from isolated `256³` CT cubes with **zero external meshes**:

![TriGeoInk3D v3 6-Scroll Zero-Shot 3D Ink Master Gallery](assets/TriGeoInk3D_v3_MultiScroll_Master_Gallery.png)

> **Hand-Crafted Pure-SVG Cartoon Short Film (41 s, 1280×720, 30 fps, H.264 + bespoke Mediterranean lyre & cello score, `6.92 MB` Discord-ready):** [`assets/TriGeoInk3D_v3_Philodemus_Cartoon.mp4`](assets/TriGeoInk3D_v3_Philodemus_Cartoon.mp4) — *"Philodemus & The Scroll of Pleasure"*: a two-character hand-crafted SVG vector cartoon in the Villa of the Papyri expounding the verified Epicurean passage on scarcity and pleasure from **PHerc. Paris. 4 (Scroll 1, Vesuvius Challenge 2023 Grand Prize)**, dissolving through the 79 AD eruption into a 2026 synchrotron X-ray CT scan and real `TriGeoInk3D v3` zero-shot 3D ink plates.
>
> **Animated Copperplate Documentary Short Film (46 s, `5.55 MB`):** [`assets/TriGeoInk3D_v3_Voices_Beneath_The_Ash.mp4`](assets/TriGeoInk3D_v3_Voices_Beneath_The_Ash.mp4) — *"Voices Beneath the Ash"*: an 18th-century copperplate-engraving historical dramatization of Herculaneum 79 AD dissolving into real zero-shot `TriGeoInk3D v3` 3D ink reveals across `PHerc0841` (3 wraps `0.112 mm` apart), `PHerc1447` (`116 keV` Blind Lockbox), `PHerc0009B`, `PHerc0814`, `PHerc0211` (`v2`, 3 literary lines), `PHerc0846B` (0-shot stress test), and `PHerc0800_blank` (`0.0000%` FP).
>
> **Dedicated `PHerc0841` Optical Flyover (`4.09 MB`):** [`assets/TriGeoInk3D_v3_PHerc0841_cinema_flyover.mp4`](assets/TriGeoInk3D_v3_PHerc0841_cinema_flyover.mp4).

### Per-Scroll High-Resolution Archival Galleries (Zero Cherry-Picking)

- **All 3 Adjacent Wraps of `PHerc0841` (`villa#2877`, 0 `PHerc0841` Training Pixels, `0.112 mm` Wrap Separation, Zero Bleed):**
  - `w00` (`0.9226`), `144552896` (`0.8700`, median `12.0` vox = `0.112 mm` from `w00`), and `174252405` (`0.8423`):

![PHerc0841 All 3 Adjacent Wraps Museum Plate](assets/PHerc0841_All3Segments_Museum_Plate.png)

- **All 12 Blind Lockbox Crops on `PHerc1447` (`116 keV` Grand Prize Scroll, Safe Lower-2/3, 0 `PHerc1447` Training Pixels — Exhaustive 12/12, Zero Cherry-Picking):**
  - Mean `ROC = 0.8432`, `PR = 0.8384` (`+10.01 / +11.04 pp` vs. stock `v2.8`, `+4.67 / +3.80 pp` vs. `yupengtang`), side-by-side with Official Human Ink Ground Truth (including transparent topological limitations such as `w058_lb04` where high pixel ROC does not guarantee closed letter topology):

![PHerc1447 All 12 Blind Lockbox Crops Gallery](assets/PHerc1447_Blind12_Lockbox_Gallery.png)

- **Multi-Scroll Cross-Domain Gallery (`PHerc1447`, `PHerc0814`, `PHerc0009B`, `PHerc0139_w044`) + Honest Blank Negative Control (`PHerc0800_blank`, `max = 0.2594`, `0.0000%` FP):**

![Multi-Scroll Cross-Domain and Blank Negative Control Gallery](assets/MultiScroll_CrossDomain_and_Blank_Gallery.png)

- **Zero-Shot Compressed-Scroll Stress Test on `PHerc0846B` (`0` Training Pixels, [`compliance/v3_pherc0846b_zeroshot.json`](compliance/v3_pherc0846b_zeroshot.json)):**
  - `partial_014` (`ΙΔΙΑ` reference, `ROC = 0.7597`) and `partial_019` (`ΙΔ[Ω/Υ?]Ν Φ` reference, `ROC = 0.6961`):

![PHerc0846B Zero-Shot Stress Test Museum Plate](assets/PHerc0846B_GreekWords_v3_Museum_Plate.png)

---

## 1. Official Community Leaderboards & Blind Grand Prize Benchmarks (100% Zero-Leak, 100% MIT)

### A. Official `PHerc0846A` Compressed-Scroll Leaderboard (7 Sheets, 280,000 pts — 100% Zero-Shot)

| Method | License / Weights | `at_surface` ROC ↑ | `maximum` ROC ↑ | `FPR@80` ↓ | Source / Notes |
|---|---|---:|---:|---:|---|
| `ToukoUrsin/HercUeNet` | MIT | `0.559` | — | — | Reported in [HercUeNet / Vesuvius Discord](https://github.com/ToukoUrsin/HercUeNet) |
| `yupengtang/vesuvius-3d-ink` | **CC-BY-NC** (`Reader V5`) | `0.638` | — | — | Reported in [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) |
| `TriGeoInk3D v3` *(Ablation: Auto-Orient OFF)* | **100% MIT (Zero-Leak)** | `0.7105` | `0.7095` | **`0.5296`** | [`compliance/v3_pherc0846a_autoorient_off.json`](compliance/v3_pherc0846a_autoorient_off.json) |
| **`TriGeoInk3D v3` (Full, Fiber-Polarity ON)** | **100% MIT (Zero-Leak)** | **`0.7154`** | **`0.7109`** | `0.5320` | [`compliance/v3_pherc0846a_autoorient_on.json`](compliance/v3_pherc0846a_autoorient_on.json) |
| **Absolute Gain vs. `yupengtang`** | **MIT vs. CC-BY-NC** | **`+0.0774` (`+7.74 pp`)** | — | — | `+12.1%` relative ROC gain |
| **Absolute Gain vs. `HercUeNet`** | **100% MIT** | **`+0.1564` (`+15.64 pp`)** | — | — | `+28.0%` relative ROC gain |

**Complete Transparent 7-Sheet `Auto-Orient OFF` vs. `ON` Ablation (`PHerc0846A`):**

| Sheet (`40,000` pts each) | `OFF` `at_surf` | `ON` `at_surf` | `Δ` `at_surf` | `OFF` `FPR@80` | `ON` `FPR@80` | `ON` 4-Tile ROCs |
|---|---:|---:|---:|---:|---:|---|
| `PHerc0846A_20260921094413` | `0.5914` | `0.5914` | `0.0000` | `0.9712` | `0.9712` | `[0.787, 0.068, 0.696, 0.811]` |
| `PHerc0846A_20261012065813` | **`0.8710`** | `0.8700` | `-0.0010` | **`0.1227`** | `0.1362` | `[0.989, 0.783, 0.841, 0.984]` |
| `PHerc0846A_20261012065817` | `0.8555` | **`0.8622`** | **`+0.0067`** | `0.2022` | **`0.1925`** | `[0.842, 0.982, 0.997, 0.851]` |
| `PHerc0846A_20261012065819` | `0.5442` | **`0.5820`** | **`+0.0378`** | `0.7819` | **`0.7690`** | `[0.461, 0.658, 0.851, 0.256]` |
| `PHerc0846A_20261012065821` | **`0.7863`** | `0.7810` | `-0.0053` | **`0.3313`** | `0.3453` | `[0.685, 0.538, 0.892, 0.959]` |
| `PHerc0846A_20261012065823` | `0.6265` | `0.6265` | `0.0000` | `0.9075` | `0.9075` | `[0.563, 0.194, 0.795, 0.995]` |
| `PHerc0846A_20261012073244` | **`0.6986`** | `0.6949` | `-0.0037` | **`0.3907`** | `0.4023` | `[0.563, 0.830, 0.911, 0.866]` |
| **7-Sheet Mean** | `0.7105` | **`0.7154`** | **`+0.0049`** | **`0.5296`** | `0.5320` | — |

> **Honest Limitations:** Dual-Physics `[Native + SSR r7]` + `DualPhysicsReaderV5-MIT` provides the bulk of the gain over `yupengtang` (`+7.25 pp`, `0.638 → 0.7105`). Enabling Fiber-Polarity Self-Orientation adds `+0.49 pp` mean (`+3.78 pp` on folded sheet `065819`, `+5.3 pp` on `065819` tile 2, `+0.67 pp` on `065817`), with minor trade-offs (`-0.10` to `-0.53 pp` on `065813`/`065821`/`073244`, `+0.0024` mean `FPR@80`), and 3 individual folded tiles (`094413` tile 1 `0.068`, `065823` tile 1 `0.194`, `065819` tile 3 `0.256`) remain inverted and open for future polarity improvements.

### B. Official `PHerc0841` Leaderboard (`ScrollPrize/villa#2877`, 3 Segments, 60,213 pts — 100% Zero-Leak!)

> **Strict Zero-Leak Retrain:** Every `PHerc0841` shard (`45` Stage-2 shards from `v2`) was purged prior to `v3` training (`488` audited shards, **`0` `PHerc0841` training pixels**; verified programmatically by `pytest`).

| Method | Mesh Input? | License / Res | `at_point` ROC ↑ | `mean2` ROC ↑ | `mean3` ROC ↑ | `band_max` ROC ↑ |
|---|:---:|---|---:|---:|---:|---:|
| *2D On-Mesh Oracle (`argus-v3`)* | *Yes (`.tifxyz`)* | *MIT ([villa#2877](https://github.com/ScrollPrize/villa/pull/2877))* | *`0.885`* | — | — | — |
| `yupengtang` *(Previous 3D Leader)* | No | **CC-BY-NC** · Half-Res (`2×`) | `0.876` | — | `0.878` | — |
| **`TriGeoInk3D v3` (Zero-Leak MIT)** | **No (Pure `256³`)** | **100% MIT · Full-Res (`1×`)** | `0.8755` | `0.8772` | **`0.8783`** | `0.8725` |

- Statistically tied with CC-BY-NC half-res `yupengtang` (`-0.0005` `at_point`, `+0.0003` `mean3`) while upgrading to **100% MIT, native full resolution (`1×`), and strict zero-leak (`0` `PHerc0841` pixels)** — within `0.0067` of the 2D on-mesh oracle!
- Per-segment zero-leak breakdown ([`compliance/v3_pherc0841_zeroleak_official.json`](compliance/v3_pherc0841_zeroleak_official.json), unweighted 3-segment mean = `0.8755 / 0.8783`, point-weighted mean = `0.8899 / 0.8921`):
  - `20260220213127-w00` (`30,905` pts): `0.9217` `at_point` / `0.9224` `mean2` / `0.9226` `mean3`
  - `20260220214732-auto_grown_20260220144552896` (`18,750` pts): `0.8666` `at_point` / `0.8700` `mean3` / `0.8763` `band_max`
  - `20260221022814-auto_grown_20260220174252405` (`10,558` pts): `0.8381` `at_point` / `0.8423` `mean3`
- **Zero False-Trigger Proof:** On cylindrical `PHerc0841`, Fiber-Polarity Self-Orientation triggered **`0 / 575` (`0.0%`)** times across all 8 GPUs ([`compliance/v3_geometry_and_polarity_audit.json`](compliance/v3_geometry_and_polarity_audit.json)).

### C. Blind Grand Prize Lockbox (`PHerc1447` `116 keV`) & Blank Control (`PHerc0800_blank`, Live Zero-Cache)

Verified live zero-cache through standalone inference ([`compliance/v3_live_standalone_20crop_report.json`](compliance/v3_live_standalone_20crop_report.json)):

| Method | Private / CC-BY-NC? | Legacy 7-Seg (ROC / PR) | Blind Lockbox 12 (ROC / PR) | Exact `d0` ROC | `bleed35` ↓ | `PHerc0800_blank` (max / `>0.35%`) ↓ |
|---|:---:|---:|---:|---:|---:|---:|
| `v2.8` Stock Reference | Yes (private `sf3`/`v7`) | `0.8753 / 0.8977` | `0.7431 / 0.7280` | `0.7412` | `0.788` | **`0.256`** / **`0.0000%`** |
| `yupengtang/vesuvius-3d-ink` *(MIT `argus-v3`)* | No | `0.8531 / 0.8824` | `0.7965 / 0.8004` | `0.7954` | `0.938` | `0.948` / `12.4685%` |
| `TriGeoInk3D v1` *(5-Lineage MIT Peel)* | **No (100% MIT)** | **`0.8840 / 0.9060`** | `0.8049 / 0.7988` | `0.8037` | **`0.769`** | `0.259` / **`0.0000%`** |
| `TriGeoInk3D v2` *(Tri-Geo + Vol3D-MIT)* | **No (100% MIT)** | `0.8824 / 0.9029` | `0.8402 / 0.8349` | `0.8398` | `0.837` | `0.321` / **`0.0000%`** |
| **`TriGeoInk3D v3` (Zero-Leak Dual-Physics MIT)** | **No (100% MIT)** | `0.8656 / 0.8944` | **`0.8432 / 0.8384`** | **`0.8419`** | `0.837` | `0.2594` / **`0.0000%`** |
| **Absolute Gain vs. Stock `v2.8`** | **Cleanroom Zero-`sf3`** | `-0.97 / -0.33 pp` | **`+10.01 / +11.04 pp`** | **`+10.07 pp`** | `+0.049` | **Strict `0.0000%` FP** |
| **Absolute Gain vs. `yupengtang`** | **100% MIT** | `+1.25 / +1.20 pp` | **`+4.67 / +3.80 pp`** | **`+4.65 pp`** | **`-0.101`** | **`-12.47 pp` Blank FP** |

- **Honest Trade-Off Note:** Purging `PHerc0841` and shifting to Dual-Physics raised Blind Lockbox 12 to an all-time high (`0.8432 / 0.8384`) and cut `PHerc0800_blank` peak probability by `19.1%` vs `v2` (`0.3208 → 0.2594`), while Legacy 7-Seg dipped `-1.68 pp` ROC (`0.8824 → 0.8656`) and `bleed35` remains `0.837` (with 2/12 Lockbox crops `w060_lb03/lb04` slightly above `1.0`).
- **Exterior-Mutation Locality Proof (`<= 2.50 mm`):** Replacing every exterior voxel outside `256³` with uniform random noise `[0..255]` yields **`max |u8_diff| = 0`** (`passed: true`).

### D. Third-Party Community Benchmark: `OneSheet Bench-Full` (`15,679,236` SHA-256-Verified Pixels, Zero Tuning)

Evaluated with unmodified `onesheet-bench/bench.py` on the released 17-layer [`praysimanjuntak/onesheet`](https://github.com/praysimanjuntak/onesheet/blob/main/docs/ink.md#bench-full) `v0.9.0` kit (`SHA256 = 3eadc174...`, `384 px` tiles, `192 px` stride Hann blending, unclamped pure-forward probabilities to respect `bench.py`'s indivisible-tie rule, zero per-scroll tuning; full report in [`compliance/v3_onesheet_bench_full.json`](compliance/v3_onesheet_bench_full.json)):

> **Strict Zero-Shot Disclosure:** Our `488`-shard `v3` training corpus contains **`0` pixels** from `PHerc0841`, `PHerc1447`, and `PHerc0846B` (`14,751,071` labeled pixels = `94.1%` of `bench-full`), and **`6` shards** from `PHerc0306B` (via `vincentl065/herculaneum-ink-labels`). We therefore headline the **3 strictly unseen scrolls (`0841`, `1447`, `0846B`)** first and mark `0306B*` explicitly.

| Surface Reader (`384 px`, `192` stride) | License | `PHerc0841` *(0-shot)* FPR@80 ↓ | `PHerc1447` *(0-shot)* FPR@80 ↓ | `PHerc0846B` *(0-shot)* FPR@80 ↓ | **3 Unseen Scrolls Mean** (`14.75M` px) FPR@80 ↓ / AP ↑ / AUC ↑ | *4-Scroll Mean (incl. `0306B*`)* FPR@80 ↓ / AP ↑ / AUC ↑ |
|---|---|---:|---:|---:|---:|---:|
| `Reader V3` *(published `onesheet`)* | MIT | `22.80%` | `36.33%` | `12.36%` | `23.83%` / `0.7279` / `0.8635` | `19.99%` / `0.7708` / `0.8857` |
| `Argus V3` *(published `onesheet`)* | MIT | `19.14%` | `34.27%` | `10.94%` | `21.45%` / `0.7362` / `0.8713` | `17.16%` / `0.7835` / `0.8957` |
| `Rectina M6` *(published `onesheet`)* | MIT | `20.21%` | `33.74%` | `10.02%` | `21.32%` / `0.7344` / `0.8748` | `17.31%` / `0.7827` / `0.8979` |
| `Reader V5` *(published `onesheet`)* | **CC-BY-NC** | `19.76%` | **`27.21%`** | **`6.48%`** | **`17.82%` / `0.7786` / `0.8951`** | **`14.78%` / `0.8149` / `0.9121`** |
| **`TriGeoInk3D v3` Native 5-Lineage (`raw`)** | **100% MIT** | `18.23%` | **`31.26%`** | **`9.95%`** | `19.81%` / `0.7577` / `0.8818` | `15.40%` / `0.8089` / `0.9072`* |
| **`TriGeoInk3D v3` Native 5-Lineage (`DoG0.35`)** | **100% MIT** | `17.82%` | `31.54%` | `10.01%` | **`19.79%` / `0.7587` / `0.8822`** | **`15.31%` / `0.8104` / `0.9077`*** |
| **`TriGeoInk3D v3` Dual-Physics 10-Reader** | **100% MIT** | **`17.32%`** | `31.73%` | `10.67%` | `19.91%` / `0.7548` / `0.8817` | `15.43%` / `0.8073` / `0.9074`* |
| **`TriGeoInk3D v3` SSR 5-Lineage (`r7_clean`)** | **100% MIT** | **`17.18%`** | `34.73%` | `14.01%` | `21.97%` / `0.7281` / `0.8725` | `17.22%` / `0.7853` / `0.8995`* |

- **New Best Overall on `PHerc0841` (Zero-Shot, Beating Even CC-BY-NC `Reader V5`):** `v3` SSR 5-Lineage (`17.18%`) and Dual-Physics 10-Reader (`17.32%`, with `20260220213127 = 7.34%` and hard wrap `20260220214732 = 23.02%` vs. `Reader V5`'s `31.6%`, `-8.6 pp`) outperform every published reader on `onesheet` (`Argus V3` `19.14%`, `Reader V5` `19.76%`, `Rectina M6` `20.21%`, `Reader V3` `22.80%`).
- **New MIT SOTA Across All 3 Unseen Scrolls (`14.75M` px):** `v3` Native 5-Lineage (`19.79%` FPR@80 / `0.7587` AP / `0.8822` AUC) beats `Reader V3`, `Argus V3`, and `Rectina M6` on **3 / 3 unseen scrolls**.
- **Automatic Layer-Order Polarity (`8 / 8 = 100%`, Zero Reversals):** On `onesheet`'s 8 windows, both `OpenReaderV5-MIT (1-ch)` (min margin `+0.309`) and `DualPhysicsReaderV5-MIT (2-ch)` (min margin **`+1.835`** on `20260220214732`, where CC-BY-NC `Reader V5` was undecided/reversed `0.428 vs 0.504`) correctly identified forward polarity on **`8 / 8`** windows (vs. `Reader V5`'s `6 / 8` decided). *(Honest note: standalone from-scratch `OpenReaderV5-MIT 1-ch / 2-ch` on edge-padded `17→21` slabs still lags pretrained surface ensembles on standalone 2D FPR@80 — `33.3% / 34.7%` 4-scroll — and is best used for polarity orientation & 3D AutoFocus fusion.)*

---

## 2. Four Core Contributions (Method + Open Community Infrastructure)

### Method Contributions
1. **Pure-Local Dual-Physics `[Native CT, SSR r7_clean CT]` Tri-Geometry Fusion (`atlas_ink_3d/v3_engine.py`):**
   - Runs pure-local MIT Fresnel deconvolution (`JasonW25/Scroll-Super-Resolution`, `ssr_tile=132, overlap=8`, `< 18 GB` peak VRAM on 24 GB RTX 4090) strictly inside each `256³` crop.
   - Fuses **Branch 1 (`0.45`)**: Dual-Physics Surgical Peel (`0.72` Native + `0.28` SSR via `power_p=0.35`, fused with `0.16` `DualPhysicsReaderV5-MIT`) + **Branch 2 (`0.30`)**: Neural-Q Dense Native Foliation (`step=2, D2 TTA`) + **Branch 3 (`0.25`)**: Neural-Q Dense SSR Foliation (`step=2`).
2. **Fiber-Polarity Self-Orientation (`resolve_crop_polarity_self_orient`):**
   - In compressed scrolls like `PHerc0846A`, `25.71%` (`126 / 490`) of crop-sheet pairs sit at grazing angles `|n · r_umb| < 0.30` (`23.67%` `< 0.28`) and `4.08%` (`20 / 490`) invert sign completely ([`compliance/v3_geometry_and_polarity_audit.json`](compliance/v3_geometry_and_polarity_audit.json)).
   - Uses `DualPhysicsReaderV5-MIT`'s dual-scale recto/verso polarity head (`90.2%` zero-shot polarity accuracy) gated by an umbilicus prior (`umb_prior_beta=3.5`, `ambig_cos_thresh=0.28`) to rescue folded sheets (`+3.78 pp` on `065819`) with **`0 / 575`** false triggers on cylindrical `PHerc0841`.

### Infrastructure Contributions (100% MIT)
3. **`DualPhysicsReaderV5-MIT` (2-ch) & `OpenReaderV5-MIT` (1-ch) — Drop-In MIT Replacements for CC-BY-NC `Reader V5`:**
   - Trained **100% from scratch** on the MIT `DomRusso2/reader-v5` architecture over `488` audited zero-leak shards (zero CC-BY-NC weights, zero `PHerc0841`/`PHerc0846A`/`PHerc0358`/GP-eval pixels).
   - 3-line Python quickstart (`open_reader_v5_mit.py`):
     ```python
     from open_reader_v5_mit import load_open_reader_v5_mit
     reader = load_open_reader_v5_mit(variant="1ch", device="cuda")   # or variant="dual_physics"
     ink_prob, dz_map, pol_delta = reader.predict_slab(slab_21_hw)    # for dual_physics, pass (slab_nat_21, slab_ssr_21)
     ```
   - Standalone zero-leak benchmarks ([`compliance/v3_open_reader_and_dual_physics_eval.json`](compliance/v3_open_reader_and_dual_physics_eval.json)):
     - `DualPhysicsReaderV5-MIT (2-ch)`: `0.7513 / 0.7418` Lockbox 12, `0.8005 / 0.8202` Legacy 7-Seg, `bleed35 = 0.805`, **`90.2%`** Polarity Accuracy.
     - `OpenReaderV5-MIT (1-ch)`: **`0.8505 / 0.8557`** Legacy 7-Seg, `0.7254 / 0.6971` Lockbox 12, `bleed35 = 0.831` (exact `robust_mad` parity, WiSE-FT soup `EP12 + Pro EP08`, zero CC-BY-NC weights).
4. **`Open3DInk-Volumes` & Zero-GPU Museum Papyrus / Cinema Renderers:**
   - **Full-Resolution (`1×` + `2×` pyramid) MIT OME-NGFF Zarrs** on [`LeeXiangNO1/open-3d-ink-volumes`](https://huggingface.co/datasets/LeeXiangNO1/open-3d-ink-volumes):
     - `Open3DInk_PHerc0841_v3_MIT.zarr.zip` (`1.41 GB`, `0.8755 / 0.8783` zero-leak)
     - `Open3DInk_PHerc0846A_v3_MIT.zarr.zip` (`815 MB`, `0.7154` zero-shot)
   - **Zero-GPU Archival Museum Renderer (`tools/trigeo_render.py`)**: Composites any `.tifxyz` + 3D ink Zarr into aged papyrus parchment + carbon-charcoal ink + accurate `1 cm` scale bar on any laptop CPU.
   - **Dark-Studio Cinema Flyover Renderer (`tools/render_cinema_flyover.py`)**: Produces Discord-ready H.264 `yuv420p` macro-to-micro flyover MP4s with dynamic zoom scale bars.

### Blind Grand Prize Scroll `PHerc0211` (Prior `TriGeoInk3D v2` 3-Line Showcase, 0 `PHerc0211` Training Pixels, Zero Mesh!)
> **ROI Note:** Rendered from our `TriGeoInk3D v2` blind lower-2/3 scan (`z=[7620, 9146)`, `0` `PHerc0211` training pixels). Full 3-line panel vs. 2D mesh `reader-v4` oracle = `0.9669` ROC; core 3-letter ROI `[260:620, 3900:4260]` (`ref<0.35` vs `ref>0.60`, [`compliance/pherc0211_blind_showcase_stats.json`](compliance/pherc0211_blind_showcase_stats.json)) = `0.9973` ROC / `0.9973` PR.

![Blind Unseen Scroll PHerc0211 Museum Papyrus Plate (v2)](assets/pherc0211_papyrus_museum_plate.png)

---

## 3. Quickstart (One-Command Judge Verification)

### Install (Standalone MIT)
```bash
git clone https://github.com/laoniandisko/trigeo-ink-3d.git
cd trigeo-ink-3d
pip install -r requirements.txt
```

### Run Automated Compliance, Zero-Leak Firewall & Architecture Audit (`7/7 PASS`)
```bash
pytest -v tests/test_compliance_and_locality.py
```

### Predict a Full-Res 3D OME-NGFF Zarr Volume (`TriGeoInk3D v3`, `<= 2.50 mm` Pure-Local)
All MIT weights auto-download from [`LeeXiangNO1/trigeo-ink-3d`](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d) and [`scrollprize/winding_surface_model_v2`](https://huggingface.co/scrollprize/winding_surface_model_v2) on first run:
```bash
python predict_volume.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --umbilicus data/umbilicus/PHerc1447_umbilicus.json \
  --config configs/trigeo_ink_3d_v3.json \
  --z-range 11008 11520 --y-range 3584 4096 --x-range 3328 3840 \
  --overlap 0.5 --voxel-um 8.640 \
  --output-zarr outputs/PHerc1447_v3_ink.zarr
```

### Render a Museum Papyrus Plate on CPU (Zero GPU Required)
```bash
python tools/trigeo_render.py \
  --tifxyz path/to/surface.tifxyz \
  --ink-zarr Open3DInk_PHerc0841_v3_MIT.zarr \
  --ct-zarr path/to/PHerc0841_ct.zarr \
  --out plate_papyrus.png
```

---

## 4. Compliance, Provenance & Community Attribution

- **[`TRAINING_DATA_PROVENANCE.md`](TRAINING_DATA_PROVENANCE.md)** — Full rule-by-rule compliance & v3 zero-leak cleanroom retrain audit (`0` GP reserved top-1/3, `0` secondary scans, `0` `PHerc0841`/`PHerc0846A`/`PHerc0358`/GP-eval pixels, `0` CC-BY-NC or private weights).
- **[`compliance/training_regions_v3_zeroleak.csv`](compliance/training_regions_v3_zeroleak.csv)** — Complete `488`-shard v3 zero-leak training audit table with per-row `z_min`, `z_max`, `gp_reserved_z_start`, and `margin_below_reserved_vox` (`>= 1,742` voxels below reserved Z on all 132 GP hard-neg shards).
- **[`compliance/WEIGHTS_SHA256_MANIFEST.json`](compliance/WEIGHTS_SHA256_MANIFEST.json)** — Cryptographic SHA-256 digests for all 14 shipped MIT weights (`3.162 GB`).
- **[`compliance/v3_geometry_and_polarity_audit.json`](compliance/v3_geometry_and_polarity_audit.json)** & **[`compliance/v3_open_reader_and_dual_physics_eval.json`](compliance/v3_open_reader_and_dual_physics_eval.json)** — Machine-generated proofs for `0/575` `PHerc0841` triggers, `0.112 mm` adjacent-wrap separation, `25.71%` `PHerc0846A` grazing geometry, and standalone `OpenReaderV5-MIT` / `DualPhysicsReaderV5-MIT` metrics.
- **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)** — Full MIT attributions for `JasonW25/Scroll-Super-Resolution`, `ScrollPrize/villa` (`WSM-v2`, `DINOvol`), `evilaliv3/rectina`, `ruiconte/argus-v3`, `domenicor046/reader-v3/v4`, `DomRusso2/reader-v5` (MIT architecture only), `yupengtang/vesuvius-3d-ink`, `ToukoUrsin/HercUeNet`, `Daviddemeij`, and `AndreasHad`.
