# TriGeoInk3D v3 — Complete Training Data Provenance & Zero-Leak Compliance Audit

**Target Competitions:**
- **Vesuvius Challenge December 2026 Monthly Progress Prize** (Dual-Track: Massive Method + Massive Infrastructure Contribution)
- **Vesuvius Challenge $150,000 3D Ink Detection Prize** (Deadline: January 10, 2027, 11:59pm PT)

**License:** 100% MIT (Zero CC-BY-NC weights, zero private third-party checkpoints)  
**Audit Status:** `0` Reserved GP Top-1/3 Violations · `0` Secondary-Scan Violations · `0` `PHerc0841` Leaks · `0` `PHerc0846A` Leaks · `0` GP Eval Holdout Leaks

---

## 1. Critical v3 Cleanroom Zero-Leak Audit (`488` Audited Shards — ZERO `PHerc0841`, ZERO `PHerc0846A`)

During our pre-release audit for the official **`PHerc0841` (`villa#2877`)** and **`PHerc0846A`** leaderboards, we noticed that our earlier `v2` 533-shard corpus (`compliance/training_regions.csv`) included `45` non-GP shards from `PHerc0841` (`0841_ag1`, `0841_ag2`). While `PHerc0841` is a non-GP scroll allowed under the $150k GP rules, keeping `PHerc0841` shards in training would have compromised zero-shot fairness on the official `PHerc0841` (`villa#2877`) community leaderboard.

Therefore, for **`TriGeoInk3D v3`**, **`DualPhysicsReaderV5-MIT` (2-ch)**, and **`OpenReaderV5-MIT` (1-ch)**, we executed a **full cleanroom retrain**:
1. Built [`compliance/training_regions_v3_zeroleak.csv`](compliance/training_regions_v3_zeroleak.csv) (`488` shards = `533 - 45`), strictly dropping every single `PHerc0841` shard (`0` `PHerc0841` pixels, `0` `PHerc0846A` pixels, `0` `PHerc0358` pixels, `0` GP eval holdout pixels), with explicit per-row `z_min`, `z_max`, `gp_reserved_z_start`, and `margin_below_reserved_vox` columns (`>= 1,742` voxels below reserved top-1/3 Z on all 132 GP hard-negative shards).
   - *(Legacy Note: `compliance/training_regions.csv` is retained solely as the historical audit log for `TriGeoInk3D v1/v2` — `605` rows = `533` v2 Stage-2 shards including `45` `PHerc0841` + `72` v1/v2 Stage-3 refiner ablation cubes including `19` `PHerc0841` = `64` total `PHerc0841` rows. It is **NEVER** used for any `TriGeoInk3D v3`, `DualPhysicsReaderV5-MIT`, or `OpenReaderV5-MIT` weight!)*
2. Retrained **ALL FOUR** Native Wave-2 Peel-Parity planar readers (`w2zl_m4pu_ep02`, `w2zl_v4pu_ep04`, `w2zl_rv3_ep08`, `w2zl_arg_ep02`), **ALL FIVE** Dual-Domain SSR WiSE-FT/Self-KD planar readers (`m6_kd_soup`, `m4_kd_soup`, `w3_v4_soup`, `w3_rv3_soup`, `w3_arg_soup`), **100% from-scratch `DualPhysicsReaderV5-MIT` (2-ch)**, and **100% from-scratch `OpenReaderV5-MIT` (1-ch)** exclusively on those `488` zero-leak shards.
3. Enforced this automatically via `tests/test_compliance_and_locality.py::test_v3_zero_leak_manifest_and_config`.

---

## 2. Strict Rule Compliance Summary ($150,000 3D Ink Detection Prize)

| Rule Requirement | TriGeoInk3D v3 Implementation & Verification |
|---|---|
| **Pure local function `<= 2.50 mm`** | Single-crop inference strictly operates on isolated `256³` cubes (`2.21 mm` at `8.64 µm`; `2.40 mm` at `9.362 µm` — strictly `<= 2.50 mm` on all 13 GP scrolls). Pure-local SSR Fresnel deconvolution (`ssr_tile=132, overlap=8`), Dual-Physics Peel (`WSM-v2 + AtlasTopoNet v1.0`), Fiber-Polarity Self-Orientation, and Neural-Q WLS Foliation all run strictly inside the isolated `256³` crop. Verified by exterior-mutation locality proof (`max |u8_diff| = 0`). |
| **Zero external meshes / precomputed segmentations** | All surface peeling and dense foliations are computed locally inside each `256³` crop. Zero `.tifxyz` or `.obj` meshes are ever read at inference. |
| **Exception 1 (Umbilicus files)** | Optional `--umbilicus <scroll>_umbilicus.json` (confirmed allowed by organizer Paul, Dec 21, 2026) provides an initial radial prior; inside crushed/grazing scroll zones (`|n · r_umb| < 0.28`), **Fiber-Polarity Self-Orientation** resolves recto/verso orientation purely from local 3D papyrus CT inside the `256³` crop. |
| **Exception 2 (Overlapping tile blending)** | Standard 50% overlapping 3D cosine Hann window blending across `256³` tiles. |
| **Zero training in reserved top-1/3 Z of 13 GP scrolls** | Hard-enforced by `compliance/firewall.py` (`>= 256` voxel safety margin below `floor(2*Z/3)` on all 13 GP volumes in `compliance/gp_volumes.json`). Actual minimum margin across all 132 lower-2/3 blank hard-negative shards is **`>= 1,742` voxels** (`PHerc0800: 1,742`, `PHerc0268: 2,032`, `PHerc0257: 2,525`, `PHerc0125: 4,037`), verified automatically by `pytest`. |
| **Zero secondary scans of GP scrolls** | No secondary/high-res scan of any GP scroll (e.g., `PHerc1203 2.403 µm`) is ever accessed. |
| **Identical weights across all scrolls** | One fixed 100% MIT config (`configs/trigeo_ink_3d_v3.json`) used identically across `PHerc0846A`, `PHerc0841`, `PHerc1447`, `PHerc0814`, `PHerc0009B`, `PHerc0800_blank`, and all 13 GP scrolls. |
| **Zero private or CC-BY-NC third-party weights** | Every single shipped checkpoint is 100% MIT. `DualPhysicsReaderV5-MIT` (2-ch) and `OpenReaderV5-MIT` (1-ch) are trained **100% from scratch** on the MIT `DomRusso2/reader-v5` architecture — **zero CC-BY-NC `reader-v5` weights, `sf3`, or private checkpoints are ever downloaded, loaded, distilled from, or shipped.** `ssr_r7_clean.pt` is `JasonW25/Scroll-Super-Resolution` (MIT, trained strictly on non-GP scrolls `PHerc0139`, `PHerc0500P2`, `PHercParis4`, `PHerc1667`). |

---

## 3. Shipped v3 Weights & Cleared MIT Upstream Lineages

| Component | Shipped File (HF `LeeXiangNO1/trigeo-ink-3d`) | Upstream Base (MIT Cleared) | v3 Zero-Leak Cleanroom Training (`488` shards) |
|---|---|---|---|
| `SSR r7_clean` | `weights/v3/ssr_r7_clean.pt` | `JasonW25/Scroll-Super-Resolution` (`MIT`, non-GP) | Unmodified MIT Fresnel deconvolution restorer (`2×` super-res downsampled back to native grid) |
| `WSM-v2` | Auto-downloaded from `scrollprize/winding_surface_model_v2` | `scrollprize/winding_surface_model_v2` (`wsm_v2_ckpt_025000.pt`) | Unmodified |
| `AtlasTopoNet v1.0` | `weights/atlas_topo_net_v1.safetensors` | `scrollprize/g256_compassrope_qknorm_step_781000` | Our Dec 2026 MIT release (`LeeXiangNO1/atlas-topo-net`), non-GP surfaces |
| `m6_raw` | `weights/readers/m6_raw.pth` | `evilaliv3/rectina` (`m6/ckpt_020000.pth`) | Unmodified MIT (PU floor `0.25`) |
| `w2zl_m4pu_ep02` | `weights/v3/native/w2zl_m4pu_ep02.pth` | `evilaliv3/rectina` (`m4/ckpt_020000.pth`) | Zero-`0841` Native Wave-2 peel-parity fine-tune (`488` shards, PU `0.25`) |
| `w2zl_v4pu_ep04` | `weights/v3/native/w2zl_v4pu_ep04.pth` | `domenicor046/reader-v4` (`reader-v4.pth`) | Zero-`0841` Native Wave-2 peel-parity fine-tune (`488` shards, PU `0.25`) |
| `w2zl_rv3_ep08` | `weights/v3/native/w2zl_rv3_ep08.pth` | `domenicor046/reader-v3` (`reader-v3.pth`) | Zero-`0841` Native Wave-2 peel-parity fine-tune (`488` shards) |
| `w2zl_arg_ep02` | `weights/v3/native/w2zl_arg_ep02.pth` | `ruiconte/argus-v3` (`argus-v3.pth`) | Zero-`0841` Native Wave-2 peel-parity fine-tune (`488` shards) |
| `m6_kd_soup` .. `arg_w3_soup` (5×) | `weights/v3/ssr/*.pth` | Same 5 cleared MIT foundations above | Zero-`0841` Dual-Domain SSR WiSE-FT / Self-KD soups (`488` shards, Native + SSR r7) |
| `DualPhysicsReaderV5-MIT` (2-ch) | `weights/v3/dual_physics_reader_v5_mit_2ch.pth` | **Trained 100% from scratch** (MIT `DomRusso2/reader-v5` + Physics-Gating Stem) | Cleanroom 2-ch `[Native CT, SSR r7 CT]` training on `488` zero-`0841` shards + Fiber-Polarity head |
| `OpenReaderV5-MIT` (1-ch) | `weights/v3/open_reader_v5_mit_1ch.pth` | **Trained 100% from scratch** (MIT `DomRusso2/reader-v5` architecture) | Cleanroom 1-ch Native CT drop-in MIT replacement for CC-BY-NC `Reader V5` on `488` zero-`0841` shards |

---

## 4. Audited Zero-Leak Training Corpus (`488` Shards across 10 Scrolls)

Full per-shard audit log: [`compliance/training_regions_v3_zeroleak.csv`](compliance/training_regions_v3_zeroleak.csv).

1. **Native `9.362 µm / 113 keV` non-GP labeled scroll (`138` shards):**
   - `PHerc0139` training wraps only (`w030, w035, w039, w040, w041, w043, w045, w058`, plus `pag0`/`pag50` Paganin diversity — **`w044` strictly held out**): `138` shards.
   - *(Note: All `45` `PHerc0841` shards from v2 Stage-2 were completely removed for v3!)*
2. **Native `8.634–8.640 µm / 111–116 keV` non-GP labeled scrolls (`46` shards):**
   - `PHerc0500P2`: `40` shards (`8.634 µm / 111 keV` & `9.362 µm`)
   - `PHerc0306B` (via `vincentl065/herculaneum-ink-labels`): `6` shards
3. **Physics-degraded `2.4 µm @ L2 -> 9 µm` non-GP scrolls & IR Fragments (`172` shards):**
   - `PHercParis4` (Scroll 1, non-GP): `110` shards
   - `PHerc1667` (non-GP): `56` shards
   - `Fragments` (IR optical ground truth, non-GP): `6` shards
4. **Safe lower-2/3 GP blank/cavity hard-negative peeled slabs (`132` shards, `>= 1,742` voxels below reserved Z, verified `0/40` ink by `m6_raw`):**
   - `PHerc0800` (`39` shards, `>= 1,742` vox below reserved `z >= 16198`, strictly disjoint from eval `PHerc0800_blank` `z=10200`)
   - `PHerc0268` (`38` shards, `>= 2,032` vox below reserved `9888`)
   - `PHerc0257` (`31` shards, `>= 2,525` vox below reserved `12581`)
   - `PHerc0125` (`24` shards, `>= 4,037` vox below reserved `13893`)

### Strictly Zero-Shot Held-Out Evaluation Scrolls (`0` Training Pixels!)
- **`PHerc0846A`** (Official 7-sheet compressed-scroll benchmark, 280,000 pts)
- **`PHerc0841`** (Official `villa#2877` 3-mesh benchmark, 60,213 pts — **100% zero-shot in v3!**)
- **`PHerc1447`** (Grand Prize scroll — Legacy 3 crops + Blind 12-crop Lockbox)
- **`PHerc0814`**, **`PHerc0139/w044`**, **`PHerc0009B`**, **`PHerc0800_blank`** (`z=10200..10456`)
- **All other Grand Prize scrolls** (`PHerc0211, PHerc0358, PHerc0813, PHerc0826, PHerc0191, PHerc1203, PHerc1218, PHerc1545`)

---

## 5. Direct Links to Public Data & MIT Foundation Releases
- **Vesuvius Challenge Open Data Portal:** https://scrollprize.org/data and https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/
- **Herculaneum Ink Labels:** https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels
- **TriGeoInk3D v3 + OpenReaderV5-MIT + DualPhysicsReaderV5-MIT Weights (MIT):** https://huggingface.co/LeeXiangNO1/trigeo-ink-3d
- **Open3DInk-Volumes OME-NGFF Zarr Dataset (MIT):** https://huggingface.co/datasets/LeeXiangNO1/open-3d-ink-volumes
- **Scroll-Super-Resolution (`r7_clean.pt`, MIT):** https://github.com/JasonW25/Scroll-Super-Resolution
- **Winding Surface Model v2 (`WSM-v2`):** https://huggingface.co/scrollprize/winding_surface_model_v2
- **AtlasTopoNet v1.0 (MIT):** https://huggingface.co/LeeXiangNO1/atlas-topo-net
- **Auto-Umbilicus 27-Scroll Axis JSONs (MIT):** https://github.com/laoniandisko/vesuvius-auto-umbilicus
- **Cleared 2.5D Ink Reader Foundations (MIT):**
  - `Rectina M6` & `Rectina M4`: https://huggingface.co/evilaliv3/rectina
  - `argus-v3`: https://huggingface.co/ruiconte/argus-v3
  - `reader-v3`: https://huggingface.co/domenicor046/reader-v3
  - `reader-v4`: https://huggingface.co/domenicor046/reader-v4
  - `reader-v5` (architecture only, MIT): https://github.com/DomRusso2/reader-v5
