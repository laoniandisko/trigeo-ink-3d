# TriGeoInk3D — Complete Training Data Provenance & 3D Ink Detection Prize Compliance Audit

**Target Competition:** Vesuvius Challenge $150,000 3D Ink Detection Prize (Deadline: January 10, 2027, 11:59pm PT)  
**License:** MIT  
**Audit Status:** `0` Reserved GP Top-1/3 Violations · `0` Secondary-Scan Violations · `0` Eval Holdout Leaks · `0` Private Third-Party Weights

---

## 1. Strict Rule Compliance Summary

| Rule Requirement | TriGeoInk3D Implementation & Verification |
|---|---|
| **Pure local function `<= 2.50 mm`** | Single-crop inference strictly operates on `256³` cubes (`2.21 mm` at `8.64 µm`; `2.40 mm` at `9.362 µm` — strictly `<= 2.50 mm` on all 13 GP scrolls). All three geometry branches (`peel_6m`, `dense_neural_s2`, `dense_ctband_s3`) execute strictly inside the isolated `256³` input crop. Verified by exterior-mutation invariance test (`u8_diff = 0`) and automated `pytest`. |
| **Zero external meshes / precomputed segmentations** | Stage 1 builds both sub-voxel peeled sheets (`WSM-v2 + AtlasTopoNet v1.0`) and non-crossing WLS dense foliations purely inside each `256³` crop. No global `.tifxyz` or `.obj` meshes are ever read at inference. |
| **Exception 1 (Umbilicus files)** | Optional `--umbilicus <scroll>_umbilicus.json` (confirmed allowed by organizer Paul, Dec 21, 2026) resolves global recto/verso polarity deterministically without verso-flip heuristics; includes pure-local CT gradient fallback when omitted. |
| **Exception 2 (Overlapping tile blending)** | Standard 50% overlapping 3D cosine Hann window blending across `256³` tiles. |
| **Zero training in reserved top-1/3 Z of 13 GP scrolls** | Hard-enforced by `compliance/firewall.py` (`>= 256` voxel safety margin below `floor(2*Z/3)` on all 13 GP volumes in `compliance/gp_volumes.json`). Actual margin used in lower-2/3 hard-negative harvesting is `>= 1,698` voxels. |
| **Zero secondary scans of GP scrolls** | No secondary/high-res scan of any GP scroll (e.g., `PHerc1203 2.403 µm`) is ever accessed. |
| **Identical weights across all scrolls** | One fixed 6-model multi-family ensemble (`configs/trigeo_ink_3d_v2.json`: 5 Planar 2.5D lineages + 1 from-scratch 3D Volumetric Auto-Focus reader) used identically across all scrolls, energies (`111–116 keV`), and resolutions (`8.64–9.362 µm`). |
| **Zero private or CC-BY-NC third-party weights** | Every foundation checkpoint is an officially cleared MIT/Vesuvius public release (`WSM-v2`, `AtlasTopoNet v1.0`, `Rectina M6/M4`, `argus-v3`, `reader-v3`, `reader-v4`). `AtlasReaderV5-MIT v2` uses Domenico Russo's MIT network architecture (`DomRusso2/reader-v5`) trained **100% from scratch** on our 533 compliant 21-layer shards — **zero CC-BY-NC `reader-v5` weights, `sf3`, or `v2.8` fine-tuned checkpoints are ever downloaded, loaded, distilled from, or shipped.** |

---

## 2. Shipped Weights & Cleared Upstream Lineages

| Component | Shipped File | Upstream Base (MIT Cleared) | Training Modification |
|---|---|---|---|
| `WSM-v2` | Auto-downloaded from `scrollprize/winding_surface_model_v2` | `scrollprize/winding_surface_model_v2` (`wsm_v2_ckpt_025000.pt`) | Unmodified |
| `AtlasTopoNet v1.0` | `weights/atlas_topo_net_v1.safetensors` | `scrollprize/g256_compassrope_qknorm_step_781000` | Our Dec 2026 open-source MIT release (`LeeXiangNO1/atlas-topo-net`), trained strictly on non-GP scroll surfaces |
| `m6_raw` | `weights/readers/m6_raw.pth` | `evilaliv3/rectina` (`m6/ckpt_020000.pth`) | Unmodified (PU floor `0.25`) |
| `w2_m4pu_ep02` | `weights/readers/w2_m4pu_ep02.pth` | `evilaliv3/rectina` (`m4/ckpt_020000.pth`) | L2-anchored Wave-2 peel-mask parity fine-tune (533 compliant shards, PU floor `0.25`) |
| `w2_arg_ep02` | `weights/readers/w2_arg_ep02.pth` | `ruiconte/argus-v3` (`argus-v3.pth`) | L2-anchored Wave-2 peel-mask parity fine-tune (533 compliant shards) |
| `w2_rv3_ep08` | `weights/readers/w2_rv3_ep08.pth` | `domenicor046/reader-v3` (`reader-v3.pth`) | L2-anchored Wave-2 peel-mask parity fine-tune (533 compliant shards) |
| `w2_v4pu_ep04` | `weights/readers/w2_v4pu_ep04.pth` | `domenicor046/reader-v4` (`reader-v4.pth`) | L2-anchored Wave-2 peel-mask parity fine-tune (533 compliant shards, PU floor `0.25`) |
| `AtlasReaderV5-MIT v2` | `weights/readers/atlas_reader_v5_mit_v2.pth` | **Trained 100% from scratch** (MIT `DomRusso2/reader-v5` architecture, zero CC-BY-NC weights) | 2-stage + 5-MIT-teacher cleanroom training on 533 compliant 21-layer shards (`AutoFocus(16) + VolumetricReader + DepthPool`) |

See [`compliance/WEIGHTS_SHA256_MANIFEST.json`](compliance/WEIGHTS_SHA256_MANIFEST.json) for full SHA-256 digests.

---

## 3. Compliant Training Regions (`533` Stage-2 Shards + `72` Stage-3 Ablation Cubes = `605` Audited Entries)

Full per-sample coordinate log: [`compliance/training_regions.csv`](compliance/training_regions.csv).

### Stage-2 Wave-2 Peel-Mask Parity Corpus (533 Shards across 11 Scrolls)
1. **Native `9.362 µm / 113 keV` non-GP labeled scrolls (183 shards):**
   - `PHerc0139` training wraps only (`w035, w037, w039, w040, w041, w042, w043, w058`, plus `pag0`/`pag50` Paganin diversity — **`w044` strictly held out**): 138 shards
   - `PHerc0841` (non-GP): 45 shards
2. **Native `8.634–8.640 µm / 111–116 keV` non-GP labeled scrolls (46 shards):**
   - `PHerc0500P2` (non-GP, `8.634 µm / 111 keV` & `9.362 µm`): 40 shards
   - `PHerc0306B` (non-GP, via `vincentl065/herculaneum-ink-labels`): 6 shards
3. **Physics-degraded `2.4 µm @ L2 -> 9 µm` non-GP scrolls & IR Fragments (172 shards):**
   - `PHercParis4` (Scroll 1, non-GP): 110 shards
   - `PHerc1667` (non-GP): 56 shards
   - `Fragments` (IR optical truth, non-GP): 6 shards
4. **Safe lower-2/3 GP blank/cavity hard-negative peeled slabs (132 shards, `>= 1,698` voxels below reserved Z, verified `0/40` ink by `m6_raw p99_med = 0.085–0.113`):**
   - `PHerc0800` (39 shards): strictly disjoint from reserved top-1/3 (`z >= 16198`) AND eval `PHerc0800_blank` (`z = 10200`)
   - `PHerc0268` (38 shards): strictly `>= 1,698` vox below reserved Z (`9888`)
   - `PHerc0257` (31 shards): strictly `>= 1,698` vox below reserved Z (`12581`)
   - `PHerc0125` (24 shards): strictly `>= 1,698` vox below reserved Z (`13893`)

### Strictly Zero-Shot Held-Out Evaluation Scrolls (ZERO Training Pixels!)
- `PHerc1447` (Grand Prize scroll — Legacy 3 crops + Blind 12-crop Lockbox)
- `PHerc0814` (Legacy held-out crop)
- `PHerc0139/w044` (held-out wrap)
- `PHerc0009B` (excluded from `vincentl065` training to keep 2 Legacy eval crops 100% pure)
- `PHerc0800_blank` (`z=10200..10456`, strictly disjoint from hard-negative Z)
- All other Grand Prize scrolls (`PHerc0211, PHerc0358, PHerc0813, PHerc0826, PHerc0191, PHerc1203, PHerc1218, PHerc1545`)

---

## 4. Direct Links to All Required Public Training Data & Foundation Models

### Public Training Data Sources (100% Open Access)
- **Vesuvius Challenge Open Data S3 Bucket (Non-GP Scrolls & Safe Lower-2/3 GP Blank Crops):**
  - Root portal & official data catalog: https://scrollprize.org/data and https://dl.ash2txt.org/
  - Non-GP labeled scrolls (`PHerc0139`, `PHerc0841`, `PHerc0500P2`, `PHerc0306B`, `PHercParis4`, `PHerc1667`, `Fragments`):
    - https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/
    - https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels
  - Safe lower-2/3 GP volumes used ONLY for blank/cavity hard-negative harvesting (`>= 1,698` voxels below reserved top-1/3 Z; verified in [`compliance/training_regions.csv`](compliance/training_regions.csv)):
    - `PHerc0125` (reserved `z >= 13893`): https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr
    - `PHerc0257` (reserved `z >= 12581`): https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr
    - `PHerc0268` (reserved `z >= 9888`): https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr
    - `PHerc0800` (reserved `z >= 16198`): https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr

### Cleared Upstream Foundation Models & Released Weights (100% MIT)
- **TriGeoInk3D v1 & v2 Shipped Weights Bundle (MIT):** https://huggingface.co/LeeXiangNO1/trigeo-ink-3d
- **Winding Surface Model v2 (`WSM-v2`):** https://huggingface.co/scrollprize/winding_surface_model_v2
- **DINOvol Backbone (`AtlasTopoNet v1.0` base):** https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000
- **AtlasTopoNet v1.0 (MIT):** https://huggingface.co/LeeXiangNO1/atlas-topo-net (code: https://github.com/laoniandisko/atlas-topo-net)
- **Auto-Umbilicus 27-Scroll Axis JSONs (MIT):** https://github.com/laoniandisko/vesuvius-auto-umbilicus
- **Cleared 2.5D Ink Reader Foundations (MIT):**
  - `Rectina M6` & `Rectina M4`: https://huggingface.co/evilaliv3/rectina
  - `argus-v3`: https://huggingface.co/ruiconte/argus-v3
  - `reader-v3`: https://huggingface.co/domenicor046/reader-v3
  - `reader-v4`: https://huggingface.co/domenicor046/reader-v4
