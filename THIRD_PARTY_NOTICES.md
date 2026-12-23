# Third-Party Notices & Open-Source Attribution

`TriGeoInk3D v2` is released under the MIT License and builds exclusively on officially cleared open-source
Vesuvius Challenge foundation models and MIT/Apache-2.0 software components:

1. **ScrollPrize DINOvol & Winding Surface Model v2 (`WSM-v2`)**
   - Source: `ScrollPrize/villa` (`dinovol`), `scrollprize/g256_compassrope_qknorm_step_781000`, `scrollprize/winding_surface_model_v2`
   - License: MIT License (Vesuvius Challenge / ScrollPrize Contributors)
   - Usage: Stage-1 in-crop sheet band, orientation tensor, and continuous winding phase; DINOvol backbone for `AtlasTopoNet v1.0`.

2. **AtlasTopoNet v1.0 & vesuvius-auto-umbilicus**
   - Source: `laoniandisko/atlas-topo-net`, `LeeXiangNO1/atlas-topo-net`, `laoniandisko/vesuvius-auto-umbilicus`
   - License: MIT License (Xiang Lee, December 2026 Vesuvius Challenge Open-Source Release)
   - Usage: Stage-1 surgical hole-only dropout rescue & inter-sheet valley carving; Exception-1 umbilicus JSONs across 27 public scrolls.

3. **Cleared 2.5D Ink Reader Foundation Checkpoints (`hybrid_3d2d` architecture)**
   - `evilaliv3/rectina` (`Rectina M6`, `Rectina M4`) — MIT License
   - `domenicor046/reader-v4` & `domenicor046/reader-v3` — MIT License
   - `ruiconte/argus-v3` — MIT License
   - Usage: Foundation initializations for our compliant Peel-Mask Parity Wave-2 multi-family readers (`m6_raw`, `w2_m4pu_ep02`, `w2_arg_ep02`, `w2_rv3_ep08`, `w2_v4pu_ep04`).

4. **Reader V5 Volumetric 3D Auto-Focus Architecture (`AtlasReaderV5-MIT`)**
   - Source: `DomRusso2/reader-v5` (`network.py`) — MIT License (Copyright (c) 2026 Domenico Russo)
   - Usage: Cleanroom MIT architecture implementation of `AutoFocus`, `VolumetricReader`, and `DepthPool` in `atlas_ink_3d/models/reader_v5_mit.py`. **Zero CC-BY-NC Reader V5 weights are downloaded, loaded, distilled from, or redistributed** — `atlas_reader_v5_mit_v2.pth` was trained 100% from scratch strictly on TriGeoInk3D's audited compliant 21-layer training corpus as explicitly permitted by the author ("The network itself is free to use there: retrain it from scratch on labels that are allowed. Code MIT.").

5. **Non-Crossing WLS Dense Foliation Inspiration (`atlas_ink_3d/dense_foliation.py`)**
   - Source: `yupengtang/vesuvius-3d-ink` — MIT License (Copyright (c) 2026 Yupeng Tang)
   - Usage: Inspired the non-crossing conjugate-gradient WLS dense foliation branch in `atlas_ink_3d/dense_foliation.py`, which TriGeoInk3D v2 extends with `WSM-v2 + AtlasTopoNet` neural orientation tensor blending (`Q_neural`), surgical sheet-band snapping, directional reverse-depth gating (`rev_penalty=0.35`), 4-way fiber-preserving D2 TTA, and pure-physics centerline-to-recto depth alignment (`shift_w=-0.5`).

6. **Upstream Open-Source Model Loader & Sheet-Peeling Utility Primitives**
   - Source: `greenbrettmichael/vesuvius-3d-ink` — MIT License (Copyright (c) 2026 Brett-Michael Green)
   - Usage: Standalone MIT-licensed loader interfaces for `WindingSurfaceModelV2`, `hybrid_3d2d`, sparse HTTP Zarr caching, harmonic sheet bridging, and Voronoi trilinear splatting. **Zero private or non-cleared third-party checkpoints (such as `sf3`, `v2.8`, or CC-BY-NC `reader-v5` weights) are imported, referenced, or distributed in `TriGeoInk3D`.**
