# Third-Party Notices & Open-Source Attribution

`AtlasInk3D` is released under the MIT License and builds exclusively on officially cleared open-source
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

4. **Upstream Open-Source Model Loader & Sheet-Peeling Utility Primitives**
   - Source: `greenbrettmichael/vesuvius-3d-ink` — MIT License (Copyright (c) 2026 Brett-Michael Green)
   - Usage: Standalone MIT-licensed loader interfaces for `WindingSurfaceModelV2`, `hybrid_3d2d`, sparse HTTP Zarr caching, harmonic sheet bridging, and Voronoi trilinear splatting. **Zero private or non-cleared third-party checkpoints (such as `sf3` or `v2.8` fine-tuned reader weights) are imported, referenced, or distributed in `AtlasInk3D`.**
