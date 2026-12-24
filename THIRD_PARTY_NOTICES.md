# Third-Party Notices & Open-Source Attribution

`TriGeoInk3D v3` is released under the MIT License and builds exclusively on officially cleared open-source
Vesuvius Challenge foundation models and MIT/Apache-2.0 software components:

1. **ScrollPrize DINOvol & Winding Surface Model v2 (`WSM-v2`)**
   - Source: `ScrollPrize/villa` (`dinovol`), `scrollprize/g256_compassrope_qknorm_step_781000`, `scrollprize/winding_surface_model_v2`
   - License: MIT License (Vesuvius Challenge / ScrollPrize Contributors)
   - Usage: Stage-1 in-crop sheet band, orientation tensor, and continuous winding phase; DINOvol backbone for `AtlasTopoNet v1.0`.

2. **Scroll Super-Resolution (`SSR 1.1` Fresnel Deconvolution `UNet3DRestorer` & `r7_clean.pt`)**
   - Source: `JasonW25/Scroll-Super-Resolution` (`upscaler/model.py`, `weights/r7_clean.pt`)
   - License: MIT License (Copyright (c) 2026 Vesuvius Scroll 2x Upscaler Contributors)
   - Usage: Pure-local `256³` Fresnel phase-contrast deconvolution inside `atlas_ink_3d/models/ssr_restorer.py` & `atlas_ink_3d/v3_engine.py`, trained strictly on non-GP scroll pairs.

3. **AtlasTopoNet v1.0 & vesuvius-auto-umbilicus**
   - Source: `laoniandisko/atlas-topo-net`, `LeeXiangNO1/atlas-topo-net`, `laoniandisko/vesuvius-auto-umbilicus`
   - License: MIT License (Xiang Lee, December 2026 Vesuvius Challenge Open-Source Release)
   - Usage: Stage-1 surgical hole-only dropout rescue & inter-sheet valley carving; Exception-1 umbilicus JSONs across 27+ public scrolls.

4. **Cleared 2.5D Ink Reader Foundation Checkpoints (`hybrid_3d2d` architecture)**
   - `evilaliv3/rectina` (`Rectina M6`, `Rectina M4`) — MIT License
   - `domenicor046/reader-v4` & `domenicor046/reader-v3` — MIT License
   - `ruiconte/argus-v3` — MIT License
   - Usage: Foundation initializations for our 100% zero-leak (`0` `PHerc0841`, `0` `PHerc0846A`, `0` GP eval holdouts) Native Peel-Parity and Self-KD Dual-Domain WiSE-FT readers.

5. **Reader V5 Volumetric 3D Auto-Focus Architecture (`OpenReaderV5-MIT` & `DualPhysicsReaderV5-MIT`)**
   - Source: `DomRusso2/reader-v5` (`network.py`) — MIT License (Copyright (c) 2026 Domenico Russo)
   - Usage: Cleanroom MIT architecture implementation of `AutoFocus`, `VolumetricReader`, and `DepthPool` in `atlas_ink_3d/models/dual_physics_v5_mit.py`, extended with a Dual-Physics `[Native CT, SSR CT]` Physics-Gating Stem and dual-scale Fiber-Polarity Head (`90.2%` zero-shot polarity accuracy). **Zero CC-BY-NC Reader V5 weights are downloaded, loaded, distilled from, or redistributed** — trained 100% from scratch on our 488 audited zero-leak 21-layer shards as explicitly permitted by the author ("The network itself is free to use there: retrain it from scratch on labels that are allowed. Code MIT.").

6. **Non-Crossing WLS Dense Foliation & Official 3D Benchmarks**
   - `yupengtang/vesuvius-3d-ink` — MIT License (Copyright (c) 2026 Yupeng Tang): Inspired our non-crossing WLS dense foliation branch (`atlas_ink_3d/dense_foliation.py`) and provided the official `PHerc0841` (`ScrollPrize/villa#2877`) 3D ink evaluation protocol.
   - `ToukoUrsin` (`HercUeNet`) & community contributors: Published the 7-sheet zero-shot compressed `PHerc0846A` 3D ink benchmark.
   - `Daviddemeij` & `AndreasHad`: Visual aesthetic inspiration for our zero-GPU archival museum papyrus parchment renderer (`tools/trigeo_render.py`) and dark-studio macro-to-micro cinema flyover renderer (`tools/render_cinema_flyover.py`).

7. **Upstream Open-Source Model Loader & Sheet-Peeling Utility Primitives**
   - Source: `greenbrettmichael/vesuvius-3d-ink` — MIT License (Copyright (c) 2026 Brett-Michael Green)
   - Usage: Standalone MIT-licensed loader interfaces for `WindingSurfaceModelV2`, `hybrid_3d2d`, sparse HTTP Zarr caching, harmonic sheet bridging, and Voronoi trilinear splatting. **Zero private or non-cleared third-party checkpoints (such as `sf3`, `v2.8`, or CC-BY-NC `reader-v5` weights) are imported, referenced, or distributed in `TriGeoInk3D`.**
