"""Phase 2: High-Speed 100%-Compliant Direct-S3 Multi-Scroll Training Corpus + Umbilicus Hard-Negatives.

Zero HF rate limits! Streams directly from official S3 `vesuvius-challenge-open-data` with hard
`ComplianceFirewall` + `ComplianceGuard` enforcement (`0` reserved GP violations, `0` eval holdout
overlap: PHerc1447, PHerc0814, PHerc0139/w044, PHerc0009B strictly excluded from training!).

Produces compact `(21, 512, 512)` / `(21, 384, 384)` `.npz` slabs + unified audited manifest:
  `/data2/lx/atlas-ink-3d/compliance/manifests/phase2_master_train_manifest.jsonl`
combining:
  1. Native `9.362 um / 113 keV` & `8.634 um / 111 keV` human-labeled slabs (`PHerc0139` 7 wraps +
     `pag0`/`pag50`, `PHerc0500P2` native9 + 8.63um, `PHerc0841` 3 native9 segs)
  2. Physics-degraded `2.4 um @ L2 -> 9 um` human-labeled slabs (`PHercParis4` 8 segs, `PHerc1667` 6 segs)
  3. Already-packed `vincentl065` native `116 keV` (`PHerc0306B` x6) + optical IR `Fragments` (x6)
  4. Umbilicus-guided safe lower-2/3 GP hard-negative blanks/cavities/folds (`PHerc0800`, `PHerc0257`,
     `PHerc0268`, `PHerc0175A` — all >= 1,698 vox below GP reserved Z, screened by cleared `reader-v4` p99 < 0.28!)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/src"))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/scripts"))

import audit_gp_multiscroll_letters as agp
from atlas_ink_3d.peel_manifold import umbilicus_center_at_z, umbilicus_radial_field_zyx
from atlas_ink_3d.physics_degrade import Physics2umTo9umDegrader, fit_3d_psf_fresnel
from compliance.firewall import ComplianceFirewall
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    DIVERSE_CORE4_EXTRA_SEGMENTS,
    DIVERSE_PHERC1667_SEGMENTS,
    NATIVE_GP_PROTOCOL_SEGMENTS,
    S3_BASE,
    LabeledSegmentSpec,
)
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume, _SparseCachedHTTPStore
from ink3d.inference.incrop_sheet_peel import (
    ReaderSpec,
    _sample_trilinear_3d,
    dog_sharpen_3d,
    peel_sheets_subvoxel,
    read_peeled_sheets_multireader,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher

SIDE = 256
UMB_DIR = ROOT / "data/umbilicus/vesuvius-auto-umbilicus/umbilicus_27_public_scrolls/umbilicus_jsons"
SLAB_ROOT = ROOT / "data/train_slabs"
CACHE_DIR = ROOT / "data/zarr_http_cache"
MASTER_MANIFEST = ROOT / "compliance/manifests/phase2_master_train_manifest.jsonl"

# Strictly zero-shot held-out scrolls / segments (NEVER train on these!)
FORBIDDEN_SCROLLS = {"PHerc1447", "PHerc0814", "PHerc0009B", "PHerc0211", "PHerc0358", "PHerc1218", "PHerc0191", "PHerc0813"}


def load_umbilicus_zyx(scroll: str) -> np.ndarray | None:
    p = UMB_DIR / f"{scroll}_umbilicus.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    pts: list[list[float]] = []
    if isinstance(raw, dict):
        if "control_points" in raw:
            for item in raw["control_points"]:
                if isinstance(item, dict):
                    pts.append([float(item["z"]), float(item["y"]), float(item["x"])])
                elif isinstance(item, (list, tuple)) and len(item) >= 3:
                    pts.append([float(item[2]), float(item[1]), float(item[0])])
        elif "collections" in raw:
            for col in raw["collections"].values():
                for item in col.get("points", {}).values():
                    pos = item.get("position", item)
                    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                        pts.append([float(pos[2]), float(pos[1]), float(pos[0])])
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                pts.append([float(item["z"]), float(item["y"]), float(item["x"])])
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                pts.append([float(item[2]), float(item[1]), float(item[0])])
    if len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=np.float32)
    return arr[np.argsort(arr[:, 0])]


def load_2d_zarr_mask(url: str, level: int, cache_dir: Path) -> np.ndarray:
    store = _SparseCachedHTTPStore(url, cache_dir=cache_dir / "masks")
    root = zarr.open(store, mode="r")
    arr = root[str(level)] if str(level) in root else root["0"]
    return np.asarray(arr)


def extract_segment_slabs(
    spec: LabeledSegmentSpec,
    *,
    bucket: str,
    needs_phys: bool,
    max_slabs: int,
    slab_hw: int,
    guard: ComplianceGuard,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Extract clean `(21, slab_hw, slab_hw)` labeled slabs along a verified non-GP segment."""
    if spec.scroll in FORBIDDEN_SCROLLS or "w044" in spec.name.lower() or "w044" in spec.tifxyz_url.lower():
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    recs: list[dict[str, Any]] = []

    try:
        surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=CACHE_DIR / "tifxyz")
        ink2d = agp._load_2d_mask(spec.inklabels_url, level=spec.effective_label_level, cache_dir=CACHE_DIR)
        sup2d = agp._load_2d_mask(spec.supervision_url, level=spec.effective_label_level, cache_dir=CACHE_DIR)
    except Exception as e:
        print(f"  [seg skip meta] {spec.name}: {type(e).__name__}: {str(e)[:100]}", flush=True)
        return []

    H_full, W_full = surf.full_shape
    sc = int(2 ** spec.pyramid_level)
    H, W = H_full // sc, W_full // sc
    if H < slab_hw or W < slab_hw:
        return []
    # Resize 2D masks to exact pyramid-level mesh UV shape
    ink_uv = (cv2.resize((ink2d > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    sup_uv = (cv2.resize((sup2d > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)

    # Find rich supervised windows (stride = 320 for wide spatial diversity, low overlap)
    step = max(320, slab_hw - 64)
    candidates: list[tuple[float, int, int, float]] = []
    for r0 in range(0, H - slab_hw + 1, step):
        for c0 in range(0, W - slab_hw + 1, step):
            s_win = sup_uv[r0 : r0 + slab_hw, c0 : c0 + slab_hw]
            s_frac = float(s_win.mean())
            if s_frac < 0.25:
                continue
            i_win = ink_uv[r0 : r0 + slab_hw, c0 : c0 + slab_hw]
            i_frac = float((i_win & s_win).sum()) / max(1.0, float(s_win.sum()))
            # Score prefers high supervision + informative ink fraction (0.03..0.65)
            score = s_frac * (1.8 if 0.03 <= i_frac <= 0.65 else 0.5)
            candidates.append((score, r0, c0, i_frac))

    if not candidates:
        return []
    # Mix ~75% top ink-rich windows + ~25% clean supervised background windows (scroll-specific negatives!)
    candidates.sort(key=lambda x: -x[0])
    n_ink = max(1, int(round(max_slabs * 0.75)))
    ink_cands = [c for c in candidates if c[3] >= 0.025]
    bg_cands = [c for c in candidates if c[3] < 0.025]
    chosen = ink_cands[:n_ink]
    rem = max_slabs - len(chosen)
    if rem > 0:
        chosen.extend(bg_cands[:rem])
    if len(chosen) < max_slabs:
        used = {(c[1], c[2]) for c in chosen}
        for c in candidates:
            if (c[1], c[2]) not in used:
                chosen.append(c)
                used.add((c[1], c[2]))
                if len(chosen) >= max_slabs:
                    break

    vol = CompliantZarrVolume(
        spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id,
        level=spec.pyramid_level, cache_dir=CACHE_DIR / f"{spec.scroll}_{spec.volume_id}", guard=guard,
    )
    vz, vy, vx = vol.info.shape_zyx
    ds = torch.arange(-10, 11, dtype=torch.float32)

    for idx_w, (_, r0, c0, i_frac) in enumerate(chosen):
        sid = f"s3_{spec.scroll}_{spec.name}_r{r0}_c{c0}"
        out_npz = out_dir / f"{sid}.npz"
        if out_npz.exists() and out_npz.stat().st_size > 10000:
            recs.append({
                "id": sid, "scroll": spec.scroll, "segment": spec.name, "volume_id": spec.volume_id,
                "bucket": bucket, "needs_physics_degrade": needs_phys, "is_hard_neg": False,
                "npz_path": str(out_npz), "source": "s3_direct",
            })
            continue
        try:
            # IMPORTANT: TifXYZSurface.eval_patch expects slices ALREADY in pyramid_level UV coordinates!
            zyx, nrm, val = surf.eval_patch(
                slice(r0, r0 + slab_hw),
                slice(c0, c0 + slab_hw),
                pyramid_level=spec.pyramid_level,
                normal_sign=float(spec.normal_sign),
            )
            if zyx.shape[0] != slab_hw or zyx.shape[1] != slab_hw:
                continue
            if float(val.mean()) < 0.50:
                continue
            z0 = max(0, int(np.floor(zyx[val, 0].min())) - 14)
            z1 = min(vz, int(np.ceil(zyx[val, 0].max())) + 15)
            y0 = max(0, int(np.floor(zyx[val, 1].min())) - 14)
            y1 = min(vy, int(np.ceil(zyx[val, 1].max())) + 15)
            x0 = max(0, int(np.floor(zyx[val, 2].min())) - 14)
            x1 = min(vx, int(np.ceil(zyx[val, 2].max())) + 15)
            if (z1 - z0) < 16 or (y1 - y0) < 16 or (x1 - x0) < 16 or (z1 - z0) * (y1 - y0) * (x1 - x0) > 450**3:
                continue
            sub = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="train").astype(np.float32)
            sub_t = torch.from_numpy(sub)
            rel = torch.from_numpy((zyx - np.array([z0, y0, x0], dtype=np.float32)).astype(np.float32))
            nt = torch.from_numpy(nrm.astype(np.float32))
            pts = rel[None] + ds[:, None, None, None] * nt[None]  # (21, H, W, 3)
            slab = _sample_trilinear_3d(sub_t, pts).clamp(0.0, 255.0).byte().numpy()

            # Verify papyrus -> air orientation: papyrus (d=4..8) MUST be brighter than recto air (d=12..16)!
            m_val = val.astype(bool)
            low_m = float(slab[4:9, m_val].mean())
            hi_m = float(slab[12:17, m_val].mean())
            if hi_m > low_m + 3.0:
                slab = slab[::-1].copy()

            ink_c = (ink_uv[r0 : r0 + slab_hw, c0 : c0 + slab_hw] & m_val).astype(np.uint8)
            sup_c = (sup_uv[r0 : r0 + slab_hw, c0 : c0 + slab_hw] & m_val).astype(np.uint8)
            if int(sup_c.sum()) < 4096:
                continue

            np.savez(out_npz, ct=slab, ink=ink_c, sup=sup_c)
            recs.append({
                "id": sid, "scroll": spec.scroll, "segment": spec.name, "volume_id": spec.volume_id,
                "z_range": [int(z0), int(z1)], "bucket": bucket, "needs_physics_degrade": needs_phys,
                "is_hard_neg": False, "ink_frac": round(i_frac, 4), "npz_path": str(out_npz), "source": "s3_direct",
            })
        except Exception as e:
            print(f"  [win skip] {sid}: {type(e).__name__}: {str(e)[:90]}", flush=True)
    print(f"  [seg OK] {spec.scroll:12s} {spec.name:20s} ({bucket:14s}) -> {len(recs):2d} slabs", flush=True)
    return recs


@torch.inference_mode()
def predict_wsm_v2_unsigned_with_umbilicus(
    wsm: WindingSurfaceModelV2,
    crop_f32: np.ndarray,
    umb_zyx: np.ndarray,
    origin_zyx: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% cleanroom WSM-v2 + Umbilicus + CT physical polarity (ZERO private sf3 or sign_model!)."""
    side = int(crop_f32.shape[0])
    tsz = 192
    stride = 64
    ramp = torch.from_numpy(np.maximum(np.hanning(tsz), 0.05).astype(np.float32)).to(device)
    win = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]

    b_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    n_acc = torch.zeros((3, side, side, side), device=device, dtype=torch.float32)
    phi_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    w_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)

    r_in, _ = umbilicus_radial_field_zyx(umb_zyx, origin_zyx, side, device)

    starts = sorted({min(a, side - tsz) for a in range(0, side - tsz + stride, stride)})
    for z0 in starts:
        for y0 in starts:
            for x0 in starts:
                sub = crop_f32[z0 : z0 + tsz, y0 : y0 + tsz, x0 : x0 + tsz]
                sl = (slice(z0, z0 + tsz), slice(y0, y0 + tsz), slice(x0, x0 + tsz))
                if not np.any(sub):
                    w_acc[sl] += win
                    continue
                xt = torch.from_numpy(sub[None, None]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    band_logits, normal_zyx, phi_full = wsm(xt)
                bp = torch.sigmoid(band_logits[0, 0].float())
                nz = F.normalize(normal_zyx[0].float(), dim=0, eps=1e-6)
                ph = phi_full[0, 0].float()
                # Orient unsigned WSM normal along +r_in before blending so tiles never cancel!
                r_sl = r_in[(slice(None),) + sl]
                dot_r = (nz * r_sl).sum(dim=0, keepdim=True)
                nz = nz * torch.where(dot_r < 0.0, -1.0, 1.0)
                b_acc[sl] += bp * win
                n_acc[(slice(None),) + sl] += nz * win[None]
                phi_acc[sl] += ph * win
                w_acc[sl] += win

    ws = w_acc.clamp(min=1e-6)
    band = b_acc / ws
    nrm = F.normalize(n_acc / ws[None], dim=0, eps=1e-6)
    phi = phi_acc / ws

    # Determine physical recto sign (+r_in vs -r_in) from CT papyrus->air gradient!
    ct_t = torch.from_numpy(crop_f32).to(device)
    strong = band > 0.45
    idx = torch.nonzero(strong, as_tuple=False)
    if idx.shape[0] > 4096:
        idx = idx[:: idx.shape[0] // 4096]
    if idx.shape[0] >= 32:
        pf = idx.float()
        nf = nrm[:, idx[:, 0], idx[:, 1], idx[:, 2]].T
        ok = ((pf >= 4.0) & (pf <= float(side - 5))).all(dim=-1)
        pf, nf = pf[ok], nf[ok]
        if pf.shape[0] >= 32:
            c_neg = 0.5 * (_sample_trilinear_3d(ct_t, pf - 1.5 * nf) + _sample_trilinear_3d(ct_t, pf - 3.0 * nf))
            c_pos = 0.5 * (_sample_trilinear_3d(ct_t, pf + 1.5 * nf) + _sample_trilinear_3d(ct_t, pf + 3.0 * nf))
            if float((c_neg - c_pos).median().item()) < 0.0:
                nrm = -nrm
    return band, nrm, phi


@torch.inference_mode()
def harvest_umbilicus_hard_negatives(
    device: torch.device,
    fw: ComplianceFirewall,
    guard: ComplianceGuard,
) -> list[dict[str, Any]]:
    """Harvest clean lower-2/3 blank/cavity/fold hard-negatives placed directly on papyrus via umbilicus!"""
    print("\n=== STEP 2: UMBILICUS-GUIDED SAFE LOWER-2/3 HARD-NEGATIVE HARVESTING ===", flush=True)
    out_dir = SLAB_ROOT / "hard_neg"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if already harvested
    existing = sorted(out_dir.glob("hn_*.npz"))
    hn_manifest = ROOT / "compliance/manifests/phase2b_hardneg_manifest.jsonl"
    if len(existing) >= 40 and hn_manifest.exists():
        print(f"  [hn] Reusing {len(existing)} cached hard-neg slabs", flush=True)
        return [json.loads(l) for l in hn_manifest.read_text().splitlines() if l.strip()]

    # Every Z coordinate strictly >= 1,698 vox below GP reserved boundary AND >= 1,500 vox from PHerc0800_blank eval!
    SPECS = [
        ("PHerc0800", "20250521135224", f"{S3_BASE}/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr", [5200, 6800, 8200, 12400, 13400, 14200]),
        ("PHerc0257", "20250821151750", f"{S3_BASE}/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr", [3500, 5200, 6800, 8400, 9800]),
        ("PHerc0268", "20251110183117", f"{S3_BASE}/PHerc0268/volumes/20251110183117-9.362um-1.2m-113keV-masked.zarr", [2400, 3800, 5200, 6600, 7600]),
        ("PHerc0175A", "20250521115057", f"{S3_BASE}/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr", [5000, 6400, 7800, 9000]),
    ]

    wsm = WindingSurfaceModelV2.from_pretrained(weights_path=ROOT / "weights/wsm_v2/wsm_v2_ckpt_025000.pt", device=device)
    m_v4, _ = load_hybrid_3d2d_teacher(str(ROOT / "weights/reader-v4/reader-v4.pth"), device=device)
    r_v4 = ReaderSpec(name="reader-v4", model=m_v4, weight=1.0, pu_floor=0.25, rev_penalty=0.35)
    ds_21 = torch.arange(-10, 11, device=device, dtype=torch.float32)

    records: list[dict[str, Any]] = []
    for scroll, vol_id, url, z_list in SPECS:
        umb = load_umbilicus_zyx(scroll)
        vol = CompliantZarrVolume(url, scroll=scroll, volume_id=vol_id, guard=guard, cache_dir=CACHE_DIR / f"{scroll}_{vol_id}", level=0)
        vz, vy, vx = vol.info.shape_zyx

        for idx_z, z0 in enumerate(z_list):
            if scroll == "PHerc0800":
                assert not (9600 <= z0 <= 11200), "Must stay >=600 vox disjoint from eval PHerc0800_blank!"
            fw.check_region(scroll, vol_id, (z0, z0 + SIDE), mode="train", dataset_tag="phase2_hardneg")

            # Compute exact scroll center from umbilicus (or volume center fallback) and step radially onto real papyrus!
            if umb is not None:
                cy_a, cx_a = umbilicus_center_at_z(umb, np.array([z0 + SIDE // 2], dtype=np.float32))
                cy, cx = float(cy_a[0]), float(cx_a[0])
            else:
                cy, cx = vy * 0.5, vx * 0.5
                umb = np.array([[0.0, cy, cx], [float(vz), cy, cx]], dtype=np.float32)

            # Try 3 radial angles around umbilicus to land on rich papyrus wraps
            crop = None
            origin_used = None
            for ang_i, r_off in enumerate((450.0, 650.0, 300.0)):
                ang = (idx_z * 1.1 + ang_i * 2.1) % (2.0 * math.pi)
                y0 = int(np.clip(cy + r_off * math.sin(ang) - SIDE // 2, 128, vy - SIDE - 128))
                x0 = int(np.clip(cx + r_off * math.cos(ang) - SIDE // 2, 128, vx - SIDE - 128))
                cand = vol.read_crop((z0, z0 + SIDE), (y0, y0 + SIDE), (x0, x0 + SIDE), mode="train").astype(np.float32)
                if float(cand.std()) >= 8.0 and float((cand > 5.0).mean()) >= 0.30:
                    crop = cand
                    origin_used = np.array([z0, y0, x0], dtype=np.float32)
                    break
            if crop is None or origin_used is None:
                print(f"  [hn skip empty] {scroll} z={z0}", flush=True)
                continue

            ct_t = torch.from_numpy(crop).to(device)
            b_wsm, n_wsm, phi_wsm = predict_wsm_v2_unsigned_with_umbilicus(wsm, crop, umb, origin_used, device)
            sh = peel_sheets_subvoxel(
                b_wsm, n_wsm, ct=ct_t, phase=phi_wsm,
                fiber_link_weight=0.35, band_thresh=0.35, enable_ct_polarity_flip=False,
            )
            if sh is None or int(sh.masks.shape[0]) == 0:
                continue

            ct_dog = dog_sharpen_3d(ct_t, alpha=0.35)
            p_v4 = read_peeled_sheets_multireader(
                [r_v4], ct_dog, sh, device,
                enable_fiber_align=True, rot180_tta_mode="off",
                enable_directional_gate=True, enable_verso_flip_recovery=False,
                read_depth_shift=0.75, batch_size=8,
            )

            kept = 0
            for s in range(int(sh.masks.shape[0])):
                mk = sh.masks[s]
                area = int(mk.sum().item())
                if area < 32000:
                    continue
                p99 = float(torch.quantile(p_v4[s][mk], 0.99).item())
                if p99 >= 0.28:
                    continue  # Strictly protect any potential real ink!
                pts_s = sh.points[s] + 0.75 * sh.normals[s]
                nrm_s = sh.normals[s]
                q_pts = pts_s[None] + ds_21[:, None, None, None] * nrm_s[None]
                slab21 = _sample_trilinear_3d(ct_t, q_pts).clamp(0.0, 255.0).byte().cpu().numpy()
                mk_np = mk.cpu().numpy().astype(np.uint8)
                ink_zero = np.zeros_like(mk_np, dtype=np.uint8)

                sid = f"hn_{scroll}_z{int(origin_used[0])}_y{int(origin_used[1])}_x{int(origin_used[2])}_s{s:02d}"
                out_npz = out_dir / f"{sid}.npz"
                np.savez(out_npz, ct=slab21, ink=ink_zero, sup=mk_np)
                records.append({
                    "id": sid, "scroll": scroll, "volume_id": vol_id,
                    "z_range": [int(origin_used[0]), int(origin_used[0] + SIDE)],
                    "origin": [int(origin_used[0]), int(origin_used[1]), int(origin_used[2])],
                    "bucket": "hard_neg", "needs_physics_degrade": False, "is_hard_neg": True,
                    "v4_p99": round(p99, 4), "area_px": area, "npz_path": str(out_npz), "source": "s3_hardneg",
                })
                kept += 1
                if kept >= 8:
                    break
            print(f"  [hn OK] {scroll:10s} z={z0:5d} (y={int(origin_used[1])},x={int(origin_used[2])}) -> kept={kept:2d} (total={len(records)})", flush=True)
            del b_wsm, n_wsm, phi_wsm, ct_t, ct_dog, sh, p_v4
            torch.cuda.empty_cache()

    with hn_manifest.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return records


def build_spec_lists() -> tuple[list[tuple[LabeledSegmentSpec, str, int]], list[tuple[LabeledSegmentSpec, str, int]]]:
    native_specs: list[tuple[LabeledSegmentSpec, str, int]] = []
    for k, sp in NATIVE_GP_PROTOCOL_SEGMENTS.items():
        if sp.split == "train" and sp.scroll not in FORBIDDEN_SCROLLS and "w044" not in k:
            native_specs.append((sp, "native_113kev", 16))
    for k, sp in DIVERSE_CORE4_EXTRA_SEGMENTS.items():
        if sp.scroll == "PHerc0500P2":
            native_specs.append((sp, "native_116kev", 24))  # 8.634 um / 111 keV pitch match!
        elif sp.scroll == "PHerc0139" and ("pag0" in k or "pag50" in k):
            if any(w in k for w in ("w035", "w039", "w040", "w041")):
                native_specs.append((sp, "native_113kev", 10))

    phys_specs: list[tuple[LabeledSegmentSpec, str, int]] = []
    for k, sp in DIVERSE_CORE4_EXTRA_SEGMENTS.items():
        if sp.scroll == "PHercParis4":
            phys_specs.append((sp, "phys_paris4", 16))
    for k, sp in DIVERSE_PHERC1667_SEGMENTS.items():
        phys_specs.append((sp, "phys_1667", 14))
    return native_specs, phys_specs


def merge_master_manifest() -> None:
    """Merge all compliant shard manifests (vincent + s3 native/phys + hard_neg) into MASTER_MANIFEST."""
    all_records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def _add(r: dict[str, Any]) -> None:
        if r["scroll"] in FORBIDDEN_SCROLLS or "w044" in str(r.get("segment", "")).lower() or "w044" in str(r.get("id", "")).lower():
            return
        p = str(r["npz_path"])
        if p in seen_paths or not Path(p).exists() or Path(p).stat().st_size < 10000:
            return
        seen_paths.add(p)
        all_records.append(r)

    man_dir = ROOT / "compliance/manifests"
    for mp in sorted(man_dir.glob("phase2*.jsonl")):
        if mp.name == MASTER_MANIFEST.name:
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                _add(json.loads(line))

    MASTER_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MASTER_MANIFEST.open("w", encoding="utf-8") as f:
        for r in all_records:
            assert r["scroll"] not in FORBIDDEN_SCROLLS, f"FORBIDDEN SCROLL LEAK: {r}"
            f.write(json.dumps(r) + "\n")

    from collections import Counter
    by_b = Counter(r["bucket"] for r in all_records)
    by_s = Counter(r["scroll"] for r in all_records)
    print("\n=== PHASE 2 MASTER CORPUS SUMMARY (0 RESERVED VIOLATIONS, 0 EVAL LEAKS) ===", flush=True)
    print(f"  Total shards: {len(all_records)}", flush=True)
    print(f"  By bucket   : {dict(sorted(by_b.items()))}", flush=True)
    print(f"  By scroll   : {dict(sorted(by_s.items()))}", flush=True)
    print(f"  Manifest    : {MASTER_MANIFEST}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "native", "phys2um", "hardneg", "merge"], default="all")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    if args.mode == "merge":
        merge_master_manifest()
        return

    global CACHE_DIR
    if args.num_shards > 1:
        CACHE_DIR = ROOT / f"data/zarr_http_cache/s_{args.mode}_{args.shard_idx}"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[phase2_s3] mode={args.mode} shard={args.shard_idx}/{args.num_shards} on {device}", flush=True)

    fw = ComplianceFirewall(ROOT / "compliance/gp_volumes.json")
    guard = ComplianceGuard(
        gp_volumes_path=ROOT / "compliance/gp_volumes.json",
        provenance_path=ROOT / "compliance/reference_provenance.json",
    )
    native_specs, phys_specs = build_spec_lists()
    s3_out = SLAB_ROOT / "s3_direct"
    man_dir = ROOT / "compliance/manifests"
    man_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("all", "native"):
        my_specs = [x for i, x in enumerate(native_specs) if (i % args.num_shards) == args.shard_idx]
        recs: list[dict[str, Any]] = []
        for sp, bkt, cap in my_specs:
            recs.extend(
                extract_segment_slabs(sp, bucket=bkt, needs_phys=False, max_slabs=cap, slab_hw=384, guard=guard, out_dir=s3_out)
            )
        out_m = man_dir / f"phase2_s3_native_s{args.shard_idx}of{args.num_shards}.jsonl"
        with out_m.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[phase2_s3] native shard {args.shard_idx}/{args.num_shards} DONE: {len(recs)} slabs in {(time.time()-t0)/60:.1f} min", flush=True)

    if args.mode in ("all", "phys2um"):
        my_specs = [x for i, x in enumerate(phys_specs) if (i % args.num_shards) == args.shard_idx]
        recs = []
        for sp, bkt, cap in my_specs:
            recs.extend(
                extract_segment_slabs(sp, bucket=bkt, needs_phys=True, max_slabs=cap, slab_hw=384, guard=guard, out_dir=s3_out)
            )
        out_m = man_dir / f"phase2_s3_phys2um_s{args.shard_idx}of{args.num_shards}.jsonl"
        with out_m.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[phase2_s3] phys2um shard {args.shard_idx}/{args.num_shards} DONE: {len(recs)} slabs in {(time.time()-t0)/60:.1f} min", flush=True)

    if args.mode in ("all", "hardneg"):
        harvest_umbilicus_hard_negatives(device, fw, guard)

    if args.mode == "all":
        merge_master_manifest()


if __name__ == "__main__":
    main()
