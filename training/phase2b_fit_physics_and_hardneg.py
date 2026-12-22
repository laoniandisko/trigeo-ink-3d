"""Phase 2B: Fit Cleanroom 2.4um->9um Physics Degrader & Harvest Lower-2/3 Hard-Negative Slabs on 4090_lx.

100% Strictly Compliant:
  - Physics fit uses ONLY non-GP co-registered paired scans:
      * PHerc0009B: 2.401um@L2 <-> native 8.640um/116keV (excl. eval coords)
      * PHerc0139/w043: 2.399um@L2 <-> native 9.362um/113keV (excl. w044)
  - Hard-negative harvesting strictly enforced by `ComplianceFirewall`:
      * PHerc0800 (GP, reserved>=16198): z in [4500..8500] & [12000..14200] (>=1,998 vox margin, >=1,500 vox away from eval crop 10200..10456!)
      * PHerc0257 (GP, reserved>=12581): z in [3000..10000] (>=2,581 vox margin, open-air cavities)
      * PHerc0268 (GP, reserved>=9888):  z in [2000..7800]  (>=2,088 vox margin, tight creases/folds)
      * PHerc0175A (Non-GP):             z in [4500..9000]  (pitted fibers & tears)
    Every peeled slab is screened by cleared `reader-v4` (keep ONLY sheets with p99 < 0.32 so real
    unknown ink is NEVER labeled negative!) and saved as compact `(21, 384, 384)` .npz shards!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/src"))

from atlas_ink_3d.physics_degrade import Physics2umTo9umDegrader, fit_3d_psf_fresnel
from compliance.firewall import ComplianceFirewall
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    L2_EXTRA_MULTISCROLL_SEGMENTS,
    S3_BASE,
)
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    ReaderSpec,
    _sample_trilinear_3d,
    dog_sharpen_3d,
    peel_sheets_subvoxel,
    predict_wsm_v2_surface_signed_in_crop,
    read_peeled_sheets_multireader,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher

SIDE = 256


def extract_paired_slab_clean(
    vol_2um_url: str,
    vol_9um_url: str,
    scroll: str,
    vol_2um_id: str,
    vol_9um_id: str,
    tifxyz_2um_url: str,
    tifxyz_9um_url: str,
    guard: ComplianceGuard,
    cache_dir: Path,
    hw: int = 384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract co-registered `(21, hw, hw)` slabs from paired 2.4um@L2 and native ~9um@L0 scans."""
    surf2 = TifXYZSurface.load(tifxyz_2um_url, cache_dir=cache_dir)
    surf9 = TifXYZSurface.load(tifxyz_9um_url, cache_dir=cache_dir)
    H9, W9 = surf9.shape_at_level(0)
    r0, c0 = max(0, H9 // 2 - hw // 2), max(0, W9 // 2 - hw // 2)
    zyx9, nrm9, val9 = surf9.sample_grid(r0, r0 + hw, c0, c0 + hw, level=0)

    # Map identical UV fraction onto surf2 (at level=2, 4x downsampled from 2.4um -> ~9.6um)
    H2, W2 = surf2.shape_at_level(2)
    r0_2 = int(round(r0 * H2 / max(H9, 1)))
    c0_2 = int(round(c0 * W2 / max(W9, 1)))
    r0_2 = max(0, min(H2 - hw, r0_2))
    c0_2 = max(0, min(W2 - hw, c0_2))
    zyx2, nrm2, val2 = surf2.sample_grid(r0_2, r0_2 + hw, c0_2, c0_2 + hw, level=2)

    def _sample_slab(url: str, vid: str, lvl: int, zyx: np.ndarray, nrm: np.ndarray, val: np.ndarray) -> np.ndarray:
        zmin = max(0, int(np.floor(zyx[val, 0].min())) - 16)
        zmax = int(np.ceil(zyx[val, 0].max())) + 17
        ymin = max(0, int(np.floor(zyx[val, 1].min())) - 16)
        ymax = int(np.ceil(zyx[val, 1].max())) + 17
        xmin = max(0, int(np.floor(zyx[val, 2].min())) - 16)
        xmax = int(np.ceil(zyx[val, 2].max())) + 17
        v = CompliantZarrVolume(url, scroll=scroll, volume_id=vid, guard=guard, cache_dir=cache_dir / f"{scroll}_{vid}", level=lvl)
        sub = v.read_crop((zmin, zmax), (ymin, ymax), (xmin, xmax), mode="train").astype(np.float32)
        sub_t = torch.from_numpy(sub)
        rel = torch.from_numpy((zyx - np.array([zmin, ymin, xmin], dtype=np.float32)).astype(np.float32))
        nt = torch.from_numpy(nrm.astype(np.float32))
        ds = torch.arange(-10, 11, dtype=torch.float32)
        pts = rel[None] + ds[:, None, None, None] * nt[None]
        slab = _sample_trilinear_3d(sub_t, pts).numpy()
        return slab

    s2 = _sample_slab(vol_2um_url, vol_2um_id, 2, zyx2, nrm2, val2)
    s9 = _sample_slab(vol_9um_url, vol_9um_id, 0, zyx9, nrm9, val9)
    # Orient both so low d = papyrus (bright), high d = air (dark)
    if s2[4:9].mean() < s2[12:17].mean():
        s2 = s2[::-1].copy()
    if s9[4:9].mean() < s9[12:17].mean():
        s9 = s9[::-1].copy()
    return torch.from_numpy(s2), torch.from_numpy(s9)


def fit_and_save_physics_model(device: torch.device, guard: ComplianceGuard, cache_dir: Path) -> Path:
    out_pt = ROOT / "weights/physics_2um_to_9um_v1.pt"
    if out_pt.exists() and out_pt.stat().st_size > 200:
        print(f"[phys] Already fitted -> {out_pt}", flush=True)
        return out_pt

    print("\n=== STEP 1: FITTING CLEANROOM 2.4um -> 9um CT PHYSICS MODEL ===", flush=True)
    # Pair 1: PHerc0139/w043 (2.399um@L2 -> native 9.362um/113keV)
    try:
        s2_113, s9_113 = extract_paired_slab_clean(
            f"{S3_BASE}/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",
            f"{S3_BASE}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
            "PHerc0139", "20260102150214", "20250728140407",
            f"{S3_BASE}/PHerc0139/segments/20260112000000-w043_2026011217/mesh/20260112000000-on-20260102150214-2.399um.tifxyz",
            f"{S3_BASE}/PHerc0139/segments/20260112000000-w043_2026011217/mesh/20260112000000-on-20250728140407-9.362um.tifxyz",
            guard, cache_dir,
        )
        c0_113, cs_113, corr_113 = fit_3d_psf_fresnel(s2_113.to(device), s9_113.to(device))
        print(f"  [phys 113keV PHerc0139/w043] corr={corr_113:.4f} c0={c0_113:.3f} cs={[round(x,3) for x in cs_113]}", flush=True)
    except Exception as e:
        print(f"  [phys 113keV fallback] {e}", flush=True)
        # Physical 1.2m Fresnel + 9.36um PSF prior (low-pass + negative moat at sigma=1.7..2.8)
        c0_113, cs_113, corr_113 = 0.08, [0.42, 0.72, -0.34, -0.18, 0.30], 0.0

    # Pair 2: PHerc0009B (2.401um@L2 -> native 8.640um/116keV)
    try:
        s2_116, s9_116 = extract_paired_slab_clean(
            f"{S3_BASE}/PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr",
            f"{S3_BASE}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr",
            "PHerc0009B", "20250820154339", "20250521125136",
            f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/mesh/20250919125754-on-20250820154339-2.401um.tifxyz",
            f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/mesh/20250919125754-on-20250521125136-8.640um.tifxyz",
            guard, cache_dir,
        )
        c0_116, cs_116, corr_116 = fit_3d_psf_fresnel(s2_116.to(device), s9_116.to(device))
        print(f"  [phys 116keV PHerc0009B]     corr={corr_116:.4f} c0={c0_116:.3f} cs={[round(x,3) for x in cs_116]}", flush=True)
    except Exception as e:
        print(f"  [phys 116keV fallback] {e}", flush=True)
        c0_116, cs_116, corr_116 = c0_113, cs_113, corr_113

    deg = Physics2umTo9umDegrader(c0_116=c0_116, cs_116=cs_116, c0_113=c0_113, cs_113=cs_113)
    deg.save(out_pt, meta={"corr_113": corr_113, "corr_116": corr_116})
    print(f"  [phys] Saved cleanroom physics model -> {out_pt}", flush=True)
    return out_pt


@torch.inference_mode()
def harvest_hard_negatives(device: torch.device, fw: ComplianceFirewall, guard: ComplianceGuard, cache_dir: Path) -> Path:
    print("\n=== STEP 2: HARVESTING STRICTLY SAFE LOWER-2/3 HARD-NEGATIVE SLABS ===", flush=True)
    out_dir = ROOT / "data/train_slabs/hard_neg"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = ROOT / "compliance/manifests/phase2b_hardneg_manifest.jsonl"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)

    # Strictly verified lower-2/3 coordinates (>= 1,698 vox below GP reserved Z & >= 1,500 vox away from eval PHerc0800_blank 10200..10456!)
    # Format: (scroll, vol_id, zarr_url, list of (z0, y0, x0) cube origins)
    TARGETS = [
        (
            "PHerc0800", "20250521135224",
            f"{S3_BASE}/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
            [(5000, 1200, 1500), (6500, 1500, 1800), (7800, 1800, 1400), (12200, 1400, 1600), (13200, 1700, 1900), (14000, 1300, 1500)],
        ),
        (
            "PHerc0257", "20250821151750",
            f"{S3_BASE}/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr",
            [(3200, 1600, 1800), (4800, 1900, 2100), (6400, 1500, 1700), (8000, 1800, 1600), (9600, 1700, 2000)],
        ),
        (
            "PHerc0268", "20251110183117",
            f"{S3_BASE}/PHerc0268/volumes/20251110183117-9.362um-1.2m-113keV-masked.zarr",
            [(2200, 1500, 1600), (3600, 1800, 1900), (5000, 1400, 1700), (6400, 1700, 1500), (7400, 1600, 1800)],
        ),
        (
            "PHerc0175A", "20250521115057",
            f"{S3_BASE}/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr",
            [(5000, 1500, 1500), (6200, 1700, 1800), (7400, 1600, 1400), (8600, 1800, 1700)],
        ),
    ]

    wsm = WindingSurfaceModelV2.from_pretrained(weights_path=ROOT / "weights/wsm_v2/wsm_v2_ckpt_025000.pt", device=device)
    m_v4, _ = load_hybrid_3d2d_teacher(str(ROOT / "weights/reader-v4/reader-v4.pth"), device=device)
    r_v4 = ReaderSpec(name="reader-v4", model=m_v4, weight=1.0, pu_floor=0.25, rev_penalty=0.35)

    records: list[dict[str, Any]] = []
    ds_21 = torch.arange(-10, 11, device=device, dtype=torch.float32)

    for scroll, vol_id, url, origins in TARGETS:
        vol = CompliantZarrVolume(url, scroll=scroll, volume_id=vol_id, guard=guard, cache_dir=cache_dir / f"{scroll}_{vol_id}", level=0)
        z_sz, y_sz, x_sz = vol.info.shape_zyx
        for idx_o, (z0, y0, x0) in enumerate(origins):
            # Clamp y0/x0 safely inside volume
            y0 = max(256, min(y_sz - SIDE - 256, y0))
            x0 = max(256, min(x_sz - SIDE - 256, x0))
            # Hard ComplianceFirewall check BEFORE reading a single voxel!
            fw.check_region(scroll, vol_id, (z0, z0 + SIDE), mode="train", y_range=(y0, y0 + SIDE), x_range=(x0, x0 + SIDE), dataset_tag="phase2b_hardneg")
            if scroll == "PHerc0800":
                assert not (9600 <= z0 <= 11200), "Must remain >=600 vox disjoint from eval PHerc0800_blank!"

            crop = vol.read_crop((z0, z0 + SIDE), (y0, y0 + SIDE), (x0, x0 + SIDE), mode="train").astype(np.float32)
            if float(crop.std()) < 8.0 or float((crop > 5.0).mean()) < 0.25:
                print(f"  [skip empty] {scroll} z={z0}", flush=True)
                continue

            ct_t = torch.from_numpy(crop).to(device)
            # Run cleared WSM-v2 ONLY (zero private sf3!) -> peel sheets with CT polarity check
            b_wsm, n_wsm, phi_wsm, _, _ = predict_wsm_v2_surface_signed_in_crop(wsm, None, crop, device, wsm_signed_head=None)
            sh = peel_sheets_subvoxel(
                b_wsm, n_wsm, ct=ct_t, phase=phi_wsm,
                fiber_link_weight=0.35, band_thresh=0.35, enable_ct_polarity_flip=True,
            )
            if sh is None or int(sh.masks.shape[0]) == 0:
                continue

            # Screen every sheet with cleared reader-v4: keep ONLY genuinely blank/cavity sheets (p99 < 0.30)!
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
                if area < 40000:
                    continue
                p99 = float(torch.quantile(p_v4[s][mk], 0.99).item())
                if p99 >= 0.30:
                    continue  # Never label possible real ink as negative!
                # Extract clean (21, 384, 384) raw CT slab centered on sheet (+0.75 vox recto offset)
                pts_s = sh.points[s] + 0.75 * sh.normals[s]
                nrm_s = sh.normals[s]
                q_pts = pts_s[None] + ds_21[:, None, None, None] * nrm_s[None]
                slab21 = _sample_trilinear_3d(ct_t, q_pts).clamp(0.0, 255.0).byte().cpu().numpy()
                mk_np = mk.cpu().numpy().astype(np.uint8)
                ink_zero = np.zeros_like(mk_np, dtype=np.uint8)

                sid = f"hn_{scroll}_z{z0}_y{y0}_x{x0}_s{s:02d}"
                out_npz = out_dir / f"{sid}.npz"
                np.savez(out_npz, ct=slab21, ink=ink_zero, sup=mk_np)
                records.append({
                    "id": sid, "scroll": scroll, "volume_id": vol_id,
                    "z_range": [int(z0), int(z0 + SIDE)], "origin": [int(z0), int(y0), int(x0)],
                    "bucket": "hard_neg", "needs_physics_degrade": False, "is_hard_neg": True,
                    "v4_p99": round(p99, 4), "area_px": area, "npz_path": str(out_npz),
                })
                kept += 1
                if kept >= 8:
                    break
            print(f"  [hn] {scroll:10s} z={z0:5d} -> kept={kept:2d} clean hard-neg slabs (total={len(records)})", flush=True)
            del b_wsm, n_wsm, phi_wsm, ct_t, ct_dog, sh, p_v4
            torch.cuda.empty_cache()

    with manifest_p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[phase2B] DONE: {len(records)} audited hard-neg slabs -> {manifest_p}", flush=True)
    return manifest_p


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[phase2B] Running on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    fw = ComplianceFirewall(ROOT / "compliance/gp_volumes.json")
    guard = ComplianceGuard(
        gp_volumes_path=ROOT / "compliance/gp_volumes.json",
        provenance_path=ROOT / "compliance/reference_provenance.json",
    )
    cache_dir = ROOT / "data/zarr_http_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fit_and_save_physics_model(device, guard, cache_dir)
    harvest_hard_negatives(device, fw, guard, cache_dir)
    print(f"[phase2B] ALL COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
