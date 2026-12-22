"""Phase 4A: Build 100%-Compliant 6-Channel 256^3 Training Cubes for Stage-3 `AtlasInkRefiner3D`.

Supports 8-GPU sharding (`--shard-idx i --num-shards 8`) and directly reads our locked Stage-2 Champion
JSON (`--config configs/atlas_ink_3d_stage2_champion.json`).

Strictly compliant non-GP native scrolls (`PHerc0139` train wraps excl. w044, `PHerc0500P2`, `PHerc0841`)
+ safe lower-2/3 GP hard-negative blanks/cavities (`PHerc0800` eval-disjoint, `PHerc0257`, `PHerc0268`, `PHerc0125`).
Every single cube passes `ComplianceFirewall` + `ComplianceGuard` (`0` reserved violations, `0` eval holdout leaks).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/src"))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/scripts"))

import audit_gp_multiscroll_letters as agp
from atlas_ink_3d.peel_manifold import (
    orient_and_fuse_surface,
    peel_sheets_enhanced,
    umbilicus_center_at_z,
)
from atlas_ink_3d.pipeline_core import (
    dog_sharpen_3d,
    fuse_probs,
    load_atlas_topo_net,
    predict_atlas_topo_in_crop,
    surgical_atn_wsm_band,
)
from compliance.firewall import ComplianceFirewall
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import DIVERSE_CORE4_EXTRA_SEGMENTS, NATIVE_GP_PROTOCOL_SEGMENTS, S3_BASE
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    ReaderSpec,
    harmonic_bridge_sheets,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher
from scripts.phase2_s3_corpus_builder import (
    CACHE_DIR,
    FORBIDDEN_SCROLLS,
    SIDE,
    load_umbilicus_zyx,
    predict_wsm_v2_unsigned_with_umbilicus,
)


def rasterize_gt_recto_and_bleed(
    zyx: np.ndarray,
    nrm: np.ndarray,
    val: np.ndarray,
    ink2d: np.ndarray,
    sup2d: np.ndarray,
    origin_zyx: np.ndarray,
    side: int = SIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize thin recto (`|d| <= 1.25`) GT ink + supervision AND off-sheet bleed zone (`3.0 <= |d| <= 5.5`)."""
    gt_ink = np.zeros((side, side, side), dtype=np.uint8)
    sup_recto = np.zeros((side, side, side), dtype=np.uint8)
    bleed_zone = np.zeros((side, side, side), dtype=np.uint8)

    rel = zyx - origin_zyx[None, None, :]
    in_b = (
        val
        & (rel[..., 0] >= 6) & (rel[..., 0] < side - 6)
        & (rel[..., 1] >= 6) & (rel[..., 1] < side - 6)
        & (rel[..., 2] >= 6) & (rel[..., 2] < side - 6)
    )
    m_sup = in_b & (sup2d > 0)
    if not np.any(m_sup):
        return gt_ink, sup_recto, bleed_zone

    p_sup = rel[m_sup]
    n_sup = nrm[m_sup]
    i_sup = (ink2d[m_sup] > 0)

    def _splat(pts: np.ndarray, mask: np.ndarray, target: np.ndarray) -> None:
        q = np.rint(pts[mask]).astype(np.int32)
        ok = (q[:, 0] >= 0) & (q[:, 0] < side) & (q[:, 1] >= 0) & (q[:, 1] < side) & (q[:, 2] >= 0) & (q[:, 2] < side)
        q = q[ok]
        target[q[:, 0], q[:, 1], q[:, 2]] = 1

    # Thin recto band: |d| <= 1.0 vox (matches exact eval_p0 mean(-1, 0, +1) + d0!)
    for d in (-1.0, -0.5, 0.0, 0.5, 1.0):
        pts_d = p_sup + d * n_sup
        _splat(pts_d, np.ones(len(p_sup), dtype=bool), sup_recto)
        if np.any(i_sup):
            _splat(pts_d, i_sup, gt_ink)

    # Off-surface inter-sheet bleed zone: 3.0 <= |d| <= 5.5 vox (matches exact eval_p0 bleed35/vr/fr!)
    for d in (-5.5, -5.0, -4.5, -4.0, -3.5, -3.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5):
        pts_d = p_sup + d * n_sup
        _splat(pts_d, np.ones(len(p_sup), dtype=bool), bleed_zone)
    bleed_zone[sup_recto > 0] = 0
    return gt_ink, sup_recto, bleed_zone


@torch.inference_mode()
def run_stage1_stage2_cube(
    crop_f32: np.ndarray,
    umb: np.ndarray | None,
    origin_zyx: np.ndarray,
    wsm: WindingSurfaceModelV2,
    atn: torch.nn.Module,
    readers: list[tuple[str, ReaderSpec, float]],
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact compliant Stage-1 (Surgical ATN + WSM-v2 + Umbilicus) + Stage-2 Champion on a 256^3 crop."""
    ct_t = torch.from_numpy(crop_f32).to(device)
    ct_dog = dog_sharpen_3d(ct_t, alpha=0.35)

    if umb is None:
        umb_use = np.array(
            [[0.0, float(origin_zyx[1]) + 500.0, float(origin_zyx[2]) + 500.0],
             [40000.0, float(origin_zyx[1]) + 500.0, float(origin_zyx[2]) + 500.0]],
            dtype=np.float32,
        )
    else:
        umb_use = umb

    b_wsm, n_wsm, phi_wsm = predict_wsm_v2_unsigned_with_umbilicus(wsm, crop_f32, umb_use, origin_zyx, device)
    b_atn, n_atn, v_atn = predict_atlas_topo_in_crop(atn, crop_f32, device)

    use_surg = bool(cfg.get("use_surgical_atn", True))
    atn_nw = 0.25 if use_surg else 0.0
    _, n_use, _ = orient_and_fuse_surface(
        b_wsm, n_wsm, b_atn, n_atn, v_atn, ct_t,
        umb_zyx=umb, origin_zyx=origin_zyx,
        use_wsm_sign_hint=False, atn_normal_weight=atn_nw,
    )
    b_use = surgical_atn_wsm_band(b_wsm, b_atn, v_atn) if use_surg else b_wsm

    sh_raw = peel_sheets_enhanced(
        b_use, n_use, valley=(v_atn if use_surg else None), ct=ct_t, phase=phi_wsm,
        use_cylindrical=False, nms_kernel=7, smooth_sigma=1.6,
        fiber_link_weight=0.35, band_thresh=0.35,
    )
    if sh_raw is None or int(sh_raw.masks.shape[0]) == 0:
        p_s2 = torch.zeros((SIDE, SIDE, SIDE), device=device, dtype=torch.float32)
    else:
        sh = harmonic_bridge_sheets(sh_raw, side=SIDE, closing_r=12, max_dist=18.0, n_iter=30)
        pm: dict[str, torch.Tensor] = {}
        wdict: dict[str, float] = {}
        for rname, rspec, rw in readers:
            pm[rname] = read_peeled_sheets_multireader(
                [rspec], ct_dog, sh, device,
                enable_fiber_align=True, rot180_tta_mode="mean",
                enable_directional_gate=True, enable_verso_flip_recovery=False,
                reader_fusion_mode="arith", read_depth_shift=0.75, batch_size=8,
            )
            wdict[rname] = rw
        pf = fuse_probs(
            pm, wdict,
            mode=str(cfg.get("fusion_mode", "power")),
            eps_floor=float(cfg.get("eps_floor", 0.01)),
            power_p=float(cfg.get("power_p", 0.35)),
        )
        offs = tuple(float(x) for x in cfg.get("slab_offsets", (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)))
        p_s2, _ = splat_sheets_to_crop(
            pf, sh, SIDE,
            slab_offsets=offs,
            voronoi_sigma=0.60,
            outer_tap_amp=float(cfg.get("outer_tap_amp", 0.40)),
            far_tap_amp=float(cfg.get("far_tap_amp", 0.20)),
        )

    def _u8(t: torch.Tensor) -> np.ndarray:
        return (t.clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()

    return (
        ct_dog.half().cpu().numpy(),
        _u8(b_wsm),
        _u8(b_atn),
        _u8(v_atn),
        _u8(p_s2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/atlas_ink_3d_stage2_champion.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/refiner3d_cubes")
    ap.add_argument("--max-pos-per-seg", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    man_dir = ROOT / "compliance/manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        seen = set()
        merged = []
        for p in sorted(man_dir.glob("phase4_refiner_cubes_shard*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["id"] not in seen and Path(rec["npz_path"]).exists():
                    seen.add(rec["id"])
                    merged.append(rec)
        # Also sweep directory in case any standalone cubes exist
        man_path = man_dir / "phase4_refiner_cubes.jsonl"
        with man_path.open("w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r) + "\n")
        n_pos = sum(1 for r in merged if not r["is_hard_neg"])
        n_hn = sum(1 for r in merged if r["is_hard_neg"])
        print(f"[phase4_build MERGE] {len(merged)} total cubes ({n_pos} pos + {n_hn} hard-neg) -> {man_path}", flush=True)
        return

    t0 = time.time()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda:0")
    fw = ComplianceFirewall(ROOT / "compliance/gp_volumes.json")
    guard = ComplianceGuard(
        gp_volumes_path=ROOT / "compliance/gp_volumes.json",
        provenance_path=ROOT / "compliance/reference_provenance.json",
    )

    wsm = WindingSurfaceModelV2.from_pretrained(weights_path=Path(cfg["wsm_v2_ckpt"]), device=device)
    atn = load_atlas_topo_net(device, weights_path=cfg.get("atlas_topo_ckpt"))
    readers: list[tuple[str, ReaderSpec, float]] = []
    for rcfg in cfg["readers"]:
        m, _ = load_hybrid_3d2d_teacher(str(rcfg["path"]), device=device)
        spec = ReaderSpec(name=str(rcfg["name"]), model=m, weight=1.0, pu_floor=float(rcfg.get("pu_floor", 0.0)), rev_penalty=0.35)
        readers.append((str(rcfg["name"]), spec, float(rcfg["weight"])))
    print(f"[shard {args.shard_idx}/{args.num_shards}] Loaded WSM-v2 + AtlasTopoNet + {len(readers)} Stage-2 readers in {time.time()-t0:.1f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    # Build deterministic ordered list of jobs (segments + hard-neg scrolls) and shard round-robin
    specs = []
    for k, sp in NATIVE_GP_PROTOCOL_SEGMENTS.items():
        if sp.split == "train" and sp.scroll not in FORBIDDEN_SCROLLS and "w044" not in k:
            specs.append(sp)
    for k, sp in DIVERSE_CORE4_EXTRA_SEGMENTS.items():
        if sp.scroll == "PHerc0500P2":
            specs.append(sp)

    HN_SPECS = [
        ("PHerc0800", "20250521135224", f"{S3_BASE}/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr", [5600, 7400, 12800, 14000]),
        ("PHerc0257", "20250821151750", f"{S3_BASE}/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr", [4200, 7200, 9200]),
        ("PHerc0268", "20251110183117", f"{S3_BASE}/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr", [3000, 5600, 7200]),
        ("PHerc0125", "20250821151825", f"{S3_BASE}/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr", [4600, 8200]),
    ]

    # Shard positive segments
    my_specs = [sp for i, sp in enumerate(specs) if i % args.num_shards == args.shard_idx]
    print(f"[shard {args.shard_idx}/{args.num_shards}] Assigned {len(my_specs)}/{len(specs)} positive native segments", flush=True)

    for sp in my_specs:
        try:
            surf = TifXYZSurface.load(sp.tifxyz_url, cache_dir=CACHE_DIR / "tifxyz")
            ink2d = agp._load_2d_mask(sp.inklabels_url, level=sp.effective_label_level, cache_dir=CACHE_DIR)
            sup2d = agp._load_2d_mask(sp.supervision_url, level=sp.effective_label_level, cache_dir=CACHE_DIR)
            vol = CompliantZarrVolume(sp.zarr_url, scroll=sp.scroll, volume_id=sp.volume_id, level=sp.pyramid_level, cache_dir=CACHE_DIR / f"{sp.scroll}_{sp.volume_id}", guard=guard)
        except Exception as e:
            print(f"  [shard {args.shard_idx} skip seg] {sp.name}: {e}", flush=True)
            continue

        H, W = surf.shape_at_level(sp.pyramid_level)
        ink_uv = (cv2.resize((ink2d > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        sup_uv = (cv2.resize((sup2d > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        umb = load_umbilicus_zyx(sp.scroll)
        vz, vy, vx = vol.info.shape_zyx

        cands = []
        for r0 in range(192, H - 192, 280):
            for c0 in range(192, W - 192, 280):
                sw = sup_uv[r0 - 128 : r0 + 128, c0 - 128 : c0 + 128]
                if sw.mean() < 0.45:
                    continue
                iw = ink_uv[r0 - 128 : r0 + 128, c0 - 128 : c0 + 128]
                ifrac = float((iw & sw).sum()) / max(1.0, float(sw.sum()))
                if 0.03 <= ifrac <= 0.65:
                    cands.append((ifrac, r0, c0))
        cands.sort(key=lambda x: -x[0])

        kept = 0
        for _, rc, cc in cands[: args.max_pos_per_seg * 3]:
            cid = f"ref3d_{sp.scroll}_{sp.name}_r{rc}_c{cc}"
            out_npz = args.out_dir / f"{cid}.npz"
            if out_npz.exists() and out_npz.stat().st_size > 1_000_000:
                records.append({"id": cid, "scroll": sp.scroll, "is_hard_neg": False, "npz_path": str(out_npz)})
                kept += 1
                if kept >= args.max_pos_per_seg:
                    break
                continue
            r_lo, r_hi = max(0, rc - 192), min(H, rc + 192)
            c_lo, c_hi = max(0, cc - 192), min(W, cc + 192)
            zyx, nrm, val = surf.eval_patch(slice(r_lo, r_hi), slice(c_lo, c_hi), pyramid_level=sp.pyramid_level, normal_sign=float(sp.normal_sign))
            mid_v = val[val.shape[0] // 2, val.shape[1] // 2]
            if not mid_v:
                continue
            cz, cy, cx = zyx[val.shape[0] // 2, val.shape[1] // 2]
            z0 = int(np.clip(round(float(cz)) - SIDE // 2, 0, vz - SIDE))
            y0 = int(np.clip(round(float(cy)) - SIDE // 2, 0, vy - SIDE))
            x0 = int(np.clip(round(float(cx)) - SIDE // 2, 0, vx - SIDE))
            origin = np.array([z0, y0, x0], dtype=np.float32)

            gt_ink, sup_recto, bleed_zone = rasterize_gt_recto_and_bleed(
                zyx, nrm, val, ink_uv[r_lo:r_hi, c_lo:c_hi], sup_uv[r_lo:r_hi, c_lo:c_hi], origin, SIDE
            )
            if int(gt_ink.sum()) < 700 or int(sup_recto.sum()) < 7000:
                continue

            crop = vol.read_crop((z0, z0 + SIDE), (y0, y0 + SIDE), (x0, x0 + SIDE), mode="train").astype(np.float32)
            dog_f16, bw_u8, ba_u8, va_u8, p2_u8 = run_stage1_stage2_cube(
                crop, umb, origin, wsm, atn, readers, cfg, device
            )
            np.savez_compressed(
                out_npz,
                ct=np.clip(crop, 0, 255).astype(np.uint8),
                dog=dog_f16, b_wsm=bw_u8, b_atn=ba_u8, v_atn=va_u8, p_s2=p2_u8,
                gt_ink=gt_ink, sup_recto=sup_recto, bleed_zone=bleed_zone,
            )
            records.append({"id": cid, "scroll": sp.scroll, "is_hard_neg": False, "npz_path": str(out_npz)})
            kept += 1
            print(f"  [s{args.shard_idx} pos] {cid} ink={int(gt_ink.sum())} sup={int(sup_recto.sum())} p2max={p2_u8.max()/255:.2f}", flush=True)
            if kept >= args.max_pos_per_seg:
                break

    # Shard hard-neg cubes individually across all 8 GPUs
    hn_jobs = []
    for scroll, vol_id, url, z_list in HN_SPECS:
        for i_z, z0 in enumerate(z_list):
            hn_jobs.append((scroll, vol_id, url, i_z, z0))
    my_hn = [j for i, j in enumerate(hn_jobs) if i % args.num_shards == args.shard_idx]

    vol_cache: dict[str, Any] = {}
    for scroll, vol_id, url, i_z, z0 in my_hn:
        fw.check_region(scroll, vol_id, (z0, z0 + SIDE), mode="train", dataset_tag="phase4_refiner_hn")
        if scroll == "PHerc0800":
            assert not (9600 <= z0 <= 11200)
        if scroll not in vol_cache:
            vol_cache[scroll] = (
                load_umbilicus_zyx(scroll),
                CompliantZarrVolume(url, scroll=scroll, volume_id=vol_id, guard=guard, cache_dir=CACHE_DIR / f"{scroll}_{vol_id}", level=0),
            )
        umb, vol = vol_cache[scroll]
        vz, vy, vx = vol.info.shape_zyx
        cy_a, cx_a = umbilicus_center_at_z(umb, np.array([z0 + SIDE // 2], dtype=np.float32))
        ang = i_z * 1.4
        y0 = int(np.clip(float(cy_a[0]) + 480.0 * math.sin(ang) - SIDE // 2, 128, vy - SIDE - 128))
        x0 = int(np.clip(float(cx_a[0]) + 480.0 * math.cos(ang) - SIDE // 2, 128, vx - SIDE - 128))
        cid = f"ref3d_hn_{scroll}_z{z0}_y{y0}_x{x0}"
        out_npz = args.out_dir / f"{cid}.npz"
        if out_npz.exists() and out_npz.stat().st_size > 1_000_000:
            records.append({"id": cid, "scroll": scroll, "is_hard_neg": True, "npz_path": str(out_npz)})
            continue
        crop = vol.read_crop((z0, z0 + SIDE), (y0, y0 + SIDE), (x0, x0 + SIDE), mode="train").astype(np.float32)
        if float(crop.std()) < 8.0:
            continue
        origin = np.array([z0, y0, x0], dtype=np.float32)
        dog_f16, bw_u8, ba_u8, va_u8, p2_u8 = run_stage1_stage2_cube(
            crop, umb, origin, wsm, atn, readers, cfg, device
        )
        zeros = np.zeros((SIDE, SIDE, SIDE), dtype=np.uint8)
        ones = np.ones((SIDE, SIDE, SIDE), dtype=np.uint8)
        np.savez_compressed(
            out_npz,
            ct=np.clip(crop, 0, 255).astype(np.uint8),
            dog=dog_f16, b_wsm=bw_u8, b_atn=ba_u8, v_atn=va_u8, p_s2=p2_u8,
            gt_ink=zeros, sup_recto=ones, bleed_zone=zeros,
        )
        records.append({"id": cid, "scroll": scroll, "is_hard_neg": True, "npz_path": str(out_npz)})
        print(f"  [s{args.shard_idx} hn ] {cid} p2max={p2_u8.max()/255:.3f}", flush=True)

    man_path = man_dir / f"phase4_refiner_cubes_shard{args.shard_idx}.jsonl"
    with man_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[shard {args.shard_idx}/{args.num_shards}] DONE: {len(records)} cubes in {(time.time()-t0)/60:.1f} min -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
