"""TriGeoInk3D v3 Production Engine:
Pure-Local (<=2.50mm) Dual-Physics ([Native CT, SSR r7_clean CT]) + Fiber-Polarity Self-Orienting
Tri-Geometry + 3D Auto-Focus Ink Predictor (100% MIT, 100% Zero-Leak).

Key Innovations over TriGeoInk3D v2:
  1. Pure-Local 256^3 Fresnel Deconvolution (`SSR 1.1` `r7_clean.pt`, MIT, non-GP only):
     cancels 1.2 m phase-contrast halo inside each independent 256^3 crop (max |u8_diff| == 0 exterior locality!).
  2. `DualPhysicsReaderV5-MIT` (2-Channel [Native CT, SSR r7_clean CT] 21-layer 3D AutoFocus + Physics Gating Stem):
     natively fuses raw phase-contrast papyrus structure and Fresnel-deconvolved sub-voxel ink detail per voxel.
  3. Fiber-Polarity Self-Orientation (`auto_orient_polarity`):
     whenever `|w · r_umbilicus| < 0.28` (flattened/compressed scrolls like PHerc0846A or crushed folds), queries
     `DualPhysicsReaderV5-MIT`'s dual-scale Fiber-Polarity Head on (+w vs -w) to automatically resolve recto vs verso
     purely from local 3D papyrus weave + carbon ink asymmetry!
  4. Zero-Leak Cleanroom Retrain (all 4 Native Wave-2 readers, all 5 Dual-Domain SSR WiSE-FT/Self-KD readers,
     `DualPhysicsReaderV5-MIT` 2-ch, and `OpenReaderV5-MIT` 1-ch trained exclusively on 488 audited zero-leak shards:
     0 PHerc0841, 0 PHerc0846A, 0 PHerc0358, 0 GP reserved top-1/3, 0 GP eval holdout pixels).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_ink_3d.dense_foliation import (
    compute_foliation_normals,
    normals_to_q6,
    outward_from_umbilicus,
    run_dense_foliation_branch,
)
from atlas_ink_3d.models.dual_physics_v5_mit import DualPhysicsReaderV5MIT, load_dual_physics_v5_mit
from atlas_ink_3d.models.hybrid_3d2d import load_hybrid_3d2d_teacher
from atlas_ink_3d.models.ssr_restorer import build_input, load_upscaler
from atlas_ink_3d.models.wsm_v2 import WindingSurfaceModelV2
from atlas_ink_3d.peel_manifold import orient_and_fuse_surface, peel_sheets_enhanced
from atlas_ink_3d.pipeline_core import (
    dog_sharpen_3d,
    load_atlas_topo_net,
    predict_atlas_topo_in_crop,
    surgical_atn_wsm_band,
)
from atlas_ink_3d.sheet_ops import (
    PeeledSheets,
    ReaderSpec,
    _normalize_robust_mad_gpu,
    _rotate_tensor_2d_gpu,
    _sample_trilinear_3d,
    estimate_recto_fiber_angle_deg,
    harmonic_bridge_sheets,
    predict_wsm_v2_unsigned_with_umbilicus,
    splat_sheets_to_crop,
)

SIDE = 256


@torch.inference_mode()
def ssr_deconv_crop_256(
    crop_f32: np.ndarray,
    ssr_model: torch.nn.Module,
    dev: torch.device,
    *,
    tile: int = 132,
    overlap: int = 8,
    dog_alpha: float = 0.25,
    tile_batch: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-local 256^3 -> 512^3 -> avg_pool 256^3 Fresnel deconvolution using preloaded MIT UNet3DRestorer."""
    ct_t = torch.from_numpy(crop_f32.astype(np.float32)).to(dev)
    mu = ct_t.mean()
    sd = ct_t.std().clamp(min=1e-4)
    z_vol = (ct_t - mu) / sd
    D, H, W = z_vol.shape

    out = torch.zeros((D, H, W), device=dev, dtype=torch.float32)
    wgt = torch.zeros((D, H, W), device=dev, dtype=torch.float32)
    st = tile - overlap
    zs = sorted(set(list(range(0, max(1, D - tile + 1), st)) + [max(0, D - tile)]))
    ys = sorted(set(list(range(0, max(1, H - tile + 1), st)) + [max(0, H - tile)]))
    xs = sorted(set(list(range(0, max(1, W - tile + 1), st)) + [max(0, W - tile)]))

    h1 = torch.hann_window(tile, periodic=False, device=dev, dtype=torch.float32).clamp(min=0.05)
    win3 = h1[:, None, None] * h1[None, :, None] * h1[None, None, :]

    coords = [(z0, y0, x0) for z0 in zs for y0 in ys for x0 in xs]
    for i0 in range(0, len(coords), tile_batch):
        batch_c = coords[i0 : i0 + tile_batch]
        inps = torch.stack([build_input(z_vol[z0 : z0 + tile, y0 : y0 + tile, x0 : x0 + tile], use_dog=True) for z0, y0, x0 in batch_c], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o2 = ssr_model(inps)
        o1 = F.avg_pool3d(o2.float(), 2, 2)[:, 0]
        for j, (z0, y0, x0) in enumerate(batch_c):
            out[z0 : z0 + tile, y0 : y0 + tile, x0 : x0 + tile] += o1[j] * win3
            wgt[z0 : z0 + tile, y0 : y0 + tile, x0 : x0 + tile] += win3

    ct_ssr = out / wgt.clamp(min=1e-6)
    ct_ssr = ((ct_ssr - ct_ssr.mean()) / ct_ssr.std().clamp(min=1e-4) * sd + mu).clamp(0.0, 255.0)
    del out, wgt, z_vol, ct_t
    torch.cuda.empty_cache()
    ct_ssr_dog = dog_sharpen_3d(ct_ssr, alpha=dog_alpha) if dog_alpha > 0.0 else ct_ssr
    return ct_ssr, ct_ssr_dog


@torch.inference_mode()
def read_peeled_sheets_power_fused(
    readers: list[ReaderSpec],
    ct: torch.Tensor,
    sheets: PeeledSheets,
    device: torch.device,
    *,
    read_depth_shift: float = 0.75,
    sheet_smooth_sigma: float = 1.0,
    tile_hw: int = 384,
    batch_size: int = 8,
    power_p: float = 0.35,
    eps_floor: float = 0.01,
) -> torch.Tensor:
    """Single-pass GPU-batched multi-reader inference on peeled sheets with exact power-mean (`power_p`) fusion."""
    from atlas_ink_3d.sheet_ops import _gauss_kernel_1d

    n_sheets, H, W = sheets.masks.shape
    out = torch.zeros((n_sheets, H, W), device=device, dtype=torch.float32)
    layers = list(range(-8, 9))
    w_total = sum(max(r.weight, 0.0) for r in readers)
    assert w_total > 0.0

    valid_ids, slabs_fwd, slabs_rev, angles = [], [], [], []
    ch, cw = min(H, tile_hw), min(W, tile_hw)
    side_lim_ct = float(ct.shape[0] - 1)

    for k in range(n_sheets):
        mask_k = sheets.masks[k]
        if not bool(mask_k.any().item()):
            continue
        pts_k = sheets.points[k]
        nrm_k = sheets.normals[k]
        if abs(float(read_depth_shift)) > 1e-6:
            pts_k = (pts_k + float(read_depth_shift) * nrm_k).clamp(0.0, side_lim_ct)
        slab_t = torch.stack([_sample_trilinear_3d(ct, pts_k + float(d) * nrm_k) for d in layers], dim=0)
        slab_t = slab_t * mask_k.float()[None]
        ang = estimate_recto_fiber_angle_deg(slab_t.cpu().numpy(), mask_k.cpu().numpy(), disambiguate_90=False)
        if abs(ang) < 4.0:
            ang = 0.0
        if abs(ang) >= 4.0:
            slab_t = _rotate_tensor_2d_gpu(slab_t, -ang, mode="bilinear")
        if H == tile_hw and W == tile_hw:
            patch_fwd = slab_t
        else:
            patch_fwd = torch.zeros((len(layers), tile_hw, tile_hw), device=device, dtype=torch.float32)
            patch_fwd[:, :ch, :cw] = slab_t[:, :ch, :cw]
        s_fwd = _normalize_robust_mad_gpu(patch_fwd)
        s_rev = torch.flip(s_fwd, dims=(0,))
        valid_ids.append(k)
        slabs_fwd.append(s_fwd)
        slabs_rev.append(s_rev)
        angles.append(ang)

    if not valid_ids:
        return out
    n_val = len(valid_ids)
    fwd_all = torch.stack(slabs_fwd, dim=0)[:, None]
    rev_all = torch.stack(slabs_rev, dim=0)[:, None]
    if ch == tile_hw and cw == tile_hw:
        fwd_180 = torch.rot90(fwd_all, k=2, dims=(-2, -1))
        rev_180 = torch.rot90(rev_all, k=2, dims=(-2, -1))
    else:
        fwd_180 = torch.zeros_like(fwd_all)
        rev_180 = torch.zeros_like(rev_all)
        fwd_180[:, :, :, :ch, :cw] = torch.rot90(fwd_all[:, :, :, :ch, :cw], k=2, dims=(-2, -1))
        rev_180[:, :, :, :ch, :cw] = torch.rot90(rev_all[:, :, :, :ch, :cw], k=2, dims=(-2, -1))

    def _unrot180(p_raw: torch.Tensor) -> torch.Tensor:
        if ch == tile_hw and cw == tile_hw:
            return torch.rot90(p_raw, k=2, dims=(-2, -1))
        out_r = torch.zeros_like(p_raw)
        out_r[:, :ch, :cw] = torch.rot90(p_raw[:, :ch, :cw], k=2, dims=(-2, -1))
        return out_r

    def _infer_dg(rspec: ReaderSpec, xf: torch.Tensor, xr: torch.Tensor) -> torch.Tensor:
        pf_list, pr_list = [], []
        for i in range(0, n_val, batch_size):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pf_list.append(torch.sigmoid(rspec.model(xf[i : i + batch_size])[:, 0].float()))
                pr_list.append(torch.sigmoid(rspec.model(xr[i : i + batch_size])[:, 0].float()))
        pf = torch.cat(pf_list, dim=0)
        pr = torch.cat(pr_list, dim=0)
        if rspec.pu_floor > 0.0:
            pf = ((pf - rspec.pu_floor) / max(1.0 - rspec.pu_floor, 1e-4)).clamp(0.0, 1.0)
            pr = ((pr - rspec.pu_floor) / max(1.0 - rspec.pu_floor, 1e-4)).clamp(0.0, 1.0)
        denom = max(1.0 - 0.5 * rspec.rev_penalty, 0.5)
        return ((pf - rspec.rev_penalty * pr).clamp(0.0, 1.0) / denom).clamp(0.0, 1.0)

    acc_pow = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.float32)
    for rspec in readers:
        if rspec.weight <= 0.0:
            continue
        p0 = _infer_dg(rspec, fwd_all, rev_all)
        p1 = _unrot180(_infer_dg(rspec, fwd_180, rev_180))
        pr_map = 0.5 * (p0 + p1)
        acc_pow += (rspec.weight / w_total) * pr_map.clamp_min(eps_floor).pow(power_p)
    fused = acc_pow.pow(1.0 / power_p).clamp(0.0, 1.0)

    for j, k in enumerate(valid_ids):
        p_j = fused[j, :ch, :cw]
        if abs(angles[j]) >= 4.0:
            p_j = _rotate_tensor_2d_gpu(p_j[None], angles[j], mode="bilinear")[0]
        out[k, :ch, :cw] = p_j * sheets.masks[k, :ch, :cw].float()

    if sheet_smooth_sigma > 0.0 and n_sheets > 0:
        gk = _gauss_kernel_1d(sheet_smooth_sigma, device)
        rad = gk.numel() // 2
        m_f = sheets.masks.float()
        num = F.conv2d(F.pad(out[:, None], (rad, rad, 0, 0), mode="replicate"), gk.view(1, 1, 1, -1))
        num = F.conv2d(F.pad(num, (0, 0, rad, rad), mode="replicate"), gk.view(1, 1, -1, 1))[:, 0]
        den = F.conv2d(F.pad(m_f[:, None], (rad, rad, 0, 0), mode="replicate"), gk.view(1, 1, 1, -1))
        den = F.conv2d(F.pad(den, (0, 0, rad, rad), mode="replicate"), gk.view(1, 1, -1, 1))[:, 0]
        out = torch.where(sheets.masks, num / den.clamp_min(1e-4), torch.zeros_like(out))
    return out


@torch.inference_mode()
def read_peeled_sheets_dual_physics(
    model: DualPhysicsReaderV5MIT,
    ct_nat_dog: torch.Tensor,
    ct_r7_dog: torch.Tensor,
    sh: PeeledSheets,
    dev: torch.device,
    *,
    read_depth_shift: float = 0.75,
    rev_penalty: float = 0.35,
    sheet_smooth_sigma: float = 1.0,
    batch_size: int = 2,
    auto_flip_sheets: bool = False,
    outward_vec: torch.Tensor | None = None,
    flip_cos_thresh: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Evaluate 2-channel DualPhysicsReaderV5-MIT on peeled sheets with optional per-sheet polarity rescue."""
    K, H, W = sh.masks.shape
    out_p = torch.zeros((K, H, W), device=dev, dtype=torch.float32)
    pol_deltas = torch.zeros((K,), device=dev, dtype=torch.float32)
    n_sheet_flips = 0
    ds = torch.arange(-10, 11, device=dev, dtype=torch.float32) + read_depth_shift

    valid_ids, xp_list, xr_list, angles, ambig_flags = [], [], [], [], []
    for si in range(K):
        mk = sh.masks[si]
        if not mk.any():
            continue
        pts = sh.points[si][None] + ds[:, None, None, None] * sh.normals[si][None]
        s_nat = _sample_trilinear_3d(ct_nat_dog, pts) * mk.float()[None]
        s_r7 = _sample_trilinear_3d(ct_r7_dog, pts) * mk.float()[None]
        ang = estimate_recto_fiber_angle_deg(s_nat[2:19].cpu().numpy(), mk.cpu().numpy(), disambiguate_90=False)
        if abs(ang) < 4.0:
            ang = 0.0
        if abs(ang) >= 4.0:
            s_nat = _rotate_tensor_2d_gpu(s_nat, -ang, mode="bilinear")
            s_r7 = _rotate_tensor_2d_gpu(s_r7, -ang, mode="bilinear")
        if model.in_ch == 2:
            xp = torch.stack([_normalize_robust_mad_gpu(s_nat), _normalize_robust_mad_gpu(s_r7)], dim=0)
            xr = torch.stack([_normalize_robust_mad_gpu(torch.flip(s_nat, (0,))), _normalize_robust_mad_gpu(torch.flip(s_r7, (0,)))], dim=0)
        else:
            xp = _normalize_robust_mad_gpu(s_r7)[None]
            xr = _normalize_robust_mad_gpu(torch.flip(s_r7, (0,)))[None]

        is_ambig = False
        if auto_flip_sheets and outward_vec is not None:
            n_avg = sh.normals[si][mk].mean(dim=0)
            n_avg = n_avg / n_avg.norm().clamp_min(1e-6)
            if abs(float((n_avg @ outward_vec).item())) < flip_cos_thresh:
                is_ambig = True
        valid_ids.append(si)
        angles.append(ang)
        xp_list.append(xp)
        xr_list.append(xr)
        ambig_flags.append(is_ambig)

    for i0 in range(0, len(valid_ids), batch_size):
        i1 = min(len(valid_ids), i0 + batch_size)
        nb = i1 - i0
        xb_p = torch.stack(xp_list[i0:i1], dim=0)
        xb_r = torch.stack(xr_list[i0:i1], dim=0)
        xb_cat = torch.cat([xb_p, torch.rot90(xb_p, k=2, dims=(-2, -1)), xb_r, torch.rot90(xb_r, k=2, dims=(-2, -1))], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_all, _, pol_all = model(xb_cat)
        lp0, lp1, lr0, lr1 = l_all[:, 0].float().split(nb, dim=0)
        pp, _, pr, _ = pol_all.float().split(nb, dim=0)
        p_pos = 0.5 * (torch.sigmoid(lp0) + torch.rot90(torch.sigmoid(lp1), k=2, dims=(-2, -1)))
        p_rev = 0.5 * (torch.sigmoid(lr0) + torch.rot90(torch.sigmoid(lr1), k=2, dims=(-2, -1)))

        for j, idx_v in enumerate(range(i0, i1)):
            si = valid_ids[idx_v]
            p_del = float((pp[j] - pr[j]).item())
            pol_deltas[si] = p_del
            if ambig_flags[idx_v] and p_del < -1.0:
                # Local 3D fiber-polarity strongly indicates this crushed sheet was oriented upside-down!
                n_sheet_flips += 1
                p_clean = (p_rev[j] - rev_penalty * p_pos[j]).clamp(0.0, 1.0)
            else:
                p_clean = (p_pos[j] - rev_penalty * p_rev[j]).clamp(0.0, 1.0)
            if abs(angles[idx_v]) >= 4.0:
                p_clean = _rotate_tensor_2d_gpu(p_clean[None], angles[idx_v], mode="bilinear")[0]
            out_p[si] = p_clean * sh.masks[si].float()

    if sheet_smooth_sigma > 0.0 and K > 0:
        from atlas_ink_3d.sheet_ops import _gauss_kernel_1d
        gk = _gauss_kernel_1d(sheet_smooth_sigma, dev)
        rad = gk.numel() // 2
        m_f = sh.masks.float()
        num = F.conv2d(F.pad(out_p[:, None], (rad, rad, 0, 0), mode="replicate"), gk.view(1, 1, 1, -1))
        num = F.conv2d(F.pad(num, (0, 0, rad, rad), mode="replicate"), gk.view(1, 1, -1, 1))[:, 0]
        den = F.conv2d(F.pad(m_f[:, None], (rad, rad, 0, 0), mode="replicate"), gk.view(1, 1, 1, -1))
        den = F.conv2d(F.pad(den, (0, 0, rad, rad), mode="replicate"), gk.view(1, 1, -1, 1))[:, 0]
        out_p = torch.where(sh.masks, num / den.clamp_min(1e-4), torch.zeros_like(out_p))

    return out_p, pol_deltas, n_sheet_flips


@torch.inference_mode()
def resolve_crop_polarity_self_orient(
    dp_model: DualPhysicsReaderV5MIT,
    ct_nat_dog: torch.Tensor,
    ct_r7_dog: torch.Tensor,
    b_use: torch.Tensor,
    q_neural: torch.Tensor,
    outward_np: np.ndarray,
    dev: torch.device,
    *,
    ambig_cos_thresh: float = 0.28,
    umb_prior_beta: float = 3.5,
) -> tuple[np.ndarray, float, bool]:
    """Fiber-Polarity Self-Orientation for flattened/compressed scrolls (`|w · r_umb| < 0.28`).

    Returns `(effective_outward_np, cos_umb, flipped_by_fiber_polarity)`.
    """
    n, conf = compute_foliation_normals(ct_nat_dog, b_use, q_neural=q_neural, mix_surf=0.50, mix_neural=0.20)
    Tmat = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf)
    o = torch.tensor(outward_np, dtype=torch.float32, device=dev)
    w = torch.linalg.eigh(Tmat.double().cpu())[1][:, 2].float().to(dev)
    cos_umb = float((w @ o).item())
    if cos_umb < 0:
        w = -w
        cos_umb = -cos_umb

    # If the scroll is round and umbilicus radial vector clearly aligns with sheet normal, trust umbilicus!
    if cos_umb >= ambig_cos_thresh:
        return outward_np, cos_umb, False

    # Flattened / compressed papyrus regime (`|w · o| < ambig_cos_thresh`, default 0.28, e.g. PHerc0846A!):
    # Find the top 4 strongest papyrus sheet depths along `w` using `b_use` (never sample empty air!)
    # and query DualPhysicsReaderV5-MIT's Fiber-Polarity Head on (+w vs -w) with rot180 TTA!
    z = torch.tensor([1.0, 0.0, 0.0], device=dev)
    v = -(z - (z @ w) * w)
    if v.norm().item() < 0.2:
        v = torch.tensor([0.0, 1.0, 0.0], device=dev)
        v = v - (v @ w) * w
    v = v / v.norm().clamp_min(1e-6)
    u = torch.linalg.cross(v, w)
    u = u / u.norm().clamp_min(1e-6)

    c0 = torch.tensor([127.5, 127.5, 127.5], device=dev)
    # 1D peak-finding along `w` using a fast 32x32 central stencil of `b_use`
    g_probe = torch.linspace(-64.0, 64.0, 24, device=dev)
    VP, UP = torch.meshgrid(g_probe, g_probe, indexing="ij")
    base_p = c0[None, None] + UP[..., None] * u + VP[..., None] * v
    s_scan = torch.arange(-72.0, 73.0, 2.0, device=dev)
    pts_scan = base_p[None] + s_scan[:, None, None, None] * (-w)[None, None, None]
    b_prof = _sample_trilinear_3d(b_use, pts_scan).mean(dim=(1, 2))
    # Pick up to 4 non-overlapping local peaks separated by >= 14 voxels
    s_peaks: list[float] = []
    for idx_pk in torch.argsort(b_prof, descending=True).tolist():
        sv = float(s_scan[idx_pk].item())
        if all(abs(sv - prev) >= 14.0 for prev in s_peaks):
            s_peaks.append(sv)
        if len(s_peaks) >= 4:
            break
    if not s_peaks:
        s_peaks = [-24.0, 0.0, 24.0]

    grid_1d = torch.linspace(-96.0, 96.0, 192, device=dev)
    VV, UU = torch.meshgrid(grid_1d, grid_1d, indexing="ij")
    base = c0[None, None] + UU[..., None] * u + VV[..., None] * v
    ds = torch.arange(-10, 11, device=dev, dtype=torch.float32)

    xp_list, xr_list = [], []
    # Note: outward vector `w` points recto -> verso, so recto normal is `-w`!
    for s_off in s_peaks:
        pts = base[None] + (s_off + ds)[:, None, None, None] * (-w)[None, None, None]
        s_nat = _sample_trilinear_3d(ct_nat_dog, pts)
        s_r7 = _sample_trilinear_3d(ct_r7_dog, pts)
        if dp_model.in_ch == 2:
            xp_list.append(torch.stack([_normalize_robust_mad_gpu(s_nat), _normalize_robust_mad_gpu(s_r7)], dim=0))
            xr_list.append(torch.stack([_normalize_robust_mad_gpu(torch.flip(s_nat, (0,))), _normalize_robust_mad_gpu(torch.flip(s_r7, (0,)))], dim=0))
        else:
            xp_list.append(_normalize_robust_mad_gpu(s_r7)[None])
            xr_list.append(_normalize_robust_mad_gpu(torch.flip(s_r7, (0,)))[None])

    xb_p = torch.stack(xp_list, dim=0)
    xb_r = torch.stack(xr_list, dim=0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, pol_p0, _ = dp_model.focus.offset_and_side(xb_p)
        _, pol_p1, _ = dp_model.focus.offset_and_side(torch.rot90(xb_p, k=2, dims=(-2, -1)))
        _, pol_r0, _ = dp_model.focus.offset_and_side(xb_r)
        _, pol_r1, _ = dp_model.focus.offset_and_side(torch.rot90(xb_r, k=2, dims=(-2, -1)))
    pol_p = 0.5 * (pol_p0.float() + pol_p1.float())
    pol_r = 0.5 * (pol_r0.float() + pol_r1.float())
    pol_delta = float((pol_p - pol_r).mean().item())
    score = pol_delta + umb_prior_beta * cos_umb
    if score < 0.0:
        return (-w.cpu().numpy()).astype(np.float32), cos_umb, True
    return (w.cpu().numpy()).astype(np.float32), cos_umb, False


class TriGeoInk3Dv3Predictor:
    """Flagship TriGeoInk3D v3 Predictor: Pure-Local 256^3 Dual-Physics + Fiber-Polarity Self-Orienting Tri-Geometry."""

    def __init__(self, cfg: dict[str, Any], device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.hf_repo = str(cfg.get("hf_repo", "LeeXiangNO1/trigeo-ink-3d"))
        self.power_p = float(cfg.get("power_p", 0.35))
        self.eps_floor = float(cfg.get("eps_floor", 0.01))
        self.slab_offsets = tuple(float(x) for x in cfg.get("slab_offsets", (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)))
        self.outer_tap_amp = float(cfg.get("outer_tap_amp", 0.40))
        self.far_tap_amp = float(cfg.get("far_tap_amp", 0.20))
        self.auto_orient_polarity = bool(cfg.get("auto_orient_polarity", True))
        self.ssr_dog_alpha = float(cfg.get("ssr_dog_alpha", 0.25))
        self.ssr_tile = int(cfg.get("ssr_tile", 132))
        self.ssr_overlap = int(cfg.get("ssr_overlap", 8))

        def _p(rel: str) -> Path:
            p = Path(rel)
            cand = p if p.is_absolute() else (ROOT / p)
            if cand.exists():
                return cand
            from huggingface_hub import hf_hub_download
            rel_posix = str(rel).replace("\\", "/")
            repo = "scrollprize/winding_surface_model_v2" if "wsm_v2_ckpt" in rel_posix else self.hf_repo
            fname = "wsm_v2_ckpt_025000.pt" if "wsm_v2_ckpt" in rel_posix else rel_posix
            return Path(hf_hub_download(repo_id=repo, filename=fname))

        # 1. Preload SSR 1.1 Fresnel deconvolution model (MIT, non-GP!)
        ssr_ckpt = cfg.get("ssr_ckpt", "weights/v3/ssr_r7_clean.pt")
        self.ssr_model, _ = load_upscaler(_p(ssr_ckpt), device=device)

        # 2. Geometry backbone: WSM-v2 + AtlasTopoNet
        self.wsm = WindingSurfaceModelV2.from_pretrained(weights_path=_p(cfg["wsm_v2_ckpt"]), device=device)
        self.atn = load_atlas_topo_net(device, weights_path=_p(cfg["atlas_topo_ckpt"]))

        # 3A. Wave-3 / Self-KD Dual-Domain SSR Planar Readers (5 MIT lineages for deconvolved CT)
        self.ssr_readers, self.ssr_dense_readers = [], []
        for rcfg in cfg["readers"]:
            m, _ = load_hybrid_3d2d_teacher(str(_p(rcfg["path"])), device=device)
            pu_fl = float(rcfg.get("pu_floor", 0.0))
            rw = float(rcfg.get("weight", 1.0))
            self.ssr_readers.append(ReaderSpec(name=rcfg["name"], model=m, weight=rw, pu_floor=pu_fl, rev_penalty=0.35))
            self.ssr_dense_readers.append((rcfg["name"], m, pu_fl, rw))

        # 3B. Wave-2 Peel-Parity Native CT Planar Readers (optional dedicated native-domain experts!)
        if cfg.get("native_readers"):
            self.nat_readers, self.nat_dense_readers = [], []
            for rcfg in cfg["native_readers"]:
                m, _ = load_hybrid_3d2d_teacher(str(_p(rcfg["path"])), device=device)
                pu_fl = float(rcfg.get("pu_floor", 0.0))
                rw = float(rcfg.get("weight", 1.0))
                self.nat_readers.append(ReaderSpec(name=rcfg["name"], model=m, weight=rw, pu_floor=pu_fl, rev_penalty=0.35))
                self.nat_dense_readers.append((rcfg["name"], m, pu_fl, rw))
        else:
            self.nat_readers, self.nat_dense_readers = self.ssr_readers, self.ssr_dense_readers
        self.readers, self.dense_readers = self.ssr_readers, self.ssr_dense_readers

        # 4. DualPhysicsReaderV5-MIT (2-channel [Native, SSR] 3D AutoFocus + Fiber-Polarity)
        self.dp_reader, _ = load_dual_physics_v5_mit(_p(cfg["dual_physics_ckpt"]), device=device)
        self.dp_peel_weight = float(cfg.get("dual_physics_peel_weight", 0.30))

    @torch.inference_mode()
    def predict_single_crop_256(
        self,
        crop_f32: np.ndarray,
        origin_zyx: np.ndarray,
        umb_zyx: np.ndarray | None = None,
    ) -> np.ndarray:
        assert crop_f32.shape == (SIDE, SIDE, SIDE)
        if float(crop_f32.std()) < 3.5 or float((crop_f32 > 5.0).mean()) < 0.05:
            self.last_diag = {"cos_umb": 1.0, "flipped": False, "n_sheet_flips": 0, "skipped_empty": True}
            return np.zeros((SIDE, SIDE, SIDE), dtype=np.float32)

        dev = self.device
        ct_t = torch.from_numpy(crop_f32.astype(np.float32)).to(dev)
        ct_nat_dog = dog_sharpen_3d(ct_t, alpha=0.35)
        _, ct_r7_dog = ssr_deconv_crop_256(
            crop_f32, self.ssr_model, dev,
            tile=self.ssr_tile, overlap=self.ssr_overlap, dog_alpha=self.ssr_dog_alpha,
        )

        umb_use = umb_zyx if umb_zyx is not None else np.array(
            [[0.0, float(origin_zyx[1]) + 500.0, float(origin_zyx[2]) + 500.0],
             [40000.0, float(origin_zyx[1]) + 500.0, float(origin_zyx[2]) + 500.0]],
            dtype=np.float32,
        )

        b_wsm, n_wsm, phi_wsm = predict_wsm_v2_unsigned_with_umbilicus(self.wsm, crop_f32, umb_use, origin_zyx, dev)
        b_atn, n_atn, v_atn = predict_atlas_topo_in_crop(self.atn, crop_f32, dev)
        b_use = surgical_atn_wsm_band(b_wsm, b_atn, v_atn)
        q_neural = 0.75 * normals_to_q6(n_wsm) + 0.25 * normals_to_q6(n_atn)

        outward_raw = outward_from_umbilicus(origin_zyx, umb_zyx, side=SIDE)
        if self.auto_orient_polarity:
            outward_eff, cos_umb, flipped = resolve_crop_polarity_self_orient(
                self.dp_reader, ct_nat_dog, ct_r7_dog, b_use, q_neural, outward_raw, dev,
                ambig_cos_thresh=float(self.cfg.get("ambig_cos_thresh", 0.28)) if umb_zyx is not None else 1.01,
                umb_prior_beta=float(self.cfg.get("umb_prior_beta", 3.5)) if umb_zyx is not None else 0.0,
            )
        else:
            outward_eff, cos_umb, flipped = outward_raw, 1.0, False
        self.last_diag = {"cos_umb": float(cos_umb), "flipped": bool(flipped)}

        # Orient surgical peel normals using self-oriented polarity if flipped in compressed zone!
        _, n_use, _ = orient_and_fuse_surface(
            b_wsm, n_wsm, b_atn, n_atn, v_atn, ct_t,
            umb_zyx=umb_zyx, origin_zyx=origin_zyx,
            use_wsm_sign_hint=False, atn_normal_weight=0.25,
        )
        if flipped:
            # Align peel normals with self-oriented recto direction (-outward_eff)
            recto_t = torch.tensor(-outward_eff, device=dev, dtype=torch.float32).view(3, 1, 1, 1)
            sgn = torch.where((n_use * recto_t).sum(dim=0, keepdim=True) >= 0, 1.0, -1.0)
            n_use = n_use * sgn

        # Branch 1: Surgical Peel with Wave-3 Dual-Domain SSR Planar Readers + 2-Channel DualPhysicsReaderV5-MIT!
        p_peel = torch.zeros((SIDE, SIDE, SIDE), device=dev, dtype=torch.float32)
        sh_raw = peel_sheets_enhanced(
            b_use, n_use, valley=v_atn, ct=ct_t, phase=phi_wsm,
            use_cylindrical=False, nms_kernel=7, smooth_sigma=1.6,
            fiber_link_weight=0.35, band_thresh=0.35,
        )
        n_sheet_flips = 0
        if sh_raw is not None and int(sh_raw.masks.shape[0]) > 0:
            sh = harmonic_bridge_sheets(sh_raw, side=SIDE, closing_r=12, max_dist=18.0, n_iter=30)
            # Symmetric Dual-Physics Peel: Wave-2 Native Experts on Native CT + Wave-3/Self-KD Experts on SSR CT (exact power_p=0.35!)
            pf_r7 = read_peeled_sheets_power_fused(
                self.ssr_readers, ct_r7_dog, sh, dev,
                read_depth_shift=0.75, sheet_smooth_sigma=1.0, batch_size=8,
                power_p=self.power_p, eps_floor=self.eps_floor,
            )
            pf_nat = read_peeled_sheets_power_fused(
                self.nat_readers, ct_nat_dog, sh, dev,
                read_depth_shift=0.75, sheet_smooth_sigma=1.0, batch_size=8,
                power_p=self.power_p, eps_floor=self.eps_floor,
            )
            p_pow = self.power_p
            peel_ssr_w = float(self.cfg.get("peel_ssr_weight", 0.28))
            pf = (
                (1.0 - peel_ssr_w) * pf_nat.clamp_min(self.eps_floor).pow(p_pow)
                + peel_ssr_w * pf_r7.clamp_min(self.eps_floor).pow(p_pow)
            ).pow(1.0 / p_pow).clamp(0.0, 1.0)
            p_dp, _, n_sheet_flips = read_peeled_sheets_dual_physics(
                self.dp_reader, ct_nat_dog, ct_r7_dog, sh, dev,
                read_depth_shift=0.75, rev_penalty=0.35, sheet_smooth_sigma=1.0, batch_size=2,
                auto_flip_sheets=self.auto_orient_polarity,
                outward_vec=torch.tensor(outward_raw, device=dev, dtype=torch.float32),
            )
            self.last_diag["n_sheet_flips"] = int(n_sheet_flips)
            wv = self.dp_peel_weight
            pf = (
                (1.0 - wv) * pf.clamp_min(self.eps_floor).pow(p_pow)
                + wv * p_dp.clamp_min(self.eps_floor).pow(p_pow)
            ).pow(1.0 / p_pow).clamp(0.0, 1.0)
            p_peel, _ = splat_sheets_to_crop(
                pf, sh, SIDE,
                slab_offsets=self.slab_offsets,
                voronoi_sigma=0.60,
                outer_tap_amp=self.outer_tap_amp,
                far_tap_amp=self.far_tap_amp,
            )

        # Branch 2: Neural-Q Dense WLS Foliation reading Native CT with Zero-Leak Native Experts (step=2, 4-way D2 TTA!)
        p_dn_nat = run_dense_foliation_branch(
            ct_t, ct_nat_dog, b_use, outward_eff, self.nat_dense_readers, dev,
            q_neural=q_neural, mix_neural=0.20, step=2, tile=256,
            rev_penalty=0.35, power_p=self.power_p, eps_floor=self.eps_floor,
            d2_tta=True, shift_w=-0.5,
        )
        # Branch 3: Neural-Q Dense WLS Foliation reading SSR Deconvolved CT with Wave-3/Self-KD Experts (step=2, cross-physics diversity!)
        p_dn_r7 = run_dense_foliation_branch(
            ct_t, ct_r7_dog, b_use, outward_eff, self.ssr_dense_readers, dev,
            q_neural=q_neural, mix_neural=0.20, step=2, tile=256,
            rev_penalty=0.35, power_p=self.power_p, eps_floor=self.eps_floor,
            d2_tta=False, shift_w=-0.5,
        )

        tw = self.cfg.get("trigeo_v3_weights", {"peel_dp": 0.45, "dense_neural_nat": 0.30, "dense_neural_r7": 0.25})
        w_nat = float(tw.get("dense_neural_nat", tw.get("dense_ct_nat", 0.30)))
        w_r7 = float(tw.get("dense_neural_r7", 0.25))
        p_3d = (
            float(tw["peel_dp"]) * p_peel
            + w_nat * p_dn_nat
            + w_r7 * p_dn_r7
        )
        out_np = p_3d.clamp(0.0, 1.0).cpu().numpy()
        del ct_t, ct_nat_dog, ct_r7_dog, b_wsm, n_wsm, phi_wsm, b_atn, n_atn, v_atn, b_use, q_neural, p_peel, p_dn_nat, p_dn_r7, p_3d
        return out_np
