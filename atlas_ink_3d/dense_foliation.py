"""Standalone MIT Directional-Gated Non-Crossing WLS Dense Foliation for AtlasInk3D v2.

Pure local function on a single `256^3` crop (`<= 2.50 mm` physical receptive field):
  - Solves a monotonic non-crossing stack of curved tangent sheets `H(s, u, v)` inside the crop via
    preconditioned conjugate-gradient Weighted Least Squares (WLS) + `cummax` non-crossing enforcement
    (inspired by Yupeng Tang's MIT `yupengtang/vesuvius-3d-ink` dense foliation lifting).
  - Enhances orientation fields with sign-invariant neural orientation tensor blending (`Q_neural = 0.75 * Q_wsm + 0.25 * Q_atn`)
    and surgical `WSM-v2 + AtlasTopoNet` sheet-band snapping.
  - Evaluates our 5-lineage MIT Wave-2 readers with exact directional reverse-depth gating (`rev_penalty=0.35`),
    fiber-preserving 4-way D2 TTA (`id, flip_h, flip_v, rot180`), power-mean fusion (`p=0.35`), and
    pure-physics papyrus-centerline-to-recto-surface depth offset (`shift_w`).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas_ink_3d.models.reader_v5_mit import LAYERS as VOL3D_LAYERS
from atlas_ink_3d.sheet_ops import (
    PeeledSheets,
    _gauss_kernel_1d,
    _normalize_robust_mad_gpu,
    _rotate_tensor_2d_gpu,
    _sample_trilinear_3d,
    estimate_recto_fiber_angle_deg,
)


def _gauss1d(sigma: float, dev: torch.device) -> torch.Tensor:
    r = max(1, int(3.0 * sigma + 0.5))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur3d_5d(v: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss1d(sigma, v.device)
    r = len(k) // 2
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]
        sh[ax] = len(k)
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v


def _structure_tensor_field(x: torch.Tensor, sig_grad: float, sig_int: float, ref: torch.Tensor | None = None) -> torch.Tensor:
    ref = x if ref is None else ref
    v = F.avg_pool3d(_blur3d_5d(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate")
        n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [F.avg_pool3d(g[a] * g[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    J = [_blur3d_5d(j, sig_int / 4.0)[0, 0] for j in J]
    return torch.stack(
        [
            torch.stack([J[0], J[3], J[4]], -1),
            torch.stack([J[3], J[1], J[5]], -1),
            torch.stack([J[4], J[5], J[2]], -1),
        ],
        -2,
    )


def normals_to_q6(n3: torch.Tensor) -> torch.Tensor:
    """Convert `(3, D, H, W)` normal vector field to sign-invariant packed tensor `Q = n n^T` `(6, D, H, W)`."""
    n3 = n3.float() / n3.float().norm(dim=0, keepdim=True).clamp_min(1e-6)
    return torch.stack(
        [n3[0] * n3[0], n3[0] * n3[1], n3[0] * n3[2], n3[1] * n3[1], n3[1] * n3[2], n3[2] * n3[2]],
        dim=0,
    )


def compute_foliation_normals(
    x_raw: torch.Tensor,
    surf_t: torch.Tensor,
    q_neural: torch.Tensor | None = None,
    *,
    sig_grad: float = 1.0,
    sig_int: float = 4.0,
    mix_surf: float = 0.50,
    mix_neural: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend CT structure tensor, surgical surface-band tensor, and optional WSM-v2+ATN orientation tensor."""
    A = _structure_tensor_field(x_raw, sig_grad, sig_int)
    B = _structure_tensor_field(surf_t * 255.0, sig_grad, sig_int, x_raw)

    def _norm_t(T: torch.Tensor) -> torch.Tensor:
        tr_ = T.diagonal(dim1=-2, dim2=-1).sum(-1)
        s_ = tr_.flatten()[::7].float().quantile(0.75).clamp_min(1e-6)
        return T / s_

    M = (1.0 - mix_surf) * _norm_t(A) + mix_surf * _norm_t(B)
    if q_neural is not None and mix_neural > 0.0:
        q64 = F.avg_pool3d(q_neural.float()[None], 4)
        q64 = _blur3d_5d(q64.transpose(0, 1), sig_int / 4.0).transpose(0, 1)[0]
        Q = torch.stack(
            [
                torch.stack([q64[0], q64[1], q64[2]], -1),
                torch.stack([q64[1], q64[3], q64[4]], -1),
                torch.stack([q64[2], q64[4], q64[5]], -1),
            ],
            -2,
        )
        inside = (F.avg_pool3d((x_raw[None, None] > 0).float(), 4)[0, 0] > 0.90).float()
        Q = Q * inside[..., None, None]
        M = (1.0 - mix_neural) * _norm_t(M) + mix_neural * _norm_t(Q)

    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    M = M / (tr[..., None, None] + 1e-6)
    ev, vec = torch.linalg.eigh(M.double().cpu())
    n = vec[..., 2].float().to(x_raw.device)
    ev = ev.float().to(x_raw.device)
    pos = tr > 0
    conf = (ev[..., 2] - ev[..., 1]) * ((tr > 0.02 * tr[pos].median()) if pos.any() else pos)
    return n.permute(3, 0, 1, 2), conf


def outward_from_umbilicus(origin_zyx: np.ndarray, umb_zyx: np.ndarray | None, side: int = 256) -> np.ndarray:
    """Unit radial outward vector `(0, dy, dx)` away from scroll umbilicus (recto -> verso)."""
    if umb_zyx is None or len(umb_zyx) < 2:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half = 0.5 * float(side)
    cz, cy, cx = float(origin_zyx[0]) + half, float(origin_zyx[1]) + half, float(origin_zyx[2]) + half
    uz = umb_zyx[:, 0]
    uy = float(np.interp(cz, uz, umb_zyx[:, 1]))
    ux = float(np.interp(cz, uz, umb_zyx[:, 2]))
    v = np.array([0.0, cy - uy, cx - ux], dtype=np.float32)
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-6)


def _robust_mad_valid_batch(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in range(x.shape[0]):
        q = x[i][valid[i]]
        if q.numel() < 2000:
            continue
        q = q[:: max(1, q.numel() // 400000)]
        lo, hi = torch.quantile(q, 0.01), torch.quantile(q, 0.99)
        q = q.clamp(lo, hi)
        med = q.median()
        mad = 1.4826 * (q - med).abs().median()
        out[i] = torch.where(valid[i], (x[i].clamp(lo, hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x[i]))
    return out


@torch.inference_mode()
def run_dense_foliation_branch(
    x_raw: torch.Tensor,
    x_read: torch.Tensor,
    surf_t: torch.Tensor,
    outward_np: np.ndarray,
    readers: Sequence[tuple[str, nn.Module, float, float]],  # (name, model, pu_floor, weight)
    dev: torch.device,
    *,
    q_neural: torch.Tensor | None = None,
    mix_neural: float = 0.20,
    step: int = 2,
    tile: int = 256,
    grid: int = 8,
    layers: int = 17,
    batch: int = 6,
    smooth: float = 4.0,
    iters: int = 8,
    lam: float = 0.05,
    anch: float = 0.03,
    smax: float = 96.0,
    mix_surf: float = 0.50,
    snap: float = 1.0,
    rev_penalty: float = 0.35,
    power_p: float = 0.35,
    eps_floor: float = 0.01,
    d2_tta: bool = True,
    shift_w: float = -0.5,
) -> torch.Tensor:
    """Pure-local non-crossing WLS dense foliation + directional-gated multi-reader 3D lift inside `256^3`."""
    size = int(x_raw.shape[0])
    half = size / 2.0 - 0.5
    T = tile

    n, conf = compute_foliation_normals(x_raw, surf_t, q_neural=q_neural, mix_surf=mix_surf, mix_neural=mix_neural)
    Tmat = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf)
    o = torch.tensor(outward_np, dtype=torch.float32, device=dev)
    w = torch.linalg.eigh(Tmat.double().cpu())[1][:, 2].float().to(dev)
    w = w if (w @ o) >= 0 else -w
    z = torch.tensor([1.0, 0.0, 0.0], device=dev)
    v = -(z - (z @ w) * w)
    v = v / v.norm().clamp_min(1e-6)
    u = -torch.linalg.cross(w, -v)
    u = u / u.norm().clamp_min(1e-6)

    G = T // grid
    a = (torch.arange(G, device=dev) + 0.5) * grid - T / 2.0
    R = 0.5 * size * math.sqrt(3.0)
    s = torch.arange(-R, R, step, device=dev)
    ext = half * w.abs().sum()
    s = s[(s >= -ext) & (s <= ext) & (s.abs() <= smax)]
    S = len(s)
    if S < 2:
        return torch.zeros_like(x_raw)

    nw = torch.einsum("azyx,a->zyx", n, w)
    sg = torch.where(nw < 0, -1.0, 1.0)
    nw = (nw * sg).clamp_min(0.25)
    slope = torch.stack(
        [-torch.einsum("azyx,a->zyx", n, u) * sg / nw, -torch.einsum("azyx,a->zyx", n, v) * sg / nw, torch.ones_like(nw)]
    )
    fld = (slope * conf)[None]
    fld = _blur3d_5d(fld.transpose(0, 1), smooth / 4.0).transpose(0, 1)
    V, U = torch.meshgrid(a, a, indexing="ij")
    base = U[..., None] * u + V[..., None] * v

    def _at(h_: torch.Tensor):
        P_ = base[None] + h_[..., None] * w
        q_ = P_ / (size / 2.0)
        f_ = F.grid_sample(fld, q_.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        return f_[0] / f_[2].clamp_min(1e-4), f_[1] / f_[2].clamp_min(1e-4), f_[2]

    h = s[:, None, None].expand(S, G, G).clone()
    c_mid = G // 2
    anchor = anch * torch.exp(-(U ** 2 + V ** 2) / (2.0 * (2 * grid) ** 2))
    reach = 6
    for it_ in range(iters):
        gu, gv, cw = _at(h)
        cw = cw + 1e-3
        wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1])
        wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
        bu = 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * grid
        bv = 0.5 * (gv[:, 1:] + gv[:, :-1]) * grid
        data = torch.zeros_like(h)
        tgt = h
        if snap > 0.0 and it_ >= 2:
            ds = torch.arange(-reach, reach + 1, device=dev).float()
            P_ = base[None, None] + (h[None] + ds[:, None, None, None])[..., None] * w
            pr = F.grid_sample(
                surf_t[None, None],
                (P_ / (size / 2.0)).flip(-1).reshape(1, len(ds), S * G, G, 3),
                mode="bilinear", padding_mode="zeros", align_corners=False,
            )[0, 0].view(len(ds), S, G, G)
            q_ = pr.clamp_min(0) ** 2
            m_ = q_.sum(0)
            off = (q_ * ds[:, None, None, None]).sum(0) / m_.clamp_min(1e-3)
            have = (m_ > 0.3).float()
            c0 = slice(c_mid - 1, c_mid + 1)
            a0 = (off * have)[:, c0, c0].sum((1, 2)) / have[:, c0, c0].sum((1, 2)).clamp_min(1)
            ok_ = (have[:, c0, c0].sum((1, 2)) >= 2) & (a0.abs() < reach - 2)
            data = snap * 0.05 * have * ok_[:, None, None].float() * ((off - a0[:, None, None]).abs() < 4)
            tgt = h + off - a0[:, None, None]

        def _A(t_: torch.Tensor) -> torch.Tensor:
            du = wu * (t_[:, :, 1:] - t_[:, :, :-1])
            dv = wv * (t_[:, 1:] - t_[:, :-1])
            o_ = (anchor + data) * t_ - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
            for d_ in (1, 2):
                k_ = t_.narrow(d_, 2, G - 2) - 2.0 * t_.narrow(d_, 1, G - 2) + t_.narrow(d_, 0, G - 2)
                i_ = 2 * (2 - d_)
                for off_, m_ in ((0, 1.0), (1, -2.0), (2, 1.0)):
                    pp = [0, 0, 0, 0]
                    pp[i_] = off_
                    pp[i_ + 1] = 2 - off_
                    o_ = o_ + lam * m_ * F.pad(k_, pp)
            return o_

        b_vec = anchor * s[:, None, None] + data * tgt
        tu, tv = wu * bu, wv * bv
        b_vec = b_vec - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
        xv = h.clone()
        rv = b_vec - _A(xv)
        pv = rv.clone()
        rs = (rv * rv).sum((1, 2), keepdim=True)
        for _ in range(40):
            Ap = _A(pv)
            al = rs / (pv * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12)
            xv = xv + al * pv
            rv = rv - al * Ap
            rn = (rv * rv).sum((1, 2), keepdim=True)
            pv = rv + rn / rs.clamp_min(1e-12) * pv
            rs = rn
        h = 0.3 * h + 0.7 * xv if it_ < iters - 1 else xv
    h = torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=dev)[:, None, None]

    H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]
    a_t = torch.arange(T, device=dev) + 0.5 - T / 2.0
    Vt, Ut = torch.meshgrid(a_t, a_t, indexing="ij")
    base_t = Ut[..., None] * u + Vt[..., None] * v
    gu, gv = torch.gradient(H, dim=2)[0], torch.gradient(H, dim=1)[0]
    N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / torch.sqrt(1.0 + gu ** 2 + gv ** 2)[..., None]

    ks = -(torch.arange(layers, device=dev) - layers // 2)  # flip_w=True: verso -> recto
    P = torch.zeros((S, T, T), device=dev)
    vol = x_read[None, None]
    wtot = sum(rw for _, _, _, rw in readers)
    denom = max(1.0 - 0.5 * rev_penalty, 0.5)
    syms = [((), ()), ((3, 4), (1, 2)), ((4,), (2,)), ((3,), (1,))] if d2_tta else [((), ()), ((3, 4), (1, 2))]

    for i in range(0, S, batch):
        c = base_t[None] + H[i : i + batch][..., None] * w
        B = c.shape[0]
        q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N[i : i + batch][:, None]
        ins = (q.abs() <= half).all(-1)
        lay = F.grid_sample(
            vol, (q / (size / 2.0)).flip(-1).view(1, B * layers, T, T, 3),
            mode="bilinear", padding_mode="border", align_corners=False,
        )[0, 0].view(B, layers, T, T)
        ok = ins & (lay > 0)
        if not (ok.float().mean((1, 2, 3)) > 0.02).any():
            continue
        inp_f = _robust_mad_valid_batch(lay, ok)[:, None]
        inp_r = torch.flip(inp_f, dims=(2,))
        acc_pow = torch.zeros((B, T, T), device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            for _, net, pu_fl, rw in readers:
                p_r = torch.zeros((B, T, T), device=dev, dtype=torch.float32)
                for d_in, d_out in syms:
                    xf = torch.flip(inp_f, dims=d_in) if d_in else inp_f
                    xr = torch.flip(inp_r, dims=d_in) if d_in else inp_r
                    pf = torch.sigmoid(net(xf)[:, 0].float())
                    pr = torch.sigmoid(net(xr)[:, 0].float())
                    if pu_fl > 0.0:
                        pf = ((pf - pu_fl) / (1.0 - pu_fl)).clamp(0.0, 1.0)
                        pr = ((pr - pu_fl) / (1.0 - pu_fl)).clamp(0.0, 1.0)
                    pn = ((pf - rev_penalty * pr).clamp(0.0, 1.0) / denom).clamp(0.0, 1.0)
                    if d_out:
                        pn = torch.flip(pn, dims=d_out)
                    p_r += pn / float(len(syms))
                acc_pow += (rw / wtot) * p_r.clamp_min(eps_floor).pow(power_p)
        p_fused = acc_pow.pow(1.0 / power_p).clamp(0.0, 1.0)
        P[i : i + B] = p_fused * (ok.float().mean(1) > 0.5).float()

    # Rasterize back to 3D crop coordinates with pure-physics centerline->recto shift `shift_w`
    Hs = H + float(shift_w)
    wi = torch.arange(int(math.floor(float(s[0]) + shift_w)) - 2, int(math.ceil(float(s[-1]) + shift_w)) + 3, device=dev).float()
    Hc = Hs.permute(1, 2, 0).reshape(-1, S).contiguous()
    Pc = P.permute(1, 2, 0).reshape(-1, S)
    Wgrid = wi[None].expand(Hc.shape[0], -1).contiguous()
    j = torch.searchsorted(Hc, Wgrid).clamp(1, S - 1)
    h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j)
    t = ((Wgrid - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0.0, 1.0)
    Rv = (Pc.gather(1, j - 1) * (1.0 - t) + Pc.gather(1, j) * t)
    Rv = Rv.reshape(1, T * T, len(wi)).transpose(1, 2).reshape(1, 1, len(wi), T, T)
    g = torch.arange(size, device=dev) - half
    Z, Y, X = torch.meshgrid(g, g, g, indexing="ij")
    Q = torch.stack([Z, Y, X], -1)
    cu, cv, cw = Q @ u, Q @ v, Q @ w
    co = torch.stack([cu / (T / 2.0), cv / (T / 2.0), 2.0 * (cw - wi[0] + 0.5) / len(wi) - 1.0], -1)[None]
    out = F.grid_sample(Rv, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    return (out * (x_raw > 0).float()).clamp(0.0, 1.0).float()


@torch.inference_mode()
def read_peeled_sheets_vol3d(
    model: nn.Module,
    ct_dog: torch.Tensor,
    sheets: PeeledSheets,
    dev: torch.device,
    *,
    read_depth_shift: float = 0.75,
    rev_penalty: float = 0.35,
    sheet_smooth_sigma: float = 1.0,
    tile_hw: int = 384,
    batch_size: int = 2,
) -> torch.Tensor:
    """21-layer 3D `AtlasReaderV5MIT` inference on peeled sheets with fiber alignment + 4-way D2 TTA."""
    S, H, W = sheets.masks.shape
    side_lim = float(ct_dog.shape[0] - 1)
    ch, cw = min(H, tile_hw), min(W, tile_hw)
    layers = [float(d) for d in range(-10, 11)]

    valid_ids, slabs_f, slabs_r, angles = [], [], [], []
    for k in range(S):
        mk = sheets.masks[k]
        if not bool(mk.any().item()):
            continue
        pts_k = (sheets.points[k] + read_depth_shift * sheets.normals[k]).clamp(0.0, side_lim)
        slab_t = torch.stack([_sample_trilinear_3d(ct_dog, pts_k + dd * sheets.normals[k]) for dd in layers], dim=0)
        slab_t = slab_t * mk.float()[None]
        ang = estimate_recto_fiber_angle_deg(slab_t[2:19].cpu().numpy(), mk.cpu().numpy(), disambiguate_90=False)
        if abs(ang) < 4.0:
            ang = 0.0
        slab_rot = _rotate_tensor_2d_gpu(slab_t, -ang, mode="bilinear") if abs(ang) >= 4.0 else slab_t
        if H == tile_hw and W == tile_hw:
            patch = slab_rot
        else:
            patch = torch.zeros((VOL3D_LAYERS, tile_hw, tile_hw), device=dev, dtype=torch.float32)
            patch[:, :ch, :cw] = slab_rot[:, :ch, :cw]
        xf = _normalize_robust_mad_gpu(patch)
        valid_ids.append(k)
        angles.append(ang)
        slabs_f.append(xf)
        slabs_r.append(torch.flip(xf, dims=(0,)))

    out = torch.zeros((S, H, W), device=dev, dtype=torch.float32)
    if not valid_ids:
        return out

    xf_all = torch.stack(slabs_f, dim=0)[:, None]
    xr_all = torch.stack(slabs_r, dim=0)[:, None]
    N = len(valid_ids)
    denom = max(1.0 - 0.5 * rev_penalty, 0.5)
    p_acc = torch.zeros((N, tile_hw, tile_hw), device=dev)
    syms = [((), ()), ((3, 4), (1, 2)), ((4,), (2,)), ((3,), (1,))]
    for i in range(0, N, batch_size):
        b_cur = min(batch_size, N - i)
        p_b = torch.zeros((b_cur, tile_hw, tile_hw), device=dev)
        for d_in, d_out in syms:
            xf = torch.flip(xf_all[i : i + b_cur], dims=d_in) if d_in else xf_all[i : i + b_cur]
            xr = torch.flip(xr_all[i : i + b_cur], dims=d_in) if d_in else xr_all[i : i + b_cur]
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pf = torch.sigmoid(model(xf)[0].float())[:, 0]
                pr = torch.sigmoid(model(xr)[0].float())[:, 0]
            pn = ((pf - rev_penalty * pr).clamp(0.0, 1.0) / denom).clamp(0.0, 1.0)
            if d_out:
                pn = torch.flip(pn, dims=d_out)
            p_b += pn / 4.0
        p_acc[i : i + b_cur] = p_b

    ks = _gauss_kernel_1d(sheet_smooth_sigma, dev) if sheet_smooth_sigma > 0.0 else None
    rad = int(ks.numel() // 2) if ks is not None else 0
    k_h = ks.view(1, 1, -1, 1) if ks is not None else None
    k_w = ks.view(1, 1, 1, -1) if ks is not None else None
    for idx_v, sk in enumerate(valid_ids):
        p2 = p_acc[idx_v, :H, :W]
        ang = angles[idx_v]
        if abs(ang) >= 4.0:
            p2 = _rotate_tensor_2d_gpu(p2[None], ang, mode="bilinear")[0]
        mk_f = sheets.masks[sk].float()
        if k_h is not None and k_w is not None:
            pm = (p2 * mk_f)[None, None]
            mm = mk_f[None, None]
            pm = F.conv2d(F.pad(pm, (0, 0, rad, rad), mode="replicate"), k_h)
            pm = F.conv2d(F.pad(pm, (rad, rad, 0, 0), mode="replicate"), k_w)
            mm = F.conv2d(F.pad(mm, (0, 0, rad, rad), mode="replicate"), k_h)
            mm = F.conv2d(F.pad(mm, (rad, rad, 0, 0), mode="replicate"), k_w)
            p2 = pm[0, 0] / mm[0, 0].clamp_min(1e-4)
        out[sk] = (p2 * mk_f).clamp(0.0, 1.0)
    return out
