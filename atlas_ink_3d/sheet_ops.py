"""Standalone MIT-clean sheet-peeling, multi-reader inference, Voronoi splatting, and HTTP Zarr I/O.

Zero external repo dependency (`baselines/`, `villa/`, `vc_reader/` are never imported).
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import requests
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from atlas_ink_3d.models.hybrid_3d2d import Hybrid3D2DTeacher
from atlas_ink_3d.models.wsm_v2 import WindingSurfaceModelV2

DOG_SIGMAS: tuple[float, ...] = (0.6, 1.2, 2.5, 5.0)
DOG_COEFS: tuple[float, ...] = (2.981, -3.092, 0.928, 0.153, 0.174)


class SparseCachedHTTPStore(MutableMapping):
    """Read-only HTTP Zarr store with local disk caching and clean HTTP 404 sparse-chunk handling."""

    def __init__(self, base_url: str, cache_dir: Path | None = None, timeout: int = 45) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        retry = Retry(
            total=5,
            connect=5,
            read=5,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "HEAD"],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=32)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        if cache_dir is not None:
            slug = hashlib.sha1(self.base_url.encode("utf-8")).hexdigest()[:16]
            self.cache_root: Path | None = cache_dir / f"zarr_{slug}"
            self.cache_root.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_root = None

    def _cache_paths(self, key: str) -> tuple[Path, Path] | None:
        if self.cache_root is None:
            return None
        safe = key.lstrip("/").replace("/", "__")
        return self.cache_root / safe, self.cache_root / f"{safe}.missing"

    def __getitem__(self, key: str) -> bytes:
        cp = self._cache_paths(key)
        if cp is not None:
            data_p, miss_p = cp
            if data_p.exists():
                return data_p.read_bytes()
            if miss_p.exists():
                raise KeyError(key)
        url = f"{self.base_url}/{key.lstrip('/')}"
        resp = self._session.get(url, timeout=self.timeout)
        if resp.status_code == 404:
            if cp is not None:
                cp[1].touch()
            raise KeyError(key)
        resp.raise_for_status()
        data = resp.content
        if cp is not None:
            tmp = cp[0].with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(cp[0])
        return data

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self[key]
            return True
        except KeyError:
            return False

    def __setitem__(self, key: str, value: bytes) -> None:
        raise PermissionError("HTTP Zarr store is read-only")

    def __delitem__(self, key: str) -> None:
        raise PermissionError("HTTP Zarr store is read-only")

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


def _gauss_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    r = max(1, int(math.ceil(3.5 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur3d_tensor(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on a `(D, H, W)` float tensor."""
    if sigma <= 1e-4:
        return vol.float()
    k = _gauss_kernel_1d(sigma, vol.device)
    r = int(k.numel() // 2)
    v = vol.float()[None, None]
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = int(k.numel())
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(shape))
    return v[0, 0]


def dog_sharpen_3d(
    vol: torch.Tensor,
    *,
    alpha: float = 1.0,
    sigmas: tuple[float, ...] = DOG_SIGMAS,
    coefs: tuple[float, ...] = DOG_COEFS,
) -> torch.Tensor:
    """Pure-math 5-term separable 3D DoG inverse filter blended by `alpha in [0, 1]`."""
    v = vol.float()
    if alpha <= 0.0:
        return v
    mu = v.mean()
    sd = v.std().clamp(min=1e-6)
    vz = (v - mu) / sd
    out = coefs[0] * vz
    for c, s in zip(coefs[1:], sigmas):
        out = out + c * blur3d_tensor(vz, s)
    out = (out - out.mean()) / out.std().clamp(min=1e-6)
    sharpened = out * sd + mu
    if alpha >= 1.0:
        return sharpened
    return (1.0 - alpha) * v + alpha * sharpened


def _sample_trilinear_3d(vol: torch.Tensor, pts_zyx: torch.Tensor) -> torch.Tensor:
    """Trilinearly sample a `(D, H, W)` or `(C, D, H, W)` tensor at `(..., 3)` zyx voxel coords."""
    squeeze_c = vol.ndim == 3
    v = vol[None, None] if squeeze_c else vol[None]
    D, H, W = v.shape[2], v.shape[3], v.shape[4]
    flat = pts_zyx.reshape(-1, 3)
    gx = 2.0 * flat[:, 2] / max(W - 1, 1) - 1.0
    gy = 2.0 * flat[:, 1] / max(H - 1, 1) - 1.0
    gz = 2.0 * flat[:, 0] / max(D - 1, 1) - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, 1, -1, 3)
    out = F.grid_sample(v.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True)
    out = out[0, :, 0, 0, :].reshape((v.shape[1],) + tuple(pts_zyx.shape[:-1]))
    return out[0] if squeeze_c else out


@dataclass
class PeeledSheets:
    points: torch.Tensor   # (S, H, W, 3) zyx voxel coords inside crop
    normals: torch.Tensor  # (S, H, W, 3) unit recto normals (papyrus -> recto air)
    masks: torch.Tensor    # (S, H, W) bool valid mask inside crop


@dataclass
class ReaderSpec:
    name: str
    model: Hybrid3D2DTeacher | Any
    weight: float = 1.0
    pu_floor: float = 0.0
    rev_penalty: float = 0.35


@torch.inference_mode()
def _compute_crop_tangential_fiber_field(
    ct: torch.Tensor,
    d_row: torch.Tensor,
    d_col: torch.Tensor,
) -> torch.Tensor:
    ct_s = blur3d_tensor(ct, 1.0)
    mu = ct_s.mean()
    sd = ct_s.std().clamp(min=1e-5)
    ct_z = (ct_s - mu) / sd
    gz, gy, gx = torch.gradient(ct_z)
    g_r = gz * d_row[0] + gy * d_row[1] + gx * d_row[2]
    g_c = gz * d_col[0] + gy * d_col[1] + gx * d_col[2]
    j_rr = blur3d_tensor(g_r * g_r, 1.6)
    j_cc = blur3d_tensor(g_c * g_c, 1.6)
    j_rc = blur3d_tensor(g_r * g_c, 1.6)
    tr = (j_rr + j_cc).clamp(min=1e-5)
    c2 = (j_cc - j_rr) / tr
    s2 = (-2.0 * j_rc) / tr
    ct_n = ct_z.clamp(-3.0, 3.0) / 3.0
    return torch.stack([c2, s2, ct_n], dim=0)


def harmonic_bridge_sheets(
    sheets: PeeledSheets,
    side: int,
    *,
    closing_r: int = 12,
    max_dist: float = 18.0,
    n_iter: int = 30,
) -> PeeledSheets:
    """Smoothly bridge interior WSM-v2 dropout holes & bays on peeled sheets via harmonic 3D inpainting."""
    if closing_r <= 0 or max_dist <= 0.0:
        return sheets
    pts_all = sheets.points.detach().cpu().numpy().copy()
    nrm_all = sheets.normals.detach().cpu().numpy().copy()
    msk_all = sheets.masks.detach().cpu().numpy().copy().astype(bool)
    n_sheets = int(msk_all.shape[0])

    for s in range(n_sheets):
        mk = msk_all[s]
        if int(mk.sum()) < 256:
            continue
        pad = closing_r + 2
        target = ndi.binary_fill_holes(mk) | ndi.binary_closing(np.pad(mk, pad), iterations=closing_r)[pad:-pad, pad:-pad]
        hole = target & (~mk)
        if not hole.any():
            continue
        dist, idx = ndi.distance_transform_edt(~mk, return_indices=True)
        hole = hole & (dist <= float(max_dist))
        if not hole.any():
            continue

        p = pts_all[s]
        n = nrm_all[s]
        for c in range(3):
            pc = p[..., c]
            pc[hole] = pc[idx[0][hole], idx[1][hole]]
            for _ in range(n_iter):
                nbr = 0.25 * (
                    np.roll(pc, 1, axis=0) + np.roll(pc, -1, axis=0)
                    + np.roll(pc, 1, axis=1) + np.roll(pc, -1, axis=1)
                )
                pc[hole] = nbr[hole]
            p[..., c] = pc

            nc = n[..., c]
            nc[hole] = nc[idx[0][hole], idx[1][hole]]
            for _ in range(n_iter):
                nbr = 0.25 * (
                    np.roll(nc, 1, axis=0) + np.roll(nc, -1, axis=0)
                    + np.roll(nc, 1, axis=1) + np.roll(nc, -1, axis=1)
                )
                nc[hole] = nbr[hole]
            n[..., c] = nc

        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        inb = ((p >= 0.0) & (p <= float(side - 1))).all(axis=-1)
        pts_all[s] = p
        nrm_all[s] = n
        msk_all[s] = mk | (hole & inb)

    dev = sheets.points.device
    return PeeledSheets(
        points=torch.from_numpy(pts_all).to(dev),
        normals=torch.from_numpy(nrm_all).to(dev),
        masks=torch.from_numpy(msk_all).to(dev),
    )


def _pooled_structure_tensor_2d(slices_dhw: np.ndarray, mask_2d: np.ndarray, sigma: float = 1.2) -> tuple[float, float, float]:
    inner = ndi.binary_erosion(mask_2d, iterations=3)
    if int(inner.sum()) < 128:
        inner = mask_2d
    jxx = jyy = jxy = 0.0
    n_sl = int(slices_dhw.shape[0])
    for s in range(n_sl):
        sl = slices_dhw[s].astype(np.float32)
        mean_val = float(sl[mask_2d].mean())
        img = np.where(mask_2d, sl, mean_val)
        sm = ndi.gaussian_filter(img, sigma=sigma)
        gy, gx = np.gradient(sm)
        jxx += float(np.mean(gx[inner] * gx[inner]))
        jyy += float(np.mean(gy[inner] * gy[inner]))
        jxy += float(np.mean(gx[inner] * gy[inner]))
    inv_n = 1.0 / max(n_sl, 1)
    return jxx * inv_n, jyy * inv_n, jxy * inv_n


def estimate_recto_fiber_angle_deg(
    slab_dhw: np.ndarray,
    mask_2d: np.ndarray,
    *,
    recto_indices: tuple[int, ...] = (6, 7, 8),
    verso_indices: tuple[int, ...] = (3, 4, 5),
    disambiguate_90: bool = True,
) -> float:
    if int(mask_2d.sum()) < 256:
        return 0.0
    n_d = int(slab_dhw.shape[0])
    r_idx = [i for i in recto_indices if 0 <= i < n_d] or [n_d // 2]
    rxx, ryy, rxy = _pooled_structure_tensor_2d(slab_dhw[r_idx], mask_2d, sigma=1.2)
    r_tr = max(rxx + ryy, 1e-6)
    r_coh = math.hypot(rxx - ryy, 2.0 * rxy) / r_tr

    if disambiguate_90:
        v_idx = [i for i in verso_indices if 0 <= i < n_d]
        if v_idx:
            vxx, vyy, vxy = _pooled_structure_tensor_2d(slab_dhw[v_idx], mask_2d, sigma=1.2)
            v_tr = max(vxx + vyy, 1e-6)
            dxx = (rxx / r_tr) - (vxx / v_tr)
            dyy = (ryy / r_tr) - (vyy / v_tr)
            dxy = (rxy / r_tr) - (vxy / v_tr)
            if math.hypot(dxx - dyy, 2.0 * dxy) >= 0.14:
                theta_g = 0.5 * math.degrees(math.atan2(2.0 * dxy, dxx - dyy))
                return float(theta_g - 90.0 if theta_g > 0.0 else theta_g + 90.0)

    if r_coh < 0.08:
        return 0.0
    ang = 0.5 * math.degrees(math.atan2(2.0 * rxy, rxx - ryy))
    while ang > 45.0:
        ang -= 90.0
    while ang <= -45.0:
        ang += 90.0
    return float(ang)


def _rotate_tensor_2d_gpu(x_chw: torch.Tensor, angle_deg: float, *, mode: str = "bilinear") -> torch.Tensor:
    if abs(angle_deg) < 1e-2:
        return x_chw
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[[ca, -sa, 0.0], [sa, ca, 0.0]]], device=x_chw.device, dtype=torch.float32)
    grid = F.affine_grid(theta, size=(1, x_chw.shape[0], x_chw.shape[1], x_chw.shape[2]), align_corners=False)
    out = F.grid_sample(x_chw.float()[None], grid, mode=mode, padding_mode="zeros", align_corners=False)
    return out[0]


def _normalize_robust_mad_gpu(slab_dhw: torch.Tensor, lower: float = 0.01, upper: float = 0.99) -> torch.Tensor:
    flat = slab_dhw.float().reshape(-1)
    if flat.numel() == 0:
        return slab_dhw.float()
    sample = flat[:: max(1, flat.numel() // 262144)] if flat.numel() > 262144 else flat
    q = torch.quantile(sample, torch.tensor([lower, upper], device=flat.device, dtype=torch.float32))
    lo, hi = q[0], q[1]
    clipped = flat.clamp(min=lo, max=hi)
    sample_c = sample.clamp(min=lo, max=hi)
    med = torch.median(sample_c)
    mad = torch.median((sample_c - med).abs())
    scale = 1.4826 * mad
    if not torch.isfinite(scale) or float(scale.item()) < 1e-3:
        sd = sample.std()
        scale = sd if (torch.isfinite(sd) and float(sd.item()) >= 1e-3) else torch.tensor(1.0, device=flat.device)
    out = (clipped - med) / scale
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    return out.view_as(slab_dhw)


@torch.inference_mode()
def read_peeled_sheets_multireader(
    readers: Sequence[ReaderSpec],
    ct: torch.Tensor,
    sheets: PeeledSheets,
    device: torch.device,
    *,
    enable_fiber_align: bool = True,
    disambiguate_recto_verso_90: bool = False,
    extra_rot_deg: float = 0.0,
    rot180_tta_mode: Literal["off", "mean", "rms", "max"] = "mean",
    enable_directional_gate: bool = True,
    enable_verso_flip_recovery: bool = False,
    reader_fusion_mode: Literal["arith", "geom"] = "arith",
    read_depth_shift: float = 0.75,
    sheet_smooth_sigma: float = 1.0,
    tile_hw: int = 384,
    batch_size: int = 8,
) -> torch.Tensor:
    """Fast GPU-batched multi-reader inference on every peeled sheet (`17 x 384 x 384`)."""
    n_sheets, H, W = sheets.masks.shape
    out = torch.zeros((n_sheets, H, W), device=device, dtype=torch.float32)
    layers = list(range(-8, 9))
    w_total = sum(max(r.weight, 0.0) for r in readers)
    assert w_total > 0.0

    valid_ids: list[int] = []
    slabs_fwd: list[torch.Tensor] = []
    slabs_rev: list[torch.Tensor] = []
    angles: list[float] = []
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

        ang = 0.0
        if enable_fiber_align:
            ang = estimate_recto_fiber_angle_deg(
                slab_t.cpu().numpy(), mask_k.cpu().numpy(), disambiguate_90=disambiguate_recto_verso_90
            )
            if abs(ang) < 4.0:
                ang = 0.0
        total_ang = float(ang) + float(extra_rot_deg)
        slab_rot = _rotate_tensor_2d_gpu(slab_t, -total_ang, mode="bilinear") if abs(total_ang) >= 4.0 else slab_t

        if H == tile_hw and W == tile_hw:
            patch_fwd = slab_rot
        else:
            patch_fwd = torch.zeros((len(layers), tile_hw, tile_hw), device=device, dtype=torch.float32)
            patch_fwd[:, :ch, :cw] = slab_rot[:, :ch, :cw]

        norm_fwd = _normalize_robust_mad_gpu(patch_fwd)
        valid_ids.append(k)
        angles.append(total_ang)
        slabs_fwd.append(norm_fwd)
        if enable_directional_gate:
            slabs_rev.append(torch.flip(norm_fwd, dims=[0]))

    if not valid_ids:
        return out

    n_val = len(valid_ids)
    fwd_all = torch.stack(slabs_fwd, dim=0)[:, None]
    rev_all = torch.stack(slabs_rev, dim=0)[:, None] if enable_directional_gate else None
    acc_all = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.float32)
    use_geom = reader_fusion_mode == "geom"
    zero_fwd = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.bool) if use_geom else None

    def _infer_dir_gated(rspec: ReaderSpec, x_fwd: torch.Tensor, x_rev: torch.Tensor | None) -> torch.Tensor:
        probs_fwd = []
        for i in range(0, n_val, batch_size):
            xb = x_fwd[i : i + batch_size]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pb = torch.sigmoid(rspec.model(xb)[:, 0].float())
            probs_fwd.append(pb)
        pf = torch.cat(probs_fwd, dim=0)
        if rspec.pu_floor > 0.0:
            pf = ((pf - rspec.pu_floor) / max(1.0 - rspec.pu_floor, 1e-4)).clamp(0.0, 1.0)
        if enable_directional_gate and rspec.rev_penalty > 0.0 and x_rev is not None:
            probs_rev = []
            for i in range(0, n_val, batch_size):
                xb = x_rev[i : i + batch_size]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pb = torch.sigmoid(rspec.model(xb)[:, 0].float())
                probs_rev.append(pb)
            pr = torch.cat(probs_rev, dim=0)
            if rspec.pu_floor > 0.0:
                pr = ((pr - rspec.pu_floor) / max(1.0 - rspec.pu_floor, 1e-4)).clamp(0.0, 1.0)
            denom = max(1.0 - 0.5 * rspec.rev_penalty, 0.5)
            return ((pf - rspec.rev_penalty * pr).clamp(0.0, 1.0) / denom).clamp(0.0, 1.0)
        return pf

    fwd_180 = rev_180 = None
    if rot180_tta_mode != "off":
        if ch == tile_hw and cw == tile_hw:
            fwd_180 = torch.rot90(fwd_all, k=2, dims=(-2, -1))
            rev_180 = torch.rot90(rev_all, k=2, dims=(-2, -1)) if rev_all is not None else None
        else:
            fwd_180 = torch.zeros_like(fwd_all)
            fwd_180[:, :, :, :ch, :cw] = torch.rot90(fwd_all[:, :, :, :ch, :cw], k=2, dims=(-2, -1))
            if rev_all is not None:
                rev_180 = torch.zeros_like(rev_all)
                rev_180[:, :, :, :ch, :cw] = torch.rot90(rev_all[:, :, :, :ch, :cw], k=2, dims=(-2, -1))

    def _combine_tta(p0: torch.Tensor, p180: torch.Tensor) -> torch.Tensor:
        if rot180_tta_mode == "mean":
            return 0.5 * (p0 + p180)
        if rot180_tta_mode == "rms":
            return torch.sqrt((0.5 * (p0 * p0 + p180 * p180)).clamp(min=0.0))
        return torch.maximum(p0, p180)

    def _unrot180(p_raw: torch.Tensor) -> torch.Tensor:
        if ch == tile_hw and cw == tile_hw:
            return torch.rot90(p_raw, k=2, dims=(-2, -1))
        out_r = torch.zeros_like(p_raw)
        out_r[:, :ch, :cw] = torch.rot90(p_raw[:, :ch, :cw], k=2, dims=(-2, -1))
        return out_r

    for rspec in readers:
        if rspec.weight <= 0.0:
            continue
        p0 = _infer_dir_gated(rspec, fwd_all, rev_all)
        if rot180_tta_mode != "off" and fwd_180 is not None:
            p180_raw = _infer_dir_gated(rspec, fwd_180, rev_180)
            p_eff = _combine_tta(p0, _unrot180(p180_raw))
        else:
            p_eff = p0
        rw = rspec.weight / w_total
        if use_geom and zero_fwd is not None:
            zero_fwd = zero_fwd | (p_eff <= 0.0)
            acc_all = acc_all + rw * torch.log(p_eff.clamp(min=1e-6))
        else:
            acc_all = acc_all + rw * p_eff

    if use_geom and zero_fwd is not None:
        acc_all = torch.where(zero_fwd, torch.zeros_like(acc_all), torch.exp(acc_all)).clamp(0.0, 1.0)

    if sheet_smooth_sigma > 0.0:
        ks = _gauss_kernel_1d(sheet_smooth_sigma, device)
        rad_s = int(ks.numel() // 2)
        k_h = ks.view(1, 1, -1, 1)
        k_w = ks.view(1, 1, 1, -1)
    else:
        rad_s = 0
        k_h = k_w = None

    for idx_v, k in enumerate(valid_ids):
        p2 = acc_all[idx_v, :H, :W]
        ang = angles[idx_v]
        if abs(ang) >= 4.0:
            p2 = _rotate_tensor_2d_gpu(p2[None], ang, mode="bilinear")[0]
        mask_f = sheets.masks[k].float()
        if sheet_smooth_sigma > 0.0 and k_h is not None and k_w is not None:
            pm = (p2 * mask_f)[None, None]
            mm = mask_f[None, None]
            pm = F.conv2d(F.pad(pm, (0, 0, rad_s, rad_s), mode="replicate"), k_h)
            pm = F.conv2d(F.pad(pm, (rad_s, rad_s, 0, 0), mode="replicate"), k_w)
            mm = F.conv2d(F.pad(mm, (0, 0, rad_s, rad_s), mode="replicate"), k_h)
            mm = F.conv2d(F.pad(mm, (rad_s, rad_s, 0, 0), mode="replicate"), k_w)
            p2 = pm[0, 0] / mm[0, 0].clamp(min=1e-4)
        out[k] = (p2 * mask_f).clamp(0.0, 1.0)
    return out


@torch.inference_mode()
def splat_sheets_to_crop(
    prob: torch.Tensor,
    sheets: PeeledSheets,
    side: int,
    *,
    slab_offsets: Sequence[float] = (-1.0, 0.0, 1.0),
    voronoi_sigma: float | None = None,
    outer_tap_amp: float = 1.0,
    outer_tap_min_abs_d: float = 3.5,
    far_tap_amp: float | None = None,
    far_tap_min_abs_d: float = 4.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trilinearly splat sheet ink onto a `(side, side, side)` recto band with sharp Voronoi competition."""
    device = prob.device
    value = torch.zeros(side**3, device=device, dtype=torch.float32)
    weight = torch.zeros_like(value)
    mask = sheets.masks
    p = sheets.points[mask]
    n = sheets.normals[mask]
    v = prob[mask]
    if p.numel() == 0:
        z = torch.zeros((side, side, side), device=device, dtype=torch.float32)
        return z, z

    stride = torch.tensor([side * side, side, 1], device=device, dtype=torch.long)
    offs_arr = np.asarray(slab_offsets, dtype=np.float32)
    mid_depth = float(np.median(offs_arr))
    use_voronoi = voronoi_sigma is not None and float(voronoi_sigma) > 0.0
    use_gauss = (not use_voronoi) and (len(slab_offsets) >= 4)
    wt_eps = 1e-20 if use_voronoi else 1e-5
    for depth in slab_offsets:
        rel_d = abs(float(depth) - mid_depth)
        if use_voronoi:
            d_wt = math.exp(-0.5 * (rel_d / float(voronoi_sigma)) ** 2)
        elif use_gauss:
            d_wt = math.exp(-0.5 * (rel_d / 1.10) ** 2)
        else:
            d_wt = 1.0 if rel_d < 1e-4 else 0.65
        if far_tap_amp is not None and rel_d >= float(far_tap_min_abs_d):
            amp = float(far_tap_amp)
        elif rel_d >= float(outer_tap_min_abs_d):
            amp = float(outer_tap_amp)
        else:
            amp = 1.0
        q = p + float(depth) * n
        low = q.floor()
        frac = q - low
        for cz in (0, 1):
            wz = frac[:, 0] if cz else (1.0 - frac[:, 0])
            iz = low[:, 0].long() + cz
            for cy in (0, 1):
                wy = frac[:, 1] if cy else (1.0 - frac[:, 1])
                iy = low[:, 1].long() + cy
                for cx in (0, 1):
                    wx = frac[:, 2] if cx else (1.0 - frac[:, 2])
                    ix = low[:, 2].long() + cx
                    inside = (iz >= 0) & (iz < side) & (iy >= 0) & (iy < side) & (ix >= 0) & (ix < side)
                    if not inside.any():
                        continue
                    w = (wz[inside] * wy[inside] * wx[inside]) * d_wt
                    j = iz[inside] * stride[0] + iy[inside] * stride[1] + ix[inside] * stride[2]
                    value.index_add_(0, j, w * (amp * v[inside]))
                    weight.index_add_(0, j, w)

    val_3d = value.view(side, side, side)
    wt_3d = weight.view(side, side, side)
    prob_3d = torch.where(wt_3d > wt_eps, val_3d / wt_3d.clamp(min=wt_eps), torch.zeros_like(val_3d))
    return prob_3d, wt_3d


@torch.inference_mode()
def predict_wsm_v2_unsigned_with_umbilicus(
    wsm: WindingSurfaceModelV2,
    crop_f32: np.ndarray,
    umb_zyx: np.ndarray,
    origin_zyx: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% cleanroom WSM-v2 + Umbilicus + CT physical polarity (ZERO private sign heads!)."""
    from atlas_ink_3d.peel_manifold import umbilicus_radial_field_zyx

    side = int(crop_f32.shape[0])
    tsz = 192
    stride = 64
    ramp = torch.from_numpy(np.maximum(np.hanning(tsz), 0.05).astype(np.float32)).to(device)
    win = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]

    b_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    n_acc = torch.zeros((3, side, side, side), device=device, dtype=torch.float32)
    phi_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    w_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    w_phi_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)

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
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    band_logits, normal_zyx, phi_full = wsm(xt)
                bp = torch.sigmoid(band_logits[0, 0].float())
                nz = F.normalize(normal_zyx[0].float(), dim=0, eps=1e-6)
                ph = phi_full[0, 0].float()
                r_sl = r_in[(slice(None),) + sl]
                dot_r = (nz * r_sl).sum(dim=0, keepdim=True)
                nz = nz * torch.where(dot_r < 0.0, -1.0, 1.0)

                # Step A: Orient tile winding phase so grad(ph) points consistently along +nz
                gpz, gpy, gpx = torch.gradient(ph)
                proj = gpz * nz[0] + gpy * nz[1] + gpx * nz[2]
                m_band = bp > 0.35
                mean_proj = float(proj[m_band].mean().item()) if bool(m_band.any().item()) else float(proj.mean().item())
                if mean_proj < 0.0:
                    ph = -ph

                # Step B: Stitch tile phase continuously onto already-accumulated tiles via overlap band median
                w_ov = w_phi_acc[sl]
                has_ov = w_ov > 0.05
                if bool(has_ov.any().item()):
                    phi_prev = phi_acc[sl] / w_ov.clamp(min=1e-6)
                    band_prev = b_acc[sl] / w_acc[sl].clamp(min=1e-6)
                    ov_band = has_ov & (bp > 0.35) & (band_prev > 0.35)
                    ov_use = ov_band if int(ov_band.sum().item()) >= 64 else has_ov
                    diff_ov = (phi_prev - ph)[ov_use]
                    if diff_ov.numel() > 65536:
                        diff_ov = diff_ov[:: max(1, diff_ov.numel() // 65536)]
                    ph = ph + float(torch.median(diff_ov).item())

                b_acc[sl] += bp * win
                n_acc[(slice(None),) + sl] += nz * win[None]
                phi_acc[sl] += ph * win
                w_acc[sl] += win
                w_phi_acc[sl] += win

    ws = w_acc.clamp(min=1e-6)
    band = b_acc / ws
    nrm = F.normalize(n_acc / ws[None], dim=0, eps=1e-6)
    phi = phi_acc / w_phi_acc.clamp(min=1e-6)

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
