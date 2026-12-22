"""Standalone MIT-clean core primitives for AtlasInk3D (zero runtime dependency on external repos).

Includes:
  - Separable 3D DoG CT sharpening (`dog_sharpen_3d`)
  - Exact `robust_mad` (`p1..p99`, `1.4826 * MAD`) slab normalization
  - Surgical hole-only `AtlasTopoNet v1.0` + `WSM-v2` surface fusion (`surgical_atn_wsm_band`)
  - Non-veto multi-family probability fusion (`fuse_probs`: arith / power / soft_geom / hard_geom)
  - Multi-reader peeled sheet reader supporting both `Hybrid3D2D` and `AtlasDepthAttnConvNeXt25D`
  - Thin-slab Voronoi-weighted 3D splatting (`splat_sheets_to_crop`) + 3D Hann blending window
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas_ink_3d.physics_degrade import blur3d_tensor


def load_atlas_topo_net(
    device: torch.device,
    weights_path: str | Path | None = None,
    backbone_ckpt_path: str | Path | None = None,
) -> nn.Module:
    """Load compliant AtlasTopoNet v1.0 (ScrollPrize DINOvol backbone + TopoDecoder)."""
    from atlas_topo_net.model import AtlasTopoNet, BASE_FILE

    root = Path(__file__).resolve().parent.parent
    w_path = Path(weights_path) if weights_path else (root / "weights/atlas_topo_net_v1.safetensors")
    if not w_path.exists():
        alt = root / "weights/atlas_topo_net/atlas_topo_net_v1.safetensors"
        if alt.exists():
            w_path = alt
    bb_path = Path(backbone_ckpt_path) if backbone_ckpt_path else (root / "weights" / BASE_FILE)
    model = AtlasTopoNet.from_pretrained(w_path, ckpt_path=bb_path).to(device).eval()
    return model


@torch.inference_mode()
def predict_atlas_topo_in_crop(
    atn: nn.Module,
    crop_ct_np: np.ndarray,
    device: torch.device,
    tile_size: int = 128,
    stride: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run compliant AtlasTopoNet v1.0 over a 256^3 crop with 3D Hann blending & Q=nn^T tensor averaging.
    Returns `(band_prob [D,H,W], normal_zyx [3,D,H,W], valley_prob [D,H,W])` on `device`.
    """
    D, H, W = crop_ct_np.shape
    w1d = torch.hann_window(tile_size + 2, device=device, dtype=torch.float32)[1:-1].clamp(min=0.05)
    win = w1d[:, None, None] * w1d[None, :, None] * w1d[None, None, :]

    b_acc = torch.zeros((D, H, W), dtype=torch.float32, device=device)
    v_acc = torch.zeros((D, H, W), dtype=torch.float32, device=device)
    q_acc = torch.zeros((6, D, H, W), dtype=torch.float32, device=device)
    w_acc = torch.zeros((D, H, W), dtype=torch.float32, device=device)

    starts_z = sorted(set(list(range(0, max(1, D - tile_size + 1), stride)) + [max(0, D - tile_size)]))
    starts_y = sorted(set(list(range(0, max(1, H - tile_size + 1), stride)) + [max(0, H - tile_size)]))
    starts_x = sorted(set(list(range(0, max(1, W - tile_size + 1), stride)) + [max(0, W - tile_size)]))

    tiles, coords = [], []
    for z0 in starts_z:
        for y0 in starts_y:
            for x0 in starts_x:
                tiles.append(crop_ct_np[z0 : z0 + tile_size, y0 : y0 + tile_size, x0 : x0 + tile_size])
                coords.append((z0, y0, x0))

    bs = 2
    for i in range(0, len(tiles), bs):
        batch = torch.from_numpy(np.ascontiguousarray(np.stack(tiles[i : i + bs], axis=0))).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = atn(batch, return_aux=True)
        bp = out["band"][:, 0].float().sigmoid()
        vp = out["valley"][:, 0].float().sigmoid()
        nrm = out["normal"].float().flip(1)
        nrm = nrm / nrm.norm(dim=1, keepdim=True).clamp(min=1e-6)
        for j, (z0, y0, x0) in enumerate(coords[i : i + bs]):
            sl = (slice(z0, z0 + tile_size), slice(y0, y0 + tile_size), slice(x0, x0 + tile_size))
            b_acc[sl] += bp[j] * win
            v_acc[sl] += vp[j] * win
            nj = nrm[j]
            q_acc[(0, *sl)] += (nj[0] * nj[0]) * win
            q_acc[(1, *sl)] += (nj[0] * nj[1]) * win
            q_acc[(2, *sl)] += (nj[0] * nj[2]) * win
            q_acc[(3, *sl)] += (nj[1] * nj[1]) * win
            q_acc[(4, *sl)] += (nj[1] * nj[2]) * win
            q_acc[(5, *sl)] += (nj[2] * nj[2]) * win
            w_acc[sl] += win

    inv_w = 1.0 / w_acc.clamp(min=1e-6)
    band = b_acc * inv_w
    valley = v_acc * inv_w
    q = torch.nan_to_num(q_acc * inv_w[None], nan=0.0, posinf=0.0, neginf=0.0)
    c0_ok = (q[0] >= q[3]) & (q[0] >= q[5])
    c1_ok = (~c0_ok) & (q[3] >= q[5])
    x0 = torch.where(c0_ok, q[0], torch.where(c1_ok, q[1], q[2]))
    x1 = torch.where(c0_ok, q[1], torch.where(c1_ok, q[3], q[4]))
    x2 = torch.where(c0_ok, q[2], torch.where(c1_ok, q[4], q[5]))
    for _ in range(6):
        v0 = q[0] * x0 + q[1] * x1 + q[2] * x2
        v1 = q[1] * x0 + q[3] * x1 + q[4] * x2
        v2 = q[2] * x0 + q[4] * x1 + q[5] * x2
        nm = torch.sqrt(v0 * v0 + v1 * v1 + v2 * v2).clamp(min=1e-8)
        x0, x1, x2 = v0 / nm, v1 / nm, v2 / nm
    n_out = torch.stack([x0, x1, x2], dim=0).contiguous()
    return band, n_out, valley


@dataclass
class AtlasReaderSpec:
    name: str
    model: nn.Module
    weight: float = 1.0
    pu_floor: float = 0.0
    rev_penalty: float = 0.35


@torch.inference_mode()
def dog_sharpen_3d(vol: torch.Tensor, alpha: float = 0.35) -> torch.Tensor:
    """Fast 3D multi-scale DoG CT sharpening matching synchrotron 9 um papyrus-ink contrast."""
    a = float(alpha)
    if a <= 1e-4:
        return vol.float()
    v = vol.float()
    mu = v.mean()
    sd = v.std().clamp(min=1e-5)
    vz = (v - mu) / sd
    out = 2.981 * vz
    for c, s in zip((-3.092, 0.928, 0.153, 0.174), (0.6, 1.2, 2.5, 5.0)):
        out = out + c * blur3d_tensor(vz, s)
    out = (out - out.mean()) / out.std().clamp(min=1e-5)
    return (1.0 - a) * v + a * (out * sd + mu)


@torch.inference_mode()
def surgical_atn_wsm_band(
    b_wsm: torch.Tensor,
    b_atn: torch.Tensor,
    v_atn: torch.Tensor,
) -> torch.Tensor:
    """Keep WSM-v2's razor-sharp ridge intact; ONLY rescue dropouts & carve high-confidence valleys."""
    v_cut = ((v_atn - 0.55) / 0.45).clamp(0.0, 1.0)
    b_sharp = b_wsm * (1.0 - 0.35 * v_cut)
    hole_gate = (
        ((0.30 - b_wsm) / 0.20).clamp(0.0, 1.0)
        * ((b_atn - 0.50) / 0.30).clamp(0.0, 1.0)
        * (1.0 - v_atn).clamp(0.0, 1.0)
    )
    return torch.maximum(b_sharp, hole_gate * 0.72 * b_atn).clamp(0.0, 1.0)


@torch.inference_mode()
def fuse_probs(
    prob_map: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    *,
    mode: str = "power",
    eps_floor: float = 0.04,
    power_p: float = 0.5,
) -> torch.Tensor:
    """Non-veto multi-family reader fusion (`arith`, `power`, `soft_geom`, `hard_geom`)."""
    keys = [k for k, w in weights.items() if float(w) > 0.0 and k in prob_map]
    assert len(keys) > 0, f"No overlapping readers in {list(weights.keys())} vs {list(prob_map.keys())}"
    w_tot = sum(float(weights[k]) for k in keys)

    if mode == "arith":
        acc = torch.zeros_like(prob_map[keys[0]], dtype=torch.float32)
        for k in keys:
            acc = acc + (float(weights[k]) / w_tot) * prob_map[k].float()
        return acc.clamp(0.0, 1.0)

    if mode == "power":
        p = float(power_p)
        acc = torch.zeros_like(prob_map[keys[0]], dtype=torch.float32)
        for k in keys:
            acc = acc + (float(weights[k]) / w_tot) * prob_map[k].float().clamp(min=1e-6).pow(p)
        return acc.clamp(min=0.0).pow(1.0 / p).clamp(0.0, 1.0)

    if mode == "soft_geom":
        eps = float(eps_floor)
        log_acc = torch.zeros_like(prob_map[keys[0]], dtype=torch.float32)
        for k in keys:
            log_acc = log_acc + (float(weights[k]) / w_tot) * torch.log(prob_map[k].float().clamp(0.0, 1.0) + eps)
        out = (torch.exp(log_acc) - eps) / max(1e-6, 1.0 - eps)
        return out.clamp(0.0, 1.0)

    if mode == "hard_geom":
        log_acc = torch.zeros_like(prob_map[keys[0]], dtype=torch.float32)
        for k in keys:
            log_acc = log_acc + (float(weights[k]) / w_tot) * torch.log(prob_map[k].float().clamp(min=1e-5, max=1.0))
        return torch.exp(log_acc).clamp(0.0, 1.0)

    raise ValueError(f"Unsupported fusion mode: {mode}")


def make_3d_hann_window(side: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Smooth 3D cosine Hann window with 0.05 floor for seamless Exception-2 overlapping tile blending."""
    w1 = np.maximum(np.hanning(side + 2)[1:-1], 0.05).astype(np.float32)
    w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    return torch.from_numpy(w3).to(device)


def tile_starts_1d(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts
