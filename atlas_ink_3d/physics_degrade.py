"""Cleanroom 2.4 um -> 9 um Synchrotron CT Physics Forward Degradation & Peel-Domain Augmentations.

Models the physical transfer function from 2.4 um (0.2-0.3m propagation, 77-78 keV) @ L2
to native 8.64-9.36 um (1.2m propagation, 113-116 keV) overview scans:
  1. 5-term isotropic 3D Gaussian-basis PSF + 1.2m Fresnel phase-contrast edge halo.
  2. Band-limited colored 3D CT shot/reconstruction noise.
  3. Peel-domain sub-voxel depth wobble (spatially smooth 2D depth offset field) so 2.5D readers
     and our Depth-Attention ConvNeXt-V2 stem lock accurately onto wrinkled recto interfaces.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

def blur3d_tensor(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Fast pure-PyTorch separable 3D Gaussian blur for `(D, H, W)` tensors (zero external deps)."""
    sig = float(sigma)
    if sig <= 1e-4:
        return vol
    r = max(1, int(math.ceil(3.0 * sig)))
    coords = torch.arange(-r, r + 1, device=vol.device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sig) ** 2)
    k1 = k1 / k1.sum()
    x = vol.float()[None, None]
    x = F.conv3d(F.pad(x, (0, 0, 0, 0, r, r), mode="replicate"), k1.view(1, 1, -1, 1, 1))
    x = F.conv3d(F.pad(x, (0, 0, r, r, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1, 1))
    x = F.conv3d(F.pad(x, (r, r, 0, 0, 0, 0), mode="replicate"), k1.view(1, 1, 1, 1, -1))
    return x[0, 0]


class Physics2umTo9umDegrader:
    """Apply fitted 5-term 3D PSF + Fresnel halo + colored CT noise to crisp 2.4um@L2 slabs."""

    SIGMAS: tuple[float, ...] = (0.55, 1.0, 1.7, 2.8, 4.8)

    def __init__(
        self,
        c0_116: float,
        cs_116: list[float],
        c0_113: float,
        cs_113: list[float],
    ) -> None:
        self.c0_116 = float(c0_116)
        self.cs_116 = [float(v) for v in cs_116]
        self.c0_113 = float(c0_113)
        self.cs_113 = [float(v) for v in cs_113]

    @classmethod
    def from_checkpoint(cls, path: Path) -> "Physics2umTo9umDegrader":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            c0_116=ck["params_116"]["c0"],
            cs_116=ck["params_116"]["cs"],
            c0_113=ck["params_113"]["c0"],
            cs_113=ck["params_113"]["cs"],
        )

    def save(self, path: Path, meta: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "sigmas": list(self.SIGMAS),
                "params_116": {"c0": self.c0_116, "cs": self.cs_116},
                "params_113": {"c0": self.c0_113, "cs": self.cs_113},
                "meta": meta or {},
            },
            path,
        )

    @torch.no_grad()
    def degrade(
        self,
        slab_dhw: torch.Tensor,
        *,
        noise_min: float = 0.14,
        noise_max: float = 0.46,
        strength_min: float = 0.75,
        strength_max: float = 1.15,
    ) -> torch.Tensor:
        """Transform a crisp `(D, H, W)` 2.4um@L2 slab into a realistic 113-116 keV ~9um slab."""
        s = slab_dhw.float()
        mu = s.mean()
        sd = s.std().clamp(min=1e-4)
        xz = (s - mu) / sd

        lam = random.random()
        c0 = (lam * self.c0_116 + (1.0 - lam) * self.c0_113) * random.uniform(0.85, 1.15)
        cs = [(lam * a + (1.0 - lam) * b) * random.uniform(0.85, 1.15) for a, b in zip(self.cs_116, self.cs_113)]

        y = c0 * xz
        for c, sig in zip(cs, self.SIGMAS):
            y = y + c * blur3d_tensor(xz, sig)

        strength = random.uniform(strength_min, strength_max)
        out = (1.0 - strength) * xz + strength * y
        nsig = random.uniform(0.45, 1.25)
        n = blur3d_tensor(torch.randn_like(xz), nsig)
        n = n / n.std().clamp(min=1e-5)
        out = out + random.uniform(noise_min, noise_max) * n
        return (out * sd + mu).clamp(0.0, 255.0)


def fit_3d_psf_fresnel(
    src_2um_l2: torch.Tensor,
    tgt_9um: torch.Tensor,
    *,
    sigmas: tuple[float, ...] = Physics2umTo9umDegrader.SIGMAS,
    n_steps: int = 350,
    lr: float = 0.03,
) -> tuple[float, list[float], float]:
    """Fit 6 linear 3D DoG-basis filter weights matching paired `2.4um@L2 -> native 9um` slabs."""
    device = src_2um_l2.device
    s = src_2um_l2.float()
    t = tgt_9um.float()
    sz = (s - s.mean()) / s.std().clamp(min=1e-4)
    tz = (t - t.mean()) / t.std().clamp(min=1e-4)

    # Precompute Gaussian-blurred basis tensors (6, D, H, W)
    basis = [sz] + [blur3d_tensor(sz, sig) for sig in sigmas]
    B = torch.stack(basis, dim=0)  # (6, D, H, W)
    # Trim 8-voxel border to avoid boundary padding artifacts
    Bi = B[:, 2:-2, 12:-12, 12:-12].reshape(len(basis), -1)
    ti = tz[2:-2, 12:-12, 12:-12].reshape(-1)

    # Ridge-regularized closed-form least squares + radial PSD fine-tuning
    gram = Bi @ Bi.T + 1e-2 * Bi.shape[1] * torch.eye(len(basis), device=device)
    rhs = Bi @ ti
    w_init = torch.linalg.solve(gram, rhs)

    w = nn.Parameter(w_init.clone())
    opt = torch.optim.Adam([w], lr=lr)

    # Radial 2D log-PSD target averaged over middle 9 slices
    t_mid = tz[4:-4, 16:-16, 16:-16]
    t_fft = torch.fft.rfft2(t_mid).abs().pow(2).mean(dim=0).clamp(min=1e-6).log()

    for _ in range(n_steps):
        opt.zero_grad()
        pred = (w[:, None, None, None] * B).sum(dim=0)
        l_pix = F.mse_loss(pred[2:-2, 12:-12, 12:-12], tz[2:-2, 12:-12, 12:-12])
        p_mid = pred[4:-4, 16:-16, 16:-16]
        p_fft = torch.fft.rfft2(p_mid).abs().pow(2).mean(dim=0).clamp(min=1e-6).log()
        l_psd = F.mse_loss(p_fft, t_fft)
        loss = l_pix + 0.08 * l_psd + 1e-3 * (w ** 2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = (w[:, None, None, None] * B).sum(dim=0)[2:-2, 12:-12, 12:-12]
        gt = tz[2:-2, 12:-12, 12:-12]
        corr = float(((pred - pred.mean()) * (gt - gt.mean())).mean() / (pred.std() * gt.std()).clamp(min=1e-6))
    vals = w.detach().cpu().tolist()
    return float(vals[0]), [float(v) for v in vals[1:]], corr


def apply_smooth_depth_wobble(
    slab_dhw: torch.Tensor,
    *,
    global_shift: float = 0.0,
    wobble_amp: float = 1.2,
    wobble_grid: int = 6,
) -> torch.Tensor:
    """Resample `(D, H, W)` along depth `d` by `global_shift + smooth_2d_field(H, W)`.

    Directly simulates realistic sub-voxel papyrus wrinkle offset so our Depth-Attention 3D Stem
    learns to stay locked on the recto surface even when sheets wobble by +-2.5 voxels!
    """
    D, H, W = slab_dhw.shape
    device = slab_dhw.device
    if abs(global_shift) < 1e-3 and wobble_amp <= 1e-3:
        return slab_dhw

    if wobble_amp > 1e-3:
        coarse = torch.randn((1, 1, wobble_grid, wobble_grid), device=device) * float(wobble_amp)
        field = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)[0, 0]
    else:
        field = torch.zeros((H, W), device=device)
    shift_hw = float(global_shift) + field  # (H, W) in voxel units

    # Build 3D grid_sample coords (1, D, H, W, 3) with (x, y, z=depth) in [-1, 1]
    d_base = torch.arange(D, device=device, dtype=torch.float32)[:, None, None]  # (D, 1, 1)
    d_new = (d_base + shift_hw[None, :, :]).clamp(0.0, float(D - 1))
    gz = 2.0 * (d_new / float(D - 1)) - 1.0
    gy = torch.linspace(-1.0, 1.0, H, device=device)[None, :, None].expand(D, H, W)
    gx = torch.linspace(-1.0, 1.0, W, device=device)[None, None, :].expand(D, H, W)
    grid = torch.stack([gx, gy, gz], dim=-1)[None]
    out = F.grid_sample(slab_dhw.float()[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0, 0]
