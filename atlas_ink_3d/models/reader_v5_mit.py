"""AtlasReaderV5-MIT: Cleanroom 100% MIT 21-Layer 3D Auto-Focus Volumetric Ink Reader.

Architecture adapted directly from Domenico Russo's MIT-licensed Reader V5
(`DomRusso2/reader-v5`, MIT License, Copyright (c) 2026 Domenico Russo), explicitly
permitted by the author to be retrained from scratch on 3D Ink Detection Prize compliant
datasets ("The network itself is free to use there: retrain it from scratch on labels
that are allowed. Code MIT.").

Weights (`atlas_reader_v5_mit_v2.pth`) were trained 100% from scratch strictly on
AtlasInk3D's audited compliant 21-layer training corpus (zero reserved top-1/3 GP data,
zero secondary scans, zero eval holdouts, zero CC-BY-NC checkpoints).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYERS = 21


def _norm(c: int, groups: int = 16) -> nn.GroupNorm:
    g = min(groups, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


class AutoFocus(nn.Module):
    """Smooth coarse-grid sub-voxel depth refocusing (`dz`) + recto polarity (`side`)."""

    def __init__(self, d_out: int = 16, max_shift: float = 5.5):
        super().__init__()
        self.d_out = d_out
        self.max_shift = max_shift
        self.reach = 6
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv3d(16, 32, 3, (1, 2, 2), 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv3d(32, 48, 3, (1, 2, 2), 1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv3d(48, 64, 3, (1, 2, 2), 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        c = 64
        self.pos_proj = nn.Conv3d(c + 2, c, 1, bias=False)
        self.block1 = nn.Sequential(
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 1, 1), bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 1, 1), bias=False),
            nn.GroupNorm(8, c),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 2, 2), dilation=(1, 2, 2), bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False),
            nn.GroupNorm(8, c),
        )
        self.act = nn.SiLU(inplace=True)
        self.depth_logits = nn.Conv3d(c, 1, 3, padding=1)
        self.log_prior_sigma = nn.Parameter(torch.tensor(1.5))
        self.dz_refine = nn.Sequential(
            nn.Conv2d(c + 1, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )
        self.pol_head = nn.Sequential(
            nn.Conv3d(c, 32, 3, 2, 1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool3d((5, 1, 1)),
            nn.Flatten(),
            nn.Linear(160, 1),
        )
        half = LAYERS // 2
        self.register_buffer("z_in", torch.linspace(-half, half, LAYERS), persistent=False)
        self.register_buffer("z_out", torch.linspace(-0.5 * (d_out - 1), 0.5 * (d_out - 1), d_out), persistent=False)

    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.stem(x)
        b, _, d, h, w = f.shape
        z = (self.z_in.to(f.dtype) / (LAYERS // 2)).view(1, 1, d, 1, 1)
        f = self.pos_proj(torch.cat([f, torch.cat([z, z * z], 1).expand(b, 2, d, h, w)], 1))
        f = self.act(f + self.block1(f))
        f = self.act(f + self.block2(f))
        mid, r = d // 2, self.reach
        near = f[:, :, mid - r : mid + r + 1]
        score = self.depth_logits(near).squeeze(1)
        zr = self.z_in[mid - r : mid + r + 1].to(score.dtype).view(1, -1, 1, 1)
        sigma = torch.exp(self.log_prior_sigma).clamp(1.5, 14.0).to(score.dtype)
        p = F.softmax(score - 0.5 * (zr / sigma) ** 2, dim=1)
        soft = (p * zr).sum(1, keepdim=True)
        low = soft + 2.5 * torch.tanh(self.dz_refine(torch.cat([(near * p.unsqueeze(1)).sum(2), soft], 1)))
        low = self.max_shift * torch.tanh(low / self.max_shift)
        dz = F.interpolate(low.float(), size=x.shape[-2:], mode="bicubic", align_corners=False)
        return dz.clamp(-self.max_shift, self.max_shift).to(x.dtype), self.pol_head(f).squeeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dz, side = self.offset_and_side(x)
        b, _, d, h, w = x.shape
        gx = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, self.d_out, h, w)
        gy = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, self.d_out, h, w)
        gz = ((self.z_out.view(1, -1, 1, 1) + dz.float()) / (0.5 * (d - 1))).clamp(-1, 1)
        y = F.grid_sample(
            x.float(),
            torch.stack([gx, gy, gz], -1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return y.to(x.dtype), dz, side


class _Res3D(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            _norm(c), nn.SiLU(inplace=True), nn.Conv3d(c, c, 3, padding=1, bias=False),
            _norm(c), nn.SiLU(inplace=True), nn.Conv3d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _Res2D(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            _norm(c), nn.SiLU(inplace=True), nn.Conv2d(c, c, 3, padding=1, bias=False),
            _norm(c), nn.SiLU(inplace=True), nn.Conv2d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _Wide2D(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = _norm(c)
        self.pw1 = nn.Conv2d(c, 3 * c, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(3 * c, c, 1)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class DepthPool(nn.Module):
    """4-head depth attention + max + surface-relief statistics."""

    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        mid = max(16, c // 2)
        t = 4 * heads
        self.attn_conv = nn.Sequential(
            nn.Conv3d(c + 2, mid, (3, 1, 1), padding=(1, 0, 0), bias=False),
            _norm(mid),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, heads, 1),
        )
        self.proj = nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), _norm(c), nn.SiLU(inplace=True))
        self.stats = nn.Sequential(
            nn.Conv2d(t, t, 3, padding=1, bias=False),
            _norm(t, 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(t, c, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        z = torch.linspace(-1, 1, d, device=x.device, dtype=torch.float32).view(1, 1, d, 1, 1)
        zc = z.to(x.dtype).expand(b, 1, d, h, w)
        a = torch.softmax(self.attn_conv(torch.cat([x, zc, zc * zc], 1)).float(), dim=2)
        picked = (x.view(b, self.heads, c // self.heads, d, h, w) * a.to(x.dtype).unsqueeze(2)).sum(3).reshape(b, c, h, w)
        out = self.proj(torch.cat([picked, x.max(2).values], 1))
        m = (a * z).sum(2)
        v = (a * (z - m.unsqueeze(2)) ** 2).sum(2)
        r = (m - F.avg_pool2d(m, 5, 1, 2)).abs()
        dx = F.pad(m[..., 1:] - m[..., :-1], (0, 1, 0, 0))
        dy = F.pad(m[:, :, 1:] - m[:, :, :-1], (0, 0, 0, 1))
        return out + self.stats(torch.cat([m, v, r, torch.sqrt(dx * dx + dy * dy + 1e-6)], 1).to(x.dtype))


class _Up2D(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, blocks: int = 2, wide: bool = False):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(c_in + c_skip, c_out, 1, bias=False), _norm(c_out), nn.SiLU(inplace=True))
        self.blocks = nn.Sequential(*[(_Wide2D if wide else _Res2D)(c_out) for _ in range(blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.blocks(self.fuse(torch.cat([x, skip], 1)))


class VolumetricReader(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (16, 48, 96, 256, 384, 512)):
        super().__init__()
        c1, c2, c3, c4, c5, c6 = widths
        self.stem3d = nn.Sequential(nn.Conv3d(1, c1, 3, padding=1, bias=False), _norm(c1), nn.SiLU(inplace=True))
        self.down2 = nn.Conv3d(c1, c2, 3, 2, 1, bias=False)
        self.enc2 = nn.Sequential(*[_Res3D(c2) for _ in range(3)])
        self.down3 = nn.Sequential(_norm(c2), nn.SiLU(inplace=True), nn.Conv3d(c2, c3, 3, 2, 1, bias=False))
        self.enc3 = nn.Sequential(*[_Res3D(c3) for _ in range(4)])
        self.down4 = nn.Sequential(_norm(c3), nn.SiLU(inplace=True), nn.Conv3d(c3, c4, 3, 2, 1, bias=False))
        self.enc4 = nn.Sequential(*[_Res3D(c4) for _ in range(4)])
        self.down5 = nn.Sequential(_norm(c4), nn.SiLU(inplace=True), nn.Conv3d(c4, c5, (2, 3, 3), 2, (0, 1, 1), bias=False))
        self.zpool1, self.zpool2, self.zpool3, self.zpool4 = (DepthPool(c) for c in (c1, c2, c3, c4))
        self.enc5_2d = nn.Sequential(_Wide2D(c5), _Wide2D(c5))
        self.down6 = nn.Sequential(nn.Conv2d(c5, c6, 3, 2, 1, bias=False), _norm(c6), nn.SiLU(inplace=True))
        self.dec5 = _Up2D(c6, c5, c5, wide=True)
        self.dec4 = _Up2D(c5, c4, c4)
        self.dec3 = _Up2D(c4, c3, c3)
        self.dec2 = _Up2D(c3, c2, c2)
        out = max(24, c1)
        self.dec1 = _Up2D(c2, c1, out, blocks=1)
        self.head = nn.Sequential(_norm(out), nn.SiLU(inplace=True), nn.Conv2d(out, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.stem3d(x)
        f2 = self.enc2(self.down2(f1))
        f3 = self.enc3(self.down3(f2))
        f4 = self.enc4(self.down4(f3))
        s5 = self.enc5_2d(self.down5(f4).squeeze(2))
        y = self.dec5(self.down6(s5), s5)
        y = self.dec4(y, self.zpool4(f4))
        y = self.dec3(y, self.zpool3(f3))
        y = self.dec2(y, self.zpool2(f2))
        return self.head(self.dec1(y, self.zpool1(f1)))


class AtlasReaderV5MIT(nn.Module):
    """Cleanroom MIT 21-layer 3D Auto-Focus Volumetric Reader for AtlasInk3D v2."""

    def __init__(self, widths: tuple[int, ...] = (16, 48, 96, 256, 384, 512), w_plain: float = 0.45):
        super().__init__()
        self.widths = widths
        self.w_plain = w_plain
        self.focus = AutoFocus(d_out=16, max_shift=5.5)
        self.volumetric = VolumetricReader(widths=widths)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        if x.shape[2] != LAYERS:
            raise ValueError(f"Expected {LAYERS} depth layers, got {x.shape[2]}")
        focused, dz, pol = self.focus(x)
        logit_focused = self.volumetric(focused)
        logit_plain = self.volumetric(x[:, :, 2:18])
        logit_mix = self.w_plain * logit_plain + (1.0 - self.w_plain) * logit_focused
        if return_dict:
            return {
                "logit": logit_mix,
                "logit_focused": logit_focused,
                "logit_plain": logit_plain,
                "dz": dz,
                "pol": pol,
            }
        return logit_mix, dz, pol


def load_atlas_reader_v5_mit(path: str | Path, device: torch.device | str = "cuda") -> tuple[AtlasReaderV5MIT, dict[str, Any]]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    widths = tuple(ck.get("widths", (16, 48, 96, 256, 384, 512)))
    w_plain = float(ck.get("w_plain", 0.45))
    m = AtlasReaderV5MIT(widths=widths, w_plain=w_plain)
    sd = ck["ema_state_dict"] if ck.get("ema_state_dict") is not None else ck["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.to(device).eval()
    return m, ck
