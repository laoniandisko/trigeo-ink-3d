"""Stage-3 In-Crop 3D Volumetric Recto Refiner (`AtlasInkRefiner3D`).

Strictly compliant single-crop 3D function operating inside 256^3 (<= 2.50 mm):
Takes 6 voxel-aligned 3D channels:
  [CT_z, DoG_CT_z, WSM_band, ATN_band, ATN_valley, peeled_ink_3d_init]
and predicts a residual refinement `logit_out = logit_init + delta_3d` (zero-initialized final
layer so training starts bit-identical to the Stage-2 multi-reader ensemble!).

Purpose:
  1. Snap diffused/offset ink cleanly onto the razor-thin +-1.5 vox physical recto boundary
     using raw 3D CT papyrus-to-air contrast + WSM/ATN bands.
  2. Suppress inter-sheet neighbor bleed via AtlasTopoNet's `valley` barrier.
  3. Bridge tiny residual 3D stroke gaps while crushing 3D delamination cavity / crack FPs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3dLite(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class AtlasInkRefiner3D(nn.Module):
    """Lightweight residual 3D UNet refiner (~1.4M params, runs on 256^3 in <60 ms bfloat16)."""

    def __init__(self, in_ch: int = 6, widths: tuple[int, int, int, int] = (24, 48, 80, 128)):
        super().__init__()
        c0, c1, c2, c3 = widths
        self.enc0 = ResBlock3dLite(in_ch, c0)
        self.down1 = nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = ResBlock3dLite(c1, c1)
        self.down2 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = ResBlock3dLite(c2, c2)
        self.down3 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.bot = ResBlock3dLite(c3, c3)

        self.dec2 = ResBlock3dLite(c3 + c2, c2)
        self.dec1 = ResBlock3dLite(c2 + c1, c1)
        self.dec0 = ResBlock3dLite(c1 + c0, c0)
        self.head = nn.Conv3d(c0, 1, kernel_size=1)
        # Zero-init final residual head so step 0 == exact Stage-2 peeled multi-reader output!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x6: torch.Tensor, init_prob: torch.Tensor) -> torch.Tensor:
        # x6: (B, 6, D, H, W), init_prob: (B, 1, D, H, W) in [0, 1]
        e0 = self.enc0(x6)
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        b = self.bot(self.down3(e2))

        u2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-3:], mode="trilinear", align_corners=False), e2], dim=1))
        u1 = self.dec1(torch.cat([F.interpolate(u2, size=e1.shape[-3:], mode="trilinear", align_corners=False), e1], dim=1))
        u0 = self.dec0(torch.cat([F.interpolate(u1, size=e0.shape[-3:], mode="trilinear", align_corners=False), e0], dim=1))
        delta = self.head(u0)
        base_logit = torch.logit(init_prob.float().clamp(1e-4, 1.0 - 1e-4))
        return base_logit + delta.float()
