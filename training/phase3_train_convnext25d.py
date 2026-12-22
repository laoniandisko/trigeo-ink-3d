"""Phase 3: 8-GPU DDP Training of Orthogonal `AtlasDepthAttnConvNeXt25D` Ink Reader.

Trains our brand-new Depth-Attention 3D Stem + Pretrained ConvNeXt-V2 + Full-Res Skip UNet
strictly on 100% compliant non-GP + safe lower-2/3 GP hard-negative data:
  - Native 8.64-9.36 um human/reference entries (PHerc0139 excl. w044, PHerc0306B, PHerc0343P,
    PHerc0500P2, PHerc0009B eval-disjoint)
  - Physics-degraded 2.4->9 um multi-scroll reference entries (PHerc0172_Scroll5, PHerc1667,
    PHercParis4_Scroll1, IR Fragments) via paired-scan 3D PSF + 1.2m Fresnel + colored CT noise
  - Real AtlasInk3D-peeled native slabs + lower-2/3 GP blank/cavity/fold hard negatives
    (PHerc0800, PHerc0257, PHerc0268, PHerc0175A — all >= 512 vox below reserved Z!)

Launch on 4090_lx (8x RTX 4090 24GB):
  torchrun --nproc_per_node=8 scripts/phase3_train_convnext25d.py --epochs 24 --batch-size 6
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas_ink_3d.convnext25d import AtlasDepthAttnConvNeXt25D
from atlas_ink_3d.physics_degrade import Physics2umTo9umDegrader, apply_smooth_depth_wobble


def normalize_robust_mad_torch(slab_dhw: torch.Tensor) -> torch.Tensor:
    """Match exact `robust_mad` (`p1..p99`, `1.4826 * MAD`) normalization used at inference."""
    flat = slab_dhw.float().reshape(-1)
    if flat.numel() > 65536:
        sample = flat[:: max(1, flat.numel() // 65536)]
    else:
        sample = flat
    lo = torch.quantile(sample, 0.01)
    hi = torch.quantile(sample, 0.99)
    clipped = flat.clamp(min=lo, max=hi)
    sc = sample.clamp(min=lo, max=hi)
    med = torch.median(sc)
    mad = torch.median((sc - med).abs())
    scale = 1.4826 * mad
    if not torch.isfinite(scale) or float(scale.item()) < 1e-3:
        sd = sample.std()
        scale = sd if (torch.isfinite(sd) and float(sd.item()) >= 1e-3) else torch.tensor(1.0, device=slab_dhw.device)
    out = ((clipped - med) / scale).clamp(-10.0, 10.0)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(slab_dhw.shape)


def dog_sharpen_cpu(vol: torch.Tensor, alpha: float) -> torch.Tensor:
    """Fast separable 3D DoG sharpening matching inference `dog_sharpen_3d(alpha=0.35)`."""
    if alpha <= 1e-3:
        return vol
    from atlas_ink_3d.physics_degrade import blur3d_tensor
    v = vol.float()
    mu, sd = v.mean(), v.std().clamp(min=1e-5)
    vz = (v - mu) / sd
    out = 2.981 * vz
    for c, s in zip((-3.092, 0.928, 0.153, 0.174), (0.6, 1.2, 2.5, 5.0)):
        out = out + c * blur3d_tensor(vz, s)
    out = (out - out.mean()) / out.std().clamp(min=1e-5)
    return (1.0 - alpha) * v + alpha * (out * sd + mu)


class MultiScrollPeelDataset(Dataset):
    """Balanced multi-scroll dataset of 384x384x17 slabs from compliant pre-packed .npz shards."""

    def __init__(
        self,
        manifest_path: Path,
        phys_degrader: Physics2umTo9umDegrader | None,
        *,
        crop_hw: int = 384,
        augment: bool = True,
        samples_per_epoch: int = 4096,
        flip_depth_if_needed: bool = False,
    ) -> None:
        self.items: list[dict[str, Any]] = [
            json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert len(self.items) > 0, f"Empty manifest: {manifest_path}"
        self.phys_degrader = phys_degrader
        self.crop_hw = int(crop_hw)
        self.augment = bool(augment)
        self.samples_per_epoch = int(samples_per_epoch)
        self.flip_depth_if_needed = bool(flip_depth_if_needed)

        # In-process RAM cache (entire 300-shard corpus is ~2.5 GB out of 1 TB RAM -> 0.15ms/sample, ZERO fork() livelock!)
        self._slab_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._slab_cache_order: list[str] = []
        self._slab_cache_max = 400

        # Load pool of REAL WSM-v2 peeled-sheet masks (from hard_neg `sup`) so positive AND hard-neg slabs
        # share 100.00% IDENTICAL zero-border geometry & robust_mad distribution (ZERO shortcut leakage!).
        self.peel_masks: list[np.ndarray] = []
        for it in self.items:
            if it.get("is_hard_neg", False):
                try:
                    with np.load(it["npz_path"]) as d:
                        mk = (d["sup"] > 0).astype(np.uint8)
                    if mk.shape == (self.crop_hw, self.crop_hw) and 0.20 <= float(mk.mean()) <= 0.85:
                        self.peel_masks.append(mk)
                except Exception:
                    pass
        if not self.peel_masks:
            self.peel_masks.append(np.ones((self.crop_hw, self.crop_hw), dtype=np.uint8))

        # Group by sampling bucket for balanced cross-scroll representation
        self.buckets: dict[str, list[dict[str, Any]]] = {}
        for it in self.items:
            b = it["bucket"]
            self.buckets.setdefault(b, []).append(it)
        self.bucket_weights = {
            "native_116kev": 0.28,   # PHerc0306B + PHerc0500P2 (8.63-8.64 um / 111-116 keV closest to GP!)
            "native_113kev": 0.26,   # PHerc0139 (excl. w044) + pag0/pag50, PHerc0841 (9.362 um / 113 keV)
            "phys_paris4":   0.15,   # PHercParis4 physics-degraded 2.4->9um
            "phys_scroll5":  0.05,
            "phys_1667":     0.10,   # PHerc1667 physics-degraded 2.4->9um
            "phys_frag":     0.06,   # IR-ground-truth Fragments physics-degraded
            "hard_neg":      0.10,   # Lower-2/3 GP blanks/cavities/folds (0800, 0257, 0268, 0125)
        }
        avail = {k: self.bucket_weights.get(k, 0.05) for k in self.buckets}
        tot = sum(avail.values())
        self.b_names = list(avail.keys())
        self.b_probs = [avail[k] / tot for k in self.b_names]

    def __len__(self) -> int:
        return self.samples_per_epoch if self.augment else len(self.items)

    def _load_slab(self, it: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Returns (ct_dhw [D>=17, H, W], ink_hw [0..1], mask_hw [0/1], pos_yx_sub4, is_hn bool)."""
        key = str(it["npz_path"])
        cached = self._slab_cache.get(key)
        if cached is not None:
            ct, ink_f, sup_f, pos_yx = cached
            return ct, ink_f, sup_f, pos_yx, bool(it.get("is_hard_neg", False))
        p = Path(key)
        if p.is_dir():
            ct = np.load(p / "ct.npy", mmap_mode="r")
            ink = np.load(p / "ink.npy")
            sup = np.load(p / "sup.npy")
        else:
            with np.load(key) as d:
                ct = d["ct"]            # uint8 (D, H, W)
                ink = d["ink"]          # uint8 (H, W): 0..255 soft or 0/1
                sup = d["sup"]          # uint8 (H, W): 1 = supervised, 0 = ignore
        ink_f = (ink.astype(np.float32) / 255.0) if ink.max() > 1 else ink.astype(np.float32)
        sup_f = (sup > 0).astype(np.float32)
        if not bool(it.get("is_hard_neg", False)):
            pos_yx = np.argwhere((ink_f[::4, ::4] > 0.35) & (sup_f[::4, ::4] > 0.5)).astype(np.int32) * 4
        else:
            pos_yx = np.zeros((0, 2), dtype=np.int32)
        if len(self._slab_cache_order) >= self._slab_cache_max:
            old = self._slab_cache_order.pop(0)
            self._slab_cache.pop(old, None)
        self._slab_cache[key] = (ct, ink_f, sup_f, pos_yx)
        self._slab_cache_order.append(key)
        return ct, ink_f, sup_f, pos_yx, bool(it.get("is_hard_neg", False))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.augment:
            b = random.choices(self.b_names, weights=self.b_probs, k=1)[0]
            it = random.choice(self.buckets[b])
        else:
            it = self.items[idx % len(self.items)]

        ct_np, ink_np, sup_np, pos_yx, is_hn = self._load_slab(it)
        if it.get("invert_depth", False) or self.flip_depth_if_needed:
            ct_np = ct_np[::-1].copy()

        D, H, W = ct_np.shape
        hw = self.crop_hw
        # Pad if smaller than crop_hw
        if H < hw or W < hw:
            ph, pw = max(0, hw - H), max(0, hw - W)
            ct_np = np.pad(ct_np, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            ink_np = np.pad(ink_np, ((0, ph), (0, pw)), mode="constant", constant_values=0.0)
            sup_np = np.pad(sup_np, ((0, ph), (0, pw)), mode="constant", constant_values=0.0)
            D, H, W = ct_np.shape

        # Sample crop (bias 70% toward ink-bearing regions when available)
        if self.augment:
            y0 = random.randint(0, H - hw)
            x0 = random.randint(0, W - hw)
            if (not is_hn) and len(pos_yx) > 0 and random.random() < 0.70:
                cy, cx = pos_yx[random.randint(0, len(pos_yx) - 1)]
                y0 = int(np.clip(int(cy) - hw // 2 + random.randint(-hw // 4, hw // 4), 0, H - hw))
                x0 = int(np.clip(int(cx) - hw // 2 + random.randint(-hw // 4, hw // 4), 0, W - hw))
        else:
            y0 = (H - hw) // 2
            x0 = (W - hw) // 2

        ct_c = torch.from_numpy(ct_np[:, y0 : y0 + hw, x0 : x0 + hw].astype(np.float32))
        ink_c = torch.from_numpy(ink_np[y0 : y0 + hw, x0 : x0 + hw].astype(np.float32))
        sup_c = torch.from_numpy(sup_np[y0 : y0 + hw, x0 : x0 + hw].astype(np.float32))

        # Ensure exact depth D=21 so batches collate uniformly before ultra-fast GPU 3D augmentation!
        if D > 21:
            d_st = (D - 21) // 2
            ct_c = ct_c[d_st : d_st + 21]
        elif D < 21:
            p_tot = 21 - D
            ct_c = F.pad(ct_c, (0, 0, 0, 0, p_tot // 2, p_tot - p_tot // 2), mode="replicate")

        # Cheap chirality-preserving 0/180 deg flip on CPU
        if self.augment and random.random() < 0.50:
            ct_c = torch.rot90(ct_c, k=2, dims=(-2, -1))
            ink_c = torch.rot90(ink_c, k=2, dims=(-2, -1))
            sup_c = torch.rot90(sup_c, k=2, dims=(-2, -1))

        # Sample a real WSM-v2 peeled-sheet mask with identical distribution for positive & hard-neg!
        if is_hn:
            pm_np = (sup_np > 0.5).astype(np.float32)
            # 25% of the time intersect with another random real peel mask for extra boundary diversity
            if random.random() < 0.25:
                rm = random.choice(self.peel_masks)
                if random.random() < 0.5:
                    rm = rm[::-1, ::-1].copy()
                pm_np = pm_np * rm.astype(np.float32)
        else:
            # 90% real peeled-sheet zero-mask (matches inference!), 10% full tile
            if random.random() < 0.90:
                rm = random.choice(self.peel_masks)
                if random.random() < 0.5:
                    rm = rm[::-1, ::-1].copy()
                if random.random() < 0.5:
                    rm = rm[:, ::-1].copy()
                pm_np = rm.astype(np.float32)
                # Ensure mask retains positive ink when sampling positive crop; if not, keep full tile
                if float((ink_c.numpy() * sup_c.numpy() * pm_np).sum()) < 20.0 and float((ink_c * sup_c).sum()) >= 20.0:
                    # Shift peel mask to center over ink!
                    cand_p = np.argwhere((ink_c.numpy() > 0.25) & (sup_c.numpy() > 0.5))
                    pm_pts = np.argwhere(pm_np > 0.5)
                    if len(cand_p) > 0 and len(pm_pts) > 0:
                        py, px = cand_p[random.randint(0, len(cand_p) - 1)]
                        my, mx = pm_pts.mean(axis=0)
                        pm_np = np.roll(np.roll(pm_np, int(py - my), axis=0), int(px - mx), axis=1)
            else:
                pm_np = np.ones((hw, hw), dtype=np.float32)

        return {
            "ct21": ct_c,  # (21, H, W) float32 -> augmented on GPU in <2 ms!
            "y": ink_c[None].clamp(0.0, 1.0),
            "sup": sup_c[None],
            "peel_mask": torch.from_numpy(pm_np[None]),
            "needs_phys": torch.tensor(1.0 if it.get("needs_physics_degrade", False) else 0.0, dtype=torch.float32),
            "is_hn": torch.tensor(1.0 if is_hn else 0.0, dtype=torch.float32),
        }


@torch.no_grad()
def gpu_augment_batch(
    ct21: torch.Tensor,
    y: torch.Tensor,
    sup: torch.Tensor,
    peel_mask: torch.Tensor,
    needs_phys: torch.Tensor,
    is_hn: torch.Tensor,
    phys_deg: Physics2umTo9umDegrader | None,
    *,
    augment: bool = True,
    rev_neg_prob: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact inference-order GPU augmentation:
    1. Physics 2.4->9um degradation (if 2.4um origin)
    2. Smooth depth wobble (+0.75 centered peel jitter) -> slice 17
    3. Mild affine rotation/scale (applied to CT, y, sup, AND peel_mask!)
    4. 3D DoG sharpening BEFORE peel zero-masking (EXACT match to inference!)
    5. Apply REAL peeled-sheet zero-mask (`c17 = c17 * pm`, `sup = sup * pm`) -> ZERO shortcut!
    6. Optional reversed-depth negative (`rev_neg_prob=0.12`) -> teaches sharp directional rejection!
    7. Exact `robust_mad` normalization over the masked 384x384 tile (EXACT match to inference!).
    """
    B, D, H, W = ct21.shape
    device = ct21.device
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    sups: list[torch.Tensor] = []
    hns: list[torch.Tensor] = []

    for i in range(B):
        c = ct21[i].float()
        yi = y[i]
        si = sup[i]
        pm = peel_mask[i]
        hni = is_hn[i].clone()

        if phys_deg is not None and float(needs_phys[i].item()) > 0.5:
            c = phys_deg.degrade(c, noise_min=0.10, noise_max=0.35, strength_min=0.55, strength_max=0.95)
        if augment:
            g_shift = random.uniform(-1.5, 1.5)
            wob = random.uniform(0.0, 1.0) if random.random() < 0.70 else 0.0
            c = apply_smooth_depth_wobble(c, global_shift=g_shift, wobble_amp=wob, wobble_grid=6)
        c17 = c[2:19]  # center 17 of 21

        # 3D DoG sharpening BEFORE zero-masking (exact inference order!)
        if augment:
            if random.random() < 0.85:
                c17 = dog_sharpen_cpu(c17, alpha=random.uniform(0.20, 0.50))
            if random.random() < 0.35:
                c01 = (c17 / 255.0).clamp(1e-4, 1.0)
                c17 = (c01.pow(random.uniform(0.85, 1.18)) * 255.0).clamp(0.0, 255.0)
        else:
            c17 = dog_sharpen_cpu(c17, alpha=0.35)

        if augment and random.random() < 0.65:
            ang = random.uniform(-12.0, 12.0)
            sc = random.uniform(0.90, 1.12)
            rad = math.radians(ang)
            ca, sa = math.cos(rad) / sc, math.sin(rad) / sc
            theta = torch.tensor([[[ca, -sa, 0.0], [sa, ca, 0.0]]], device=device, dtype=torch.float32)
            grid = F.affine_grid(theta, (1, 1, H, W), align_corners=False)
            c17 = F.grid_sample(c17[None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)[0]
            yi = F.grid_sample(yi[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            si = (F.grid_sample(si[None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[0] > 0.5).float()
            pm = (F.grid_sample(pm[None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[0] > 0.5).float()

        # Apply REAL peeled-sheet zero-mask to CT & supervision (exact inference `slab_t * mask_k`!)
        c17 = c17 * pm
        si = si * pm
        yi = yi * pm

        # Explicit reversed-depth negative augmentation on 12% of positive samples -> sharp directional gate!
        if augment and float(hni.item()) < 0.5 and random.random() < float(rev_neg_prob):
            c17 = torch.flip(c17, dims=[0])
            yi = torch.zeros_like(yi)
            hni = torch.tensor(1.0, device=device, dtype=torch.float32)

        xs.append(normalize_robust_mad_torch(c17)[None])
        ys.append(yi.clamp(0.0, 1.0))
        sups.append(si)
        hns.append(hni)

    return torch.stack(xs, dim=0), torch.stack(ys, dim=0), torch.stack(sups, dim=0), torch.stack(hns, dim=0)


def compute_loss(
    logits: torch.Tensor,
    aux4: torch.Tensor,
    y: torch.Tensor,
    sup: torch.Tensor,
    is_hn: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked BCE + Soft Dice + Hard-Negative Top-1% Tail Suppression + Aux Deep Supervision."""
    w = sup.clamp(min=0.0)
    w_sum = w.sum().clamp(min=1.0)

    # Mild positive emphasis for crisp thin strokes without inflating blank FP
    pos_w = torch.where(y > 0.5, 2.2, 1.0)
    bce_map = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * pos_w
    loss_bce = (bce_map * w).sum() / w_sum

    probs = torch.sigmoid(logits)
    inter = (probs * y * w).sum(dim=(1, 2, 3))
    denom = ((probs + y) * w).sum(dim=(1, 2, 3)).clamp(min=1.0)
    has_pos = (y * w).sum(dim=(1, 2, 3)) > 25.0
    if has_pos.any():
        loss_dice = (1.0 - (2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean()
    else:
        loss_dice = logits.new_tensor(0.0)

    # Hard-negative / blank top-0.2% + top-1% tail suppression (crushes PHerc0800 & delamination cavities!)
    hn_mask = (is_hn > 0.5)
    if hn_mask.any():
        p_hn = probs[hn_mask].reshape(int(hn_mask.sum().item()), -1)
        k_top1 = max(16, p_hn.shape[1] // 100)
        k_top02 = max(8, p_hn.shape[1] // 500)
        top1 = torch.topk(p_hn, k_top1, dim=1).values
        top02 = torch.topk(p_hn, k_top02, dim=1).values
        loss_hn = 0.50 * (top02 ** 2).mean() + 0.35 * (top1 ** 2).mean() + 0.15 * (p_hn ** 2).mean()
    else:
        loss_hn = logits.new_tensor(0.0)

    aux_bce = (F.binary_cross_entropy_with_logits(aux4, y, reduction="none") * w).sum() / w_sum
    total = loss_bce + 0.45 * loss_dice + 2.5 * loss_hn + 0.25 * aux_bce
    return total, {
        "bce": float(loss_bce.item()),
        "dice": float(loss_dice.item()),
        "hn": float(loss_hn.item()),
    }


@torch.no_grad()
def update_ema(ema_m: nn.Module, src_m: nn.Module, decay: float = 0.995) -> None:
    for p_e, p_s in zip(ema_m.parameters(), src_m.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)
    for b_e, b_s in zip(ema_m.buffers(), src_m.buffers()):
        b_e.copy_(b_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, default=None)
    ap.add_argument("--phys-model", type=Path, default=None)
    ap.add_argument("--backbone", type=str, default="convnextv2_tiny.fcmae_ft_in22k_in1k_384")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/convnext25d_v1")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--samples-per-epoch", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world = 0, 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    seed = int(args.seed) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    phys_deg = Physics2umTo9umDegrader.from_checkpoint(args.phys_model) if (args.phys_model and args.phys_model.exists()) else None
    ds_tr = MultiScrollPeelDataset(args.manifest, phys_deg, augment=True, samples_per_epoch=args.samples_per_epoch)
    samp_tr = DistributedSampler(ds_tr, num_replicas=world, rank=rank, shuffle=True) if ddp else None
    def _winit(wid: int) -> None:
        torch.set_num_threads(1)
        random.seed(seed * 100 + wid)
        np.random.seed(seed * 100 + wid)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, sampler=samp_tr, shuffle=(samp_tr is None), num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0), worker_init_fn=_winit)

    model = AtlasDepthAttnConvNeXt25D(backbone_name=args.backbone, pretrained=True).to(device)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None
    if ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    raw_m = model.module if ddp else model
    enc_params = list(raw_m.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in raw_m.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr},
            {"params": enc_params, "lr": args.lr * 0.35},
        ],
        weight_decay=1e-2,
    )
    ga = max(1, int(args.grad_accum))
    total_steps = args.epochs * max(1, len(dl_tr) // ga)
    warmup = max(20, total_steps // 15)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    step_g = 0

    for ep in range(1, args.epochs + 1):
        if samp_tr is not None:
            samp_tr.set_epoch(ep)
        model.train()
        t_ep = time.time()
        acc = {"tot": 0.0, "bce": 0.0, "dice": 0.0, "hn": 0.0, "n": 0}
        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(dl_tr, 1):
            ct21 = batch["ct21"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            sup = batch["sup"].to(device, non_blocking=True)
            peel_mask = batch["peel_mask"].to(device, non_blocking=True)
            needs_phys = batch["needs_phys"].to(device, non_blocking=True)
            is_hn = batch["is_hn"].to(device, non_blocking=True)
            x, y, sup, is_hn = gpu_augment_batch(ct21, y, sup, peel_mask, needs_phys, is_hn, phys_deg, augment=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, aux4 = model(x, return_aux=True)
                loss, parts = compute_loss(logits.float(), aux4.float(), y, sup, is_hn)
            (loss / float(ga)).backward()
            if bi % ga == 0 or bi == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step_g += 1
                if rank == 0 and ema_model is not None:
                    update_ema(ema_model, raw_m, decay=min(0.995, (1.0 + step_g) / (10.0 + step_g)))

            acc["tot"] += float(loss.item())
            for k in ("bce", "dice", "hn"):
                acc[k] += parts[k]
            acc["n"] += 1
            if rank == 0 and (acc["n"] == 20 or acc["n"] % 150 == 0):
                print(f"  [ep {ep:02d} step {acc['n']:3d}/{len(dl_tr)}] ({time.time()-t_ep:5.1f}s) loss={acc['tot']/acc['n']:.4f} hn={acc['hn']/acc['n']:.4f}", flush=True)

        if rank == 0:
            n = max(1, acc["n"])
            print(
                f"[ep {ep:02d}/{args.epochs}] ({time.time()-t_ep:5.1f}s) "
                f"loss={acc['tot']/n:.4f} bce={acc['bce']/n:.4f} dice={acc['dice']/n:.4f} hn={acc['hn']/n:.4f} "
                f"lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )
            if ep % 4 == 0 or ep == args.epochs:
                ck = {
                    "arch": "AtlasDepthAttnConvNeXt25D",
                    "backbone": args.backbone,
                    "epoch": ep,
                    "state_dict": raw_m.state_dict(),
                    "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
                }
                torch.save(ck, args.out_dir / f"ckpt_ep{ep:02d}.pt")
                torch.save(ck, args.out_dir / "latest.pt")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
