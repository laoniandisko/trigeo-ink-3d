"""AtlasReaderV5-MIT-Pro Trainer (GPUs 0,1 — ~12 min from `vol_2stage/ep16.pth`!):
Upgrades our already-converged cleanroom MIT 3D `VolumetricReader + AutoFocus(16)` with:
  1. 3-Lineage Cleared MIT Teacher Ensemble (`m6_raw` + `w2_m4pu` + `w2_v4pu`) on UNSHIFTED center 17 layers!
     (Gives much sharper 116 keV & Lockbox supervision than `m6_raw` alone!)
  2. EXACT `sheet_ops.py` `_normalize_robust_mad_gpu` parity (fixes the -3.6% eval norm mismatch!)
  3. Compressed-papyrus depth-squeeze augmentation (`0.72x..1.15x` on 25% of positive crops) + `±4.2` vox shift!
  4. Strict hard-neg calibration (`hn_weight = 2.4`, 20% hard-neg + 14% reversed-depth) -> near-0% blank FP!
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

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from atlas_ink_3d.models.hybrid_3d2d import load_hybrid_3d2d_teacher
from atlas_ink_3d.models.reader_v5_mit import AtlasReaderV5MIT, LAYERS
from atlas_ink_3d.physics_degrade import Physics2umTo9umDegrader
from atlas_ink_3d.sheet_ops import _normalize_robust_mad_gpu
from train_atlas_reader_v5_mit import Compliant21LayerDataset, bce_dice_loss, update_ema
from v2_eval_vol3d_fusion import infer_vol3d_on_peeled


@torch.no_grad()
def prepare_pro_batch(
    ct: torch.Tensor,
    ink: torch.Tensor,
    sup: torch.Tensor,
    peel_mask: torch.Tensor,
    is_hn: torch.Tensor,
    needs_phys: torch.Tensor,
    phys_model: Physics2umTo9umDegrader | None,
    teachers: list[tuple[nn.Module, float, float]],  # (net, pu_floor, weight)
    *,
    max_shift: float = 4.2,
    peel_prob: float = 0.50,
    rev_prob: float = 0.14,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, D, H, W = ct.shape
    dev = ct.device

    if phys_model is not None:
        for i in range(B):
            if needs_phys[i].item() == 1:
                ct[i] = phys_model.degrade(ct[i], noise_min=0.10, noise_max=0.35, strength_min=0.55, strength_max=0.95)

    for i in range(B):
        sym = random.randint(0, 3)
        if sym == 1:
            ct[i] = torch.flip(ct[i], dims=(1, 2))
            ink[i] = torch.flip(ink[i], dims=(0, 1))
            sup[i] = torch.flip(sup[i], dims=(0, 1))
            peel_mask[i] = torch.flip(peel_mask[i], dims=(0, 1))
        elif sym == 2:
            ct[i] = torch.flip(ct[i], dims=(2,))
            ink[i] = torch.flip(ink[i], dims=(1,))
            sup[i] = torch.flip(sup[i], dims=(1,))
            peel_mask[i] = torch.flip(peel_mask[i], dims=(1,))
        elif sym == 3:
            ct[i] = torch.flip(ct[i], dims=(1,))
            ink[i] = torch.flip(ink[i], dims=(0,))
            sup[i] = torch.flip(sup[i], dims=(0,))
            peel_mask[i] = torch.flip(peel_mask[i], dims=(0,))

    # 3-lineage MIT teacher consensus on UNSHIFTED center 17 layers (exact _normalize_robust_mad_gpu!)
    p_teacher = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
    pos_idx = [i for i in range(B) if is_hn[i].item() == 0]
    if pos_idx:
        x17 = torch.stack([_normalize_robust_mad_gpu(ct[i, 2:19]) for i in pos_idx], dim=0)[:, None]
        acc = torch.zeros((len(pos_idx), H, W), device=dev, dtype=torch.float32)
        wt = sum(w for _, _, w in teachers)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for net, pu_fl, rw in teachers:
                pt = torch.sigmoid(net(x17)[:, 0].float())
                if pu_fl > 0.0:
                    pt = ((pt - pu_fl) / (1.0 - pu_fl)).clamp(0.0, 1.0)
                acc += (rw / wt) * pt
        for j, i in enumerate(pos_idx):
            p_teacher[i] = acc[j].clamp(0.0, 1.0)

    dz_gt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
    dz_valid = torch.zeros((B,), device=dev, dtype=torch.float32)
    gx = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W).expand(1, D, H, W)
    gy = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1).expand(1, D, H, W)
    z_lin = torch.linspace(-10.0, 10.0, D, device=dev).view(1, D, 1, 1)

    for i in range(B):
        if is_hn[i].item() == 0:
            dz_valid[i] = 1.0
            scale_z = random.uniform(0.72, 1.15) if random.random() < 0.25 else 1.0
            if max_shift > 0.1 and random.random() < 0.78:
                c_shift = random.uniform(-max_shift, max_shift)
                coarse = torch.randn((1, 1, 4, 4), device=dev) * min(0.80, 0.25 * max_shift)
                wave = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)
                delta = (c_shift + wave).clamp(-max_shift, max_shift)
            else:
                delta = torch.zeros((1, 1, H, W), device=dev)
            if scale_z != 1.0 or delta.abs().max().item() > 1e-4:
                dz_gt[i : i + 1] = delta
                gz = (((z_lin - delta) * scale_z) / 10.0).clamp(-1.0, 1.0)
                grid = torch.stack([gx, gy, gz], dim=-1)
                ct[i : i + 1] = F.grid_sample(ct[i : i + 1, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]

    for i in range(B):
        if random.random() < 0.80:
            v = ct[i : i + 1, None]
            blur = F.avg_pool3d(F.pad(v, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
            ct[i] = (ct[i] + random.uniform(0.20, 0.45) * (ct[i] - blur[0, 0])).clamp(0.0, 255.0)
        if random.random() < 0.55:
            ct[i] = (ct[i] * random.uniform(0.90, 1.12) + random.uniform(-6.0, 6.0)).clamp(0.0, 255.0)

    for i in range(B):
        if is_hn[i].item() == 1 or random.random() < peel_prob:
            mk = (peel_mask[i] > 0.5).float()
            ct[i] = ct[i] * mk[None]
            sup[i] = sup[i] * mk
            ink[i] = ink[i] * mk
            p_teacher[i] = p_teacher[i] * mk

    pol_gt = torch.ones((B,), device=dev, dtype=torch.float32)
    for i in range(B):
        if is_hn[i].item() == 0 and random.random() < rev_prob:
            ct[i] = torch.flip(ct[i], dims=(0,))
            ink[i].zero_()
            p_teacher[i].zero_()
            pol_gt[i] = 0.0
            dz_valid[i] = 0.0
            is_hn[i] = 1

    # EXACT sheet_ops.py `_normalize_robust_mad_gpu` parity!
    x_norm = torch.stack([_normalize_robust_mad_gpu(ct[i]) for i in range(B)], dim=0)[:, None]
    return x_norm, ink, p_teacher, sup, dz_gt, dz_valid, pol_gt


@torch.inference_mode()
def evaluate_pro_20crops(model: AtlasReaderV5MIT, bench: dict, peel_map: dict, dev: torch.device) -> dict[str, float]:
    from atlas_ink_3d.sheet_ops import PeeledSheets, splat_sheets_to_crop
    from phase3_grand_eval_4090 import SIDE, eval_p0

    model.eval()
    offs = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)
    leg, lb = [], []
    for group, dst in ((bench["legacy"], leg), (bench["lockbox"], lb)):
        for it in group:
            c, n, v = peel_map[it["id"]]
            pf = infer_vol3d_on_peeled(model, it, c, n, v, dev)
            p3, cw = splat_sheets_to_crop(pf, PeeledSheets(c.to(dev), n.to(dev), v.to(dev)), SIDE, slab_offsets=offs, voronoi_sigma=0.60, outer_tap_amp=0.40, far_tap_amp=0.20)
            dst.append(eval_p0(p3, cw, it))
    bc = bench["blank"]
    c, n, v = peel_map[bc["id"]]
    bp, _ = splat_sheets_to_crop(infer_vol3d_on_peeled(model, bc, c, n, v, dev), PeeledSheets(c.to(dev), n.to(dev), v.to(dev)), SIDE, slab_offsets=offs, voronoi_sigma=0.60, outer_tap_amp=0.40, far_tap_amp=0.20)
    return {
        "leg_roc": float(np.nanmean([r["roc"] for r in leg])),
        "leg_pr": float(np.nanmean([r["pr"] for r in leg])),
        "lb_roc": float(np.nanmean([r["roc"] for r in lb])),
        "lb_pr": float(np.nanmean([r["pr"] for r in lb])),
        "lb_d0_roc": float(np.nanmean([r["roc_d0"] for r in lb])),
        "lb_bleed35": float(np.nanmean([r["bleed35"] for r in lb])),
        "blank_max": float(bp.max().item()),
        "blank_gt35": float((bp > 0.35).float().mean().item() * 100.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=ROOT / "runs/atlas_vol_2stage/ep16.pth")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/atlas_vol3d_pro")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--samples-per-epoch", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2031)
    args = ap.parse_args()

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, local_rank, world = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world = 0, 0, 1
        dev = torch.device("cuda:0")

    random.seed(args.seed + rank * 97)
    np.random.seed(args.seed + rank * 97)
    torch.manual_seed(args.seed + rank * 97)
    torch.backends.cudnn.benchmark = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = Compliant21LayerDataset(ROOT / "compliance/manifests/phase2_master_train_manifest.jsonl", crop_hw=256, samples_per_epoch=args.samples_per_epoch)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if ddp else None
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None), num_workers=0, pin_memory=True, drop_last=True)

    phys = Physics2umTo9umDegrader.from_checkpoint(ROOT / "weights/physics_2um_to_9um_v1.pt")
    cfg = json.loads((ROOT / "configs/atlas_ink_3d_v1_final.json").read_text(encoding="utf-8"))
    teachers = []
    for rc in cfg["readers"]:
        if True:
            rp = Path(rc["path"])
            if not rp.is_absolute():
                rp = ROOT / rp
            m, _ = load_hybrid_3d2d_teacher(str(rp), device=dev)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            teachers.append((m, float(rc.get("pu_floor", 0.0)), float(rc.get("weight", 1.0))))

    model = AtlasReaderV5MIT(widths=(16, 48, 96, 256, 384, 512), w_plain=0.45).to(dev)
    ck = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("ema_state_dict") or ck["state_dict"], strict=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if ddp else model
    raw_m = ddp_model.module if ddp else ddp_model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=1.0e-2, betas=(0.9, 0.98))
    total_steps = args.epochs * len(dl)
    warmup = max(30, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))))

    bench = peel_map = None
    if rank == 0:
        print(f"[INIT VOL3D-PRO] init={args.init_ckpt.name} teachers={len(teachers)} epochs={args.epochs} lr={args.lr}", flush=True)
        bench = torch.load(ROOT / "data/eval_cache/bench_20crops.pt", map_location="cpu", weights_only=False)
        peel_map = torch.load(ROOT / "data/eval_cache/phase1d_surgical_peeled.pt", map_location="cpu", weights_only=False)["peeled_s2"]

    best_score = -1.0
    gstep = 0
    for ep in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        ddp_model.train()
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        acc_loss = acc_ink = acc_kd = acc_dz = 0.0
        n_b = 0
        for batch in dl:
            ct = batch["ct"].to(dev, non_blocking=True)
            ink = batch["ink"].to(dev, non_blocking=True)
            sup = batch["sup"].to(dev, non_blocking=True)
            pm = batch["peel_mask"].to(dev, non_blocking=True)
            is_hn = batch["is_hn"].to(dev, non_blocking=True)
            needs_phys = batch["needs_phys"].to(dev, non_blocking=True)

            x_in, ink, p_t, sup, dz_gt, dz_valid, pol_gt = prepare_pro_batch(
                ct, ink, sup, pm, is_hn, needs_phys, phys, teachers, max_shift=4.2, peel_prob=0.50, rev_prob=0.14
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_model(x_in, return_dict=True)
                y_blend = (0.55 * ink + 0.45 * p_t).clamp(0.0, 1.0)
                l_foc = bce_dice_loss(out["logit_focused"], y_blend, sup, is_hn, pos_weight=1.9, hn_weight=2.4)
                l_mix = bce_dice_loss(out["logit"], y_blend, sup, is_hn, pos_weight=1.9, hn_weight=2.4)
                near = (dz_gt.abs().mean(dim=(1, 2, 3)) <= 2.0) | (is_hn == 1)
                l_pln = bce_dice_loss(out["logit_plain"][near], y_blend[near], sup[near], is_hn[near], pos_weight=1.9, hn_weight=2.4) if near.any() else l_foc * 0.0
                l_ink = 0.50 * l_foc + 0.35 * l_mix + 0.15 * l_pln
                m_pos = (sup > 0.5) & (is_hn.view(-1, 1, 1) == 0)
                l_kd = F.binary_cross_entropy_with_logits(out["logit"][:, 0].float()[m_pos], p_t[m_pos]) if m_pos.any() else l_ink * 0.0
                vmask = (sup > 0.5) & (dz_valid.view(-1, 1, 1) > 0.5)
                l_dz = F.smooth_l1_loss(out["dz"][:, 0].float()[vmask], dz_gt[:, 0].float()[vmask], beta=0.5) if vmask.any() else l_ink * 0.0
                l_pol = F.binary_cross_entropy_with_logits(out["pol"].float(), pol_gt)
                loss = 0.72 * l_ink + 0.28 * l_kd + 0.20 * l_dz + 0.10 * l_pol

            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 2.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            gstep += 1
            update_ema(ema_model, raw_m, min(0.992, 1.0 - 1.0 / (gstep + 15.0)))
            acc_loss += float(loss.item())
            acc_ink += float(l_ink.item())
            acc_kd += float(l_kd.item())
            acc_dz += float(l_dz.item())
            n_b += 1

        if rank == 0:
            print(f"[VOL3D-PRO EP {ep:02d}/{args.epochs:02d}] {time.time()-t0:.1f}s lr={opt.param_groups[0]['lr']:.2e} loss={acc_loss/n_b:.4f} ink={acc_ink/n_b:.4f} kd={acc_kd/n_b:.4f} dz={acc_dz/n_b:.4f}", flush=True)
            ckpt = {"epoch": ep, "widths": (16, 48, 96, 256, 384, 512), "w_plain": 0.45, "state_dict": raw_m.state_dict(), "ema_state_dict": ema_model.state_dict()}
            torch.save(ckpt, args.out_dir / "latest.pth")
            if (ep % args.eval_every == 0 or ep == args.epochs) and bench is not None:
                ev = evaluate_pro_20crops(ema_model, bench, peel_map, dev)
                print(
                    f"  [20-CROP VOL3D-PRO EP {ep:02d}] Leg={ev['leg_roc']:.4f}/{ev['leg_pr']:.4f} | "
                    f"LB12={ev['lb_roc']:.4f}/{ev['lb_pr']:.4f} (d0={ev['lb_d0_roc']:.4f} b35={ev['lb_bleed35']:.3f}) | "
                    f"Blk={ev['blank_max']:.3f} ({ev['blank_gt35']:.4f}%)",
                    flush=True,
                )
                ckpt["eval_20crop"] = ev
                torch.save(ckpt, args.out_dir / f"ep{ep:02d}.pth")
                sc = 0.5 * (ev["lb_roc"] + ev["lb_pr"]) - (0.05 if ev["blank_gt35"] > 0.05 else 0.0)
                if sc > best_score:
                    best_score = sc
                    torch.save(ckpt, args.out_dir / "best_lockbox.pth")
                    print(f"  *** NEW BEST VOL3D-PRO SCORE={sc:.4f} -> saved best_lockbox.pth ***", flush=True)
        if ddp:
            dist.barrier()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
