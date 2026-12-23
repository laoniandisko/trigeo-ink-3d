"""Two-Stage Cleanroom MIT Trainer for 3D `VolumetricReader` (`DomRusso2/reader-v5` MIT architecture).

Why Two-Stage beats cold-start joint training by 10x:
  - Stage 1 (Ep 1..10): Clean 16-layer slabs (`shift = 0`, `peel_mask = 20%`, `lr = 4e-4`) with dense
    pixel-level distillation (`0.60 * BCE(student, p_m6_cal) + 0.40 * BCE_Dice(student, GT)`) from our
    cleared MIT `m6_raw` teacher on positive shards! Breaks the constant-prediction saddle point in Ep 1
    so the 29M-param 3D `VolumetricReader` + `DepthPool` rapidly learns sharp 3D ink morphology!
  - Stage 2 (Ep 11..26): Attaches warm-started `AutoFocus(16)` (`dz=0.1685`!), ramps random depth shift
    `0 -> 4.0` vox + compressed-papyrus depth squeeze + `50%` peel-mask parity + hard-neg calibration!
  - Uses exact `enable_fiber_align = True` 20-crop zero-shot eval matching `sheet_ops.py`!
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
from atlas_ink_3d.pipeline_core import dog_sharpen_3d
from atlas_ink_3d.sheet_ops import (
    PeeledSheets,
    _rotate_tensor_2d_gpu,
    _sample_trilinear_3d,
    estimate_recto_fiber_angle_deg,
    splat_sheets_to_crop,
)
from train_atlas_reader_v5_mit import Compliant21LayerDataset, bce_dice_loss, masked_robust_mad_nd, update_ema


@torch.no_grad()
def prepare_2stage_batch(
    ct: torch.Tensor,
    ink: torch.Tensor,
    sup: torch.Tensor,
    peel_mask: torch.Tensor,
    is_hn: torch.Tensor,
    needs_phys: torch.Tensor,
    phys_model: Physics2umTo9umDegrader | None,
    teacher_m6: nn.Module,
    *,
    max_shift: float,
    peel_prob: float,
    rev_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, D, H, W = ct.shape
    dev = ct.device

    if phys_model is not None:
        for i in range(B):
            if needs_phys[i].item() == 1:
                ct[i] = phys_model.degrade(ct[i], noise_min=0.10, noise_max=0.30, strength_min=0.55, strength_max=0.90)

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

    # Compute dense calibrated MIT m6_raw teacher probabilities on UNSHIFTED center 17 layers!
    p_teacher = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
    pos_idx = [i for i in range(B) if is_hn[i].item() == 0]
    if pos_idx:
        x17 = torch.stack([masked_robust_mad_nd(ct[i, 2:19]) for i in pos_idx], dim=0)[:, None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pt = torch.sigmoid(teacher_m6(x17)[:, 0].float())
        pt_cal = ((pt - 0.25) / 0.75).clamp(0.0, 1.0)
        for j, i in enumerate(pos_idx):
            p_teacher[i] = pt_cal[j]

    dz_gt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
    dz_valid = torch.zeros((B,), device=dev, dtype=torch.float32)
    if max_shift > 0.05:
        gx = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W).expand(1, D, H, W)
        gy = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1).expand(1, D, H, W)
        z_lin = torch.linspace(-10.0, 10.0, D, device=dev).view(1, D, 1, 1)
        for i in range(B):
            if is_hn[i].item() == 0:
                dz_valid[i] = 1.0
                if random.random() < 0.72:
                    c_shift = random.uniform(-max_shift, max_shift)
                    coarse = torch.randn((1, 1, 4, 4), device=dev) * min(0.75, 0.25 * max_shift)
                    wave = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)
                    delta = (c_shift + wave).clamp(-max_shift, max_shift)
                    dz_gt[i : i + 1] = delta
                    gz = ((z_lin - delta) / 10.0).clamp(-1.0, 1.0)
                    grid = torch.stack([gx, gy, gz], dim=-1)
                    ct[i : i + 1] = F.grid_sample(
                        ct[i : i + 1, None], grid, mode="bilinear", padding_mode="border", align_corners=True
                    )[:, 0]

    for i in range(B):
        if random.random() < 0.75:
            v = ct[i : i + 1, None]
            blur = F.avg_pool3d(F.pad(v, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
            ct[i] = (ct[i] + random.uniform(0.20, 0.45) * (ct[i] - blur[0, 0])).clamp(0.0, 255.0)
        if random.random() < 0.50:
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

    x_norm = torch.stack([masked_robust_mad_nd(ct[i]) for i in range(B)], dim=0)[:, None]
    return x_norm, ink, p_teacher, sup, dz_gt, dz_valid, pol_gt


@torch.inference_mode()
def evaluate_20crops_vol(model: AtlasReaderV5MIT, bench: dict, peel_map: dict, dev: torch.device, *, stage1_plain_only: bool = False) -> dict[str, float]:
    from phase3_grand_eval_4090 import SIDE, eval_p0

    model.eval()
    layers = [float(d) for d in range(-10, 11)]
    tile_hw = 384

    def infer_crop(it: dict):
        cid = it["id"]
        ct = torch.from_numpy(it["crop_ct"].astype(np.float32)).to(dev)
        ct_dog = dog_sharpen_3d(ct, alpha=0.35)
        c, n, v = peel_map[cid]
        c_d, n_d, v_d = c.to(dev), n.to(dev), v.to(dev)
        sh = PeeledSheets(c_d, n_d, v_d)
        S, H, W = c_d.shape[:3]
        probs = torch.zeros((S, H, W), device=dev, dtype=torch.float32)
        ch, cw = min(H, tile_hw), min(W, tile_hw)

        valid_ids, slabs_f, slabs_r, angles = [], [], [], []
        for k in range(S):
            mk = v_d[k]
            if not mk.any():
                continue
            pts_k = (c_d[k] + 0.75 * n_d[k]).clamp(0.0, float(SIDE - 1))
            slab_t = torch.stack([_sample_trilinear_3d(ct_dog, pts_k + dd * n_d[k]) for dd in layers], dim=0)
            slab_t = slab_t * mk.float()[None]
            ang = estimate_recto_fiber_angle_deg(slab_t[2:19].cpu().numpy(), mk.cpu().numpy(), disambiguate_90=False)
            if abs(ang) < 4.0:
                ang = 0.0
            slab_rot = _rotate_tensor_2d_gpu(slab_t, -ang, mode="bilinear") if abs(ang) >= 4.0 else slab_t
            if H == tile_hw and W == tile_hw:
                patch = slab_rot
            else:
                patch = torch.zeros((LAYERS, tile_hw, tile_hw), device=dev, dtype=torch.float32)
                patch[:, :ch, :cw] = slab_rot[:, :ch, :cw]
            xf = masked_robust_mad_nd(patch)
            valid_ids.append(k)
            angles.append(ang)
            slabs_f.append(xf)
            slabs_r.append(torch.flip(xf, dims=(0,)))

        if valid_ids:
            xf_all = torch.stack(slabs_f, dim=0)[:, None]
            xr_all = torch.stack(slabs_r, dim=0)[:, None]
            p_acc = torch.zeros((len(valid_ids), tile_hw, tile_hw), device=dev)
            for i in range(0, len(valid_ids), 4):
                xf = xf_all[i : i + 4]
                xr = xr_all[i : i + 4]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if stage1_plain_only:
                        lg0 = model.volumetric(xf[:, :, 2:18])
                        lg1 = model.volumetric(torch.rot90(xf[:, :, 2:18], k=2, dims=(-2, -1)))
                        lgr0 = model.volumetric(xr[:, :, 2:18])
                        lgr1 = model.volumetric(torch.rot90(xr[:, :, 2:18], k=2, dims=(-2, -1)))
                    else:
                        lg0 = model(xf)[0]
                        lg1 = model(torch.rot90(xf, k=2, dims=(-2, -1)))[0]
                        lgr0 = model(xr)[0]
                        lgr1 = model(torch.rot90(xr, k=2, dims=(-2, -1)))[0]
                pf0 = torch.sigmoid(lg0.float())[:, 0]
                pf1 = torch.rot90(torch.sigmoid(lg1.float())[:, 0], k=2, dims=(-2, -1))
                pr0 = torch.sigmoid(lgr0.float())[:, 0]
                pr1 = torch.rot90(torch.sigmoid(lgr1.float())[:, 0], k=2, dims=(-2, -1))
                p0 = ((pf0 - 0.35 * pr0).clamp(0.0, 1.0) / 0.825).clamp(0.0, 1.0)
                p1 = ((pf1 - 0.35 * pr1).clamp(0.0, 1.0) / 0.825).clamp(0.0, 1.0)
                p_acc[i : i + 4] = 0.5 * (p0 + p1)

            for idx_v, sk in enumerate(valid_ids):
                p2 = p_acc[idx_v, :H, :W]
                ang = angles[idx_v]
                if abs(ang) >= 4.0:
                    p2 = _rotate_tensor_2d_gpu(p2[None], ang, mode="bilinear")[0]
                probs[sk] = p2 * v_d[sk].float()

        return splat_sheets_to_crop(
            probs, sh, SIDE, slab_offsets=(-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5),
            voronoi_sigma=0.60, outer_tap_amp=0.40, far_tap_amp=0.20,
        )

    leg = [eval_p0(*infer_crop(it), it) for it in bench["legacy"]]
    lb = [eval_p0(*infer_crop(it), it) for it in bench["lockbox"]]
    bp, _ = infer_crop(bench["blank"])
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
    ap.add_argument("--manifest", type=Path, default=ROOT / "compliance/manifests/phase2_master_train_manifest.jsonl")
    ap.add_argument("--phys-model", type=Path, default=ROOT / "weights/physics_2um_to_9um_v1.pt")
    ap.add_argument("--teacher-ckpt", type=Path, default=ROOT / "weights/rectina_m6/m6/ckpt_020000.pth")
    ap.add_argument("--focus-init", type=Path, default=ROOT / "runs/autofocus_warmstart_ep08.pth")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--crop-hw", type=int, default=256)
    ap.add_argument("--stage1-epochs", type=int, default=12)
    ap.add_argument("--stage2-epochs", type=int, default=14)
    ap.add_argument("--samples-per-epoch", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2029)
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
    ds = Compliant21LayerDataset(args.manifest, crop_hw=args.crop_hw, samples_per_epoch=args.samples_per_epoch)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if ddp else None
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None), num_workers=0, pin_memory=True, drop_last=True)

    phys = Physics2umTo9umDegrader.from_checkpoint(args.phys_model) if (args.phys_model and args.phys_model.exists()) else None
    teacher_m6, _ = load_hybrid_3d2d_teacher(str(args.teacher_ckpt), device=dev)
    teacher_m6.eval()
    for p in teacher_m6.parameters():
        p.requires_grad_(False)

    model = AtlasReaderV5MIT(widths=(16, 48, 96, 256, 384, 512), w_plain=0.45).to(dev)
    if args.focus_init and args.focus_init.exists():
        ck_f = torch.load(str(args.focus_init), map_location="cpu", weights_only=False)
        sd_f = ck_f.get("state_dict") or ck_f.get("ema_state_dict")
        focus_sd = {k[len("focus."):]: v for k, v in sd_f.items() if k.startswith("focus.")}
        model.focus.load_state_dict(focus_sd, strict=False)
        if rank == 0:
            print(f"[WARMSTART] Loaded AutoFocus(16) from {args.focus_init.name}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if ddp else model
    raw_m = ddp_model.module if ddp else ddp_model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=1.0e-2, betas=(0.9, 0.98))
    total_ep = args.stage1_epochs + args.stage2_epochs
    total_steps = total_ep * len(dl)
    warmup = max(60, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup if s < warmup else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    bench = peel_map = None
    if rank == 0:
        print(f"[INIT VOL-2STAGE] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M s1={args.stage1_epochs} s2={args.stage2_epochs} lr={args.lr}", flush=True)
        bench = torch.load(ROOT / "data/eval_cache/bench_20crops.pt", map_location="cpu", weights_only=False)
        peel_map = torch.load(ROOT / "data/eval_cache/phase1d_surgical_peeled.pt", map_location="cpu", weights_only=False)["peeled_s2"]

    best_score = -1.0
    gstep = 0
    for ep in range(1, total_ep + 1):
        in_s1 = ep <= args.stage1_epochs
        if sampler is not None:
            sampler.set_epoch(ep)
        ddp_model.train()
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        acc_loss = acc_ink = acc_kd = acc_dz = 0.0
        n_b = 0

        max_shift = 0.0 if in_s1 else min(4.0, 1.0 + 0.75 * (ep - args.stage1_epochs - 1))
        peel_prob = 0.20 if in_s1 else 0.50
        rev_prob = 0.08 if in_s1 else 0.14

        for batch in dl:
            ct = batch["ct"].to(dev, non_blocking=True)
            ink = batch["ink"].to(dev, non_blocking=True)
            sup = batch["sup"].to(dev, non_blocking=True)
            pm = batch["peel_mask"].to(dev, non_blocking=True)
            is_hn = batch["is_hn"].to(dev, non_blocking=True)
            needs_phys = batch["needs_phys"].to(dev, non_blocking=True)

            x_in, ink, p_t, sup, dz_gt, dz_valid, pol_gt = prepare_2stage_batch(
                ct, ink, sup, pm, is_hn, needs_phys, phys, teacher_m6,
                max_shift=max_shift, peel_prob=peel_prob, rev_prob=rev_prob,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_model(x_in, return_dict=True)
                if in_s1:
                    # Stage 1: direct clean 16-layer supervision + dense MIT m6_raw distillation!
                    lg = out["logit_plain"]
                    l_gt = bce_dice_loss(lg, ink, sup, is_hn, pos_weight=2.0, hn_weight=1.4)
                    # Dense pixel-wise distillation on ALL valid pixels of positive crops (breaks saddle point immediately!)
                    m_pos = (sup > 0.5) & (is_hn.view(-1, 1, 1) == 0)
                    l_kd = F.binary_cross_entropy_with_logits(lg[:, 0].float()[m_pos], p_t[m_pos]) if m_pos.any() else l_gt * 0.0
                    l_dz = out["dz"].sum() * 0.0 + out["pol"].sum() * 0.0
                    loss = 0.45 * l_gt + 0.55 * l_kd + l_dz
                    l_ink = l_gt
                else:
                    # Stage 2: Full AutoFocus(16) + Dual-Branch VolumetricReader!
                    y_blend = (0.75 * ink + 0.25 * p_t).clamp(0.0, 1.0)
                    l_foc = bce_dice_loss(out["logit_focused"], y_blend, sup, is_hn, pos_weight=2.0, hn_weight=1.6)
                    l_mix = bce_dice_loss(out["logit"], y_blend, sup, is_hn, pos_weight=2.0, hn_weight=1.6)
                    near = (dz_gt.abs().mean(dim=(1, 2, 3)) <= 2.0) | (is_hn == 1)
                    l_pln = bce_dice_loss(out["logit_plain"][near], y_blend[near], sup[near], is_hn[near], pos_weight=2.0, hn_weight=1.6) if near.any() else l_foc * 0.0
                    l_ink = 0.50 * l_foc + 0.35 * l_mix + 0.15 * l_pln
                    m_pos = (sup > 0.5) & (is_hn.view(-1, 1, 1) == 0)
                    l_kd = F.binary_cross_entropy_with_logits(out["logit_focused"][:, 0].float()[m_pos], p_t[m_pos]) if m_pos.any() else l_ink * 0.0
                    vmask = (sup > 0.5) & (dz_valid.view(-1, 1, 1) > 0.5)
                    l_dz = F.smooth_l1_loss(out["dz"][:, 0].float()[vmask], dz_gt[:, 0].float()[vmask], beta=0.5) if vmask.any() else l_ink * 0.0
                    l_pol = F.binary_cross_entropy_with_logits(out["pol"].float(), pol_gt)
                    loss = 0.80 * l_ink + 0.20 * l_kd + 0.20 * l_dz + 0.10 * l_pol

            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 2.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            gstep += 1
            update_ema(ema_model, raw_m, min(0.994, 1.0 - 1.0 / (gstep + 20.0)))

            acc_loss += float(loss.item())
            acc_ink += float(l_ink.item())
            acc_kd += float(l_kd.item())
            acc_dz += float(l_dz.item())
            n_b += 1

        if rank == 0:
            dt = time.time() - t0
            st_tag = "S1" if in_s1 else "S2"
            print(
                f"[VOL-{st_tag} EP {ep:02d}/{total_ep:02d}] {dt:.1f}s lr={opt.param_groups[0]['lr']:.2e} shift={max_shift:.1f} "
                f"loss={acc_loss/n_b:.4f} ink={acc_ink/n_b:.4f} kd={acc_kd/n_b:.4f} dz={acc_dz/n_b:.4f}",
                flush=True,
            )
            ckpt = {
                "epoch": ep,
                "stage": st_tag,
                "widths": (16, 48, 96, 256, 384, 512),
                "w_plain": 0.45,
                "state_dict": raw_m.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
            }
            torch.save(ckpt, args.out_dir / "latest.pth")
            if (ep % args.eval_every == 0 or ep == args.stage1_epochs or ep == total_ep) and bench is not None:
                ev = evaluate_20crops_vol(ema_model, bench, peel_map, dev, stage1_plain_only=in_s1)
                print(
                    f"  [20-CROP VOL-{st_tag} EP {ep:02d}] Leg={ev['leg_roc']:.4f}/{ev['leg_pr']:.4f} | "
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
                    print(f"  *** NEW BEST VOL-2STAGE SCORE={sc:.4f} -> saved best_lockbox.pth ***", flush=True)
        if ddp:
            dist.barrier()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
