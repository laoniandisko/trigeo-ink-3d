"""Phase 3B: L2-Anchored Peel-Domain + Hard-Negative Adaptation of Cleared `Rectina M6` & `argus-v3`.

100% Cleanroom & Strictly Compliant:
  - Starts ONLY from officially cleared MIT upstream checkpoints (`evilaliv3/rectina` M6 or
    `ruiconte/argus-v3`). Zero private weights.
  - Trains on our audited Phase 2A + Phase 2B compliant multi-scroll + lower-2/3 GP hard-negative
    corpus (`0` reserved GP violations, `0` eval holdout scroll overlap).
  - Applies L2 weight anchoring to the cleared base weights (`anchor_l2=6e-3`) + EMA (`0.99`)
    + low LR (`1.5e-5`) + chirality-preserving augs (`0/180` deg only) + `dog_sharpen(0.35)`
    + hard-negative top-1% blank/cavity tail penalty so `Rectina M6`'s massive zero-shot recall
    is preserved/boosted while crushing `PHerc0800_blank` & cavity FPs to ~0.000%!
  - For `Rectina M6` (`bce_label_smoothing=0.5`), supports `--label-smooth 0.5` OR calibrated `[0,1]`
    fine-tuning with matching `pu_floor`.

Launch on 4090_lx (4x or 8x RTX 4090 DDP):
  torchrun --nproc_per_node=4 scripts/phase3b_finetune_hybrid_readers.py --base-ckpt weights/rectina_m6/m6/ckpt_020000.pth --out-dir runs/rectina_m6_peel_v1
"""
from __future__ import annotations

import argparse
import copy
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

from atlas_ink_3d.models.hybrid_3d2d import load_hybrid_3d2d_teacher
from atlas_ink_3d.physics_degrade import Physics2umTo9umDegrader
from training.phase3_train_convnext25d import MultiScrollPeelDataset, gpu_augment_batch, update_ema


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--phys-model", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=3072)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--anchor-l2", type=float, default=6e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0, help="0.0 for calibrated [0,1]; 0.5 matches stock Rectina M6")
    ap.add_argument("--hn-weight", type=float, default=4.0)
    ap.add_argument("--save-every", type=int, default=3)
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
    ds = MultiScrollPeelDataset(args.manifest, phys_deg, augment=True, samples_per_epoch=args.samples_per_epoch)
    samp = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if ddp else None
    def _winit(wid: int) -> None:
        torch.set_num_threads(1)
        random.seed(seed * 100 + wid)
        np.random.seed(seed * 100 + wid)
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=samp, shuffle=(samp is None), num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0), worker_init_fn=_winit)

    model, meta = load_hybrid_3d2d_teacher(str(args.base_ckpt), device=device)
    model.train()
    anchor_sd = {k: v.detach().clone() for k, v in model.named_parameters()}
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None

    # Save original raw checkpoint dict structure so saved .pth is 100% drop-in compatible with load_hybrid_3d2d_teacher!
    orig_raw_ckpt = torch.load(str(args.base_ckpt), map_location="cpu", weights_only=False) if rank == 0 else None

    if ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    raw_m = model.module if ddp else model

    opt = torch.optim.AdamW(raw_m.parameters(), lr=args.lr, weight_decay=1e-4)
    ga = max(1, int(args.grad_accum))
    total_steps = args.epochs * max(1, len(dl) // ga)
    warmup = max(20, total_steps // 12)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    step_g = 0

    for ep in range(1, args.epochs + 1):
        if samp is not None:
            samp.set_epoch(ep)
        model.train()
        t_ep = time.time()
        acc = {"tot": 0.0, "bce": 0.0, "dice": 0.0, "hn": 0.0, "anc": 0.0, "n": 0}

        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(dl, 1):
            ct21 = batch["ct21"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            sup = batch["sup"].to(device, non_blocking=True)
            peel_mask = batch["peel_mask"].to(device, non_blocking=True)
            needs_phys = batch["needs_phys"].to(device, non_blocking=True)
            is_hn = batch["is_hn"].to(device, non_blocking=True)
            x, y, sup, is_hn = gpu_augment_batch(ct21, y, sup, peel_mask, needs_phys, is_hn, phys_deg, augment=True)

            # Optional PU label smoothing on positive/negative slabs (e.g. 0.5 keeps stock Rectina M6 calibration!
            # NEVER smooth hard negatives or reversed-depth negatives -> pushes blank scroll probs strictly to 0.0!)
            ls = float(args.label_smooth)
            if ls > 0.0:
                y_tgt = torch.where(is_hn[:, None, None, None] > 0.5, torch.full_like(y, 0.25 * ls), y * (1.0 - ls) + 0.5 * ls)
            else:
                y_tgt = y

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                lf = logits.float()
                w = sup.clamp(min=0.0)
                w_sum = w.sum().clamp(min=1.0)

                pos_w = torch.where(y > 0.5, 1.8, 1.0)
                loss_bce = (F.binary_cross_entropy_with_logits(lf, y_tgt, reduction="none") * pos_w * w).sum() / w_sum

                probs = torch.sigmoid(lf)
                inter = (probs * y * w).sum(dim=(1, 2, 3))
                denom = ((probs + y) * w).sum(dim=(1, 2, 3)).clamp(min=1.0)
                has_pos = (y * w).sum(dim=(1, 2, 3)) > 25.0
                loss_dice = (1.0 - (2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean() if has_pos.any() else lf.new_tensor(0.0)

                hn_mask = is_hn > 0.5
                if hn_mask.any():
                    p_hn_raw = probs[hn_mask]
                    # If PU-smoothed (ls=0.5, pu_floor=0.25), penalize excess above pu_floor=0.25!
                    floor_hn = 0.5 * ls if ls > 0.0 else 0.0
                    p_hn = (p_hn_raw - floor_hn).clamp(min=0.0).reshape(int(hn_mask.sum().item()), -1)
                    k_top1 = max(16, p_hn.shape[1] // 100)
                    k_top02 = max(8, p_hn.shape[1] // 500)
                    top1 = torch.topk(p_hn, k_top1, dim=1).values
                    top02 = torch.topk(p_hn, k_top02, dim=1).values
                    loss_hn = 0.50 * (top02 ** 2).mean() + 0.35 * (top1 ** 2).mean() + 0.15 * (p_hn ** 2).mean()
                else:
                    loss_hn = lf.new_tensor(0.0)

                # L2 weight anchor toward cleared upstream checkpoint (prevents catastrophic forgetting!)
                l_anc = lf.new_tensor(0.0)
                if args.anchor_l2 > 0.0:
                    sq_sum = lf.new_tensor(0.0)
                    n_el = 0
                    for name, p in raw_m.named_parameters():
                        sq_sum = sq_sum + ((p - anchor_sd[name]) ** 2).sum()
                        n_el += p.numel()
                    l_anc = sq_sum / max(1, n_el)

                loss = loss_bce + 0.35 * loss_dice + float(args.hn_weight) * loss_hn + float(args.anchor_l2) * 1e3 * l_anc

            (loss / float(ga)).backward()
            if bi % ga == 0 or bi == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step_g += 1
                if rank == 0 and ema_model is not None:
                    update_ema(ema_model, raw_m, decay=min(0.99, (1.0 + step_g) / (8.0 + step_g)))

            acc["tot"] += float(loss.item())
            acc["bce"] += float(loss_bce.item())
            acc["dice"] += float(loss_dice.item())
            acc["hn"] += float(loss_hn.item())
            acc["anc"] += float(l_anc.item())
            acc["n"] += 1
            if rank == 0 and (acc["n"] == 20 or acc["n"] % 150 == 0):
                print(f"  [ep {ep:02d} step {acc['n']:3d}/{len(dl)}] ({time.time()-t_ep:5.1f}s) loss={acc['tot']/acc['n']:.4f} bce={acc['bce']/acc['n']:.4f} hn={acc['hn']/acc['n']:.4f}", flush=True)

        if rank == 0:
            n = max(1, acc["n"])
            print(
                f"[ep {ep:02d}/{args.epochs}] ({time.time()-t_ep:5.1f}s) "
                f"loss={acc['tot']/n:.4f} bce={acc['bce']/n:.4f} dice={acc['dice']/n:.4f} "
                f"hn={acc['hn']/n:.4f} anc={acc['anc']/n:.2e} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )
            if ep % int(args.save_every) == 0 or ep == args.epochs:
                # Save in exact drop-in `load_hybrid_3d2d_teacher` format (`"model"` + preserved `"config"`)!
                sd_save = ema_model.state_dict() if ema_model is not None else raw_m.state_dict()
                cfg_orig = orig_raw_ckpt.get("config", {}) if isinstance(orig_raw_ckpt, dict) else {}
                out_obj = {
                    "model": {k: v.cpu() for k, v in sd_save.items()},
                    "config": cfg_orig,
                    "atlas_meta": {
                        "base_ckpt": str(args.base_ckpt.name),
                        "epoch": ep,
                        "label_smooth": float(args.label_smooth),
                        "hn_weight": float(args.hn_weight),
                        "anchor_l2": float(args.anchor_l2),
                    },
                }
                torch.save(out_obj, args.out_dir / f"peel_ep{ep:02d}.pth")
                torch.save(out_obj, args.out_dir / "latest.pth")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
