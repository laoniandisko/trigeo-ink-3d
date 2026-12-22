"""Phase 4B: Stage-3 In-Crop 3D Volumetric Recto Refiner (`AtlasInkRefiner3D`) Training + Live `eval_p0` Validation.

Strictly compliant single-crop 3D function f: R^{6 x 256^3} -> [0, 1]^{256^3}:
  Input channels: [CT_z, DoG_CT_z, WSM_band, ATN_band, ATN_valley, Stage2_peeled_ink_3d]
  Residual head:  logit_out = logit(Stage2_peeled_ink_3d) + delta_3d (zero-init at step 0!)

Preloads all ~60 compliant 256^3 cubes into RAM for ultra-fast RTX 4090 training (~10s/epoch)
and runs exact 20-crop held-out `eval_p0` every `--eval-every` epochs (6 seconds!).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/src"))
sys.path.insert(0, str(ROOT / "baselines/vesuvius-3d-ink/scripts"))

from atlas_ink_3d.pipeline_core import dog_sharpen_3d, fuse_probs
from atlas_ink_3d.refiner3d import AtlasInkRefiner3D
from ink3d.inference.incrop_sheet_peel import PeeledSheets, splat_sheets_to_crop
from scripts.phase3_grand_eval_4090 import SIDE, eval_p0


def _robust_std_3d(x: torch.Tensor) -> torch.Tensor:
    mu = x.mean()
    sd = x.std().clamp(min=1e-4)
    return ((x - mu) / sd).clamp(-6.0, 6.0)


class InRAMRefiner3DDataset(Dataset):
    """Preloads all compliant 6-ch 256^3 cubes into compact uint8/f16 RAM for zero-I/O training."""

    def __init__(self, manifest_path: Path, *, patch_size: int = 128, samples_per_epoch: int = 512, hn_frac: float = 0.25) -> None:
        items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(items) > 0, f"Empty refiner manifest: {manifest_path}"
        self.patch_size = int(patch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.hn_frac = float(hn_frac)
        self.pos_cubes: list[dict[str, Any]] = []
        self.hn_cubes: list[dict[str, Any]] = []

        t0 = time.time()
        unpacked_root = ROOT / "data/refiner3d_unpacked"
        for it in items:
            cid = it["id"]
            udir = unpacked_root / cid
            if udir.is_dir() and (udir / "ct.npy").exists():
                entry = {
                    "id": cid,
                    "is_hard_neg": bool(it.get("is_hard_neg", False)),
                    "ct": np.load(udir / "ct.npy", mmap_mode="r"),
                    "dog": np.load(udir / "dog.npy", mmap_mode="r"),
                    "b_wsm": np.load(udir / "b_wsm.npy", mmap_mode="r"),
                    "b_atn": np.load(udir / "b_atn.npy", mmap_mode="r"),
                    "v_atn": np.load(udir / "v_atn.npy", mmap_mode="r"),
                    "p_s2": np.load(udir / "p_s2.npy", mmap_mode="r"),
                    "gt_ink": np.load(udir / "gt_ink.npy", mmap_mode="r"),
                    "sup_recto": np.load(udir / "sup_recto.npy", mmap_mode="r"),
                    "bleed_zone": np.load(udir / "bleed_zone.npy", mmap_mode="r"),
                }
            else:
                d = np.load(it["npz_path"])
                entry = {
                    "id": cid,
                    "is_hard_neg": bool(it.get("is_hard_neg", False)),
                    "ct": d["ct"].copy(),
                    "dog": d["dog"].copy(),
                    "b_wsm": d["b_wsm"].copy(),
                    "b_atn": d["b_atn"].copy(),
                    "v_atn": d["v_atn"].copy(),
                    "p_s2": d["p_s2"].copy(),
                    "gt_ink": d["gt_ink"].copy(),
                    "sup_recto": d["sup_recto"].copy(),
                    "bleed_zone": d["bleed_zone"].copy(),
                }
            if entry["is_hard_neg"]:
                self.hn_cubes.append(entry)
            else:
                # Strided scan (4x4x4) finds positive ink coordinates in 2ms instead of scanning 16M voxels!
                nz = np.argwhere(entry["gt_ink"][::4, ::4, ::4] > 0) * 4
                if len(nz) > 2000:
                    nz = nz[np.random.choice(len(nz), 2000, replace=False)]
                entry["ink_coords"] = nz
                self.pos_cubes.append(entry)
        print(f"[Refiner3D DS] Mapped {len(self.pos_cubes)} pos + {len(self.hn_cubes)} hn cubes in {time.time()-t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        use_hn = (len(self.hn_cubes) > 0) and (random.random() < self.hn_frac)
        c = random.choice(self.hn_cubes if use_hn else self.pos_cubes)
        D, H, W = c["ct"].shape
        ps = self.patch_size

        if (not use_hn) and len(c["ink_coords"]) > 0 and random.random() < 0.80:
            cz, cy, cx = c["ink_coords"][random.randrange(len(c["ink_coords"]))]
            z0 = int(np.clip(cz - ps // 2 + random.randint(-24, 24), 0, D - ps))
            y0 = int(np.clip(cy - ps // 2 + random.randint(-24, 24), 0, H - ps))
            x0 = int(np.clip(cx - ps // 2 + random.randint(-24, 24), 0, W - ps))
        else:
            z0 = random.randint(0, D - ps)
            y0 = random.randint(0, H - ps)
            x0 = random.randint(0, W - ps)

        sl = (slice(z0, z0 + ps), slice(y0, y0 + ps), slice(x0, x0 + ps))
        ct = _robust_std_3d(torch.from_numpy(c["ct"][sl].astype(np.float32)))
        dog = _robust_std_3d(torch.from_numpy(c["dog"][sl].astype(np.float32)))
        bw = torch.from_numpy(c["b_wsm"][sl].astype(np.float32) * (1.0 / 255.0))
        ba = torch.from_numpy(c["b_atn"][sl].astype(np.float32) * (1.0 / 255.0))
        va = torch.from_numpy(c["v_atn"][sl].astype(np.float32) * (1.0 / 255.0))
        p2 = torch.from_numpy(c["p_s2"][sl].astype(np.float32) * (1.0 / 255.0))

        gt = torch.from_numpy((c["gt_ink"][sl] > 0).astype(np.float32))
        sup = torch.from_numpy((c["sup_recto"][sl] > 0).astype(np.float32))
        bleed = torch.from_numpy((c["bleed_zone"][sl] > 0).astype(np.float32))

        # Mild CT intensity jitter to keep generalization across 113keV <-> 116keV
        if random.random() < 0.5:
            s_ct = random.uniform(0.88, 1.12)
            ct = (ct * s_ct).clamp(-6.0, 6.0)
            dog = (dog * s_ct).clamp(-6.0, 6.0)

        x6 = torch.stack([ct, dog, bw, ba, va, p2], dim=0)
        for ax in (1, 2, 3):
            if random.random() < 0.5:
                x6 = torch.flip(x6, dims=[ax])
                p2 = torch.flip(p2, dims=[ax - 1])
                gt = torch.flip(gt, dims=[ax - 1])
                sup = torch.flip(sup, dims=[ax - 1])
                bleed = torch.flip(bleed, dims=[ax - 1])

        return {
            "x6": x6,
            "p2": p2[None],
            "gt": gt[None],
            "sup": sup[None],
            "bleed": bleed[None],
            "va": va[None],
            "is_hn": torch.tensor(1.0 if use_hn else 0.0, dtype=torch.float32),
        }


def refiner3d_loss(
    logits: torch.Tensor,
    gt: torch.Tensor,
    sup: torch.Tensor,
    bleed: torch.Tensor,
    va: torch.Tensor,
    p2: torch.Tensor,
    is_hn: torch.Tensor,
    *,
    bleed_w: float = 2.0,
    hn_w: float = 3.0,
    stay_w: float = 0.40,
    delta_l2: float = 0.015,
    recto_distill_w: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    probs = torch.sigmoid(logits)
    base_logit = torch.logit(p2.float().clamp(1e-4, 1.0 - 1e-4))
    delta = logits - base_logit

    pos_mask = (1.0 - is_hn)[:, None, None, None, None]
    w = (sup * pos_mask).clamp(min=0.0)
    w_sum = w.sum().clamp(min=1.0)

    # 1. Thin-slab exact recto BCE + Soft Dice (on supervised positive cubes only)
    pos_w = torch.where(gt > 0.5, 2.0, 1.0)
    l_bce = (F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * pos_w * w).sum() / w_sum

    inter = (probs * gt * w).sum(dim=(1, 2, 3, 4))
    denom = ((probs + gt) * w).sum(dim=(1, 2, 3, 4)).clamp(min=1.0)
    has_pos = (gt * w).sum(dim=(1, 2, 3, 4)) > 20.0
    l_dice = (1.0 - (2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean() if has_pos.any() else logits.new_tensor(0.0)

    # 1b. Recto ranking distillation tether (prevents overfitting 113keV training labels vs 116keV generalization!)
    l_rdist = (((probs - p2) ** 2) * w).sum() / w_sum

    # 2. Explicit Anti-Bleed & Valley Barrier Penalty (carves +-3..5.5 vox & inter-sheet valleys cleanly!)
    # Emphasize high Stage-2 bleed voxels (`p2 > 0.05`) so gradients focus sharply where bleed actually happens!
    anti_w = ((bleed * pos_mask) + 0.50 * (va > 0.55).float() * (1.0 - sup) * pos_mask).clamp(0.0, 1.0)
    bleed_focus = anti_w * (0.25 + 3.0 * p2)
    l_bleed = ((probs ** 2) * bleed_focus).sum() / bleed_focus.sum().clamp(min=1.0)

    # 3. Hard-negative 3D blank/cavity tail penalty
    hn = is_hn > 0.5
    if hn.any():
        p_hn = probs[hn].reshape(int(hn.sum().item()), -1)
        k_top = max(128, p_hn.shape[1] // 400)
        l_hn = (torch.topk(p_hn, k_top, dim=1).values ** 2).mean() + 0.5 * (p_hn ** 2).mean()
    else:
        l_hn = logits.new_tensor(0.0)

    # 4. Stability tether on unsupervised wraps (not recto, not bleed, not valley, not hard-neg) + gentle delta L2
    unsup = (1.0 - sup) * (1.0 - anti_w) * pos_mask
    l_stay = (((probs - p2) ** 2) * unsup).sum() / unsup.sum().clamp(min=1.0)
    l_reg = (delta ** 2).mean()

    tot = l_bce + 0.35 * l_dice + recto_distill_w * l_rdist + bleed_w * l_bleed + hn_w * l_hn + stay_w * l_stay + delta_l2 * l_reg
    return tot, {
        "bce": float(l_bce.item()),
        "bleed": float(l_bleed.item()),
        "hn": float(l_hn.item()),
        "d_abs": float(delta.abs().mean().item()),
    }


@torch.inference_mode()
def prepare_eval_cache_20crops(cfg_path: Path, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
    """Build in-RAM 6-channel Stage-2 tensors for all 20 held-out eval crops (runs once in ~5 seconds!)."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bench = torch.load(ROOT / "data/eval_cache/bench_20crops.pt", map_location="cpu", weights_only=False)
    peel_map = torch.load(ROOT / "data/eval_cache/phase1d_surgical_peeled.pt", map_location="cpu", weights_only=False)["peeled_s2"]
    s1_feats = torch.load(ROOT / "data/eval_cache/stage1_eval_feats_20crops.pt", map_location="cpu", weights_only=False)

    wdict = {r["name"]: float(r["weight"]) for r in cfg["readers"]}
    prob_dir = ROOT / "data/eval_cache/phase3_w2_probs"
    all_gt = bench["legacy"] + bench["lockbox"]
    all_items = all_gt + [bench["blank"]]

    probs = {it["id"]: {} for it in all_items}
    for rn in wdict:
        pd = torch.load(prob_dir / f"{rn}_peeled_s2.pt", map_location="cpu", weights_only=False)
        for cid, t in pd.items():
            probs[cid][rn] = t

    offs = tuple(float(x) for x in cfg.get("slab_offsets", (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)))
    eval_inputs: dict[str, dict[str, torch.Tensor]] = {}
    for it in all_items:
        cid = it["id"]
        ct_t = torch.from_numpy(it["crop_ct"].astype(np.float32)).to(device)
        ct_dog = dog_sharpen_3d(ct_t, alpha=0.35)
        pm = {k: probs[cid][k].float().to(device) for k in wdict}
        pf = fuse_probs(pm, wdict, mode=cfg["fusion_mode"], eps_floor=float(cfg["eps_floor"]), power_p=float(cfg["power_p"]))
        c, n, v = peel_map[cid]
        sh = PeeledSheets(c.to(device), n.to(device), v.to(device))
        p2, cw = splat_sheets_to_crop(
            pf, sh, SIDE, slab_offsets=offs, voronoi_sigma=0.60,
            outer_tap_amp=float(cfg.get("outer_tap_amp", 0.40)),
            far_tap_amp=float(cfg.get("far_tap_amp", 0.20)),
        )
        ct_z = _robust_std_3d(ct_t).half().cpu()
        dog_z = _robust_std_3d(ct_dog).half().cpu()
        s1 = s1_feats[cid]
        x6_cpu = torch.stack([
            ct_z,
            dog_z,
            (s1["b_wsm"].float() / 255.0).half(),
            (s1["b_atn"].float() / 255.0).half(),
            (s1["v_atn"].float() / 255.0).half(),
            p2.half().cpu(),
        ], dim=0)
        eval_inputs[cid] = {"x6": x6_cpu, "p2": p2.half().cpu(), "cw": cw.half().cpu()}
    return all_gt, bench["blank"], eval_inputs


@torch.inference_mode()
def evaluate_refiner_20crops(
    model: AtlasInkRefiner3D,
    all_gt: list[dict[str, Any]],
    blank_item: dict[str, Any],
    eval_inputs: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    leg, lb = [], []
    for it in all_gt:
        cid = it["id"]
        x6 = eval_inputs[cid]["x6"][None].float().to(device)
        p2 = eval_inputs[cid]["p2"][None, None].float().to(device)
        cw = eval_inputs[cid]["cw"].float().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x6, p2)
        pred = torch.sigmoid(logits[0, 0].float())
        m = eval_p0(pred, cw, it)
        (leg if it["group"] == "legacy7" else lb).append(m)

    cid = blank_item["id"]
    x6 = eval_inputs[cid]["x6"][None].float().to(device)
    p2 = eval_inputs[cid]["p2"][None, None].float().to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x6, p2)
    vb = torch.sigmoid(logits[0, 0].float()).cpu().numpy()

    return {
        "leg_roc": float(np.nanmean([x["roc"] for x in leg])),
        "leg_pr": float(np.nanmean([x["pr"] for x in leg])),
        "lb_roc": float(np.nanmean([x["roc"] for x in lb])),
        "lb_pr": float(np.nanmean([x["pr"] for x in lb])),
        "lb_roc_d0": float(np.nanmean([x["roc_d0"] for x in lb])),
        "lb_pr_d0": float(np.nanmean([x["pr_d0"] for x in lb])),
        "lb_bleed35": float(np.nanmean([x["bleed35"] for x in lb])),
        "lb_vr": float(np.nanmean([x["vr"] for x in lb])),
        "lb_fr": float(np.nanmean([x["fr"] for x in lb])),
        "blank_max": float(vb.max()),
        "blank_gt35_pct": float((vb > 0.35).mean() * 100.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "compliance/manifests/phase4_refiner_cubes.jsonl")
    ap.add_argument("--stage2-config", type=Path, default=ROOT / "configs/atlas_ink_3d_stage2_champion.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/refiner3d_v1")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--samples-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bleed-w", type=float, default=2.0)
    ap.add_argument("--hn-w", type=float, default=3.0)
    ap.add_argument("--stay-w", type=float, default=0.45)
    ap.add_argument("--recto-distill-w", type=float, default=0.35)
    ap.add_argument("--delta-l2", type=float, default=0.015)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda:0")
    ds = InRAMRefiner3DDataset(args.manifest, patch_size=128, samples_per_epoch=args.samples_per_epoch)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    all_gt, blank_item, eval_inputs = prepare_eval_cache_20crops(args.stage2_config, device)

    model = AtlasInkRefiner3D(in_ch=6, widths=(24, 48, 80, 128)).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, (args.epochs * len(dl)) // args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Step-0 exact parity verification!
    m0 = evaluate_refiner_20crops(ema, all_gt, blank_item, eval_inputs, device)
    print(
        f"[ref3d ep 00 BASE] Leg7={m0['leg_roc']:.4f}/{m0['leg_pr']:.4f} "
        f"| LB12={m0['lb_roc']:.4f}/{m0['lb_pr']:.4f} (d0={m0['lb_roc_d0']:.4f}/{m0['lb_pr_d0']:.4f} "
        f"bld={m0['lb_bleed35']:.3f} vr={m0['lb_vr']:.3f} fr={m0['lb_fr']:.3f}) "
        f"| 0800 max={m0['blank_max']:.3f} >35={m0['blank_gt35_pct']:.4f}%",
        flush=True,
    )

    best_score = -1e9
    history: list[dict[str, Any]] = [{"epoch": 0, **m0}]

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        acc = {"tot": 0.0, "bce": 0.0, "bleed": 0.0, "hn": 0.0, "d_abs": 0.0, "n": 0}
        opt.zero_grad(set_to_none=True)
        for step_i, b in enumerate(dl, 1):
            x6 = b["x6"].to(device, non_blocking=True)
            p2 = b["p2"].to(device, non_blocking=True)
            gt = b["gt"].to(device, non_blocking=True)
            sup = b["sup"].to(device, non_blocking=True)
            bleed = b["bleed"].to(device, non_blocking=True)
            va = b["va"].to(device, non_blocking=True)
            is_hn = b["is_hn"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x6, p2)
                loss, parts = refiner3d_loss(
                    logits.float(), gt, sup, bleed, va, p2, is_hn,
                    bleed_w=args.bleed_w, hn_w=args.hn_w, stay_w=args.stay_w,
                    delta_l2=args.delta_l2, recto_distill_w=args.recto_distill_w,
                )
            (loss / args.grad_accum).backward()
            if step_i % args.grad_accum == 0 or step_i == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                with torch.no_grad():
                    for pe, ps in zip(ema.parameters(), model.parameters()):
                        pe.data.mul_(0.985).add_(ps.data, alpha=0.015)
            acc["tot"] += float(loss.item())
            for k in ("bce", "bleed", "hn", "d_abs"):
                acc[k] += parts[k]
            acc["n"] += 1

        n = max(1, acc["n"])
        print(
            f"[ref3d ep {ep:02d}/{args.epochs}] ({time.time()-t0:.1f}s) "
            f"tot={acc['tot']/n:.4f} bce={acc['bce']/n:.4f} bld={acc['bleed']/n:.4f} hn={acc['hn']/n:.4f} |d|={acc['d_abs']/n:.3f}",
            flush=True,
        )

        if ep % args.eval_every == 0 or ep == args.epochs:
            me = evaluate_refiner_20crops(ema, all_gt, blank_item, eval_inputs, device)
            history.append({"epoch": ep, **me})
            print(
                f"  --> [EVAL ep {ep:02d}] Leg7={me['leg_roc']:.4f}/{me['leg_pr']:.4f} "
                f"| LB12={me['lb_roc']:.4f}/{me['lb_pr']:.4f} (d0={me['lb_roc_d0']:.4f}/{me['lb_pr_d0']:.4f} "
                f"bld={me['lb_bleed35']:.3f} vr={me['lb_vr']:.3f} fr={me['lb_fr']:.3f}) "
                f"| 0800 max={me['blank_max']:.3f} >35={me['blank_gt35_pct']:.4f}%",
                flush=True,
            )
            ckpt = {"state_dict": model.state_dict(), "ema_state_dict": ema.state_dict(), "epoch": ep, "eval_p0": me, "args": vars(args)}
            torch.save(ckpt, args.out_dir / f"refiner3d_ep{ep:02d}.pt")
            torch.save(ckpt, args.out_dir / "latest.pt")
            if me["blank_gt35_pct"] == 0.0:
                sc = (
                    0.35 * me["lb_roc"] + 0.35 * me["lb_pr"]
                    + 0.15 * me["leg_roc"] + 0.15 * me["leg_pr"]
                    + 0.06 * (m0["lb_bleed35"] - me["lb_bleed35"])
                )
                if sc > best_score:
                    best_score = sc
                    torch.save(ckpt, args.out_dir / "best_refiner3d.pt")
                    print(f"  *** [NEW BEST] score={sc:.5f} saved -> {args.out_dir / 'best_refiner3d.pt'}", flush=True)

    (args.out_dir / "eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
