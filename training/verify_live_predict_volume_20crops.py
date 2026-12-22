"""Live Zero-Cache End-to-End 20-Crop `eval_p0` Verification of Standalone `AtlasInk3DPredictor`
after fixing WSM-v2 tile phase orientation & overlap median phase stitching in `sheet_ops.py`."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "baselines/vesuvius-3d-ink/src"))
sys.path.append(str(ROOT / "baselines/vesuvius-3d-ink/scripts"))

from atlas_ink_3d.sheet_ops import _sample_trilinear_3d
from predict_volume import AtlasInk3DPredictor, SIDE
from scripts.phase3_grand_eval_4090 import eval_p0


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0")
    cfg = json.loads((ROOT / "configs/atlas_ink_3d_v1_final.json").read_text(encoding="utf-8"))
    predictor = AtlasInk3DPredictor(cfg, device=dev)
    bench = torch.load(ROOT / "data/eval_cache/bench_20crops.pt", map_location="cpu", weights_only=False)

    all_gt = bench["legacy"] + bench["lockbox"]
    blank_item = bench["blank"]

    leg, lb, per_crop = [], [], []
    preds_for_board: dict[str, np.ndarray] = {}
    board_ids = {
        bench["legacy"][0]["id"], bench["legacy"][2]["id"], bench["legacy"][3]["id"],
        bench["legacy"][4]["id"], bench["legacy"][5]["id"],
        bench["lockbox"][0]["id"], bench["lockbox"][6]["id"], blank_item["id"],
    }

    for idx, it in enumerate(all_gt, 1):
        cid = it["id"]
        crop = it["crop_ct"].astype(np.float32)
        origin = it["origin"].astype(np.float32)
        umb = bench["umbilici"].get(it["scroll"])
        pred_3d = predictor.predict_single_crop_256(crop, origin, umb_zyx=umb)
        if cid in board_ids:
            preds_for_board[cid] = pred_3d
        pt = torch.from_numpy(pred_3d).to(dev)
        cw = (pt > 0.0).float()
        m = eval_p0(pt, cw, it)
        per_crop.append({"id": cid, "group": it["group"], "scroll": it["scroll"], **m})
        (leg if it["group"] == "legacy7" else lb).append(m)
        print(
            f"  [{idx:2d}/19] {cid:22s} | ROC={m['roc']:.4f} PR={m['pr']:.4f} "
            f"| d0={m['roc_d0']:.4f}/{m['pr_d0']:.4f} bld={m['bleed35']:.3f} | pred_max={pred_3d.max():.3f}",
            flush=True,
        )

    # Blank control
    cb = blank_item["crop_ct"].astype(np.float32)
    pb = predictor.predict_single_crop_256(cb, blank_item["origin"].astype(np.float32), umb_zyx=bench["umbilici"].get(blank_item["scroll"]))
    preds_for_board[blank_item["id"]] = pb

    summary = {
        "leg_roc": float(np.nanmean([x["roc"] for x in leg])),
        "leg_pr": float(np.nanmean([x["pr"] for x in leg])),
        "leg_bleed35": float(np.nanmean([x["bleed35"] for x in leg])),
        "lb_roc": float(np.nanmean([x["roc"] for x in lb])),
        "lb_pr": float(np.nanmean([x["pr"] for x in lb])),
        "lb_roc_d0": float(np.nanmean([x["roc_d0"] for x in lb])),
        "lb_pr_d0": float(np.nanmean([x["pr_d0"] for x in lb])),
        "lb_bleed35": float(np.nanmean([x["bleed35"] for x in lb])),
        "lb_vr": float(np.nanmean([x["vr"] for x in lb])),
        "lb_fr": float(np.nanmean([x["fr"] for x in lb])),
        "blank_max": float(pb.max()),
        "blank_gt35_pct": float((pb > 0.35).mean() * 100.0),
    }
    print(f"\n=== LIVE ZERO-CACHE STANDALONE predict_volume.py 20-CROP RESULTS ({time.time()-t0:.1f}s) ===", flush=True)
    print(
        f"  Legacy 7-Seg : ROC={summary['leg_roc']:.4f} PR={summary['leg_pr']:.4f} bleed35={summary['leg_bleed35']:.3f}\n"
        f"  Lockbox 12   : ROC={summary['lb_roc']:.4f} PR={summary['lb_pr']:.4f} | d0={summary['lb_roc_d0']:.4f}/{summary['lb_pr_d0']:.4f} "
        f"| bleed35={summary['lb_bleed35']:.3f} vr={summary['lb_vr']:.3f} fr={summary['lb_fr']:.3f}\n"
        f"  PHerc0800 blk: max={summary['blank_max']:.3f} >0.35={summary['blank_gt35_pct']:.4f}%",
        flush=True,
    )

    out_rep = ROOT / "eval/live_standalone_20crop_report.json"
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps({"summary": summary, "per_crop": per_crop}, indent=2), encoding="utf-8")

    # Re-render crystal-clear Held-Out GT & Blank Proof Board from these exact live predictions!
    fig_crops = [
        bench["legacy"][0], bench["legacy"][2], bench["legacy"][3],
        bench["legacy"][4], bench["legacy"][5],
        bench["lockbox"][0], bench["lockbox"][6], blank_item,
    ]
    fig, axes = plt.subplots(len(fig_crops), 4, figsize=(16, 3.6 * len(fig_crops)), dpi=140)
    for idx, it in enumerate(fig_crops):
        cid = it["id"]
        crop = it["crop_ct"].astype(np.float32)
        origin = it["origin"].astype(np.float32)
        pred_3d = preds_for_board[cid]
        mid_x = SIDE // 2
        ct_xz = crop[:, :, mid_x]
        ink_xz = pred_3d[:, :, mid_x]
        axes[idx, 0].imshow(ct_xz, cmap="gray", vmin=np.percentile(ct_xz, 2), vmax=np.percentile(ct_xz, 98))
        axes[idx, 0].imshow(np.ma.masked_where(ink_xz < 0.25, ink_xz), cmap="hot", alpha=0.82, vmin=0.2, vmax=1.0)
        axes[idx, 0].set_title(f"{cid}\n3D Cross-Section (ZY@X=128)", fontsize=9)
        axes[idx, 0].axis("off")

        if it["group"] != "blank":
            rel = (it["zyx"] - origin[None, None, :]).astype(np.float32)
            nrm = it["nrm"].astype(np.float32)
            val = it["val"].astype(bool)
            in_c = val & (rel[..., 0] >= 4) & (rel[..., 0] < SIDE - 4) & (rel[..., 1] >= 4) & (rel[..., 1] < SIDE - 4) & (rel[..., 2] >= 4) & (rel[..., 2] < SIDE - 4)
            p_t = torch.from_numpy(pred_3d)
            r_t = torch.from_numpy(rel)
            n_t = torch.from_numpy(nrm)
            p_recto = (sum(_sample_trilinear_3d(p_t, r_t + float(d) * n_t) for d in (-1.0, 0.0, 1.0)) / 3.0).numpy() * in_c
            p_bleed = (0.5 * (_sample_trilinear_3d(p_t, r_t - 4.0 * n_t) + _sample_trilinear_3d(p_t, r_t + 4.0 * n_t))).numpy() * in_c
            gt_i = it["gt_ink"].astype(np.float32) * in_c
            ys, xs = np.where(in_c)
            if len(ys) > 0:
                r0, r1 = max(0, int(ys.min()) - 4), min(in_c.shape[0], int(ys.max()) + 5)
                c0, c1 = max(0, int(xs.min()) - 4), min(in_c.shape[1], int(xs.max()) + 5)
                gt_v, pr_v, pb_v = gt_i[r0:r1, c0:c1], p_recto[r0:r1, c0:c1], p_bleed[r0:r1, c0:c1]
            else:
                gt_v, pr_v, pb_v = gt_i, p_recto, p_bleed
            m_row = next(r for r in per_crop if r["id"] == cid)
            axes[idx, 1].imshow(gt_v, cmap="magma", vmin=0, vmax=1)
            axes[idx, 1].set_title("Human Ground Truth Ink", fontsize=9)
            axes[idx, 1].axis("off")
            axes[idx, 2].imshow(pr_v, cmap="magma", vmin=0, vmax=1)
            axes[idx, 2].set_title(f"AtlasInk3D Recto (±1 vox)\nROC={m_row['roc']:.3f} PR={m_row['pr']:.3f} max={pr_v.max():.2f}", fontsize=9)
            axes[idx, 2].axis("off")
            axes[idx, 3].imshow(pb_v, cmap="magma", vmin=0, vmax=1)
            axes[idx, 3].set_title(f"Off-Sheet Bleed (±4 vox)\nmax={pb_v.max():.2f}", fontsize=9)
            axes[idx, 3].axis("off")
        else:
            axes[idx, 1].imshow(crop[SIDE // 2], cmap="gray")
            axes[idx, 1].set_title("Blank Scroll CT (Z=128)", fontsize=9)
            axes[idx, 1].axis("off")
            axes[idx, 2].imshow(pred_3d.max(axis=0), cmap="magma", vmin=0, vmax=1)
            axes[idx, 2].set_title(f"Blank MIP-Z\nmax={pred_3d.max():.3f} >35={(pred_3d>0.35).mean()*100:.4f}%", fontsize=9)
            axes[idx, 2].axis("off")
            axes[idx, 3].imshow(pred_3d.max(axis=1), cmap="magma", vmin=0, vmax=1)
            axes[idx, 3].set_title("Blank MIP-Y (Zero FP Check)", fontsize=9)
            axes[idx, 3].axis("off")

    plt.tight_layout()
    board_p = ROOT / "eval/multiscroll_proof_boards/heldout_gt_and_blank_proof_board.png"
    board_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(board_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Updated live proof board -> {board_p}", flush=True)


if __name__ == "__main__":
    main()
