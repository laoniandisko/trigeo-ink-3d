"""Unified Official Leaderboard Evaluator for TriGeoInk3D (v2 / v2+r7 / v3 Dual-Physics + Fiber-Polarity):
1. PHerc0841 (ScrollPrize/villa PR #2877, 60,213 points across 3 segments) — exact tie-aware AUC & 128-stride Gaussian grid!
2. PHerc0846A (HercUeNet / ToukoUrsin, 7 sheets, 280,000 points, 100% zero-shot compressed scroll) — exact at_surface, max, FPR@80!
Runs in parallel across all 8x RTX 4090 GPUs (~2-4 min per full benchmark!).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict_volume import AtlasInk3DPredictor


def tie_auc(p: np.ndarray, n: np.ndarray) -> float:
    r = rankdata(np.concatenate([p, n]).astype(np.float64))
    return float((r[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def load_umb_zyx(path: Path) -> np.ndarray:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cp = raw["control_points"]
    pts = []
    for c in cp:
        if isinstance(c, dict):
            pts.append([float(c["z"]), float(c["y"]), float(c["x"])])
        else:
            pts.append([float(c[2]), float(c[1]), float(c[0])])
    arr = np.asarray(pts, dtype=np.float32)
    return arr[np.argsort(arr[:, 0])]


@torch.inference_mode()
def predict_crop_wrapper(
    engine: AtlasInk3DPredictor,
    crop_u8: np.ndarray,
    origin_zyx: np.ndarray,
    umb_zyx: np.ndarray,
    *,
    ssr_ckpt: str | None = None,
    ssr_blend: float = 0.0,
) -> np.ndarray:
    ct_f = crop_u8.astype(np.float32)
    if (crop_u8 > 0).mean() < 0.05:
        return np.zeros((256, 256, 256), dtype=np.float32)
    if ssr_ckpt is None or ssr_blend <= 0.0:
        return engine.predict_single_crop_256(ct_f, origin_zyx, umb_zyx=umb_zyx)

    # Optional legacy v2 SSR override (only used when engine != "v3")
    from atlas_ink_3d.models.ssr_restorer import load_upscaler
    from atlas_ink_3d.v3_engine import ssr_deconv_crop_256

    ssr_m, _ = load_upscaler(ssr_ckpt, device=engine.device)
    ct_ssr_t, _ = ssr_deconv_crop_256(ct_f, ssr_m, engine.device, tile=132, overlap=8, dog_alpha=0.0)
    ct_ssr = ct_ssr_t.cpu().numpy()

    if ssr_blend >= 0.999:
        return engine.predict_single_crop_256(ct_f, origin_zyx, umb_zyx=umb_zyx, ct_read_override=ct_ssr)
    p_nat = engine.predict_single_crop_256(ct_f, origin_zyx, umb_zyx=umb_zyx)
    p_ssr = engine.predict_single_crop_256(ct_f, origin_zyx, umb_zyx=umb_zyx, ct_read_override=ct_ssr)
    return (1.0 - ssr_blend) * p_nat + ssr_blend * p_ssr


def run_worker(args) -> None:
    dev = torch.device("cuda:0")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.engine == "v3":
        from atlas_ink_3d.v3_engine import TriGeoInk3Dv3Predictor
        if args.ssr_ckpt:
            cfg["ssr_ckpt"] = args.ssr_ckpt
        cfg["auto_orient_polarity"] = bool(args.auto_orient)
        engine = TriGeoInk3Dv3Predictor(cfg, device=dev)
    else:
        engine = AtlasInk3DPredictor(cfg, device=dev, mode_override=args.mode)
    umb = load_umb_zyx(Path(args.umb))
    bench_dir = Path(args.bench_dir)
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    all_crops = [tuple(c) for c in manifest["all_crops"]]
    mine = [c for i, c in enumerate(all_crops) if i % args.n_workers == args.worker_id]

    out_crops = Path(args.out_dir) / "pred_crops_f16"
    out_crops.mkdir(parents=True, exist_ok=True)
    diag_rows = []
    t0 = time.time()
    for idx, st in enumerate(mine, 1):
        out_fn = out_crops / f"p_{st[0]}_{st[1]}_{st[2]}.npy"
        if out_fn.exists() and out_fn.stat().st_size == 256**3 * 2 + 128:
            continue
        crop_u8 = np.load(bench_dir / "crops_u8" / f"c_{st[0]}_{st[1]}_{st[2]}.npy")
        if args.engine == "v3":
            pred = engine.predict_single_crop_256(crop_u8.astype(np.float32), np.asarray(st, dtype=np.float32), umb_zyx=umb)
            diag = getattr(engine, "last_diag", {})
            diag_rows.append({"st": list(st), **diag})
        else:
            pred = predict_crop_wrapper(
                engine,
                crop_u8,
                np.asarray(st, dtype=np.float32),
                umb,
                ssr_ckpt=args.ssr_ckpt or None,
                ssr_blend=float(args.ssr_blend),
            )
        np.save(out_fn, pred.astype(np.float16))
        if idx % 5 == 0 or idx == len(mine):
            n_fl = sum(1 for r in diag_rows if r.get("flipped"))
            n_sh = sum(int(r.get("n_sheet_flips", 0)) for r in diag_rows)
            print(f"  [GPU{args.worker_id}] {idx:3d}/{len(mine)} crops ({time.time()-t0:.1f}s) flips={n_fl} sheet_flips={n_sh} last={st}", flush=True)
    if diag_rows:
        (Path(args.out_dir) / f"worker_diag_{args.worker_id}.json").write_text(json.dumps(diag_rows, indent=2), encoding="utf-8")


@torch.inference_mode()
def score_0841(bench_dir: Path, pred_dir: Path, out_json: Path, tag: str) -> None:
    dev = torch.device("cuda:0")
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    pts_npz = np.load(bench_dir / "points_0841.npz")
    p = 256
    sig = 0.1875
    OFF = list(range(-4, 5))
    g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * sig)) ** 2)
    win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
    one = torch.ones((p, p, p), device=dev)
    OF = torch.tensor(OFF, device=dev).float()

    res = {}
    for seg in manifest["segments"]:
        P = pts_npz[f"{seg}__P"]
        n = pts_npz[f"{seg}__n"]
        y = pts_npz[f"{seg}__y"].astype(bool)
        Tt = torch.as_tensor(P, dtype=torch.float32, device=dev)
        N = torch.as_tensor(n, dtype=torch.float32, device=dev)
        acc = torch.zeros((9, len(P)), device=dev)
        ws = torch.zeros_like(acc)
        for st in manifest["seg_crops"][seg]:
            fn = pred_dir / f"p_{st[0]}_{st[1]}_{st[2]}.npy"
            if not fn.exists():
                continue
            v = torch.from_numpy(np.load(fn).astype(np.float32)).to(dev)
            if v.max().item() <= 0.0:
                continue
            s0 = torch.tensor(st, device=dev).float()
            rel = Tt[None] + OF[:, None, None] * N[None] - s0
            ins = ((rel >= 0) & (rel <= p - 1)).all(-1)
            q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]
            sm = F.grid_sample(torch.stack([v, win, one])[None], q, mode="bilinear", align_corners=False)[0, :, 0]
            w = sm[1] * ins
            acc += sm[0] * w
            ws += sm[2] * w
        f = (acc / ws.clamp_min(1e-9)).cpu().numpy()
        f[ws.cpu().numpy() <= 1e-6] = np.nan
        ok = np.isfinite(f).all(0)
        g_ = f[:, ok]
        yy = y[ok]
        A = lambda s: round(tie_auc(s[yy], s[~yy]), 4)
        res[seg] = dict(
            points=int(ok.sum()),
            at_point=A(g_[4]),
            band_max=A(g_.max(0)),
            mean2=A(g_[2:7].mean(0)),
            mean3=A(g_[1:8].mean(0)),
            per_offset=[A(vv) for vv in g_],
        )
    res["mean_of_segments"] = {
        k: round(float(np.mean([res[s][k] for s in manifest["segments"]])), 4)
        for k in ("at_point", "band_max", "mean2", "mean3")
    }
    res["mean_of_segments"]["points"] = sum(res[s]["points"] for s in manifest["segments"])
    res["tag"] = tag
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== PHerc0841 (villa#2877) RESULT [{tag}] ===", flush=True)
    print(json.dumps(res["mean_of_segments"], indent=2), flush=True)
    for seg in manifest["segments"]:
        print(f"  {seg[:22]:22s}: at_point={res[seg]['at_point']:.4f} band_max={res[seg]['band_max']:.4f} mean2={res[seg]['mean2']:.4f} pts={res[seg]['points']}", flush=True)


@torch.inference_mode()
def score_0846a(bench_dir: Path, pred_dir: Path, out_json: Path, tag: str) -> None:
    dev = torch.device("cuda:0")
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    p = 256
    sig = 0.1875
    OFF = list(range(-4, 5))
    g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * sig)) ** 2)
    win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
    one = torch.ones((p, p, p), device=dev)
    OF = torch.tensor(OFF, device=dev).float()

    sheets = {}
    for nm, sts in sorted(manifest["sheet_crops"].items()):
        b = np.load(bench_dir / "points" / f"{nm}.npz")
        P = torch.as_tensor(b["zyx"], dtype=torch.float32, device=dev)
        N = torch.as_tensor(b["n"], dtype=torch.float32, device=dev)
        y = b["ink"].astype(bool)
        t = b["tile"]
        acc = torch.zeros((9, len(P)), device=dev)
        ws = torch.zeros_like(acc)
        for st in sts:
            fn = pred_dir / f"p_{st[0]}_{st[1]}_{st[2]}.npy"
            if not fn.exists():
                continue
            v = torch.from_numpy(np.load(fn).astype(np.float32)).to(dev)
            if v.max().item() <= 0.0:
                continue
            s0 = torch.tensor(st, device=dev).float()
            rel = P[None] + OF[:, None, None] * N[None] - s0
            ins = ((rel >= 0) & (rel <= p - 1)).all(-1)
            q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]
            sm = F.grid_sample(torch.stack([v, win, one])[None], q, mode="bilinear", align_corners=False)[0, :, 0]
            w = sm[1] * ins
            acc += sm[0] * w
            ws += sm[2] * w
        f = (acc / ws.clamp_min(1e-9)).cpu().numpy()
        f[ws.cpu().numpy() <= 1e-6] = np.nan
        ok = np.isfinite(f).all(0)
        f, yy, tt = f[:, ok], y[ok], t[ok]
        c = f[4]
        th = np.quantile(c[yy], 0.2)
        sheets[nm] = dict(
            points=int(len(yy)),
            at_surface=round(tie_auc(c[yy], c[~yy]), 4),
            maximum=round(tie_auc(f.max(0)[yy], f.max(0)[~yy]), 4),
            blank_called_ink_at_80=round(float((c[~yy] >= th).mean()), 4),
            tiles=[round(tie_auc(c[(tt == k) & yy], c[(tt == k) & ~yy]), 3) for k in np.unique(tt)],
        )
        print(f"  {nm}: at_surf={sheets[nm]['at_surface']:.4f} max={sheets[nm]['maximum']:.4f} fpr80={sheets[nm]['blank_called_ink_at_80']:.4f} tiles={sheets[nm]['tiles']}", flush=True)
    mean_d = {
        k: round(float(np.mean([v[k] for v in sheets.values()])), 4)
        for k in ("at_surface", "maximum", "blank_called_ink_at_80")
    }
    res = {"tag": tag, "mean": mean_d, "sheets": sheets}
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== PHerc0846A (7-Sheet Zero-Shot Compressed) RESULT [{tag}] ===", flush=True)
    print(json.dumps(mean_d, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["0841", "0846a"], required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--umb", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/trigeo_ink_3d_v3.json"))
    ap.add_argument("--engine", choices=["v2", "v3"], default="v3")
    ap.add_argument("--auto-orient", type=int, default=1)
    ap.add_argument("--mode", default="trigeo")
    ap.add_argument("--ssr-ckpt", default="")
    ap.add_argument("--ssr-blend", type=float, default=0.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="trigeo_v2")
    ap.add_argument("--gpu-ids", default="")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--worker-id", type=int, default=-1)
    args = ap.parse_args()

    if args.worker_id >= 0:
        run_worker(args)
        return

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [x.strip() for x in args.gpu_ids.split(",") if x.strip()] if args.gpu_ids else [str(g) for g in range(args.n_workers)]
    n_w = len(gpu_list)
    procs = []
    for wi, g_id in enumerate(gpu_list):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = g_id
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        cmd = [
            sys.executable, __file__,
            "--bench", args.bench,
            "--bench-dir", args.bench_dir,
            "--umb", args.umb,
            "--config", args.config,
            "--engine", args.engine,
            "--auto-orient", str(args.auto_orient),
            "--mode", args.mode,
            "--ssr-ckpt", args.ssr_ckpt,
            "--ssr-blend", str(args.ssr_blend),
            "--out-dir", args.out_dir,
            "--tag", args.tag,
            "--n-workers", str(n_w),
            "--worker-id", str(wi),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("Eval worker failed")

    pred_dir = out_dir / "pred_crops_f16"
    if args.bench == "0841":
        score_0841(Path(args.bench_dir), pred_dir, out_dir / "result_0841.json", args.tag)
    else:
        score_0846a(Path(args.bench_dir), pred_dir, out_dir / "result_0846a.json", args.tag)
    print(f"[TOTAL ELAPSED] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
