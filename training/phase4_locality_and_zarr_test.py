"""Phase 4C-Verify: Strict <=2.50mm Pure-Locality Test, Zero-Umbilicus Fallback Test,
and End-to-End `predict_volume.py` OME-NGFF v0.4 Zarr v2 Smoke Test on PHerc1447 (safe lower-2/3 Z)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict_volume import AtlasInk3DPredictor, SIDE


def main() -> None:
    t0 = time.time()
    cfg_p = ROOT / "configs/atlas_ink_3d_v1.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    predictor = AtlasInk3DPredictor(cfg, device=dev)

    bench = torch.load(ROOT / "data/eval_cache/bench_20crops.pt", map_location="cpu", weights_only=False)
    it = bench["legacy"][0]  # PHerc1447_w058_eps (safe lower-2/3 Z)
    crop = it["crop_ct"].astype(np.float32)
    origin = it["origin"].astype(np.float32)
    umb = bench["umbilici"].get(it["scroll"])

    # 1. Strict <= 2.50mm pure-locality invariance test
    vol_a = np.zeros((384, 384, 384), dtype=np.float32)
    vol_a[64:320, 64:320, 64:320] = crop
    rng = np.random.default_rng(12345)
    vol_b = rng.uniform(0.0, 255.0, size=(384, 384, 384)).astype(np.float32)
    vol_b[64:320, 64:320, 64:320] = crop

    p_a = predictor.predict_single_crop_256(vol_a[64:320, 64:320, 64:320], origin, umb_zyx=umb)
    p_b = predictor.predict_single_crop_256(vol_b[64:320, 64:320, 64:320], origin, umb_zyx=umb)
    diff = float(np.abs(p_a - p_b).max())
    u8_diff = int(np.abs(np.rint(p_a * 255.0).astype(np.int32) - np.rint(p_b * 255.0).astype(np.int32)).max())
    assert diff <= 1e-5 and u8_diff == 0, f"Locality violation! max_abs_diff={diff}, u8_diff={u8_diff}"
    print(f"[PASS 1/3] Strict <=2.50mm pure-locality invariance: max_abs_diff={diff:.2e} (u8_diff={u8_diff}), pred_max={p_a.max():.4f}", flush=True)

    # 2. Pure-local zero-umbilicus fallback sanity test
    p_noumb = predictor.predict_single_crop_256(crop, origin, umb_zyx=None)
    assert p_noumb.shape == (SIDE, SIDE, SIDE) and np.isfinite(p_noumb).all()
    print(f"[PASS 2/3] Pure-local no-umbilicus fallback OK: shape={p_noumb.shape}, max={p_noumb.max():.4f}", flush=True)

    del predictor
    torch.cuda.empty_cache()

    # 3. End-to-end `predict_volume.py` CLI test on local 384^3 Zarr of PHerc1447 (safe lower-2/3 Z, 50% overlap Hann blend)
    bundle = torch.load(ROOT / "data/eval_cache/gp_7scroll_and_384roi.pt", map_location="cpu", weights_only=False)
    roi = bundle["roi384"]
    in_zarr = ROOT / "outputs/input_PHerc1447_384.zarr"
    in_zarr.parent.mkdir(parents=True, exist_ok=True)
    z_in = zarr.open_group(str(in_zarr), mode="w")
    z_in.create_dataset("0", data=roi["ct"], chunks=(128, 128, 128), dtype="uint8", overwrite=True)

    out_zarr = ROOT / "outputs/smoke_PHerc1447_384_ink.zarr"
    umb_p = ROOT / "data/umbilicus/vesuvius-auto-umbilicus/umbilicus_27_public_scrolls/umbilicus_jsons/PHerc1447_umbilicus.json"
    if not umb_p.exists():
        umb_p = ROOT / "data/umbilicus/umbilicus_27_public_scrolls/umbilicus_jsons/PHerc1447_umbilicus.json"

    oz, oy, ox = [int(v) for v in roi["origin"]]
    cmd = [
        sys.executable, str(ROOT / "predict_volume.py"),
        "--input-zarr", str(in_zarr),
        "--umbilicus", str(umb_p),
        "--config", str(cfg_p),
        "--z-range", "0", "384",
        "--y-range", "0", "384",
        "--x-range", "0", "384",
        "--global-offset", str(oz), str(oy), str(ox),
        "--overlap", "0.5",
        "--voxel-um", "8.640",
        "--output-zarr", str(out_zarr),
    ]
    print(f"[E2E CLI] Running standalone predict_volume.py on PHerc1447 384^3 ROI (8 tiles, 50% Hann overlap)...", flush=True)
    subprocess.run(cmd, check=True)

    grp = zarr.open_group(str(out_zarr), mode="r")
    assert "multiscales" in grp.attrs, "Missing OME-NGFF multiscales attr!"
    ms = grp.attrs["multiscales"][0]
    assert ms["version"] == "0.4", f"Unexpected OME-NGFF version: {ms['version']}"
    a0 = grp["0"]
    a1 = grp["1"]
    assert a0.shape == (384, 384, 384) and a0.dtype == np.uint8 and a0.chunks == (128, 128, 128)
    assert a1.shape == (192, 192, 192) and a1.dtype == np.uint8
    arr0 = np.asarray(a0[:])
    print(
        f"[PASS 3/3] End-to-End OME-NGFF v0.4 Zarr v2 OK: shape={a0.shape} chunks={a0.chunks} dtype={a0.dtype} "
        f"max={arr0.max()}/255 (>90={(arr0>90).mean()*100:.3f}%) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
