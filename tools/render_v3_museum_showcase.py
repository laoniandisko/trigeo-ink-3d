"""Museum-grade Papyrus Plate & Obsidian Dark-Studio Cinema Flyover Renderer for TriGeoInk3D v3.

Samples any `.tifxyz` surface directly from local `crops_u8` (CT) + `Open3DInk_*_v3_MIT.zarr` (3D ink)
with ZERO S3 network dependency, producing:
  1. Warm aged-papyrus + carbon-charcoal museum plates with accurate physical 1 cm scale bar.
  2. Clean archival side-by-side comparison diptychs (Raw CT vs TriGeoInk3D v3, or Auto-Orient OFF vs ON).
  3. Obsidian dark-studio (#07080A) macro-to-micro cinema flyover MP4 (< 6.5 MB, H.264 yuv420p) + 4 QA keyframes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from trigeo_render import _load_font, add_museum_scale_bar, render_papyrus_parchment
from render_cinema_flyover import render_cinema_video


def sample_tifxyz_from_crops_and_zarr(
    tifxyz_dir: Path,
    crops_u8_dir: Path,
    manifest_path: Path,
    ink_zarr_path: Path,
    *,
    downsample: int = 2,
    ink_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample 2D CT + 2D TriGeoInk3D v3 ink onto a `.tifxyz` surface strictly from local files."""
    meta = json.loads((tifxyz_dir / "meta.json").read_text(encoding="utf-8"))
    sc = float(meta.get("scale", [1.0])[0])
    X = tifffile.imread(str(tifxyz_dir / "x.tif")).astype(np.float64)
    Y = tifffile.imread(str(tifxyz_dir / "y.tif")).astype(np.float64)
    Z = tifffile.imread(str(tifxyz_dir / "z.tif")).astype(np.float64)
    valid = (X != -1) & (Z > 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    xyz = np.stack([X, Y, Z], axis=-1)
    xyz[~valid] = np.nan

    n_xyz = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        n_xyz = n_xyz / np.linalg.norm(n_xyz, axis=-1, keepdims=True)

    H_full = int(round(X.shape[0] / sc))
    W_full = int(round(X.shape[1] / sc))
    H_out = max(16, H_full // downsample)
    W_out = max(16, W_full // downsample)

    gy = np.linspace(0.0, X.shape[0] - 1.0, H_out, dtype=np.float64)
    gx = np.linspace(0.0, X.shape[1] - 1.0, W_out, dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")

    def _bil(arr):
        return map_coordinates(np.nan_to_num(arr, nan=0.0), [yy, xx], order=1, mode="nearest")

    val_out = map_coordinates(valid.astype(np.float32), [yy, xx], order=1, mode="constant", cval=0.0) > 0.95
    pz, py, px = _bil(Z), _bil(Y), _bil(X)
    nz, ny, nx = _bil(n_xyz[..., 2]), _bil(n_xyz[..., 1]), _bil(n_xyz[..., 0])
    nn = np.sqrt(nz * nz + ny * ny + nx * nx) + 1e-6
    nz, ny, nx = nz / nn, ny / nn, nx / nn
    zyx = np.stack([pz, py, px], axis=-1)
    nrm = np.stack([nz, ny, nx], axis=-1)

    # 1. Sample 3D Ink from Open3DInk Zarr (handles world translation automatically!)
    g = zarr.open(str(ink_zarr_path), mode="r")
    ink_orig = np.asarray(g.attrs.get("trigeo_v3_origin_zyx", [0.0, 0.0, 0.0]), dtype=np.float64)
    ink_arr = g["0"] if hasattr(g, "keys") and "0" in g else g
    zyx_loc = zyx - ink_orig
    lo = np.maximum(np.floor(zyx_loc[val_out].min(0)).astype(int) - 6, 0)
    hi = np.minimum(np.ceil(zyx_loc[val_out].max(0)).astype(int) + 7, np.array(ink_arr.shape))
    ink_blk = np.asarray(ink_arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32) / 255.0

    ink_acc = np.zeros((H_out, W_out), dtype=np.float32)
    for k in ink_offsets:
        q = (zyx + float(k) * nrm - ink_orig) - lo
        v_k = map_coordinates(ink_blk, [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="constant", cval=0.0)
        ink_acc = np.maximum(ink_acc, v_k)

    # 2. Sample raw CT directly from local overlapping 256^3 crops_u8
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    ct_acc = np.zeros((H_out, W_out), dtype=np.float32)
    ct_wgt = np.zeros((H_out, W_out), dtype=np.float32)
    z_min, z_max = float(pz[val_out].min()), float(pz[val_out].max())
    y_min, y_max = float(py[val_out].min()), float(py[val_out].max())
    x_min, x_max = float(px[val_out].min()), float(px[val_out].max())
    for st in man["all_crops"]:
        cz, cy, cx = int(st[0]), int(st[1]), int(st[2])
        if cz + 256 < z_min or cz > z_max or cy + 256 < y_min or cy > y_max or cx + 256 < x_min or cx > x_max:
            continue
        ins = val_out & (pz >= cz + 1) & (pz <= cz + 254) & (py >= cy + 1) & (py <= cy + 254) & (px >= cx + 1) & (px <= cx + 254)
        if not ins.any():
            continue
        fn = crops_u8_dir / f"c_{cz}_{cy}_{cx}.npy"
        if not fn.exists():
            continue
        vol = np.load(fn).astype(np.float32)
        ys_i, xs_i = np.where(ins)
        pts_i = zyx[ys_i, xs_i] - np.array([cz, cy, cx], dtype=np.float64)
        # Prefer interior of crop (Gaussian-like distance from boundary)
        d_edge = np.minimum(pts_i, 255.0 - pts_i).min(axis=-1).clip(min=1.0)
        v_ct = np.zeros(len(ys_i), dtype=np.float32)
        for k in (-1, 0, 1):
            qk = pts_i + float(k) * nrm[ys_i, xs_i]
            v_ct += map_coordinates(vol, [qk[:, 0], qk[:, 1], qk[:, 2]], order=1, mode="nearest") / 3.0
        ct_acc[ys_i, xs_i] += v_ct * d_edge
        ct_wgt[ys_i, xs_i] += d_edge

    valid_both = val_out & (ct_wgt > 1e-3)
    ct_2d = np.where(valid_both, ct_acc / np.maximum(ct_wgt, 1e-3), 0.0)
    # Trim empty margins cleanly
    ys_v, xs_v = np.where(valid_both)
    if len(ys_v) > 0:
        pad = 16
        y0, y1 = max(0, int(ys_v.min()) - pad), min(H_out, int(ys_v.max()) + pad)
        x0, x1 = max(0, int(xs_v.min()) - pad), min(W_out, int(xs_v.max()) + pad)
        ct_2d = ct_2d[y0:y1, x0:x1]
        ink_acc = ink_acc[y0:y1, x0:x1]
        valid_both = valid_both[y0:y1, x0:x1]
    return ct_2d, ink_acc, valid_both, float(downsample)


def make_archival_diptych(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    left_title: str,
    right_title: str,
    suptitle: str,
    subtitle: str = "",
    pixel_um: float = 18.724,
    bar_cm: float = 1.0,
    out_path: Path,
) -> None:
    """Create a clean, warm museum-archival side-by-side diptych plate (zero clutter, serif typography)."""
    bg = (242, 238, 229)
    H, W = left_rgb.shape[:2]
    # Limit max panel width to ~1300px so output stays crisp and Discord-friendly
    scale = min(1.0, 1280.0 / max(W, 1), 1600.0 / max(H, 1))
    if scale < 0.999:
        nw, nh = max(64, int(round(W * scale))), max(64, int(round(H * scale)))
        left_rgb = cv2.resize(left_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        right_rgb = cv2.resize(right_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        pixel_um = pixel_um / scale
        H, W = nh, nw

    pad_x = 44
    gap = 36
    top_h = 112 if subtitle else 82
    lbl_h = 40
    bot_h = 44
    CW = pad_x * 2 + W * 2 + gap
    CH = top_h + lbl_h + H + bot_h

    canvas = Image.new("RGB", (CW, CH), bg)
    draw = ImageDraw.Draw(canvas)
    f_sup = _load_font(30, bold=True)
    f_sub = _load_font(18, bold=False)
    f_pan = _load_font(21, bold=False)

    ink_col = (34, 28, 22)
    mut_col = (102, 92, 78)
    draw.text((pad_x, 24), suptitle, fill=ink_col, font=f_sup)
    if subtitle:
        draw.text((pad_x, 66), subtitle, fill=mut_col, font=f_sub)

    y_lbl = top_h
    draw.text((pad_x, y_lbl), left_title, fill=ink_col, font=f_pan)
    draw.text((pad_x + W + gap, y_lbl), right_title, fill=ink_col, font=f_pan)

    y_img = top_h + lbl_h
    right_with_bar = add_museum_scale_bar(right_rgb, pixel_um=pixel_um, bar_cm=bar_cm, caption="", dark_studio=False)
    canvas.paste(Image.fromarray(left_rgb), (pad_x, y_img))
    canvas.paste(right_with_bar, (pad_x + W + gap, y_img))

    # Subtle 1px archival hairline borders around both plates
    bd = (196, 186, 168)
    draw.rectangle([pad_x - 1, y_img - 1, pad_x + W, y_img + H], outline=bd, width=1)
    draw.rectangle([pad_x + W + gap - 1, y_img - 1, pad_x + 2 * W + gap, y_img + H], outline=bd, width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[SAVED ARCHIVAL DIPTYCH] {out_path} ({CW}x{CH})", flush=True)


def extract_qa_keyframes(mp4_path: Path, out_dir: Path, fracs=(0.12, 0.35, 0.62, 0.90)) -> None:
    """Extract 4 evenly-spaced PNG keyframes from rendered MP4 for mandatory visual QA."""
    cap = cv2.VideoCapture(str(mp4_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(fracs):
        idx = min(max(0, int(round(fr * (n - 1)))), max(0, n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok:
            out_p = out_dir / f"{mp4_path.stem}_kf{i+1}.png"
            cv2.imwrite(str(out_p), bgr)
            print(f"  [QA KEYFRAME] {out_p} (frame {idx}/{n})", flush=True)
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diptych_ct_ink", "diptych_compare", "cinema"], required=True)
    ap.add_argument("--tifxyz", type=Path, required=True)
    ap.add_argument("--crops-u8", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ink-zarr", type=Path, required=True)
    ap.add_argument("--ink-zarr-alt", type=Path, default=None)
    ap.add_argument("--voxel-um", type=float, default=9.362)
    ap.add_argument("--downsample", type=int, default=2)
    ap.add_argument("--title", type=str, default="TriGeoInk3D v3")
    ap.add_argument("--subtitle", type=str, default="")
    ap.add_argument("--left-title", type=str, default="Raw X-Ray CT Papyrus Fibers")
    ap.add_argument("--right-title", type=str, default="TriGeoInk3D v3 — Zero-Mesh 3D Ink (MIT)")
    ap.add_argument("--crop-best-box", type=int, default=0, help="If >0, crop a clean square/rect high-ink valid ROI of this size (eliminates sparse-cache tile holes)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ct, ink, valid, ds = sample_tifxyz_from_crops_and_zarr(
        args.tifxyz, args.crops_u8, args.manifest, args.ink_zarr, downsample=args.downsample
    )
    px_um = args.voxel_um * ds

    def _pick_best_clean_roi(ink_arr: np.ndarray, val_arr: np.ndarray, win_h: int, win_w: int) -> tuple[int, int, int, int]:
        H, W = ink_arr.shape
        wh, ww = min(win_h, H), min(win_w, W)
        # Integral image for valid fraction and ink energy -> pick highest-ink window with >= 96% valid pixels!
        iv = cv2.integral(val_arr.astype(np.float32))
        ii = cv2.integral((np.maximum(ink_arr - 0.08, 0.0) * val_arr).astype(np.float32))
        v_sum = iv[wh:, ww:] - iv[:-wh, ww:] - iv[wh:, :-ww] + iv[:-wh, :-ww]
        i_sum = ii[wh:, ww:] - ii[:-wh, ww:] - ii[wh:, :-ww] + ii[:-wh, :-ww]
        area = float(wh * ww)
        ok = (v_sum / area) >= 0.96
        if not ok.any():
            ok = (v_sum / area) >= float((v_sum / area).max() * 0.92)
        score = np.where(ok, i_sum, -1.0)
        y0, x0 = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(y0), int(y0 + wh), int(x0), int(x0 + ww)

    if args.crop_best_box > 0:
        rh = args.crop_best_box
        rw = int(round(args.crop_best_box * 1.15))
        y0, y1, x0, x1 = _pick_best_clean_roi(ink, valid, rh, rw)
        ct, ink, valid = ct[y0:y1, x0:x1], ink[y0:y1, x0:x1], valid[y0:y1, x0:x1]
        print(f"  [CLEAN ROI] cropped y=[{y0}:{y1}] x=[{x0}:{x1}] valid={valid.mean()*100:.1f}% ink_p99={np.percentile(ink[valid],99):.3f}", flush=True)

    if args.mode == "diptych_ct_ink":
        left = render_papyrus_parchment(ct, np.zeros_like(ink), valid, ink_strength=0.0, auto_window=False)
        right = render_papyrus_parchment(ct, ink, valid, ink_gamma=1.35, ink_strength=0.93, auto_window=True)
        make_archival_diptych(
            left, right,
            left_title=args.left_title, right_title=args.right_title,
            suptitle=args.title, subtitle=args.subtitle,
            pixel_um=px_um, bar_cm=0.5 if (ct.shape[1] * px_um < 14000) else 1.0, out_path=args.out,
        )
    elif args.mode == "diptych_compare":
        assert args.ink_zarr_alt is not None
        _, ink_alt, _, _ = sample_tifxyz_from_crops_and_zarr(
            args.tifxyz, args.crops_u8, args.manifest, args.ink_zarr_alt, downsample=args.downsample
        )
        if args.crop_best_box > 0:
            ink_alt = ink_alt[y0:y1, x0:x1]
        # Use IDENTICAL calibrated ink_ceil on both sides so comparison is 100% apples-to-apples!
        v_hi = float(max(np.percentile(ink[valid], 99.6), np.percentile(ink_alt[valid], 99.6), 0.22))
        v_lo = float(max(0.065, min(np.percentile(ink[valid], 55.0), np.percentile(ink_alt[valid], 55.0)) + 0.015))
        left = render_papyrus_parchment(ct, ink_alt, valid, ink_gamma=1.35, ink_strength=0.93, ink_floor=v_lo, ink_ceil=v_hi, auto_window=False)
        right = render_papyrus_parchment(ct, ink, valid, ink_gamma=1.35, ink_strength=0.93, ink_floor=v_lo, ink_ceil=v_hi, auto_window=False)
        make_archival_diptych(
            left, right,
            left_title=args.left_title, right_title=args.right_title,
            suptitle=args.title, subtitle=args.subtitle,
            pixel_um=px_um, bar_cm=0.5 if (ct.shape[1] * px_um < 14000) else 1.0, out_path=args.out,
        )
    else:
        render_cinema_video(
            ct, ink, valid, args.out,
            title=args.title, voxel_um=px_um, duration_s=16.0, max_zoom=3.1,
        )
        extract_qa_keyframes(args.out, args.out.parent / "qa_keyframes")


if __name__ == "__main__":
    main()
