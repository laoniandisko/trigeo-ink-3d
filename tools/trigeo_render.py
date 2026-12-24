"""trigeo_render.py — Zero-GPU Museum-Grade Papyrus Parchment & Charcoal Ink Renderer for TriGeoInk3D v3.

Renders any Vesuvius Challenge `.tifxyz` surface (or 2D CT + 3D ink volume slab) into an archival
museum-grade aged-papyrus manuscript plate with natural carbon-charcoal ink, horizontal/vertical fiber
preservation, and an accurate physical 1 cm scale bar.

Usage:
  # From any .tifxyz mesh + TriGeoInk3D / Open3DInk-Volumes Zarr + CT Zarr:
  python trigeo_render.py --tifxyz my_surface.tifxyz --ink-zarr PHerc0841_ink.zarr --ct-zarr ct.zarr --out plate.png

  # From pre-sampled 2D CT & ink probability arrays (.npy / .tif / .png):
  python trigeo_render.py --ct-2d ct.tif --ink-2d ink.tif --voxel-um 9.362 --out plate.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/georgiab.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_papyrus_parchment(
    ct_2d: np.ndarray,
    ink_prob_2d: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    ink_gamma: float = 1.45,
    ink_strength: float = 0.92,
    ink_floor: float = 0.065,
    ink_ceil: float | None = None,
    auto_window: bool = True,
    fiber_contrast: float = 1.15,
    studio_bg: tuple[int, int, int] = (242, 238, 229),
) -> np.ndarray:
    """Composite aged warm papyrus parchment (from CT fibers) + dark carbon charcoal ink.

    Returns uint8 RGB `(H, W, 3)` matching archival museum manuscript photography.
    """
    ct = np.nan_to_num(ct_2d.astype(np.float32), nan=0.0)
    ink = np.nan_to_num(ink_prob_2d.astype(np.float32), nan=0.0)
    if ink.max() > 1.05:
        ink = ink / 255.0
    ink = np.clip(ink, 0.0, 1.0)

    if valid_mask is None:
        valid = ct > 2.0
    else:
        valid = valid_mask.astype(bool)

    # 1. Warm aged-papyrus fiber base from CT intensity (preserves fine horizontal & vertical fibers!)
    if valid.any():
        lo, hi = np.percentile(ct[valid], [3.0, 98.5])
    else:
        lo, hi = 0.0, 255.0
    t = np.clip((ct - lo) / max(hi - lo, 1e-3), 0.0, 1.0)

    # Subtle local fiber micro-contrast (CLAHE-free gentle unsharp so parchment feels organic, never noisy)
    t_blur = cv2.GaussianBlur(t, (0, 0), sigmaX=2.2)
    t_enh = np.clip(t + (fiber_contrast - 1.0) * (t - t_blur), 0.0, 1.0)

    # Museum papyrus color ramp: deep burnt-umber fiber crevices -> warm golden-tan parchment -> sunlit highlight
    c_dark = np.array([156.0, 126.0, 86.0], dtype=np.float32)
    c_mid = np.array([216.0, 189.0, 142.0], dtype=np.float32)
    c_hi = np.array([239.0, 221.0, 184.0], dtype=np.float32)

    low_w = np.clip(t_enh * 2.0, 0.0, 1.0)[..., None]
    hi_w = np.clip((t_enh - 0.5) * 2.0, 0.0, 1.0)[..., None]
    parch = np.where(
        t_enh[..., None] < 0.5,
        c_dark * (1.0 - low_w) + c_mid * low_w,
        c_mid * (1.0 - hi_w) + c_hi * hi_w,
    )

    # 2. Non-clipping carbon-charcoal ink compositing (smooth organic tone, zero harsh binary blobs!)
    # Monotonic calibrated window: floor stays >= ink_floor so blank papyrus stays 100% pristine golden parchment,
    # while softer compressed-scroll probabilities (e.g. 0.06..0.42) map gracefully to rich museum charcoal!
    if ink_ceil is None:
        if auto_window and valid.any() and ink_strength > 0.0:
            v_ink = ink[valid]
            lo_dyn = max(ink_floor, float(np.percentile(v_ink, 60.0)) + 0.015)
            hi_dyn = max(lo_dyn + 0.14, min(0.85, float(np.percentile(v_ink, 99.6))))
        else:
            lo_dyn, hi_dyn = ink_floor, 1.0
    else:
        lo_dyn, hi_dyn = ink_floor, max(ink_floor + 0.05, float(ink_ceil))
    p_clean = np.clip((ink - lo_dyn) / max(hi_dyn - lo_dyn, 1e-3), 0.0, 1.0)
    alpha = np.clip((p_clean ** ink_gamma) * ink_strength, 0.0, 0.94)[..., None]

    # Warm carbon-soot charcoal ink (slightly translucent over bright fibers so texture shines through!)
    c_ink = np.array([28.0, 23.0, 19.0], dtype=np.float32)
    rgb = parch * (1.0 - alpha) + c_ink * alpha

    # Feather invalid papyrus border cleanly into archival studio backdrop
    if not valid.all():
        m_f = cv2.GaussianBlur(valid.astype(np.float32), (5, 5), sigmaX=1.0)[..., None]
        bg = np.array(studio_bg, dtype=np.float32).reshape(1, 1, 3)
        rgb = rgb * m_f + bg * (1.0 - m_f)

    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def add_museum_scale_bar(
    rgb: np.ndarray,
    *,
    pixel_um: float,
    bar_cm: float = 1.0,
    caption: str = "",
    dark_studio: bool = False,
) -> Image.Image:
    """Overlay crisp archival physical scale bar (e.g., 1 cm) and minimal caption."""
    im = Image.fromarray(rgb)
    H, W = rgb.shape[:2]
    draw = ImageDraw.Draw(im, "RGBA")

    bar_px = int(round((bar_cm * 10000.0) / max(pixel_um, 1e-3)))
    if bar_px > int(W * 0.45):
        bar_cm = 0.5
        bar_px = int(round((bar_cm * 10000.0) / max(pixel_um, 1e-3)))
    if bar_px > int(W * 0.45):
        bar_cm = 0.2
        bar_px = int(round((bar_cm * 10000.0) / max(pixel_um, 1e-3)))

    pad = max(16, int(min(H, W) * 0.025))
    f_sz = max(14, int(min(H, W) * 0.022))
    font = _load_font(f_sz, bold=False)

    # Bottom-right scale bar with subtle translucent backing
    x1 = W - pad
    x0 = max(pad, x1 - bar_px)
    y_bar = H - pad - 4
    lbl = f"{bar_cm:g} cm"
    box_w = max(bar_px + 20, len(lbl) * int(f_sz * 0.65) + 24)
    box_h = f_sz + 24
    bx0 = max(8, x1 - box_w + 10)
    by0 = max(8, H - pad - box_h + 6)
    bg_rgba = (12, 13, 16, 175) if dark_studio else (246, 242, 234, 195)
    fg_rgba = (238, 234, 224, 240) if dark_studio else (34, 28, 22, 245)

    draw.rounded_rectangle([bx0, by0, x1 + 10, H - pad + 10], radius=6, fill=bg_rgba)
    draw.rectangle([x0, y_bar - 4, x1, y_bar], fill=fg_rgba)
    draw.rectangle([x0, y_bar - 9, x0 + 2, y_bar + 2], fill=fg_rgba)
    draw.rectangle([x1 - 2, y_bar - 9, x1, y_bar + 2], fill=fg_rgba)
    draw.text((x0 + max(0, (bar_px - len(lbl) * int(f_sz * 0.52)) // 2), by0 + 4), lbl, fill=fg_rgba, font=font)

    if caption:
        c_font = _load_font(max(13, int(f_sz * 0.92)), bold=False)
        cw = int(len(caption) * f_sz * 0.54) + 24
        draw.rounded_rectangle([pad - 8, H - pad - f_sz - 12, min(W - pad, pad + cw), H - pad + 8], radius=6, fill=bg_rgba)
        draw.text((pad + 2, H - pad - f_sz - 6), caption, fill=fg_rgba, font=c_font)

    return im


def sample_tifxyz_from_zarrs(
    tifxyz_dir: Path,
    ink_zarr: str,
    ct_zarr: str | None = None,
    *,
    downsample: int = 2,
    ink_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
    ink_level: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Zero-GPU fast trilinear read of a `.tifxyz` surface from a TriGeoInk3D / Open3DInk Zarr volume."""
    import tifffile
    import zarr
    from scipy.ndimage import map_coordinates

    meta = json.loads((tifxyz_dir / "meta.json").read_text(encoding="utf-8"))
    sc = float(meta.get("scale", [1.0])[0])
    X = tifffile.imread(str(tifxyz_dir / "x.tif")).astype(np.float64)
    Y = tifffile.imread(str(tifxyz_dir / "y.tif")).astype(np.float64)
    Z = tifffile.imread(str(tifxyz_dir / "z.tif")).astype(np.float64)
    valid = (X != -1) & (Z > 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    xyz = np.stack([X, Y, Z], axis=-1)
    xyz[~valid] = np.nan

    # Compute surface normals on native grid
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
        a = np.nan_to_num(arr, nan=0.0)
        v = map_coordinates(a, [yy, xx], order=1, mode="nearest")
        return v

    val_out = map_coordinates(valid.astype(np.float32), [yy, xx], order=1, mode="constant", cval=0.0) > 0.95
    pz = _bil(Z)
    py = _bil(Y)
    px = _bil(X)
    nz = _bil(n_xyz[..., 2])
    ny = _bil(n_xyz[..., 1])
    nx = _bil(n_xyz[..., 0])
    nn = np.sqrt(nz * nz + ny * ny + nx * nx) + 1e-6
    nz, ny, nx = nz / nn, ny / nn, nx / nn

    def _open_z(path_str: str, level: int):
        opts = {"anon": True} if path_str.startswith("s3://") else None
        g = zarr.open(path_str, mode="r", storage_options=opts) if opts else zarr.open(path_str, mode="r")
        origin = np.zeros(3, dtype=np.float64)
        if hasattr(g, "attrs"):
            if "trigeo_v3_origin_zyx" in g.attrs:
                origin = np.asarray(g.attrs["trigeo_v3_origin_zyx"], dtype=np.float64)
            elif "multiscales" in g.attrs:
                for ds_meta in g.attrs["multiscales"][0].get("datasets", []):
                    if str(ds_meta.get("path")) == str(level):
                        for tr in ds_meta.get("coordinateTransformations", []):
                            if tr.get("type") == "translation":
                                origin = np.asarray(tr["translation"], dtype=np.float64)
        arr = g[str(level)] if (hasattr(g, "keys") and str(level) in g) else g
        return arr, origin

    ink_arr, ink_orig = _open_z(ink_zarr, ink_level)
    div = float(2 ** ink_level)
    zyx = np.stack([pz, py, px], axis=-1)
    nrm = np.stack([nz, ny, nx], axis=-1)

    zyx_ink = (zyx - ink_orig) / div
    lo = np.maximum(np.floor(zyx_ink[val_out].min(0)).astype(int) - 6, 0)
    hi = np.minimum(np.ceil(zyx_ink[val_out].max(0)).astype(int) + 7, np.array(ink_arr.shape))
    ink_blk = np.asarray(ink_arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
    if ink_blk.max() > 1.05:
        ink_blk = ink_blk / 255.0

    ink_acc = np.zeros((H_out, W_out), dtype=np.float32)
    for k in ink_offsets:
        q = (zyx + float(k) * nrm - ink_orig) / div - lo
        s = map_coordinates(ink_blk, [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="constant", cval=0.0)
        ink_acc += s / float(len(ink_offsets))

    if ct_zarr:
        ct_arr, ct_orig = _open_z(ct_zarr, 0)
        zyx_ct = zyx - ct_orig
        lo_c = np.maximum(np.floor(zyx_ct[val_out].min(0)).astype(int) - 4, 0)
        hi_c = np.minimum(np.ceil(zyx_ct[val_out].max(0)).astype(int) + 5, np.array(ct_arr.shape))
        ct_blk = np.asarray(ct_arr[lo_c[0]:hi_c[0], lo_c[1]:hi_c[1], lo_c[2]:hi_c[2]]).astype(np.float32)
        ct_acc = np.zeros((H_out, W_out), dtype=np.float32)
        for k in (-1, 0, 1):
            q = (zyx + float(k) * nrm - ct_orig) - lo_c
            ct_acc += map_coordinates(ct_blk, [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="constant", cval=0.0) / 3.0
    else:
        ct_acc = np.full((H_out, W_out), 140.0, dtype=np.float32)

    return ct_acc, ink_acc, val_out, float(downsample)


def main() -> None:
    ap = argparse.ArgumentParser(description="Museum-grade papyrus parchment + charcoal ink renderer (CPU, <2s)")
    ap.add_argument("--tifxyz", type=Path, default=None, help="Path to .tifxyz surface directory")
    ap.add_argument("--ink-zarr", type=str, default=None, help="Path or URL to 3D ink Zarr volume")
    ap.add_argument("--ct-zarr", type=str, default=None, help="Optional path or URL to CT Zarr volume")
    ap.add_argument("--ct-2d", type=Path, default=None, help="Pre-sampled 2D CT image (.tif/.png/.npy)")
    ap.add_argument("--ink-2d", type=Path, default=None, help="Pre-sampled 2D ink map (.tif/.png/.npy)")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="CT voxel size in microns")
    ap.add_argument("--downsample", type=int, default=2, help="Render downsample factor for .tifxyz mode")
    ap.add_argument("--ink-level", type=int, default=0, help="Zarr pyramid level (0=full res, 1=half res)")
    ap.add_argument("--ink-gamma", type=float, default=1.75)
    ap.add_argument("--ink-strength", type=float, default=0.90)
    ap.add_argument("--scale-bar-cm", type=float, default=1.0)
    ap.add_argument("--caption", type=str, default="")
    ap.add_argument("--dark-studio", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.tifxyz and args.ink_zarr:
        ct_2d, ink_2d, valid, ds = sample_tifxyz_from_zarrs(
            args.tifxyz, args.ink_zarr, args.ct_zarr, downsample=args.downsample, ink_level=args.ink_level
        )
        px_um = args.voxel_um * ds
    elif args.ct_2d and args.ink_2d:
        def _rd(p: Path):
            if p.suffix.lower() == ".npy":
                return np.load(p).astype(np.float32)
            import tifffile
            return tifffile.imread(str(p)).astype(np.float32) if p.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(p).convert("L"), dtype=np.float32)
        ct_2d = _rd(args.ct_2d)
        ink_2d = _rd(args.ink_2d)
        valid = ct_2d > 2.0
        px_um = args.voxel_um
    else:
        raise SystemExit("Provide either (--tifxyz + --ink-zarr) or (--ct-2d + --ink-2d).")

    bg = (14, 15, 18) if args.dark_studio else (242, 238, 229)
    rgb = render_papyrus_parchment(
        ct_2d, ink_2d, valid,
        ink_gamma=args.ink_gamma,
        ink_strength=args.ink_strength,
        studio_bg=bg,
    )
    im = add_museum_scale_bar(
        rgb,
        pixel_um=px_um,
        bar_cm=args.scale_bar_cm,
        caption=args.caption,
        dark_studio=args.dark_studio,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.out)
    print(f"[SAVED MUSEUM PLATE] {args.out} ({im.size[0]}x{im.size[1]}, {px_um:.2f} um/px)", flush=True)


if __name__ == "__main__":
    main()
