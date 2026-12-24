"""render_cinema_flyover.py — Dark-Studio Macro-to-Micro Cinema Flyover Video Renderer for TriGeoInk3D v3.

Inspired by AndreasHad's clean cinema aesthetic (dark obsidian backdrop, zero HUD clutter, smooth optical zoom):
  - Opens on a wide archival museum-grade aged-papyrus manuscript plate floating on obsidian dark studio (#07080A).
  - Performs a smooth cosine-eased optical reveal sweep (Raw X-Ray CT Papyrus Fibers -> Zero-Mesh 3D Carbon Charcoal Ink).
  - Executes a silky macro-to-micro camera glide (1.0x -> 3.2x optical zoom) across the crispest Greek letter strokes,
    using sub-pixel bicubic warping (zero jitter!) and a single minimal archival serif watermark in the bottom corner.
  - Encodes Discord-ready H.264 `yuv420p` MP4 (< 6.5 MB, 30 fps, 1280x720) via ffmpeg.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trigeo_render import _load_font, render_papyrus_parchment


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _crop_zoom_subpixel(img_rgb: np.ndarray, cx: float, cy: float, zoom: float, out_w: int, out_h: int) -> np.ndarray:
    """Sub-pixel smooth camera frustum extraction with obsidian dark studio border."""
    H, W = img_rgb.shape[:2]
    # Scale so zoom=1.0 fits full manuscript cleanly inside (out_w, out_h) with 6% studio margin
    fit_scale = min((out_w * 0.90) / max(W, 1), (out_h * 0.86) / max(H, 1))
    s = fit_scale * zoom

    # Map destination pixel (xd, yd) -> source pixel (xs, ys):
    # xs = cx + (xd - out_w/2) / s
    # OpenCV warpAffine uses inverse map when WARP_INVERSE_MAP is set:
    M = np.array(
        [
            [1.0 / s, 0.0, cx - (out_w * 0.5) / s],
            [0.0, 1.0 / s, cy - (out_h * 0.5) / s],
        ],
        dtype=np.float32,
    )
    frame = cv2.warpAffine(
        img_rgb,
        M,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(7, 8, 10),
    )
    return frame


def _find_best_letter_waypoints(ink_2d: np.ndarray, valid: np.ndarray, n_pts: int = 3) -> list[tuple[float, float]]:
    """Automatically locate high-ink Greek letter clusters spread horizontally across the manuscript."""
    H, W = ink_2d.shape
    p = np.nan_to_num(ink_2d.astype(np.float32), nan=0.0)
    if p.max() > 1.05:
        p = p / 255.0
    p = p * valid.astype(np.float32)
    # Local 96px ink density map
    k = max(31, (min(H, W) // 8) | 1)
    dens = cv2.GaussianBlur(p, (k, k), 0)
    # Divide width into n_pts horizontal bands and pick crispest ink center in each
    pts = []
    margin_y = max(32, int(H * 0.14))
    for i in range(n_pts):
        x0 = int(W * (0.12 + 0.76 * i / max(1, n_pts)))
        x1 = int(W * (0.12 + 0.76 * (i + 1) / max(1, n_pts)))
        sub = dens[margin_y : H - margin_y, x0:x1]
        if sub.size == 0 or sub.max() <= 1e-4:
            pts.append((0.5 * (x0 + x1), 0.5 * H))
        else:
            iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
            pts.append((float(x0 + ix), float(margin_y + iy)))
    return pts


def render_cinema_video(
    ct_2d: np.ndarray,
    ink_2d: np.ndarray,
    valid_mask: np.ndarray | None,
    out_mp4: Path,
    *,
    title: str = "PHerc. 0841  ·  TriGeoInk3D v3  (Zero-Mesh Local 256³, 100% Zero-Leak MIT)",
    voxel_um: float = 9.362,
    out_w: int = 1280,
    out_h: int = 720,
    fps: int = 30,
    duration_s: float = 16.0,
    max_zoom: float = 3.1,
    waypoints: list[tuple[float, float]] | None = None,
) -> None:
    """Render obsidian dark-studio macro-to-micro cinema flyover MP4."""
    H, W = ct_2d.shape
    valid = (ct_2d > 2.0) if valid_mask is None else valid_mask.astype(bool)

    # Render two archival layers on obsidian dark studio (#07080A):
    #   1. Raw aged papyrus CT fibers (ink_strength=0.0)
    #   2. Full carbon-charcoal ink on aged papyrus (ink_strength=0.92)
    plate_ct = render_papyrus_parchment(ct_2d, np.zeros_like(ink_2d), valid, ink_strength=0.0, auto_window=False, studio_bg=(7, 8, 10))
    plate_ink = render_papyrus_parchment(ct_2d, ink_2d, valid, ink_gamma=1.40, ink_strength=0.93, auto_window=True, studio_bg=(7, 8, 10))

    if waypoints is None:
        waypoints = _find_best_letter_waypoints(ink_2d, valid, n_pts=3)

    n_frames = int(round(duration_s * fps))
    font_title = _load_font(20, bold=False)
    font_sub = _load_font(15, bold=False)

    # Camera timeline (fractional time t in [0, 1]):
    #   0.00..0.22: Macro wide establishing shot with smooth horizontal reveal curtain (CT -> Charcoal Ink!)
    #   0.22..0.40: Smooth dive-in zoom (1.0x -> max_zoom) onto waypoint 0
    #   0.40..0.78: Slow cinema glide across waypoints 0 -> 1 -> 2 at max_zoom (breathing micro-reveal of Greek strokes)
    #   0.78..0.93: Graceful pull-back to full macro plate (max_zoom -> 1.0x)
    #   0.93..1.00: Archival hold on full manuscript
    cx0, cy0 = W * 0.5, H * 0.5

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "slow", "-crf", "20", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Precompute subtle vignette mask for dark-studio cinema polish
    yv, xv = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    r2 = ((xv - out_w * 0.5) / (out_w * 0.62)) ** 2 + ((yv - out_h * 0.5) / (out_h * 0.65)) ** 2
    vig = np.clip(1.0 - 0.22 * np.clip(r2 - 0.35, 0.0, 1.5), 0.72, 1.0)[..., None]

    # Pre-render static minimal corner watermark layer (RGBA)
    wm = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wm)
    wd.text((34, out_h - 46), title, fill=(228, 222, 210, 210), font=font_title)
    wm_np = np.asarray(wm, dtype=np.float32)
    wm_rgb = wm_np[..., :3]
    wm_a = (wm_np[..., 3:4] / 255.0)

    # Physical 1 cm scale bar width at zoom=1.0
    fit_scale = min((out_w * 0.90) / max(W, 1), (out_h * 0.86) / max(H, 1))
    cm_px_base = (10000.0 / max(voxel_um, 1e-3)) * fit_scale

    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)
        if t < 0.22:
            # Macro establishing shot + smooth left-to-right ink reveal wipe
            u = _ease_in_out(t / 0.22)
            cx, cy, z = cx0, cy0, 1.0
            # Soft feathered vertical wipe across manuscript width
            wipe_x = -0.10 + 1.20 * u
            xs_n = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
            alpha_wipe = np.clip((wipe_x - xs_n) / 0.12, 0.0, 1.0)[..., None]
            comp = (plate_ct * (1.0 - alpha_wipe) + plate_ink * alpha_wipe).astype(np.uint8)
            frame = _crop_zoom_subpixel(comp, cx, cy, z, out_w, out_h)
            stage_lbl = "Raw X-Ray CT  →  Zero-Mesh 3D Ink"
        elif t < 0.40:
            u = _ease_in_out((t - 0.22) / 0.18)
            cx = cx0 * (1.0 - u) + waypoints[0][0] * u
            cy = cy0 * (1.0 - u) + waypoints[0][1] * u
            z = 1.0 * (1.0 - u) + max_zoom * u
            frame = _crop_zoom_subpixel(plate_ink, cx, cy, z, out_w, out_h)
            stage_lbl = f"Optical Macro-to-Micro  ({z:.1f}×)"
        elif t < 0.78:
            u = (t - 0.40) / 0.38
            # Piecewise smooth glide across waypoints 0 -> 1 -> 2
            segs = len(waypoints) - 1
            seg_f = u * segs
            si = min(segs - 1, int(seg_f))
            su = _ease_in_out(seg_f - si)
            cx = waypoints[si][0] * (1.0 - su) + waypoints[si + 1][0] * su
            cy = waypoints[si][1] * (1.0 - su) + waypoints[si + 1][1] * su
            z = max_zoom + 0.15 * math.sin(math.pi * u)
            frame = _crop_zoom_subpixel(plate_ink, cx, cy, z, out_w, out_h)
            stage_lbl = f"Micro Inspection  ({z:.1f}×)"
        elif t < 0.93:
            u = _ease_in_out((t - 0.78) / 0.15)
            cx = waypoints[-1][0] * (1.0 - u) + cx0 * u
            cy = waypoints[-1][1] * (1.0 - u) + cy0 * u
            z = max_zoom * (1.0 - u) + 1.0 * u
            frame = _crop_zoom_subpixel(plate_ink, cx, cy, z, out_w, out_h)
            stage_lbl = "Full Manuscript Overview"
        else:
            cx, cy, z = cx0, cy0, 1.0
            frame = _crop_zoom_subpixel(plate_ink, cx, cy, z, out_w, out_h)
            stage_lbl = "Full Manuscript Overview"

        # Apply subtle cinema dark-studio vignette + soft bottom obsidian scrim (keeps serif caption & scale bar legible at 3x zoom!)
        f_flt = frame.astype(np.float32) * vig
        scrim_h = 84
        scrim_a = np.linspace(0.0, 0.62, scrim_h, dtype=np.float32)[:, None, None]
        f_flt[-scrim_h:] = f_flt[-scrim_h:] * (1.0 - scrim_a) + np.array([7.0, 8.0, 10.0], dtype=np.float32) * scrim_a
        fade = min(1.0, fi / 18.0) * min(1.0, (n_frames - 1 - fi) / 18.0)
        f_flt = f_flt * fade + (1.0 - fade) * np.array([7.0, 8.0, 10.0], dtype=np.float32)
        f_flt = f_flt * (1.0 - wm_a * fade) + wm_rgb * (wm_a * fade)
        f_u8 = np.clip(np.rint(f_flt), 0, 255).astype(np.uint8)

        # Draw minimal live physical scale bar in bottom-right (adapts accurately to live zoom `z`!)
        bar_cm = 1.0
        bar_px = int(round(cm_px_base * z))
        if bar_px > 260:
            bar_cm = 0.5
            bar_px = int(round(cm_px_base * z * 0.5))
        if bar_px > 260:
            bar_cm = 0.2
            bar_px = int(round(cm_px_base * z * 0.2))
        if 24 <= bar_px <= 280 and fade > 0.2:
            im_f = Image.fromarray(f_u8)
            d_f = ImageDraw.Draw(im_f)
            x1 = out_w - 36
            x0 = x1 - bar_px
            yb = out_h - 26
            col = (int(224 * fade), int(218 * fade), int(206 * fade))
            d_f.rectangle([x0, yb - 3, x1, yb], fill=col)
            d_f.rectangle([x0, yb - 7, x0 + 2, yb + 1], fill=col)
            d_f.rectangle([x1 - 2, yb - 7, x1, yb + 1], fill=col)
            d_f.text((x0 + max(0, (bar_px - 36) // 2), yb - 24), f"{bar_cm:g} cm", fill=col, font=font_sub)
            f_u8 = np.asarray(im_f, dtype=np.uint8)

        assert proc.stdin is not None
        proc.stdin.write(f_u8.tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}): {err[-400:]}")
    sz_mb = out_mp4.stat().st_size / 1e6
    print(f"[SAVED CINEMA FLYOVER] {out_mp4} ({sz_mb:.2f} MB, {duration_s:.1f}s @ {fps}fps, {out_w}x{out_h})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-2d", type=Path, required=True)
    ap.add_argument("--ink-2d", type=Path, required=True)
    ap.add_argument("--title", type=str, default="TriGeoInk3D v3  ·  Zero-Mesh Local 256³")
    ap.add_argument("--voxel-um", type=float, default=9.362)
    ap.add_argument("--duration", type=float, default=16.0)
    ap.add_argument("--max-zoom", type=float, default=3.1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    def _rd(p: Path):
        if p.suffix.lower() == ".npy":
            return np.load(p).astype(np.float32)
        import tifffile
        return tifffile.imread(str(p)).astype(np.float32) if p.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(p).convert("L"), dtype=np.float32)

    ct = _rd(args.ct_2d)
    ink = _rd(args.ink_2d)
    render_cinema_video(ct, ink, ct > 2.0, args.out, title=args.title, voxel_um=args.voxel_um, duration_s=args.duration, max_zoom=args.max_zoom)


if __name__ == "__main__":
    main()
