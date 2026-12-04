"""Dual-fisheye lens model for raw camera files (LRV), so the editor can show them as a 360 view in
real time without stitching. This is a preview model only: equidistant fisheye per lens, lenses
back to back, no stabilization and no optical-flow seam blending. Final exports always go through
the Insta360 SDK stitch.

Layout (Insta360 X-series LRV, e.g. 2048x1024): left circle = back lens, right circle = front lens
(yaw 0), both upright and unmirrored. Each circle's centre, radius and angular coverage are fitted
from a few frames: the radius from where the image goes dark, the coverage by making the two
lenses agree in the band they both see.
"""
import json
import math
import subprocess
from pathlib import Path

import numpy as np


def _frames(path, ffmpeg, times, w, h):
    out = []
    for t in times:
        r = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1", "-map", "0:v:0",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        if len(r.stdout) >= w * h * 3:
            out.append(np.frombuffer(r.stdout[:w * h * 3], np.uint8).reshape(h, w, 3).astype(np.float32))
    return out


def _circle(mask):
    """Least-squares circle through the lit region's edge, ignoring edge points on the frame border."""
    H, W = mask.shape
    pts = []
    for y in range(4, H - 4, 2):
        r = np.nonzero(mask[y])[0]
        if len(r):
            if r[0] > 2:
                pts.append((r[0], y))
            if r[-1] < W - 3:
                pts.append((r[-1], y))
    P = np.array(pts, float)
    A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]
    cx, cy, c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    return float(cx), float(cy), float(math.sqrt(c + cx * cx + cy * cy))


def _project(cal, lens, tmax, x, y, z):
    cx, cy, R = cal[lens]
    lx, ly, lz = (x, y, z) if lens == "front" else (-x, y, -z)
    t = np.arccos(np.clip(lz, -1, 1))
    p = np.arctan2(ly, lx)
    r = R * t / math.radians(tmax)
    return cx + r * np.cos(p), cy - r * np.sin(p)


def fit(path, duration, width, height, ffmpeg="ffmpeg"):
    """Returns the lens model in normalized texture units (what the editor shader takes)."""
    times = [duration * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
    ims = _frames(path, ffmpeg, times, width, height)
    if len(ims) < 2:
        raise RuntimeError(f"could not read frames from {path}")
    lit = np.max([im.mean(2) for im in ims], axis=0) > 18
    half = width // 2
    cal = {}
    for lens, x0 in (("back", 0), ("front", half)):
        cx, cy, R = _circle(lit[:, x0:x0 + half])
        cal[lens] = (cx + x0, cy, R)
    th = np.radians(np.linspace(85, 95, 11))[:, None]
    ph = np.radians(np.linspace(-180, 180, 720, endpoint=False))[None, :]
    x, y, z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) * np.ones_like(ph)

    def err(tmax):
        e = 0.0
        for im in ims:
            pa = [np.clip(v, 0, m - 1).astype(int) for v, m in zip(_project(cal, "front", tmax, x, y, z), (width, height))]
            pb = [np.clip(v, 0, m - 1).astype(int) for v, m in zip(_project(cal, "back", tmax, x, y, z), (width, height))]
            e += float(np.abs(im[pa[1], pa[0]] - im[pb[1], pb[0]]).mean())
        return e / len(ims)
    best = min(np.arange(92.0, 112.01, 0.5), key=err)
    return {"model": "dual_fisheye_equidistant", "width": width, "height": height,
            "front": [cal["front"][0] / width, cal["front"][1] / height, cal["front"][2] / width, cal["front"][2] / height],
            "back": [cal["back"][0] / width, cal["back"][1] / height, cal["back"][2] / width, cal["back"][2] / height],
            "edge_deg": float(best), "overlap_error": round(err(best), 2)}


def for_source(path, info, cache_dir, ffmpeg="ffmpeg"):
    """Lens model for a raw dual-fisheye file, cached per camera serial-free key (resolution) in cache_dir."""
    if abs(info["width"] / info["height"] - 2.0) > 0.02:
        return None  # not a side-by-side dual-fisheye frame
    cache = Path(cache_dir) / f"lens_{info['width']}x{info['height']}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    model = fit(path, info["duration"], info["width"], info["height"], ffmpeg)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(model, indent=2))
    return model
