"""Subject detection and tracking on stitched 360 footage, and turning tracks into smooth camera keys.

Detectors (OpenCV, CPU, downloaded once into ./models):
  YuNet       faces          MIT          opencv_zoo
  NanoDet     person, dog    Apache-2.0   opencv_zoo
Frames are cut into perspective views (two rings around the camera) so the detectors see normal,
undistorted images; detections are mapped back to yaw/pitch with the same camera math as the renderer.
"""
import hashlib
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

import camera

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"
ZOO = "opencv/opencv_zoo/main/models"
MODELS = {
    "yunet": ("face_detection_yunet/face_detection_yunet_2023mar.onnx",
              "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "nanodet": ("object_detection_nanodet/object_detection_nanodet_2022nov.onnx",
                "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"),
}
# COCO ids -> our subject kinds. Fluffy dogs (Pomeranians) often come out as cat or teddy bear.
COCO_KIND = {0: ("person", 1.0), 16: ("dog", 1.0), 15: ("dog", 0.7), 77: ("dog", 0.6)}
ANALYSIS_W = 2048
VIEW = 416
RINGS = ((-15.0, 8), (-55.0, 6))   # (pitch, number of views around)


def ensure_models(quiet=False):
    MODEL_DIR.mkdir(exist_ok=True)
    paths = {}
    for name, (rel, sha) in MODELS.items():
        dst = MODEL_DIR / Path(rel).name
        if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest() != sha:
            urls = [f"https://media.githubusercontent.com/media/{ZOO}/{rel}", f"https://github.com/{ZOO}/{rel}?raw=true"]
            for url in urls:
                try:
                    if not quiet:
                        print(f"[models] downloading {dst.name}", file=sys.stderr)
                    data = urllib.request.urlopen(url, timeout=120).read()
                    if hashlib.sha256(data).hexdigest() == sha:
                        dst.write_bytes(data)
                        break
                except Exception as e:  # noqa: BLE001
                    if not quiet:
                        print(f"[models] {url}: {e}", file=sys.stderr)
            else:
                raise RuntimeError(f"could not download {dst.name}; put it in {MODEL_DIR} by hand")
        paths[name] = str(dst)
    return paths


# ----------------------------------------------------------------------------- views

def _view_maps(W, H, yaw, pitch, fov=90.0, size=VIEW):
    xs = ((np.arange(size) + 0.5) / size) * 2 - 1
    ys = 1 - ((np.arange(size) + 0.5) / size) * 2
    nx, ny = np.meshgrid(xs, ys)
    th = math.tan(math.radians(fov) / 2)
    d = np.stack([nx * th, ny * th, np.ones_like(nx)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    r = np.array(camera.rotation(yaw, pitch, 0.0))
    w = d @ r.T
    lon = np.arctan2(w[..., 0], w[..., 2])
    lat = np.arctan2(w[..., 1], np.hypot(w[..., 0], w[..., 2]))
    mx = ((lon / (2 * math.pi) + 0.5) * W - 0.5).astype(np.float32)
    my = ((0.5 - lat / math.pi) * H - 0.5).astype(np.float32)
    return mx, my


class Detector:
    def __init__(self):
        import cv2
        self.cv2 = cv2
        paths = ensure_models()
        self.face = cv2.FaceDetectorYN.create(paths["yunet"], "", (VIEW, VIEW), 0.65, 0.3, 200)
        self.obj = cv2.dnn.readNet(paths["nanodet"])
        self.views = []
        for pitch, n in RINGS:
            for k in range(n):
                self.views.append((camera.wrap180(k * 360.0 / n), pitch))
        self._maps = None
        # NanoDet anchors (3 output levels at 416)
        self.anchors = []
        for stride in (8, 16, 32):
            f = VIEW // stride
            xv, yv = np.meshgrid(np.arange(f) * stride, np.arange(f) * stride)
            self.anchors.append(np.column_stack((xv.ravel() + 0.5 * (stride - 1), yv.ravel() + 0.5 * (stride - 1))))
        self.mean = np.array([103.53, 116.28, 123.675], np.float32).reshape(1, 1, 3)
        self.std = np.array([57.375, 57.12, 58.395], np.float32).reshape(1, 1, 3)

    def _objects(self, bgr):
        cv2 = self.cv2
        blob = cv2.dnn.blobFromImage((bgr.astype(np.float32) - self.mean) / self.std)
        self.obj.setInput(blob)
        outs = self.obj.forward(self.obj.getUnconnectedOutLayersNames())
        cls_l = [o for o in outs if o.shape[-1] == 80]
        box_l = [o for o in outs if o.shape[-1] == 32]
        cls_l.sort(key=lambda o: -o.shape[1])
        box_l.sort(key=lambda o: -o.shape[1])
        boxes, scores = [], []
        for stride, cls, box, anc in zip((8, 16, 32), cls_l, box_l, self.anchors):
            cls, box = cls.reshape(-1, 80), box.reshape(-1, 8)
            e = np.exp(box - box.max(axis=1, keepdims=True))
            dist = (e / e.sum(axis=1, keepdims=True)) @ np.arange(8)
            dist = dist.reshape(-1, 4) * stride
            boxes.append(np.column_stack((anc[:, 0] - dist[:, 0], anc[:, 1] - dist[:, 1],
                                          anc[:, 0] + dist[:, 2], anc[:, 1] + dist[:, 3])))
            scores.append(cls)
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        cid, conf = scores.argmax(1), scores.max(1)
        keep = np.isin(cid, list(COCO_KIND)) & (conf > 0.35)
        boxes, cid, conf = boxes[keep], cid[keep], conf[keep]
        if not len(conf):
            return []
        wh = np.column_stack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
        idx = cv2.dnn.NMSBoxes(wh.tolist(), conf.tolist(), 0.35, 0.6)
        return [(boxes[i], int(cid[i]), float(conf[i])) for i in np.array(idx).ravel()]

    def detect(self, frame_bgr):
        """frame_bgr: equirect image. Returns [{kind, lon, lat, size, score}] in degrees."""
        cv2 = self.cv2
        H, W = frame_bgr.shape[:2]
        if self._maps is None or self._maps[0] != (W, H):
            self._maps = ((W, H), [_view_maps(W, H, y, p) for y, p in self.views])
        dets = []
        for (vy, vp), (mx, my) in zip(self.views, self._maps[1]):
            view = cv2.remap(frame_bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            vcam = {"yaw": vy, "pitch": vp, "roll": 0.0, "fov": 90.0, "distance": 0.0}

            def add(kind, x0, y0, x1, y1, score):
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                # ignore detections hugging the view edge; a neighbouring view sees them whole
                if min(cx, cy) < VIEW * 0.06 or max(cx, cy) > VIEW * 0.94:
                    return
                lon, lat = camera.pixel_to_lonlat(vcam, 1.0, cx / VIEW * 2 - 1, 1 - cy / VIEW * 2)
                size = float(max(x1 - x0, y1 - y0) / VIEW * 90.0)
                dets.append({"kind": kind, "lon": float(lon), "lat": float(lat), "size": size, "score": float(score)})

            _, faces = self.face.detect(view)
            for f in faces if faces is not None else []:
                x, y, w, h = f[:4]
                add("face", x, y, x + w, y + h, float(f[-1]))
            for (x0, y0, x1, y1), cid, conf in self._objects(view):
                kind, wgt = COCO_KIND[cid]
                add(kind, x0, y0, x1, y1, conf * wgt)
        return _dedupe(dets)


def ang_dist(a_lon, a_lat, b_lon, b_lat):
    a1, b1 = math.radians(a_lat), math.radians(b_lat)
    d = math.radians(a_lon - b_lon)
    c = math.sin(a1) * math.sin(b1) + math.cos(a1) * math.cos(b1) * math.cos(d)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _dedupe(dets):
    dets = sorted(dets, key=lambda d: -d["score"])
    out = []
    for d in dets:
        if all(not (o["kind"] == d["kind"] and ang_dist(o["lon"], o["lat"], d["lon"], d["lat"]) < 0.5 * max(o["size"], d["size"]))
               for o in out):
            out.append(d)
    return out


# ----------------------------------------------------------------------------- sampling

def sample_frames(src, start, end, fps, hwaccel_args, ffmpeg="ffmpeg"):
    """Yield (time, bgr equirect at ANALYSIS_W) every 1/fps seconds over [start, end]."""
    w, h = ANALYSIS_W, ANALYSIS_W // 2
    cmd = [ffmpeg, "-v", "error"] + hwaccel_args + ["-ss", f"{start:.3f}", "-i", src, "-t", f"{end - start:.3f}",
           "-map", "0:v:0", "-vf", f"fps={fps},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)
    size, i = w * h * 3, 0
    try:
        while True:
            buf = bytearray(size)
            mv, got = memoryview(buf), 0
            while got < size:
                n = p.stdout.readinto(mv[got:])
                if not n:
                    break
                got += n
            if got < size:
                break
            yield start + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()


def detect_range(src, start, end, fps, hwaccel_args, ffmpeg="ffmpeg", progress=True):
    det = Detector()
    out = []
    total = max(1, int(math.floor((end - start) * fps)) + 1)
    for i, (t, frame) in enumerate(sample_frames(src, start, end, fps, hwaccel_args, ffmpeg)):
        out.append({"t": round(t, 3), "dets": det.detect(frame)})
        if progress:
            print(f"\r  [track] {i + 1}/{total} samples", end="", file=sys.stderr, flush=True)
    if progress:
        print("", file=sys.stderr)
    return out


# ----------------------------------------------------------------------------- tracks

def build_tracks(samples, max_gap=1.5):
    tracks = []
    for s in samples:
        t = s["t"]
        used = set()
        for d in sorted(s["dets"], key=lambda d: -d["score"]):
            best, best_dist = None, None
            for ti, tr in enumerate(tracks):
                if ti in used or tr["kind"] != d["kind"]:
                    continue
                last = tr["points"][-1]
                dt = t - last["t"]
                if dt <= 0 or dt > max_gap:
                    continue
                dist = ang_dist(last["lon"], last["lat"], d["lon"], d["lat"])
                if dist < 20 + 45 * dt and (best_dist is None or dist < best_dist):
                    best, best_dist = ti, dist
            pt = {"t": t, "lon": d["lon"], "lat": d["lat"], "size": d["size"], "score": d["score"]}
            if best is None:
                tracks.append({"kind": d["kind"], "points": [pt]})
                used.add(len(tracks) - 1)
            else:
                tracks[best]["points"].append(pt)
                used.add(best)
    for tr in tracks:
        pts = tr["points"]
        tr["start"], tr["end"] = pts[0]["t"], pts[-1]["t"]
        tr["value"] = sum(p["score"] * min(p["size"], 40) / 40 for p in pts)
    return sorted(tracks, key=lambda tr: -tr["value"])


KIND_WORDS = {"dog": ("zulu", "dog", "pup", "pom"), "face": ("face", "me ", "my face", "talk", "selfie"),
              "person": ("person", "people", "runner", "friend")}


def choose_subject(tracks, mark, n_samples):
    focus = mark.get("focus", "auto")
    points = mark.get("points") or []
    if focus == "none":
        return None
    if points:
        def near(tr):
            ds = []
            for p in points:
                q = min(tr["points"], key=lambda x: abs(x["t"] - p["t"]))
                if abs(q["t"] - p["t"]) < 1.5:
                    ds.append(ang_dist(q["lon"], q["lat"], p["yaw"], p["pitch"]))
            return sum(ds) / len(ds) if ds else 999
        cands = [tr for tr in tracks if near(tr) < 25]
        if cands:
            return min(cands, key=near)
        return {"kind": "point", "points": [{"t": p["t"], "lon": p["yaw"], "lat": p["pitch"], "size": 0, "score": 1}
                                            for p in sorted(points, key=lambda p: p["t"])]}
    if focus == "auto":
        note = " " + (mark.get("note") or "").lower() + " "
        for kind, words in KIND_WORDS.items():
            if any(w in note for w in words):
                focus = kind
                break
    order = [focus] if focus in ("face", "dog", "person") else ["face", "dog", "person"]
    for kind in order:
        cands = [tr for tr in tracks if tr["kind"] == kind and len(tr["points"]) >= max(3, 0.25 * n_samples)]
        if cands:
            return cands[0]
    for kind in order:  # anything at all of the wanted kind
        cands = [tr for tr in tracks if tr["kind"] == kind]
        if cands:
            return cands[0]
    return None


# ----------------------------------------------------------------------------- paths -> keys

FRAMING = {  # (pitch offset as a fraction of vertical fov, fov per degree of subject size, fov range)
    "face": (-0.12, 4.5, (45, 85)),
    "dog": (0.20, 3.0, (55, 120)),   # Zulu often rides ~30 cm from the lens: aim above his centre, allow wide
    "person": (0.04, 2.2, (55, 100)),
    "point": (0.0, 0.0, (70, 70)),
}


def _smooth(x, sigma):
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def subject_path(track, t0, t1, rate, aspect, lead=0.3):
    """Dense camera path (relative times) that keeps the subject framed, smoothed like a camera operator."""
    pts = track["points"]
    tt = np.array([p["t"] for p in pts])
    lon = np.degrees(np.unwrap(np.radians([p["lon"] for p in pts])))
    lat = np.array([p["lat"] for p in pts])
    size = np.array([p["size"] for p in pts])
    ts = np.arange(t0, t1 + 1e-6, 1.0 / rate)
    yaw = np.interp(ts, tt, lon)
    pitch = np.interp(ts, tt, lat)
    sig = 0.6 * rate
    yaw, pitch = _smooth(yaw, sig), _smooth(pitch, sig)
    if lead > 0 and len(ts) > 2:
        vel = np.gradient(yaw, ts)
        yaw = yaw + np.clip(_smooth(vel, sig) * lead, -10, 10)
    off, per, (lo, hi) = FRAMING.get(track["kind"], FRAMING["person"])
    if per > 0 and np.any(size > 0):
        in_shot = size[(tt >= t0 - 0.5) & (tt <= t1 + 0.5)]
        fov = float(np.clip(np.median(in_shot if len(in_shot) else size) * per, lo, hi))
    else:
        fov = float(lo)
    vfov = camera.vfov_from_hfov(fov, aspect, 1.0)
    pitch = np.clip(pitch + off * vfov, -80, 80)
    return ts - t0, yaw, pitch, np.full_like(ts, fov)


def fit_keys(times, yaw, pitch, fov, tol=1.5, max_keys=12):
    """Fewest spline keys that stay within tol degrees of the path. Smooth by construction."""
    def make(idx):
        ks = []
        for i in sorted(idx):
            ks.append({"t": round(float(times[i]), 3), "yaw": round(float(camera.wrap180(yaw[i])), 2),
                       "pitch": round(float(pitch[i]), 2), "roll": 0, "fov": round(float(fov[i]), 2), "ease": "spline"})
        return ks
    idx = {0, len(times) - 1}
    while True:
        ks = make(idx)
        prep = camera.prepare(ks)
        err = np.zeros(len(times))
        for i, t in enumerate(times):
            c = camera.sample(prep, float(t))
            dy = abs(camera.wrap180(c["yaw"] - yaw[i])) * math.cos(math.radians(pitch[i]))
            err[i] = max(dy, abs(c["pitch"] - pitch[i]), abs(c["fov"] - fov[i]) * 0.5)
        worst = int(err.argmax())
        if err[worst] <= tol or len(idx) >= max_keys or worst in idx:
            return ks
        idx.add(worst)


def scenic_keys(dur, yaw=0.0):
    """No subject: look ahead with a slow push-in."""
    return [{"t": 0.0, "yaw": round(yaw, 2), "pitch": -6, "roll": 0, "fov": 95, "ease": "ease"},
            {"t": round(dur, 3), "yaw": round(yaw, 2), "pitch": -4, "roll": 0, "fov": 80}]


def pick_windows(samples, track, start, end, max_len, min_len=2.5, target=5.0):
    """Split a long mark into the strongest few windows where the subject is clearly in view."""
    dur = end - start
    if dur <= max_len:
        return [(start, end)]
    n = max(1, min(4, int(math.ceil(dur / 12.0))))
    if track is None or track.get("kind") == "point":
        step = dur / n
        return [(start + i * step + (step - target) / 2, start + i * step + (step + target) / 2) for i in range(n)] \
            if step > target else [(start, start + target)]
    pts = track["points"]

    def score(a, b):
        return sum(p["score"] * min(p["size"], 40) for p in pts if a <= p["t"] <= b)
    cands = []
    t = start
    while t + target <= end + 1e-6:
        cands.append((score(t, t + target), t))
        t += 0.5
    cands.sort(reverse=True)
    chosen = []
    for sc, t in cands:
        if sc <= 0:
            break
        if all(t + target + 1.0 <= c or t >= c + target + 1.0 for c in chosen):
            chosen.append(t)
        if len(chosen) >= n:
            break
    if not chosen:
        chosen = [start]
    return sorted((t, min(end, t + target)) for t in chosen if min(end, t + target) - t >= min_len) or [(start, min(end, start + target))]
