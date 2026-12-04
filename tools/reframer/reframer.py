#!/usr/bin/env python3
"""reframer: keyframed 360 -> flat reframing for stitched equirect footage.

  python reframer.py setup                                             create .venv, install deps, check the machine
  python reframer.py doctor                                            re-check ffmpeg, GPU, encoders
  python reframer.py init    DAYFOLDER                                 new edit.json listing LRVs to mark and 360 files
  python reframer.py probe   FILE
  python reframer.py scan    FILE [--out DIR]                          per-second loudness + motion, top moments
  python reframer.py sheet   FILE [--every 5] [--start S] [--end S] [--exact] [--raw] [--out DIR]
  python reframer.py look    FILE --t 12.5 --yaw 40 --pitch -10 --fov 80 [-o look.png]
  python reframer.py look    PROJECT --shot NAME --t 2.0 [-o look.png]  one frame of a shot, as rendered
  python reframer.py check   PROJECT                                   validate a project file
  python reframer.py review  PROJECT [--shot NAME] [--frames 6]        filmstrip per shot for checking moves
  python reframer.py proxy   PROJECT                                   make preview proxies for the editor
  python reframer.py edit    PROJECT                                   open the keyframe editor in the browser
  python reframer.py render  PROJECT [--shot NAME] [--draft] [--engine auto|gpu|ffmpeg]
  python reframer.py track   FILE --start S --end S                    faces / people / dogs over a range
  python reframer.py autodirect PROJECT [--mark M01 ...] [--style clean|insta] [--redo]
  python reframer.py move    PROJECT --shot NAME MOVE [--dur --direction --angle --at --turns --amount]
  python reframer.py stitch  VID.insv [--preview] [--size WxH] [--frames S-E]   Insta360 SDK (MediaSDKTest)
  python reframer.py relink  PROJECT                                   swap *_preview stitches for full-res ones

Every command except setup re-runs itself with the Python inside .venv next to this file, so
dependencies never touch the system Python. PROJECT is a shots JSON file (see CLAUDE.md).
"""
import argparse
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import camera

HERE = Path(__file__).resolve().parent
FFMPEG = os.environ.get("REFRAMER_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("REFRAMER_FFPROBE", "ffprobe")
HWACCEL = os.environ.get("REFRAMER_HWACCEL", "auto")  # set to "none" to force software decode
VENV = HERE / ".venv"


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def in_venv():
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


# ----------------------------------------------------------------------------- helpers

def die(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd, **kw):
    r = subprocess.run(cmd, **kw)
    if r.returncode != 0:
        die("command failed: " + " ".join(str(c) for c in cmd))
    return r


def hw_args():
    return [] if HWACCEL in ("", "none") else ["-hwaccel", HWACCEL]


def probe(path):
    path = str(path)
    if not os.path.exists(path):
        die(f"source not found: {path}")
    r = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        die(f"ffprobe failed on {path}: {r.stderr.strip()}")
    info = json.loads(r.stdout)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        die(f"no video stream in {path}")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate")
    if not rate or rate == "0/0":
        rate = v.get("r_frame_rate", "30/1")
    dur = float(v.get("duration") or info["format"].get("duration") or 0)
    return {
        "path": path, "width": int(v["width"]), "height": int(v["height"]), "pix_fmt": v.get("pix_fmt", "yuv420p"),
        "codec": v.get("codec_name"), "fps_str": rate, "fps": float(Fraction(rate)), "duration": dur,
        "has_audio": a is not None, "color_range": v.get("color_range"), "color_space": v.get("color_space"),
        "color_transfer": v.get("color_transfer"), "color_primaries": v.get("color_primaries"),
    }


def decode_format(pix_fmt):
    """Pick the planar format we ask ffmpeg for: (ffmpeg pix_fmt, (chroma_w_div, chroma_h_div, bytes))."""
    deep = bool(re.search(r"(p10|p12|p16|10le|12le|16le|p010|p016)", pix_fmt))
    if "444" in pix_fmt:
        return ("yuv444p16le", (1, 1, 2)) if deep else ("yuv444p", (1, 1, 1))
    if "422" in pix_fmt or "prores" in pix_fmt:
        return ("yuv422p16le", (2, 1, 2)) if deep else ("yuv422p", (2, 1, 1))
    return ("yuv420p16le", (2, 2, 2)) if deep else ("yuv420p", (2, 2, 1))


def color_args(info):
    """Carry the source's color tags through. Anything untagged is assumed to be BT.709 limited range,
    which is what Insta360 Studio exports."""
    defaults = {"color_range": "tv", "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709"}
    flags = {"color_range": "-color_range", "color_space": "-colorspace", "color_transfer": "-color_trc",
             "color_primaries": "-color_primaries"}
    out = []
    for key, flag in flags.items():
        val = info.get(key)
        out += [flag, val if val and val not in ("unknown", "unspecified", "reserved") else defaults[key]]
    return out


def fmt_time(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


_CAPS = None


def ffmpeg_caps():
    """What this ffmpeg build can do (cached)."""
    global _CAPS
    if _CAPS is None:
        def out(*args):
            r = subprocess.run([FFMPEG, "-hide_banner", *args], capture_output=True, text=True)
            return r.stdout + r.stderr
        enc, flt, hw = out("-encoders"), out("-filters"), out("-hwaccels")
        _CAPS = {
            "encoders": set(re.findall(r"^\s*V\S*\s+(\S+)", enc, re.M)),
            "filters": set(re.findall(r"^\s*\S+\s+(\S+)\s+\S+->\S+", flt, re.M)),
            "hwaccels": set(l.strip() for l in hw.splitlines()[1:] if l.strip()),
        }
    return _CAPS


def nvidia_ok():
    """True only if a CUDA decode/scale/NVENC chain actually runs here (compiled in is not enough)."""
    caps = ffmpeg_caps()
    if "nvidia" not in caps:
        caps["nvidia"] = False
        if "cuda" in caps["hwaccels"] and "scale_cuda" in caps["filters"] and "h264_nvenc" in caps["encoders"]:
            r = subprocess.run([FFMPEG, "-v", "error", "-init_hw_device", "cuda=cu", "-filter_hw_device", "cu",
                                "-f", "lavfi", "-i", "color=c=black:s=512x256:d=0.2", "-vf",
                                # NVENC rejects frames under ~145 px wide, so the test frame must be bigger than that
                                "format=nv12,hwupload,scale_cuda=256:128", "-c:v", "h264_nvenc", "-f", "null", "-"],
                               capture_output=True, text=True)
            caps["nvidia"] = r.returncode == 0
    return caps["nvidia"]


def cmd_setup(a):
    req = HERE / "requirements.txt"
    if not venv_python().exists():
        print(f"[setup] creating {VENV}", file=sys.stderr)
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
    vp = str(venv_python())
    print("[setup] installing requirements into the venv", file=sys.stderr)
    subprocess.check_call([vp, "-m", "pip", "install", "--disable-pip-version-check", "-q", "--upgrade", "pip"])
    subprocess.check_call([vp, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", str(req)])
    sys.exit(subprocess.call([vp, str(HERE / "reframer.py"), "doctor"]))


def cmd_doctor(a):
    ok = True
    print(f"python    {sys.version.split()[0]}  ({'venv' if in_venv() else 'NOT the reframer venv'}: {sys.executable})")
    if not shutil.which(FFMPEG) or not shutil.which(FFPROBE):
        print("ffmpeg    MISSING. Install it (winget install Gyan.FFmpeg) or set REFRAMER_FFMPEG / REFRAMER_FFPROBE")
        sys.exit(1)
    ver = subprocess.run([FFMPEG, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    print(f"ffmpeg    {ver}")
    caps = ffmpeg_caps()
    for need in ("prores_ks", "libx264"):
        if need not in caps["encoders"]:
            print(f"          missing encoder {need} (needed)")
            ok = False
    print(f"hw decode {', '.join(sorted(caps['hwaccels'])) or 'none'}")
    nv = nvidia_ok()
    print(f"proxies   {'NVIDIA GPU path (decode, scale, encode on the GPU)' if nv else 'CPU scale + x264 (slower on long 8K files)'}")
    for mod in ("numpy", "PIL", "moderngl", "cv2"):
        try:
            m = __import__(mod)
            print(f"{mod:9} {getattr(m, '__version__', 'ok')}")
        except ImportError:
            print(f"{mod:9} MISSING (run: python reframer.py setup)")
            ok = False
    try:
        from gpu_render import make_context
        ctx = make_context()
        print(f"opengl    {ctx.info.get('GL_RENDERER')} (max texture {ctx.info.get('GL_MAX_TEXTURE_SIZE')})")
        if int(ctx.info.get("GL_MAX_TEXTURE_SIZE", 0)) < 7680:
            print("          max texture is below 7680: 8K sources will use the slow ffmpeg engine")
        ctx.release()
    except Exception as e:  # noqa: BLE001
        print(f"opengl    unavailable ({e}). Renders will use the slow CPU engine.")
    exe = sdk_exe()
    if exe:
        models = sdk_bin() / "models"
        print(f"insta360  {exe} (built from the SDK source) using {sdk_bin()}" +
              ("" if models.exists() else "\n          no models/ folder in the SDK bin (AI stitch, denoise, ColorPlus won't work)"))
    elif sdk_bin():
        print(f"insta360  MediaSDK found at {sdk_root()}, but MediaSDKTest isn't built yet. Run: rf build-sdk")
    else:
        print(f"insta360  no MediaSDK under {sdk_dir()} (stitching uses Insta360 Studio exports instead)")
    try:
        import track
        track.ensure_models()
        import cv2
        print(f"tracking  OpenCV {cv2.__version__}, face + person/dog models ready")
    except Exception as e:  # noqa: BLE001
        print(f"tracking  unavailable ({e})")
    print("ready" if ok else "NOT ready")
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------- project

def load_project(path):
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        proj = json.load(f)
    proj["_path"] = str(path)
    proj["_dir"] = str(path.parent)
    return proj


def resolve_path(proj, p):
    p = Path(p)
    return str(p if p.is_absolute() else Path(proj["_dir"]) / p)


def shot_source(proj, shot):
    src = shot.get("source") or proj.get("source")
    if not src:
        die(f"shot '{shot.get('name')}' has no source and the project has no default source")
    return resolve_path(proj, src)


def output_settings(proj, draft):
    o = dict(proj.get("output") or {})
    w, h = int(o.get("width", 3840)), int(o.get("height", 2160))
    if draft:
        scale = min(1.0, 1280.0 / max(w, h))
        w, h = int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)
    if w % 2 or h % 2:
        die("output width and height must be even")
    return w, h, (o.get("codec") or "prores_hq"), resolve_path(proj, o.get("dir") or "renders")


def find_shots(proj, name=None):
    shots = proj.get("shots") or []
    if name is None:
        return list(enumerate(shots))
    hits = [(i, s) for i, s in enumerate(shots) if s.get("name") == name]
    if not hits:
        die(f"no shot named '{name}'. shots: {[s.get('name') for s in shots]}")
    return hits


def validate(proj, quiet=False):
    problems, sources = [], {}
    names = set()
    for i, s in enumerate(proj.get("shots") or []):
        tag = f"shot {i} ({s.get('name')})"
        if not s.get("name"):
            problems.append(f"{tag}: missing name")
        elif s["name"] in names:
            problems.append(f"{tag}: duplicate name")
        names.add(s.get("name"))
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", s.get("name") or "x"):
            problems.append(f"{tag}: name should use only letters, digits, _ and -")
        try:
            src = shot_source(proj, s)
        except SystemExit:
            problems.append(f"{tag}: no source")
            continue
        if src not in sources:
            sources[src] = probe(src) if os.path.exists(src) else None
        info = sources[src]
        if info is None:
            problems.append(f"{tag}: source not found: {src}")
            continue
        if is_raw(src, info):
            problems.append(f"{tag}: {Path(src).name} is a raw camera file (.lrv/.insv or not 2:1). Shots need a stitched 360 source; raw files are for marking only")
        t_in, t_out = float(s.get("in", 0)), float(s.get("out", 0))
        if not (0 <= t_in < t_out):
            problems.append(f"{tag}: need 0 <= in < out (got {t_in}, {t_out})")
        if info["duration"] and t_out > info["duration"] + 0.05:
            problems.append(f"{tag}: out {t_out:.2f}s is past the end of the source ({info['duration']:.2f}s)")
        try:
            ks = camera.prepare(s.get("keyframes"))
        except Exception as e:  # noqa: BLE001
            problems.append(f"{tag}: bad keyframes: {e}")
            continue
        speed = float(s.get("speed", 1.0))
        if not 0.05 <= speed <= 32:
            problems.append(f"{tag}: speed {speed} outside 0.05-32")
        mb = float(s.get("motion_blur", (proj.get("output") or {}).get("motion_blur", 0)))
        if not 0 <= mb <= 360:
            problems.append(f"{tag}: motion_blur is a shutter angle, 0-360 (got {mb})")
        for k in ks:
            if not 0 <= k["distance"] <= 1:
                problems.append(f"{tag}: distance {k['distance']} outside 0-1 (0 normal lens, 1 tiny planet)")
            if k["t"] < 0 or k["t"] > (t_out - t_in) + 1e-6:
                problems.append(f"{tag}: keyframe t={k['t']} is outside the shot (0..{t_out - t_in:.2f}s, t is relative to in)")
            if not camera.FOV_MIN <= k["fov"] <= camera.FOV_MAX:
                problems.append(f"{tag}: fov {k['fov']} outside {camera.FOV_MIN}-{camera.FOV_MAX}")
    for i, m in enumerate(proj.get("marks") or []):
        tag = f"mark {i} ({m.get('id')})"
        src = resolve_path(proj, m["source"]) if m.get("source") else (resolve_path(proj, proj["source"]) if proj.get("source") else None)
        if not src or not os.path.exists(src):
            problems.append(f"{tag}: source not found: {src}")
            continue
        if src not in sources:
            sources[src] = probe(src)
        a0, a1 = float(m.get("start", 0)), float(m.get("end", 0))
        if not 0 <= a0 < a1:
            problems.append(f"{tag}: need 0 <= start < end")
        if m.get("focus", "auto") not in FOCUS_KINDS:
            problems.append(f"{tag}: focus must be one of {FOCUS_KINDS}")
    if not quiet:
        print("ok" if not problems else "\n".join(problems))
    return problems, sources


FOCUS_KINDS = ("auto", "face", "dog", "person", "point", "none")


def is_raw(path, info=None):
    """Camera files and anything that isn't a 2:1 equirect can be viewed and marked but not reframed."""
    if Path(path).suffix.lower() in (".lrv", ".insv"):
        return True
    info = info or probe(path)
    return abs(info["width"] / info["height"] - 2.0) > 0.02


def mark_source(proj, m):
    src = m.get("source") or proj.get("source")
    if not src:
        die(f"mark '{m.get('id')}' has no source and the project has no default source")
    return resolve_path(proj, src)


# ----------------------------------------------------------------------------- render

ENCODERS = {
    "prores_hq": (["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"], ".mov", "422"),
    "prores": (["-c:v", "prores_ks", "-profile:v", "2", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"], ".mov", "422"),
    "h265_10bit": (["-c:v", "libx265", "-x265-params", "log-level=error", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"], ".mp4", "420"),
    # NVENC on the GPU: several times faster than x265 at 4K; cq 16 keeps it visually transparent
    "h265_nvenc": (["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "16", "-b:v", "0",
                    "-maxrate", "250M", "-bufsize", "500M", "-profile:v", "main10", "-pix_fmt", "p010le", "-tag:v", "hvc1"], ".mp4", "420"),
    "draft": (["-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p"], ".mp4", "420"),
}


def audio_args(codec):
    return ["-c:a", "pcm_s24le"] if codec.startswith("prores") else ["-c:a", "aac", "-b:a", "256k"]


def encoder_cmd(info, out_w, out_h, in_pix, out_fps_str, t_in, dur, codec, out_path, with_audio):
    venc, _, _ = ENCODERS[codec]
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", in_pix, "-s", f"{out_w}x{out_h}",
           "-r", out_fps_str, "-i", "-"]
    if with_audio:
        cmd += ["-ss", f"{t_in:.6f}", "-t", f"{dur:.6f}", "-i", info["path"], "-map", "0:v", "-map", "1:a:0"]
        cmd += audio_args(codec) + ["-shortest"]
    cmd += venc + color_args(info) + [out_path]
    return cmd


def out_fps_of(proj, info):
    f = (proj.get("output") or {}).get("fps")
    if not f:
        return info["fps_str"], info["fps"]
    fr = Fraction(str(f)).limit_denominator(1001)
    return f"{fr.numerator}/{fr.denominator}", float(fr)


class ShotPlan:
    """Maps output frames to (source frame, camera, weight) samples. Handles speed and motion blur."""

    def __init__(self, shot, info, keys, out_fps, out_w, default_blur=0.0):
        self.keys = keys
        self.src_fps = info["fps"]
        self.out_fps = out_fps
        self.out_w = out_w
        self.t_in, self.t_out = float(shot["in"]), float(shot["out"])
        self.speed = float(shot.get("speed", 1.0))
        self.shutter = float(shot.get("motion_blur", default_blur)) / 360.0
        self.n_out = max(1, int(round((self.t_out - self.t_in) / self.speed * out_fps)))
        self.n_src = max(1, int(math.ceil((self.t_out - self.t_in) * self.src_fps)) + 1)

    def _src_idx(self, s):
        return max(0, min(self.n_src - 1, int(round(s * self.src_fps))))

    def samples(self, j):
        tau = j / self.out_fps
        if self.shutter <= 0:
            s = tau * self.speed
            return [(self._src_idx(s), camera.sample(self.keys, s), 1.0)]
        win = self.shutter / self.out_fps
        a, b = (tau - win / 2) * self.speed, (tau + win / 2) * self.speed
        ca, cb = camera.sample(self.keys, max(0.0, a)), camera.sample(self.keys, b)
        dang = max(abs(camera.wrap180(cb["yaw"] - ca["yaw"])) * math.cos(math.radians(ca["pitch"])),
                   abs(cb["pitch"] - ca["pitch"]), abs(cb["roll"] - ca["roll"]) * 0.6,
                   abs(cb["fov"] - ca["fov"]) * 0.5, abs(cb["distance"] - ca["distance"]) * 90)
        px = dang * self.out_w / max(ca["fov"], 1.0)
        n_frames_in_window = int(round((b - a) * self.src_fps)) + 1
        k = max(1, min(48, max(int(math.ceil(px / 1.5)), n_frames_in_window if self.speed > 1 else 1)))
        out = []
        for i in range(k):
            s = max(0.0, a + (b - a) * ((i + 0.5) / k))
            out.append((self._src_idx(s), camera.sample(self.keys, s), 1.0 / k))
        return out

    def uses_gpu_features(self):
        return self.speed != 1.0 or self.shutter > 0 or any(k["distance"] > 0 for k in self.keys)


def render_gpu(info, plan, out_w, out_h, codec, out_fps_str, out_path):
    from gpu_render import GLReframer
    dec_pix, src_fmt = decode_format(info["pix_fmt"])
    out_chroma = ENCODERS[codec][2]
    gl = GLReframer(info["width"], info["height"], src_fmt, out_w, out_h, out_chroma)
    enc_pix = "yuv422p16le" if out_chroma == "422" else "yuv420p16le"
    dec_cmd = [FFMPEG, "-v", "error"] + hw_args() + ["-ss", f"{plan.t_in:.6f}", "-i", info["path"],
               "-map", "0:v:0", "-frames:v", str(plan.n_src), "-f", "rawvideo", "-pix_fmt", dec_pix, "-"]
    with_audio = info["has_audio"] and plan.speed == 1.0
    dur = plan.n_out / plan.out_fps
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=0)
    enc = subprocess.Popen(encoder_cmd(info, out_w, out_h, enc_pix, out_fps_str, plan.t_in, dur, codec, out_path,
                                       with_audio), stdin=subprocess.PIPE)
    q_in, q_out = queue.Queue(maxsize=4), queue.Queue(maxsize=3)

    def reader():
        size, idx = gl.frame_in, 0
        while True:
            buf = bytearray(size)
            mv, got = memoryview(buf), 0
            while got < size:
                n = dec.stdout.readinto(mv[got:])
                if not n:
                    break
                got += n
            if got < size:
                q_in.put(None)
                return
            q_in.put((idx, buf))
            idx += 1

    failed = threading.Event()

    def writer():
        while True:
            b = q_out.get()
            if b is None:
                break
            if failed.is_set():
                continue  # keep draining so the render loop never blocks
            try:
                enc.stdin.write(b)
            except OSError:
                failed.set()
        try:
            enc.stdin.close()
        except OSError:
            pass

    tr, tw = threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)
    tr.start(), tw.start()
    frames, eof, last_idx, done, t0 = {}, False, -1, 0, time.time()
    try:
        for j in range(plan.n_out):
            if failed.is_set():
                break
            samples = plan.samples(j)
            need_hi, need_lo = max(s[0] for s in samples), min(s[0] for s in samples)
            while not eof and last_idx < need_hi:
                item = q_in.get()
                if item is None:
                    eof = True
                    break
                last_idx = item[0]
                if item[0] >= need_lo:
                    frames[item[0]] = item[1]
            for k in [k for k in frames if k < need_lo]:
                del frames[k]
            if not frames:
                break
            gl.clear()
            current = None
            for idx, cam, w in sorted(samples, key=lambda x: x[0]):
                idx = idx if idx in frames else max(frames)  # source ran short: hold its last frame
                if idx != current:
                    gl.upload(frames[idx])
                    current = idx
                gl.draw(cam, w)
            q_out.put(gl.read())
            done = j + 1
            if done % 30 == 0 or done == plan.n_out:
                el = time.time() - t0
                print(f"\r  frame {done}/{plan.n_out}  {done / el:5.1f} fps", end="", file=sys.stderr, flush=True)
    finally:
        q_out.put(None)
        tw.join()
        if dec.poll() is None:
            dec.kill()
        # drain so the reader thread can exit
        try:
            while q_in.get_nowait() is not None:
                pass
        except queue.Empty:
            pass
        dec.wait()
        enc.wait()
        gl.release()
    print("", file=sys.stderr)
    if failed.is_set() or enc.returncode != 0:
        die("encoder failed (see the ffmpeg message above)")
    if done == 0:
        die("decoder produced no frames (check the in point and the source)")
    if done < plan.n_out:
        print(f"  note: source ended after {done} of {plan.n_out} frames", file=sys.stderr)


def render_ffmpeg(info, plan, out_w, out_h, codec, out_path, interp="lanczos"):
    """CPU fallback through v360. Same projection, much slower when the camera moves every frame,
    and no tiny planet, speed changes or motion blur."""
    fps = info["fps"]
    n_frames = plan.n_out
    lines, last = [], None
    for k in range(n_frames):
        c = camera.sample(plan.keys, k / fps)
        vals = {"yaw": c["yaw"], "pitch": c["pitch"], "roll": c["roll"],
                "d_fov": camera.dfov_from_hfov(c["fov"], out_w, out_h)}
        if last is None:
            first, last = vals, vals
            continue
        changed = [f"v360 {key} {val:.5f}" for key, val in vals.items() if abs(val - last[key]) > 1e-6]
        if changed:
            lines.append(f"{max(0.0, (k - 0.5) / fps):.6f} " + ", ".join(changed) + ";")
        last = vals
    vf = (f"v360=e:flat:yaw={first['yaw']:.5f}:pitch={first['pitch']:.5f}:roll={first['roll']:.5f}"
          f":d_fov={first['d_fov']:.5f}:w={out_w}:h={out_h}:interp={interp}:reset_rot=1")
    tmp = None
    if lines:
        tmp = Path(out_path).with_suffix(".cmds.txt")
        tmp.write_text("\n".join(lines) + "\n")
        vf = f"sendcmd=f='{tmp.name}'," + vf
    venc, _, _ = ENCODERS[codec]
    dur = n_frames / fps
    cmd = [FFMPEG, "-v", "error", "-stats", "-y"] + hw_args() + ["-ss", f"{plan.t_in:.6f}", "-i", info["path"],
           "-frames:v", str(n_frames), "-t", f"{dur:.6f}", "-vf", vf, "-map", "0:v:0"]
    if info["has_audio"]:
        cmd += ["-map", "0:a:0"] + audio_args(codec)
    cmd += venc + color_args(info) + [str(Path(out_path).resolve())]
    try:
        run(cmd, cwd=str(Path(out_path).parent))
    finally:
        if tmp and tmp.exists():
            tmp.unlink()


def gpu_available():
    try:
        import moderngl  # noqa: F401
        from gpu_render import make_context
        make_context().release()
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def render_stamp(shot, proj, w, h, codec):
    """What a render depends on, so export only re-renders shots that changed."""
    import hashlib
    src = shot_source(proj, shot)
    key = json.dumps({"shot": shot, "w": w, "h": h, "codec": codec, "out": proj.get("output"),
                      "src": [src, os.path.getmtime(src) if os.path.exists(src) else 0]}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()


def cmd_export(a):
    """The whole job after marking: stitch each marked moment in full resolution (only the marked
    seconds), make the AI angles for marks that don't have shots yet, and render every new or
    changed shot. Re-running is cheap: finished work is kept."""
    proj = load_project(a.project)
    if not proj.get("marks"):
        die("no marks yet: mark the good parts in the editor first")
    exe = sdk_exe()
    todo = [m for m in proj["marks"] if not ((m.get("stitched") or {}).get("file")
                                            and os.path.exists(resolve_path(proj, m["stitched"]["file"])))]
    if todo:
        if not exe:
            die("the Insta360 SDK isn't built yet. Run: rf build-sdk")
        st = argparse.Namespace(inputs=[a.project], mark=[m["id"] for m in todo], stitch_type="optflow", no_flowstate=False,
                                direction_lock=False, no_fusion=False, denoise=a.denoise, size=None, extra=None, force=False)
        stitch_marks(st, exe)
    proj = load_project(a.project)
    have = {(s.get("auto") or {}).get("mark") for s in proj.get("shots") or []}
    new = [m["id"] for m in proj["marks"] if m["id"] not in have]
    if new:
        cmd_autodirect(argparse.Namespace(project=a.project, mark=new, redo=False, redo_analysis=False, style="angles",
                                          fps=3.0, max_len=7.0, tol=1.5))
    cmd_render(argparse.Namespace(project=a.project, shot=None, draft=False, engine="auto", changed_only=True))
    proj = load_project(a.project)
    _, _, _, out_dir = output_settings(proj, False)
    print(f"[export] {len(proj.get('shots') or [])} shots in {out_dir}", file=sys.stderr)


def cmd_render(a):
    proj = load_project(a.project)
    problems, sources = validate(proj, quiet=True)
    if problems:
        die("project has problems:\n  " + "\n  ".join(problems))
    out_w, out_h, codec, out_dir = output_settings(proj, a.draft)
    if a.draft:
        codec = "draft"
        out_dir = os.path.join(out_dir, "drafts")
    if codec not in ENCODERS:
        die(f"unknown codec '{codec}'. use one of {list(ENCODERS)}")
    os.makedirs(out_dir, exist_ok=True)
    engine = a.engine
    if engine == "auto":
        ok, why = gpu_available()
        engine = "gpu" if ok else "ffmpeg"
        if not ok:
            print(f"[render] GPU engine unavailable ({why}); using ffmpeg v360 on the CPU", file=sys.stderr)
    default_blur = float((proj.get("output") or {}).get("motion_blur", 0))
    rec = Path(out_dir) / ".rendered.json"
    rendered = json.loads(rec.read_text()) if rec.exists() else {}
    for idx, shot in find_shots(proj, a.shot):
        info = sources[shot_source(proj, shot)]
        out_fps_str, out_fps = out_fps_of(proj, info)
        plan = ShotPlan(shot, info, camera.prepare(shot.get("keyframes")), out_fps, out_w, default_blur)
        if engine == "ffmpeg" and (plan.uses_gpu_features() or abs(out_fps - info["fps"]) > 1e-3):
            die(f"shot '{shot['name']}' uses tiny planet, speed, motion blur or a different frame rate; "
                "those need the GPU engine")
        if plan.speed < 1 and info["fps"] * plan.speed < out_fps * 0.99:
            print(f"  note: {shot['name']} plays at {plan.speed}x from {info['fps']:.0f} fps footage, so frames "
                  f"repeat. Slow motion needs footage shot at {out_fps / plan.speed:.0f} fps or more.", file=sys.stderr)
        ext = ENCODERS[codec][1]
        out_path = os.path.join(out_dir, f"{idx + 1:02d}_{shot['name']}{ext}")
        stamp = render_stamp(shot, proj, out_w, out_h, codec)
        if getattr(a, "changed_only", False) and os.path.exists(out_path) and rendered.get(Path(out_path).name) == stamp:
            print(f"[render] {shot['name']}: unchanged, keeping {Path(out_path).name}", file=sys.stderr)
            continue
        extra = []
        if plan.speed != 1:
            extra.append(f"{plan.speed}x, no audio")
        if plan.shutter > 0:
            extra.append(f"motion blur {plan.shutter * 360:.0f} deg")
        print(f"[render] {shot['name']}: {fmt_time(plan.t_in)}-{fmt_time(plan.t_out)} -> {plan.n_out} frames "
              f"@ {out_fps:.3f} fps -> {out_path} [{engine}, {codec}, {out_w}x{out_h}{', ' + ', '.join(extra) if extra else ''}]",
              file=sys.stderr)
        t0 = time.time()
        if engine == "gpu":
            render_gpu(info, plan, out_w, out_h, codec, out_fps_str, out_path)
        else:
            render_ffmpeg(info, plan, out_w, out_h, codec, out_path, interp="line" if a.draft else "lanczos")
        rendered[Path(out_path).name] = stamp
        (Path(out_dir) / ".rendered.json").write_text(json.dumps(rendered, indent=1))
        print(f"[render] done in {time.time() - t0:.1f}s", file=sys.stderr)


# ----------------------------------------------------------------------------- scouting

def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def grid_overlay(img, label):
    """Draw yaw/pitch gridlines on an equirect frame so positions can be read straight off it."""
    from PIL import ImageDraw
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    f = _font(max(12, W // 64))
    for lon in range(-180, 181, 30):
        x = (lon / 360 + 0.5) * W
        d.line([(x, 0), (x, H)], fill=(255, 255, 0, 200 if lon == 0 else 110), width=3 if lon == 0 else 1)
        if -180 < lon <= 180:
            txt = f"{lon:+d}" if lon else "0"
            d.text((x + 3, 3), txt, font=f, fill=(255, 255, 0, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    for lat in (-60, -30, 0, 30, 60):
        y = (0.5 - lat / 180) * H
        d.line([(0, y), (W, y)], fill=(0, 255, 255, 170 if lat == 0 else 90), width=2 if lat == 0 else 1)
        d.text((3, y + 2), f"{lat:+d}" if lat else "0", font=f, fill=(0, 255, 255, 255), stroke_width=2,
               stroke_fill=(0, 0, 0, 255))
    d.text((W // 2 - 60, H - f.size - 10), label, font=f, fill=(255, 255, 255, 255), stroke_width=3,
           stroke_fill=(0, 0, 0, 255))
    return img


def tile(images, cols, out_path):
    from PIL import Image
    w, h = images[0].size
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (w * cols, h * rows), (20, 20, 20))
    for i, im in enumerate(images):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(out_path, quality=88)


RAW_EXTS = (".lrv", ".insv")


def cmd_sheet(a):
    from PIL import Image, ImageDraw
    info = probe(a.source)
    every = float(a.every)
    w = int(a.width)
    t0 = float(a.start or 0)
    t1 = float(a.end) if a.end else info["duration"]
    if t1 <= t0:
        die("--end must be after --start")
    raw = a.raw or Path(a.source).suffix.lower() in RAW_EXTS or abs(info["width"] / info["height"] - 2.0) > 0.02
    tag = f"_{int(t0)}-{int(t1)}s" if (a.start or a.end) else ""
    out_dir = Path(a.out or (Path(a.source).with_suffix("").as_posix() + "_sheets" + tag))
    tmp = out_dir / "_frames"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    sel = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{every - 0.01})'"
    scale = f"scale={w}:-2:flags=bicubic" if raw else f"scale={w}:{w // 2}:flags=bicubic"
    vf = f"{sel},{scale},showinfo"
    exact = a.exact or every <= 1.0  # sub-second sampling needs every frame decoded, not just keyframes
    skip = [] if exact else ["-skip_frame", "nokey"]
    span = ["-ss", f"{t0:.3f}"] if t0 > 0 else []
    print(f"[sheet] every {every}s over {t0:.1f}-{t1:.1f}s of {info['width']}x{info['height']} "
          f"({'every frame decoded' if exact else 'keyframes only, fast; times snap to keyframes'})"
          f"{'; raw camera view, no grid' if raw else ''}", file=sys.stderr)
    r = subprocess.run([FFMPEG, "-v", "info", "-nostats"] + skip + hw_args() + span + ["-i", a.source,
                        "-t", f"{t1 - t0:.3f}", "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough", "-q:v", "3",
                        str(tmp / "f_%05d.jpg")], capture_output=True, text=True)
    if r.returncode != 0:
        die("ffmpeg failed while sampling frames:\n" + r.stderr[-2000:])
    times = [t0 + float(m) for m in re.findall(r"Parsed_showinfo.*?pts_time:\s*(-?[0-9.]+)", r.stderr)]
    frames = sorted(tmp.glob("f_*.jpg"))
    if not frames:
        die("no frames extracted")
    if len(times) != len(frames):
        times = [t0 + i * every for i in range(len(frames))]
    per = int(a.per_sheet)
    f = _font(max(14, w // 50))
    sheets = []
    for start in range(0, len(frames), per):
        ims = []
        for j, p in enumerate(frames[start:start + per]):
            im = Image.open(p).convert("RGB")
            label = f"t={times[start + j]:.1f}s [{fmt_time(times[start + j])}]"
            if raw:
                ImageDraw.Draw(im).text((8, 6), label, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
            else:
                im = grid_overlay(im, label)
            ims.append(im)
        out = out_dir / f"sheet_{start // per + 1:03d}.jpg"
        tile(ims, 2, out)
        sheets.append((out, [round(t, 2) for t in times[start:start + per]]))
    shutil.rmtree(tmp)
    index = {"source": a.source, "every": every, "start": t0, "end": t1, "duration": info["duration"],
             "raw_camera_view": raw, "sheets": [{"file": s.name, "times": ts} for s, ts in sheets]}
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))
    print(f"[sheet] {len(frames)} frames -> {len(sheets)} sheets in {out_dir}", file=sys.stderr)
    print(str(out_dir))


def _robust_z(x, win=61):
    """How unusual each value is against the surrounding minute (median/MAD, so long runs don't skew it)."""
    import numpy as np
    n = len(x)
    if n == 0:
        return x, x
    half = win // 2
    pad = np.pad(x, half, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(pad, win)[:n]
    med = np.median(view, axis=1)
    mad = np.median(np.abs(view - med[:, None]), axis=1) * 1.4826
    floor = max(1e-6, float(np.median(mad)) * 0.25)
    return (x - med) / np.maximum(mad, floor), med


def _windows(mask, pad, n):
    out, i = [], 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((max(0, i - pad), min(n, j + 1 + pad)))
            i = j + 1
        else:
            i += 1
    merged = []
    for a0, a1 in out:
        if merged and a0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], a1))
        else:
            merged.append((a0, a1))
    return merged


def cmd_scan(a):
    """Cheap whole-file pass: loudness and visual change per second, plus a ranked list of moments worth a look."""
    import numpy as np
    from PIL import Image, ImageDraw
    info = probe(a.source)
    if info["width"] > 4096:
        print("[scan] note: this is a full-resolution file. Scanning the camera's .lrv or the editor proxy is much faster.",
              file=sys.stderr)
    out_dir = Path(a.out or (Path(a.source).with_suffix("").as_posix() + "_scan"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[scan] {info['duration'] / 60:.1f} min of video", file=sys.stderr)
    vraw = subprocess.run([FFMPEG, "-v", "error"] + hw_args() + ["-i", a.source, "-map", "0:v:0", "-vf",
                           "fps=2,scale=64:32:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    fr = np.frombuffer(vraw, np.uint8)
    fr = fr[: len(fr) // 2048 * 2048].reshape(-1, 32, 64).astype(np.float32)
    n = int(math.ceil(len(fr) / 2)) if len(fr) else 0
    if n < 2:
        die("video too short to scan")
    d = np.concatenate([[0.0], np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))])
    d = np.pad(d, (0, n * 2 - len(d)), mode="edge")
    motion = d.reshape(n, 2).max(axis=1)
    bright = np.pad(fr.mean(axis=(1, 2)), (0, n * 2 - len(fr)), mode="edge").reshape(n, 2).mean(axis=1)
    loud = np.full(n, -90.0)
    if info["has_audio"]:
        araw = subprocess.run([FFMPEG, "-v", "error", "-i", a.source, "-map", "0:a:0", "-ac", "1", "-ar", "8000",
                               "-f", "s16le", "-"], capture_output=True).stdout
        au = np.frombuffer(araw[: len(araw) // 2 * 2], "<i2").astype(np.float32) / 32768.0
        m = min(n, len(au) // 8000)
        if m:
            rms = np.sqrt((au[: m * 8000].reshape(m, 8000) ** 2).mean(axis=1) + 1e-12)
            loud[:m] = 20 * np.log10(rms)
    (lz, lmed), (mz, mmed) = _robust_z(loud), _robust_z(motion)
    events = []
    # unusual for this stretch of footage AND big in absolute terms (+6 dB, or 1.6x the usual visual change)
    for kind, mask, score in (("loud", (lz > 3.0) & (loud > lmed + 6.0), lz),
                              ("motion spike", (mz > 3.0) & (motion > mmed * 1.6), mz)):
        for w0, w1 in _windows(mask, 3, n):
            events.append({"start": float(w0), "end": float(w1), "kind": kind, "score": round(float(score[w0:w1].max()), 1)})
    still_mask = (mz < -1.5) & (motion < mmed * 0.5)
    for w0, w1 in _windows(still_mask, 0, n):
        if w1 - w0 >= 6:
            events.append({"start": float(max(0, w0 - 3)), "end": float(min(n, w1 + 3)), "kind": "stopped / calm",
                           "score": round(float(-mz[w0:w1].mean()), 1)})
    events.sort(key=lambda e: -e["score"])
    top = sorted(events[: int(a.top)], key=lambda e: e["start"])
    with open(out_dir / "scan.csv", "w", encoding="utf-8") as fcsv:
        fcsv.write("second,loudness_dbfs,motion,brightness,loud_z,motion_z\n")
        for i in range(n):
            fcsv.write(f"{i},{loud[i]:.1f},{motion[i]:.2f},{bright[i]:.1f},{lz[i]:.2f},{mz[i]:.2f}\n")
    (out_dir / "events.json").write_text(json.dumps({"source": a.source, "duration": info["duration"], "events": top},
                                                    indent=2))
    # chart
    W, H = 1800, 520
    img = Image.new("RGB", (W, H), (16, 18, 22))
    dr = ImageDraw.Draw(img)
    fnt = _font(14)
    lanes = (("loudness (dBFS)", loud, (255, 176, 32), 30), ("visual change", motion, (79, 195, 247), 280))
    for e in top:
        x0, x1 = 60 + e["start"] / n * (W - 80), 60 + e["end"] / n * (W - 80)
        col = {"loud": (90, 60, 20), "motion spike": (20, 60, 90)}.get(e["kind"], (40, 70, 40))
        dr.rectangle([x0, 20, max(x0 + 2, x1), H - 40], fill=col)
    for name, series, col, y0 in lanes:
        lo, hi = float(np.percentile(series, 1)), float(np.percentile(series, 99.5))
        hi = hi if hi > lo else lo + 1
        pts = [(60 + i / n * (W - 80), y0 + 210 - (min(max(v, lo), hi) - lo) / (hi - lo) * 200) for i, v in enumerate(series)]
        dr.line(pts, fill=col, width=1)
        dr.text((64, y0), name, font=fnt, fill=col)
    step = 60 if n > 600 else 10
    for sec in range(0, n, step * (5 if n > 3600 else 1)):
        x = 60 + sec / n * (W - 80)
        dr.line([(x, H - 40), (x, H - 34)], fill=(140, 140, 140))
        dr.text((x - 14, H - 30), fmt_time(sec)[:5], font=fnt, fill=(160, 160, 160))
    img.save(out_dir / "scan.png")
    print(f"[scan] wrote {out_dir / 'scan.png'}, scan.csv, events.json", file=sys.stderr)
    print("moments worth a look (seconds):")
    for e in top:
        print(f"  {e['start']:7.0f}-{e['end']:<7.0f} [{fmt_time(e['start'])}]  {e['kind']:<15} score {e['score']}")


class Stills:
    """Single reframed frames for look/review/autodirect checks. Uses the GPU renderer when it can, so
    tiny planet frames look exactly like the render; falls back to ffmpeg v360 for normal lenses."""

    def __init__(self):
        self._gl = {}
        self._gpu = None

    def grab(self, src, t, cam, w, h, out_png):
        if self._gpu is None:
            self._gpu = gpu_available()[0]
        if not self._gpu:
            if cam.get("distance", 0) > 0:
                die("tiny planet stills need the GPU renderer")
            vf = (f"v360=e:flat:yaw={cam['yaw']:.4f}:pitch={cam['pitch']:.4f}:roll={cam['roll']:.4f}"
                  f":d_fov={camera.dfov_from_hfov(cam['fov'], w, h):.4f}:w={w}:h={h}:interp=cubic:reset_rot=1")
            run([FFMPEG, "-v", "error", "-y"] + hw_args() + ["-ss", f"{max(0, t):.4f}", "-i", src, "-frames:v", "1",
                "-vf", vf, "-update", "1", out_png])
            return
        from gpu_render import GLReframer
        info = probe(src)
        dec_pix, src_fmt = decode_format(info["pix_fmt"])
        key = (src, w, h)
        if key not in self._gl:
            for g in self._gl.values():
                g.release()
            self._gl = {key: GLReframer(info["width"], info["height"], src_fmt, w, h, "422")}
        gl = self._gl[key]
        r = subprocess.run([FFMPEG, "-v", "error"] + hw_args() + ["-ss", f"{max(0, t):.4f}", "-i", src, "-map", "0:v:0",
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", dec_pix, "-"], capture_output=True)
        if len(r.stdout) < gl.frame_in:
            die(f"could not decode a frame at {t:.2f}s of {src}")
        out = gl.render(r.stdout[:gl.frame_in], cam)
        # raw YUV carries no color tags, so tell the RGB conversion which matrix and range the source uses
        tags = dict(zip(color_args(info)[0::2], color_args(info)[1::2]))
        matrix = {"bt709": "bt709", "bt470bg": "bt601", "smpte170m": "bt601", "bt2020nc": "bt2020", "bt2020c": "bt2020"}.get(
            tags.get("-colorspace"), "bt709")
        rng = "full" if tags.get("-color_range") in ("pc", "jpeg") else "limited"
        p = subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv422p16le", "-s", f"{w}x{h}",
                            "-i", "-", "-vf", f"scale=in_color_matrix={matrix}:in_range={rng},format=rgb24",
                            "-frames:v", "1", "-update", "1", out_png], input=out)
        if p.returncode != 0:
            die("could not write " + out_png)


STILLS = Stills()


def still(src, t, yaw, pitch, roll, fov, w, h, out_png, distance=0.0):
    STILLS.grab(src, t, {"yaw": yaw, "pitch": pitch, "roll": roll, "fov": fov, "distance": distance}, w, h, out_png)


def cmd_look(a):
    w, h = (int(x) for x in a.size.lower().split("x"))
    if a.source.lower().endswith(".json"):
        proj = load_project(a.source)
        if not a.shot:
            die("--shot is required when looking at a project")
        _, shot = find_shots(proj, a.shot)[0]
        ow, oh, _, _ = output_settings(proj, False)
        h = int(round(w * oh / ow / 2) * 2)
        c = camera.sample(camera.prepare(shot.get("keyframes")), a.t)
        src, t = shot_source(proj, shot), float(shot["in"]) + a.t
    else:
        c = {"yaw": a.yaw, "pitch": a.pitch, "roll": a.roll, "fov": a.fov, "distance": a.distance}
        src, t = a.source, a.t
    out = a.o or "look.png"
    still(src, t, c["yaw"], c["pitch"], c["roll"], c["fov"], w, h, out, c.get("distance", 0.0))
    print(f"{out}  t={t:.2f}s yaw={c['yaw']:.1f} pitch={c['pitch']:.1f} roll={c['roll']:.1f} fov={c['fov']:.1f} "
          f"distance={c.get('distance', 0):.2f}")


def cmd_review(a):
    from PIL import Image, ImageDraw
    proj = load_project(a.project)
    ow, oh, _, out_dir = output_settings(proj, False)
    w = 480
    h = int(round(w * oh / ow / 2) * 2)
    rdir = Path(out_dir) / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    f = _font(16)
    for idx, shot in find_shots(proj, a.shot):
        keys = camera.prepare(shot.get("keyframes"))
        src = shot_source(proj, shot)
        dur = float(shot["out"]) - float(shot["in"])
        n = max(2, int(a.frames))
        ims = []
        for j in range(n):
            t = dur * j / (n - 1) * 0.999
            c = camera.sample(keys, t)
            p = rdir / f"_tmp_{j}.png"
            still(src, float(shot["in"]) + t, c["yaw"], c["pitch"], c["roll"], c["fov"], w, h, str(p), c["distance"])
            im = Image.open(p).convert("RGB")
            ImageDraw.Draw(im).text((6, 4), f"+{t:.1f}s y{c['yaw']:.0f} p{c['pitch']:.0f} f{c['fov']:.0f}", font=f,
                                    fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            ims.append(im)
            p.unlink()
        out = rdir / f"{idx + 1:02d}_{shot['name']}.jpg"
        tile(ims, min(3, n), out)
        print(out)


def proxy_path(proj, src):
    stem = Path(src).stem
    return os.path.join(proj["_dir"], "proxies", f"{stem}_proxy.mp4")


def make_proxy(src, dst, width=2880):
    """Low-res H.264 copy for the browser editor and for fast scouting. This is a full pass over the source,
    so on NVIDIA it runs decode, scale and encode on the GPU; otherwise it falls back to CPU scaling + x264."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    info = probe(src)
    width = min(width, info["width"]) // 4 * 4  # never upscale small sources
    height = int(round(width * info["height"] / info["width"] / 2) * 2)  # raw camera files keep their shape
    size = f"{width}:{height}"
    audio = (["-c:a", "aac", "-b:a", "160k"] if info["has_audio"] else ["-an"])
    tail = ["-g", "15", "-movflags", "+faststart"] + color_args(info) + audio
    attempts = []
    if nvidia_ok():
        attempts.append(("NVIDIA GPU", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", src,
                                        "-vf", f"scale_cuda={size}:format=nv12", "-c:v", "h264_nvenc", "-preset", "p4",
                                        "-rc", "vbr", "-cq", "23", "-b:v", "0"]))
    attempts.append(("CPU", hw_args() + ["-i", src, "-vf", f"scale={size}:flags=bicubic,format=yuv420p",
                                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]))
    part = dst + ".part.mp4"
    for label, mid in attempts:
        print(f"[proxy] {Path(src).name} -> {dst}  ({label}, {info['duration'] / 60:.1f} min of source)", file=sys.stderr)
        r = subprocess.run([FFMPEG, "-v", "error", "-stats", "-y"] + mid + tail + [part])
        if r.returncode == 0:
            os.replace(part, dst)
            return
        print(f"[proxy] {label} path failed, trying the next one", file=sys.stderr)
    die(f"could not make a proxy for {src}")


def project_sources(proj):
    """Every file the project touches: default source first, then extra "media" (e.g. LRVs to mark),
    then shot and mark sources."""
    srcs = []

    def add(p):
        if p and p not in srcs:
            srcs.append(p)
    if proj.get("source"):
        add(resolve_path(proj, proj["source"]))
    for m in proj.get("media") or []:
        add(resolve_path(proj, m))
    for s in proj.get("shots") or []:
        add(shot_source(proj, s))
    for m in proj.get("marks") or []:
        add(mark_source(proj, m))
    return srcs


def cmd_proxy(a):
    proj = load_project(a.project)
    for src in project_sources(proj):
        dst = proxy_path(proj, src)
        if os.path.exists(dst) and not a.force and os.path.getmtime(dst) >= os.path.getmtime(src):
            print(f"[proxy] up to date: {dst}", file=sys.stderr)
            continue
        make_proxy(src, dst)


def cmd_edit(a):
    if not a.web:  # the desktop app (default)
        import viewer
        sys.exit(viewer.run(a.project, selftest=a.selftest, t=a.t, yaw=a.yaw, pitch=a.pitch, fov=a.fov))
    import editor_server
    proj = load_project(a.project)
    for src in project_sources(proj):
        if editor_server.direct_ok(src, probe(src)):
            continue  # the browser plays the camera file itself; a proxy is made only if it can't
        dst = proxy_path(proj, src)
        if not os.path.exists(dst):
            make_proxy(src, dst)
    editor_server.serve(proj["_path"], port=a.port, open_browser=not a.no_browser)


# ----------------------------------------------------------------------------- tracking / autodirect

REC_RE = re.compile(r"(\d{8}_\d{6})_\d{2}_(\d{3})")


def recording_key(path):
    m = REC_RE.search(Path(path).name)
    return f"{m.group(1)}_{m.group(2)}" if m else None


def stitched_for(proj, src):
    """For a mark made on an .lrv/.insv, find a stitched 360 file of the same recording (same timeline).
    Returns (path, is_preview) or (None, None)."""
    if not is_raw(src):
        return src, False
    key = recording_key(src)
    if not key:
        return None, None
    roots = [Path(proj["_dir"]) / "360"] + ([Path(resolve_path(proj, proj["stitched_dir"]))] if proj.get("stitched_dir") else [])
    full, prev = None, None
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.glob("*.mp4")):
            if f.name.endswith(".part.mp4"):
                continue  # a stitch that's still running or failed
            k = recording_key(f)
            if k != key:
                continue
            if f.stem.endswith("_preview"):
                prev = prev or str(f)
            else:
                full = full or str(f)
    if full:
        return full, False
    if prev:
        return prev, True
    return None, None


def rel_ref(proj, path):
    try:
        return Path(path).resolve().relative_to(Path(proj["_dir"])).as_posix()
    except ValueError:
        return Path(path).as_posix()


def save_project(proj):
    path = Path(proj["_path"])
    data = {k: v for k, v in proj.items() if not k.startswith("_")}
    bak = path.with_suffix(path.suffix + ".bak")
    if path.exists():
        bak.write_bytes(path.read_bytes())
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def analysis_for(proj, src, start, end, fps, force=False):
    """Detections over a range, cached in analysis/ next to the project."""
    import track
    adir = Path(proj["_dir"]) / "analysis"
    adir.mkdir(exist_ok=True)
    key = f"{Path(src).stem}_{start:.2f}-{end:.2f}_{fps}fps".replace(".", "p")
    cache = adir / f"{key}.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())
    px = proxy_path(proj, src)
    scan_src = px if os.path.exists(px) else src
    print(f"[track] detecting faces, people and dogs in {Path(scan_src).name} {fmt_time(start)}-{fmt_time(end)} "
          f"at {fps} fps", file=sys.stderr)
    samples = track.detect_range(scan_src, start, end, fps, [] if scan_src == px else hw_args(), FFMPEG)
    cache.write_text(json.dumps({"source": src, "start": start, "end": end, "fps": fps, "samples": samples}))
    return json.loads(cache.read_text())


def cmd_track(a):
    import track
    info = probe(a.source)
    end = a.end if a.end else info["duration"]
    samples = track.detect_range(a.source, a.start, end, a.fps, hw_args(), FFMPEG)
    tracks = track.build_tracks(samples)
    out = a.o or (Path(a.source).with_suffix("").as_posix() + f"_track_{int(a.start)}-{int(end)}s.json")
    Path(out).write_text(json.dumps({"source": a.source, "samples": samples,
                                     "tracks": [{k: v for k, v in tr.items() if k != "points"} | {"n": len(tr["points"])}
                                                for tr in tracks]}, indent=1))
    print(out)
    for tr in tracks[:10]:
        p0 = tr["points"][0]
        print(f"  {tr['kind']:<7} {fmt_time(tr['start'])}-{fmt_time(tr['end'])}  {len(tr['points']):3d} hits  "
              f"value {tr['value']:.1f}  starts at yaw {p0['lon']:.0f} pitch {p0['lat']:.0f}")


ANGLE_ORDER = ("zulu", "faces", "people", "yours", "scenery", "wide", "planet")


def angle_shots(m, tracks, samples, start, end, aspect, rate, tol):
    """Several independent full-length views of one moment, for the editor in Resolve to cut between:
    Zulu, faces (or people), the pinned subject, scenery, a wide view and a tiny planet. No moves or
    transitions: each one is a clean, smooth camera."""
    import numpy as np
    import track
    n = len(samples)
    out = {}

    def follow(tr):
        ts, yaw, pitch, fov = track.subject_path(tr, start, end, rate=rate, aspect=aspect)
        return track.fit_keys(ts, yaw, pitch, fov, tol=tol), float(camera.wrap180(np.median(yaw))) if len(yaw) else 0.0

    plain = dict(m, points=[])
    dog = track.choose_subject(tracks, dict(plain, focus="dog"), n)
    if dog and dog["kind"] == "dog":
        out["zulu"] = follow(dog)

    def on_zulu(tr):
        """Face hits on Zulu's own face, or a 'person' that is really the stroller he rides in."""
        if not dog or dog["kind"] != "dog":
            return False
        near = 0
        for p in tr["points"]:
            q = min(dog["points"], key=lambda x: abs(x["t"] - p["t"]))
            near += abs(q["t"] - p["t"]) < 1.0 and track.ang_dist(q["lon"], q["lat"], p["lon"], p["lat"]) < 30
        return near > 0.5 * len(tr["points"])

    def human(tr):
        lat = float(np.median([p["lat"] for p in tr["points"]]))
        return lat > -25 and not on_zulu(tr)  # the stroller sits low and close; people stand up into the frame
    people = [tr for tr in tracks if human(tr)]
    face = track.choose_subject([tr for tr in people if tr["kind"] == "face"], dict(plain, focus="face"), n)
    if face and len(face["points"]) < 0.5 * n:
        face = None  # a face glimpsed for a moment makes a tight shot of nothing; follow the whole person instead
    if face:
        out["faces"] = follow(face)
    else:
        person = track.choose_subject([tr for tr in people if tr["kind"] == "person"], dict(plain, focus="person"), n)
        if person:
            out["people"] = follow(person)
    if m.get("points"):
        pinned = track.choose_subject(tracks, m, n)
        if pinned:
            out["yours"] = follow(pinned)
    # where the action is, for the wide and planet views
    main = next((out[k][1] for k in ("zulu", "yours", "faces", "people") if k in out), 0.0)
    dur = end - start
    # scenery: down the path (yaw 0 is the direction of travel, 180 where we came from) unless someone is
    # in the way; side views come last because at a railing or hedge they stare into it from 30 cm
    dets = [d for s in samples for d in s["dets"]]
    zulu_at = float(np.median([p["lon"] for p in dog["points"]])) if dog and dog["kind"] == "dog" else None

    def busy(y):
        near_zulu = zulu_at is not None and abs(camera.wrap180(y - zulu_at)) < 70  # he fills the frame up close
        return sum(1 for d in dets if track.ang_dist(d["lon"], d["lat"], y, 0) < 40) + (100 if near_zulu else 0)
    order = (0, 20, -20, 180, 160, -160, 40, -40, 140, -140)
    along = order[:6]
    sy = next((y for y in order if busy(y) == 0), min(along, key=lambda y: (busy(y), along.index(y))))
    out["scenery"] = ([{"t": 0.0, "yaw": float(sy - 6), "pitch": 6, "roll": 0, "fov": 85, "ease": "spline"},
                       {"t": round(dur, 3), "yaw": float(camera.wrap180(sy + 6)), "pitch": 6, "roll": 0, "fov": 80, "ease": "spline"}], sy)
    out["wide"] = ([{"t": 0.0, "yaw": round(main, 2), "pitch": -8, "roll": 0, "fov": 125, "distance": 0.3, "ease": "spline"},
                    {"t": round(dur, 3), "yaw": round(main, 2), "pitch": -8, "roll": 0, "fov": 120, "distance": 0.3, "ease": "spline"}], main)
    out["planet"] = ([{"t": 0.0, "yaw": round(main, 2), "pitch": -90, "roll": 0, "fov": 120, "distance": 1, "ease": "linear"},
                      {"t": round(dur, 3), "yaw": round(camera.wrap180(main + 4 * dur), 2), "pitch": -90, "roll": 0, "fov": 120,
                       "distance": 1, "ease": "linear"}], main)
    return [(k, out[k][0]) for k in ANGLE_ORDER if k in out]


def cmd_autodirect(a):
    import moves
    import track
    proj = load_project(a.project)
    marks = proj.get("marks") or []
    if a.mark:
        marks = [m for m in marks if m.get("id") in a.mark]
        if not marks:
            die(f"no marks with ids {a.mark}")
    ow, oh, _, _ = output_settings(proj, False)
    shots = proj.setdefault("shots", [])
    made, notes = [], []
    for m in marks:
        mid = m.get("id")
        existing = [s for s in shots if (s.get("auto") or {}).get("mark") == mid]
        if existing and not a.redo:
            notes.append(f"{mid}: already has shots (use --redo to replace)")
            continue
        if existing:
            shots[:] = [s for s in shots if s not in existing]
        msrc = mark_source(proj, m)
        st = m.get("stitched") or {}
        off = 0.0
        if st.get("file") and os.path.exists(resolve_path(proj, st["file"])):
            # a per-mark clip from `rf stitch PROJECT`: work in the clip's own time
            src, is_preview, off = resolve_path(proj, st["file"]), False, float(st.get("offset", 0))
            m = dict(m, start=float(m["start"]) - off, end=float(m["end"]) - off,
                     points=[dict(p, t=float(p["t"]) - off) for p in m.get("points") or []])
        else:
            src, is_preview = stitched_for(proj, msrc)
        if not src:
            notes.append(f"{mid}: not stitched yet. Run: rf stitch {Path(proj['_path']).name} --mark {mid}")
            continue
        start, end = float(m["start"]), float(m["end"])
        fps = float(a.fps)
        ana = analysis_for(proj, src, start, end, fps, force=a.redo_analysis)
        tracks = track.build_tracks(ana["samples"])
        if a.style == "angles":
            for angle, keys in angle_shots(m, tracks, ana["samples"], start, end, ow / oh, fps * 2, float(a.tol)):
                shot = {"name": f"{mid}_{angle}", "source": rel_ref(proj, src), "in": round(start, 3), "out": round(end, 3),
                        "note": f"{mid} {angle}: {m.get('note') or ''}".strip(), "keyframes": keys,
                        "auto": {"mark": mid, "subject": angle}}
                made.append(shot)
            continue
        subject = track.choose_subject(tracks, m, len(ana["samples"]))
        kind = subject["kind"] if subject else "scenic"
        windows = track.pick_windows(ana["samples"], subject, start, end, float(a.max_len))
        for k, (w0, w1) in enumerate(windows, 1):
            if subject:
                ts, yaw, pitch, fov = track.subject_path(subject, w0, w1, rate=fps * 2, aspect=ow / oh)
                keys = track.fit_keys(ts, yaw, pitch, fov, tol=float(a.tol))
            else:
                keys = track.scenic_keys(w1 - w0)
            name = f"{mid}_{kind}{k if len(windows) > 1 else ''}"
            shot = {"name": name, "source": rel_ref(proj, src), "in": round(w0, 3), "out": round(w1, 3),
                    "note": f"auto from {mid}: {m.get('note') or ''} [{kind}]".strip(), "keyframes": keys,
                    "auto": {"mark": mid, "subject": kind}}
            if src == (resolve_path(proj, proj["source"]) if proj.get("source") else None):
                shot.pop("source")
            made.append(shot)
        if is_preview:
            notes.append(f"{mid}: framed on the low-res preview stitch. Before the final render, stitch full res "
                         f"(rf stitch VID_....insv) and run rf relink")
    if a.style != "angles":
        made.sort(key=lambda s: (s.get("source", ""), s["in"]))
    if a.style == "insta" and made:
        if made[0]["out"] - made[0]["in"] >= 3:
            moves.planet_in(made[0])
        for i in range(len(made) - 1):
            x, y = made[i], made[i + 1]
            if x["out"] - x["in"] >= 2 and y["out"] - y["in"] >= 2:
                moves.whip_between(x, y, direction=1 if i % 2 == 0 else -1)
        for s_ in made:
            if (s_.get("auto") or {}).get("subject") == "face" and s_["out"] - s_["in"] >= 3:
                moves.push_in(s_, amount=0.88)
    shots.extend(made)
    if all(s_.get("auto") for s_ in shots):  # keep the list grouped by moment, angles in a fixed order
        pos = {m_.get("id"): i for i, m_ in enumerate(proj.get("marks") or [])}
        rank = {k: i for i, k in enumerate(ANGLE_ORDER)}
        shots.sort(key=lambda s_: (pos.get(s_["auto"].get("mark"), 1e9), rank.get(s_["auto"].get("subject"), 99), s_["in"]))
    save_project(proj)
    for s_ in made:
        print(f"  + {s_['name']:<22} {fmt_time(s_['in'])}-{fmt_time(s_['out'])}  {len(s_['keyframes'])} keys")
    for n in notes:
        print("  ! " + n)
    print(f"[autodirect] {len(made)} shots added to {Path(proj['_path']).name}", file=sys.stderr)


def cmd_move(a):
    import moves
    proj = load_project(a.project)
    _, shot = find_shots(proj, a.shot)[0]
    moves.apply(shot, a.move, dur=a.dur, direction=a.direction, angle=a.angle, at=a.at, turns=a.turns, amount=a.amount)
    problems, _ = validate(proj, quiet=True)
    save_project(proj)
    print(f"{shot['name']}: {a.move} applied, {len(shot['keyframes'])} keys")
    if problems:
        print("warning:\n  " + "\n  ".join(problems))


def cmd_relink(a):
    """Point shots and marks that use a *_preview stitch at the full-res stitch once it exists."""
    proj = load_project(a.project)
    n = 0
    for item in (proj.get("shots") or []) + (proj.get("marks") or []):
        ref = item.get("source")
        if ref and Path(ref).stem.endswith("_preview"):
            full = Path(resolve_path(proj, ref)).with_name(Path(ref).stem[:-len("_preview")] + ".mp4")
            if full.exists():
                item["source"] = rel_ref(proj, str(full))
                n += 1
    if proj.get("source") and Path(proj["source"]).stem.endswith("_preview"):
        full = Path(resolve_path(proj, proj["source"])).with_name(Path(proj["source"]).stem[:-len("_preview")] + ".mp4")
        if full.exists():
            proj["source"] = rel_ref(proj, str(full))
            n += 1
    save_project(proj)
    print(f"relinked {n} references")


# ----------------------------------------------------------------------------- Insta360 SDK

def sdk_dir():
    env = os.environ.get("REFRAMER_SDK")
    return Path(env) if env else HERE.parent / "insta360-sdk" / ("windows" if os.name == "nt" else "linux")


SDK_BUILD = HERE / "sdk_build"


def sdk_root():
    """The MediaSDK package folder (holds bin/ with MediaSDK.dll + models, include/, lib/, example/)."""
    d = sdk_dir()
    if not d.exists():
        return None
    lib = "MediaSDK.dll" if os.name == "nt" else "libMediaSDK.so"
    hits = sorted((p.parent.parent for p in d.rglob(lib) if p.parent.name == "bin"), key=lambda p: len(p.parts))
    return hits[0] if hits else None


def sdk_bin():
    root = sdk_root()
    return root / "bin" if root else None


def sdk_exe():
    """Our own build of the SDK's MediaSDKTest demo (`rf build-sdk`). The prebuilt exe in the SDK
    package is never run."""
    exe = SDK_BUILD / ("MediaSDKTest.exe" if os.name == "nt" else "MediaSDKTest")
    return exe if exe.exists() and sdk_bin() else None


def sdk_env(exe):
    # Only the MediaSDK's own bin folder: the CameraSDK and MetaDataSDK packages next to it ship
    # different builds of CameraSDK.dll / msvcp140.dll that must not shadow the MediaSDK's copies.
    # REFRAMER_SDK_BIN tells sdk_shim.cc where to load MediaSDK.dll and its dependencies from.
    env = dict(os.environ)
    key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join([str(sdk_bin()), env.get(key, "")])
    env["REFRAMER_SDK_BIN"] = str(sdk_bin())
    return env


def cmd_build_sdk(a):
    """Compile the SDK's example/main.cc (unchanged, wrapped by sdk_shim.cc) into sdk_build/."""
    if os.name != "nt":
        die("build-sdk is Windows-only for now")
    root = sdk_root()
    if not root:
        die(f"no MediaSDK (bin/MediaSDK.dll) under {sdk_dir()}")
    for need in (root / "example" / "main.cc", root / "lib" / "MediaSDK.lib", root / "include" / "stitcher" / "ins_stitcher.h"):
        if not need.exists():
            die(f"SDK package is missing {need}")
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = ""
    if vswhere.exists():
        vs = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                            capture_output=True, text=True).stdout.strip()
    vcvars = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat" if vs else None
    if not vcvars or not vcvars.exists():
        die("Visual Studio C++ build tools not found (install the 'Desktop development with C++' workload)")
    SDK_BUILD.mkdir(exist_ok=True)
    script = SDK_BUILD / "_build.cmd"
    script.write_text("\r\n".join([
        "@echo off",
        f'call "{vcvars}" >nul || exit /b 1',
        f'cd /d "{SDK_BUILD}"',
        f'cl /nologo /std:c++17 /EHsc /O2 /MD /utf-8 /DNOMINMAX /DWIN32=1 /D_WINDOWS /I "{root / "include" / "stitcher"}" '
        f'/I "{root / "example"}" "{HERE / "sdk_shim.cc"}" /Fe:MediaSDKTest.exe '
        f'/link "{root / "lib" / "MediaSDK.lib"}" delayimp.lib /DELAYLOAD:MediaSDK.dll shell32.lib',
    ]) + "\r\n", encoding="utf-8")
    print(f"[build-sdk] compiling {root / 'example' / 'main.cc'} with {vcvars.parents[3].name}", file=sys.stderr)
    r = subprocess.run(["cmd", "/c", str(script)], capture_output=True, text=True)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if l.strip() and "vswhere" not in l
                    and "operable program" not in l and l.strip() != "sdk_shim.cc")
    if out:
        print(out, file=sys.stderr)
    if r.returncode != 0 or not (SDK_BUILD / "MediaSDKTest.exe").exists():
        die("build failed")
    print(SDK_BUILD / "MediaSDKTest.exe")


def native_stitch_size(inputs):
    """Equirect size that keeps every sensor pixel. The SDK defaults to 1920x960 when -output_size is
    left out, so full-resolution stitches always pass this explicitly.
    X3 style: one 2:1 stream per file with both lenses side by side (5760x2880 -> 5760x2880).
    X4/X5 style: two square fisheye streams in one file (2x 3840x3840 -> 7680x3840)."""
    widths = []
    for path in inputs:
        r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                            "-of", "json", str(path)], capture_output=True, text=True)
        if r.returncode != 0:
            die(f"ffprobe failed on {path}: {r.stderr.strip()}")
        streams = [s for s in json.loads(r.stdout).get("streams", []) if s.get("height", 0) >= 960]
        if not streams:
            die(f"no full-resolution video stream in {path}")
        top = max(s["height"] for s in streams)
        widths += [s["width"] for s in streams if s["height"] == top]  # skip any small preview track
    w = sum(widths) // 2 * 2
    return f"{w}x{w // 2}"


def vid_for_lrv(path):
    """LRV_20261203_074512_01_001.lrv -> the VID_20261203_074512_00_001.insv of the same recording."""
    p = Path(path)
    key = recording_key(p)
    if not key:
        die(f"{p.name}: can't read the recording date/time/clip from the name")
    hits = sorted(f for f in p.parent.glob("VID_*.insv") if recording_key(f) == key)
    if not hits:
        die(f"{p.name}: no VID_*.insv of the same recording ({key}) next to it")
    return str(hits[0])


def run_sdk(cmd, exe):
    """MediaSDKTest exits 0 even when stitching fails; errors only appear as 'error: ...' lines on stdout.
    Stream its output and return the error lines."""
    errors = []
    p = subprocess.Popen(cmd, cwd=str(sdk_bin()), env=sdk_env(exe), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    line, on_progress = b"", False
    while True:
        ch = p.stdout.read(1)
        if not ch:
            break
        if ch in (b"\r", b"\n"):
            txt = line.decode("utf-8", "replace").strip()
            if txt.startswith("process ="):
                print(f"\r[stitch] {txt[len('process = '):]:>4}", end="", file=sys.stderr, flush=True)
                on_progress = True
            elif txt and not txt.startswith("progress:"):
                print(("\n" if on_progress else "") + f"  sdk: {txt}", file=sys.stderr)
                on_progress = False
                if txt.lower().startswith(("error", "can not find")):
                    errors.append(txt)
            line = b""
        else:
            line += ch
    p.wait()
    print("", file=sys.stderr)
    if p.returncode != 0:
        errors.append(f"exit code {p.returncode}")
    return errors


def lens_inputs(path):
    """X3 and older write one file per lens (_00_ and _10_); X4 and newer put both lenses in one file."""
    p = Path(path)
    m = re.match(r"(.*_)(00|10)(_\d{3}\.insv)$", p.name, re.I)
    if m:
        other = p.with_name(m.group(1) + ("10" if m.group(2) == "00" else "00") + m.group(3))
        if other.exists():
            return sorted([str(p), str(other)])
    return [str(p)]


def cmd_stitch(a):
    exe = sdk_exe()
    if not exe:
        if not sdk_bin():
            die(f"no Insta360 MediaSDK under {sdk_dir()}. Put the SDK there (or set REFRAMER_SDK).")
        die("MediaSDKTest isn't built yet. Run: rf build-sdk")
    if a.sdk_help:
        # -help prints the table, then complains about the missing input and exits -1; that's expected
        r = subprocess.run([str(exe), "-help"], capture_output=True, cwd=str(sdk_bin()), env=sdk_env(exe))
        print((r.stdout + r.stderr).decode("utf-8", "replace"))
        return
    if not a.inputs:
        die("give the .insv file(s) to stitch (or the LRV of the recording), or a project to stitch its marks")
    if len(a.inputs) == 1 and a.inputs[0].lower().endswith(".json"):
        return stitch_marks(a, exe)
    for src in a.inputs:
        if Path(src).suffix.lower() == ".lrv" and not a.from_lrv:
            src = vid_for_lrv(src)
            print(f"[stitch] LRV -> {Path(src).name}", file=sys.stderr)
        if Path(src).suffix.lower() != ".insv" and not (a.from_lrv and Path(src).suffix.lower() == ".lrv"):
            die(f"{src}: the SDK stitches .insv files (find the VID_*.insv that goes with an LRV)")
        ins = lens_inputs(src)
        info = probe(ins[0])
        stem = Path(ins[0]).stem
        day = Path(ins[0]).resolve().parent
        out_dir = Path(a.out_dir) if a.out_dir else day / "360"
        out_dir.mkdir(parents=True, exist_ok=True)
        size = a.size or ("2880x1440" if a.preview else native_stitch_size(ins))
        cmd = [str(exe), "-inputs", *[str(Path(i).resolve()) for i in ins]]
        part = None
        if a.frames:
            t0, t1 = (float(x) for x in a.frames.split("-"))
            idx = range(int(t0 * info["fps"]), int(t1 * info["fps"]) + 1)
            if len(idx) > 3000:
                die("--frames range too long for one command line; split it into chunks of under 3000 frames")
            img_dir = out_dir / f"{stem}_frames_{t0:g}-{t1:g}s"
            img_dir.mkdir(exist_ok=True)
            cmd += ["-image_sequence_dir", str(img_dir), "-image_type", "jpg", "-export_frame_index", "-".join(map(str, idx))]
            out = img_dir
        else:
            out = out_dir / (stem + ("_preview" if a.preview else "") + ".mp4")
            if out.exists() and not a.force:
                die(f"{out} already exists. Stitched files are kept; pass --force to stitch it again")
            part = out.with_name(out.stem + ".part.mp4")  # renamed on success, so autodirect never sees a half file
            cmd += ["-output", str(part.resolve())]
        cmd += sdk_flags(a, size)
        w = int(size.split("x")[0])
        if (w > 4096 or a.h265) and not a.frames:  # the SDK's hardware H.264 encoder stops at 4096 wide
            cmd += ["-enable_h265_encoder"]
        if a.ten_bit:
            cmd += ["-enable_10bit"]  # falls back to 8-bit on 8-bit footage
        if a.bitrate:
            cmd += ["-bitrate", str(int(float(a.bitrate) * 1e6))]
        elif a.preview:
            cmd += ["-bitrate", "20000000"]
        cmd += a.extra or []
        print(f"[stitch] {info['duration'] / 60:.1f} min of footage -> {size} "
              f"{'preview ' if a.preview else ''}{'frames' if a.frames else 'video'}", file=sys.stderr)
        print(f"[stitch] {' '.join(cmd if len(' '.join(cmd)) < 600 else cmd[:6] + ['...'])}", file=sys.stderr)
        t = time.time()
        errors = run_sdk(cmd, exe)
        if part is not None:
            if errors or not part.exists() or part.stat().st_size == 0:
                die("MediaSDKTest failed: " + ("; ".join(errors) or "no output written") +
                    (f"\n  partial output left at {part}" if part.exists() else "") +
                    "\n  Run `rf stitch --sdk-help` and check the flags above.")
            os.replace(part, out)
        elif errors or not any(Path(out).iterdir()):
            die("MediaSDKTest failed: " + ("; ".join(errors) or "no frames written"))
        print(f"[stitch] {out}  ({(time.time() - t) / 60:.1f} min for {info['duration'] / 60:.1f} min of footage)",
              file=sys.stderr)
        print(str(out))


MARK_PAD = 1.0  # seconds stitched either side of a mark, so shots can start a little early or run a little long


def sdk_flags(a, size):
    """Quality flags shared by every stitch."""
    cmd = ["-output_size", size, "-stitch_type", a.stitch_type]
    cmd += ["-disable_flowstate"] if a.no_flowstate else ["-enable_flowstate"]  # SDK default is on
    if a.direction_lock:
        cmd += ["-enable_directionlock"]
    if not a.no_fusion:
        cmd += ["-enable_stitchfusion"]  # Studio's "Image Fusion": evens out color across the seam (Studio default)
    if getattr(a, "denoise", False):
        cmd += ["-enable_denoise"]
    models = sdk_bin() / "models"
    if models.exists():
        cmd += ["-model_root_dir", str(models) + os.sep]  # the SDK needs the trailing separator
    return cmd


def stitch_marks(a, exe):
    """Stitch only the marked moments, at full resolution, into one clip per mark:
    360/<VID stem>_<mark id>.mp4. The SDK exports the range as frames (it seeks, so the cost is the
    length of the mark, not of the recording); those are encoded into a high-quality clip with the
    camera audio, and the mark records the clip and its offset so autodirect works in clip time."""
    proj = load_project(a.inputs[0])
    marks = [m for m in proj.get("marks") or [] if not a.mark or m.get("id") in a.mark]
    if not marks:
        die("no marks to stitch" + (f" with ids {a.mark}" if a.mark else ""))
    out_dir = Path(proj["_dir"]) / "360"
    out_dir.mkdir(exist_ok=True)
    total = sum(float(m["end"]) - float(m["start"]) + 2 * MARK_PAD for m in marks)
    print(f"[stitch] {len(marks)} marks, {total:.0f} s of footage; roughly {8 * len(marks) + 17 * total:.0f} s at 8K",
          file=sys.stderr)
    for m in marks:
        mid = m.get("id")
        st = m.get("stitched") or {}
        if st.get("file") and os.path.exists(resolve_path(proj, st["file"])) and not a.force:
            print(f"[stitch] {mid}: already stitched ({st['file']})", file=sys.stderr)
            continue
        src = mark_source(proj, m)
        if Path(src).suffix.lower() == ".lrv":
            src = vid_for_lrv(src)
        if Path(src).suffix.lower() != ".insv":
            die(f"{mid}: source {Path(src).name} is not an LRV or INSV")
        ins = lens_inputs(src)
        info = probe(ins[0])
        fps = info["fps"]
        i0 = max(0, int(round((float(m["start"]) - MARK_PAD) * fps)))
        i1 = min(int((info["duration"] - 0.05) * fps), int(round((float(m["end"]) + MARK_PAD) * fps)))
        size = a.size or native_stitch_size(ins)
        out = out_dir / f"{Path(ins[0]).stem}_{mid}.mp4"
        tmp = out_dir / f"_frames_{Path(ins[0]).stem}_{mid}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        print(f"[stitch] {mid}: {fmt_time(i0 / fps)}-{fmt_time(i1 / fps)} of {Path(ins[0]).name} -> {size}",
              file=sys.stderr)
        t = time.time()
        for c0 in range(i0, i1 + 1, 2400):  # one SDK run per chunk keeps the command line short
            c1 = min(i1, c0 + 2399)
            cmd = [str(exe), "-inputs", *[str(Path(i).resolve()) for i in ins], "-image_sequence_dir", str(tmp.resolve()),
                   "-image_type", "jpg", "-export_frame_index", "-".join(str(i) for i in range(c0, c1 + 1))]
            cmd += sdk_flags(a, size) + (a.extra or [])
            errors = run_sdk(cmd, exe)
            if errors:
                die(f"{mid}: MediaSDKTest failed: " + "; ".join(errors))
        got = len(list(tmp.glob("*.jpg")))
        if got < (i1 - i0 + 1) * 0.98:
            die(f"{mid}: the SDK wrote {got} of {i1 - i0 + 1} frames (left in {tmp})")
        # High-quality intermediate: 4:2:0 HEVC at near-transparent quality, GPU if it can, else x265.
        venc = (["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "14", "-b:v", "0",
                 "-profile:v", "main10", "-pix_fmt", "p010le"] if nvidia_ok() else
                ["-c:v", "libx265", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p10le",
                 "-x265-params", "log-level=error"])
        part = out.with_name(out.stem + ".part.mp4")
        cmd = [FFMPEG, "-v", "error", "-stats", "-y", "-framerate", info["fps_str"], "-start_number", str(i0),
               "-i", str(tmp / "%d.jpg")]
        if info["has_audio"]:
            cmd += ["-ss", f"{i0 / fps:.6f}", "-t", f"{(i1 - i0 + 1) / fps:.6f}", "-i", ins[0], "-map", "0:v", "-map", "1:a:0",
                    "-c:a", "aac", "-b:a", "320k", "-shortest"]
        cmd += venc + ["-tag:v", "hvc1", "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709",
                       "-color_primaries", "bt709", "-movflags", "+faststart", str(part)]
        run(cmd)
        os.replace(part, out)
        shutil.rmtree(tmp)  # the JPEGs were only this command's scratch; the clip holds the same frames
        proj = load_project(proj["_path"])  # re-read: the editor may have saved meanwhile
        for pm in proj.get("marks") or []:
            if pm.get("id") == mid:
                pm["stitched"] = {"file": rel_ref(proj, str(out)), "offset": round(i0 / fps, 6)}
        save_project(proj)
        print(f"[stitch] {mid}: {out}  ({(time.time() - t) / 60:.1f} min)", file=sys.stderr)
        print(str(out))


def cmd_init(a):
    """Start an edit project for a day folder: lists the camera LRVs (for marking) and any stitched 360 files."""
    day = Path(a.day).resolve()
    if not day.is_dir():
        die(f"not a folder: {day}")
    out = day / (a.name or "edit.json")
    if out.exists() and not a.force:
        die(f"{out} already exists (use --force to replace it)")
    lrvs = sorted(p for p in day.rglob("*") if p.suffix.lower() == ".lrv")
    stitched = sorted(p for p in (day / "360").glob("*.mp4")) if (day / "360").exists() else []
    media = [p.relative_to(day).as_posix() for p in lrvs + stitched]
    codec = "h265_nvenc" if nvidia_ok() else "h265_10bit"
    proj = {"output": {"width": 3840, "height": 2160, "codec": codec, "dir": "renders", "motion_blur": 0},
            "media": media, "marks": [], "shots": []}
    if stitched:
        proj["source"] = stitched[0].relative_to(day).as_posix()
    out.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    print(out)
    print(f"  {len(lrvs)} LRV files to mark, {len(stitched)} stitched 360 files")


def cmd_probe(a):
    print(json.dumps(probe(a.source), indent=2))


def cmd_check(a):
    problems, _ = validate(load_project(a.project))
    sys.exit(1 if problems else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup"); s.set_defaults(fn=cmd_setup)
    s = sub.add_parser("doctor"); s.set_defaults(fn=cmd_doctor)
    s = sub.add_parser("init"); s.add_argument("day"); s.add_argument("--name"); s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)
    s = sub.add_parser("probe"); s.add_argument("source"); s.set_defaults(fn=cmd_probe)
    s = sub.add_parser("check"); s.add_argument("project"); s.set_defaults(fn=cmd_check)
    s = sub.add_parser("sheet"); s.add_argument("source"); s.add_argument("--every", default=5)
    s.add_argument("--width", default=1536); s.add_argument("--per-sheet", default=6); s.add_argument("--out")
    s.add_argument("--start", type=float); s.add_argument("--end", type=float)
    s.add_argument("--raw", action="store_true", help="no yaw/pitch grid (camera .lrv/.insv or non-360 files)")
    s.add_argument("--exact", action="store_true", help="decode every frame so sample times are exact (slower)")
    s.set_defaults(fn=cmd_sheet)
    s = sub.add_parser("scan"); s.add_argument("source"); s.add_argument("--out"); s.add_argument("--top", default=30)
    s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("track"); s.add_argument("source"); s.add_argument("--start", type=float, default=0.0)
    s.add_argument("--end", type=float); s.add_argument("--fps", type=float, default=3.0); s.add_argument("-o")
    s.set_defaults(fn=cmd_track)
    s = sub.add_parser("autodirect"); s.add_argument("project"); s.add_argument("--mark", nargs="*")
    s.add_argument("--redo", action="store_true", help="replace this mark's existing auto shots")
    s.add_argument("--redo-analysis", action="store_true", help="re-run detection instead of using the cache")
    s.add_argument("--style", choices=["angles", "clean", "insta"], default="angles",
                   help="angles: several full-length views per mark, no transitions (default); clean: one followed "
                        "shot per window; insta: clean plus planet intro, whips and push-ins baked in")
    s.add_argument("--fps", type=float, default=3.0); s.add_argument("--max-len", type=float, default=7.0)
    s.add_argument("--tol", type=float, default=1.5, help="degrees the fitted curve may stray from the subject path")
    s.set_defaults(fn=cmd_autodirect)
    s = sub.add_parser("move"); s.add_argument("project"); s.add_argument("--shot", required=True)
    s.add_argument("move", help="planet_in, planet_out, whip_in, whip_out, barrel_roll, orbit, push_in, pull_out")
    s.add_argument("--dur", type=float); s.add_argument("--direction", type=int); s.add_argument("--angle", type=float)
    s.add_argument("--at", type=float); s.add_argument("--turns", type=int); s.add_argument("--amount", type=float)
    s.set_defaults(fn=cmd_move)
    s = sub.add_parser("relink"); s.add_argument("project"); s.set_defaults(fn=cmd_relink)
    s = sub.add_parser("build-sdk"); s.set_defaults(fn=cmd_build_sdk)
    s = sub.add_parser("export"); s.add_argument("project")
    s.add_argument("--denoise", action="store_true", help="SDK temporal denoise (dim indoor footage)")
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("stitch"); s.add_argument("inputs", nargs="*")
    s.add_argument("--preview", action="store_true", help="low-res 2880x1440 stitch for marking and scouting")
    s.add_argument("--size", help="WxH, 2:1 (default: native)"); s.add_argument("--bitrate", help="Mb/s")
    s.add_argument("--stitch-type", default="optflow", choices=["optflow", "dynamicstitch", "aistitch"])
    s.add_argument("--no-flowstate", action="store_true"); s.add_argument("--direction-lock", action="store_true")
    s.add_argument("--no-fusion", action="store_true", help="skip stitch fusion (seam color matching)")
    s.add_argument("--h265", action="store_true", help="H.265 even when H.264 would do (always on above 4096 wide)")
    s.add_argument("--ten-bit", action="store_true", help="10-bit export from 10-bit footage")
    s.add_argument("--force", action="store_true", help="stitch again even if the output exists")
    s.add_argument("--denoise", action="store_true", help="SDK temporal denoise (helps dim indoor footage)")
    s.add_argument("--mark", nargs="*", help="with a project: only these marks")
    s.add_argument("--from-lrv", action="store_true", help="stitch the low-res LRV itself (fast 360 preview for browsing and framing)")
    s.add_argument("--frames", help="START-END seconds: export only that range as a jpg sequence (experimental)")
    s.add_argument("--out-dir"); s.add_argument("--sdk-help", action="store_true", help="print MediaSDKTest -help")
    s.add_argument("--extra", nargs="*", help="extra MediaSDKTest flags, passed through")
    s.set_defaults(fn=cmd_stitch)
    s = sub.add_parser("look"); s.add_argument("source"); s.add_argument("--t", type=float, required=True)
    s.add_argument("--shot"); s.add_argument("--yaw", type=float, default=0); s.add_argument("--pitch", type=float, default=0)
    s.add_argument("--roll", type=float, default=0); s.add_argument("--fov", type=float, default=90)
    s.add_argument("--distance", type=float, default=0, help="0 normal lens, 1 tiny planet")
    s.add_argument("--size", default="1280x720"); s.add_argument("-o"); s.set_defaults(fn=cmd_look)
    s = sub.add_parser("review"); s.add_argument("project"); s.add_argument("--shot"); s.add_argument("--frames", default=6)
    s.set_defaults(fn=cmd_review)
    s = sub.add_parser("proxy"); s.add_argument("project"); s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_proxy)
    s = sub.add_parser("edit"); s.add_argument("project"); s.add_argument("--port", type=int, default=8360)
    s.add_argument("--no-browser", action="store_true")
    s.add_argument("--web", action="store_true", help="the older browser editor (shots and keyframes) instead of the app")
    s.add_argument("--t", type=float, help="open at this time (s)"); s.add_argument("--yaw", type=float)
    s.add_argument("--pitch", type=float); s.add_argument("--fov", type=float)
    s.add_argument("--selftest", help="open, wait for video, save a screenshot to this file, quit")
    s.set_defaults(fn=cmd_edit)
    s = sub.add_parser("render"); s.add_argument("project"); s.add_argument("--shot"); s.add_argument("--draft", action="store_true")
    s.add_argument("--engine", choices=["auto", "gpu", "ffmpeg"], default="auto")
    s.add_argument("--changed-only", action="store_true", help="skip shots whose render is up to date")
    s.set_defaults(fn=cmd_render)
    a = p.parse_args()
    if a.cmd != "setup" and not in_venv() and not os.environ.get("REFRAMER_NO_VENV"):
        vp = venv_python()
        if not vp.exists():
            die(f"no venv yet. Run once: python \"{HERE / 'reframer.py'}\" setup")
        try:
            code = subprocess.call([str(vp), str(Path(__file__).resolve())] + sys.argv[1:])
        except KeyboardInterrupt:
            code = 130
        sys.exit(code)
    a.fn(a)


if __name__ == "__main__":
    main()
