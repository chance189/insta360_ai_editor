"""Local server for the keyframe editor: serves the app, the proxies (with range requests so the
browser can seek), loads and saves the project file, and runs renders in the background."""
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import lens
import reframer

HERE = Path(__file__).resolve().parent
EDITOR = HERE / "editor"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/camera.js": ("camera.js", "text/javascript; charset=utf-8")}


class State:
    project_path = None
    render_proc = None
    render_log = []
    render_label = ""
    lock = threading.Lock()


def load_payload():
    proj = reframer.load_project(State.project_path)
    srcs = reframer.project_sources(proj)
    pdir = Path(State.project_path).parent
    sources = []
    for i, src in enumerate(srcs):
        info = reframer.probe(src)
        try:
            ref = Path(src).relative_to(pdir).as_posix()
        except ValueError:
            ref = Path(src).as_posix()
        raw = reframer.is_raw(src, info)
        lens_model = None
        if raw and Path(src).suffix.lower() == ".lrv":
            try:  # lets the editor show the raw dual-fisheye file as a live 360 view
                lens_model = lens.for_source(src, info, Path(proj["_dir"]) / "analysis", reframer.FFMPEG)
            except Exception as e:  # noqa: BLE001
                print(f"[edit] no lens model for {Path(src).name}: {e}", file=sys.stderr)
        sources.append({"index": i, "path": src, "ref": ref, "name": Path(src).name, "proxy": f"/media/{i}",
                        "direct": f"/media/{i}?direct=1" if direct_ok(src, info) else None,
                        "duration": info["duration"], "fps": info["fps"], "width": info["width"], "height": info["height"],
                        "raw": raw, "lens": lens_model})
    shot_sources = [srcs.index(reframer.shot_source(proj, s)) for s in (proj.get("shots") or [])]
    mark_sources = [srcs.index(reframer.mark_source(proj, m)) for m in (proj.get("marks") or [])]
    default = srcs.index(reframer.resolve_path(proj, proj["source"])) if proj.get("source") else None
    clean = {k: v for k, v in proj.items() if not k.startswith("_")}
    return {"project": clean, "sources": sources, "shot_sources": shot_sources, "mark_sources": mark_sources,
            "default_source": default,
            "file": Path(State.project_path).name,
            "dir": str(Path(State.project_path).parent), "mtime": os.path.getmtime(State.project_path)}


def direct_ok(src, info):
    """The browser can play the file as-is (H.264/HEVC up to 4K): no proxy needed. Chrome and Edge decode
    HEVC on the GPU on Windows; the editor falls back to the proxy if it can't."""
    return info["codec"] in ("h264", "hevc") and info["width"] <= 4096 and Path(src).suffix.lower() in (".lrv", ".mp4")


def save_project(data):
    path = Path(State.project_path)
    bak = path.with_suffix(path.suffix + ".bak")
    if path.exists():
        bak.write_bytes(path.read_bytes())
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return os.path.getmtime(path)


def start_render(shot, draft, export=False):
    with State.lock:
        if State.render_proc and State.render_proc.poll() is None:
            return False, "a render is already running"
        if export:  # stitch the marks, make every AI angle, render them all
            cmd = [sys.executable, str(HERE / "reframer.py"), "export", State.project_path]
            State.render_label = "export"
        else:
            cmd = [sys.executable, str(HERE / "reframer.py"), "render", State.project_path]
            if shot:
                cmd += ["--shot", shot]
            if draft:
                cmd += ["--draft"]
            State.render_label = f"{shot or 'all shots'}{' (draft)' if draft else ''}"
        State.render_log = []
        State.render_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(HERE),
                                             bufsize=0)

    def pump(p):
        buf = b""
        while True:
            ch = p.stdout.read(256)
            if not ch:
                break
            buf += ch
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for line in parts:
                if line.strip():
                    State.render_log.append(line.decode(errors="replace"))
            State.render_log = State.render_log[-200:]
        if buf.strip():
            State.render_log.append(buf.decode(errors="replace"))

    threading.Thread(target=pump, args=(State.render_proc,), daemon=True).start()
    return True, "started"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path in STATIC:
                name, ctype = STATIC[path]
                body = (EDITOR / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif path == "/api/project":
                self._json(load_payload())
            elif path == "/api/mtime":
                self._json({"mtime": os.path.getmtime(State.project_path)})
            elif path == "/api/render":
                p = State.render_proc
                running = bool(p and p.poll() is None)
                self._json({"running": running, "label": State.render_label,
                            "code": None if (p is None or running) else p.returncode, "log": State.render_log[-12:]})
            elif path.startswith("/media/"):
                self._media(int(path.rsplit("/", 1)[1]), direct="direct=1" in self.path)
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 500)

    def _media(self, idx, direct=False):
        proj = reframer.load_project(State.project_path)
        srcs = reframer.project_sources(proj)
        if idx < 0 or idx >= len(srcs):
            self.send_error(404)
            return
        if direct:
            fpath = srcs[idx]  # the camera file itself, read-only
        else:
            fpath = reframer.proxy_path(proj, srcs[idx])
            if not os.path.exists(fpath):
                reframer.make_proxy(srcs[idx], fpath)
        size = os.path.getsize(fpath)
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m:
            if m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            if start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        length = end - start + 1
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with open(fpath, "rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_POST(self):
        path = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        try:
            if path == "/api/project":
                self._json({"ok": True, "mtime": save_project(data)})
            elif path == "/api/render":
                ok, msg = start_render(data.get("shot"), bool(data.get("draft")), bool(data.get("export")))
                self._json({"ok": ok, "message": msg}, 200 if ok else 409)
            else:
                self.send_error(404)
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 500)


def serve(project_path, port=8360, open_browser=True):
    State.project_path = str(Path(project_path).resolve())
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"[edit] {State.project_path}\n[edit] editor running at {url}  (Ctrl+C to stop)", file=sys.stderr)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8360, open_browser=False)
