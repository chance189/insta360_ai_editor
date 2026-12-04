"""Reframer desktop app: watch the camera's LRV files in real time as a 360 view, mark the moments
worth keeping, pin what to follow, and export. Qt (PySide6) window, FFmpeg decoding through Qt
Multimedia (GPU-accelerated, with sound), and the same dual-fisheye shader as the lens model in
lens.py, drawn with moderngl.

The preview is not stabilized; exports are (Insta360 SDK stitch, FlowState). Marks are times in the
recording, so they carry over to the stitched footage exactly.

  python reframer.py edit PROJECT            opens this window
"""
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QProcess, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut, QSurfaceFormat
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

import camera
import lens
import reframer

HERE = Path(__file__).resolve().parent
FOCUS = ("auto", "dog", "face", "person", "point", "none")

# ----------------------------------------------------------------------------- look
STYLE = """
QWidget { background: #16181d; color: #e4e7ec; font-family: "Segoe UI"; font-size: 13px; }
QFrame#bar { background: #1d2027; border-bottom: 1px solid #2a2e37; }
QFrame#side { background: #1b1e24; border-right: 1px solid #2a2e37; }
QFrame#transport { background: #1d2027; border-top: 1px solid #2a2e37; }
QLabel { background: transparent; }
QLabel#title { font-size: 15px; font-weight: 600; }
QLabel#dim, QLabel#hint { color: #8a93a4; }
QLabel#section { color: #8a93a4; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QPushButton { background: #2a2f3a; border: 1px solid #3a4150; border-radius: 6px; padding: 0 12px; }
QPushButton:hover { background: #333a47; }
QPushButton:pressed { background: #252a33; }
QPushButton:disabled { color: #5d6575; border-color: #2d323c; }
QPushButton#primary { background: #2f6fed; border-color: #2f6fed; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #3b7bf5; }
QPushButton#primary:disabled { background: #2a3550; border-color: #2a3550; color: #7f8aa3; }
QPushButton#play { font-size: 15px; }
QComboBox, QPlainTextEdit { background: #111318; border: 1px solid #2e333d; border-radius: 6px; padding: 4px 8px; }
QComboBox::drop-down { border: none; width: 22px; }
QListWidget { background: #1b1e24; border: none; outline: none; }
QListWidget::item { padding: 8px 10px; border-left: 3px solid transparent; }
QListWidget::item:selected { background: #24303f; border-left: 3px solid #3ddc84; color: #e4e7ec; }
QListWidget::item:hover { background: #20242c; }
"""
BTN_H = 30


def button(text, w, slot, primary=False, tip=""):
    b = QPushButton(text)
    b.setFixedSize(w, BTN_H)
    if primary:
        b.setObjectName("primary")
    if tip:
        b.setToolTip(tip)
    b.clicked.connect(slot)
    b.setFocusPolicy(Qt.NoFocus)  # keys always go to the player
    return b


def fmt(t):
    t = max(0.0, t)
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


# ----------------------------------------------------------------------------- 360 view
VS = """#version 330
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }"""
FS = """#version 330
uniform sampler2D src; uniform vec4 vp; uniform mat3 R; uniform vec2 tanHalf;
uniform int mode;                       // 0 equirect, 1 dual fisheye (raw LRV), 2 show as-is
uniform vec4 fF; uniform vec4 fB; uniform float edge;
out vec4 o;
const float PI = 3.14159265358979323846;
vec3 lensSample(vec4 c, vec3 l, float lo, float hi) {
  float t = acos(clamp(l.z, -1.0, 1.0)), ph = atan(l.y, l.x), r = t / edge;
  vec2 uv = c.xy + vec2(cos(ph) * c.z, -sin(ph) * c.w) * r;
  return texture(src, vec2(clamp(uv.x, lo, hi), clamp(uv.y, 0.0, 1.0))).rgb;
}
void main(){
  vec2 q = (gl_FragCoord.xy - vp.xy) / vp.zw;
  if (mode == 2) { o = vec4(texture(src, vec2(q.x, 1.0 - q.y)).rgb, 1.0); return; }
  vec2 n = q * 2.0 - 1.0;
  vec3 w = R * normalize(vec3(n.x * tanHalf.x, n.y * tanHalf.y, 1.0));
  if (mode == 1) {
    float tf = degrees(acos(clamp(w.z, -1.0, 1.0)));
    float wf = clamp((95.0 - tf) / 10.0, 0.0, 1.0);
    vec3 a = wf > 0.0 ? lensSample(fF, w, 0.5, 1.0) : vec3(0.0);
    vec3 b = wf < 1.0 ? lensSample(fB, vec3(-w.x, w.y, -w.z), 0.0, 0.5) : vec3(0.0);
    o = vec4(mix(b, a, wf), 1.0); return;
  }
  float lon = atan(w.x, w.z), lat = atan(w.y, length(w.xz));
  o = vec4(texture(src, vec2(0.5 + lon / (2.0 * PI), 0.5 - lat / PI)).rgb, 1.0);
}"""


class View(QOpenGLWidget):
    """The 360 view. Draws the latest video frame through the camera (yaw/pitch/fov) at 16:9."""
    aimed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 225)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.cam = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "fov": 100.0}
        self.lens = None          # lens model for raw LRVs, None for stitched 360 files
        self.raw = False
        self.frame = None         # (w, h, bytes) waiting for upload
        self.ctx = self.prog = self.tex = None
        self._drag = None
        self.aspect = 16 / 9

    def initializeGL(self):
        import moderngl
        self.ctx = moderngl.create_context()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.vao = self.ctx.vertex_array(self.prog, [])

    def set_frame(self, w, h, data):
        self.frame = (w, h, data)
        self.update()

    def viewport(self):
        dpr = self.devicePixelRatioF()
        W, H = int(self.width() * dpr), int(self.height() * dpr)
        w, h = W, int(W / self.aspect)
        if h > H:
            h, w = H, int(H * self.aspect)
        return (W - w) // 2, (H - h) // 2, w, h

    def paintGL(self):
        ctx = self.ctx
        fbo = ctx.detect_framebuffer(self.defaultFramebufferObject())
        fbo.use()
        ctx.clear(0.04, 0.045, 0.055)
        if self.frame is not None:
            w, h, data = self.frame
            if self.tex is None or self.tex.size != (w, h):
                if self.tex:
                    self.tex.release()
                self.tex = ctx.texture((w, h), 4)
                self.tex.repeat_x, self.tex.repeat_y = True, False
            self.tex.write(data)
            self.frame = None
        if self.tex is None:
            return
        x, y, w, h = self.viewport()
        ctx.viewport = (x, y, w, h)
        ctx.scissor = (x, y, w, h)
        c = self.cam
        R = np.array(camera.rotation(c["yaw"], c["pitch"], c["roll"]), dtype="f4")
        th = math.tan(math.radians(c["fov"]) / 2)
        p = self.prog
        p["vp"].value = (x, y, w, h)
        p["R"].write(R.T.copy().tobytes())  # GLSL wants column-major
        p["tanHalf"].value = (th, th * h / w)
        mode = 1 if self.lens else (2 if self.raw else 0)
        p["mode"].value = mode
        if self.lens:
            p["fF"].value = tuple(self.lens["front"])
            p["fB"].value = tuple(self.lens["back"])
            p["edge"].value = math.radians(self.lens["edge_deg"])
        self.tex.use(0)
        p["src"].value = 0
        self.vao.render(vertices=3)
        ctx.scissor = None

    # look around: drag, wheel zoom, double-click to centre
    def mousePressEvent(self, e):
        self._drag = e.position()

    def mouseMoveEvent(self, e):
        if self._drag is None or self.raw and not self.lens:
            return
        d = e.position() - self._drag
        self._drag = e.position()
        k = self.cam["fov"] / max(1, self.viewport()[2] / self.devicePixelRatioF())
        self.cam["yaw"] = camera.wrap180(self.cam["yaw"] - d.x() * k)
        self.cam["pitch"] = max(-89.0, min(89.0, self.cam["pitch"] + d.y() * k))
        self.update()
        self.aimed.emit()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def wheelEvent(self, e):
        self.cam["fov"] = max(30.0, min(150.0, self.cam["fov"] * math.exp(-e.angleDelta().y() * 0.0012)))
        self.update()
        self.aimed.emit()


# ----------------------------------------------------------------------------- timeline
class Timeline(QWidget):
    """Whole recording: marks in green, the pending mark while you're marking, the playhead."""
    seek = Signal(float)
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(56)
        self.setCursor(Qt.PointingHandCursor)
        self.duration, self.pos, self.marks, self.sel, self.pending = 1.0, 0.0, [], -1, None

    def x_of(self, t):
        return 8 + (self.width() - 16) * t / max(self.duration, 1e-6)

    def t_of(self, x):
        return max(0.0, min(self.duration, (x - 8) / max(1, self.width() - 16) * self.duration))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#121419"))
        top, h = 10, 26
        p.fillRect(QRectF(8, top, self.width() - 16, h), QColor("#1e222a"))
        # minute ticks
        p.setPen(QColor("#3a404c"))
        p.setFont(QFont("Segoe UI", 8))
        step = 60 if self.duration > 300 else 10
        t = 0.0
        while t <= self.duration:
            x = self.x_of(t)
            p.drawLine(int(x), top + h, int(x), top + h + 4)
            if self.duration / step < 40 or int(t) % (step * 5) == 0:
                p.drawText(int(x) + 2, top + h + 15, fmt(t)[:5])
            t += step
        for i, m in enumerate(self.marks):
            col = QColor(61, 220, 132, 200 if i == self.sel else 110)
            p.fillRect(QRectF(self.x_of(m["start"]), top, max(3.0, self.x_of(m["end"]) - self.x_of(m["start"])), h), col)
        if self.pending is not None:
            a, b = sorted((self.pending, self.pos))
            p.fillRect(QRectF(self.x_of(a), top, max(2.0, self.x_of(b) - self.x_of(a)), h), QColor(61, 220, 132, 90))
        x = self.x_of(self.pos)
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(int(x), top - 4, int(x), top + h + 4)

    def mousePressEvent(self, e):
        t = self.t_of(e.position().x())
        for i, m in enumerate(self.marks):
            if m["start"] <= t <= m["end"]:
                self.picked.emit(i)
                break
        self.seek.emit(t)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.seek.emit(self.t_of(e.position().x()))


# ----------------------------------------------------------------------------- window
class Window(QMainWindow):
    def __init__(self, project_path):
        super().__init__()
        self.path = str(Path(project_path).resolve())
        self.proj = reframer.load_project(self.path)
        self.mtime = os.path.getmtime(self.path)
        self.sources = []          # [{path, ref, name, info, lens}]
        self.src = -1
        self.pending = None        # mark start while marking
        self.fps = 30.0
        self.duration = 1.0
        self.seek_to = None
        self.export_proc = None
        self.setWindowTitle(f"Reframer - {Path(self.path).parent.name}")
        self.setMinimumSize(900, 560)  # small enough for a 1280x720 (150% scaled 1080p) screen
        self.build()
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.on_frame)
        self.player.positionChanged.connect(self.on_position)
        self.player.mediaStatusChanged.connect(self.on_status)
        self.player.playbackStateChanged.connect(lambda *_: self.play_btn.setText("❚❚" if self.playing() else "▶"))
        self.player.errorOccurred.connect(lambda err, msg: self.status.setText(f"Playback error: {msg}"))
        self.load_sources()
        self.refresh_marks()
        if self.sources:
            self.set_source(0)
        self.watch = QTimer(self, interval=2000, timeout=self.check_disk)
        self.watch.start()

    # ---------------------------------------------------------------- layout
    def build(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        # top bar
        bar = QFrame(objectName="bar")
        bar.setFixedHeight(52)
        hb = QHBoxLayout(bar)
        hb.setContentsMargins(16, 0, 16, 0)
        hb.setSpacing(10)
        title = QLabel("Reframer", objectName="title")
        hb.addWidget(title)
        self.src_pick = QComboBox()
        self.src_pick.setFixedSize(360, BTN_H)
        self.src_pick.setFocusPolicy(Qt.NoFocus)
        self.src_pick.currentIndexChanged.connect(lambda i: self.set_source(i) if i != self.src else None)
        hb.addSpacing(12)
        hb.addWidget(self.src_pick)
        hb.addStretch(1)
        self.status = QLabel("", objectName="dim")
        self.status.setFixedWidth(520)
        self.status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hb.addWidget(self.status)
        self.open_btn = button("Open renders", 120, self.open_renders, tip="Show the exported files")
        hb.addWidget(self.open_btn)
        self.export_btn = button("Export", 110, self.export, primary=True,
                                 tip="Stitch the marked moments in 8K, make the AI angles and render them")
        hb.addWidget(self.export_btn)
        outer.addWidget(bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        # side panel
        side = QFrame(objectName="side")
        side.setFixedWidth(300)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 12, 0, 12)
        sv.setSpacing(8)
        lab = QLabel("MARKS", objectName="section")
        lab.setContentsMargins(14, 0, 0, 0)
        sv.addWidget(lab)
        self.mark_list = QListWidget()
        self.mark_list.setFocusPolicy(Qt.NoFocus)
        self.mark_list.setWordWrap(True)
        self.mark_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.mark_list.currentRowChanged.connect(self.select_mark)
        sv.addWidget(self.mark_list, 1)
        row = QHBoxLayout()
        row.setContentsMargins(12, 0, 12, 0)
        row.setSpacing(8)
        self.mark_btn = button("Mark  (M)", 130, self.mark_key, tip="Press at the start of a moment, again at the end")
        self.del_btn = button("Delete", 130, self.delete_mark)
        row.addWidget(self.mark_btn)
        row.addWidget(self.del_btn)
        sv.addLayout(row)
        sv.addSpacing(6)
        lab2 = QLabel("SELECTED MARK", objectName="section")
        lab2.setContentsMargins(14, 0, 0, 0)
        sv.addWidget(lab2)
        form = QVBoxLayout()
        form.setContentsMargins(12, 0, 12, 0)
        form.setSpacing(6)
        self.mark_info = QLabel("", objectName="dim")
        self.mark_info.setWordWrap(True)
        form.addWidget(self.mark_info)
        self.note = QPlainTextEdit()
        self.note.setPlaceholderText("What matters here? e.g. Zulu running, us on the bridge")
        self.note.setFixedHeight(64)
        self.note.textChanged.connect(lambda: self.note_timer.start())
        form.addWidget(self.note)
        frow = QHBoxLayout()
        frow.setSpacing(8)
        fl = QLabel("Follow", objectName="dim")
        fl.setFixedWidth(52)
        frow.addWidget(fl)
        self.focus = QComboBox()
        self.focus.addItems(FOCUS)
        self.focus.setFixedSize(130, BTN_H)
        self.focus.setFocusPolicy(Qt.NoFocus)
        self.focus.currentTextChanged.connect(self.set_focus)
        frow.addWidget(self.focus)
        frow.addStretch(1)
        form.addLayout(frow)
        prow = QHBoxLayout()
        prow.setSpacing(8)
        self.pin_btn = button("Pin view  (P)", 130, self.pin, tip="Follow what's in the centre of the view at this moment")
        self.clear_btn = button("Clear pins", 130, self.clear_pins)
        prow.addWidget(self.pin_btn)
        prow.addWidget(self.clear_btn)
        form.addLayout(prow)
        sv.addLayout(form)
        hint = QLabel("Space play · M mark start/end · P pin · ← → frame · Shift+← → 1 s · drag to look · wheel to zoom",
                      objectName="hint")
        hint.setWordWrap(True)
        hint.setContentsMargins(14, 6, 14, 0)
        sv.addWidget(hint)
        body.addWidget(side)
        # centre: view + transport + timeline
        centre = QVBoxLayout()
        centre.setContentsMargins(0, 0, 0, 0)
        centre.setSpacing(0)
        self.view = View()
        self.view.aimed.connect(self.update_hud)
        centre.addWidget(self.view, 1)
        tr = QFrame(objectName="transport")
        tr.setFixedHeight(48)
        th = QHBoxLayout(tr)
        th.setContentsMargins(16, 0, 16, 0)
        th.setSpacing(8)
        th.addWidget(button("−1 s", 56, lambda: self.nudge(-1.0)))
        self.play_btn = button("▶", 56, self.toggle_play)
        self.play_btn.setObjectName("play")
        th.addWidget(self.play_btn)
        th.addWidget(button("+1 s", 56, lambda: self.nudge(1.0)))
        self.time_lbl = QLabel("00:00.00 / 00:00.00")
        self.time_lbl.setFixedWidth(170)
        self.time_lbl.setFont(QFont("Consolas", 11))
        th.addSpacing(10)
        th.addWidget(self.time_lbl)
        self.hud = QLabel("", objectName="dim")
        th.addWidget(self.hud, 1)
        th.addWidget(button("Level view", 100, self.level, tip="Look straight ahead"))
        centre.addWidget(tr)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)
        self.timeline.picked.connect(lambda i: self.mark_list.setCurrentRow(i))
        centre.addWidget(self.timeline)
        body.addLayout(centre, 1)
        outer.addLayout(body, 1)
        self.setCentralWidget(root)
        self.note_timer = QTimer(self, singleShot=True, interval=600, timeout=self.save_note)
        for key, fn in (("Space", self.toggle_play), ("M", self.mark_key), ("P", self.pin),
                        ("Right", lambda: self.step(1)), ("Left", lambda: self.step(-1)),
                        ("Shift+Right", lambda: self.nudge(1.0)), ("Shift+Left", lambda: self.nudge(-1.0)),
                        ("Escape", self.cancel_mark), ("Delete", self.delete_mark)):
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.WindowShortcut)
            s.activated.connect(lambda fn=fn: None if self.note.hasFocus() else fn())

    # ---------------------------------------------------------------- media
    def load_sources(self):
        self.sources = []
        for p in reframer.project_sources(self.proj):
            info = reframer.probe(p)
            raw = reframer.is_raw(p, info)
            if raw and Path(p).suffix.lower() != ".lrv":
                continue  # .insv files are only for the export stitch
            if not raw:
                continue  # stitched clips are export intermediates; the app is for watching and marking
            model = None
            try:
                model = lens.for_source(p, info, Path(self.proj["_dir"]) / "analysis", reframer.FFMPEG)
            except Exception as e:  # noqa: BLE001
                print(f"[edit] no lens model for {Path(p).name}: {e}", file=sys.stderr)
            self.sources.append({"path": p, "ref": reframer.rel_ref(self.proj, p), "name": Path(p).name, "info": info,
                                 "lens": model})
        self.src_pick.blockSignals(True)
        self.src_pick.clear()
        for s in self.sources:
            mins = s["info"]["duration"] / 60
            self.src_pick.addItem(f"{s['name']}   ({mins:.0f} min)")
        self.src_pick.blockSignals(False)
        if not self.sources:
            self.status.setText("No camera files (LRV) in this project")

    def set_source(self, i):
        if i < 0 or i >= len(self.sources):
            return
        self.src = i
        s = self.sources[i]
        self.src_pick.setCurrentIndex(i)
        self.fps = s["info"]["fps"]
        self.duration = s["info"]["duration"]
        self.view.lens = s["lens"]
        self.view.raw = True
        self.timeline.duration = self.duration
        self.player.setSource(QUrl.fromLocalFile(s["path"]))
        self.pending = None
        self.refresh_marks()

    def on_status(self, st):
        if os.environ.get("REFRAMER_TRACE"):
            print(f"trace status={st.name} pos={self.player.position()} seek_to={self.seek_to}", file=sys.stderr)
        if st in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia) and self.seek_to is not None:
            self.player.setPosition(int(self.seek_to * 1000))
            self.seek_to = None
        if st == QMediaPlayer.LoadedMedia and not self.playing():
            self.player.pause()  # shows the first frame

    def on_frame(self, frame):
        if not frame.isValid():
            return
        img = frame.toImage()
        if img.isNull():
            return
        img = img.convertToFormat(QImage.Format_RGBA8888)
        self.view.set_frame(img.width(), img.height(), bytes(img.constBits()))
        self.frames_seen = getattr(self, "frames_seen", 0) + 1

    def on_position(self, ms):
        t = ms / 1000.0
        self.timeline.pos = t
        self.timeline.pending = self.pending
        self.timeline.update()
        self.time_lbl.setText(f"{fmt(t)} / {fmt(self.duration)}")

    def now(self):
        return self.player.position() / 1000.0

    def playing(self):
        return self.player.playbackState() == QMediaPlayer.PlayingState

    def toggle_play(self):
        self.player.pause() if self.playing() else self.player.play()

    def seek(self, t):
        t = max(0.0, min(self.duration, t))
        if os.environ.get("REFRAMER_TRACE"):
            print(f"trace seek {t} status={self.player.mediaStatus().name}", file=sys.stderr)
        if self.player.mediaStatus() in (QMediaPlayer.LoadingMedia, QMediaPlayer.NoMedia):
            self.seek_to = t
        else:
            self.player.setPosition(int(t * 1000))
        self.on_position(int(t * 1000))

    def step(self, n):
        self.player.pause()
        self.seek(self.now() + n / self.fps)

    def nudge(self, s):
        self.seek(self.now() + s)

    def level(self):
        self.view.cam.update(pitch=0.0, roll=0.0)
        self.view.update()
        self.update_hud()

    def update_hud(self):
        c = self.view.cam
        self.hud.setText(f"looking {c['yaw']:+.0f}°, {c['pitch']:+.0f}° · zoom {c['fov']:.0f}°   "
                         "· preview is not stabilized; exports are")

    # ---------------------------------------------------------------- marks
    def marks(self):
        return self.proj.setdefault("marks", [])

    def src_marks(self):
        """(index into marks, mark) for the file on screen."""
        if self.src < 0:
            return []
        me = self.sources[self.src]["path"]
        return [(i, m) for i, m in enumerate(self.marks()) if reframer.mark_source(self.proj, m) == me]

    def refresh_marks(self, select_id=None):
        cur = self.current_mark()
        select_id = select_id or (cur and cur["id"])
        self.mark_list.blockSignals(True)
        self.mark_list.clear()
        self.rows = self.src_marks()
        for _, m in self.rows:
            note = (m.get("note") or "").strip()
            pins = len(m.get("points") or [])
            text = f"{m['id']}   {fmt(m['start'])} – {fmt(m['end'])}   ({m['end'] - m['start']:.1f} s)"
            sub = f"\n{m.get('focus', 'auto')}{' · ' + str(pins) + ' pin' + ('s' if pins != 1 else '') if pins else ''}" \
                  f"{' · ' + note[:60] if note else ''}"
            it = QListWidgetItem(text + sub)
            self.mark_list.addItem(it)
        row = next((r for r, (_, m) in enumerate(self.rows) if m["id"] == select_id), -1)
        self.mark_list.setCurrentRow(row)
        self.mark_list.blockSignals(False)
        self.timeline.marks = [m for _, m in self.rows]
        self.timeline.sel = row
        self.timeline.update()
        self.show_mark()

    def current_mark(self):
        r = self.mark_list.currentRow() if hasattr(self, "rows") else -1
        return self.rows[r][1] if 0 <= r < len(getattr(self, "rows", [])) else None

    def select_mark(self, row):
        self.timeline.sel = row
        self.timeline.update()
        m = self.current_mark()
        if m:
            self.seek(m["start"])
        self.show_mark()

    def show_mark(self):
        m = self.current_mark()
        for w in (self.note, self.focus, self.del_btn, self.pin_btn, self.clear_btn):
            w.setEnabled(m is not None)
        self.note.blockSignals(True)
        self.focus.blockSignals(True)
        if m:
            pins = m.get("points") or []
            self.mark_info.setText(f"{m['id']}: {fmt(m['start'])} to {fmt(m['end'])}"
                                   f"{' · ' + str(len(pins)) + ' pinned' if pins else ''}")
            if self.note.toPlainText() != (m.get("note") or ""):
                self.note.setPlainText(m.get("note") or "")
            self.focus.setCurrentText(m.get("focus", "auto"))
        else:
            self.mark_info.setText("Press M where a moment starts and M again where it ends.")
            self.note.setPlainText("")
        self.note.blockSignals(False)
        self.focus.blockSignals(False)
        self.mark_btn.setText("End mark  (M)" if self.pending is not None else "Mark  (M)")

    def next_id(self):
        used = {m["id"] for m in self.marks()}
        i = 1
        while f"M{i:02d}" in used:
            i += 1
        return f"M{i:02d}"

    def mark_key(self):
        if self.src < 0:
            return
        t = round(self.now(), 3)
        if self.pending is None:
            self.pending = t
            self.status.setText(f"Marking from {fmt(t)}. Press M again where it ends (Esc cancels).")
            self.show_mark()
            return
        a, b = sorted((self.pending, t))
        self.pending = None
        self.timeline.pending = None
        if b - a < 0.5:
            self.status.setText("Mark too short")
            self.show_mark()
            return
        m = {"id": self.next_id(), "source": self.sources[self.src]["ref"], "start": a, "end": b, "note": "", "focus": "auto"}
        self.marks().append(m)
        self.marks().sort(key=lambda x: (x.get("source", ""), x["start"]))
        self.save()
        self.refresh_marks(select_id=m["id"])
        self.status.setText(f"{m['id']} marked ({b - a:.1f} s). Add a note about what matters.")

    def cancel_mark(self):
        self.pending = None
        self.timeline.pending = None
        self.timeline.update()
        self.status.setText("")
        self.show_mark()

    def delete_mark(self):
        m = self.current_mark()
        if not m:
            return
        if QMessageBox.question(self, "Delete mark", f"Delete {m['id']} ({fmt(m['start'])} – {fmt(m['end'])})?") \
                != QMessageBox.Yes:
            return
        self.marks().remove(m)
        self.save()
        self.refresh_marks()

    def save_note(self):
        m = self.current_mark()
        if m and (m.get("note") or "") != self.note.toPlainText():
            m["note"] = self.note.toPlainText()
            self.save()
            self.refresh_marks()

    def set_focus(self, f):
        m = self.current_mark()
        if m and m.get("focus") != f:
            m["focus"] = f
            self.save()
            self.refresh_marks()

    def pin(self):
        t = self.now()
        hit = [m for _, m in self.src_marks() if m["start"] - 1e-3 <= t <= m["end"] + 1e-3]
        if not hit:
            self.status.setText("Move the playhead inside a mark to pin what to follow")
            return
        m = hit[0]
        c = self.view.cam
        m.setdefault("points", []).append({"t": round(t, 3), "yaw": round(camera.wrap180(c["yaw"]), 2),
                                           "pitch": round(c["pitch"], 2)})
        self.save()
        self.refresh_marks(select_id=m["id"])
        self.status.setText(f"Pinned the centre of the view in {m['id']} at {fmt(t)}")

    def clear_pins(self):
        m = self.current_mark()
        if m and m.get("points"):
            del m["points"]
            self.save()
            self.refresh_marks()

    # ---------------------------------------------------------------- file
    def save(self):
        reframer.save_project(self.proj)
        self.mtime = os.path.getmtime(self.path)

    def check_disk(self):
        """Claude (or an export) may change the project while the app is open: pick that up."""
        try:
            mt = os.path.getmtime(self.path)
        except OSError:
            return
        if mt > self.mtime + 1e-6:
            cur = self.current_mark()
            self.proj = reframer.load_project(self.path)
            self.mtime = mt
            self.refresh_marks(select_id=cur and cur["id"])

    # ---------------------------------------------------------------- export
    def export(self):
        if not self.marks():
            self.status.setText("Mark something first: M at the start, M at the end")
            return
        self.save()
        self.export_proc = QProcess(self)
        self.export_proc.setProcessChannelMode(QProcess.MergedChannels)
        self.export_proc.readyReadStandardOutput.connect(self.export_output)
        self.export_proc.finished.connect(self.export_done)
        self.export_btn.setEnabled(False)
        self.export_btn.setText("Exporting…")
        self.status.setText(f"Exporting {len(self.marks())} marks…")
        self.export_proc.start(sys.executable, [str(HERE / "reframer.py"), "export", self.path])

    def export_output(self):
        txt = bytes(self.export_proc.readAllStandardOutput()).decode("utf-8", "replace")
        lines = [l.strip() for l in txt.replace("\r", "\n").split("\n") if l.strip() and not l.strip().startswith("sdk:")]
        if lines:
            self.status.setText(lines[-1][:90])

    def export_done(self, code, _status):
        self.export_btn.setEnabled(True)
        self.export_btn.setText("Export")
        self.status.setText("Export finished. Click Open renders." if code == 0 else "Export failed (see the terminal)")
        self.check_disk()

    def open_renders(self):
        out = Path(reframer.output_settings(self.proj, False)[3])
        out.mkdir(parents=True, exist_ok=True)
        os.startfile(str(out))  # noqa: S606 (Windows Explorer)

    def closeEvent(self, e):
        st = _settings()
        st.setValue("maximized", self.isMaximized())
        if not self.isMaximized():
            st.setValue("geometry", self.geometry())
        self.note_timer.stop()
        self.save_note()
        if self.export_proc and self.export_proc.state() != QProcess.NotRunning:
            if QMessageBox.question(self, "Export running", "An export is still running. Quit anyway?") != QMessageBox.Yes:
                e.ignore()
                return
        super().closeEvent(e)


PREF_W, PREF_H = 1500, 920


def _settings():
    from PySide6.QtCore import QSettings
    return QSettings("reframer", "app")


def place_window(w, app):
    """Open fully on one screen, never clipped (Chance has three screens with different scaling).
    Reopen where it was last closed if that is still entirely on a screen; otherwise top-left of
    the main screen, sized to fit inside its usable area (taskbar excluded)."""
    from PySide6.QtCore import QRect
    st = _settings()
    last = st.value("geometry")      # client-area rect from the last session
    maxed = st.value("maximized") in (True, "true")
    target = None
    if isinstance(last, QRect):
        for scr in app.screens():
            if scr.availableGeometry().adjusted(0, 0, 0, 0).contains(last.adjusted(-8, -32, 8, 8)):  # with frame
                target = (scr, last)
                break
    if target is None:
        scr = app.primaryScreen()
        a = scr.availableGeometry()
        fw, fh = 16, 40                           # border + title bar allowance until the real frame is known
        cw, ch = min(PREF_W, a.width() - fw), min(PREF_H, a.height() - fh)
        target = (scr, QRect(a.x() + 8, a.y() + 32, cw, ch))
    scr, geo = target
    w.setGeometry(geo)
    if maxed:
        w.showMaximized()
    else:
        w.show()
    QTimer.singleShot(0, lambda: keep_on_screen(w, app))


def keep_on_screen(w, app):
    """Once Windows has added the real title bar and borders, pull the whole frame inside one screen."""
    if w.isMaximized():
        return
    fr = w.frameGeometry()
    scr = app.screenAt(fr.center()) or app.primaryScreen()
    a = scr.availableGeometry()
    if a.contains(fr):
        return
    extra_w, extra_h = fr.width() - w.width(), fr.height() - w.height()
    cw, ch = min(w.width(), a.width() - extra_w), min(w.height(), a.height() - extra_h)
    w.resize(max(cw, w.minimumWidth()), max(ch, w.minimumHeight()))
    fr = w.frameGeometry()
    x = min(max(fr.x(), a.x()), a.right() - fr.width() + 1)
    y = min(max(fr.y(), a.y()), a.bottom() - fr.height() + 1)
    w.move(x, y)


def run(project_path, selftest=None, t=None, yaw=None, pitch=None, fov=None):
    fmt_ = QSurfaceFormat()
    fmt_.setVersion(3, 3)
    fmt_.setProfile(QSurfaceFormat.CoreProfile)
    QSurfaceFormat.setDefaultFormat(fmt_)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w = Window(project_path)
    for k, v in (("yaw", yaw), ("pitch", pitch), ("fov", fov)):
        if v is not None:
            w.view.cam[k] = float(v)
    w.update_hud()
    place_window(w, app)
    if t is not None:
        w.seek(float(t))
    if selftest:  # load, seek, wait for real frames, save a screenshot of the window, quit
        t0 = time.time()

        def check():
            got = getattr(w, "frames_seen", 0)
            if (got >= 3 and abs(w.now() - (t or 0)) < 1.0) or time.time() - t0 > 40:
                QTimer.singleShot(800, lambda: (w.grab().save(selftest), print(
                    f"selftest: frames={got} pos={w.now():.2f}s status={w.player.mediaStatus().name} "
                    f"error={w.player.errorString()!r}"), app.quit()))
            else:
                QTimer.singleShot(250, check)
        QTimer.singleShot(500, check)
    return app.exec()
