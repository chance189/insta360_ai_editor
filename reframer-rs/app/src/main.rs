//! Reframer: watch Insta360 recordings in real time as a 360 view.
//!
//!     reframer [FILE.insv | FILE.lrv]
//!
//! Plays the full-quality .insv (both lenses, GPU-decoded and downscaled for preview) or the
//! camera's low-res .lrv. Drag to look around, wheel to zoom.
//!
//! Layout: main.rs (state the UI binds to), player.rs (decode thread), bridge.rs (frames into Qt),
//! shaders/view.frag (the 360 view), qml/main.qml (the window).
#![recursion_limit = "1024"] // the cpp! macro expands C++ blocks recursively
mod bridge;
mod detect;
mod highlights;
mod imu;
mod player;
mod stab;

use bridge::Sink;
use qmetaobject::prelude::*;
use qmetaobject::{queued_callback, QPointer};
use qttypes::{QVariant, QVariantList, QVariantMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::mpsc::{channel, Sender};
use std::thread::JoinHandle;

/// Lens circles fitted from this camera's footage (tools/reframer/lens.py): centre x, y and
/// radius x, y in texture units, plus the angle at the circle's edge. Per lens for the .insv,
/// halves of one frame for the .lrv.
const EDGE_DEG: f64 = 103.5;
const INSV_FRONT: [f64; 4] = [0.4998, 0.4992, 0.5287, 0.5287];
const INSV_BACK: [f64; 4] = [0.4991, 0.4995, 0.5291, 0.5291];
const LRV_FRONT: [f64; 4] = [0.7499, 0.4992, 0.2643, 0.5287];
const LRV_BACK: [f64; 4] = [0.2496, 0.4995, 0.2645, 0.5291];

fn list(v: [f64; 4]) -> QVariantList {
    v.iter().map(|x| QVariant::from(*x)).collect()
}

fn fmt_time(t: f64) -> String {
    let t = t.max(0.0);
    format!("{:02}:{:05.2}", (t / 60.0) as u32, t % 60.0)
}

#[derive(QObject, Default)]
struct Backend {
    base: qt_base_class!(trait QObject),
    // file
    file_name: qt_property!(QString; NOTIFY media_changed),
    info_text: qt_property!(QString; NOTIFY media_changed),
    duration: qt_property!(f64; NOTIFY media_changed),
    frame_w: qt_property!(i32; NOTIFY media_changed),
    frame_h: qt_property!(i32; NOTIFY media_changed),
    side_by_side: qt_property!(f64; NOTIFY media_changed),
    lens_front: qt_property!(QVariantList; NOTIFY media_changed),
    lens_back: qt_property!(QVariantList; NOTIFY media_changed),
    edge: qt_property!(f64; NOTIFY media_changed),
    media_changed: qt_signal!(),
    // playback
    position: qt_property!(f64; NOTIFY position_changed),
    time_text: qt_property!(QString; NOTIFY position_changed),
    playing: qt_property!(bool; NOTIFY position_changed),
    status: qt_property!(QString; NOTIFY position_changed),
    position_changed: qt_signal!(),
    // view
    yaw: qt_property!(f64; NOTIFY view_changed),
    pitch: qt_property!(f64; NOTIFY view_changed),
    fov: qt_property!(f64; NOTIFY view_changed),
    view_text: qt_property!(QString; NOTIFY view_changed),
    view_changed: qt_signal!(),
    shader_url: qt_property!(QString; CONST),
    trace: qt_property!(bool; CONST),
    start_tab: qt_property!(i32; CONST),
    // stabilization
    stab_on: qt_property!(bool; NOTIFY stab_changed),
    stab_available: qt_property!(bool; NOTIFY stab_changed),
    stab_text: qt_property!(QString; NOTIFY stab_changed),
    stab_matrix: qt_property!(QVariant; NOTIFY stab_frame), // a QMatrix4x4
    stab_changed: qt_signal!(),
    stab_frame: qt_signal!(),
    toggle_stab: qt_method!(fn(&mut self)),
    // highlights
    hl_items: qt_property!(QVariantList; NOTIFY hl_changed),
    hl_status: qt_property!(QString; NOTIFY hl_changed),
    hl_busy: qt_property!(bool; NOTIFY hl_changed),
    hl_progress: qt_property!(f64; NOTIFY hl_changed),
    hl_can_scan: qt_property!(bool; NOTIFY hl_changed),
    hl_changed: qt_signal!(),
    find_highlights: qt_method!(fn(&mut self)),
    // people and animals
    ev_items: qt_property!(QVariantList; NOTIFY ev_changed),
    ev_status: qt_property!(QString; NOTIFY ev_changed),
    ev_busy: qt_property!(bool; NOTIFY ev_changed),
    ev_progress: qt_property!(f64; NOTIFY ev_changed),
    ev_can_scan: qt_property!(bool; NOTIFY ev_changed),
    ev_scanned: qt_property!(bool; NOTIFY ev_changed),
    ev_show_known: qt_property!(bool; NOTIFY ev_changed),
    ev_known_count: qt_property!(i32; NOTIFY ev_changed),
    ev_changed: qt_signal!(),
    find_people: qt_method!(fn(&mut self)),
    toggle_show_known: qt_method!(fn(&mut self)),
    // self-test: open, seek, screenshot, play a few seconds, screenshot, quit (--selftest OUT.png)
    selftest_state: qt_property!(i32; NOTIFY selftest_changed), // 0 off/waiting, 1 grab still, 2 playing, 3 grab playing, 4 quit
    selftest_file: qt_property!(QString; NOTIFY selftest_changed),
    selftest_play_ms: qt_property!(i32; NOTIFY selftest_changed),
    selftest_changed: qt_signal!(),
    selftest_next: qt_method!(fn(&mut self)),
    log: qt_method!(fn(&self, msg: QString)),
    selftest_grab: qt_method!(fn(&mut self, window: QVariant)),

    set_sinks: qt_method!(fn(&mut self, front: QVariant, back: QVariant)),
    open: qt_method!(fn(&mut self, path: QString)),
    toggle_play: qt_method!(fn(&mut self)),
    seek: qt_method!(fn(&mut self, t: f64)),
    step: qt_method!(fn(&mut self, frames: i32)),
    look: qt_method!(fn(&mut self, dx: f64, dy: f64, view_width: f64)),
    zoom: qt_method!(fn(&mut self, wheel_delta: f64)),
    level: qt_method!(fn(&mut self)),

    sinks: Vec<Sink>,
    cmd: Option<Sender<player::Cmd>>,
    thread: Option<JoinHandle<()>>,
    start_file: Option<String>,
    selftest: Option<SelfTest>,
    last_fps: f64,
    last_stab: Option<[f32; 9]>,
    current_file: Option<std::path::PathBuf>,
    hl_cancel: Option<Arc<AtomicBool>>,
    ev_all: Vec<detect::Event>,
    ev_cancel: Option<Arc<AtomicBool>>,
}

fn ev_list(events: &[detect::Event], show_known: bool) -> QVariantList {
    events
        .iter()
        .filter(|e| show_known || !e.known)
        .map(|e| {
            let color = if e.known { "#8d939e" } else if e.kind == "person" { "#ff8a65" } else { "#81c784" };
            let mut m = QVariantMap::default();
            m.insert("start".into(), QVariant::from(e.start));
            m.insert("end".into(), QVariant::from(e.end));
            m.insert("label".into(), QVariant::from(QString::from(e.label.as_str())));
            m.insert("color".into(), QVariant::from(QString::from(color)));
            let detail = if e.faces_seen > 0 && e.kind == "person" { format!(", face seen {}x", e.faces_seen) } else { String::new() };
            m.insert("range".into(), QVariant::from(QString::from(format!("{} - {}  ({} sightings{})", fmt_short(e.start), fmt_short(e.end), e.detections, detail))));
            QVariant::from(m)
        })
        .collect()
}

/// Colour per highlight kind, for the list and the timeline markers.
fn hl_color(label: &str) -> &'static str {
    match label {
        "Bridge or boardwalk" => "#f0a040",
        "Water" => "#4fc3f7",
        "Low sun" => "#ffd54f",
        "Open field" => "#81c784",
        "Woods trail" => "#a1887f",
        "Street" => "#b0bec5",
        _ => "#ce93d8", // looks different
    }
}

fn hl_list(events: &[highlights::Event]) -> QVariantList {
    events
        .iter()
        .map(|e| {
            let mut m = QVariantMap::default();
            m.insert("start".into(), QVariant::from(e.start));
            m.insert("end".into(), QVariant::from(e.end));
            m.insert("peak".into(), QVariant::from(e.peak));
            m.insert("label".into(), QVariant::from(QString::from(e.label.as_str())));
            m.insert("color".into(), QVariant::from(QString::from(hl_color(&e.label))));
            m.insert("range".into(), QVariant::from(QString::from(format!("{} - {}", fmt_short(e.start), fmt_short(e.end)))));
            QVariant::from(m)
        })
        .collect()
}

fn fmt_short(t: f64) -> String {
    format!("{}:{:02}", (t / 60.0) as u32, (t % 60.0) as u32)
}

fn mat4(m: Option<[f32; 9]>) -> QVariant {
    let m = m.unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    bridge::matrix4x4(&[m[0], m[1], m[2], 0.0, m[3], m[4], m[5], 0.0, m[6], m[7], m[8], 0.0, 0.0, 0.0, 0.0, 1.0])
}

struct SelfTest {
    out: String,
    t: f64,
    play_secs: f64,
}

impl Backend {
    fn set_sinks(&mut self, front: QVariant, back: QVariant) {
        self.sinks = [front, back].iter().filter_map(Sink::from_variant).collect();
        if let Some(f) = self.start_file.take() {
            self.open(f.into());
        }
    }

    fn stop(&mut self) {
        if let Some(tx) = self.cmd.take() {
            let _ = tx.send(player::Cmd::Quit);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    fn open(&mut self, path: QString) {
        let mut path = path.to_string();
        if let Some(p) = path.strip_prefix("file:///") {
            path = p.to_string(); // from the file dialog
        }
        self.stop();
        if let Some(c) = self.hl_cancel.take() {
            c.store(true, Ordering::Relaxed); // a scan of the previous recording
        }
        if let Some(c) = self.ev_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
        self.current_file = Some(std::path::PathBuf::from(&path));
        self.load_highlights();
        self.load_people();
        self.status = format!("Opening {}...", path).into();
        self.position_changed();
        let me = QPointer::from(&*self);
        let on_report = queued_callback(move |r: player::Report| {
            if let Some(this) = me.as_pinned() {
                this.borrow_mut().apply(r);
            }
        });
        let (tx, rx) = channel();
        let sinks = self.sinks.clone();
        self.thread = Some(std::thread::spawn(move || player::run(path, sinks, rx, on_report)));
        self.cmd = Some(tx);
        if let Some(st) = &self.selftest {
            self.send(player::Cmd::Seek(st.t));
        }
    }

    fn selftest_grab(&mut self, window: QVariant) {
        let path = self.selftest_file.to_string();
        let ok = bridge::grab_window(&window, &path);
        eprintln!("selftest: grab {path}: {ok}");
        self.selftest_next();
    }

    fn log(&self, msg: QString) {
        eprintln!("qml: {msg}");
    }

    fn selftest_next(&mut self) {
        let Some(st) = &self.selftest else { return };
        match self.selftest_state {
            1 => {
                println!("selftest: still saved to {} at {:.2}s", st.out, self.position);
                if st.play_secs > 0.0 {
                    self.selftest_play_ms = (st.play_secs * 1000.0) as i32;
                    self.selftest_state = 2;
                    self.send(player::Cmd::Toggle);
                } else {
                    self.selftest_state = 4;
                }
            }
            2 => {
                println!("selftest: played to {:.2}s, showing {:.1} fps", self.position, self.last_fps);
                self.selftest_file = st.out.replace(".png", "_playing.png").into();
                self.selftest_state = 3;
            }
            3 => {
                println!("selftest: playing frame saved to {}", self.selftest_file);
                self.send(player::Cmd::Toggle);
                self.selftest_state = 4;
            }
            _ => {}
        }
        self.selftest_changed();
    }

    /// A report from the decode thread, on the GUI thread.
    fn apply(&mut self, r: player::Report) {
        if std::env::var_os("REFRAMER_TRACE").is_some() {
            eprintln!("trace report: pos={:.3} playing={} fps={:.1} info={} err={:?}", r.position, r.playing, r.shown_fps, r.info.is_some(), r.error);
        }
        if let Some(e) = r.error {
            self.status = format!("Can't play this file: {e}").into();
            self.position_changed();
            return;
        }
        if let Some(st) = r.stab_status {
            // a status-only report: leave the playhead alone
            self.stab_available = st.starts_with("Stabilized");
            self.stab_text = st.into();
            self.stab_changed();
            return;
        }
        if r.stab.is_some() {
            if std::env::var_os("REFRAMER_TRACE").is_some() {
                eprintln!("trace stab at {:.3}: {:?} (on={})", r.position, r.stab.map(|m| m.map(|v| (v * 1000.0).round() / 1000.0)), self.stab_on);
            }
            self.last_stab = r.stab;
            self.stab_matrix = mat4(if self.stab_on { r.stab } else { None });
            self.stab_frame();
        }
        if let Some(i) = r.info {
            self.last_stab = None;
            self.stab_available = false;
            self.stab_text = "Reading the camera's motion data...".into();
            self.stab_matrix = mat4(None);
            self.stab_changed();
            self.stab_frame();
            let name = std::path::Path::new(&i.file).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            self.file_name = name.into();
            self.duration = i.duration;
            self.frame_w = i.frame_w as i32;
            self.frame_h = i.frame_h as i32;
            let insv = i.lenses == 2;
            self.side_by_side = if insv { 0.0 } else { 1.0 };
            self.lens_front = list(if insv { INSV_FRONT } else { LRV_FRONT });
            self.lens_back = list(if insv { INSV_BACK } else { LRV_BACK });
            self.edge = EDGE_DEG;
            self.info_text = format!(
                "{}\n{} lens{}, {}x{} each\n{:.1} min at {:.2} fps\nPreview: {}x{} per lens, decoded on the GPU",
                if insv { "Full-quality recording (.insv)" } else { "Camera preview file (.lrv)" },
                i.lenses,
                if i.lenses == 1 { " pair side by side" } else { "es" },
                i.source_w,
                i.source_h,
                i.duration / 60.0,
                i.fps,
                i.frame_w,
                i.frame_h,
            )
            .into();
            self.media_changed();
        }
        self.position = r.position;
        self.playing = r.playing;
        if r.shown_fps > 0.0 {
            self.last_fps = r.shown_fps;
        }
        if let Some(st) = &self.selftest {
            if self.selftest_state == 0 && !r.playing && (r.position - st.t).abs() < 0.1 && self.duration > 0.0 {
                self.selftest_file = st.out.clone().into();
                self.selftest_state = 1;
                eprintln!("selftest: at {:.3}s, grabbing in 1.5 s", r.position);
                self.selftest_changed();
            }
        }
        self.time_text = format!("{} / {}", fmt_time(r.position), fmt_time(self.duration)).into();
        self.status = if r.playing && r.shown_fps > 0.0 {
            format!("Playing · {:.0} fps", r.shown_fps)
        } else {
            "Paused · drag to look around, wheel to zoom".to_string()
        }
        .into();
        self.position_changed();
    }

    /// Cached highlights for the open recording, if it was scanned before.
    fn load_highlights(&mut self) {
        let lrv = self.current_file.as_deref().and_then(highlights::lrv_for);
        self.hl_busy = false;
        self.hl_progress = 0.0;
        self.hl_can_scan = lrv.is_some() && highlights::tools_dir().is_some();
        match lrv.as_deref().and_then(highlights::load_cached) {
            Some(ev) => {
                self.hl_items = hl_list(&ev);
                self.hl_status = format!("{} highlights (from the last scan)", ev.len()).into();
            }
            None => {
                self.hl_items = QVariantList::default();
                self.hl_status = if lrv.is_none() {
                    "Highlights need the camera's LRV file next to the recording.".into()
                } else if !self.hl_can_scan {
                    "Highlight models aren't installed (tools/models).".into()
                } else {
                    "Not scanned yet. Takes about 40 s for 30 min.".into()
                };
            }
        }
        self.hl_changed();
    }

    fn set_events(&mut self, ev: Vec<detect::Event>) {
        self.ev_known_count = ev.iter().filter(|e| e.known).count() as i32;
        self.ev_items = ev_list(&ev, self.ev_show_known);
        self.ev_all = ev;
    }

    /// Cached people/animal events for the open recording, if it was scanned with the current photos.
    fn load_people(&mut self) {
        let lrv = self.current_file.as_deref().and_then(highlights::lrv_for);
        let models = highlights::tools_dir().map(|t| t.join("models/rf-detr-small/model.onnx").exists()).unwrap_or(false);
        self.ev_busy = false;
        self.ev_can_scan = lrv.is_some() && models;
        match lrv.as_deref().and_then(detect::load_cached) {
            Some(ev) => {
                let n = ev.iter().filter(|e| !e.known).count();
                self.set_events(ev);
                self.ev_scanned = true;
                self.ev_status = format!("{n} events (from the last scan)").into();
            }
            None => {
                self.set_events(vec![]);
                self.ev_scanned = false;
                let people = detect::people_dir().map(|d| d.display().to_string()).unwrap_or_default();
                self.ev_status = if lrv.is_none() {
                    "Needs the camera's LRV file next to the recording.".into()
                } else if !models {
                    "The detector isn't installed (tools/models/rf-detr-small, see README).".into()
                } else {
                    format!("Not scanned yet (about 4 min for 30 min). To skip the regulars, put a few clear photos of each in {people}\\<name>\\.").into()
                };
            }
        }
        self.ev_changed();
    }

    fn toggle_show_known(&mut self) {
        self.ev_show_known = !self.ev_show_known;
        self.ev_items = ev_list(&self.ev_all, self.ev_show_known);
        self.ev_changed();
    }

    fn find_people(&mut self) {
        if self.ev_busy {
            return;
        }
        let Some(lrv) = self.current_file.as_deref().and_then(highlights::lrv_for) else { return };
        let cancel = Arc::new(AtomicBool::new(false));
        self.ev_cancel = Some(cancel.clone());
        self.ev_busy = true;
        self.ev_progress = 0.0;
        self.ev_status = "Starting...".into();
        self.ev_changed();
        let me = QPointer::from(&*self);
        let on_progress = queued_callback(move |(f, msg): (f64, String)| {
            if let Some(this) = me.as_pinned() {
                let mut b = this.borrow_mut();
                if b.ev_busy {
                    b.ev_progress = f;
                    b.ev_status = msg.into();
                    b.ev_changed();
                }
            }
        });
        let me2 = QPointer::from(&*self);
        let on_done = queued_callback(move |r: Result<Vec<detect::Event>, String>| {
            if let Some(this) = me2.as_pinned() {
                let mut b = this.borrow_mut();
                b.ev_busy = false;
                match r {
                    Ok(ev) => {
                        let people = ev.iter().filter(|e| e.kind == "person" && !e.known).count();
                        let animals = ev.iter().filter(|e| e.kind == "animal" && !e.known).count();
                        let known = ev.iter().filter(|e| e.known).count();
                        b.ev_status = format!("{people} people and {animals} animal events; {known} with regulars hidden").into();
                        b.ev_scanned = true;
                        b.set_events(ev);
                    }
                    Err(e) if e == "cancelled" => {}
                    Err(e) => b.ev_status = format!("People & animals failed: {e}").into(),
                }
                b.ev_changed();
            }
        });
        std::thread::spawn(move || {
            let r = detect::scan(&lrv, &|f, m| on_progress((f, m)), &cancel);
            on_done(r);
        });
    }

    fn find_highlights(&mut self) {
        if self.hl_busy {
            return;
        }
        let Some(lrv) = self.current_file.as_deref().and_then(highlights::lrv_for) else { return };
        let cancel = Arc::new(AtomicBool::new(false));
        self.hl_cancel = Some(cancel.clone());
        self.hl_busy = true;
        self.hl_progress = 0.0;
        self.hl_status = "Starting...".into();
        self.hl_changed();
        let me = QPointer::from(&*self);
        let on_progress = queued_callback(move |(f, msg): (f64, String)| {
            if let Some(this) = me.as_pinned() {
                let mut b = this.borrow_mut();
                if b.hl_busy {
                    b.hl_progress = f;
                    b.hl_status = msg.into();
                    b.hl_changed();
                }
            }
        });
        let me2 = QPointer::from(&*self);
        let on_done = queued_callback(move |r: Result<Vec<highlights::Event>, String>| {
            if let Some(this) = me2.as_pinned() {
                let mut b = this.borrow_mut();
                b.hl_busy = false;
                match r {
                    Ok(ev) => {
                        b.hl_status = format!("Found {} highlights", ev.len()).into();
                        b.hl_items = hl_list(&ev);
                    }
                    Err(e) if e == "cancelled" => {}
                    Err(e) => b.hl_status = format!("Highlights failed: {e}").into(),
                }
                b.hl_changed();
            }
        });
        std::thread::spawn(move || {
            let r = highlights::scan(&lrv, &|f, m| on_progress((f, m)), &cancel);
            on_done(r);
        });
    }

    fn toggle_stab(&mut self) {
        self.stab_on = !self.stab_on;
        self.stab_matrix = mat4(if self.stab_on { self.last_stab } else { None });
        self.stab_changed();
        self.stab_frame();
    }

    fn send(&self, c: player::Cmd) {
        if let Some(tx) = &self.cmd {
            let _ = tx.send(c);
        }
    }
    fn toggle_play(&mut self) {
        self.send(player::Cmd::Toggle);
    }
    fn seek(&mut self, t: f64) {
        self.send(player::Cmd::Seek(t));
    }
    fn step(&mut self, frames: i32) {
        self.send(player::Cmd::Step(frames));
    }

    fn look(&mut self, dx: f64, dy: f64, view_width: f64) {
        let k = self.fov / view_width.max(1.0);
        self.yaw = ((self.yaw - dx * k + 180.0).rem_euclid(360.0)) - 180.0;
        self.pitch = (self.pitch + dy * k).clamp(-89.0, 89.0);
        self.view_moved();
    }
    fn zoom(&mut self, wheel_delta: f64) {
        self.fov = (self.fov * (-wheel_delta * 0.0012).exp()).clamp(30.0, 150.0);
        self.view_moved();
    }
    fn level(&mut self) {
        self.pitch = 0.0;
        self.view_moved();
    }
    fn view_moved(&mut self) {
        self.view_text = format!("looking {:+.0}°, {:+.0}° · zoom {:.0}°", self.yaw, self.pitch, self.fov).into();
        self.view_changed();
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        if let Some(c) = self.ev_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
        if let Some(c) = self.hl_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
        self.stop();
    }
}

/// The compiled view shader ships inside the exe; Qt loads it from a file URL.
fn shader_url() -> String {
    let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/view.frag.qsb"));
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("shaders"))).unwrap();
    std::fs::create_dir_all(&dir).expect("can't create the shader folder next to the exe");
    let path = dir.join("view.frag.qsb");
    std::fs::write(&path, bytes).expect("can't write the view shader");
    format!("file:///{}", path.to_string_lossy().replace('\\', "/"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = args.iter().position(|a| a == "--imu-scan") {
        let v: Vec<f64> = args[i + 1..].iter().take(3).filter_map(|x| x.parse().ok()).collect();
        imu::print_scan(&args[0], v[0], v[1], v.get(2).copied().unwrap_or(1.0));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--imu-csv") {
        let v: Vec<f64> = args[i + 2..].iter().take(2).filter_map(|x| x.parse().ok()).collect();
        imu::write_csv(&args[0], &args[i + 1], v[0], v[1]);
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--stab-csv") {
        let v: Vec<f64> = args[i + 2..].iter().take(3).filter_map(|x| x.parse().ok()).collect();
        stab::write_csv(&args[0], &args[i + 1], v[0], v[1], v[2]);
        return;
    }
    if args.iter().any(|a| a == "--people") {
        detect::print_scan(&args[0]);
        return;
    }
    if args.iter().any(|a| a == "--highlights") {
        highlights::print_scan(&args[0]);
        return;
    }
    if args.iter().any(|a| a == "--imu") {
        if let Some(f) = args.first() {
            imu::print_summary(f);
        }
        return;
    }
    ffmpeg_next::init().expect("FFmpeg failed to initialise");
    std::env::set_var("QT_QUICK_CONTROLS_STYLE", "Material");
    let mut b = Backend::default();
    b.shader_url = shader_url().into();
    // reframer [FILE] [--t S] [--yaw Y] [--pitch P] [--fov F] [--selftest OUT.png] [--play SECONDS]
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str| opt(name).and_then(|v| v.parse::<f64>().ok());
    b.start_file = args.first().filter(|a| !a.starts_with("--")).cloned();
    if let Some(out) = opt("--selftest") {
        b.selftest = Some(SelfTest { out, t: num("--t").unwrap_or(0.0), play_secs: num("--play").unwrap_or(0.0) });
    }
    b.yaw = num("--yaw").unwrap_or(0.0);
    b.pitch = num("--pitch").unwrap_or(0.0);
    let fov_arg = num("--fov");
    b.lens_front = list(INSV_FRONT);
    b.lens_back = list(INSV_BACK);
    b.edge = EDGE_DEG;
    (b.frame_w, b.frame_h) = (16, 16);
    b.time_text = "00:00.00 / 00:00.00".into();
    b.status = "Open a recording (.insv or .lrv)".into();
    b.fov = fov_arg.unwrap_or(100.0);
    b.stab_on = !args.iter().any(|a| a == "--no-stab");
    b.trace = std::env::var_os("REFRAMER_TRACE").is_some();
    b.start_tab = num("--tab").unwrap_or(0.0) as i32;
    b.stab_matrix = mat4(None);
    let backend = QObjectBox::new(b);
    backend.pinned().borrow_mut().view_moved();
    let mut engine = QmlEngine::new();
    engine.set_object_property("backend".into(), backend.pinned());
    engine.load_data(include_str!("../qml/main.qml").into());
    engine.exec();
}
