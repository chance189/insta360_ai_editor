//! People, faces and animals as events.
//!
//! One pass over the camera's LRV:
//!  - a decode thread runs NVDEC over the whole file (each frame depends on the ones before it) and
//!    hands one frame per second to the detection thread;
//!  - RF-DETR Small (Roboflow, Apache-2.0; official safetensors converted to ONNX by
//!    tools/export_detector.py) finds people and animals in six views around the horizon;
//!  - every detection becomes a direction on the sphere; overlapping views are de-duplicated;
//!  - for people close enough to have a usable face, a sharp view of the head goes through YuNet
//!    (face + 5 landmarks, MIT) and SFace (identity signature, Apache-2.0), both official OpenCV;
//!    faces matching the photos in people/<name>/ are labelled with that name;
//!  - detections are linked over time on the sphere into tracks; each track is one event.
//! Chosen over D-FINE after a benchmark on Chance's footage: as fast on far subjects, far fewer
//! false alarms (D-FINE boxed the whole stroller as a person and saw cats on an empty bridge).
use crate::highlights::{init_ort, session, tools_dir, EDGE_DEG, LRV_BACK, LRV_FRONT};
use ffmpeg_next as ff;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub const DETECTOR: &str = "Roboflow/rf-detr-small@3bdc465063270f99769da5a1b4c00c68bd2d439d";
const VERSION: u32 = 10;
const SAMPLE_FPS: f64 = 1.0;
const DET_FOV: f64 = 80.0;
const DET_YAWS: [f64; 6] = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0];
const DET_SCORE: f32 = 0.5;
/// Animals plausible on walks and runs (zoo animals only came from low-confidence mistakes).
const ANIMALS: &[&str] = &["dog", "cat", "bird", "horse", "sheep", "cow"];
/// A family dog is often read as a cat or sheep up close.
const DOGLIKE: &[&str] = &["dog", "cat", "sheep"];
/// SFace cosine similarity at which two faces are the same person (OpenCV's recommended value).
const SAME_FACE: f32 = 0.363;
/// A person must look at least this tall (degrees) for the LRV to hold a usable face.
const MIN_FACE_PERSON_DEG: f64 = 9.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub start: f64,
    pub end: f64,
    /// "person" or "animal"
    pub kind: String,
    /// shown in the list: a name for recognised people, "Person", or the animal ("dog", "bird")
    pub label: String,
    /// a regular (an enrolled face), hidden by default
    pub known: bool,
    pub detections: usize,
    /// the strongest moment: time and direction in the camera (lens) frame
    pub best_t: f64,
    pub lon: f64,
    pub lat: f64,
    pub score: f32,
    pub faces_seen: usize,
    /// faces checked in full quality from the .insv (0 when there's no .insv or nobody enrolled)
    #[serde(default)]
    pub faces_full: usize,
}

#[derive(Serialize, Deserialize)]
struct Cache {
    version: u32,
    detector: String,
    people: String,
    events: Vec<Event>,
}

pub fn cache_path(lrv: &Path) -> PathBuf {
    let stem = lrv.file_stem().unwrap_or_default().to_string_lossy();
    lrv.parent().unwrap_or(Path::new(".")).join("analysis").join(format!("{stem}_people.json"))
}

pub fn people_dir() -> Option<PathBuf> {
    tools_dir().and_then(|t| t.parent().map(|p| p.join("people")))
}

pub fn load_cached(lrv: &Path) -> Option<Vec<Event>> {
    let c: Cache = serde_json::from_str(&std::fs::read_to_string(cache_path(lrv)).ok()?).ok()?;
    (c.version == VERSION && c.detector == DETECTOR && c.people == people_fingerprint()).then_some(c.events)
}

/// Changes when photos are added or removed, so results are recomputed with the new faces.
fn people_fingerprint() -> String {
    let mut h = Sha256::new();
    h.update(b"enrol-2"); // how faces are picked from the photos
    h.update(pet_name().as_bytes());
    for (name, files) in people_photos() {
        h.update(name.as_bytes());
        for f in files {
            let m = std::fs::metadata(&f).ok();
            h.update(format!("{}:{:?}", f.display(), m.map(|m| (m.len(), m.modified().ok()))).as_bytes());
        }
    }
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// people/<name>/*.jpg|png|heic, plus faces learned from footage in people/.learned/<name>/.
fn people_photos() -> Vec<(String, Vec<PathBuf>)> {
    let Some(dir) = people_dir() else { return vec![] };
    let list = |d: &Path| -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(d)
            .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).collect())
            .unwrap_or_default();
        files.retain(|p| {
            let e = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            matches!(e.as_str(), "jpg" | "jpeg" | "png" | "heic" | "heif")
        });
        files.sort();
        files
    };
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(&dir) else { return out };
    let mut subs: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.is_dir() && !p.file_name().unwrap().to_string_lossy().starts_with('.')).collect();
    subs.sort();
    for sub in subs {
        let name = sub.file_name().unwrap().to_string_lossy().to_string();
        let mut files = list(&sub);
        if files.is_empty() {
            continue; // learned faces only count for someone with photos of their own
        }
        files.extend(list(&dir.join(".learned").join(&name)));
        out.push((name, files));
    }
    out
}

/// The pet's name, from people/pets.txt (first line). The pet riding along and dogs that look
/// like it get this name.
fn pet_name() -> String {
    people_dir()
        .and_then(|d| std::fs::read_to_string(d.join("pets.txt")).ok())
        .and_then(|t| t.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')).map(String::from))
        .unwrap_or_else(|| "Pet".into())
}

// ------------------------------------------------------------------ frames and views

/// One decoded LRV frame (8-bit 4:2:0), copied out of the decoder.
struct Frame {
    w: usize,
    h: usize,
    y: Vec<u8>,
    ys: usize,
    chroma: Chroma,
}
enum Chroma {
    Nv12 { uv: Vec<u8>, s: usize },
    Planar { u: Vec<u8>, us: usize, v: Vec<u8>, vs: usize },
}

impl Frame {
    fn from_ff(f: &ff::frame::Video) -> Option<Frame> {
        let (w, h) = (f.width() as usize, f.height() as usize);
        let chroma = match f.format() {
            ff::format::Pixel::NV12 => Chroma::Nv12 { uv: f.data(1)[..f.stride(1) * h / 2].to_vec(), s: f.stride(1) },
            ff::format::Pixel::YUV420P | ff::format::Pixel::YUVJ420P => Chroma::Planar {
                u: f.data(1)[..f.stride(1) * h / 2].to_vec(),
                us: f.stride(1),
                v: f.data(2)[..f.stride(2) * h / 2].to_vec(),
                vs: f.stride(2),
            },
            _ => return None,
        };
        Some(Frame { w, h, y: f.data(0)[..f.stride(0) * h].to_vec(), ys: f.stride(0), chroma })
    }

    /// BT.709 video range -> RGB
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let yy = (self.y[y * self.ys + x] as f32 - 16.0) * 1.164;
        let (cb, cr) = match &self.chroma {
            Chroma::Nv12 { uv, s } => (uv[(y / 2) * s + (x / 2) * 2] as f32 - 128.0, uv[(y / 2) * s + (x / 2) * 2 + 1] as f32 - 128.0),
            Chroma::Planar { u, us, v, vs } => (u[(y / 2) * us + x / 2] as f32 - 128.0, v[(y / 2) * vs + x / 2] as f32 - 128.0),
        };
        [
            (yy + 1.793 * cr).clamp(0.0, 255.0) as u8,
            (yy - 0.213 * cb - 0.533 * cr).clamp(0.0, 255.0) as u8,
            (yy + 2.112 * cb).clamp(0.0, 255.0) as u8,
        ]
    }
}

/// Lens-frame direction -> pixel in the side-by-side LRV.
fn lens_pixel(w: usize, h: usize, d: [f64; 3]) -> (usize, usize) {
    let edge = EDGE_DEG.to_radians();
    let (c, lx, lz) = if d[2] >= 0.0 { (LRV_FRONT, d[0], d[2]) } else { (LRV_BACK, -d[0], -d[2]) };
    let t = lz.clamp(-1.0, 1.0).acos() / edge;
    let ph = d[1].atan2(lx);
    let u = ((c[0] + ph.cos() * c[2] * t) * w as f64).clamp(0.0, w as f64 - 1.0);
    let v = ((c[1] - ph.sin() * c[3] * t) * h as f64).clamp(0.0, h as f64 - 1.0);
    (u as usize, v as usize)
}

/// A square perspective view (same camera math as the shader: R = Ry * Rx).
#[derive(Clone, Copy)]
struct View {
    r: [[f64; 3]; 3],
    th: f64,
    size: usize,
    fov: f64,
}

impl View {
    fn new(yaw: f64, pitch: f64, fov: f64, size: usize) -> View {
        View::rolled(yaw, pitch, 0.0, fov, size)
    }
    /// With roll (degrees, positive tips the top of the picture right): R = Ry * Rx * Rz as in camera.py.
    fn rolled(yaw: f64, pitch: f64, roll: f64, fov: f64, size: usize) -> View {
        let (cy, sy) = (yaw.to_radians().cos(), yaw.to_radians().sin());
        let (cp, sp) = (pitch.to_radians().cos(), pitch.to_radians().sin());
        let (cr, sr) = (roll.to_radians().cos(), roll.to_radians().sin());
        let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
        let rx = [[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]];
        let rz = [[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]];
        let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
            let mut m = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            m
        };
        View { r: mul(ry, mul(rx, rz)), th: (fov.to_radians() / 2.0).tan(), size, fov }
    }
    /// pixel (x right, y down, in pixels of this view) -> lens-frame direction
    fn dir(&self, px: f64, py: f64) -> [f64; 3] {
        let nx = (px / self.size as f64) * 2.0 - 1.0;
        let ny = 1.0 - (py / self.size as f64) * 2.0;
        let (dx, dy, dz) = (nx * self.th, ny * self.th, 1.0);
        let n = (dx * dx + dy * dy + dz * dz).sqrt();
        let d = [dx / n, dy / n, dz / n];
        let r = &self.r;
        [
            r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2],
            r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2],
            r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2],
        ]
    }
    fn map(&self, w: usize, h: usize) -> Vec<(u32, u32)> {
        let mut m = Vec::with_capacity(self.size * self.size);
        for j in 0..self.size {
            for i in 0..self.size {
                let (u, v) = lens_pixel(w, h, self.dir(i as f64 + 0.5, j as f64 + 0.5));
                m.push((u as u32, v as u32));
            }
        }
        m
    }
    fn render(&self, f: &Frame, map: Option<&[(u32, u32)]>) -> Vec<u8> {
        let mut out = vec![0u8; self.size * self.size * 3];
        match map {
            Some(m) => {
                for (p, &(u, v)) in m.iter().enumerate() {
                    out[p * 3..p * 3 + 3].copy_from_slice(&f.rgb(u as usize, v as usize));
                }
            }
            None => {
                for j in 0..self.size {
                    for i in 0..self.size {
                        let (u, v) = lens_pixel(f.w, f.h, self.dir(i as f64 + 0.5, j as f64 + 0.5));
                        let p = (j * self.size + i) * 3;
                        out[p..p + 3].copy_from_slice(&f.rgb(u, v));
                    }
                }
            }
        }
        out
    }
}

fn lonlat(d: [f64; 3]) -> (f64, f64) {
    (d[0].atan2(d[2]).to_degrees(), d[1].clamp(-1.0, 1.0).asin().to_degrees())
}

fn ang_dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (a1, b1) = (a.1.to_radians(), b.1.to_radians());
    let c = a1.sin() * b1.sin() + a1.cos() * b1.cos() * (a.0 - b.0).to_radians().cos();
    c.clamp(-1.0, 1.0).acos().to_degrees()
}

// ------------------------------------------------------------------ object detector

#[derive(Deserialize)]
struct Pre {
    width: usize,
    normalize: bool,
    mean: [f32; 3],
    std: [f32; 3],
}

struct Detector {
    sess: Session,
    pre: Pre,
    /// class index -> (kind, label) for the classes we keep
    keep: HashMap<usize, (&'static str, String)>,
}

struct Det {
    kind: &'static str,
    label: String,
    score: f32,
    /// box in view pixels
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl Detector {
    fn load(dir: &Path) -> Result<Detector, String> {
        let pre: Pre = serde_json::from_str(&std::fs::read_to_string(dir.join("preprocess.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let labels: HashMap<String, String> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("labels.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let mut keep = HashMap::new();
        for (k, v) in labels {
            let i: usize = k.parse().map_err(|_| "bad labels.json")?;
            if v == "person" {
                keep.insert(i, ("person", v));
            } else if ANIMALS.contains(&v.as_str()) {
                keep.insert(i, ("animal", v));
            }
        }
        Ok(Detector { sess: session(&dir.join("model.onnx"), true)?, pre, keep })
    }

    fn run(&mut self, rgb: &[u8]) -> Result<Vec<Det>, String> {
        let s = self.pre.width;
        let mut x = vec![0f32; 3 * s * s];
        for p in 0..s * s {
            for c in 0..3 {
                let mut v = rgb[p * 3 + c] as f32 / 255.0;
                if self.pre.normalize {
                    v = (v - self.pre.mean[c]) / self.pre.std[c];
                }
                x[c * s * s + p] = v;
            }
        }
        let t = Tensor::from_array((vec![1i64, 3, s as i64, s as i64], x)).map_err(|e| e.to_string())?;
        let out = self.sess.run(ort::inputs!["pixel_values" => t]).map_err(|e| e.to_string())?;
        let (ls, logits) = out["logits"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, boxes) = out["pred_boxes"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (q, nc) = (ls[1] as usize, ls[2] as usize);
        let mut dets = Vec::new();
        for i in 0..q {
            let row = &logits[i * nc..(i + 1) * nc];
            let (ci, &lg) = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
            let score = 1.0 / (1.0 + (-lg).exp());
            if score < DET_SCORE {
                continue;
            }
            let Some((kind, label)) = self.keep.get(&ci) else { continue };
            let b = &boxes[i * 4..i * 4 + 4];
            let (cx, cy, bw, bh) = (b[0] as f64 * s as f64, b[1] as f64 * s as f64, b[2] as f64 * s as f64, b[3] as f64 * s as f64);
            dets.push(Det { kind, label: label.clone(), score, x0: cx - bw / 2.0, y0: cy - bh / 2.0, x1: cx + bw / 2.0, y1: cy + bh / 2.0 });
        }
        Ok(dets)
    }
}

// ------------------------------------------------------------------ faces

struct Faces {
    yunet: Session,
    sface: Session,
}

struct Face {
    score: f32,
    kps: [(f32, f32); 5],
    area: f32,
}

/// ArcFace/SFace reference positions of the 5 landmarks in a 112x112 aligned face.
const FACE_TEMPLATE: [(f32, f32); 5] = [(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041)];

impl Faces {
    fn load(tools: &Path) -> Result<Faces, String> {
        Ok(Faces {
            yunet: session(&tools.join("models/yunet/face_detection_yunet_2023mar.onnx"), true)?,
            sface: session(&tools.join("models/sface/face_recognition_sface_2021dec.onnx"), true)?,
        })
    }

    /// YuNet on a 640x640 RGB image. Decoding follows OpenCV's FaceDetectorYN.
    fn detect(&mut self, rgb: &[u8]) -> Result<Vec<Face>, String> {
        const S: usize = 640;
        let mut x = vec![0f32; 3 * S * S];
        for p in 0..S * S {
            // YuNet takes BGR, 0-255
            x[p] = rgb[p * 3 + 2] as f32;
            x[S * S + p] = rgb[p * 3 + 1] as f32;
            x[2 * S * S + p] = rgb[p * 3] as f32;
        }
        let t = Tensor::from_array((vec![1i64, 3, S as i64, S as i64], x)).map_err(|e| e.to_string())?;
        let out = self.yunet.run(ort::inputs!["input" => t]).map_err(|e| e.to_string())?;
        let mut faces = Vec::new();
        for stride in [8usize, 16, 32] {
            let cols = S / stride;
            let get = |n: &str| out[format!("{n}_{stride}").as_str()].try_extract_tensor::<f32>().map(|(_, d)| d.to_vec());
            let (cls, obj, bbox, kps) = (get("cls").map_err(|e| e.to_string())?, get("obj").map_err(|e| e.to_string())?,
                                         get("bbox").map_err(|e| e.to_string())?, get("kps").map_err(|e| e.to_string())?);
            for i in 0..cols * cols {
                let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
                if score < 0.6 {
                    continue;
                }
                let (r, c) = ((i / cols) as f32, (i % cols) as f32);
                let s = stride as f32;
                let b = &bbox[i * 4..i * 4 + 4];
                let (w, h) = (b[2].exp() * s, b[3].exp() * s);
                let k = &kps[i * 10..i * 10 + 10];
                let mut pts = [(0f32, 0f32); 5];
                for n in 0..5 {
                    pts[n] = ((k[2 * n] + c) * s, (k[2 * n + 1] + r) * s);
                }
                faces.push(Face { score, kps: pts, area: w * h });
            }
        }
        // keep the best of overlapping candidates (landmark centres closer than a face size)
        faces.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        let mut kept: Vec<Face> = Vec::new();
        for f in faces {
            let c = f.kps[2];
            if kept.iter().all(|k| ((k.kps[2].0 - c.0).powi(2) + (k.kps[2].1 - c.1).powi(2)).sqrt() > 0.5 * k.area.sqrt()) {
                kept.push(f);
            }
        }
        Ok(kept)
    }

    /// Align a face to SFace's 112x112 template (least-squares similarity from the 5 landmarks)
    /// and return its unit-length identity signature.
    fn embed(&mut self, rgb: &[u8], w: usize, h: usize, kps: &[(f32, f32); 5]) -> Result<Vec<f32>, String> {
        let (mut sx, mut sy, mut dx, mut dy) = (0f32, 0f32, 0f32, 0f32);
        for i in 0..5 {
            sx += kps[i].0 / 5.0;
            sy += kps[i].1 / 5.0;
            dx += FACE_TEMPLATE[i].0 / 5.0;
            dy += FACE_TEMPLATE[i].1 / 5.0;
        }
        let (mut num_a, mut num_b, mut den) = (0f32, 0f32, 0f32);
        for i in 0..5 {
            let (px, py) = (kps[i].0 - sx, kps[i].1 - sy);
            let (qx, qy) = (FACE_TEMPLATE[i].0 - dx, FACE_TEMPLATE[i].1 - dy);
            num_a += px * qx + py * qy;
            num_b += px * qy - py * qx;
            den += px * px + py * py;
        }
        let (a, b) = (num_a / den.max(1e-6), num_b / den.max(1e-6)); // src -> dst: [a -b; b a]
        let det = a * a + b * b;
        const S: usize = 112;
        let mut x = vec![0f32; 3 * S * S];
        for j in 0..S {
            for i in 0..S {
                // dst pixel -> src pixel through the inverse similarity
                let (qx, qy) = (i as f32 - dx, j as f32 - dy);
                let px = (a * qx + b * qy) / det + sx;
                let py = (-b * qx + a * qy) / det + sy;
                let (u, v) = (px.round().clamp(0.0, w as f32 - 1.0) as usize, py.round().clamp(0.0, h as f32 - 1.0) as usize);
                for c in 0..3 {
                    x[c * S * S + j * S + i] = rgb[(v * w + u) * 3 + c] as f32; // SFace: RGB, 0-255
                }
            }
        }
        let t = Tensor::from_array((vec![1i64, 3, S as i64, S as i64], x)).map_err(|e| e.to_string())?;
        let out = self.sface.run(ort::inputs!["data" => t]).map_err(|e| e.to_string())?;
        let (_, d) = out["fc1"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let n = d.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        Ok(d.iter().map(|v| v / n).collect())
    }
}

/// Signatures of the enrolled people (people/<name>/*.jpg), cached in people/.faces.json.
fn enrolled(faces: &mut Faces, progress: &dyn Fn(f64, String)) -> Result<Vec<(String, Vec<f32>)>, String> {
    let photos = people_photos();
    let Some(dir) = people_dir() else { return Ok(vec![]) };
    let cache = dir.join(".faces.json");
    let fp = people_fingerprint();
    if let Ok(txt) = std::fs::read_to_string(&cache) {
        if let Ok((f, v)) = serde_json::from_str::<(String, Vec<(String, Vec<f32>)>)>(&txt) {
            if f == fp {
                return Ok(v);
            }
        }
    }
    let mut out = Vec::new();
    let mut summary = Vec::new();
    for (name, files) in photos {
        // every face in every photo; which one is this person is decided below
        let mut per_photo: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for f in &files {
            progress(0.0, format!("Learning {name}'s face from {}...", f.file_name().unwrap().to_string_lossy()));
            let Some(img) = open_photo(f, &dir) else { continue };
            let img = img.to_rgb8();
            // letterbox into 640x640
            let scale = 640.0 / img.width().max(img.height()) as f32;
            let (nw, nh) = ((img.width() as f32 * scale) as u32, (img.height() as f32 * scale) as u32);
            let small = image::imageops::resize(&img, nw.max(1), nh.max(1), image::imageops::FilterType::Triangle);
            let mut canvas = vec![0u8; 640 * 640 * 3];
            for y in 0..nh as usize {
                for x in 0..nw as usize {
                    let p = small.get_pixel(x as u32, y as u32);
                    canvas[(y * 640 + x) * 3..(y * 640 + x) * 3 + 3].copy_from_slice(&p.0);
                }
            }
            let mut sigs = Vec::new();
            for fc in faces.detect(&canvas)? {
                sigs.push(faces.embed(&canvas, 640, 640, &fc.kps)?);
            }
            if !sigs.is_empty() {
                per_photo.push((f.file_name().unwrap().to_string_lossy().to_string(), sigs));
            }
        }
        // Photos can hold other faces too (Zulu in his arms, a friend). Start from the photos with
        // exactly one face, then in each photo take the face most like this person's average face
        // and drop the photo if none of its faces is.
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let mean = |v: &[&Vec<f32>]| {
            let mut m = vec![0f32; v.first().map(|x| x.len()).unwrap_or(0)];
            for e in v {
                for (a, b) in m.iter_mut().zip(e.iter()) {
                    *a += b;
                }
            }
            let n = dot(&m, &m).sqrt().max(1e-6);
            m.iter().map(|x| x / n).collect::<Vec<f32>>()
        };
        let singles: Vec<&Vec<f32>> = per_photo.iter().filter(|p| p.1.len() == 1).map(|p| &p.1[0]).collect();
        let seed: Vec<&Vec<f32>> = if singles.is_empty() { per_photo.iter().map(|p| &p.1[0]).collect() } else { singles };
        let mut centre = mean(&seed);
        let mut chosen: Vec<(String, Vec<f32>)> = Vec::new();
        for _ in 0..2 {
            chosen = per_photo.iter().filter_map(|(file, sigs)| {
                let best = sigs.iter().max_by(|a, b| dot(a, &centre).partial_cmp(&dot(b, &centre)).unwrap())?;
                (dot(best, &centre) >= SAME_FACE).then(|| (file.clone(), best.clone()))
            }).collect();
            if chosen.is_empty() {
                break;
            }
            centre = mean(&chosen.iter().map(|c| &c.1).collect::<Vec<_>>());
        }
        let dropped: Vec<&str> = per_photo.iter().map(|p| p.0.as_str()).filter(|f| !chosen.iter().any(|c| c.0 == *f)).collect();
        let usable = chosen.len();
        out.extend(chosen.into_iter().map(|c| (name.clone(), c.1)));
        let mut line = format!("{name}: {usable} of {} photos usable", files.len());
        if !dropped.is_empty() {
            line += &format!(" (not used: {})", dropped.join(", "));
        }
        summary.push(line);
    }
    progress(0.0, summary.join("; "));
    eprintln!("  enrolled: {}", summary.join("; "));
    let _ = std::fs::write(&cache, serde_json::to_string(&(fp, &out)).unwrap_or_default());
    Ok(out)
}

/// A photo as an image. JPEG and PNG directly; HEIC/HEIF (iPhone photos: a grid of HEVC tiles)
/// through the bundled FFmpeg, which reassembles the tiles and applies the rotation. The decoded
/// copy goes to people/.cache/ and is reused until the photo changes; the original is never touched.
fn open_photo(f: &Path, people: &Path) -> Option<image::DynamicImage> {
    let ext = f.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext != "heic" && ext != "heif" {
        return image::open(f).ok();
    }
    let m = std::fs::metadata(f).ok()?;
    let stamp = format!("{}_{}", m.len(), m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs());
    let parent = f.parent()?.file_name()?.to_string_lossy().to_string();
    let out = people.join(".cache").join(parent).join(format!("{}_{stamp}.png", f.file_stem()?.to_string_lossy()));
    if !out.exists() {
        std::fs::create_dir_all(out.parent()?).ok()?;
        let ffmpeg = tools_dir()?.join("ffmpeg-shared").join("bin").join("ffmpeg.exe");
        let mut cmd = std::process::Command::new(ffmpeg);
        cmd.args(["-v", "error", "-y", "-i"]).arg(f).args(["-frames:v", "1"]).arg(&out);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // no console window
        }
        let ok = cmd.status().map(|s| s.success()).unwrap_or(false);
        if !ok {
            eprintln!("  could not decode {}", f.display());
            return None;
        }
    }
    image::open(&out).ok()
}

// ------------------------------------------------------------------ tracking

struct Track {
    kind: &'static str,
    labels: HashMap<String, usize>,
    pts: Vec<(f64, (f64, f64), f64, f32)>, // t, (lon, lat), size deg, score
    names: HashMap<String, usize>,          // face votes from the LRV; "" = a face nobody enrolled matches
    heads: Vec<Head>,                       // where the head views pointed, for the full-quality check
    full: HashMap<String, usize>,           // face votes from the full-quality .insv
    looks: Vec<Vec<f32>>,                   // appearance signatures (SigLIP) of the bigger sightings
    look: Option<String>,                   // a regular recognised by appearance
    thumb: Option<(f64, Vec<u8>)>,          // diagnostic: the biggest sighting's crop
}

#[derive(Clone, Copy)]
struct Head {
    t: f64,
    lon: f64,
    lat: f64,
    fov: f64,
    size: f64,
    face_in_lrv: bool,
}

impl Track {
    fn last(&self) -> (f64, (f64, f64)) {
        let p = self.pts.last().unwrap();
        (p.0, p.1)
    }
}

struct Obs {
    kind: &'static str,
    label: String,
    t: f64,
    at: (f64, f64),
    size: f64,
    score: f32,
    name: Option<String>, // Some("") unknown face, Some(name) known face, None no face
    head: Option<Head>,
    look: Option<Vec<f32>>,
    crop: Option<Vec<u8>>,
}

fn link(tracks: &mut Vec<Track>, obs: Vec<Obs>) {
    let mut used = vec![false; tracks.len()];
    let mut obs = obs;
    obs.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    for o in obs {
        // nearest live track of the same kind, with a gate that widens with time (the camera turns)
        let mut best: Option<(usize, f64)> = None;
        for (i, tr) in tracks.iter().enumerate() {
            if used[i] || tr.kind != o.kind {
                continue;
            }
            let (lt, la) = tr.last();
            let dt = o.t - lt;
            if dt <= 0.0 || dt > 4.0 {
                continue;
            }
            let d = ang_dist(la, o.at);
            if d < 20.0 + 35.0 * dt && best.map(|b| d < b.1).unwrap_or(true) {
                best = Some((i, d));
            }
        }
        let i = match best {
            Some((i, _)) => i,
            None => {
                tracks.push(Track { kind: o.kind, labels: HashMap::new(), pts: vec![], names: HashMap::new(), heads: vec![], full: HashMap::new(), looks: vec![], look: None, thumb: None });
                used.push(false);
                tracks.len() - 1
            }
        };
        used[i] = true;
        let tr = &mut tracks[i];
        *tr.labels.entry(o.label.clone()).or_default() += 1;
        if let Some(n) = o.name {
            *tr.names.entry(n).or_default() += 1;
        }
        if let Some(h) = o.head {
            tr.heads.push(h);
        }
        if let Some(l) = o.look {
            tr.looks.push(l);
        }
        if let Some(c) = o.crop {
            if tr.thumb.as_ref().map(|t| o.size > t.0).unwrap_or(true) {
                tr.thumb = Some((o.size, c));
            }
        }
        tr.pts.push((o.t, o.at, o.size, o.score));
    }
}

/// Where a pet rides along: the spot on the sphere where dog-like detections pile up over the
/// whole recording (Zulu in the stroller). None if no spot holds a fifth of them.
fn pet_spot(tracks: &[Track]) -> Option<(f64, f64)> {
    let pts: Vec<(f64, f64)> = tracks
        .iter()
        .filter(|t| t.kind == "animal" && t.labels.keys().any(|l| DOGLIKE.contains(&l.as_str())))
        .flat_map(|t| t.pts.iter().map(|p| p.1))
        .collect();
    if pts.len() < 20 {
        return None;
    }
    let mut cells: HashMap<(i32, i32), usize> = HashMap::new();
    for p in &pts {
        *cells.entry(((p.0 / 15.0).round() as i32 % 24, (p.1 / 10.0).round() as i32)).or_default() += 1;
    }
    let (&(cx, cy), &n) = cells.iter().max_by_key(|(_, c)| **c)?;
    (n * 5 >= pts.len()).then_some((cx as f64 * 15.0, cy as f64 * 10.0))
}

/// A regular when a third of the faces seen are confident matches to an enrolled person. Checked on
/// footage: the rest of a regular's faces are the same person at hard angles (from below, profile,
/// sunglasses) scoring just under the threshold, while a stranger rarely makes even one confident
/// match. Full-quality checks from the .insv decide when there are any, the LRV otherwise.
fn face_name(t: &Track) -> Option<String> {
    let faces_seen: usize = t.names.values().sum();
    let faces_full: usize = t.full.values().sum();
    let votes = if faces_full > 0 { &t.full } else { &t.names };
    let total = if faces_full > 0 { faces_full } else { faces_seen };
    votes.iter().filter(|(n, _)| !n.is_empty()).max_by_key(|(_, c)| **c)
        .filter(|(_, c)| **c * 3 >= total && **c >= 1).map(|(n, _)| n.clone())
}

/// The pet riding along: most of the track sits at the pet's spot.
fn riding(t: &Track, spot: Option<(f64, f64)>) -> bool {
    t.kind == "animal"
        && spot.map(|ps| t.pts.iter().filter(|p| ang_dist(p.1, ps) < 25.0).count() * 10 >= t.pts.len() * 6).unwrap_or(false)
}

/// Whoever pushes the stroller: a person seen mostly right behind the pet riding along. Always a
/// regular, but the pet hides them, so their look can't say which one.
fn pushing(t: &Track, spot: Option<(f64, f64)>) -> bool {
    t.kind == "person"
        && spot.map(|ps| t.pts.iter().filter(|p| ang_dist(p.1, ps) < 40.0).count() * 2 >= t.pts.len()).unwrap_or(false)
}

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    v.iter().map(|x| x / n).collect()
}

fn mean_look(t: &Track) -> Option<Vec<f32>> {
    let first = t.looks.first()?;
    let mut m = vec![0f32; first.len()];
    for l in &t.looks {
        m.iter_mut().zip(l).for_each(|(a, b)| *a += b);
    }
    Some(unit(&m))
}

/// Regulars recognised by how they look on the day (clothes, build, colouring), learned from the
/// tracks their faces confirmed. The pet: dogs that look like the one riding along. A track can't
/// be someone who is somewhere else at the same moment.
fn identify_by_look(tracks: &mut [Track], pet: &str, debug: Option<&Path>) {
    let spot = pet_spot(tracks);
    let means: Vec<Option<Vec<f32>>> = tracks.iter().map(mean_look).collect();
    // references: tracks whose face (or riding spot) says who they are; not the stroller pusher,
    // whose crops are mostly the pet and the stroller
    let mut name: Vec<Option<String>> = tracks.iter().map(|t| {
        if t.kind == "person" && !pushing(t, spot) { face_name(t) } else if riding(t, spot) { Some(pet.to_string()) } else { None }
    }).collect();
    let fixed: Vec<bool> = name.iter().map(|n| n.is_some()).collect();
    let candidate = |t: &Track| {
        (t.kind == "person" && !pushing(t, spot)) || (t.kind == "animal" && t.labels.keys().any(|l| DOGLIKE.contains(&l.as_str())))
    };
    let busy = |a: &Track, b: &Track| -> bool {
        a.pts.iter().any(|p| b.pts.iter().any(|q| (p.0 - q.0).abs() < 0.6 && ang_dist(p.1, q.1) > 30.0))
    };
    let mut scores: Vec<(f32, f32)> = vec![(0.0, 0.0); tracks.len()];
    // Grow the references: confident matches become references too, so Zulu walking is compared
    // with Zulu walking and not just with Zulu in the stroller.
    for _round in 0..4 {
        let mut changed = false;
        for i in 0..tracks.len() {
            if fixed[i] || !candidate(&tracks[i]) {
                continue;
            }
            let Some(m) = &means[i] else { continue };
            let mut per: Vec<(String, f32)> = Vec::new();
            for j in 0..tracks.len() {
                let (Some(n), Some(pm)) = (&name[j], &means[j]) else { continue };
                // people: only tracks their face confirmed (growing drifted onto strangers);
                // the pet: grown from confident matches too, so Zulu walking meets Zulu walking
                if j == i || tracks[j].kind != tracks[i].kind || tracks[i].kind == "person" && !fixed[j] {
                    continue;
                }
                // nobody is in two places at once (a dog seen while the pet rides in the stroller)
                if busy(&tracks[i], &tracks[j]) {
                    if tracks[i].kind == "animal" {
                        per.retain(|p| &p.0 != n);
                        per.push((n.clone(), -1.0));
                    }
                    continue;
                }
                let s = m.iter().zip(pm).map(|(a, b)| a * b).sum::<f32>();
                match per.iter_mut().find(|p| &p.0 == n) {
                    Some(p) if p.1 >= 0.0 || tracks[i].kind == "person" => p.1 = p.1.max(s),
                    Some(_) => {}
                    None => per.push((n.clone(), s)),
                }
            }
            per.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let (best, s) = per.first().cloned().unwrap_or_default();
            let second = per.get(1).map(|p| p.1).unwrap_or(0.0);
            let same = if tracks[i].kind == "person" { LOOK_SAME_PERSON } else { LOOK_SAME_PET };
            let n = if s >= same && s - second >= LOOK_MARGIN {
            Some(best)
        } else if s >= same && tracks[i].kind == "person" && per.len() > 1 {
            // looks like a regular, but which one isn't clear
            Some(format!("{} or {}", per[0].0, per[1].0))
        } else {
            None
        };
            scores[i] = (s, s - second);
            if n != name[i] {
                name[i] = n;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..tracks.len() {
        if fixed[i] || !candidate(&tracks[i]) || means[i].is_none() {
            continue;
        }
        if let Some(dir) = debug {
            let t = &tracks[i];
            if let Some((_, rgb)) = &t.thumb {
                let tag = name[i].clone().unwrap_or_else(|| "unknown".into());
                let (s, margin) = scores[i];
                let _ = image::RgbImage::from_raw(LOOK_S as u32, LOOK_S as u32, rgb.clone()).map(|im| {
                    im.save(dir.join(format!("{}_t{:06.1}_track{i:03}_{tag}_s{s:.3}_m{margin:.3}_n{}.jpg", t.kind, t.pts[0].0, t.looks.len())))
                });
            }
        }
        tracks[i].look = name[i].clone();
    }
}

fn to_events(tracks: Vec<Track>, pet: &str) -> Vec<Event> {
    let spot = pet_spot(&tracks);
    let mut ev: Vec<Event> = tracks
        .into_iter()
        .filter(|t| t.pts.len() >= 2)
        .map(|t| {
            let best = t.pts.iter().max_by(|a, b| a.3.partial_cmp(&b.3).unwrap()).unwrap();
            let faces_seen: usize = t.names.values().sum();
            let faces_full: usize = t.full.values().sum();
            let riding = riding(&t, spot);
            let pusher = pushing(&t, spot);
            let known = if t.kind == "person" {
                face_name(&t).or(t.look.clone()).or(pusher.then(|| "Pushing the stroller".to_string()))
            } else if riding { Some(pet.to_string()) } else { t.look.clone() };
            let label = match (t.kind, &known) {
                ("person", Some(n)) => n.clone(),
                ("person", None) => "Person".to_string(),
                _ if riding => format!("{pet} (riding along)"),
                (_, Some(n)) => n.clone(),
                _ => {
                    let l = t.labels.iter().max_by_key(|(_, c)| **c).map(|(l, _)| l.clone()).unwrap_or_default();
                    let mut c = l.chars();
                    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or(l)
                }
            };
            let known = known.is_some();
            Event {
                start: (t.pts[0].0 - 0.5).max(0.0),
                end: t.pts.last().unwrap().0 + 0.5,
                kind: t.kind.to_string(),
                label,
                known,
                detections: t.pts.len(),
                best_t: best.0,
                lon: best.1 .0,
                lat: best.1 .1,
                score: best.3,
                faces_seen,
                faces_full,
            }
        })
        .collect();
    ev.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    ev
}

// ------------------------------------------------------------------ the pass

pub fn scan(lrv: &Path, progress: &dyn Fn(f64, String), cancel: &AtomicBool) -> Result<Vec<Event>, String> {
    let tools = tools_dir().ok_or("can't find the tools folder (models and ONNX Runtime)")?;
    init_ort(&tools)?;
    progress(0.0, "Loading the people and animal detector...".into());
    let mut det = Detector::load(&tools.join("models/rf-detr-small"))?;
    let mut faces = Faces::load(&tools)?;
    let known = enrolled(&mut faces, progress)?;
    let sig_dir = tools.join("models").join("siglip2-base-patch16-224");
    crate::highlights::verify_models(&sig_dir)?;
    let mut looks = session(&sig_dir.join("vision_model.onnx"), true)?;
    let debug_looks = std::env::var_os("REFRAMER_DEBUG_LOOKS").map(PathBuf::from);
    let det_size = det.pre.width;

    // decode thread: every frame through NVDEC (or software), one per second handed over
    let (tx, rx) = std::sync::mpsc::sync_channel::<(f64, Frame)>(3);
    let path = lrv.to_path_buf();
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let decoder = std::thread::spawn(move || -> Result<f64, String> {
        let mut input = ff::format::input(&path).map_err(|e| e.to_string())?;
        let vs = input.streams().best(ff::media::Type::Video).ok_or("no video")?;
        let (vi, tb) = (vs.index(), f64::from(vs.time_base()));
        let duration = input.duration() as f64 / f64::from(ff::ffi::AV_TIME_BASE);
        let ctx = ff::codec::context::Context::from_parameters(vs.parameters()).map_err(|e| e.to_string())?;
        let mut dec = match ff::decoder::find_by_name("hevc_cuvid") {
            Some(c) => ctx.decoder().open_as(c).and_then(|o| o.video()).map_err(|e| e.to_string())?,
            None => ff::codec::context::Context::from_parameters(vs.parameters())
                .and_then(|c| c.decoder().video())
                .map_err(|e| e.to_string())?,
        };
        let mut next = 0.0;
        let limit = std::env::var("REFRAMER_SCAN_LIMIT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(f64::MAX);
        let mut f = ff::frame::Video::empty();
        let mut pkt = ff::Packet::empty();
        let mut eof = false;
        while !eof && !stop2.load(Ordering::Relaxed) {
            match pkt.read(&mut input) {
                Ok(()) if pkt.stream() == vi => {
                    let _ = dec.send_packet(&pkt);
                }
                Ok(()) => continue,
                Err(ff::Error::Eof) => {
                    let _ = dec.send_eof();
                    eof = true;
                }
                Err(_) => continue,
            }
            while dec.receive_frame(&mut f).is_ok() {
                let t = f.timestamp().or(f.pts()).unwrap_or(0) as f64 * tb;
                if t > limit {
                    return Ok(duration); // diagnostic time limit (REFRAMER_SCAN_LIMIT)
                }
                if t + 1e-6 < next {
                    continue;
                }
                next = t + 1.0 / SAMPLE_FPS;
                if let Some(fr) = Frame::from_ff(&f) {
                    if tx.send((t, fr)).is_err() {
                        return Ok(duration);
                    }
                }
            }
        }
        Ok(duration)
    });

    let mut maps: Option<(usize, Vec<(View, Vec<(u32, u32)>)>)> = None;
    let mut tracks: Vec<Track> = Vec::new();
    let t0 = std::time::Instant::now();
    let mut last_progress = std::time::Instant::now();
    let total = {
        let i = ff::format::input(&lrv).map_err(|e| e.to_string())?;
        i.duration() as f64 / f64::from(ff::ffi::AV_TIME_BASE)
    };
    let mut faces_tried = 0usize;
    for (t, frame) in rx.iter() {
        if cancel.load(Ordering::Relaxed) {
            stop.store(true, Ordering::Relaxed);
            drop(rx);
            let _ = decoder.join();
            return Err("cancelled".into());
        }
        if maps.as_ref().map(|m| m.0 != frame.w).unwrap_or(true) {
            let v = DET_YAWS.iter().map(|&y| {
                let view = View::new(y, 0.0, DET_FOV, det_size);
                let m = view.map(frame.w, frame.h);
                (view, m)
            }).collect();
            maps = Some((frame.w, v));
        }
        let mut obs: Vec<Obs> = Vec::new();
        for (view, map) in &maps.as_ref().unwrap().1 {
            let rgb = view.render(&frame, Some(map));
            for d in det.run(&rgb)? {
                let centre = view.dir((d.x0 + d.x1) / 2.0, (d.y0 + d.y1) / 2.0);
                let size = (d.y1 - d.y0) / view.size as f64 * view.fov;
                let at = lonlat(centre);
                // the same subject seen by two overlapping views: keep the stronger detection
                let fresh = Obs { kind: d.kind, label: d.label.clone(), t, at, size, score: d.score, name: None, head: None, look: None, crop: None };
                let oi = match obs.iter().position(|o| o.kind == d.kind && ang_dist(o.at, at) < 0.5 * o.size.max(size)) {
                    Some(i) if d.score <= obs[i].score => continue,
                    Some(i) => {
                        obs[i] = fresh;
                        i
                    }
                    None => {
                        obs.push(fresh);
                        obs.len() - 1
                    }
                };
                // faces: a sharp view of the head of people big enough to have a usable face
                let ob = &mut obs[oi];
                if d.kind == "person" && size >= MIN_FACE_PERSON_DEG && ob.name.is_none() {
                    // The camera rides low on the stroller, so people standing next to it tower over it:
                    // their box is cut off at the top of the view and the head is above it. Then look
                    // upward with a wide view; otherwise centre on the top of the box.
                    let cut_off = d.y0 < 0.03 * view.size as f64;
                    let (hl, top) = lonlat(view.dir((d.x0 + d.x1) / 2.0, d.y0.max(0.0)));
                    let (ha, hfov) = if cut_off {
                        ((top + 22.0).min(72.0), 60.0)
                    } else {
                        (top - 0.06 * size, (size * 0.6).clamp(20.0, 45.0))
                    };
                    let hv = View::new(hl, ha, hfov, 640);
                    let face_rgb = hv.render(&frame, None);
                    faces_tried += 1;
                    ob.head = Some(Head { t, lon: hl, lat: ha, fov: hfov, size, face_in_lrv: false });
                    if let Some(dir) = std::env::var_os("REFRAMER_DEBUG_FACES") {
                        // diagnostic: save the head views the face detector sees
                        let n = faces.detect(&face_rgb)?.len();
                        let _ = image::RgbImage::from_raw(640, 640, face_rgb.clone()).map(|im| {
                            im.save(Path::new(&dir).join(format!("t{:05.0}_{:+04.0}_{:+03.0}_s{:02.0}_faces{n}.jpg", t, hl, ha, size)))
                        });
                    }
                    if let Some(fc) = faces.detect(&face_rgb)?.into_iter().max_by(|a, b| a.area.partial_cmp(&b.area).unwrap()) {
                        let sig = faces.embed(&face_rgb, 640, 640, &fc.kps)?;
                        let best = known.iter().map(|(n, k)| (n, k.iter().zip(&sig).map(|(a, b)| a * b).sum::<f32>()))
                            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                        if std::env::var_os("REFRAMER_DEBUG_FACE_SCORES").is_some() {
                            let mut per: Vec<(String, f32)> = Vec::new();
                            for (n, k) in &known {
                                let sc = k.iter().zip(&sig).map(|(a, b)| a * b).sum::<f32>();
                                match per.iter_mut().find(|p| &p.0 == n) {
                                    Some(p) => p.1 = p.1.max(sc),
                                    None => per.push((n.clone(), sc)),
                                }
                            }
                            let eye = ((fc.kps[0].0 - fc.kps[1].0).powi(2) + (fc.kps[0].1 - fc.kps[1].1).powi(2)).sqrt();
                            let src_eye = eye * (hv.fov / 640.0) as f32 * 5.0; // ~ LRV pixels (about 5 px per degree)
                            eprintln!("facescore t={t:7.1} at ({hl:+4.0},{ha:+3.0}) eyes={eye:4.0}px (~{src_eye:3.0} LRV px) det={:.2} {}",
                                      fc.score, per.iter().map(|(n, s)| format!("{n}={s:+.3}")).collect::<Vec<_>>().join(" "));
                        }
                        if let Some(h) = ob.head.as_mut() {
                            h.face_in_lrv = true;
                        }
                        ob.name = Some(match best {
                            Some((n, s)) if s >= SAME_FACE => n.clone(),
                            _ => String::new(),
                        });
                        let _ = fc.score;
                    }
                }
            }
        }
        // appearance: a crop of every sighting big enough to show clothes and build
        let mut obs = obs;
        let idx: Vec<usize> = (0..obs.len()).filter(|&i| obs[i].size >= if obs[i].kind == "animal" { LOOK_MIN_DEG_ANIMAL } else { LOOK_MIN_DEG }).collect();
        if !idx.is_empty() {
            let mut batch = Vec::with_capacity(idx.len() * 3 * LOOK_S * LOOK_S);
            let mut crops = Vec::new();
            for &i in &idx {
                let o = &obs[i];
                let v = View::new(o.at.0, o.at.1, (o.size * 1.15).min(120.0), LOOK_S);
                let rgb = v.render(&frame, None);
                for c in 0..3 {
                    batch.extend(rgb.chunks(3).map(|p| p[c] as f32 / 127.5 - 1.0));
                }
                crops.push(rgb);
            }
            let n = idx.len();
            let tns = Tensor::from_array((vec![n as i64, 3, LOOK_S as i64, LOOK_S as i64], batch)).map_err(|e| e.to_string())?;
            let out = looks.run(ort::inputs!["pixel_values" => tns]).map_err(|e| e.to_string())?;
            let (_, data) = out["pooler_output"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let d = data.len() / n;
            for (k, (&i, crop)) in idx.iter().zip(crops).enumerate() {
                obs[i].look = Some(unit(&data[k * d..(k + 1) * d]));
                if debug_looks.is_some() {
                    obs[i].crop = Some(crop);
                }
            }
        }
        link(&mut tracks, obs);
        if last_progress.elapsed().as_millis() > 400 {
            let rate = t / t0.elapsed().as_secs_f64().max(0.1);
            progress(0.05 + 0.9 * (t / total.max(1.0)), format!("Looking for people and animals: {:.0} of {:.0} min ({:.0}x real time)", t / 60.0, total / 60.0, rate));
            last_progress = std::time::Instant::now();
        }
    }
    decoder.join().map_err(|_| "decoder thread failed")??;
    let mut full_checked = 0;
    if !known.is_empty() {
        if let Some(insv) = insv_for(lrv) {
            full_checked = full_quality_faces(&insv, &mut tracks, &mut faces, &known, progress, cancel)?;
        }
    }
    let pet = pet_name();
    identify_by_look(&mut tracks, &pet, debug_looks.as_deref());
    let events = to_events(tracks, &pet);
    let cache = Cache { version: VERSION, detector: DETECTOR.into(), people: people_fingerprint(), events: events.clone() };
    let p = cache_path(lrv);
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    let _ = std::fs::write(&p, serde_json::to_string_pretty(&cache).unwrap_or_default());
    let people = events.iter().filter(|e| e.kind == "person" && !e.known).count();
    let animals = events.iter().filter(|e| e.kind == "animal").count();
    progress(1.0, format!("{people} people and {animals} animal events in {:.0} s ({} faces checked in the LRV, {} in full quality, {} enrolled photos)",
                          t0.elapsed().as_secs_f64(), faces_tried, full_checked, known.len()));
    Ok(events)
}

// ------------------------------------------------------------------ full-quality faces (.insv)

/// Lens circles of each 3840x3840 .insv lens stream (same lenses as the LRV halves).
const INSV_FRONT: [f64; 4] = [0.4998, 0.4992, 0.5287, 0.5287];
const INSV_BACK: [f64; 4] = [0.4991, 0.4995, 0.5291, 0.5291];
const FULL_CHECKS_PER_TRACK: usize = 5;
const CLEAR_MARGIN: f32 = 0.05;
/// Faces from footage good enough to learn from: a clear match to the photos.
const LEARN_SCORE: f32 = 0.45;
const LEARN_MARGIN: f32 = 0.10;
const LEARN_PER_RECORDING: usize = 8;
/// Appearance: sightings at least this tall (degrees) get a signature; SigLIP's input size.
const LOOK_MIN_DEG: f64 = 8.0;
const LOOK_MIN_DEG_ANIMAL: f64 = 4.0;
const LOOK_S: usize = 224;
/// Similarity of a track's average look to a regular's (calibrated on the demo footage).
const LOOK_SAME_PERSON: f32 = 0.94;
const LOOK_SAME_PET: f32 = 0.88;
const LOOK_MARGIN: f32 = 0.02;

/// LRV_20261126_154928_01_020.lrv -> VID_20261126_154928_00_020.insv next to it.
fn insv_for(lrv: &Path) -> Option<PathBuf> {
    let name = lrv.file_name()?.to_string_lossy().to_string();
    let parts: Vec<&str> = name.trim_end_matches(".lrv").split('_').collect();
    if parts.len() < 5 {
        return None;
    }
    let (date, time, clip) = (parts[1], parts[2], parts[4]);
    std::fs::read_dir(lrv.parent()?).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| {
        let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        n.starts_with("VID_") && n.contains(&format!("{date}_{time}_")) && n.ends_with(&format!("_{clip}.insv"))
    })
}

/// One full-resolution lens frame (P010 or NV12), copied out of the decoder.
struct LensFrame {
    w: usize,
    h: usize,
    y: Vec<u8>,
    ys: usize,
    uv: Vec<u8>,
    uvs: usize,
    ten_bit: bool,
    back: bool,
}

impl LensFrame {
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let (yy, cb, cr) = if self.ten_bit {
            let r = |b: &[u8], i: usize| (u16::from_le_bytes([b[i], b[i + 1]]) >> 8) as f32; // top 8 of 10 bits
            let (ui, ci) = ((y / 2) * self.uvs + (x / 2) * 4, y * self.ys + x * 2);
            (r(&self.y, ci), r(&self.uv, ui), r(&self.uv, ui + 2))
        } else {
            let ui = (y / 2) * self.uvs + (x / 2) * 2;
            (self.y[y * self.ys + x] as f32, self.uv[ui] as f32, self.uv[ui + 1] as f32)
        };
        let (yy, cb, cr) = ((yy - 16.0) * 1.164, cb - 128.0, cr - 128.0);
        [
            (yy + 1.793 * cr).clamp(0.0, 255.0) as u8,
            (yy - 0.213 * cb - 0.533 * cr).clamp(0.0, 255.0) as u8,
            (yy + 2.112 * cb).clamp(0.0, 255.0) as u8,
        ]
    }

    /// A view rendered from this one lens; directions the lens doesn't see come out black.
    fn render(&self, v: &View) -> Vec<u8> {
        let edge = EDGE_DEG.to_radians();
        let c = if self.back { INSV_BACK } else { INSV_FRONT };
        let mut out = vec![0u8; v.size * v.size * 3];
        for j in 0..v.size {
            for i in 0..v.size {
                let d = v.dir(i as f64 + 0.5, j as f64 + 0.5);
                let (lx, ly, lz) = if self.back { (-d[0], d[1], -d[2]) } else { (d[0], d[1], d[2]) };
                let t = lz.clamp(-1.0, 1.0).acos() / edge;
                if t > 1.0 {
                    continue;
                }
                let ph = ly.atan2(lx);
                let u = (c[0] + ph.cos() * c[2] * t) * self.w as f64;
                let vv = (c[1] - ph.sin() * c[3] * t) * self.h as f64;
                if u < 0.0 || vv < 0.0 || u >= self.w as f64 || vv >= self.h as f64 {
                    continue;
                }
                let p = (j * v.size + i) * 3;
                out[p..p + 3].copy_from_slice(&self.rgb(u as usize, vv as usize));
            }
        }
        out
    }
}

/// For each person track, look again at its best head views in the full-quality .insv (about 4x the
/// LRV's detail in each direction). Only sightings within half a second of a keyframe are used, so
/// each check decodes one frame of one lens right after a seek.
fn full_quality_faces(insv: &Path, tracks: &mut [Track], faces: &mut Faces, known: &[(String, Vec<f32>)],
                      progress: &dyn Fn(f64, String), cancel: &AtomicBool) -> Result<usize, String> {
    let mut input = ff::format::input(&insv).map_err(|e| format!("{}: {e}", insv.display()))?;
    let lens_streams: Vec<(usize, f64)> = input.streams().filter(|s| s.parameters().medium() == ff::media::Type::Video)
        .take(2).map(|s| (s.index(), f64::from(s.time_base()))).collect();
    if lens_streams.len() < 2 {
        return Ok(0);
    }
    // keyframe spacing: from the first few keyframes of the front lens
    let mut keys = Vec::new();
    let mut pkt = ff::Packet::empty();
    while keys.len() < 3 {
        match pkt.read(&mut input) {
            Ok(()) if pkt.stream() == lens_streams[0].0 && pkt.is_key() => keys.push(pkt.pts().unwrap_or(0) as f64 * lens_streams[0].1),
            Ok(()) => {}
            Err(_) => break,
        }
    }
    if keys.len() < 3 {
        return Ok(0);
    }
    let gop = keys[2] - keys[1];
    let mut decs = Vec::new();
    for &(si, _) in &lens_streams {
        let st = input.stream(si).unwrap();
        let mut ctx = ff::codec::context::Context::from_parameters(st.parameters()).map_err(|e| e.to_string())?;
        unsafe { (*ctx.as_mut_ptr()).pkt_timebase = st.time_base().into() };
        let codec = ff::decoder::find_by_name("hevc_cuvid").ok_or("no NVIDIA decoder")?;
        decs.push(ctx.decoder().open_as(codec).and_then(|o| o.video()).map_err(|e| e.to_string())?);
    }
    // which sightings to check: per track, those near a keyframe, LRV-face first, then the biggest
    let mut jobs: Vec<(f64, usize, Head)> = Vec::new();
    for (ti, tr) in tracks.iter().enumerate().filter(|(_, t)| t.kind == "person" && t.pts.len() >= 2) {
        let mut cands: Vec<(f64, Head)> = tr.heads.iter().filter_map(|h| {
            let k = (h.t / gop).round() * gop;
            ((h.t - k).abs() <= 0.45).then_some((k, *h))
        }).collect();
        cands.sort_by(|a, b| (b.1.face_in_lrv, b.1.size).partial_cmp(&(a.1.face_in_lrv, a.1.size)).unwrap());
        cands.dedup_by(|a, b| a.0 == b.0);
        jobs.extend(cands.into_iter().take(FULL_CHECKS_PER_TRACK).map(|(k, h)| (k, ti, h)));
    }
    jobs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let debug = std::env::var_os("REFRAMER_DEBUG_FULLFACES").map(PathBuf::from);
    let t0 = std::time::Instant::now();
    let mut results: Vec<(usize, f64, Vec<f32>, Vec<u8>)> = Vec::new(); // track, time, face signature, crop
    let mut f = ff::frame::Video::empty();
    for (n, (k, ti, h)) in jobs.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        if n % 5 == 0 {
            progress(0.96, format!("Checking faces in full quality: {} of {}", n + 1, jobs.len()));
        }
        // the lens that sees the head
        let hd = View::new(h.lon, h.lat, 1.0, 1).dir(0.5, 0.5);
        let li = if hd[2] >= 0.0 { 0 } else { 1 };
        let (si, tb) = lens_streams[li];
        let ts = (k * f64::from(ff::ffi::AV_TIME_BASE)) as i64;
        input.seek(ts, ..ts + 1000).map_err(|e| e.to_string())?;
        decs[li].flush();
        let mut frame: Option<LensFrame> = None;
        let mut sent = 0;
        'dec: while sent < 48 {
            match pkt.read(&mut input) {
                Ok(()) if pkt.stream() == si => {
                    let _ = decs[li].send_packet(&pkt);
                    sent += 1;
                }
                Ok(()) => continue,
                Err(_) => {
                    let _ = decs[li].send_eof();
                    sent = 48;
                }
            }
            while decs[li].receive_frame(&mut f).is_ok() {
                let ft = f.timestamp().or(f.pts()).unwrap_or(0) as f64 * tb;
                if (ft - k).abs() < 0.05 {
                    let ten_bit = matches!(f.format(), ff::format::Pixel::P010LE | ff::format::Pixel::P016LE);
                    let (w, hh) = (f.width() as usize, f.height() as usize);
                    frame = Some(LensFrame {
                        w, h: hh, y: f.data(0)[..f.stride(0) * hh].to_vec(), ys: f.stride(0),
                        uv: f.data(1)[..f.stride(1) * hh / 2].to_vec(), uvs: f.stride(1), ten_bit, back: li == 1,
                    });
                    break 'dec;
                }
                if ft > k + 0.2 {
                    break 'dec;
                }
            }
        }
        let Some(lf) = frame else { continue };
        // coarse: find the face in the head view; fine: a tight view of just that face
        let coarse = View::new(h.lon, h.lat, h.fov, 640);
        let rgb = lf.render(&coarse);
        let Some(fc) = faces.detect(&rgb)?.into_iter().max_by(|a, b| a.area.partial_cmp(&b.area).unwrap()) else { continue };
        let cx = fc.kps.iter().map(|p| p.0 as f64).sum::<f64>() / 5.0;
        let cy = fc.kps.iter().map(|p| p.1 as f64).sum::<f64>() / 5.0;
        let (fl, fa) = lonlat(coarse.dir(cx, cy));
        let face_deg = (fc.area as f64).sqrt() / 640.0 * h.fov;
        let fine_fov = (face_deg * 2.4).clamp(3.0, h.fov);
        // People leaning over the low camera look down into it, so their faces can come out tilted or
        // upside down. SFace wants upright faces: roll the view so the mouth is straight below the eyes.
        let tilt = |f: &Face| {
            let (ex, ey) = ((f.kps[0].0 + f.kps[1].0) / 2.0, (f.kps[0].1 + f.kps[1].1) / 2.0);
            let (mx, my) = ((f.kps[3].0 + f.kps[4].0) / 2.0, (f.kps[3].1 + f.kps[4].1) / 2.0);
            ((mx - ex) as f64).atan2((my - ey) as f64).to_degrees() // 0 when upright
        };
        let a = tilt(&fc);
        let mut best_view: Option<(Vec<u8>, Face)> = None;
        for roll in [a, -a] {
            let v = View::rolled(fl, fa, roll, fine_fov, 640);
            let img = lf.render(&v);
            if let Some(f2) = faces.detect(&img)?.into_iter().max_by(|x, y| x.area.partial_cmp(&y.area).unwrap()) {
                let upright = tilt(&f2).abs() < 25.0;
                if upright || best_view.is_none() {
                    best_view = Some((img, f2));
                }
                if upright {
                    break;
                }
            }
            if a.abs() < 2.0 {
                break;
            }
        }
        let Some((rgb2, fc2)) = best_view else { continue };
        let sig = faces.embed(&rgb2, 640, 640, &fc2.kps)?;
        results.push((*ti, *k, sig, rgb2));
    }
    // Score every face against the photos; the clearest matches become learned faces (saved to
    // people/.learned/<name>/, used from now on), then everything is scored again with them.
    // Footage faces are the hard angles the photos lack: from below, sunglasses, the day's light.
    let rank = |gallery: &[(String, Vec<f32>)], sig: &[f32]| -> (String, f32, f32, Vec<(String, f32)>) {
        let mut per: Vec<(String, f32)> = Vec::new();
        for (name, kv) in gallery {
            let sc = kv.iter().zip(sig).map(|(a, b)| a * b).sum::<f32>();
            match per.iter_mut().find(|p| &p.0 == name) {
                Some(p) => p.1 = p.1.max(sc),
                None => per.push((name.clone(), sc)),
            }
        }
        let mut ranked = per.clone();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let runner_up = ranked.get(1).map(|r| r.1).unwrap_or(-1.0);
        let (n, s) = ranked.first().cloned().unwrap_or_default();
        (n, s, s - runner_up, per)
    };
    let mut gallery: Vec<(String, Vec<f32>)> = known.to_vec();
    let mut picks: HashMap<String, Vec<(f32, usize)>> = HashMap::new();
    for (i, r) in results.iter().enumerate() {
        let (n, s, margin, _) = rank(known, &r.2);
        if s >= LEARN_SCORE && margin >= LEARN_MARGIN {
            picks.entry(n).or_default().push((s, i));
        }
    }
    let stem = insv.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut learned_n = 0;
    for (name, mut list) in picks {
        list.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut kept: Vec<usize> = Vec::new();
        for (_, i) in list {
            if kept.len() < LEARN_PER_RECORDING && kept.iter().all(|&j| (results[j].1 - results[i].1).abs() >= 30.0) {
                kept.push(i);
            }
        }
        let dir = people_dir().map(|d| d.join(".learned").join(&name));
        for i in kept {
            gallery.push((name.clone(), results[i].2.clone()));
            learned_n += 1;
            if let Some(d) = &dir {
                let _ = std::fs::create_dir_all(d);
                let f = d.join(format!("{stem}_t{:06.1}.jpg", results[i].1));
                if !f.exists() {
                    let _ = image::RgbImage::from_raw(640, 640, results[i].3.clone()).map(|im| im.save(&f));
                }
            }
        }
    }
    for (ti, k, sig, rgb2) in &results {
        let (n, s, margin, per) = rank(&gallery, sig);
        // Confident only when the best match clears the threshold AND beats the next person by a
        // margin: checked on footage, close calls (0.37 vs 0.33) were the wrong person.
        let name = if s >= SAME_FACE && margin >= CLEAR_MARGIN { n } else { String::new() };
        *tracks[*ti].full.entry(name.clone()).or_default() += 1;
        if let Some(dir) = &debug {
            let scores = per.iter().map(|(nm, s)| format!("{nm}{:+.2}", s)).collect::<Vec<_>>().join("_");
            let label = if name.is_empty() { "unknown" } else { name.as_str() };
            let _ = image::RgbImage::from_raw(640, 640, rgb2.clone()).map(|im| {
                im.save(dir.join(format!("t{:06.1}_track{ti:03}_{label}_{scores}.jpg", k)))
            });
        }
    }
    let found = results.len();
    eprintln!("  learned {learned_n} faces from this recording (people/.learned)");
    eprintln!("  full quality: {} checks, {} faces, {:.0} s", jobs.len(), found, t0.elapsed().as_secs_f64());
    Ok(found)
}

/// `reframer FILE --people`: run the pass from the command line.
pub fn print_scan(path: &str) {
    ff::init().ok();
    let Some(lrv) = crate::highlights::lrv_for(Path::new(path)) else { return println!("no LRV for {path}") };
    let cancel = AtomicBool::new(false);
    match scan(&lrv, &|_, m| eprintln!("  {m}"), &cancel) {
        Ok(ev) => {
            for e in ev {
                println!("  {:>8} - {:<8} {:<7} {:<12} n={:<3} faces={:<3} full={:<2} at ({:+4.0},{:+3.0}) score {:.2}{}",
                         crate::fmt_time(e.start), crate::fmt_time(e.end), e.kind, e.label, e.detections, e.faces_seen,
                         e.faces_full, e.lon, e.lat, e.score, if e.known { "  [known]" } else { "" });
            }
        }
        Err(e) => println!("people pass failed: {e}"),
    }
}
