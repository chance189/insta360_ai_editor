//! Highlights: find the moments in a recording that are worth a look (bridges, water, low sun,
//! anything that looks different from the minutes around it) without watching all of it.
//!
//! Method (prototyped in Python on Chance's footage first, where it found both bridges, the pond
//! and the start of the walk in 68 s for 30 min):
//!  - decode only the LRV's keyframes (one every ~2 s) with a software decoder, so the player's
//!    GPU decoders are left alone;
//!  - cut six square views around the horizon from each keyframe (same lens model as the view);
//!  - SigLIP 2 (Google, Apache-2.0; ONNX from huggingface.co/onnx-community, pinned + checksummed)
//!    turns each view into an image signature on the GPU (DirectML via ONNX Runtime);
//!  - score each moment against short text descriptions, normalised per kind over the whole
//!    recording (Zulu is always in shot, so "dog" would fire everywhere); plus "looks different":
//!    how far this moment's signature is from the minute before it;
//!  - merge nearby hits into one event with a time range.
use ffmpeg_next as ff;
use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub const MODEL_ID: &str = "onnx-community/siglip2-base-patch16-224-ONNX@ba1f3b0843f24bc5417d38e19c37b287d719b2f4";
const FILES: [(&str, &str); 3] = [
    ("vision_model.onnx", "c0573e3f4140c3a7c4e9cc5912bd6b26a033b46a6a8e8af26cbea262b163bcad"),
    ("text_model.onnx", "baf12d941beabafafb14f7b4adb38dc15be18681b964a84410ec53d9d65e6293"),
    ("tokenizer.json", "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"),
];
/// Bump when kinds, phrases or scoring change, so cached results are recomputed.
const VERSION: u32 = 1;

pub struct Kind {
    pub label: &'static str,
    phrases: &'static [&'static str],
}
/// Kept to what the test showed SigLIP gets right on 360 views. Small/far things (wildlife, other
/// dogs, playgrounds) come later from the people/animal detector instead.
pub const KINDS: &[Kind] = &[
    Kind { label: "Bridge or boardwalk", phrases: &["a bridge", "a wooden bridge", "a wooden boardwalk", "a bridge over a river"] },
    Kind { label: "Water", phrases: &["a lake", "a pond", "a river", "water"] },
    Kind { label: "Low sun", phrases: &["a sunset", "the sun low over the horizon"] },
    Kind { label: "Open field", phrases: &["an open grassy field"] },
    Kind { label: "Woods trail", phrases: &["a trail through the woods", "a forest path"] },
    Kind { label: "Street", phrases: &["a city street with cars"] },
];
pub const DIFFERENT: &str = "Looks different";

#[derive(Clone, Debug)]
pub struct Event {
    pub start: f64,
    pub end: f64,
    pub peak: f64,
    pub label: String,
    pub score: f64,
}

const S: usize = 224; // SigLIP input size
const VIEW_FOV: f64 = 80.0;
const VIEW_YAWS: [f64; 6] = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0];
const VIEW_PITCH: f64 = 5.0;

/// Lens circles of the side-by-side LRV (same as the view shader's LRV constants).
pub(crate) const LRV_FRONT: [f64; 4] = [0.7499, 0.4992, 0.2643, 0.5287];
pub(crate) const LRV_BACK: [f64; 4] = [0.2496, 0.4995, 0.2645, 0.5291];
pub(crate) const EDGE_DEG: f64 = 103.5;

/// Where the models and ONNX Runtime live: tools/ in the project, found by walking up from the exe
/// (or REFRAMER_TOOLS).
pub fn tools_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("REFRAMER_TOOLS") {
        return Some(PathBuf::from(p));
    }
    let mut d = std::env::current_exe().ok()?;
    while d.pop() {
        let t = d.join("tools");
        if t.join("onnxruntime").exists() || t.join("models").exists() {
            return Some(t);
        }
    }
    None
}

/// The LRV of the same recording (VID_20261126_154928_00_020.insv -> LRV_20261126_154928_01_020.lrv).
pub fn lrv_for(path: &Path) -> Option<PathBuf> {
    if path.extension().map(|e| e.eq_ignore_ascii_case("lrv")).unwrap_or(false) {
        return Some(path.to_path_buf());
    }
    let name = path.file_name()?.to_string_lossy().to_string();
    let parts: Vec<&str> = name.trim_end_matches(".insv").split('_').collect(); // VID date time lens clip
    if parts.len() < 5 {
        return None;
    }
    let (date, time, clip) = (parts[1], parts[2], parts[4]);
    std::fs::read_dir(path.parent()?).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| {
        let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        n.starts_with("LRV_") && n.contains(&format!("{date}_{time}_")) && n.ends_with(&format!("_{clip}.lrv"))
    })
}

pub fn cache_path(lrv: &Path) -> PathBuf {
    let stem = lrv.file_stem().unwrap_or_default().to_string_lossy();
    lrv.parent().unwrap_or(Path::new(".")).join("analysis").join(format!("{stem}_highlights.json"))
}

pub fn load_cached(lrv: &Path) -> Option<Vec<Event>> {
    let text = std::fs::read_to_string(cache_path(lrv)).ok()?;
    // tiny fixed-format JSON written by save_cache (no serde dependency for this)
    if !text.contains(&format!("\"version\": {VERSION},")) || !text.contains(MODEL_ID) {
        return None;
    }
    let mut out = Vec::new();
    for line in text.lines().filter(|l| l.trim_start().starts_with("{\"start\"")) {
        let num = |k: &str| -> Option<f64> {
            let i = line.find(&format!("\"{k}\": "))? + k.len() + 4;
            line[i..].split([',', '}']).next()?.trim().parse().ok()
        };
        let label = line.split("\"label\": \"").nth(1)?.split('"').next()?.to_string();
        out.push(Event { start: num("start")?, end: num("end")?, peak: num("peak")?, score: num("score")?, label });
    }
    Some(out)
}

fn save_cache(lrv: &Path, events: &[Event]) {
    let p = cache_path(lrv);
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    let mut s = format!("{{\n  \"version\": {VERSION},\n  \"model\": \"{MODEL_ID}\",\n  \"events\": [\n");
    for (i, e) in events.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"start\": {:.2}, \"end\": {:.2}, \"peak\": {:.2}, \"score\": {:.2}, \"label\": \"{}\"}}{}\n",
            e.start, e.end, e.peak, e.score, e.label, if i + 1 < events.len() { "," } else { "" }
        ));
    }
    s.push_str("  ]\n}\n");
    let _ = std::fs::write(p, s);
}

/// SHA-256 of each model file, checked once and remembered (by size and modification time).
pub(crate) fn verify_models(dir: &Path) -> Result<(), String> {
    let stamp = dir.join(".verified");
    let fingerprint: String = FILES
        .iter()
        .map(|(f, _)| {
            let m = std::fs::metadata(dir.join(f)).map_err(|_| format!("missing model file {f} in {}", dir.display()))?;
            Ok(format!("{f}:{}:{:?}\n", m.len(), m.modified().ok()))
        })
        .collect::<Result<_, String>>()?;
    if std::fs::read_to_string(&stamp).ok().as_deref() == Some(fingerprint.as_str()) {
        return Ok(());
    }
    for (f, want) in FILES {
        let mut h = Sha256::new();
        let mut file = std::fs::File::open(dir.join(f)).map_err(|e| e.to_string())?;
        std::io::copy(&mut file, &mut h).map_err(|e| e.to_string())?;
        let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if got != want {
            return Err(format!("{f} doesn't match its pinned checksum; refusing to load it"));
        }
    }
    let _ = std::fs::write(stamp, fingerprint);
    Ok(())
}

pub(crate) static ORT_READY: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();

pub(crate) fn init_ort(tools: &Path) -> Result<(), String> {
    ORT_READY
        .get_or_init(|| {
            let dll = tools.join("onnxruntime").join("onnxruntime.dll");
            if !dll.exists() {
                return Err(format!("ONNX Runtime not found at {}", dll.display()));
            }
            ort::init_from(&dll).map_err(|e| format!("ONNX Runtime failed to load: {e}"))?.with_name("reframer").commit();
            Ok(())
        })
        .clone()
}

pub(crate) fn session(path: &Path, gpu: bool) -> Result<Session, String> {
    let mut b = Session::builder().map_err(|e| e.to_string())?;
    if gpu {
        // DirectML wants sequential execution and no memory pattern
        b = b
            .with_parallel_execution(false)
            .map_err(|e| e.to_string())?
            .with_memory_pattern(false)
            .map_err(|e| e.to_string())?
            .with_execution_providers([ort::ep::DirectML::default().build()])
            .map_err(|e| e.to_string())?;
    }
    b.commit_from_file(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    v.iter_mut().for_each(|x| *x /= n);
}

/// One signature per kind: the mean of its phrases' text signatures.
fn text_signatures(dir: &Path) -> Result<Vec<Vec<f32>>, String> {
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let mut sess = session(&dir.join("text_model.onnx"), false)?;
    let phrases: Vec<(usize, &str)> = KINDS.iter().enumerate().flat_map(|(k, kind)| kind.phrases.iter().map(move |p| (k, *p))).collect();
    let mut ids = Vec::with_capacity(phrases.len() * 64);
    for (_, p) in &phrases {
        let enc = tok.encode(format!("this is a photo of {}.", p.to_lowercase()), true).map_err(|e| e.to_string())?;
        let mut e: Vec<i64> = enc.get_ids().iter().take(64).map(|&x| x as i64).collect();
        e.resize(64, 0); // SigLIP 2 expects padding to 64 tokens
        ids.extend(e);
    }
    let input = Tensor::from_array((vec![phrases.len() as i64, 64], ids)).map_err(|e| e.to_string())?;
    let out = sess.run(ort::inputs!["input_ids" => input]).map_err(|e| e.to_string())?;
    let (_, data) = out["pooler_output"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    let d = data.len() / phrases.len();
    let mut sig = vec![vec![0f32; d]; KINDS.len()];
    for (i, (k, _)) in phrases.iter().enumerate() {
        let mut v = data[i * d..(i + 1) * d].to_vec();
        normalize(&mut v);
        sig[*k].iter_mut().zip(&v).for_each(|(a, b)| *a += b);
    }
    sig.iter_mut().for_each(|v| normalize(v));
    Ok(sig)
}

/// For each view, which LRV pixel each of its 224x224 pixels comes from.
fn view_maps(w: usize, h: usize) -> Vec<Vec<(u32, u32)>> {
    let th = (VIEW_FOV.to_radians() / 2.0).tan();
    let edge = EDGE_DEG.to_radians();
    VIEW_YAWS
        .iter()
        .map(|&yaw| {
            let (cy, sy) = (yaw.to_radians().cos(), yaw.to_radians().sin());
            let (cp, sp) = (VIEW_PITCH.to_radians().cos(), VIEW_PITCH.to_radians().sin());
            let mut m = Vec::with_capacity(S * S);
            for j in 0..S {
                for i in 0..S {
                    let nx = ((i as f64 + 0.5) / S as f64) * 2.0 - 1.0;
                    let ny = 1.0 - ((j as f64 + 0.5) / S as f64) * 2.0;
                    let (dx, dy, dz) = (nx * th, ny * th, 1.0);
                    let n = (dx * dx + dy * dy + dz * dz).sqrt();
                    let (dx, dy, dz) = (dx / n, dy / n, dz / n);
                    // R = Ry * Rx (camera.py convention)
                    let (y1, z1) = (cp * dy + sp * dz, -sp * dy + cp * dz);
                    let (x, y, z) = (cy * dx + sy * z1, y1, -sy * dx + cy * z1);
                    let (c, lx, lz) = if z >= 0.0 { (LRV_FRONT, x, z) } else { (LRV_BACK, -x, -z) };
                    let t = lz.clamp(-1.0, 1.0).acos() / edge;
                    let ph = y.atan2(lx);
                    let u = ((c[0] + ph.cos() * c[2] * t) * w as f64).clamp(0.0, w as f64 - 1.0) as u32;
                    let v = ((c[1] - ph.sin() * c[3] * t) * h as f64).clamp(0.0, h as f64 - 1.0) as u32;
                    m.push((u, v));
                }
            }
            m
        })
        .collect()
}

/// Scan a recording. `progress(fraction, text)` is called as it goes; `cancel` stops it early.
pub fn scan(lrv: &Path, progress: &dyn Fn(f64, String), cancel: &AtomicBool) -> Result<Vec<Event>, String> {
    let tools = tools_dir().ok_or("can't find the tools folder (models and ONNX Runtime)")?;
    let mdir = tools.join("models").join("siglip2-base-patch16-224");
    progress(0.0, "Checking the model files...".into());
    verify_models(&mdir)?;
    init_ort(&tools)?;
    progress(0.01, "Reading the highlight descriptions...".into());
    let kinds = text_signatures(&mdir)?;
    progress(0.03, "Loading the image model on the GPU...".into());
    let mut vision = session(&mdir.join("vision_model.onnx"), true)?;

    let mut input = ff::format::input(&lrv).map_err(|e| format!("{}: {e}", lrv.display()))?;
    let vs = input.streams().best(ff::media::Type::Video).ok_or("no video")?;
    let (vi, tb) = (vs.index(), f64::from(vs.time_base()));
    let duration = input.duration() as f64 / f64::from(ff::ffi::AV_TIME_BASE);
    let mut dec = ff::codec::context::Context::from_parameters(vs.parameters())
        .and_then(|c| c.decoder().video())
        .map_err(|e| e.to_string())?;
    let (w, h) = (dec.width() as usize, dec.height() as usize);
    let maps = view_maps(w, h);

    let nv = VIEW_YAWS.len();
    let mut times: Vec<f64> = Vec::new();
    let mut sigs: Vec<Vec<f32>> = Vec::new(); // per moment: nv * 768
    let mut batch: Vec<f32> = Vec::new();
    let mut batch_t: Vec<f64> = Vec::new();
    let t0 = std::time::Instant::now();

    let mut run_batch = |batch: &mut Vec<f32>, batch_t: &mut Vec<f64>, times: &mut Vec<f64>, sigs: &mut Vec<Vec<f32>>| -> Result<(), String> {
        if batch_t.is_empty() {
            return Ok(());
        }
        let n = batch_t.len() * nv;
        let t = Tensor::from_array((vec![n as i64, 3, S as i64, S as i64], std::mem::take(batch))).map_err(|e| e.to_string())?;
        let out = vision.run(ort::inputs!["pixel_values" => t]).map_err(|e| e.to_string())?;
        let (_, data) = out["pooler_output"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let d = data.len() / n;
        for (k, &tt) in batch_t.iter().enumerate() {
            let mut moment = data[k * nv * d..(k + 1) * nv * d].to_vec();
            for v in moment.chunks_mut(d) {
                normalize(v);
            }
            times.push(tt);
            sigs.push(moment);
        }
        batch_t.clear();
        Ok(())
    };

    let mut frame = ff::frame::Video::empty();
    let mut handle = |frame: &ff::frame::Video, batch: &mut Vec<f32>, batch_t: &mut Vec<f64>| {
        let t = frame.timestamp().or(frame.pts()).unwrap_or(0) as f64 * tb;
        let (yp, up, vp) = (frame.data(0), frame.data(1), frame.data(2));
        let (ys, us, vs) = (frame.stride(0), frame.stride(1), frame.stride(2));
        let mut views = vec![0f32; nv * 3 * S * S];
        for (vi, map) in maps.iter().enumerate() {
            let base = vi * 3 * S * S;
            for (p, &(u, v)) in map.iter().enumerate() {
                let (u, v) = (u as usize, v as usize);
                // BT.709 limited range -> RGB, then SigLIP's [-1, 1]
                let yy = (yp[v * ys + u] as f32 - 16.0) * 1.164;
                let cb = up[(v / 2) * us + u / 2] as f32 - 128.0;
                let cr = vp[(v / 2) * vs + u / 2] as f32 - 128.0;
                let r = (yy + 1.793 * cr).clamp(0.0, 255.0);
                let g = (yy - 0.213 * cb - 0.533 * cr).clamp(0.0, 255.0);
                let b = (yy + 2.112 * cb).clamp(0.0, 255.0);
                views[base + p] = r / 127.5 - 1.0;
                views[base + S * S + p] = g / 127.5 - 1.0;
                views[base + 2 * S * S + p] = b / 127.5 - 1.0;
            }
        }
        batch.extend(views);
        batch_t.push(t);
    };

    let mut pkt = ff::Packet::empty();
    let mut last_progress = std::time::Instant::now();
    let mut eof = false;
    while !eof {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        match pkt.read(&mut input) {
            // keyframes only: one every ~2 s, each decodable on its own
            Ok(()) if pkt.stream() == vi && pkt.is_key() => {
                if dec.send_packet(&pkt).is_err() {
                    continue;
                }
            }
            Ok(()) => continue,
            Err(ff::Error::Eof) => {
                let _ = dec.send_eof();
                eof = true;
            }
            Err(_) => continue,
        }
        while dec.receive_frame(&mut frame).is_ok() {
            handle(&frame, &mut batch, &mut batch_t);
            if batch_t.len() >= 8 {
                run_batch(&mut batch, &mut batch_t, &mut times, &mut sigs)?;
            }
        }
        if last_progress.elapsed().as_millis() > 400 {
            let done = times.last().copied().unwrap_or(0.0);
            let rate = done / t0.elapsed().as_secs_f64().max(0.1);
            progress(0.05 + 0.9 * (done / duration.max(1.0)), format!("Scanning: {:.0} of {:.0} min ({:.0}x real time)", done / 60.0, duration / 60.0, rate));
            last_progress = std::time::Instant::now();
        }
    }
    run_batch(&mut batch, &mut batch_t, &mut times, &mut sigs)?;
    if times.len() < 10 {
        return Err("too few frames to find highlights".into());
    }
    let events = score(&times, &sigs, &kinds, nv);
    save_cache(lrv, &events);
    progress(1.0, format!("Found {} highlights in {:.0} s", events.len(), t0.elapsed().as_secs_f64()));
    Ok(events)
}

fn zscore(x: &[f64]) -> Vec<f64> {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = s[s.len() / 2];
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64).sqrt().max(1e-6);
    x.iter().map(|v| (v - med) / sd).collect()
}

/// Turn per-moment signatures into events with time ranges.
fn score(times: &[f64], sigs: &[Vec<f32>], kinds: &[Vec<f32>], nv: usize) -> Vec<Event> {
    let n = times.len();
    let d = kinds[0].len();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum::<f64>();
    let mut events = Vec::new();
    // per kind: best view at each moment, normalised over the recording, lightly smoothed
    for (k, kind) in KINDS.iter().enumerate() {
        let raw: Vec<f64> = sigs.iter().map(|m| (0..nv).map(|v| dot(&m[v * d..(v + 1) * d], &kinds[k])).fold(f64::MIN, f64::max)).collect();
        let z = zscore(&raw);
        let zs: Vec<f64> = (0..n).map(|i| (z[i.saturating_sub(1)] + z[i] + z[(i + 1).min(n - 1)]) / 3.0).collect();
        events.extend(segments(times, &zs, 2.5, 1.2, kind.label));
    }
    // "looks different": distance from the minute before (skipping the last few seconds)
    let mean: Vec<Vec<f32>> = sigs
        .iter()
        .map(|m| {
            let mut v = vec![0f32; d];
            for c in m.chunks(d) {
                v.iter_mut().zip(c).for_each(|(a, b)| *a += b);
            }
            normalize(&mut v);
            v
        })
        .collect();
    let novelty: Vec<f64> = (0..n)
        .map(|i| {
            let lo = times.partition_point(|&t| t < times[i] - 60.0);
            let hi = times.partition_point(|&t| t < times[i] - 5.0);
            if hi <= lo {
                return 0.0;
            }
            let mut r = vec![0f32; d];
            for m in &mean[lo..hi] {
                r.iter_mut().zip(m).for_each(|(a, b)| *a += b);
            }
            normalize(&mut r);
            1.0 - dot(&mean[i], &r)
        })
        .collect();
    events.extend(segments(times, &zscore(&novelty), 3.0, 1.5, DIFFERENT));
    events.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    events
}

/// Stretches where z stays above `keep` and peaks above `peak`, merged when under 10 s apart.
fn segments(times: &[f64], z: &[f64], peak: f64, keep: f64, label: &str) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::new();
    let mut i = 0;
    while i < z.len() {
        if z[i] < keep {
            i += 1;
            continue;
        }
        let a = i;
        while i < z.len() && z[i] >= keep {
            i += 1;
        }
        let (best, &top) = z[a..i].iter().enumerate().fold((0, &f64::MIN), |m, (j, v)| if v > m.1 { (j, v) } else { m });
        if top < peak {
            continue;
        }
        let ev = Event {
            start: (times[a] - 1.0).max(0.0),
            end: times[i - 1] + 1.0,
            peak: times[a + best],
            label: label.to_string(),
            score: (top * 100.0).round() / 100.0,
        };
        if let Some(last) = out.last_mut() {
            if ev.start - last.end < 10.0 {
                last.end = ev.end;
                if ev.score > last.score {
                    last.score = ev.score;
                    last.peak = ev.peak;
                }
                continue;
            }
        }
        out.push(ev);
    }
    out
}

/// `reframer FILE --highlights`: scan from the command line and print the events.
pub fn print_scan(path: &str) {
    ff::init().ok();
    let p = Path::new(path);
    let Some(lrv) = lrv_for(p) else { return println!("no LRV for {path}") };
    let cancel = AtomicBool::new(false);
    match scan(&lrv, &|_, msg| eprintln!("  {msg}"), &cancel) {
        Ok(ev) => {
            for e in ev {
                println!("  {:>5} - {:<5}  {:<20} z={:.2}", crate::fmt_time(e.start), crate::fmt_time(e.end), e.label, e.score);
            }
        }
        Err(e) => println!("highlights failed: {e}"),
    }
}
