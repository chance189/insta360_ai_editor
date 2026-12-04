//! Decode thread: reads an Insta360 recording and delivers frames to the view in real time.
//!
//! An .insv holds one 8K-class HEVC stream per lens (stream 0 = front, 1 = back); an .lrv holds
//! both lenses side by side in one small stream. Each lens gets its own NVDEC decoder
//! (`hevc_cuvid`), which also downscales on the GPU (`resize`), so only preview-sized 10-bit frames
//! cross to the CPU. Frames of the two lenses are paired by frame number and presented together
//! on the playback clock.
use crate::bridge::Sink;
use crate::{imu, stab};
use ffmpeg_next as ff;
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub enum Cmd {
    Play,
    Pause,
    Toggle,
    Seek(f64),
    Step(i32),
    Quit,
}

#[derive(Clone, Debug)]
pub struct MediaInfo {
    pub file: String,
    pub duration: f64,
    pub fps: f64,
    pub lenses: usize,           // 2 = one stream per lens (.insv), 1 = side by side (.lrv)
    pub source_w: u32,           // per stream, as recorded
    pub source_h: u32,
    pub frame_w: u32,            // per stream, as delivered to the view
    pub frame_h: u32,
    pub decoder: String,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub info: Option<MediaInfo>,
    pub position: f64,
    pub playing: bool,
    pub shown_fps: f64,
    pub error: Option<String>,
    /// stabilized view -> lens, row-major, for the frame just shown
    pub stab: Option<[f32; 9]>,
    /// set once after opening: what stabilization is available
    pub stab_status: Option<String>,
}

/// Longest side we decode to while previewing; NVDEC scales for free, the CPU copy and GPU upload
/// are what cost. 1920 per lens is ~2x the LRV's detail in each direction.
const PREVIEW_SIZE: u32 = 1920;

struct Lens {
    stream: usize,
    tb: f64,
    dec: ff::decoder::Video,
}

pub fn run(path: String, sinks: Vec<Sink>, rx: Receiver<Cmd>, report: impl Fn(Report) + Send + 'static) {
    if let Err(e) = run_inner(&path, &sinks, &rx, &report) {
        report(Report { error: Some(format!("{e}")), ..Default::default() });
    }
}

fn open_lens(input: &ff::format::context::Input, stream: usize) -> Result<(Lens, u32, u32, String), String> {
    let s = input.stream(stream).ok_or("missing stream")?;
    let mut ctx = ff::codec::context::Context::from_parameters(s.parameters()).map_err(|e| e.to_string())?;
    // tell the decoder the stream's timebase so frame timestamps come back in it
    unsafe { (*ctx.as_mut_ptr()).pkt_timebase = s.time_base().into() };
    let (w, h) = {
        let v = ff::codec::context::Context::from_parameters(s.parameters())
            .and_then(|c| c.decoder().video())
            .map_err(|e| e.to_string())?;
        (v.width(), v.height())
    };
    let name = match ctx.id() {
        ff::codec::Id::HEVC => "hevc_cuvid",
        ff::codec::Id::H264 => "h264_cuvid",
        other => return Err(format!("unsupported codec {other:?}")),
    };
    let codec = ff::decoder::find_by_name(name).ok_or("this FFmpeg has no NVIDIA decoder (cuvid)")?;
    let mut opts = ff::Dictionary::new();
    let scale = (PREVIEW_SIZE as f64 / w.max(h) as f64).min(1.0);
    let (ow, oh) = (((w as f64 * scale) as u32) & !1, ((h as f64 * scale) as u32) & !1);
    if scale < 1.0 {
        opts.set("resize", &format!("{ow}x{oh}"));
    }
    let dec = ctx
        .decoder()
        .open_as_with(codec, opts)
        .and_then(|o| o.video())
        .map_err(|e| format!("could not open {name}: {e} (NVIDIA GPU and driver needed)"))?;
    Ok((Lens { stream, tb: f64::from(s.time_base()), dec }, ow, oh, format!("{name} {w}x{h} -> {ow}x{oh}")))
}

fn run_inner(path: &str, sinks: &[Sink], rx: &Receiver<Cmd>, report: &impl Fn(Report)) -> Result<(), String> {
    let mut input = ff::format::input(&path).map_err(|e| format!("{path}: {e}"))?;
    let videos: Vec<usize> = input
        .streams()
        .filter(|s| s.parameters().medium() == ff::media::Type::Video)
        .map(|s| s.index())
        .collect();
    let lens_streams: Vec<usize> = videos.iter().copied().take(2).collect();
    if lens_streams.is_empty() {
        return Err("no video in this file".into());
    }
    let fps = {
        let r = input.stream(lens_streams[0]).unwrap().avg_frame_rate();
        if r.denominator() != 0 && f64::from(r) > 0.0 { f64::from(r) } else { 30.0 }
    };
    let mut lenses = Vec::new();
    let mut info_dec = Vec::new();
    let (mut fw, mut fh, mut sw, mut sh) = (0, 0, 0, 0);
    for &s in &lens_streams {
        let (l, ow, oh, d) = open_lens(&input, s)?;
        let p = input.stream(s).unwrap().parameters();
        let v = ff::codec::context::Context::from_parameters(p).and_then(|c| c.decoder().video()).map_err(|e| e.to_string())?;
        (sw, sh, fw, fh) = (v.width(), v.height(), ow, oh);
        info_dec.push(d);
        lenses.push(l);
    }
    if sinks.len() < lenses.len() {
        return Err("the view isn't ready (no video sinks)".into());
    }
    let info = MediaInfo {
        file: path.to_string(),
        duration: input.duration() as f64 / f64::from(ff::ffi::AV_TIME_BASE),
        fps,
        lenses: lenses.len(),
        source_w: sw,
        source_h: sh,
        frame_w: fw,
        frame_h: fh,
        decoder: info_dec.join(", "),
    };
    report(Report { info: Some(info.clone()), ..Default::default() });

    // camera motion -> stabilization (about a second for a 30 min recording)
    let t_stab = Instant::now();
    let stabilizer = match imu::load(path) {
        Ok(m) => match stab::calibration_for(&m.camera) {
            Some(cal) => stab::Stabilizer::build(&m, &cal).map(|s| (s, m.camera.clone())),
            None => {
                report(Report { stab_status: Some(format!("no stabilization calibration for {} yet", m.camera)), ..Default::default() });
                None
            }
        },
        Err(e) => {
            report(Report { stab_status: Some(format!("no stabilization: {e}")), ..Default::default() });
            None
        }
    };
    if let Some((_, cam)) = &stabilizer {
        report(Report {
            stab_status: Some(format!("Stabilized from the {cam}'s gyro ({:.1} s to prepare)", t_stab.elapsed().as_secs_f64())),
            ..Default::default()
        });
    }
    let stab_at = |t: f64| stabilizer.as_ref().map(|(s, _)| s.matrix(t));

    let n = lenses.len();
    let key = |pts: f64| (pts * fps).round() as i64;
    let mut pending: BTreeMap<i64, Vec<Option<ff::frame::Video>>> = BTreeMap::new();
    let mut ready: VecDeque<(f64, Vec<ff::frame::Video>)> = VecDeque::new();
    let mut playing = false;
    let mut pos = 0.0f64;
    let mut origin = (Instant::now(), 0.0f64);
    let mut seek_to: Option<f64> = Some(0.0); // show the first frame on open
    let mut eof = false;
    let mut last_report = Instant::now();
    let mut shown = 0u32;
    let mut shown_since = Instant::now();
    let mut shown_fps = 0.0;

    loop {
        // ---- commands (several seeks while scrubbing collapse into the last one)
        let mut cmds: Vec<Cmd> = rx.try_iter().collect();
        let idle = !playing && seek_to.is_none();
        if cmds.is_empty() && idle {
            match rx.recv() {
                Ok(c) => cmds.push(c),
                Err(_) => return Ok(()),
            }
        }
        for c in cmds {
            match c {
                Cmd::Quit => return Ok(()),
                Cmd::Play => playing = true,
                Cmd::Pause => playing = false,
                Cmd::Toggle => playing = !playing,
                Cmd::Seek(t) => seek_to = Some(t.clamp(0.0, (info.duration - 1.0 / fps).max(0.0))),
                Cmd::Step(k) => {
                    playing = false;
                    seek_to = Some((pos + k as f64 / fps).clamp(0.0, info.duration));
                }
            }
            if playing {
                origin = (Instant::now(), pos);
                if eof && ready.is_empty() {
                    seek_to = Some(0.0); // play again from the start
                }
            }
        }

        // ---- seek: back to the keyframe at or before the target, then decode forward to it
        if let Some(t) = seek_to {
            if !ready.is_empty() || !pending.is_empty() || eof || pos != t {
                let ts = (t * f64::from(ff::ffi::AV_TIME_BASE)) as i64;
                input.seek(ts, ..ts).map_err(|e| format!("seek failed: {e}"))?;
                for l in &mut lenses {
                    l.dec.flush();
                }
                pending.clear();
                ready.clear();
                eof = false;
            }
        }

        // ---- decode until a few paired frames are ready
        while ready.len() < 3 && !eof {
            let mut pkt = ff::Packet::empty();
            match pkt.read(&mut input) {
                Ok(()) => {
                    let Some(li) = lenses.iter().position(|l| l.stream == pkt.stream()) else { continue };
                    let _ = lenses[li].dec.send_packet(&pkt);
                    receive(&mut lenses[li], li, n, &key, seek_to, fps, &mut pending, &mut ready);
                }
                Err(ff::Error::Eof) => {
                    for li in 0..n {
                        let _ = lenses[li].dec.send_eof();
                        receive(&mut lenses[li], li, n, &key, seek_to, fps, &mut pending, &mut ready);
                    }
                    eof = true;
                }
                Err(_) => continue,
            }
            // a lens that dropped a frame must not stall the other: give up on stale pairs
            while pending.len() > 8 {
                pending.pop_first();
            }
        }

        // ---- present
        if let Some(_t) = seek_to {
            if let Some((p, frames)) = ready.pop_front() {
                present(sinks, &frames);
                pos = p;
                seek_to = None;
                origin = (Instant::now(), pos);
                report(Report { position: pos, playing, shown_fps, stab: stab_at(pos), ..Default::default() });
            } else if eof {
                seek_to = None; // target past the end
            }
            continue;
        }
        if playing {
            match ready.front() {
                Some(&(p, _)) => {
                    let due = origin.0 + Duration::from_secs_f64(((p - origin.1).max(0.0)).min(3600.0));
                    let now = Instant::now();
                    if now >= due {
                        let (p, frames) = ready.pop_front().unwrap();
                        // running late by more than two frames: skip ahead instead of drifting
                        if now.duration_since(due).as_secs_f64() > 2.0 / fps && !ready.is_empty() {
                            pos = p;
                            continue;
                        }
                        present(sinks, &frames);
                        pos = p;
                        shown += 1;
                        // the view correction must change with every frame, not at the report rate
                        report(Report { position: pos, playing, shown_fps, stab: stab_at(pos), ..Default::default() });
                        last_report = Instant::now();
                    } else {
                        match rx.recv_timeout(due - now) {
                            Ok(Cmd::Quit) => return Ok(()),
                            Ok(c) => handle_later(c, &mut playing, &mut seek_to, &mut origin, pos, fps, info.duration),
                            Err(RecvTimeoutError::Disconnected) => return Ok(()),
                            Err(RecvTimeoutError::Timeout) => {}
                        }
                    }
                }
                None if eof => playing = false, // end of the recording
                None => {}
            }
            if shown_since.elapsed() >= Duration::from_secs(1) {
                shown_fps = shown as f64 / shown_since.elapsed().as_secs_f64();
                shown = 0;
                shown_since = Instant::now();
            }
            if last_report.elapsed() >= Duration::from_millis(66) || !playing {
                report(Report { position: pos, playing, shown_fps, ..Default::default() });
                last_report = Instant::now();
            }
        } else {
            report(Report { position: pos, playing, shown_fps: 0.0, ..Default::default() });
        }
    }
}

fn handle_later(c: Cmd, playing: &mut bool, seek_to: &mut Option<f64>, origin: &mut (Instant, f64), pos: f64, fps: f64, dur: f64) {
    match c {
        Cmd::Play => *playing = true,
        Cmd::Pause => *playing = false,
        Cmd::Toggle => *playing = !*playing,
        Cmd::Seek(t) => *seek_to = Some(t.clamp(0.0, (dur - 1.0 / fps).max(0.0))),
        Cmd::Step(k) => {
            *playing = false;
            *seek_to = Some((pos + k as f64 / fps).clamp(0.0, dur));
        }
        Cmd::Quit => {}
    }
    *origin = (Instant::now(), pos);
}

#[allow(clippy::too_many_arguments)]
fn receive(
    lens: &mut Lens,
    li: usize,
    n: usize,
    key: &impl Fn(f64) -> i64,
    seek_to: Option<f64>,
    fps: f64,
    pending: &mut BTreeMap<i64, Vec<Option<ff::frame::Video>>>,
    ready: &mut VecDeque<(f64, Vec<ff::frame::Video>)>,
) {
    let mut f = ff::frame::Video::empty();
    while lens.dec.receive_frame(&mut f).is_ok() {
        let pts = f.timestamp().or(f.pts()).unwrap_or(0) as f64 * lens.tb;
        if let Some(t) = seek_to {
            if pts < t - 0.5 / fps {
                continue; // still decoding up to the seek target
            }
        }
        let k = key(pts);
        let slot = pending.entry(k).or_insert_with(|| (0..n).map(|_| None).collect());
        slot[li] = Some(std::mem::replace(&mut f, ff::frame::Video::empty()));
        if slot.iter().all(|x| x.is_some()) {
            let frames = pending.remove(&k).unwrap().into_iter().map(|x| x.unwrap()).collect();
            // pairs complete in order in practice; keep the queue sorted regardless
            let at = ready.iter().position(|(p, _)| key(*p) > k).unwrap_or(ready.len());
            ready.insert(at, (k as f64 / fps, frames));
        }
    }
}

fn present(sinks: &[Sink], frames: &[ff::frame::Video]) {
    for (sink, f) in sinks.iter().zip(frames) {
        let ten_bit = matches!(f.format(), ff::format::Pixel::P010LE | ff::format::Pixel::P016LE);
        sink.push(
            f.width() as i32,
            f.height() as i32,
            ten_bit,
            f.data(0),
            f.stride(0) as i32,
            f.data(1),
            f.stride(1) as i32,
        );
    }
}
