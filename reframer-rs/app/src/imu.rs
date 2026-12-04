//! Camera motion from the recording's own metadata (gyroscope + accelerometer), read with
//! Gyroflow's telemetry-parser. This module loads it; stabilization builds on it.
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use telemetry_parser::{util, Input};

pub struct Imu {
    pub camera: String,
    /// (time in seconds from the start of the video, gyro rad/s or deg/s as stored, accel)
    pub samples: Vec<util::IMUData>,
}

pub fn load(path: &str) -> Result<Imu, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    let input = Input::from_stream(&mut f, size, path, |_| (), Arc::new(AtomicBool::new(false)))
        .map_err(|e| format!("can't read camera metadata: {e}"))?;
    let (brand, model) = (input.camera_type(), input.camera_model().cloned().unwrap_or_default());
    // the model usually repeats the brand ("Insta360" + "Insta360 X6")
    let camera = if model.starts_with(&brand) { model } else { format!("{brand} {model}") };
    let samples = util::normalized_imu(&input, None).map_err(|e| format!("no motion data: {e}"))?;
    Ok(Imu { camera: camera.trim().to_string(), samples })
}

/// `reframer FILE --imu`: what motion data the file holds.
pub fn print_summary(path: &str) {
    match load(path) {
        Err(e) => println!("{e}"),
        Ok(imu) => {
            let s = &imu.samples;
            println!("camera: {}", imu.camera);
            println!("samples: {}", s.len());
            if s.len() > 1 {
                let span = (s[s.len() - 1].timestamp_ms - s[0].timestamp_ms) / 1000.0;
                println!("span: {:.3} s .. {:.3} s ({:.1} s, ~{:.0} Hz)", s[0].timestamp_ms / 1000.0,
                         s[s.len() - 1].timestamp_ms / 1000.0, span, (s.len() - 1) as f64 / span);
                let with_gyro = s.iter().filter(|x| x.gyro.is_some()).count();
                let with_accl = s.iter().filter(|x| x.accl.is_some()).count();
                println!("with gyro: {with_gyro}, with accel: {with_accl}");
                // magnitude statistics tell us the units (rad/s vs deg/s, m/s2 vs g)
                let gmax = s.iter().filter_map(|x| x.gyro).map(|g| g.iter().map(|v| v.abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                let am: Vec<f64> = s.iter().filter_map(|x| x.accl).map(|a| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()).collect();
                let amean = am.iter().sum::<f64>() / am.len().max(1) as f64;
                println!("gyro max |axis|: {gmax:.3}   accel mean |a|: {amean:.3}");
                // average gravity direction: which axis points down when the camera is upright
                let (mut gx, mut gy, mut gz, mut n) = (0.0, 0.0, 0.0, 0.0);
                for a in s.iter().filter_map(|x| x.accl) {
                    gx += a[0];
                    gy += a[1];
                    gz += a[2];
                    n += 1.0;
                }
                println!("mean accel vector: [{:.3}, {:.3}, {:.3}]", gx / n, gy / n, gz / n);
                for x in s.iter().step_by((s.len() / 6).max(1)).take(6) {
                    println!("  t={:9.3}s gyro={:?} accl={:?}", x.timestamp_ms / 1000.0,
                             x.gyro.map(|g| g.map(|v| (v * 1000.0).round() / 1000.0)),
                             x.accl.map(|a| a.map(|v| (v * 1000.0).round() / 1000.0)));
                }
            }
        }
    }
}

/// `reframer FILE --imu-scan`: one line per second with the averaged accelerometer (gravity
/// direction) and gyro, to find moments where the camera is clearly tilted.
pub fn print_scan(path: &str, from: f64, to: f64, step: f64) {
    let Ok(imu) = load(path) else { return println!("no motion data") };
    let mut t = from;
    while t <= to {
        let w: Vec<&util::IMUData> = imu.samples.iter().filter(|x| (x.timestamp_ms / 1000.0 - t).abs() <= 0.25).collect();
        let n = w.len().max(1) as f64;
        let mut a = [0.0; 3];
        let mut g = [0.0; 3];
        for x in &w {
            if let Some(v) = x.accl { for i in 0..3 { a[i] += v[i] / n; } }
            if let Some(v) = x.gyro { for i in 0..3 { g[i] += v[i] / n; } }
        }
        let norm = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
        // tilt away from the +X (up) axis, and toward which of the other axes
        let tilt = (a[0] / norm).clamp(-1.0, 1.0).acos().to_degrees();
        println!("t={t:8.2} accel=[{:7.3},{:7.3},{:7.3}] tilt={tilt:5.1} deg toward Y={:+.2} Z={:+.2}  gyro=[{:7.2},{:7.2},{:7.2}]",
                 a[0], a[1], a[2], a[1] / norm, a[2] / norm, g[0], g[1], g[2]);
        t += step;
    }
}

/// `reframer FILE --imu-csv OUT.csv T0 T1`: raw samples in a time range, for calibration work.
pub fn write_csv(path: &str, out: &str, t0: f64, t1: f64) {
    let Ok(imu) = load(path) else { return println!("no motion data") };
    let mut s = String::from("t,gx,gy,gz,ax,ay,az
");
    for x in imu.samples.iter().filter(|x| (t0..=t1).contains(&(x.timestamp_ms / 1000.0))) {
        let g = x.gyro.unwrap_or([0.0; 3]);
        let a = x.accl.unwrap_or([0.0; 3]);
        s.push_str(&format!("{:.6},{},{},{},{},{},{}
", x.timestamp_ms / 1000.0, g[0], g[1], g[2], a[0], a[1], a[2]));
    }
    std::fs::write(out, s).expect("write csv");
    println!("wrote {out}");
}
