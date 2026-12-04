//! Stabilization from the camera's own gyro and accelerometer.
//!
//! 1. Orientation: integrate the ~1 kHz gyro into the camera's orientation, with a gentle
//!    accelerometer correction (Mahony-style) so the horizon stays level and doesn't drift.
//! 2. Heading: the view follows the direction of travel, smoothed over about a second, so turns
//!    pan naturally while bumps and wobble disappear (like FlowState with Direction Lock off).
//! 3. Per video frame, one matrix S takes a direction in the stabilized view to a direction in the
//!    lens frame; the shader applies it before the lens projection.
//!
//! Lens frame (as in the shader and camera.py): x right, y up, z forward (front lens). The axis
//! mapping and timing were measured on Chance's X6 footage by searching all 96 axis mappings and
//! time offsets for the one that keeps distant scenery still (two separate clips agreed):
//! right = -Y, up = +X, forward = -Z, gyro 37 ms ahead of the frames.
use crate::imu::Imu;
use nalgebra::{Matrix3, Rotation3, Unit, UnitQuaternion, Vector3};

pub struct Calibration {
    /// lens <- sensor axes
    pub axes: Matrix3<f64>,
    /// add to a video timestamp to get the matching sensor time
    pub offset: f64,
}

pub fn calibration_for(camera: &str) -> Option<Calibration> {
    if camera.contains("X6") {
        return Some(Calibration {
            axes: Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0),
            offset: -0.037,
        });
    }
    None
}

const RATE: f64 = 200.0; // stored orientations per second (interpolated in between)
const KP: f64 = 0.5; // accelerometer pull toward level, 1/s (~2 s time constant: ignores bumps)
/// The stroller shakes the camera hard (single readings reach 5 g). Raw 1 kHz accelerometer samples
/// fed straight into the filter bias it by 10-15 deg (normalising and gating a vibrating signal
/// doesn't average out), so gravity is taken from the accelerometer smoothed over ~0.25 s.
/// Measured against Insta360's own FlowState-levelled stitch: 0.2-3 deg instead of 9-25 deg.
const ACCEL_TAU: f64 = 0.25;
const HEADING_SIGMA: f64 = 0.8; // seconds of smoothing on the direction of travel

pub struct Stabilizer {
    t0: f64,
    q: Vec<UnitQuaternion<f64>>,  // lens -> world (world: y up)
    heading: Vec<f64>,            // smoothed yaw of travel, radians
    offset: f64,
}

impl Stabilizer {
    pub fn build(imu: &Imu, cal: &Calibration) -> Option<Stabilizer> {
        let s = &imu.samples;
        let first = s.iter().position(|x| x.gyro.is_some() && x.accl.is_some())?;
        let m = cal.axes;
        let to_lens = |v: [f64; 3]| m * Vector3::new(v[0], v[1], v[2]);
        let up = Vector3::y();
        // start level: rotate the measured "up" onto world up
        let a0 = to_lens(s[first].accl?).normalize();
        let mut q = UnitQuaternion::rotation_between(&a0, &up).unwrap_or_else(UnitQuaternion::identity);
        // diagnostic overrides for tuning the gravity pull (strength and sign)
        let kp = std::env::var("REFRAMER_STAB_KP").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(KP);
        let t0 = s[first].timestamp_ms / 1000.0;
        let mut out = Vec::with_capacity(((s.last()?.timestamp_ms / 1000.0 - t0) * RATE) as usize + 2);
        let mut next = t0;
        let mut prev_t = t0;
        let mut a_smooth = to_lens(s[first].accl?);
        for x in &s[first..] {
            let t = x.timestamp_ms / 1000.0;
            let dt = (t - prev_t).clamp(0.0, 0.05);
            prev_t = t;
            let (Some(g), Some(a)) = (x.gyro, x.accl) else { continue };
            // body rates in the lens frame. Rates are pseudovectors: the axis mapping is a mirror
            // (det -1), so they flip sign on top of the mapping; accelerations don't.
            let mut w = -to_lens(g).map(f64::to_radians);
            a_smooth += (to_lens(a) - a_smooth) * (1.0 - (-dt / ACCEL_TAU).exp());
            let a = a_smooth;
            let an = a.norm();
            if (7.0..12.5).contains(&an) {
                // where the camera thinks "up" is vs where gravity says it is (both in the lens frame)
                let predicted = q.inverse_transform_vector(&up);
                w += kp * (a / an).cross(&predicted); // Mahony: turn the estimate toward gravity
            }
            if dt > 0.0 {
                q *= UnitQuaternion::from_scaled_axis(w * dt);
            }
            while next <= t {
                out.push(q);
                next += 1.0 / RATE;
            }
        }
        // heading of travel: where the lens's forward axis points, projected on the ground
        let raw: Vec<f64> = out
            .iter()
            .map(|q| {
                let f = q.transform_vector(&Vector3::z());
                f.x.atan2(f.z)
            })
            .collect();
        let heading = smooth(&unwrap(&raw), HEADING_SIGMA * RATE);
        Some(Stabilizer { t0, q: out, heading, offset: cal.offset })
    }

    /// Row-major 3x3: stabilized view direction -> lens direction, at a video timestamp.
    pub fn matrix(&self, video_t: f64) -> [f32; 9] {
        let x = ((video_t + self.offset - self.t0) * RATE).max(0.0);
        let i = (x.floor() as usize).min(self.q.len().saturating_sub(2));
        let f = (x - i as f64).clamp(0.0, 1.0);
        let q = self.q[i].slerp(&self.q[(i + 1).min(self.q.len() - 1)], f);
        let mut h = self.heading[i] * (1.0 - f) + self.heading[(i + 1).min(self.heading.len() - 1)] * f;
        if let Some(lock) = std::env::var("REFRAMER_STAB_LOCK_AT").ok().and_then(|v| v.parse::<f64>().ok()) {
            // diagnostic: hold the heading from one moment (view locked in space, no follow)
            let k = (((lock + self.offset - self.t0) * RATE).max(0.0) as usize).min(self.heading.len() - 1);
            h = self.heading[k];
        }
        // virtual camera: level, facing the smoothed direction of travel
        let target = Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::y()), h);
        let s = q.to_rotation_matrix().inverse() * target;
        let m = s.matrix();
        [
            m[(0, 0)] as f32, m[(0, 1)] as f32, m[(0, 2)] as f32,
            m[(1, 0)] as f32, m[(1, 1)] as f32, m[(1, 2)] as f32,
            m[(2, 0)] as f32, m[(2, 1)] as f32, m[(2, 2)] as f32,
        ]
    }
}

fn unwrap(a: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(a.len());
    let mut off = 0.0;
    for (i, &v) in a.iter().enumerate() {
        if i > 0 {
            let d = v - a[i - 1];
            if d > std::f64::consts::PI {
                off -= 2.0 * std::f64::consts::PI;
            } else if d < -std::f64::consts::PI {
                off += 2.0 * std::f64::consts::PI;
            }
        }
        out.push(v + off);
    }
    out
}

/// Gaussian smoothing (three box passes), sigma in samples.
fn smooth(x: &[f64], sigma: f64) -> Vec<f64> {
    let r = ((sigma * 3.0_f64.sqrt()) as usize).max(1);
    let mut cur = x.to_vec();
    for _ in 0..3 {
        let n = cur.len();
        let mut pre = vec![0.0; n + 1];
        for i in 0..n {
            pre[i + 1] = pre[i] + cur[i];
        }
        cur = (0..n)
            .map(|i| {
                let a = i.saturating_sub(r);
                let b = (i + r + 1).min(n);
                (pre[b] - pre[a]) / (b - a) as f64
            })
            .collect();
    }
    cur
}

/// `reframer FILE --stab-csv OUT.csv T0 T1 FPS`: the per-frame correction, for checking against footage.
pub fn write_csv(path: &str, out: &str, t0: f64, t1: f64, fps: f64) {
    let imu = match crate::imu::load(path) { Ok(m) => m, Err(e) => return println!("{e}") };
    let Some(cal) = calibration_for(&imu.camera) else { return println!("no calibration for {}", imu.camera) };
    let Some(st) = Stabilizer::build(&imu, &cal) else { return println!("no motion samples") };
    let mut s = String::from("t,m00,m01,m02,m10,m11,m12,m20,m21,m22
");
    let first = (t0 * fps - 1e-6).ceil() as i64;
    let mut k = first;
    while (k as f64) / fps <= t1 {
        let t = k as f64 / fps;
        let m = st.matrix(t);
        s.push_str(&format!("{t:.6},{}
", m.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")));
        k += 1;
    }
    std::fs::write(out, s).expect("write csv");
    println!("wrote {out}");
}
