// Mirror of camera.py. Same conventions, same interpolation. Change both or neither.
(function (root) {
  const FIELDS = ["yaw", "pitch", "roll", "fov", "distance"];
  const DEFAULT = { yaw: 0, pitch: 0, roll: 0, fov: 90, distance: 0 };
  const EASES = ["ease", "linear", "hold", "spline", "in", "out"];
  const FOV_MIN = 10, FOV_MAX = 150;
  const D2R = Math.PI / 180, R2D = 180 / Math.PI;

  function wrap180(a) { return ((((a + 180) % 360) + 360) % 360) - 180; }

  function vfovFromHfov(h, w, hgt) { return 2 * Math.atan(Math.tan(h * D2R / 2) * hgt / w) * R2D; }

  function prepare(keyframes) {
    const ks = (keyframes || []).slice().sort((a, b) => a.t - b.t);
    const out = []; let prev = null, spin = 0;
    for (const k of ks) {
      const d = Object.assign({}, DEFAULT, { ease: "ease", spin: 0 }, k);
      d.t = +d.t; for (const f of FIELDS) d[f] = +d[f];
      if (!EASES.includes(d.ease)) d.ease = "ease";
      if (prev !== null) d.yaw = prev + wrap180(d.yaw - prev) + 360 * spin;
      prev = d.yaw; spin = +d.spin || 0; out.push(d);
    }
    return out;
  }

  const smoothstep = (s) => s * s * (3 - 2 * s);
  function hermite(p1, p2, m1, m2, h, s) {
    const s2 = s * s, s3 = s2 * s;
    return (2 * s3 - 3 * s2 + 1) * p1 + (s3 - 2 * s2 + s) * h * m1 + (-2 * s3 + 3 * s2) * p2 + (s3 - s2) * h * m2;
  }
  function tangent(ks, i, f) {
    if (i <= 0 || i >= ks.length - 1) return 0;
    const dt = ks[i + 1].t - ks[i - 1].t;
    return dt <= 0 ? 0 : (ks[i + 1][f] - ks[i - 1][f]) / dt;
  }

  function sample(ks, t) {
    if (!ks.length) return Object.assign({}, DEFAULT);
    let v = {};
    if (t <= ks[0].t) { for (const f of FIELDS) v[f] = ks[0][f]; }
    else if (t >= ks[ks.length - 1].t) { for (const f of FIELDS) v[f] = ks[ks.length - 1][f]; }
    else {
      let i = 0; while (ks[i + 1].t <= t) i++;
      const a = ks[i], b = ks[i + 1], h = b.t - a.t, s = h > 0 ? (t - a.t) / h : 1;
      if (a.ease === "spline") {
        for (const f of FIELDS) v[f] = hermite(a[f], b[f], tangent(ks, i, f), tangent(ks, i + 1, f), h, s);
      } else {
        const e = a.ease === "linear" ? s : a.ease === "hold" ? 0 : a.ease === "in" ? s * s * s
          : a.ease === "out" ? 1 - Math.pow(1 - s, 3) : smoothstep(s);
        for (const f of FIELDS) v[f] = a[f] + (b[f] - a[f]) * e;
      }
    }
    v.yaw = wrap180(v.yaw);
    v.pitch = Math.max(-90, Math.min(90, v.pitch));
    v.fov = Math.max(FOV_MIN, Math.min(FOV_MAX, v.fov));
    v.distance = Math.max(0, Math.min(1, v.distance));
    return v;
  }

  function spherePoint(dx, dy, dz, dist) {
    if (dist <= 0) { const n = Math.hypot(dx, dy, dz); return [dx / n, dy / n, dz / n]; }
    const a = dx * dx + dy * dy + dz * dz, b = -2 * dist * dz, c = dist * dist - 1;
    const s = (-b + Math.sqrt(Math.max(0, b * b - 4 * a * c))) / (2 * a);
    return [s * dx, s * dy, -dist + s * dz];
  }

  // Row-major R with d_world = R * d_cam
  function rotation(yaw, pitch, roll) {
    const y = yaw * D2R, p = pitch * D2R, r = roll * D2R;
    const cy = Math.cos(y), sy = Math.sin(y), cp = Math.cos(p), sp = Math.sin(p), cr = Math.cos(r), sr = Math.sin(r);
    const ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]];
    const rx = [[1, 0, 0], [0, cp, sp], [0, -sp, cp]];
    const rz = [[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]];
    const mul = (a, b) => a.map((row, i) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
    return mul(ry, mul(rx, rz));
  }

  // nx, ny in [-1, 1], ny up. Returns {lon, lat} in degrees.
  function pixelToLonLat(cam, aspectWH, nx, ny) {
    const R = rotation(cam.yaw, cam.pitch, cam.roll);
    const th = Math.tan(cam.fov * D2R / 2), tv = th / aspectWH;
    const d = spherePoint(nx * th, ny * tv, 1, cam.distance || 0);
    const w = [0, 1, 2].map((i) => R[i][0] * d[0] + R[i][1] * d[1] + R[i][2] * d[2]);
    return { lon: Math.atan2(w[0], w[2]) * R2D, lat: Math.atan2(w[1], Math.hypot(w[0], w[2])) * R2D };
  }

  const api = { FIELDS, DEFAULT, EASES, FOV_MIN, FOV_MAX, wrap180, vfovFromHfov, prepare, sample, rotation, spherePoint, pixelToLonLat };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Cam = api;
})(typeof window !== "undefined" ? window : globalThis);
