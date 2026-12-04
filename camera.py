"""Camera math shared by every part of the reframer.

Conventions (verified against ffmpeg's v360 filter to within 0.05 degrees):
  yaw   degrees, 0 = center of the equirect frame, positive = look right
  pitch degrees, positive = look up
  roll  degrees, positive = top of the frame tips to the right
  fov   horizontal field of view of the output frame, degrees
  distance  0 = normal lens (rectilinear), 1 = tiny planet / stereographic. The virtual camera
            backs away from the sphere's center along its view axis by this much.

World direction for an output pixel:
  dir = (nx * tan(hfov/2), ny * tan(vfov/2), 1)       nx right, ny up, both in [-1, 1]
  p   = point where the ray from (0, 0, -distance) along dir leaves the unit sphere
        (distance 0 gives p = dir / |dir|, the plain rectilinear case)
  d_world = Ry(yaw) @ Rx(pitch) @ Rz(roll) @ p
  lon = atan2(x, z), lat = atan2(y, hypot(x, z))
  u = 0.5 + lon / 360deg, v = 0.5 - lat / 180deg       (0..1 across the equirect image)

editor/camera.js mirrors this file line for line. Change both or neither.
"""
import math

FIELDS = ("yaw", "pitch", "roll", "fov", "distance")
DEFAULT = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "fov": 90.0, "distance": 0.0}
EASES = ("ease", "linear", "hold", "spline", "in", "out")
FOV_MIN, FOV_MAX = 10.0, 150.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def vfov_from_hfov(hfov, width, height):
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * height / width))


def dfov_from_hfov(hfov, width, height):
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * math.hypot(width, height) / width))


def prepare(keyframes):
    """Sort by time, fill defaults, and unwrap yaw so every move takes the short way around.
    A key's "spin" adds that many extra full turns (sign = direction) to the move into the next key."""
    ks = sorted(keyframes or [], key=lambda k: float(k["t"]))
    out, prev, spin = [], None, 0.0
    for k in ks:
        d = dict(DEFAULT)
        d["ease"] = "ease"
        d["spin"] = 0
        d.update(k)
        d["t"] = float(d["t"])
        for f in FIELDS:
            d[f] = float(d[f])
        if d["ease"] not in EASES:
            raise ValueError(f"unknown ease '{d['ease']}' (use one of {EASES})")
        if prev is not None:
            d["yaw"] = prev + wrap180(d["yaw"] - prev) + 360.0 * spin
        prev, spin = d["yaw"], float(d["spin"])
        out.append(d)
    return out


def _smoothstep(s):
    return s * s * (3.0 - 2.0 * s)


def _hermite(p1, p2, m1, m2, h, s):
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p1 + (s3 - 2 * s2 + s) * h * m1
            + (-2 * s3 + 3 * s2) * p2 + (s3 - s2) * h * m2)


def _tangent(ks, i, f):
    """Per-second slope at key i for spline segments. Zero at the ends so moves start and stop gently."""
    if i <= 0 or i >= len(ks) - 1:
        return 0.0
    dt = ks[i + 1]["t"] - ks[i - 1]["t"]
    return 0.0 if dt <= 0 else (ks[i + 1][f] - ks[i - 1][f]) / dt


def sample(ks, t):
    """Camera at time t (seconds, relative to the shot's in point). ks must come from prepare()."""
    if not ks:
        return dict(DEFAULT)
    if t <= ks[0]["t"]:
        v = {f: ks[0][f] for f in FIELDS}
    elif t >= ks[-1]["t"]:
        v = {f: ks[-1][f] for f in FIELDS}
    else:
        i = 0
        while ks[i + 1]["t"] <= t:
            i += 1
        a, b = ks[i], ks[i + 1]
        h = b["t"] - a["t"]
        s = (t - a["t"]) / h if h > 0 else 1.0
        kind = a["ease"]
        if kind == "spline":
            v = {f: _hermite(a[f], b[f], _tangent(ks, i, f), _tangent(ks, i + 1, f), h, s) for f in FIELDS}
        else:
            if kind == "linear":
                e = s
            elif kind == "hold":
                e = 0.0
            elif kind == "in":       # accelerate into the next key (whip out of a shot)
                e = s * s * s
            elif kind == "out":      # arrive fast and settle (whip into a shot)
                e = 1.0 - (1.0 - s) ** 3
            else:
                e = _smoothstep(s)
            v = {f: a[f] + (b[f] - a[f]) * e for f in FIELDS}
    v["yaw"] = wrap180(v["yaw"])
    v["pitch"] = max(-90.0, min(90.0, v["pitch"]))
    v["fov"] = max(FOV_MIN, min(FOV_MAX, v["fov"]))
    v["distance"] = max(0.0, min(1.0, v["distance"]))
    return v


def sphere_point(dx, dy, dz, distance):
    """Where the ray from (0, 0, -distance) along (dx, dy, dz) leaves the unit sphere."""
    if distance <= 0:
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        return dx / n, dy / n, dz / n
    a = dx * dx + dy * dy + dz * dz
    b = 2.0 * (-distance) * dz
    c = distance * distance - 1.0
    s = (-b + math.sqrt(max(0.0, b * b - 4 * a * c))) / (2 * a)
    return s * dx, s * dy, -distance + s * dz


def pixel_to_lonlat(cam, aspect_wh, nx, ny):
    """Output pixel (nx right, ny up, in [-1, 1]) -> (lon, lat) degrees on the source."""
    r = rotation(cam["yaw"], cam["pitch"], cam["roll"])
    th = math.tan(math.radians(cam["fov"]) / 2)
    p = sphere_point(nx * th, ny * th / aspect_wh, 1.0, cam.get("distance", 0.0))
    w = [r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] for i in range(3)]
    return math.degrees(math.atan2(w[0], w[2])), math.degrees(math.atan2(w[1], math.hypot(w[0], w[2])))


def rotation(yaw, pitch, roll):
    """Row-major 3x3 matrix R with d_world = R @ d_cam."""
    y, p, r = (math.radians(x) for x in (yaw, pitch, roll))
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    rx = [[1, 0, 0], [0, cp, sp], [0, -sp, cp]]
    rz = [[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]]

    def mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    return mul(ry, mul(rx, rz))
