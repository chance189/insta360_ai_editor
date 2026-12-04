"""Insta360-style camera moves, applied to a shot's keyframes.

Every function takes a shot dict and edits its "keyframes" in place, sampling the existing path so the
move blends into whatever the shot already does. Times are seconds from the shot's in point.
"""
import camera

MOVES = ("planet_in", "planet_out", "whip_in", "whip_out", "barrel_roll", "orbit", "push_in", "pull_out")
PLANET = {"pitch": -90.0, "fov": 125.0, "distance": 1.0, "roll": 0.0}


def _dur(shot):
    return float(shot["out"]) - float(shot["in"])


def _cam_at(keys, t):
    c = camera.sample(camera.prepare(keys), t)
    return {k: round(float(c[k]), 3) for k in camera.FIELDS}


def _key(t, cam, ease="spline", **extra):
    k = {"t": round(float(t), 3)}
    k.update({f: round(float(cam[f]), 3) for f in camera.FIELDS})
    k["ease"] = ease
    k.update(extra)
    return k


def _keys(shot):
    ks = shot.get("keyframes") or []
    if not ks:
        ks = [_key(0.0, camera.DEFAULT, "ease")]
    return sorted(ks, key=lambda k: k["t"])


def planet_in(shot, dur=1.6, **_):
    """Open on a tiny planet looking straight down, then unfold into the shot."""
    ks = _keys(shot)
    dur = min(dur, _dur(shot) * 0.6)
    land = _cam_at(ks, dur)
    rest = [k for k in ks if k["t"] > dur + 1e-3]
    start = dict(land, **PLANET)
    start["yaw"] = land["yaw"] - 90.0
    shot["keyframes"] = [_key(0.0, start, "ease"), _key(dur, land, rest[0].get("ease", "spline") if rest else "ease")] + rest


def planet_out(shot, dur=1.6, **_):
    """Finish by curling the view up into a tiny planet."""
    ks = _keys(shot)
    end = _dur(shot)
    dur = min(dur, end * 0.6)
    leave = _cam_at(ks, end - dur)
    keep = [k for k in ks if k["t"] < end - dur - 1e-3]
    fin = dict(leave, **PLANET)
    fin["yaw"] = leave["yaw"] + 90.0
    shot["keyframes"] = keep + [_key(end - dur, leave, "ease"), _key(end, fin, "ease")]


def whip_out(shot, dur=0.3, direction=1, angle=100.0, **_):
    """Accelerate into a fast pan at the end of the shot (pair with whip_in on the next shot)."""
    ks = _keys(shot)
    end = _dur(shot)
    dur = min(dur, end * 0.5)
    a = _cam_at(ks, end - dur)
    keep = [k for k in ks if k["t"] < end - dur - 1e-3]
    b = dict(a, yaw=a["yaw"] + direction * angle)
    shot["keyframes"] = keep + [_key(end - dur, a, "in"), _key(end, b, "ease")]
    shot["motion_blur"] = max(float(shot.get("motion_blur", 0)), 180.0)


def whip_in(shot, dur=0.3, direction=1, angle=100.0, **_):
    """Arrive in the shot out of a fast pan that settles on the subject."""
    ks = _keys(shot)
    dur = min(dur, _dur(shot) * 0.5)
    b = _cam_at(ks, dur)
    rest = [k for k in ks if k["t"] > dur + 1e-3]
    a = dict(b, yaw=b["yaw"] - direction * angle)
    shot["keyframes"] = [_key(0.0, a, "out"), _key(dur, b, rest[0].get("ease", "spline") if rest else "ease")] + rest
    shot["motion_blur"] = max(float(shot.get("motion_blur", 0)), 180.0)


def barrel_roll(shot, at=None, dur=1.0, direction=1, **_):
    """Full 360 roll around the view axis, centered on `at`."""
    ks = _keys(shot)
    total = _dur(shot)
    at = total / 2 if at is None else at
    t0, t1 = max(0.0, at - dur / 2), min(total, at + dur / 2)
    c0, c1 = _cam_at(ks, t0), _cam_at(ks, t1)
    c1["roll"] += 360.0 * direction
    out = []
    for k in ks:
        if k["t"] < t0 - 1e-3:
            out.append(k)
        elif k["t"] > t1 + 1e-3:
            k = dict(k, roll=float(k.get("roll", 0)) + 360.0 * direction)
            out.append(k)
    shot["keyframes"] = sorted(out + [_key(t0, c0, "ease"), _key(t1, c1, "spline")], key=lambda k: k["t"])
    shot["motion_blur"] = max(float(shot.get("motion_blur", 0)), 120.0)


def orbit(shot, at=None, dur=2.0, direction=1, turns=1, **_):
    """Spin the view all the way around (yaw), e.g. to show the whole scene mid-shot."""
    ks = _keys(shot)
    total = _dur(shot)
    at = total / 2 if at is None else at
    t0, t1 = max(0.0, at - dur / 2), min(total, at + dur / 2)
    c0, c1 = _cam_at(ks, t0), _cam_at(ks, t1)
    out = [k for k in ks if k["t"] < t0 - 1e-3 or k["t"] > t1 + 1e-3]
    shot["keyframes"] = sorted(out + [_key(t0, c0, "ease", spin=int(turns) * (1 if direction > 0 else -1)),
                                      _key(t1, c1, "spline")], key=lambda k: k["t"])
    shot["motion_blur"] = max(float(shot.get("motion_blur", 0)), 120.0)


def _fov_ramp(shot, factor):
    ks = _keys(shot)
    end = _dur(shot)
    if ks[-1]["t"] < end - 1e-3:
        ks.append(_key(end, _cam_at(ks, end), "ease"))
    for k in ks:
        f = 1.0 + (factor - 1.0) * (k["t"] / end if end > 0 else 1.0)
        k["fov"] = round(max(camera.FOV_MIN, min(camera.FOV_MAX, float(k.get("fov", 90)) * f)), 2)
    shot["keyframes"] = ks


def push_in(shot, amount=0.8, **_):
    """Slowly tighten the lens over the shot (fov x amount by the end)."""
    _fov_ramp(shot, amount)


def pull_out(shot, amount=1.25, **_):
    _fov_ramp(shot, amount)


def apply(shot, move, **kw):
    if move not in MOVES:
        raise ValueError(f"unknown move '{move}'. moves: {', '.join(MOVES)}")
    globals()[move](shot, **{k: v for k, v in kw.items() if v is not None})


def whip_between(a, b, direction=1, dur=0.3, angle=100.0):
    whip_out(a, dur=dur, direction=direction, angle=angle)
    whip_in(b, dur=dur, direction=direction, angle=angle)
