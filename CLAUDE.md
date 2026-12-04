# Reframer: editing Chance's Insta360 footage

You direct and edit Chance's Insta360 360 footage (mostly daily runs and his Pomeranian, Zulu).
Chance marks the moments that matter. You turn them into shots: follow faces and Zulu, fit smooth
camera curves, add Insta360-style moves where they help, and render flat 4K ProRes for DaVinci
Resolve. Chance reviews and adjusts in the browser editor.

## Hard rules

- Use reframer for every step with 360 footage: scouting, marking, stitching, framing, checking,
  rendering. Do not hand-roll ffmpeg v360 commands, drive Insta360 Studio's UI, or call the SDK
  any way other than `rf stitch`.
- All Python runs in the reframer venv (below). Never pip install into the system Python.
- Never copy, move, re-encode, modify or delete camera files (`VID_*.insv`, `LRV_*.lrv`, `.insp`),
  the Insta360 SDK in `tools/insta360-sdk/`, or stitched 360 files. Never delete anything without
  Chance confirming in this session.
- Never decode a whole full-resolution `.insv` or 8K file yourself. They can be 100 GB. Scout on
  `.lrv` files and proxies. The only full passes over a `.insv` are `rf stitch` runs, and only for
  recordings that have marks. Tell Chance how long they will take first.
- Stay inside the project folder.

Below, `rf` means `python tools/reframer/reframer.py` (use `py -3` if `python` isn't found).

## Python environment

- First run on a machine: `rf setup`. It creates `tools/reframer/.venv`, installs
  `requirements.txt` into it, downloads the detection models, and runs `rf doctor`.
- After that, run `rf <command>` with any Python. The script re-runs itself with the venv's
  interpreter, so there is nothing to activate.
- Need another package? Add it to `requirements.txt` and run `rf setup` again.
- If `setup` or `doctor` reports a problem, stop and tell Chance exactly what's missing.

## Commands

| Command | What it does |
|---|---|
| `rf init DAYFOLDER` | creates `DAYFOLDER/edit.json` listing the LRVs (to mark) and any stitched files in `360/` |
| `rf probe FILE` | resolution, fps, duration, codec, audio |
| `rf scan FILE` | whole-file pass over loudness and visual change per second (`scan.png`, `scan.csv`, `events.json`, ranked moments). Use on LRVs and proxies. |
| `rf sheet FILE --every 30 [--start S --end S]` | contact sheets. Stitched files get a yaw/pitch grid; LRV/INSV tiles are raw camera views. Fast mode snaps to keyframes; `--every` of 1 s or less, or `--exact`, decodes every frame. |
| `rf stitch VID.insv [--preview]` | Insta360 SDK stitch (FlowState on). `--preview` is a fast 2880x1440 file for marking and autodirect; without it you get full resolution in H.265. Output goes to `360/` in the day folder. |
| `rf stitch --sdk-help` | the SDK tool's own flag list |
| `rf track FILE --start S --end S` | faces, people and dogs over a range, with tracks |
| `rf autodirect PROJECT [--mark M01 ...] [--style clean\|insta] [--redo]` | turns marks into shots: finds the subject, follows it, fits smooth spline keys |
| `rf move PROJECT --shot NAME MOVE [...]` | adds a move to a shot (see Moves) |
| `rf relink PROJECT` | points shots at full-res stitches once they exist (replaces `*_preview`) |
| `rf look FILE --t 41.5 --yaw -120 --pitch -12 --fov 70 [--distance 1]` | one frame, framed exactly as the renderer frames it |
| `rf look PROJECT --shot NAME --t 2.0` | one frame of a shot, 2.0 s after its in point |
| `rf check PROJECT` | validates the project |
| `rf review PROJECT [--shot NAME]` | 6-frame filmstrip per shot in `renders/review/` |
| `rf proxy PROJECT` | low-res copies for the editor and fast scouting |
| `rf edit PROJECT` | the editor at http://127.0.0.1:8360/ (blocks; run it in the background) |
| `rf render PROJECT [--shot NAME] [--draft]` | final ProRes 422 HQ `.mov` per shot; `--draft` is small H.264 |

## A day's footage, start to finish

Day folders are named `YYYY_MM_DD_<TITLE>` and hold `VID_*.insv` (full quality, huge) plus
`LRV_*.lrv` (the camera's low-res copy of the same recording, same timeline).

1. **Set up.** `rf init DAYFOLDER`.
2. **Marks.** Start `rf edit DAYFOLDER/edit.json` in the background and give Chance the URL. He
   picks an LRV in the file menu, presses M at the start and end of each moment worth keeping,
   and writes a note and focus (face, dog, person, point). If he asks you to propose marks
   instead: `rf scan` and `rf sheet --every 30` each LRV, then add marks to `edit.json` yourself
   (format below) with a note that says why. He confirms or deletes them in the Marks tab. Marks
   are times only, so they carry over from an LRV to its stitched file.
3. **Stitch only the recordings that have marks.** `rf stitch VID_....insv --preview` for each one
   (find the VID with the same date, time and clip number as the LRV). Tell Chance the estimate
   first: a preview stitch reads the whole recording.
4. **Autodirect.** `rf autodirect DAYFOLDER/edit.json` (`--style insta` adds a planet intro, whip
   transitions and push-ins on face shots). It writes shots with `"auto"` set and never touches
   manual shots. Re-running skips marks that already have shots unless you pass `--redo`.
5. **Check your work.** `rf check`, then `rf review` and read every filmstrip. Fix subjects
   drifting out of frame, bad horizons, and pans that are too fast. Use `rf look` to confirm a
   frame, `rf move` for moves, or edit keys directly. Keep curves smooth: fewer keys, `spline`
   ease.
6. **Chance's pass.** He uses Play edit (Shift+Space) to watch the cut, then adjusts. Re-read
   `edit.json` before you change it again, because the editor writes to the same file.
7. **Full resolution.** If shots sit on `*_preview` files: `rf stitch VID_....insv` (full res, the
   long one; run it when Chance says so), then `rf relink`.
8. **Render.** `rf render`. Outputs are `renders/NN_name.mov` in list order, which is the edit
   order for Resolve. `--draft` first if he wants a quick watch.
9. **Report.** Shots, total runtime, where the renders are, and what could go once the cut is
   locked (stitched files, `proxies/`, `analysis/`, sheet and scan folders). Ask first.

No SDK on this machine? Fall back to Insta360 Studio. Ask Chance to export each marked range as a
360 video (H.265, highest bitrate, FlowState on, Direction Lock off for runs) named by mark ID into
`360/`. Then make a project with those files and mark each whole file.

## Moves (Insta360 workflows)

`rf move PROJECT --shot NAME <move> [--dur S] [--direction 1|-1] [--angle DEG] [--at S] [--turns N] [--amount X]`

| Move | Look | Use it for |
|---|---|---|
| `planet_in` / `planet_out` | tiny planet unfolding into the shot, or curling up out of it | the opening and the closing shot. Once each, at most. |
| `whip_out` + `whip_in` | fast pan with motion blur across a cut (`whip_between` in autodirect) | energetic cuts between two moving shots. Keep the direction the same across the pair. |
| `barrel_roll` | 360 degree roll around the view axis | one big moment (a jump, a sprint). Rarely. |
| `orbit` | full yaw spin around the scene | showing the whole place at a stop or viewpoint |
| `push_in` / `pull_out` | slow lens tighten or widen | faces, reveals |
| shot `"speed": 4-8` + `"motion_blur": 180` | hyperlapse with natural blur | long running stretches |
| shot `"speed": 0.5` | slow motion | only on 60 fps or faster footage, otherwise frames repeat |
| keys with `"distance": 1, "pitch": -90, "fov": 110-130` | static tiny planet | a stop, a finish line, a title card |

Taste: one or two big moves per minute. Most shots should be clean follows and holds.

## Camera conventions

- `yaw`: degrees, 0 = center of the equirect frame, positive = look right, -180..180. Moves take
  the short way around. A key's `"spin": N` adds N full turns (sign = direction) to the move into
  the next key.
- `pitch`: degrees, positive = look up. Zulu on the ground is usually -10 to -40.
- `roll`: degrees, positive = top of frame tips right. Not wrapped, so 0 to 360 is a full roll.
- `fov`: horizontal field of view, 10-150. 55-75 for a subject, 85-110 wide. Under 50 gets soft.
- `distance`: 0 = normal lens, 1 = tiny planet (stereographic). In between is a fisheye look.
- `ease` (the move from this key to the next): `ease` (accelerate and settle, stops at the key),
  `spline` (one smooth curve through several keys), `linear`, `in` (accelerate, for whip-outs),
  `out` (arrive fast and settle, for whip-ins), `hold` (cut).

## Project file

```json
{
  "source": "360/VID_20261203_074512_00_001.mp4",
  "media": ["LRV_20261203_074512_01_001.lrv"],
  "output": {"width": 3840, "height": 2160, "codec": "prores_hq", "dir": "renders", "fps": 30, "motion_blur": 0},
  "marks": [
    {"id": "M01", "source": "LRV_20261203_074512_01_001.lrv", "start": 1832.5, "end": 1851.0,
     "note": "Zulu chasing the squirrel", "focus": "dog",
     "points": [{"t": 1840.2, "yaw": -95, "pitch": -30}]}
  ],
  "shots": [
    {"name": "M01_dog", "in": 1834.0, "out": 1839.5, "speed": 1, "motion_blur": 180,
     "note": "auto from M01", "auto": {"mark": "M01", "subject": "dog"},
     "keyframes": [
       {"t": 0.0, "yaw": -95, "pitch": -28, "roll": 0, "fov": 70, "distance": 0, "ease": "spline"},
       {"t": 5.5, "yaw": -150, "pitch": -24, "roll": 0, "fov": 70, "distance": 0, "ease": "spline"}
     ]}
  ]
}
```

- Paths are relative to the JSON file or absolute. `in`/`out`/mark times are seconds in that file.
  Keyframe `t` is seconds from the shot's `in`, in source time (unaffected by `speed`).
- Mark `focus`: `auto` (reads the note: "Zulu", "dog" means dog; "face", "me", "talking" means face),
  `face`, `dog`, `person`, `point` (follow the focus points), `none` (scenic, no subject).
- Focus `points` pin the subject at given times and win over detection.
- `output.fps` defaults to the source frame rate. `motion_blur` is a shutter angle (180 is
  natural; 0 is off) and can be set per shot.
- Speed changes drop the camera audio. Music goes on in Resolve.
- Names: letters, digits, `_` and `-`. List order is edit order.
- Vertical for Shorts: output 2160x3840 and fov about 45-60.

## Directing

- 2 to 6 s per shot, one clear subject, one idea. Vary framing across the edit.
- Autodirect frames faces in the upper third and Zulu slightly low with room ahead of him, and
  leads moving subjects a little. If it picked the wrong subject, set the mark's focus or add a
  focus point, then `rf autodirect --mark M01 --redo`.
- Pans faster than about 60 degrees per second read as whips. Use them on purpose.
- Avoid the nadir (pitch below about -60 shows the stick and his hand), except in tiny planets.

## Insta360 SDK bring-up (first time it's present)

The SDK lives in `tools/insta360-sdk/windows/` (Linux build later in `/linux`). `rf stitch` finds
`MediaSDKTest(.exe)` anywhere under it and runs it from its own folder so its DLLs load. Docs:
https://insta360develop.github.io/Insta360-Developer_Docs/en/x/desktop/media/

1. `rf doctor` should print the SDK path.
2. `rf stitch --sdk-help`. Compare its flags with `cmd_stitch` in `reframer.py` (`-inputs`,
   `-output`, `-output_size`, `-bitrate`, `-stitch_type`, `-enable_flowstate`,
   `-enable_directionlock`, `-enable_h265_encoder`, `-image_sequence_dir`, `-image_type`,
   `-export_frame_index`, `-model_root_dir`). Fix any that differ, and tell Chance what changed.
3. Stitch a short recording with `--preview`. Check that it's 2:1, that its duration matches the
   LRV, and that FlowState is on (`rf sheet` it).
4. Try `--frames 10-12` on the same file. Report how the frames are named and whether they're
   stitched and stabilized. If that works, it's a way to stitch only marked ranges at full
   resolution without stitching whole recordings.
5. Check the timing: `rf sheet` the LRV and the stitch over the same few seconds and confirm the
   same moments line up.

## Big files: what costs what

- `render` seeks straight to each shot's in point and decodes only the shot. Source size doesn't
  matter; total shot length does.
- `autodirect` and `track` decode only the marked ranges, from the proxy when one exists.
- `scan`, `proxy`, `stitch` and `sheet` without `--start/--end` read whole files. Fine on LRVs and
  previews; long on 100 GB recordings.
- Disk: ProRes 422 HQ 4K30 renders take about 5.3 GB per minute.
- Rendering uses OpenGL through moderngl. Without it, renders fall back to ffmpeg v360 on the CPU,
  which is slow and can't do tiny planet, speed or motion blur. Tell Chance if that happens.
- Environment overrides: `REFRAMER_FFMPEG`, `REFRAMER_FFPROBE`, `REFRAMER_HWACCEL` (default
  `auto`; `none` forces software decoding), `REFRAMER_SDK` (SDK folder).
