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
- ML models and runtimes: only from the publisher's official repository (Hugging Face org or
  GitHub releases of the authors), pinned to an exact commit, with SHA-256 recorded in
  `tools/models/<name>/SHA256SUMS` and in the README. Only ONNX or safetensors; never load pickle
  `.pt`/`.pth`. Conversions go through `reframer-rs/tools/export_detector.py` (isolated venv, CPU
  PyTorch), which must verify the ONNX output against the original. Check licences before adding a
  model (no AGPL, non-commercial or research-only weights). Document every model in the README.
- The Rust app (`reframer-rs/`, `ReframerRust.bat`) is where new work happens; its plan is
  `reframer-rs/ROADMAP.md`. The Python pipeline below still does the export.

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
| `rf stitch VID.insv [--preview]` | Insta360 SDK stitch (FlowState and stitch fusion on). `--preview` is a fast 2880x1440 file for marking and autodirect; without it you get native resolution (read from the .insv) in H.265. You can pass the LRV instead and it finds the VID. Output goes to `360/` in the day folder; it won't overwrite an existing stitch without `--force`. |
| `rf stitch PROJECT [--mark M01 ...] [--denoise]` | **the usual way.** Stitches only the marked moments (plus 1 s each side) at native resolution into `360/<VID>_<MARK>.mp4`, one clip per mark, with camera audio. Costs about 8 s plus 17 s per second of footage at 8K, wherever the mark sits in the recording. Records the clip and its time offset on the mark, so autodirect uses it automatically. |
| `rf stitch --sdk-help` | the SDK tool's own flag list |
| `rf build-sdk` | compiles the SDK's `example/main.cc` into `tools/reframer/sdk_build/MediaSDKTest.exe` (needs Visual Studio C++ tools). `rf stitch` only runs this build, never the prebuilt exe in the SDK package. Re-run after updating the SDK. |
| `rf track FILE --start S --end S` | faces, people and dogs over a range, with tracks |
| `rf autodirect PROJECT [--mark M01 ...] [--style angles\|clean\|insta] [--redo]` | turns marks into shots. Default `angles`: per mark, separate full-length clips: `zulu`, `faces` (or `people`), `yours` (if pinned), `scenery`, `wide`, `planet`. No moves or transitions. `insta` bakes in planet intro, whips and push-ins: only when Chance asks for it. |
| `rf export PROJECT` | the whole job after marking: stitch marked moments (8K), make the angles for marks without shots, render new or changed shots. What the app's Export button runs. |
| `rf move PROJECT --shot NAME MOVE [...]` | adds a move to a shot (see Moves) |
| `rf relink PROJECT` | points shots at full-res stitches once they exist (replaces `*_preview`) |
| `rf look FILE --t 41.5 --yaw -120 --pitch -12 --fov 70 [--distance 1]` | one frame, framed exactly as the renderer frames it |
| `rf look PROJECT --shot NAME --t 2.0` | one frame of a shot, 2.0 s after its in point |
| `rf check PROJECT` | validates the project |
| `rf review PROJECT [--shot NAME]` | 6-frame filmstrip per shot in `renders/review/` |
| `rf proxy PROJECT` | low-res copies for the editor and fast scouting |
| `rf edit PROJECT [--t S --yaw Y]` | the desktop app (Qt): plays the LRV in real time as a 360 view (unstabilized preview, lens model in `lens.py`), M marks, P pins, Export. Blocks; run it in the background. `--selftest OUT.png` opens, waits for video, saves a screenshot and quits. `--web` is the older browser editor (shots/keyframes); Chance prefers the desktop app and no browser/JavaScript. |
| `rf render PROJECT [--shot NAME] [--draft]` | final ProRes 422 HQ `.mov` per shot; `--draft` is small H.264 |

## A day's footage, start to finish

Day folders are named `YYYY_MM_DD_<TITLE>` and hold `VID_*.insv` (full quality, huge) plus
`LRV_*.lrv` (the camera's low-res copy of the same recording, same timeline).

1. **Set up.** `rf init DAYFOLDER`.
2. **Marks.** Start `rf edit DAYFOLDER/edit.json` in the background; the app window opens. He
   picks an LRV at the top, watches it in real time, presses M at the start and end of each moment
   worth keeping, writes a note, and can pin what to follow (P). Then Export does steps 3-8 in one
   go (`rf export`); you still check the angles (step 5) when asked. If he asks you to propose marks
   instead: `rf scan` and `rf sheet --every 30` each LRV, then add marks to `edit.json` yourself
   (format below) with a note that says why. He confirms or deletes them in the Marks tab. Marks
   are times only, so they carry over from an LRV to its stitched file.
3. **Stitch the marked moments.** `rf stitch DAYFOLDER/edit.json`. It finds each mark's VID and
   stitches just that range at full resolution. Tell Chance the estimate it prints (about 17 s
   per second of marked footage). Whole-recording stitches (`rf stitch VID_....insv [--preview]`)
   are only for when he wants the entire recording.
4. **Autodirect.** `rf autodirect DAYFOLDER/edit.json` makes the angles (about 5 per mark) so the
   Resolve edit has plenty to cut between. Never bake transitions or moves into shots unless
   Chance explicitly asks (`--style insta`, `rf move`): they make clips hard to reuse. It writes
   shots with `"auto"` set and never touches manual shots. Re-running skips marks that already
   have shots unless you pass `--redo`.
5. **Check your work.** `rf check`, then `rf review` and read every filmstrip. Fix subjects
   drifting out of frame, bad horizons, and pans that are too fast. Use `rf look` to confirm a
   frame, `rf move` for moves, or edit keys directly. Keep curves smooth: fewer keys, `spline`
   ease.
6. **Chance's pass.** He uses Play edit (Shift+Space) to watch the cut, then adjusts. Re-read
   `edit.json` before you change it again, because the editor writes to the same file.
7. **Full resolution.** Per-mark clips are already full resolution. Only if shots sit on
   `*_preview` files: `rf stitch VID_....insv` (full res, the long one; run it when Chance says
   so), then `rf relink`.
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

The SDK lives in `tools/insta360-sdk/windows/` (Linux build later in `/linux`). `rf` finds the
MediaSDK package (the folder whose `bin/` holds `MediaSDK.dll`) anywhere under it. The prebuilt
`MediaSDKTest.exe` that ships in it is not used (Malwarebytes flagged it heuristically). Instead,
`rf build-sdk` compiles the SDK's own `example/main.cc`, unchanged, through `sdk_shim.cc`. The shim
loads `MediaSDK.dll` and its dependencies from the SDK's `bin/` and never copies anything into the
SDK folder. Docs: https://insta360develop.github.io/Insta360-Developer_Docs/en/x/desktop/media/

1. `rf build-sdk`, then `rf doctor` should print our exe and the SDK bin path.
2. `rf stitch --sdk-help`. Compare its flags with `cmd_stitch` in `reframer.py` (`-inputs`,
   `-output`, `-output_size`, `-bitrate`, `-stitch_type`, `-enable_flowstate` /
   `-disable_flowstate`, `-enable_directionlock`, `-enable_stitchfusion`, `-enable_h265_encoder`,
   `-enable_10bit`, `-image_sequence_dir`, `-image_type`, `-export_frame_index`,
   `-model_root_dir`). Fix any that differ, and tell Chance what changed. Checked against
   MediaSDK 3.2.0 (Windows); notes from that check:
   - Leaving out `-output_size` gives 1920x960, so `rf stitch` always passes a size.
   - FlowState is on by default; `-disable_flowstate` is the only way to turn it off.
   - MediaSDKTest exits 0 even when a stitch fails. `rf stitch` reads its `error:` lines and checks
     for the output file instead, and writes to `*.part.mp4` until the stitch succeeds.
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
