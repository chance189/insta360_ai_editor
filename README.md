# Reframer

Edit Insta360 360 footage without the tedious part. Watch a recording in real time, find the
moments worth keeping (highlights, people, animals), and turn them into flat 4K clips with several
camera angles each, ready for DaVinci Resolve.

There are two parts right now:

- **The Reframer app** (`reframer-rs/`, Rust + Qt): live, stabilized playback of the full-quality
  `.insv`, highlight detection, people and animal detection with face recognition. This is where
  new work happens.
- **The export pipeline** (`tools/reframer/`, Python): stitches the marked seconds with the
  Insta360 SDK, makes the AI angles and renders the 4K files. It will move into the app
  (see `reframer-rs/ROADMAP.md`).

## The Reframer app (`reframer-rs/`)

Double-click **`ReframerRust.bat`** (or drag a `.insv`/`.lrv` onto it). It builds the app the
first time.

| Do | How |
|---|---|
| Play / pause | Space |
| Step | ← / → one frame, Shift+← / → one second, or the −1 s / +1 s buttons |
| Look around | drag the picture; mouse wheel zooms |
| Level the view | Level |
| Compare with the raw camera | Stabilize (on by default) |
| Find scenery worth a look | Highlights tab → Find highlights (about 40 s for 30 min) |
| Find people and animals | People and animals tab → Find people & animals (about 4 min for 30 min) |
| Show events with the regulars | Show regulars (hidden by default) |
| Jump to an event | click it in the list; coloured markers on the timeline show where they are |

What it does under the hood:

- **Playback.** Both 8K lenses of the `.insv` are decoded on the NVIDIA GPU (NVDEC), downscaled
  to 1920 px per lens on the GPU, and drawn as a live 360 view by a shader, at 30 fps on an
  RTX 3090. The LRV plays too if there's no `.insv`.
- **Stabilization.** From the camera's own ~1 kHz gyro and accelerometer, read with Gyroflow's
  `telemetry-parser`. The horizon is kept level and the view follows the direction of travel,
  smoothed. Checked against Insta360's own FlowState: within 1.3-2.2°. The axis mapping and timing
  for the X6 were measured from footage, not guessed (details in `reframer-rs/ROADMAP.md`).
- **Highlights.** SigLIP 2 compares six views of every LRV keyframe (one per 2 s) with short
  descriptions (bridge or boardwalk, water, low sun, open field, woods trail, street) and also
  flags moments that look different from the minute before.
- **People and animals.** RF-DETR finds people and animals in six views at one frame per second;
  detections are linked over time on the sphere so one person is one event. For people close
  enough, YuNet finds the face and SFace makes an identity signature, which is compared with the
  photos in `people/` so the regulars can be hidden. A dog that rides along in the same spot all
  the time (Zulu in the stroller) is recognised as the pet and hidden too; when he's loose, he's an
  event.

Results are cached next to the recording in `analysis/`, so reopening a recording is instant.

### Hiding the regulars (face recognition)

Put a few clear, front-facing photos of each regular in `people/<name>/`, for example
`people/Chance/1.jpg` and `people/Dad/1.jpg` (JPEG, PNG or iPhone HEIC; 3-5 photos each,
different lighting helps). HEIC photos are decoded with the bundled FFmpeg into `people/.cache/`;
the originals are never changed. Photos may include other people or pets: in each photo the app
uses the face that matches that person's other photos, and lists any photo it couldn't use.

Faces are first checked in the LRV during the scan. Afterwards, for each person track, up to 5 of
its best sightings near a keyframe are checked again in the full-quality `.insv` (about 4x the
detail; one frame of one lens per check, about 1 minute per 30 minutes of footage). A person counts
as a regular when at least a third of their faces are confident matches (similarity >= 0.363 and
at least 0.05 above the next enrolled person). `REFRAMER_DEBUG_FULLFACES=<folder>` saves every
full-quality face crop named with its scores, for checking by eye.

Learning from the footage: the clearest face matches in each recording (similarity >= 0.45 and
0.10 clear of the next person, up to 8 per person, 30 s apart) are saved to
`people/.learned/<name>/` and used like photos from then on. They add the angles photos lack: from
below, sunglasses, outdoor light. Delete any that are wrong.

Recognising regulars when no face is visible: every sighting at least 8 degrees tall (4 for animals)
gets an appearance signature from SigLIP 2 (the highlights model; no extra model). Tracks their
face confirmed give each regular's look on the day (clothes, build). Another track counts as that
person when its average look is >= 0.94 similar and 0.02 clear of the other regulars, or as
"Chance or Dad" when it's close to both. A track can't be someone seen elsewhere at the same moment.
Whoever is seen right behind the pet riding along is "Pushing the stroller".

The pet: name it in `people/pets.txt` (one line, e.g. `Zulu`). The pet riding in the stroller is
found by where dog detections pile up; other dog tracks that look like it (>= 0.88, references
grown from confident matches) get its name, unless the pet is seen elsewhere at the same moment.
`REFRAMER_DEBUG_LOOKS=<folder>` saves a crop of every decided track with its score. The folder name is the label. Then run Find people & animals again; it notices new or
changed photos by itself.

The photos and the face signatures made from them (`people/.faces.json`) stay on this computer:
`people/` is gitignored and nothing is uploaded anywhere.

### Setup (Windows)

You need Rust (`winget install Rustlang.Rustup`), Visual Studio 2022 with the C++ workload, LLVM
(`winget install LLVM.LLVM`) and an NVIDIA GPU. Everything else lives in `tools/` (gitignored) and
is downloaded from the official sources below; `reframer-rs/.cargo/config.toml` points the build at
it, so nothing system-wide changes.

| Dependency | Version | Official source | Notes |
|---|---|---|---|
| Qt | 6.8.3 (MSVC 2022 x64) + Multimedia, ShaderTools, Qt5Compat, ImageFormats | Qt's mirrors via `aqtinstall`: `aqt install-qt windows desktop 6.8.3 win64_msvc2022_64 -O tools/qt -m qtmultimedia qtshadertools qt5compat qtimageformats` | LGPL-3 |
| FFmpeg (shared, with headers and import libs) | 9.1 | [FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases/tag/latest) `ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip`, unzipped to `tools/ffmpeg-shared/` | SHA-256 checked against GitHub's published digest. GPL build (includes NVDEC/NVENC) |
| ONNX Runtime with DirectML | 1.24.4 | NuGet `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 → `runtimes/win-x64/native/*.dll` in `tools/onnxruntime/` | Microsoft-signed DLLs (checked). 1.24 is Microsoft's last DirectML build, hence `ort` 2.0.0-rc.12 |
| DirectML | 1.15.4 | NuGet `Microsoft.AI.DirectML` 1.15.4 → `bin/x64-win/DirectML.dll` in `tools/onnxruntime/` | Microsoft-signed |

### Models

All models come from the publisher's own repository, pinned to an exact commit, and are checked
against these SHA-256 hashes (also in each model folder's `SHA256SUMS` and, for the files the app
loads, in the code, which refuses a file that doesn't match). They live in `tools/models/`
(gitignored).

| Job | Model | Official source (pinned commit) | Licence | Files and SHA-256 |
|---|---|---|---|---|
| Highlights | SigLIP 2 base, patch16, 224 px (Google) | [`onnx-community/siglip2-base-patch16-224-ONNX`](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) @ `ba1f3b08` (Hugging Face's ONNX conversion of [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224)) | Apache-2.0 | `vision_model.onnx` `c0573e3f…bcad`, `text_model.onnx` `baf12d94…6293`, `tokenizer.json` `cb9140fa…8322` |
| People and animals | RF-DETR Small (Roboflow) | [`Roboflow/rf-detr-small`](https://huggingface.co/Roboflow/rf-detr-small) @ `3bdc4650` | Apache-2.0 | `model.safetensors` `2bfab2fa…5a1d` → our `model.onnx` `93abc130…56de` |
| (fallback, faster) | D-FINE Small (USTC) | [`ustc-community/dfine-small-coco`](https://huggingface.co/ustc-community/dfine-small-coco) @ `f79e65b5` | Apache-2.0 | `model.safetensors` `a144baff…d18f` → our `model.onnx` `3bf23937…00b4` |
| Faces | YuNet 2023mar (OpenCV) | [`opencv/face_detection_yunet`](https://huggingface.co/opencv/face_detection_yunet) @ `3cc26e7f` | MIT (LICENSE in repo) | `face_detection_yunet_2023mar.onnx` `8f2383e4…2fa4` |
| Face identity | SFace 2021dec (OpenCV) | [`opencv/face_recognition_sface`](https://huggingface.co/opencv/face_recognition_sface) @ `3d708243` | Apache-2.0 (LICENSE in repo) | `face_recognition_sface_2021dec.onnx` `0ba9fbfa…4e79` |

Full hashes are in `tools/models/*/SHA256SUMS`; the app's pinned hashes are in
`reframer-rs/app/src/highlights.rs`.

**Why these.** Chosen for licence (permissive, usable in an open-source app), speed on the GPU and
how they did on real footage. RF-DETR was benchmarked against D-FINE Small and Medium on seven
moments of a 30-minute run: all three found a small far-away runner, but D-FINE boxed the whole
stroller as a person, called the dog a sheep or a cat, and saw a cat and birds on an empty bridge;
RF-DETR didn't. Left out on purpose: Ultralytics YOLO/YOLOE (AGPL-3.0), DEIMv2's larger models
(built on Meta's DINOv3, which has its own licence), Apple MobileCLIP2 (research-only licence),
InsightFace's face models (non-commercial).

**Safety rules for model files.** Only ONNX or safetensors (plain data) are loaded; never pickle
`.pt`/`.pth` files, which can run code when loaded. Downloads only from the publisher's own
repository, pinned to a commit, with checksums. No custom ONNX operators.

**Converting the detectors.** RF-DETR and D-FINE are published as safetensors, not ONNX, so they
are converted once with `reframer-rs/tools/export_detector.py` in an isolated venv with CPU-only
PyTorch (instructions at the top of the script). The script only loads safetensors, exports with
PyTorch's `torch.export`-based exporter, makes three DirectML compatibility changes (clears
`Reshape` `allowzero`, folds constant subgraphs, fixed batch of 1), and then **checks the ONNX
model against the original PyTorch model** on a real frame (largest logit difference ≤ 1e-2, box
difference ≤ 1e-3, same top detections); it refuses to write a model that differs. Re-running it
can produce a file with a different hash; what's guaranteed is that its outputs match the original
model.

To fetch a model at the pinned commit (example):

```
curl -L -o tools/models/rf-detr-small/source/model.safetensors ^
  https://huggingface.co/Roboflow/rf-detr-small/resolve/3bdc465063270f99769da5a1b4c00c68bd2d439d/model.safetensors
```

(plus `config.json` and `preprocessor_config.json` from the same commit), then run the export
script on `tools/models/rf-detr-small`.

### Command-line checks

`reframer-rs\target\release\reframer.exe FILE` with:

| Flag | What it does |
|---|---|
| `--highlights` | run the highlight scan and print the events |
| `--people` | run the people and animal pass and print the events |
| `--imu`, `--imu-scan T0 T1 STEP`, `--imu-csv OUT T0 T1` | what motion data the file holds |
| `--stab-csv OUT T0 T1 FPS` | the stabilizer's per-frame correction |
| `--t S --yaw Y --pitch P --fov F --selftest OUT.png [--play SECONDS]` | open, jump, screenshot, play, screenshot, quit |

Diagnostics: `REFRAMER_SCAN_LIMIT=SECONDS` stops a scan early; `REFRAMER_DEBUG_FACES=DIR` saves
the head views the face detector sees.

### Licences

Reframer's own licence isn't decided yet. What it builds on: Qt (LGPL-3, linked dynamically),
FFmpeg (the build used is GPL), ONNX Runtime and DirectML (MIT, Microsoft), `telemetry-parser`
(MIT or Apache-2.0), and the models above (Apache-2.0 and MIT). The Insta360 SDK is proprietary and
never part of this repository; each user downloads it from Insta360.

## The export pipeline (`tools/reframer/`, Python)

Keyframed 360 to flat reframing, built so Claude Code directs and you adjust. Output is one 4K
file per angle, ready to drop into Resolve.

```
LRV files ──you mark (M) in the editor──▶ edit.json marks
                                              │
     rf stitch edit.json (Insta360 SDK) ──────┤  only the marked seconds, at 8K
                                              ▼
   rf autodirect: ~5 angles per mark (Zulu, faces/people, scenery, wide, tiny planet)
                                              │
                   rf render / rf export  ──▶  renders/NN_name.mp4 ──▶ Resolve
```

### Setup (Windows, once)

1. The code lives in `tools/reframer/`. Unzip the Insta360 MediaSDK into
   `tools/insta360-sdk/windows/` (gitignored). The prebuilt `MediaSDKTest.exe` in the SDK is never
   run: `reframer.py build-sdk` compiles it from the SDK's own source (needs Visual Studio 2022
   with the C++ workload). Day folders with footage go in `media/` (gitignored).
2. Install Python 3.10+ and ffmpeg 6+ (`winget install Gyan.FFmpeg`).
3. `python tools/reframer/reframer.py setup`, then `python tools/reframer/reframer.py build-sdk`

Setup makes a venv at `tools/reframer/.venv`, installs the dependencies there, downloads the face
and object detection models (YuNet and NanoDet from the OpenCV model zoo), and prints a machine
check: ffmpeg, NVIDIA proxy path, OpenGL renderer, SDK location. Re-check any time with
`reframer.py doctor`.

Keep the `LRV_*.lrv` files when you offload cards: they're used for scouting and detection instead
of the full-size files.

### Using it

In Claude Code, from the project folder:

> Set up 2026_12_03_RUN and open the editor so I can mark it.

Mark the good parts, then:

> Export what I marked.

`rf export` stitches the marked seconds at full resolution, makes the angles (Zulu, faces or
people, scenery, wide, tiny planet; no transitions unless you ask) and renders them. `Reframer.bat`
opens the older Python desktop app for marking.

### Files

- `reframer.py`: command-line tool (setup, init, scan, sheets, stitch, autodirect, moves, render, export)
- `camera.py`, `editor/camera.js`: camera math, kept identical between preview and render
- `gpu_render.py`: OpenGL renderer (bicubic from the YUV planes, tiny planet, motion blur, 16-bit out)
- `track.py`: face, person and dog detection on perspective views, tracking, spline key fitting
- `lens.py`: dual-fisheye lens model for the LRV preview
- `moves.py`: planet in/out, whips, barrel roll, orbit, push in/out
- `viewer.py`: Python desktop app (Qt) for marking; `editor_server.py`, `editor/`: older browser editor
- `sdk_shim.cc`: wrapper for building the SDK's stitcher from source
- `CLAUDE.md`: the procedure Claude Code follows
