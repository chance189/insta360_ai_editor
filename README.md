# Reframer

Keyframed 360 to flat reframing for Insta360 footage, built so Claude Code directs and you adjust
in a browser editor. Output is ProRes 422 HQ per shot, ready to drop into Resolve.

```
LRV files ──you mark (M) in the editor──▶ edit.json marks
                                              │
           rf stitch VID.insv (Insta360 SDK) ─┤  only recordings with marks
                                              ▼
      rf autodirect: find faces / Zulu, follow them, fit smooth spline curves
                                              │
             review + Insta360 moves (planet, whips, rolls, hyperlapse)
                                              │
          editor: Play edit, tweak  ──▶  rf render  ──▶  renders/NN_name.mov ──▶ Resolve
```

## Setup (Windows, once)

1. The code lives in `tools/reframer/`. Unzip the Insta360 MediaSDK into
   `tools/insta360-sdk/windows/` (it's gitignored; `rf` finds `MediaSDKTest.exe` anywhere under
   it). The prebuilt `MediaSDKTest.exe` in the SDK is never run: `reframer.py build-sdk` compiles
   it from the SDK's own source (needs Visual Studio 2022 with the C++ workload). Day folders with footage go in `media/` (gitignored).
2. Install Python 3.10+ and ffmpeg 6+ (`winget install Gyan.FFmpeg`).
3. `python tools/reframer/reframer.py setup`, then `python tools/reframer/reframer.py build-sdk`

Setup makes a venv at `tools/reframer/.venv`, installs the dependencies there, downloads the face
and object detection models (YuNet and NanoDet from the OpenCV model zoo), and prints a machine
check: ffmpeg, NVIDIA proxy path, OpenGL renderer, SDK location. After that every command runs
inside the venv automatically. Re-check any time with `reframer.py doctor`.

Keep the `LRV_*.lrv` files when you offload cards. You mark on them and Claude scouts them,
instead of touching the full-size files.

## Using it

In Claude Code, from your project folder:

> Set up 2026_12_03_RUN and open the editor so I can mark it.

Then mark: pick an LRV in the file menu (top right), press **M** where something good starts and
**M** where it ends, and type a note ("Zulu chasing the squirrel", "talking to camera"). Then:

> Stitch what I marked, autodirect it with the insta style, and let me watch it.

## Editor

| Do | How |
|---|---|
| Mark a moment | M at the start, M at the end. Note and focus in the Marks tab. |
| Pin the subject | P (current view center) or Alt+click on the 360 map, inside a mark |
| Watch the whole cut | Shift+Space or Play edit (plays every shot in order at its speed) |
| Aim | drag the view, scroll to zoom, Shift+scroll for tiny planet, double-click to center a spot, or click the 360 map |
| Play the shot | Space (loops; L toggles loop) |
| Step | arrows = 1 frame, Shift+arrows = 1 s, Home/End = shot in/out |
| Key the current view | K (updates the key if you're sitting on one) |
| Jump between keys | [ and ] |
| Roll | Q / E (Shift = 5 degrees), R = level |
| New shot at playhead | N, then I / O to set in and out |
| Retime a key | drag its diamond on the timeline |
| Save | Ctrl+S. Undo Ctrl+Z, redo Ctrl+Shift+Z |
| Render | buttons top right (draft or final, current shot) |

Raw camera files (LRVs) show as-is and can only be marked. Shots need a stitched file. The green
bars on the timeline are marks; the orange and grey ones are shots. If Claude edits the project
while the editor is open, the editor reloads it, or asks first if you have unsaved changes.

## Without the SDK

Export each marked range from Insta360 Studio as a 360 video (H.265, highest bitrate, FlowState
on, Direction Lock off for runs) into `360/`, named by mark ID. Claude takes it from there.

## Files

- `reframer.py`: command-line tool (setup, init, scan, sheets, stitch, autodirect, moves, render)
- `camera.py`, `editor/camera.js`: camera math, kept identical between preview and render
- `gpu_render.py`: OpenGL renderer (bicubic from the YUV planes, tiny planet, motion blur, 16-bit out)
- `track.py`: face, person and dog detection on perspective views, tracking, spline key fitting
- `moves.py`: planet in/out, whips, barrel roll, orbit, push in/out
- `editor_server.py`, `editor/index.html`: the editor
- `CLAUDE.md`: the procedure Claude Code follows
- `requirements.txt`: venv dependencies
