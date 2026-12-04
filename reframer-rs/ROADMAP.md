# Reframer (Rust) roadmap

Order agreed with Chance on 2026-12-04. Each step is checked on real footage before the next.

1. **Player** (done): live 360 view of the 8K `.insv` at 30 fps, GPU decode, Qt Quick UI.
2. **Stabilization** (done): the camera's ~1 kHz gyro/accelerometer (Gyroflow's
   `telemetry-parser`), Mahony-style integration with a gentle gravity pull (level horizon, no
   drift), heading follows the direction of travel smoothed over ~0.8 s, one matrix per frame
   into the shader. 0.3 s to prepare a 30 min recording; playback stays at 30 fps.
   X6 calibration was measured, not guessed: the axis mapping (right=-Y, up=+X, forward=-Z) and
   the 37 ms gyro lead won a search over all 96 mappings and a range of offsets on two clips,
   scored by how still distant scenery stays. Other cameras need the same measurement
   (`--imu`, `--imu-csv`, `--stab-csv` diagnostics). Later: Insta360's factory lens calibration
   (also in the file) instead of the fitted lens model, for cleaner seams.
   Fix (same day): gravity now comes from the accelerometer smoothed over 0.25 s. Raw 1 kHz
   samples on the vibrating stroller (single readings up to 5 g) biased the horizon by 9-25 deg.
   Checked against Insta360's own FlowState-levelled stitch at three moments: 1.3-2.2 deg.
3. **Highlights** (done): "Find highlights" scans the LRV's keyframes (one per 2 s) with SigLIP 2
   (Apache-2.0, ONNX, pinned + SHA-256 checked) on the GPU via ONNX Runtime 1.24 + DirectML
   (Microsoft-signed DLLs from NuGet). Kinds: bridge/boardwalk, water, low sun, open field, woods
   trail, street, plus "looks different" (novelty vs the minute before). Hits merge into time
   ranges; results cached in analysis/. 38 s for 30 min; on the test recording 7 of 8 events were
   real (both bridges, the pond, the overpass, leaving the house; a railing fence read as
   "boardwalk"). Shown in the side panel and as coloured markers on the timeline.
4. **People, faces and animals as events** (done, first version): RF-DETR Small (chosen over D-FINE
   S/M on footage: same recall, far fewer false alarms) on six LRV views at 1 fps, detections
   linked on the sphere into tracks (one subject = one event). People close enough get a head view
   (searching upward for people standing over the low camera) for YuNet + SFace; faces matching
   people/<name>/ photos make the event a hidden "regular". A dog that keeps riding in one spot is
   the pet riding along (hidden); out of the stroller it's an event.
   Regulars (done): photos (JPEG/PNG/HEIC) plus faces learned from footage; faces re-checked in
   full quality from the .insv; regulars and the pet recognised by appearance (SigLIP 2) when no
   face shows; the stroller pusher is a regular. On the demo: 114 person events -> about 20
   strangers; dog events -> Zulu except real other dogs. About 6 min for 30 min.
5. **Sound**: audio playback in sync with the picture.
6. **Usable editor**: a globe view (the whole sphere at a glance, as in Insta360 Studio) for
   setting shots and keyframes, with events shown where they are on it; aim the view at the subject
   when an event is clicked; one-click "mark this event"; marks and keyframes on the timeline.
7. **Export**: marks, events and angles to 4K clips for Resolve (port of `rf export`: SDK stitch of
   marked ranges, AI angles, GPU render, NVENC).

Marks will grow to carry events (kind, track id, time range, where in the 360).

## Detection: speed and models (to decide in steps 3-4)

- Runs on the LRV (2048x1024, small), sampling a few frames per second, not every frame; the
  scan is opt-in (a button) and its results are cached next to the project.
- Models run through ONNX Runtime (the `ort` crate) on the GPU (CUDA/TensorRT, DirectML fallback).
  Weights are third-party downloads, fetched on first use or by the user, never committed.
- Licences matter because the tool is open source (GPL-3):
  - Person/animal detection: Apache-2.0 detectors such as RT-DETR / D-FINE / RF-DETR are
    preferred. Ultralytics YOLO models are AGPL-3.0 (compatible with GPL-3, but it would make the
    whole app AGPL); decide deliberately.
  - Open-vocabulary "hallmarks" (bridges etc.): Grounding DINO / OWLv2 style text-prompted
    detection, or CLIP/SigLIP image embeddings to find visually distinctive moments.
  - Face recognition to skip known people: OpenCV zoo YuNet + SFace (Apache-2.0). InsightFace
    ArcFace weights are stronger but non-commercial only.
  - Tracking: ByteTrack / BoT-SORT style association (MIT), so one person is one event, not
    one detection per frame.
- Check the current state of the art when we get there; these are starting points.
