# On-Device Object Tracker: YOLOv8 + ByteTrack in the phone browser

[![tests](https://github.com/amitkuma-1234/ondevice-object-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/amitkuma-1234/ondevice-object-tracker/actions/workflows/ci.yml)

**Live demo: <https://amitkuma-1234.github.io/ondevice-object-tracker/>**. Open it on an Android or iPhone
and tap *Start camera*.

Real-time multi-object detection and tracking on the **live camera of an Android or iOS phone**. Everything
runs **on the device**, inside the browser: a YOLOv8n detector (PyTorch → ONNX) runs on the phone GPU through
WebGPU, or on the CPU through WebAssembly SIMD, and a JavaScript port of **ByteTrack** gives every object a stable
ID. No frame is uploaded anywhere, and the app works offline once the model is cached.

<p align="center"><img src="docs/demo.gif" width="720" alt="YOLOv8n + ByteTrack running in Chrome on a desk video"></p>

<p align="center"><sub>Recorded from the app in headless Chrome (WebGPU), with the TUM RGB-D <code>fr1_desk</code> video fed in as the camera.</sub></p>

## Features

* Detection of the 80 COCO classes, with filters for people / vehicles / animals and a confidence slider
* Multi-object tracking with persistent IDs, motion trails and an active / unique-ID count
* **Line-crossing counter**: drag on the video to draw a tripwire, and get IN / OUT counts per class plus an event log
* Front / back camera switch, pause, screenshot, or run on a video file instead of the camera
* Installable PWA: the service worker caches the app and the 12.7 MB model for offline use
* Live FPS, inference time and backend (WebGPU or WASM) shown in the UI

## How it works

```mermaid
flowchart LR
    A[camera frame<br/>getUserMedia] --> B[letterbox to 320x320<br/>RGB to CHW float32]
    B --> C[YOLOv8n ONNX<br/>ONNX Runtime Web<br/>WebGPU or WASM]
    C --> D[decode 2100 anchors<br/>class-aware NMS]
    D --> E[ByteTrack<br/>Kalman + Hungarian]
    E --> F[draw boxes, IDs, trails]
    E --> G[line counter]
```

| File | What it does |
|---|---|
| [`js/yolo.js`](js/yolo.js) | Letterbox geometry (same rounding as Ultralytics), pixel packing, output decoding back to source pixels, NMS |
| [`js/detector.js`](js/detector.js) | ONNX Runtime Web session: tries WebGPU first and falls back to WASM; model download with a progress bar |
| [`js/kalman.js`](js/kalman.js) | 8-state constant-velocity Kalman filter on (x, y, aspect ratio, height), the same parameterisation as ByteTrack / DeepSORT |
| [`js/hungarian.js`](js/hungarian.js) | Optimal assignment (Kuhn–Munkres) with a cost gate |
| [`js/bytetrack.js`](js/bytetrack.js) | ByteTrack: high-score detections are matched first; then **low-score** detections are matched to the remaining tracks, so occluded or blurred objects keep their ID. Lost-track buffer, class gating |
| [`js/counter.js`](js/counter.js) | Tripwire: segment intersection of each track's motion with the line, once per track and direction |
| [`tools/export_model.py`](tools/export_model.py) | Exports YOLOv8n from PyTorch to ONNX at 320 px (the model in `models/`) |

**Why 320×320?** At 640 px the detector costs about 4× more. At 320 px it is fast enough on phone GPUs, and
still finds people and cars at typical phone-camera distances.

## Performance

Measured in Chrome (headless, automated with Puppeteer) on my laptop (RTX 3050 Laptop GPU, WebGPU backend),
using a video file as the camera (a 1080×1920 traffic clip, and the 640×480 TUM `fr1_desk` clip):

| | value |
|---|---|
| End-to-end speed (capture → detect → track → draw) | **14–19 FPS** |
| Model inference (YOLOv8n, 320 px) | 49–67 ms per frame |

On the hand-held, motion-blurred desk clip, IDs are re-assigned much more often than on the steady traffic
clip: 40 unique IDs over the ~10 s capture. Blurred objects are often missed for several frames in a row, longer
than the lost-track buffer, so a 320 px nano detector is the weak link there.

On a video, the frame on screen is the one the boxes were computed on (see below), so the picture updates at
the detection rate.

On a phone, the FPS and inference time are shown live in the app. Add `?backend=wasm` to the URL to compare
the CPU path with the GPU path.

## Run it yourself

```bash
npm install
npm start               # http://localhost:8080
```

Phones only allow camera access on **HTTPS**. Use the GitHub Pages link above, or serve your machine over HTTPS
on the local network:

```bash
mkcert -install && mkcert 192.168.1.20            # your PC's LAN address
HTTPS_KEY=192.168.1.20-key.pem HTTPS_CERT=192.168.1.20.pem npm start
# then open https://192.168.1.20:8080 on the phone
```

To rebuild the model: `pip install ultralytics onnx && python tools/export_model.py`.

## Tests

```bash
npm test    # node --test, no browser needed
```

12 tests on the parts that are easy to get subtly wrong: letterbox geometry against Ultralytics' numbers,
decoding of boxes back to source pixels, per-class NMS, the assignment solver (optimality and gating), the Kalman filter
learning a constant velocity, ByteTrack keeping IDs, **recovering an occluded object through a low-score
detection**, re-identifying after a short gap, class gating, and the line counter (one count per direction).

## What I learned building it

* **Assignment with an empty side.** When every track was lost, the cost matrix had zero rows and my Hungarian
  solver no longer knew how many detections (columns) there were, so new objects were not reported as
  unmatched. The fix is to pass the column count explicitly; a test now covers it.
* **Matching the reference implementation exactly.** Letterbox padding has to use the same rounding as
  Ultralytics, or boxes come out a pixel off. A test compares the two. (JavaScript's `-0 !== 0` under
  `Object.is` also showed up here.)
* **ByteTrack's second pass is what makes it work.** Without it, a person walking behind a pole gets a new ID.
  With low-score detections matched to remaining tracks, the ID survives. The occlusion test reproduces this case.
* **Boxes that lag behind.** At first I drew the newest video frame on every `requestAnimationFrame` with the
  latest tracks on top. Detection takes 50–70 ms, so on a hand-held video the boxes trailed a few frames behind
  the objects. Now each frame is copied into one of two buffers before detection, and that copy is shown with
  its own boxes.
* **Mobile web constraints.** Camera access needs HTTPS, iOS needs `playsinline`, and the 12 MB model should be
  cached by the service worker so a second visit starts at once.

## Project layout

```
index.html, css/, js/     the app (plain ES modules, no build step)
models/yolov8n.onnx       exported detector
sw.js, manifest.webmanifest   PWA / offline cache
server.js                 small Express server (HTTP or HTTPS) for local testing
tests/                    node:test unit tests
tools/                    model export
```

## Credits and licence

YOLOv8 by [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Because this repository ships
the exported YOLOv8 weights, it is released under **AGPL-3.0** too. ByteTrack algorithm: Zhang et al., *ByteTrack:
Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022. The JavaScript implementation here is my own.
[ONNX Runtime Web](https://onnxruntime.ai/) (MIT).
Demo GIF footage: [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) `fr1_desk` (CC BY 4.0).
