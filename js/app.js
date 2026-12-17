import { YoloDetector } from './detector.js';
import { BYTETracker } from './bytetrack.js';
import { LineCounter } from './counter.js';
import { COCO_CLASSES } from './yolo.js';
import { drawScene } from './draw.js';

const CLASS_GROUPS = {
  all: null,
  people: [0],
  vehicles: [1, 2, 3, 5, 6, 7, 8],
  animals: [14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
};

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('view');
const ctx = canvas.getContext('2d');

const state = {
  running: false,
  paused: false,
  busy: false,
  mirror: false,
  facing: 'environment',
  stream: null,
  tracks: [],
  seen: new Set(),
  line: null,
  counter: null,
  drawingLine: false,
  dragStart: null,
  showTrails: true,
  conf: 0.5,
  group: 'all',
  fps: 0,
  ms: 0,
  lastT: performance.now(),
  shown: null, // the frame the current tracks were computed on (see loop())
};

// Two frame buffers: one is being detected on while the other is on screen.
const frameBufs = [document.createElement('canvas'), document.createElement('canvas')];
let bufIdx = 0;

const detector = new YoloDetector({ url: 'models/yolov8n.onnx', size: 320 });
const tracker = new BYTETracker({ trackThresh: state.conf, frameRate: 30 });
let modelReady = null;

function loadModel() {
  if (modelReady) return modelReady;
  $('progress').hidden = false;
  modelReady = detector
    .load((p) => {
      $('progressBar').style.width = `${(p * 100).toFixed(0)}%`;
      $('progressText').textContent = `Downloading model… ${(p * 100).toFixed(0)}%`;
    })
    .then((backend) => {
      $('sBackend').textContent = backend === 'webgpu' ? 'WebGPU' : 'WebAssembly (SIMD)';
      $('progressText').textContent = 'Model ready';
      return backend;
    })
    .catch((e) => {
      $('progressText').textContent = `Could not load model: ${e.message}`;
      modelReady = null;
      throw e;
    });
  return modelReady;
}

async function startCamera() {
  stopStream();
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: state.facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (e) {
    $('progress').hidden = false;
    $('progressText').textContent = `Camera unavailable: ${e.message}`;
    return;
  }
  const settings = state.stream.getVideoTracks()[0].getSettings();
  state.mirror = (settings.facingMode ?? state.facing) === 'user';
  video.srcObject = state.stream;
  video.loop = false;
  await begin();
  $('btnFlip').disabled = false;
}

async function startFile(file) {
  stopStream();
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.loop = true;
  state.mirror = false;
  $('btnFlip').disabled = true;
  await begin();
}

async function begin() {
  await loadModel();
  await video.play();
  resetTracking();
  $('splash').hidden = true;
  for (const id of ['btnPause', 'btnLine', 'btnClearLine', 'btnShot']) $(id).disabled = false;
  if (!state.running) {
    state.running = true;
    requestAnimationFrame(loop);
  }
}

function stopStream() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
}

function resetTracking() {
  tracker.reset();
  state.tracks = [];
  state.shown = null;
  state.seen.clear();
  state.counter?.reset();
  renderCounts();
  $('events').innerHTML = '';
}

function classFilter() {
  const g = CLASS_GROUPS[state.group];
  return g ? new Set(g) : null;
}

function loop() {
  if (!state.running) return;
  requestAnimationFrame(loop);
  if (video.readyState < 2) return;
  const W = video.videoWidth;
  const H = video.videoHeight;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  if (!state.busy && !state.paused) {
    state.busy = true;
    // Detection takes a few video frames; drawing the boxes over the live frame would
    // make them lag behind moving objects. Copy the frame, and show that copy with its boxes.
    const frame = frameBufs[bufIdx];
    bufIdx ^= 1;
    if (frame.width !== W || frame.height !== H) [frame.width, frame.height] = [W, H];
    frame.getContext('2d').drawImage(video, 0, 0, W, H);
    detector
      .detect(frame, W, H, { confThres: 0.1, classFilter: classFilter() })
      .then(({ dets, ms }) => {
        state.shown = frame;
        state.tracks = tracker.update(dets);
        for (const t of state.tracks) state.seen.add(t.trackId);
        if (state.counter) {
          const events = state.counter.update(state.tracks);
          if (events.length) onCrossings(events);
        }
        const now = performance.now();
        const dt = now - state.lastT;
        state.lastT = now;
        state.fps = state.fps ? state.fps * 0.9 + (1000 / dt) * 0.1 : 1000 / dt;
        state.ms = state.ms ? state.ms * 0.9 + ms * 0.1 : ms;
        updateStats();
      })
      .catch((e) => console.error(e))
      .finally(() => {
        state.busy = false;
      });
  }

  drawScene(ctx, state.shown ?? video, {
    W, H,
    mirror: state.mirror,
    tracks: state.tracks,
    line: state.line,
    counter: state.counter,
    showTrails: state.showTrails,
    names: COCO_CLASSES,
  });
}

function updateStats() {
  $('sFps').textContent = state.fps.toFixed(1);
  $('sMs').textContent = state.ms.toFixed(0);
  $('sActive').textContent = state.tracks.length;
  $('sUnique').textContent = state.seen.size;
  // exposed for automated end-to-end tests
  window.__trackerStats = {
    fps: state.fps, ms: state.ms, backend: detector.backend,
    active: state.tracks.length, unique: state.seen.size,
    tracks: state.tracks.map((t) => ({ id: t.trackId, cls: COCO_CLASSES[t.cls], score: +t.score.toFixed(2) })),
  };
}

function onCrossings(events) {
  renderCounts();
  const ul = $('events');
  for (const ev of events) {
    const li = document.createElement('li');
    li.innerHTML = `<b>#${ev.trackId} ${COCO_CLASSES[ev.cls]}</b> crossed ${ev.dir.toUpperCase()} · ${new Date().toLocaleTimeString()}`;
    ul.prepend(li);
  }
  while (ul.children.length > 50) ul.lastChild.remove();
}

function renderCounts() {
  const body = $('countBody');
  if (!state.counter) {
    body.innerHTML = '<tr><td colspan="3" class="muted">Draw a line to start counting</td></tr>';
    return;
  }
  const rows = [...state.counter.byClass.entries()]
    .map(([cls, c]) => `<tr><td>${COCO_CLASSES[cls]}</td><td>${c.in}</td><td>${c.out}</td></tr>`)
    .join('');
  const total = `<tr><td><b>Total</b></td><td><b>${state.counter.totals.in}</b></td><td><b>${state.counter.totals.out}</b></td></tr>`;
  body.innerHTML = rows + total;
}

// --- counting line: drag on the canvas --------------------------------------
function toRaw(e) {
  const r = canvas.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * canvas.width;
  const y = ((e.clientY - r.top) / r.height) * canvas.height;
  return [state.mirror ? canvas.width - x : x, y];
}

canvas.addEventListener('pointerdown', (e) => {
  if (!state.drawingLine) return;
  state.dragStart = toRaw(e);
  state.line = [state.dragStart, state.dragStart];
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', (e) => {
  if (!state.drawingLine || !state.dragStart) return;
  state.line = [state.dragStart, toRaw(e)];
});
canvas.addEventListener('pointerup', (e) => {
  if (!state.drawingLine || !state.dragStart) return;
  const end = toRaw(e);
  const len = Math.hypot(end[0] - state.dragStart[0], end[1] - state.dragStart[1]);
  state.dragStart = null;
  if (len < 20) {
    state.line = null;
    return;
  }
  state.line = [state.line[0], end];
  state.counter = new LineCounter(state.line[0], state.line[1]);
  state.drawingLine = false;
  $('btnLine').classList.remove('active');
  $('hint').hidden = true;
  renderCounts();
});

// --- controls ----------------------------------------------------------------
$('btnCamera').addEventListener('click', startCamera);
$('fileInput').addEventListener('change', (e) => e.target.files[0] && startFile(e.target.files[0]));
$('btnFlip').addEventListener('click', () => {
  state.facing = state.facing === 'environment' ? 'user' : 'environment';
  startCamera();
});
$('btnPause').addEventListener('click', () => {
  state.paused = !state.paused;
  state.paused ? video.pause() : video.play();
  $('btnPause').textContent = state.paused ? '▶ Resume' : '❚❚ Pause';
});
$('btnLine').addEventListener('click', () => {
  state.drawingLine = !state.drawingLine;
  $('btnLine').classList.toggle('active', state.drawingLine);
  $('hint').hidden = !state.drawingLine;
});
$('btnClearLine').addEventListener('click', () => {
  state.line = null;
  state.counter = null;
  renderCounts();
});
$('btnShot').addEventListener('click', () => {
  canvas.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `tracking-${Date.now()}.png`;
    a.click();
  });
});
$('chkTrails').addEventListener('change', (e) => (state.showTrails = e.target.checked));
$('selGroup').addEventListener('change', (e) => {
  state.group = e.target.value;
  resetTracking();
});
$('rngConf').addEventListener('input', (e) => {
  state.conf = Number(e.target.value);
  tracker.trackThresh = state.conf;
  tracker.newTrackThresh = Math.min(0.95, state.conf + 0.1);
  $('confVal').textContent = state.conf.toFixed(2);
});

// Start downloading the model straight away so the camera starts instantly.
loadModel().catch(() => {});

if ('serviceWorker' in navigator && location.hostname !== 'localhost') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
