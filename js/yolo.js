// YOLOv8 pre/post-processing. Pure functions with no DOM access, so they
// run in the browser and in Node (unit tests) alike.

export const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
  'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
  'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
  'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
  'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
  'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
  'toothbrush',
];

/**
 * Letterbox geometry used by Ultralytics: keep aspect ratio, pad to a square.
 * @returns {{r:number, nw:number, nh:number, padX:number, padY:number, size:number}}
 */
export function letterboxParams(srcW, srcH, size) {
  const r = Math.min(size / srcW, size / srcH);
  const nw = Math.round(srcW * r);
  const nh = Math.round(srcH * r);
  const padX = Math.max(0, Math.round((size - nw) / 2 - 0.1));
  const padY = Math.max(0, Math.round((size - nh) / 2 - 0.1));
  return { r, nw, nh, padX, padY, size };
}

/** RGBA bytes (size*size*4) -> planar float32 RGB tensor in [0,1]. */
export function rgbaToCHW(rgba, size) {
  const area = size * size;
  const out = new Float32Array(3 * area);
  for (let i = 0, p = 0; i < area; i++, p += 4) {
    out[i] = rgba[p] / 255;
    out[i + area] = rgba[p + 1] / 255;
    out[i + 2 * area] = rgba[p + 2] / 255;
  }
  return out;
}

/**
 * Decode the raw YOLOv8 head, laid out as [4 + numClasses + extra, numAnchors].
 * Boxes are mapped back from letterbox space to source-image pixels.
 * `extra` rows (e.g. 32 mask coefficients for -seg models) are returned as `coeffs`.
 */
export function decodeYolo(data, numAnchors, numClasses, lb, opts = {}) {
  const { confThres = 0.25, extra = 0, classFilter = null, srcW = Infinity, srcH = Infinity } = opts;
  const dets = [];
  const N = numAnchors;
  for (let i = 0; i < N; i++) {
    let best = -1;
    let score = confThres;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * N + i];
      if (s > score && (!classFilter || classFilter.has(c))) {
        score = s;
        best = c;
      }
    }
    if (best < 0) continue;
    const cx = data[i];
    const cy = data[N + i];
    const w = data[2 * N + i];
    const h = data[3 * N + i];
    const det = {
      x1: clamp((cx - w / 2 - lb.padX) / lb.r, 0, srcW),
      y1: clamp((cy - h / 2 - lb.padY) / lb.r, 0, srcH),
      x2: clamp((cx + w / 2 - lb.padX) / lb.r, 0, srcW),
      y2: clamp((cy + h / 2 - lb.padY) / lb.r, 0, srcH),
      score,
      cls: best,
    };
    if (extra > 0) {
      const coeffs = new Float32Array(extra);
      for (let k = 0; k < extra; k++) coeffs[k] = data[(4 + numClasses + k) * N + i];
      det.coeffs = coeffs;
    }
    dets.push(det);
  }
  return dets;
}

export function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedy non-maximum suppression, per class by default. */
export function nms(dets, iouThres = 0.45, { classAware = true, maxDet = 100 } = {}) {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const keep = [];
  const removed = new Uint8Array(sorted.length);
  for (let i = 0; i < sorted.length && keep.length < maxDet; i++) {
    if (removed[i]) continue;
    const a = sorted[i];
    keep.push(a);
    for (let j = i + 1; j < sorted.length; j++) {
      if (removed[j]) continue;
      const b = sorted[j];
      if (classAware && a.cls !== b.cls) continue;
      if (iou(a, b) > iouThres) removed[j] = 1;
    }
  }
  return keep;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}
