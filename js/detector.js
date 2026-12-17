// Browser wrapper around ONNX Runtime Web. The model runs entirely on the
// device: WebGPU when the browser has it, otherwise WebAssembly (SIMD).
/* global ort */
import { letterboxParams, rgbaToCHW, decodeYolo, nms } from './yolo.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

export class YoloDetector {
  constructor({ url, size = 320, numClasses = 80 }) {
    this.url = url;
    this.size = size;
    this.numClasses = numClasses;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.canvas.height = size;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.backend = null;
  }

  async load(onProgress = () => {}) {
    const buf = await fetchWithProgress(this.url, onProgress);
    const preferred = forcedBackend() ?? ('gpu' in navigator ? ['webgpu', 'wasm'] : ['wasm']);
    let lastErr;
    for (const ep of preferred) {
      try {
        this.session = await ort.InferenceSession.create(buf, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        this.backend = ep;
        break;
      } catch (e) {
        lastErr = e;
        console.warn(`[detector] ${ep} unavailable:`, e.message);
      }
    }
    if (!this.session) throw lastErr;
    this.inputName = this.session.inputNames[0];
    // warm-up so the first real frame is not slow (shader / kernel compilation)
    const s = this.size;
    await this.session.run({ [this.inputName]: new ort.Tensor('float32', new Float32Array(3 * s * s), [1, 3, s, s]) });
    return this.backend;
  }

  /**
   * @param {CanvasImageSource} source  video element, image or canvas
   * @returns {Promise<{dets: object[], ms: number}>}
   */
  async detect(source, srcW, srcH, { confThres = 0.1, iouThres = 0.45, classFilter = null } = {}) {
    const t0 = performance.now();
    const s = this.size;
    const lb = letterboxParams(srcW, srcH, s);
    const ctx = this.ctx;
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, s, s);
    ctx.drawImage(source, lb.padX, lb.padY, lb.nw, lb.nh);
    const input = rgbaToCHW(ctx.getImageData(0, 0, s, s).data, s);
    const out = await this.session.run({ [this.inputName]: new ort.Tensor('float32', input, [1, 3, s, s]) });
    const y = out[this.session.outputNames[0]];
    const numAnchors = y.dims[2];
    const raw = decodeYolo(y.data, numAnchors, this.numClasses, lb, { confThres, classFilter, srcW, srcH });
    const dets = nms(raw, iouThres);
    return { dets, ms: performance.now() - t0 };
  }
}

function forcedBackend() {
  const ep = new URLSearchParams(location.search).get('backend');
  return ep ? [ep] : null;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model download failed: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(got / total);
  }
  const buf = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) {
    buf.set(c, off);
    off += c.length;
  }
  return buf;
}
