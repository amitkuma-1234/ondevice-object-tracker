import { test } from 'node:test';
import assert from 'node:assert/strict';
import { letterboxParams, decodeYolo, nms, iou, rgbaToCHW } from '../js/yolo.js';
import { linearAssignment } from '../js/hungarian.js';
import { KalmanFilterXYAH, inverse } from '../js/kalman.js';
import { BYTETracker } from '../js/bytetrack.js';
import { LineCounter, segmentsIntersect } from '../js/counter.js';

const box = (x1, y1, x2, y2, score = 0.9, cls = 0) => ({ x1, y1, x2, y2, score, cls });

test('letterbox matches Ultralytics geometry for a 640x480 frame', () => {
  const lb = letterboxParams(640, 480, 320);
  assert.equal(lb.r, 0.5);
  assert.equal(lb.nw, 320);
  assert.equal(lb.nh, 240);
  assert.equal(lb.padX, 0);
  assert.equal(lb.padY, 40);
});

test('rgbaToCHW produces planar normalised channels', () => {
  const rgba = new Uint8ClampedArray([255, 0, 51, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
  const t = rgbaToCHW(rgba, 2);
  assert.equal(t.length, 12);
  assert.deepEqual([...t.slice(0, 4)], [1, 0, 0, 1]);
  assert.ok(Math.abs(t[8] - 0.2) < 1e-6);
});

test('decodeYolo maps letterboxed boxes back to source pixels', () => {
  const N = 2;
  const nc = 3;
  const data = new Float32Array((4 + nc) * N);
  // anchor 0: centre (160,160) size 100x50 in letterbox space, class 2 @ 0.8
  data[0] = 160; data[N] = 160; data[2 * N] = 100; data[3 * N] = 50;
  data[(4 + 2) * N] = 0.8;
  // anchor 1: below threshold
  data[(4 + 0) * N + 1] = 0.1;
  const lb = letterboxParams(640, 480, 320);
  const dets = decodeYolo(data, N, nc, lb, { confThres: 0.25 });
  assert.equal(dets.length, 1);
  const d = dets[0];
  assert.equal(d.cls, 2);
  assert.ok(Math.abs(d.x1 - 220) < 1e-6 && Math.abs(d.x2 - 420) < 1e-6);
  assert.ok(Math.abs(d.y1 - 190) < 1e-6 && Math.abs(d.y2 - 290) < 1e-6);
});

test('nms keeps the best of overlapping boxes, per class', () => {
  const dets = [box(0, 0, 10, 10, 0.9), box(1, 1, 11, 11, 0.8), box(1, 1, 11, 11, 0.7, 1), box(50, 50, 60, 60, 0.6)];
  const kept = nms(dets, 0.45);
  assert.equal(kept.length, 3);
  assert.equal(kept[0].score, 0.9);
  assert.equal(nms(dets, 0.45, { classAware: false }).length, 2);
  assert.ok(Math.abs(iou(box(0, 0, 10, 10), box(5, 0, 15, 10)) - 1 / 3) < 1e-9);
});

test('hungarian finds the optimal assignment and respects the gate', () => {
  const cost = [
    [4, 1, 3],
    [2, 0, 5],
    [3, 2, 2],
  ];
  const { matches } = linearAssignment(cost, 10);
  const total = matches.reduce((s, [r, c]) => s + cost[r][c], 0);
  assert.equal(total, 5); // 1 + 2 + 2
  const gated = linearAssignment([[0.9, 0.2], [0.95, 0.99]], 0.5);
  assert.deepEqual(gated.matches, [[0, 1]]);
  assert.deepEqual(gated.unmatchedRows, [1]);
  assert.deepEqual(gated.unmatchedCols, [0]);
  // rectangular, more rows than cols
  const rect = linearAssignment([[1], [0], [2]], 5);
  assert.deepEqual(rect.matches, [[1, 0]]);
  // no tracks yet (zero rows): every detection must come back as unmatched
  const empty = linearAssignment([], 0.8, 3);
  assert.deepEqual(empty.matches, []);
  assert.deepEqual(empty.unmatchedCols, [0, 1, 2]);
});

test('matrix inverse', () => {
  const m = [[4, 7], [2, 6]];
  const inv = inverse(m);
  assert.ok(Math.abs(inv[0][0] - 0.6) < 1e-9 && Math.abs(inv[1][0] + 0.2) < 1e-9);
});

test('kalman filter learns constant velocity', () => {
  const kf = new KalmanFilterXYAH();
  let { mean, cov } = kf.initiate([100, 100, 0.5, 80]);
  for (let i = 1; i <= 20; i++) {
    ({ mean, cov } = kf.predict(mean, cov));
    ({ mean, cov } = kf.update(mean, cov, [100 + 5 * i, 100, 0.5, 80]));
  }
  ({ mean } = kf.predict(mean, cov));
  assert.ok(Math.abs(mean[0] - 205) < 1.5, `predicted x ${mean[0]}`);
  assert.ok(Math.abs(mean[4] - 5) < 0.5, `velocity ${mean[4]}`);
});

test('ByteTrack keeps identities of two crossing-free moving objects', () => {
  const tracker = new BYTETracker({ frameRate: 30 });
  let ids;
  for (let f = 0; f < 30; f++) {
    const out = tracker.update([
      box(10 + 4 * f, 50, 60 + 4 * f, 150, 0.9, 0),
      box(400 - 3 * f, 200, 460 - 3 * f, 260, 0.85, 2),
    ]);
    if (f === 0) assert.equal(out.length, 2, 'first frame tracks are confirmed immediately');
    ids = out.map((t) => t.trackId).sort();
  }
  assert.deepEqual(ids, [1, 2]);
});

test('ByteTrack recovers an occluded object through a low-score detection', () => {
  const tracker = new BYTETracker();
  for (let f = 0; f < 10; f++) tracker.update([box(100 + 2 * f, 100, 150 + 2 * f, 200, 0.9)]);
  // occlusion: detector confidence drops to 0.3 (would be discarded by a plain tracker)
  for (let f = 10; f < 15; f++) {
    const out = tracker.update([box(100 + 2 * f, 100, 150 + 2 * f, 200, 0.3)]);
    assert.equal(out.length, 1);
    assert.equal(out[0].trackId, 1);
  }
});

test('ByteTrack re-identifies a track after a short gap', () => {
  const tracker = new BYTETracker();
  for (let f = 0; f < 10; f++) tracker.update([box(100 + 2 * f, 100, 150 + 2 * f, 200, 0.9)]);
  for (let f = 10; f < 15; f++) assert.equal(tracker.update([]).length, 0);
  const out = tracker.update([box(130, 100, 180, 200, 0.9)]);
  assert.equal(out.length, 1);
  assert.equal(out[0].trackId, 1, 'same ID after 5 missed frames');
});

test('class gating prevents identity switches between classes', () => {
  const tracker = new BYTETracker();
  tracker.update([box(0, 0, 100, 100, 0.9, 0)]);
  const out = tracker.update([box(0, 0, 100, 100, 0.9, 5)]);
  assert.ok(out.every((t) => t.trackId !== 1 || t.cls === 0));
});

test('line counter counts each crossing once per direction', () => {
  assert.ok(segmentsIntersect([0, -1], [0, 1], [-1, 0], [1, 0]));
  const lc = new LineCounter([0, 100], [500, 100]);
  const t = (id, y) => ({ trackId: id, cls: 2, center: [200, y] });
  lc.update([t(1, 80), t(2, 130)]);
  lc.update([t(1, 95), t(2, 110)]);
  lc.update([t(1, 105), t(2, 90)]); // both cross, opposite directions
  lc.update([t(1, 95)]); // track 1 goes back
  lc.update([t(1, 105)]); // and crosses again: already counted in this direction
  assert.equal(lc.totals.in + lc.totals.out, 3);
  assert.deepEqual(lc.byClass.get(2), { in: lc.totals.in, out: lc.totals.out });
});
