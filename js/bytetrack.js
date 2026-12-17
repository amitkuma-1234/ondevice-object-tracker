// ByteTrack (Zhang et al., ECCV 2022) in plain JavaScript.
// Key idea: also associate *low-confidence* detections in a second pass, so
// objects that are partly occluded or blurred keep their identity instead of
// being dropped and re-created with a new ID.

import { KalmanFilterXYAH } from './kalman.js';
import { linearAssignment } from './hungarian.js';
import { iou } from './yolo.js';

export const TrackState = Object.freeze({ New: 0, Tracked: 1, Lost: 2, Removed: 3 });

const HISTORY_LEN = 40;

export class STrack {
  constructor(det) {
    this.det = det; // {x1,y1,x2,y2,score,cls}
    this.score = det.score;
    this.cls = det.cls;
    this.mean = null;
    this.cov = null;
    this.isActivated = false;
    this.state = TrackState.New;
    this.trackId = 0;
    this.frameId = 0;
    this.startFrame = 0;
    this.trackletLen = 0;
    this.history = [];
  }

  /** Current box: Kalman estimate when available, else the raw detection. */
  get box() {
    if (!this.mean) return { x1: this.det.x1, y1: this.det.y1, x2: this.det.x2, y2: this.det.y2 };
    const [cx, cy, a, h] = this.mean;
    const w = a * h;
    return { x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 };
  }

  get center() {
    const b = this.box;
    return [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2];
  }

  activate(kf, frameId, trackId) {
    this.kf = kf;
    this.trackId = trackId;
    ({ mean: this.mean, cov: this.cov } = kf.initiate(toXYAH(this.det)));
    this.trackletLen = 0;
    this.state = TrackState.Tracked;
    this.isActivated = frameId === 1; // only first-frame tracks are confirmed immediately
    this.frameId = frameId;
    this.startFrame = frameId;
    this.pushHistory();
  }

  reActivate(newTrack, frameId, newId = null) {
    ({ mean: this.mean, cov: this.cov } = this.kf.update(this.mean, this.cov, toXYAH(newTrack.det)));
    this.trackletLen = 0;
    this.state = TrackState.Tracked;
    this.isActivated = true;
    this.frameId = frameId;
    if (newId !== null) this.trackId = newId;
    this.score = newTrack.score;
    this.cls = newTrack.cls;
    this.det = newTrack.det;
    this.pushHistory();
  }

  update(newTrack, frameId) {
    this.frameId = frameId;
    this.trackletLen += 1;
    ({ mean: this.mean, cov: this.cov } = this.kf.update(this.mean, this.cov, toXYAH(newTrack.det)));
    this.state = TrackState.Tracked;
    this.isActivated = true;
    this.score = newTrack.score;
    this.cls = newTrack.cls;
    this.det = newTrack.det;
    this.pushHistory();
  }

  predict() {
    const mean = this.mean.slice();
    if (this.state !== TrackState.Tracked) mean[7] = 0;
    ({ mean: this.mean, cov: this.cov } = this.kf.predict(mean, this.cov));
  }

  pushHistory() {
    this.history.push(this.center);
    if (this.history.length > HISTORY_LEN) this.history.shift();
  }

  markLost() { this.state = TrackState.Lost; }
  markRemoved() { this.state = TrackState.Removed; }
}

export class BYTETracker {
  /**
   * @param {object} o
   * @param {number} [o.trackThresh=0.5]  split between high and low score detections
   * @param {number} [o.lowThresh=0.1]    detections below this are ignored
   * @param {number} [o.newTrackThresh=0.6] minimum score to start a new track
   * @param {number} [o.matchThresh=0.8]  max IoU distance for the first association
   * @param {number} [o.trackBuffer=30]   frames a lost track is kept for re-identification
   * @param {number} [o.frameRate=30]
   * @param {boolean} [o.classAware=true] never match a track to a detection of another class
   */
  constructor(o = {}) {
    this.trackThresh = o.trackThresh ?? 0.5;
    this.lowThresh = o.lowThresh ?? 0.1;
    this.newTrackThresh = o.newTrackThresh ?? this.trackThresh + 0.1;
    this.matchThresh = o.matchThresh ?? 0.8;
    this.maxTimeLost = Math.round(((o.frameRate ?? 30) / 30) * (o.trackBuffer ?? 30));
    this.classAware = o.classAware ?? true;
    this.reset();
  }

  reset() {
    this.tracked = [];
    this.lost = [];
    this.removed = [];
    this.frameId = 0;
    this.nextId = 1;
    this.kf = new KalmanFilterXYAH();
  }

  /** @param {{x1,y1,x2,y2,score,cls}[]} dets  @returns {STrack[]} confirmed, currently visible tracks */
  update(dets) {
    this.frameId += 1;
    const activated = [];
    const refound = [];
    const lost = [];
    const removed = [];

    const high = [];
    const low = [];
    for (const d of dets) {
      if (d.score >= this.trackThresh) high.push(new STrack(d));
      else if (d.score > this.lowThresh) low.push(new STrack(d));
    }

    const unconfirmed = [];
    const trackedPool = [];
    for (const t of this.tracked) (t.isActivated ? trackedPool : unconfirmed).push(t);

    // Step 1: associate confirmed + lost tracks with high-score detections
    const pool = joinTracks(trackedPool, this.lost);
    for (const t of pool) t.predict();
    let dist = this.distance(pool, high, true);
    let { matches, unmatchedRows: uTrack, unmatchedCols: uDet } = linearAssignment(dist, this.matchThresh, high.length);
    for (const [ti, di] of matches) {
      const t = pool[ti];
      if (t.state === TrackState.Tracked) {
        t.update(high[di], this.frameId);
        activated.push(t);
      } else {
        t.reActivate(high[di], this.frameId);
        refound.push(t);
      }
    }

    // Step 2: remaining *tracked* tracks with low-score detections (the "BYTE" step)
    const rTracked = uTrack.map((i) => pool[i]).filter((t) => t.state === TrackState.Tracked);
    dist = this.distance(rTracked, low, false);
    ({ matches, unmatchedRows: uTrack } = linearAssignment(dist, 0.5, low.length));
    for (const [ti, di] of matches) {
      const t = rTracked[ti];
      t.update(low[di], this.frameId);
      activated.push(t);
    }
    for (const i of uTrack) {
      const t = rTracked[i];
      if (t.state !== TrackState.Lost) {
        t.markLost();
        lost.push(t);
      }
    }

    // Step 3: unconfirmed tracks (seen once) with leftover high detections
    const leftover = uDet.map((i) => high[i]);
    dist = this.distance(unconfirmed, leftover, true);
    let uUnconf;
    ({ matches, unmatchedRows: uUnconf, unmatchedCols: uDet } = linearAssignment(dist, 0.7, leftover.length));
    for (const [ti, di] of matches) {
      unconfirmed[ti].update(leftover[di], this.frameId);
      activated.push(unconfirmed[ti]);
    }
    for (const i of uUnconf) {
      unconfirmed[i].markRemoved();
      removed.push(unconfirmed[i]);
    }

    // Step 4: start new tracks
    for (const i of uDet) {
      const t = leftover[i];
      if (t.score < this.newTrackThresh) continue;
      t.activate(this.kf, this.frameId, this.nextId++);
      activated.push(t);
    }

    // Step 5: age out lost tracks
    for (const t of this.lost) {
      if (this.frameId - t.frameId > this.maxTimeLost) {
        t.markRemoved();
        removed.push(t);
      }
    }

    this.tracked = this.tracked.filter((t) => t.state === TrackState.Tracked);
    this.tracked = joinTracks(this.tracked, activated);
    this.tracked = joinTracks(this.tracked, refound);
    this.lost = subTracks(this.lost, this.tracked);
    this.lost.push(...lost);
    this.lost = subTracks(this.lost, removed);
    this.removed.push(...removed);
    if (this.removed.length > 1000) this.removed = this.removed.slice(-500);
    [this.tracked, this.lost] = removeDuplicates(this.tracked, this.lost);

    return this.tracked.filter((t) => t.isActivated);
  }

  /** 1 - IoU (optionally weighted by detection score), with class gating. */
  distance(tracks, dets, fuseScore) {
    return tracks.map((t) => {
      const tb = t.box;
      return dets.map((d) => {
        if (this.classAware && t.cls !== d.cls) return 1;
        const sim = iou(tb, d.det);
        return 1 - (fuseScore ? sim * d.score : sim);
      });
    });
  }
}

function toXYAH(b) {
  const w = b.x2 - b.x1;
  const h = Math.max(b.y2 - b.y1, 1e-3);
  return [b.x1 + w / 2, b.y1 + h / 2, w / h, h];
}

function joinTracks(a, b) {
  const seen = new Set(a.map((t) => t.trackId));
  const out = a.slice();
  for (const t of b) {
    if (!seen.has(t.trackId)) {
      seen.add(t.trackId);
      out.push(t);
    }
  }
  return out;
}

function subTracks(a, b) {
  const ids = new Set(b.map((t) => t.trackId));
  return a.filter((t) => !ids.has(t.trackId));
}

function removeDuplicates(a, b) {
  const dupA = new Set();
  const dupB = new Set();
  a.forEach((ta, i) => {
    b.forEach((tb, j) => {
      if (1 - iou(ta.box, tb.box) < 0.15) {
        const ageA = ta.frameId - ta.startFrame;
        const ageB = tb.frameId - tb.startFrame;
        if (ageA > ageB) dupB.add(j);
        else dupA.add(i);
      }
    });
  });
  return [a.filter((_, i) => !dupA.has(i)), b.filter((_, j) => !dupB.has(j))];
}
