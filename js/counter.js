// Virtual tripwire: counts tracks whose centre crosses a user-drawn line,
// separately for each direction and class. Each track is counted once per direction.

export class LineCounter {
  constructor(p1, p2) {
    this.p1 = p1;
    this.p2 = p2;
    this.reset();
  }

  reset() {
    this.last = new Map(); // trackId -> last centre
    this.counted = new Set(); // `${id}:${dir}`
    this.totals = { in: 0, out: 0 };
    this.byClass = new Map(); // cls -> {in, out}
    this.events = [];
  }

  /** @param {{trackId:number, cls:number, center:number[]}[]} tracks */
  update(tracks) {
    const crossed = [];
    for (const t of tracks) {
      const c = t.center;
      const prev = this.last.get(t.trackId);
      this.last.set(t.trackId, c);
      if (!prev) continue;
      if (!segmentsIntersect(prev, c, this.p1, this.p2)) continue;
      const dir = side(this.p1, this.p2, c) > 0 ? 'in' : 'out';
      const key = `${t.trackId}:${dir}`;
      if (this.counted.has(key)) continue;
      this.counted.add(key);
      this.totals[dir] += 1;
      const k = this.byClass.get(t.cls) ?? { in: 0, out: 0 };
      k[dir] += 1;
      this.byClass.set(t.cls, k);
      const ev = { trackId: t.trackId, cls: t.cls, dir };
      this.events.push(ev);
      crossed.push(ev);
    }
    if (this.last.size > 2000) {
      const alive = new Set(tracks.map((t) => t.trackId));
      for (const id of this.last.keys()) if (!alive.has(id)) this.last.delete(id);
    }
    return crossed;
  }
}

export function side(a, b, p) {
  return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
}

export function segmentsIntersect(p, q, a, b) {
  const d1 = side(a, b, p);
  const d2 = side(a, b, q);
  const d3 = side(p, q, a);
  const d4 = side(p, q, b);
  return d1 * d2 < 0 && d3 * d4 < 0;
}
