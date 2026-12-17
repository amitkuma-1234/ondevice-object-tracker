// Canvas rendering of the camera frame, tracks, trails and the counting line.

export function colorFor(id, alpha = 1) {
  const h = (id * 137.508) % 360; // golden angle: neighbouring IDs get distant hues
  return `hsla(${h.toFixed(1)}, 90%, 55%, ${alpha})`;
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {CanvasImageSource} frame
 * @param {object} s scene: {W, H, mirror, tracks, line, counter, showTrails, names}
 */
export function drawScene(ctx, frame, s) {
  const { W, H, mirror } = s;
  ctx.save();
  if (mirror) {
    ctx.translate(W, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(frame, 0, 0, W, H);
  ctx.restore();

  const mx = (x) => (mirror ? W - x : x);
  const lw = Math.max(2, W / 420);
  const fs = Math.round(Math.max(12, W / 55));
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  if (s.showTrails) {
    for (const t of s.tracks) {
      const h = t.history;
      if (h.length < 2) continue;
      for (let i = 1; i < h.length; i++) {
        ctx.strokeStyle = colorFor(t.trackId, i / h.length);
        ctx.lineWidth = lw * (0.5 + i / h.length);
        ctx.beginPath();
        ctx.moveTo(mx(h[i - 1][0]), h[i - 1][1]);
        ctx.lineTo(mx(h[i][0]), h[i][1]);
        ctx.stroke();
      }
    }
  }

  ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
  ctx.textBaseline = 'top';
  for (const t of s.tracks) {
    const b = t.box;
    const x1 = Math.min(mx(b.x1), mx(b.x2));
    const x2 = Math.max(mx(b.x1), mx(b.x2));
    const col = colorFor(t.trackId);
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    roundRect(ctx, x1, b.y1, x2 - x1, b.y2 - b.y1, lw * 3);
    ctx.stroke();
    ctx.fillStyle = colorFor(t.trackId, 0.12);
    ctx.fill();

    const label = `#${t.trackId} ${s.names[t.cls] ?? t.cls} ${(t.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width + fs * 0.8;
    const ty = b.y1 - fs * 1.5 < 0 ? b.y1 : b.y1 - fs * 1.5;
    ctx.fillStyle = col;
    roundRect(ctx, x1, ty, tw, fs * 1.4, fs * 0.3);
    ctx.fill();
    ctx.fillStyle = '#0b0f19';
    ctx.fillText(label, x1 + fs * 0.4, ty + fs * 0.2);
  }

  if (s.line) drawLine(ctx, s.line, s.counter, mx, lw, fs);
}

function drawLine(ctx, line, counter, mx, lw, fs) {
  const a = [mx(line[0][0]), line[0][1]];
  const b = [mx(line[1][0]), line[1][1]];
  ctx.save();
  ctx.setLineDash([lw * 6, lw * 4]);
  ctx.strokeStyle = '#facc15';
  ctx.lineWidth = lw * 1.6;
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
  ctx.restore();
  for (const p of [a, b]) {
    ctx.fillStyle = '#facc15';
    ctx.beginPath();
    ctx.arc(p[0], p[1], lw * 3, 0, Math.PI * 2);
    ctx.fill();
  }
  if (!counter) return;
  const label = `IN ${counter.totals.in}  ·  OUT ${counter.totals.out}`;
  const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const tw = ctx.measureText(label).width + fs;
  ctx.fillStyle = 'rgba(11,15,25,0.85)';
  roundRect(ctx, mid[0] - tw / 2, mid[1] - fs * 2.2, tw, fs * 1.6, fs * 0.4);
  ctx.fill();
  ctx.fillStyle = '#facc15';
  ctx.textAlign = 'center';
  ctx.fillText(label, mid[0], mid[1] - fs * 1.9);
  ctx.textAlign = 'start';
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
