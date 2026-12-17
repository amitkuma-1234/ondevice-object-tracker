// Constant-velocity Kalman filter in (cx, cy, aspect, height) space,
// the motion model used by SORT / DeepSORT / ByteTrack.
// State: [cx, cy, a, h, vcx, vcy, va, vh]

const STD_POS = 1 / 20;
const STD_VEL = 1 / 160;

export class KalmanFilterXYAH {
  initiate(meas) {
    const mean = [...meas, 0, 0, 0, 0];
    const h = meas[3];
    const std = [
      2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h,
      10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h,
    ];
    return { mean, cov: diag(std.map((s) => s * s)) };
  }

  predict(mean, cov) {
    const h = mean[3];
    const q = [
      STD_POS * h, STD_POS * h, 1e-2, STD_POS * h,
      STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h,
    ].map((s) => s * s);
    // x' = F x with F = [[I, I], [0, I]]
    const m = mean.slice();
    for (let i = 0; i < 4; i++) m[i] += mean[i + 4];
    // P' = F P F^T + Q, written out for the block structure of F
    const P = cov;
    const out = zeros(8, 8);
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) {
        let v = P[i][j];
        if (i < 4) v += P[i + 4][j];
        if (j < 4) v += P[i][j + 4];
        if (i < 4 && j < 4) v += P[i + 4][j + 4];
        out[i][j] = v;
      }
      out[i][i] += q[i];
    }
    return { mean: m, cov: out };
  }

  project(mean, cov) {
    const h = mean[3];
    const r = [STD_POS * h, STD_POS * h, 1e-1, STD_POS * h].map((s) => s * s);
    const pm = mean.slice(0, 4);
    const pc = zeros(4, 4);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) pc[i][j] = cov[i][j];
      pc[i][i] += r[i];
    }
    return { mean: pm, cov: pc };
  }

  update(mean, cov, meas) {
    const { mean: pm, cov: S } = this.project(mean, cov);
    const Sinv = inverse(S);
    // K = P H^T S^-1 ; P H^T is simply the first 4 columns of P
    const K = zeros(8, 4);
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 4; j++) {
        let v = 0;
        for (let k = 0; k < 4; k++) v += cov[i][k] * Sinv[k][j];
        K[i][j] = v;
      }
    }
    const innov = meas.map((v, i) => v - pm[i]);
    const m = mean.map((v, i) => v + K[i].reduce((acc, kij, j) => acc + kij * innov[j], 0));
    // P' = P - K S K^T
    const out = zeros(8, 8);
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) {
        let v = 0;
        for (let a = 0; a < 4; a++) {
          let ks = 0;
          for (let b = 0; b < 4; b++) ks += K[i][b] * S[b][a];
          v += ks * K[j][a];
        }
        out[i][j] = cov[i][j] - v;
      }
    }
    return { mean: m, cov: out };
  }
}

export function zeros(r, c) {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

function diag(v) {
  const m = zeros(v.length, v.length);
  v.forEach((x, i) => (m[i][i] = x));
  return m;
}

/** Gauss-Jordan inverse with partial pivoting (small matrices only). */
export function inverse(M) {
  const n = M.length;
  const a = M.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    if (Math.abs(a[p][c]) < 1e-12) throw new Error('singular matrix');
    [a[c], a[p]] = [a[p], a[c]];
    const piv = a[c][c];
    for (let j = 0; j < 2 * n; j++) a[c][j] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = a[r][c];
      if (f === 0) continue;
      for (let j = 0; j < 2 * n; j++) a[r][j] -= f * a[c][j];
    }
  }
  return a.map((row) => row.slice(n));
}
