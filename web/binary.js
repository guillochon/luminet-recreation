// Binary black holes on the JS side (ported from merger.py): the holes' orbit and
// spin precession, the metric at the camera, and the camera's frame.

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm3 = a => Math.hypot(a[0], a[1], a[2]);

const SIGMA = -1;

// Kerr spin vectors a = chi m, in the frame where the orbital angular momentum is +z:
// tilt from +z, azimuth in the orbital plane (as merger.spin_vectors)
export function spinVectors(m, spins, tilts, azimuths) {
  return m.map((mi, i) => {
    const th = tilts[i] * Math.PI / 180, ph = -azimuths[i] * Math.PI / 180;
    const c = spins[i] * mi;
    return [c * Math.sin(th) * Math.cos(ph), c * Math.sin(th) * Math.sin(ph), c * Math.cos(th)];
  });
}

function rotationToZ(v) {
  const n = mul(v, 1 / norm3(v));
  const k0 = cross(n, [0, 0, 1]);
  const s = norm3(k0), c = n[2];
  if (s < 1e-14) return c > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
  const k = mul(k0, 1 / s);
  const K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]];
  const KK = K.map((row, i) => row.map((_, j) => K[i][0] * K[0][j] + K[i][1] * K[1][j] + K[i][2] * K[2][j]));
  return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + s * K[i][j] + (1 - c) * KK[i][j]));
}
const apply = (R, v) => R.map(row => dot3(row, v));

// The binary: masses, orbit, spins. With tilted spins the spins and the orbital plane
// precess (orbit-averaged 1.5PN spin-orbit, fixed separation), in coordinates where the
// total angular momentum J is +z. The track is integrated on a grid of times.
export class Binary {
  constructor({ separation, massRatio, spins, tilts, azimuths }) {
    const q = massRatio;
    this.m = [1 / (1 + q), q / (1 + q)];
    this.d = separation;
    this.omega = separation > 0 ? Math.sqrt(1 / separation ** 3) : 0;
    this.radius = [separation * this.m[1], -separation * this.m[0]];
    this.a = spinVectors(this.m, spins, tilts, azimuths);
    this.helical = this.d === 0 || this.a.every(a => Math.hypot(a[0], a[1]) < 1e-12);
    if (!this.helical) this.#initTrack();
  }

  // --- precession (merger.PrecessingBinary) ---
  #initTrack() {
    const m = this.m, d = this.d;
    this.c = [2 + 1.5 * m[1] / m[0], 2 + 1.5 * m[0] / m[1]];
    const S = [mul(this.a[0], m[0]), mul(this.a[1], m[1])];
    const L = [0, 0, m[0] * m[1] * Math.sqrt(d)];
    const Rot = rotationToZ(add(add(L, S[0]), S[1]));
    this.y0 = [...apply(Rot, [1, 0, 0]), ...apply(Rot, L), ...apply(Rot, S[0]), ...apply(Rot, S[1])];
    this.dt = 0.25;
    this.samples = new Map();              // index -> state vector, index k at time k * dt
    this.samples.set(0, this.y0);
    this.lo = 0; this.hi = 0;
  }
  #rates(y) {
    const n = y.slice(0, 3), L = y.slice(3, 6), S1 = y.slice(6, 9), S2 = y.slice(9, 12);
    const d3 = this.d ** 3;
    const dS1 = mul(cross(L, S1), this.c[0] / d3);
    const dS2 = mul(cross(L, S2), this.c[1] / d3);
    const OmL = mul(add(mul(S1, this.c[0]), mul(S2, this.c[1])), 1 / d3);
    const Lh = mul(L, 1 / norm3(L));
    const OmLp = sub(OmL, mul(Lh, dot3(OmL, Lh)));
    const Om = add(mul(Lh, this.omega), OmLp);
    const dn = cross(Om, n);
    return { n, L, Lh, OmL, OmLp, Om, dn, dS1, dS2 };
  }
  #f(y) {
    const r = this.#rates(y);
    return [...r.dn, ...cross(r.OmL, r.L), ...r.dS1, ...r.dS2];
  }
  #derivs(y) {
    const { n, Lh, OmL, Om, dn, dS1, dS2 } = this.#rates(y);
    const dLh = cross(OmL, Lh);
    const dOmL = mul(add(mul(dS1, this.c[0]), mul(dS2, this.c[1])), 1 / this.d ** 3);
    const dOmLp = sub(sub(dOmL, mul(Lh, dot3(dOmL, Lh) + dot3(OmL, dLh))), mul(dLh, dot3(OmL, Lh)));
    const dOm = add(mul(dLh, this.omega), dOmLp);
    const ddn = add(cross(dOm, n), cross(Om, dn));
    return { dn, ddn, dS1, dS2 };
  }
  #step(y, h) {
    const f = this.#f.bind(this);
    const ax = (a, b, s) => a.map((v, i) => v + s * b[i]);
    const k1 = f(y), k2 = f(ax(y, k1, h / 2)), k3 = f(ax(y, k2, h / 2)), k4 = f(ax(y, k3, h));
    return y.map((v, i) => v + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }
  #sample(k) {
    while (k > this.hi) { this.samples.set(this.hi + 1, this.#step(this.samples.get(this.hi), this.dt)); this.hi++; }
    while (k < this.lo) { this.samples.set(this.lo - 1, this.#step(this.samples.get(this.lo), -this.dt)); this.lo--; }
    return this.samples.get(k);
  }

  // Table for the shader, covering times [t0, t1] (absolute): per sample n, dn, ddn,
  // a1, a2, da1, da2 (vec4 each). Old samples are dropped.
  table(t0, t1) {
    const k0 = Math.floor(t0 / this.dt), k1 = Math.ceil(t1 / this.dt);
    // drop samples long past (the stored range stays contiguous)
    while (this.lo < k0 - 8 && this.samples.has(this.lo + 1)) { this.samples.delete(this.lo); this.lo++; }
    const n = k1 - k0 + 1;
    const out = new Float32Array(n * 28);
    for (let i = 0; i < n; i++) {
      const y = this.#sample(k0 + i);
      const { dn, ddn, dS1, dS2 } = this.#derivs(y);
      const rows = [y.slice(0, 3), dn, ddn, mul(y.slice(6, 9), 1 / this.m[0]), mul(y.slice(9, 12), 1 / this.m[1]),
                    mul(dS1, 1 / this.m[0]), mul(dS2, 1 / this.m[1])];
      rows.forEach((r, j) => out.set(r, i * 28 + j * 4));
    }
    return { data: out, t0: k0 * this.dt, dt: this.dt, n };
  }

  // hole i's position, velocity and spin at absolute time t
  state(i, t) {
    const R = this.radius[i];
    if (this.helical) {
      const psi = this.omega * t, c = Math.cos(psi), s = Math.sin(psi);
      return { X: [R * c, R * s, 0], V: [-R * this.omega * s, R * this.omega * c, 0], a: this.a[i] };
    }
    const u = t / this.dt, k = Math.floor(u), f = u - k;
    const y0 = this.#sample(k), y1 = this.#sample(k + 1);
    const d0 = this.#derivs(y0), d1 = this.#derivs(y1);
    const h = (p0, v0, p1, v1) => p0.map((_, j) => {
      const f2 = f * f, f3 = f2 * f;
      return (2 * f3 - 3 * f2 + 1) * p0[j] + (f3 - 2 * f2 + f) * this.dt * v0[j] + (-2 * f3 + 3 * f2) * p1[j] + (f3 - f2) * this.dt * v1[j];
    });
    const n = h(y0.slice(0, 3), d0.dn, y1.slice(0, 3), d1.dn);
    const dn = h(d0.dn, d0.ddn, d1.dn, d1.ddn);
    const o = 6 + 3 * i;
    const S = h(y0.slice(o, o + 3), i ? d0.dS2 : d0.dS1, y1.slice(o, o + 3), i ? d1.dS2 : d1.dS1);
    return { X: mul(n, R), V: mul(dn, R), a: mul(S, 1 / this.m[i]) };
  }
}

// --- the metric -------------------------------------------------------------------
function ksBasic(x, X, V, m, a) {
  const s = sub(x, X);
  const g = 1 / Math.sqrt(1 - dot3(V, V));
  const kap = g * g / (g + 1);
  const sp = add(s, mul(V, kap * dot3(s, V)));
  const a2 = dot3(a, a), u = dot3(a, sp), w = dot3(sp, sp) - a2;
  const q = Math.sqrt(w * w + 4 * u * u);
  const r2 = w >= 0 ? 0.5 * (w + q) : 2 * u * u / Math.max(q - w, 1e-300);
  const r = Math.sqrt(r2);
  const H = 2 * m * r * r2 / (r2 * r2 + u * u);
  const lp = mul(add(add(mul(sp, r2), mul(cross(a, sp), r)), mul(a, u)), SIGMA / (r * (r2 + a2)));
  const lt = g * (1 - dot3(V, lp));
  const ls = sub(add(lp, mul(V, kap * dot3(lp, V))), mul(V, g));
  return { r, H, lt, ls };
}

export function metricAt(binary, t, x) {
  return [0, 1].map(i => {
    const s = binary.state(i, t);
    return ksBasic(x, s.X, s.V, binary.m[i], s.a);
  });
}

// g_ab w^b for 4-vectors w = [t, x, y, z]
export function lower(T, w) {
  let lt = -w[0], ls = [w[1], w[2], w[3]];
  for (const h of T) {
    const lw = h.lt * w[0] + dot3(h.ls, [w[1], w[2], w[3]]);
    lt += h.H * h.lt * lw;
    ls = add(ls, mul(h.ls, h.H * lw));
  }
  return [lt, ...ls];
}
export const gdot = (T, a, b) => { const l = lower(T, a); return l[0] * b[0] + l[1] * b[1] + l[2] * b[2] + l[3] * b[3]; };

// k = g^-1 p (Woodbury identity)
export function raise(T, p) {
  const [l, mm] = T;
  const ps = [p[1], p[2], p[3]];
  const lp = -l.lt * p[0] + dot3(l.ls, ps);
  const mp = -mm.lt * p[0] + dot3(mm.ls, ps);
  const lm = -l.lt * mm.lt + dot3(l.ls, mm.ls);
  const den = 1 - l.H * mm.H * lm * lm;
  const w1 = (l.H * lp - l.H * mm.H * lm * mp) / den;
  const w2 = (mm.H * mp - l.H * mm.H * lm * lp) / den;
  const ks = sub(sub(ps, mul(l.ls, w1)), mul(mm.ls, w2));
  return [-p[0] + w1 * l.lt + w2 * mm.lt, ...ks];
}

// The camera's frame at x, time t: an observer at rest in the time slices (moving along
// their normal, -grad t), boosted by beta along the view. Returns the lowered 4-velocity
// and screen axes (forward, right, up), each [t, x, y, z].
export function cameraTetrad(binary, t, x, fwd3, up3, beta) {
  const T = metricAt(binary, t, x);
  const n = raise(T, [1, 0, 0, 0]);                  // g^{a t}
  const N = Math.sqrt(-n[0]);
  let u = n.map(v => -v / N);
  const orth = (v, basis) => {
    const c = gdot(T, v, u);
    v = v.map((vi, i) => vi + c * u[i]);
    for (const b of basis) { const cb = gdot(T, v, b); v = v.map((vi, i) => vi - cb * b[i]); }
    const nn = Math.sqrt(gdot(T, v, v));
    return v.map(vi => vi / nn);
  };
  let f = orth([0, ...fwd3], []);
  const up = orth([0, ...up3], [f]);
  const right = orth([0, ...cross(fwd3, up3)], [f, up]);
  if (beta > 0) {
    const g = 1 / Math.sqrt(1 - beta * beta);
    const u2 = u.map((ui, i) => g * (ui + beta * f[i]));
    f = f.map((fi, i) => g * (fi + beta * u[i]));
    u = u2;
  }
  return { u: lower(T, u), f: lower(T, f), r: lower(T, right), up: lower(T, up), T };
}
