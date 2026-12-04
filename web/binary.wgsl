// Binary black hole ray tracer, a port of merger.py's trace_from.
//
// The spacetime is the sum of two boosted Kerr-Schild holes, g = eta + H1 l1 l1 + H2 l2 l2
// (Combi & Ressler 2024), on a circular orbit in the z = 0 plane at fixed separation,
// optionally with tilted spins precessing about the total angular momentum (whose
// track, computed in JS, is looked up from a table). Each pixel's ray is traced
// backward from the camera with the full geodesic (Hamiltonian) equations in Cartesian
// Kerr-Schild coordinates, so the holes move while the light passes. With aligned spins
// the metric has a helical symmetry and p_t + Omega p_phi is conserved; otherwise p_t is
// integrated from the metric's time derivative. Times are relative to the camera's.

struct BinU {
  b0: vec4f,    // m1, m2, signed orbital radius of each hole
  b1: vec4f,    // Omega, orbital angle at the camera's time, helical (1/0), escape radius
  a1: vec4f,    // Kerr spin vector (a = chi m) of each hole, when not precessing
  a2: vec4f,
  cam: vec4f,   // camera position
  pu: vec4f,    // camera 4-velocity and screen axes, lowered: (t, x, y, z) components
  pf: vec4f,
  pr: vec4f,
  pup: vec4f,
  b2: vec4f,    // step (fraction of distance to the nearer hole), max steps
  tab: vec4f,   // precession table: time of first sample (relative), spacing, number of samples
};

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> flux_table: array<f32>;
@group(0) @binding(2) var<storage, read_write> out0: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> out1: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> B: BinU;
@group(0) @binding(6) var<storage, read> track: array<vec4f>;   // 7 per sample: n, dn, ddn, a1, a2, da1, da2

const SIGMA = -1.0;          // outgoing Kerr-Schild form, regular where backward rays cross the horizon
const MIN_MARGIN = 0.1;      // det(g)/det(eta) below this: the summed metric has broken down (counted as fallen in)

fn disk_flux(r: f32) -> f32 {
  let n = U.v9.z;
  let t = clamp((log(r) - U.v9.x) / (U.v9.y - U.v9.x), 0.0, 1.0) * (n - 1.0);
  let i = min(u32(t), u32(n) - 2u);
  return mix(flux_table[i], flux_table[i + 1u], t - f32(i));
}

fn bad(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

// --- the holes' motion ---------------------------------------------------------------
struct HoleState { X: vec3f, V: vec3f, dV: vec3f, a: vec3f, da: vec3f };

fn hermite(f0: vec3f, d0: vec3f, f1: vec3f, d1: vec3f, u: f32, h: f32) -> vec3f {
  let u2 = u * u; let u3 = u2 * u;
  return (2.0 * u3 - 3.0 * u2 + 1.0) * f0 + (u3 - 2.0 * u2 + u) * h * d0
       + (-2.0 * u3 + 3.0 * u2) * f1 + (u3 - u2) * h * d1;
}

fn hole_state(i: u32, t: f32) -> HoleState {
  var s: HoleState;
  let R = select(B.b0.w, B.b0.z, i == 0u);
  if (B.b1.z > 0.5) {
    let w = B.b1.x;
    let psi = B.b1.y + w * t;
    let c = cos(psi); let sn = sin(psi);
    s.X = R * vec3f(c, sn, 0.0);
    s.V = R * w * vec3f(-sn, c, 0.0);
    s.dV = -w * w * s.X;
    s.a = select(B.a2.xyz, B.a1.xyz, i == 0u);
    s.da = vec3f(0.0);
    return s;
  }
  let dt = B.tab.y;
  let uu = clamp((t - B.tab.x) / dt, 0.0, B.tab.z - 1.001);
  let j = u32(uu);
  let u = uu - f32(j);
  let o0 = j * 7u; let o1 = o0 + 7u;
  let n = hermite(track[o0].xyz, track[o0 + 1u].xyz, track[o1].xyz, track[o1 + 1u].xyz, u, dt);
  let dn = hermite(track[o0 + 1u].xyz, track[o0 + 2u].xyz, track[o1 + 1u].xyz, track[o1 + 2u].xyz, u, dt);
  let ddn = mix(track[o0 + 2u].xyz, track[o1 + 2u].xyz, u);
  let ka = 3u + i; let kd = 5u + i;
  s.X = R * n; s.V = R * dn; s.dV = R * ddn;
  s.a = hermite(track[o0 + ka].xyz, track[o0 + kd].xyz, track[o1 + ka].xyz, track[o1 + kd].xyz, u, dt);
  s.da = mix(track[o0 + kd].xyz, track[o1 + kd].xyz, u);
  return s;
}

// --- one moving Kerr-Schild hole (merger.hole_terms) -----------------------------------
struct KS { r: f32, H: f32, lt: f32, ls: vec3f };
struct KSD {
  k: KS,
  dH: vec3f, dlt: vec3f,
  dls: mat3x3f,              // column j: d/dx^j of l_s
  dtH: f32, dtlt: f32, dtls: vec3f,
};

fn kerr_r2(w: f32, u: f32) -> f32 {
  let q = sqrt(w * w + 4.0 * u * u);
  return select(2.0 * u * u / max(q - w, 1e-30), 0.5 * (w + q), w >= 0.0);
}

fn ks_basic(x: vec3f, X: vec3f, V: vec3f, m: f32, a: vec3f) -> KS {
  let s = x - X;
  let g = inverseSqrt(1.0 - dot(V, V));
  let kap = g * g / (g + 1.0);
  let sp = s + kap * dot(s, V) * V;
  let a2 = dot(a, a);
  let u = dot(a, sp);
  let r2 = kerr_r2(dot(sp, sp) - a2, u);
  let r = sqrt(r2);
  var o: KS;
  o.r = r;
  o.H = 2.0 * m * r * r2 / (r2 * r2 + u * u);
  let lp = SIGMA * (r2 * sp + r * cross(a, sp) + u * a) / (r * (r2 + a2));
  o.lt = g * (1.0 - dot(V, lp));
  o.ls = lp + kap * dot(lp, V) * V - g * V;
  return o;
}

fn ks_full(x: vec3f, X: vec3f, V: vec3f, m: f32, a: vec3f) -> KSD {
  let s = x - X;
  let g = inverseSqrt(1.0 - dot(V, V));
  let kap = g * g / (g + 1.0);
  let sp = s + kap * dot(s, V) * V;
  let a2 = dot(a, a);
  let u = dot(a, sp);
  let w = dot(sp, sp) - a2;
  let r2 = kerr_r2(w, u);
  let r = sqrt(r2);
  let den = r2 + a2;
  let Hden = r2 * r2 + u * u;
  let axs = cross(a, sp);
  let Nv = r2 * sp + r * axs + u * a;
  let Qd = r * den;
  let lp = SIGMA * Nv / Qd;
  var o: KSD;
  o.k.r = r;
  o.k.H = 2.0 * m * r * r2 / Hden;
  o.k.lt = g * (1.0 - dot(V, lp));
  o.k.ls = lp + kap * dot(lp, V) * V - g * V;
  // rest-frame gradients
  let dr = (sp * r2 + u * a) / (r * (2.0 * r2 - w));
  let dHp = 2.0 * m * (3.0 * r2 * dr * Hden - r * r2 * (4.0 * r * r2 * dr + 2.0 * u * a)) / (Hden * Hden);
  let dQ = dr * (3.0 * r2 + a2);
  var J: mat3x3f;                                    // column k: d'_k l'_s
  for (var k = 0; k < 3; k++) {
    var e = vec3f(0.0); e[k] = 1.0;
    let dNv = 2.0 * r * dr[k] * sp + r2 * e + dr[k] * axs + r * cross(a, e) + a[k] * a;
    J[k] = SIGMA * (dNv / Qd - Nv * dQ[k] / (Qd * Qd));
  }
  // global gradients: d_j = A_jk d'_k with A = 1 + kap V V^T
  o.dH = dHp + kap * V * dot(V, dHp);
  let VJ = J * V;
  for (var j = 0; j < 3; j++) {
    let dlp = J[j] + kap * V[j] * VJ;
    let vdl = dot(V, dlp);
    o.dlt[j] = -g * vdl;
    o.dls[j] = dlp + kap * vdl * V;
  }
  o.dtH = 0.0; o.dtlt = 0.0; o.dtls = vec3f(0.0);
  return o;
}

// d/dt at fixed x: the hole's motion (-V.grad) plus the turning of its velocity and spin
fn add_time_derivs(h: ptr<function, KSD>, x: vec3f, s: HoleState, m: f32) {
  let eps = 0.1;
  let hp = ks_basic(x, s.X, s.V + eps * s.dV, m, s.a + eps * s.da);
  let hm = ks_basic(x, s.X, s.V - eps * s.dV, m, s.a - eps * s.da);
  (*h).dtH = -dot(s.V, (*h).dH) + (hp.H - hm.H) / (2.0 * eps);
  (*h).dtlt = -dot(s.V, (*h).dlt) + (hp.lt - hm.lt) / (2.0 * eps);
  (*h).dtls = -((*h).dls * s.V) + (hp.ls - hm.ls) / (2.0 * eps);
}

// --- geodesic equations ----------------------------------------------------------------
struct Ray { t: f32, x: vec3f, ps: vec3f, Q: f32 };
struct Rhs { kt: f32, ks: vec3f, F: vec3f, dQ: f32, rnear: f32, rhole: f32, margin: f32 };

fn p_t(x: vec3f, ps: vec3f, Q: f32) -> f32 {
  if (B.b1.z > 0.5) { return Q - B.b1.x * (x.x * ps.y - x.y * ps.x); }
  return Q;
}

fn rhs(y: Ray) -> Rhs {
  let helical = B.b1.z > 0.5;
  let s1 = hole_state(0u, y.t);
  let s2 = hole_state(1u, y.t);
  var h1 = ks_full(y.x, s1.X, s1.V, B.b0.x, s1.a);
  var h2 = ks_full(y.x, s2.X, s2.V, B.b0.y, s2.a);
  if (!helical) {
    add_time_derivs(&h1, y.x, s1, B.b0.x);
    add_time_derivs(&h2, y.x, s2, B.b0.y);
  }
  let pt = p_t(y.x, y.ps, y.Q);
  // raise the index with the Woodbury identity (each l is null under eta)
  let A = h1.k.H; let Bh = h2.k.H;
  let lp = -h1.k.lt * pt + dot(h1.k.ls, y.ps);
  let mp = -h2.k.lt * pt + dot(h2.k.ls, y.ps);
  let lm = -h1.k.lt * h2.k.lt + dot(h1.k.ls, h2.k.ls);
  let den = 1.0 - A * Bh * lm * lm;
  let w1 = (A * lp - A * Bh * lm * mp) / den;
  let w2 = (Bh * mp - A * Bh * lm * lp) / den;
  var o: Rhs;
  o.kt = -pt + w1 * h1.k.lt + w2 * h2.k.lt;
  o.ks = y.ps - w1 * h1.k.ls - w2 * h2.k.ls;
  o.margin = den;
  let kl1 = o.kt * h1.k.lt + dot(o.ks, h1.k.ls);
  let kl2 = o.kt * h2.k.lt + dot(o.ks, h2.k.ls);
  o.F = 0.5 * h1.dH * kl1 * kl1 + h1.k.H * kl1 * (o.kt * h1.dlt + transpose(h1.dls) * o.ks)
      + 0.5 * h2.dH * kl2 * kl2 + h2.k.H * kl2 * (o.kt * h2.dlt + transpose(h2.dls) * o.ks);
  o.dQ = 0.0;
  if (!helical) {
    o.dQ = 0.5 * h1.dtH * kl1 * kl1 + h1.k.H * kl1 * (o.kt * h1.dtlt + dot(o.ks, h1.dtls))
         + 0.5 * h2.dtH * kl2 * kl2 + h2.k.H * kl2 * (o.kt * h2.dtlt + dot(o.ks, h2.dtls));
  }
  o.rnear = min(h1.k.r / (2.0 * B.b0.x), h2.k.r / (2.0 * B.b0.y));
  o.rhole = min(h1.k.r, h2.k.r);
  return o;
}

fn advance(y: Ray, k: Rhs, h: f32) -> Ray {
  var o: Ray;
  o.t = y.t + h * k.kt; o.x = y.x + h * k.ks; o.ps = y.ps + h * k.F; o.Q = y.Q + h * k.dQ;
  return o;
}

// the light's energy measured by the disk gas (Keplerian about the total mass, around z)
fn emitted_energy(t: f32, x: vec3f, ps: vec3f, pt: f32) -> f32 {
  let rho = length(x.xy);
  let Om = pow(rho, -1.5);
  let Ks = vec3f(-Om * x.y, Om * x.x, 0.0);
  var gKK = -1.0 + dot(Ks, Ks);
  let s1 = hole_state(0u, t);
  let s2 = hole_state(1u, t);
  let h1 = ks_basic(x, s1.X, s1.V, B.b0.x, s1.a);
  let h2 = ks_basic(x, s2.X, s2.V, B.b0.y, s2.a);
  let c1 = h1.lt + dot(h1.ls, Ks);
  let c2 = h2.lt + dot(h2.ls, Ks);
  gKK += h1.H * c1 * c1 + h2.H * c2 * c2;
  let ut = inverseSqrt(max(-gKK, 1e-12));
  return -ut * (pt + Om * (x.x * ps.y - x.y * ps.x));
}

@compute @workgroup_size(8, 8)
fn trace_binary(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.v0.x);
  let H = u32(U.v0.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let idx = gid.y * W + gid.x;
  let ndc = vec2f((f32(gid.x) + 0.5) / U.v0.x * 2.0 - 1.0, 1.0 - (f32(gid.y) + 0.5) / U.v0.y * 2.0);
  let sa = ndc.x * U.v0.z * U.v0.w;
  let sb = ndc.y * U.v0.z;
  // the photon arrives moving along -d, d = (fwd + a right + b up) / |...|; camera energy 1
  let p = B.pu - (B.pf + sa * B.pr + sb * B.pup) / sqrt(1.0 + sa * sa + sb * sb);
  var y: Ray;
  y.t = 0.0;
  y.x = B.cam.xyz;
  y.ps = p.yzw;
  y.Q = p.x;
  if (B.b1.z > 0.5) { y.Q = p.x + B.b1.x * (y.x.x * y.ps.y - y.x.y * y.ps.x); }

  let r_esc = B.b1.w;
  let max_steps = u32(B.b2.y);
  var order = 0.0;
  for (var step = 0u; step < max_steps; step++) {
    let k1 = rhs(y);
    if (k1.rnear < 0.5 || k1.margin < MIN_MARGIN || bad(k1.kt) || bad(k1.ks.x) || bad(k1.F.x)) {
      out0[idx] = vec4f(0.0, 0.0, 0.0, K_HOLE);
      return;
    }
    let R2 = dot(y.x, y.x);
    if (R2 > r_esc * r_esc && (y.x.z * k1.ks.z <= 0.0 || R2 > 1.1025 * U.v8.y * U.v8.y)) {
      out0[idx] = vec4f(0.0, 0.0, 0.0, K_SKY);
      out1[idx] = vec4f(-normalize(k1.ks), 0.0);      // backward, the ray moves along -k
      return;
    }
    let frac = B.b2.x * (1.0 + clamp((k1.rhole - 30.0) / 30.0, 0.0, 4.0));
    let speed = max(length(k1.ks), abs(k1.kt));
    let h = -frac * k1.rhole / speed;
    let k2 = rhs(advance(y, k1, 0.5 * h));
    let k3 = rhs(advance(y, k2, 0.5 * h));
    let k4 = rhs(advance(y, k3, h));
    var yn: Ray;
    yn.t = y.t + h / 6.0 * (k1.kt + 2.0 * k2.kt + 2.0 * k3.kt + k4.kt);
    yn.x = y.x + h / 6.0 * (k1.ks + 2.0 * k2.ks + 2.0 * k3.ks + k4.ks);
    yn.ps = y.ps + h / 6.0 * (k1.F + 2.0 * k2.F + 2.0 * k3.F + k4.F);
    yn.Q = y.Q + h / 6.0 * (k1.dQ + 2.0 * k2.dQ + 2.0 * k3.dQ + k4.dQ);
    if ((y.x.z > 0.0) != (yn.x.z > 0.0)) {
      let f = y.x.z / (y.x.z - yn.x.z);
      let xc = mix(y.x, yn.x, f);
      let rho = length(xc.xy);
      if (rho >= U.v8.x && rho <= U.v8.y) {
        let tc = mix(y.t, yn.t, f);
        let pc = mix(y.ps, yn.ps, f);
        let Qc = mix(y.Q, yn.Q, f);
        let opz = emitted_energy(tc, xc, pc, p_t(xc, pc, Qc));
        let F = disk_flux(rho) / (opz * opz * opz * opz);
        let phi = atan2(xc.y, xc.x);
        out0[idx] = vec4f(log(rho), phi - TAU * floor(phi / TAU), F, order);
        out1[idx] = vec4f(1.0 / opz, 0.0, 0.0, 0.0);
        if (F > 0.0 && !bad(F)) {
          let bin = u32(clamp((log2(F) - HIST_LO) * HIST_PER, 0.0, f32(HIST_BINS - 1u)));
          atomicAdd(&hist[bin], 1u);
          atomicAdd(&hist[HIST_BINS], 1u);
        }
        return;
      }
      order += 1.0;
    }
    y = yn;
  }
  out0[idx] = vec4f(0.0, 0.0, 0.0, K_HOLE);
}
