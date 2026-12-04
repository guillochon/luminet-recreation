// Kerr ray tracer: one backward light ray per pixel, from a camera at rest in the
// local zero-angular-momentum frame (optionally boosted), through the geometry of a
// spinning black hole, to the thin equatorial disk, the hole or the sky.
//
// Same scheme as flyby.py's trace_rays, but with momenta in units of the energy the
// camera measures. In Mino time lambda, with x = 1/r,
//   x'' = 2 A x (E + A x^2) - Q x (1 - 3x + 2 a^2 x^2),   A = a^2 E - a L, Q = Qc + (L - a E)^2
// and the angular motion is a point N = (sin th cos ph, sin th sin ph, cos th) on the
// unit sphere obeying N'' = a^2 E^2 u z - (a^2 E^2 u^2 + |N'|^2) N, which has no singularity
// at the poles. The rest of dphi/dlambda (frame dragging) is integrated separately.

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> flux_table: array<f32>;
@group(0) @binding(2) var<storage, read_write> out0: array<vec4f>;   // ln r, phi, observed flux, kind
@group(0) @binding(3) var<storage, read_write> out1: array<vec4f>;   // sky direction, or (1/(1+z), 0, 0)
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;

fn disk_flux(r: f32) -> f32 {
  let n = U.v9.z;
  let t = clamp((log(r) - U.v9.x) / (U.v9.y - U.v9.x), 0.0, 1.0) * (n - 1.0);
  let i = min(u32(t), u32(n) - 2u);
  let f = t - f32(i);
  return mix(flux_table[i], flux_table[i + 1u], f);
}

struct Deriv { ax: f32, aN: vec3f };

fn acc(x: f32, N: vec3f, V: vec3f, A: f32, Q: f32, E: f32, a2: f32) -> Deriv {
  let u = N.z;
  let aE2 = a2 * E * E;
  var d: Deriv;
  d.ax = 2.0 * A * x * (E + A * x * x) - Q * x * (1.0 - 3.0 * x + 2.0 * a2 * x * x);
  d.aN = -(aE2 * u * u + dot(V, V)) * N + vec3f(0.0, 0.0, aE2 * u);
  return d;
}

// regular part of dphi/dlambda: frame dragging
fn drag(x: f32, A: f32, E: f32, a: f32) -> f32 {
  let D = 1.0 - 2.0 * x + a * a * x * x;
  return -a * E + a * (E + A * x * x) / max(D, 1e-6);
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.v0.x);
  let H = u32(U.v0.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let idx = gid.y * W + gid.x;

  // view direction -> photon direction in the camera frame (energy 1)
  let ndc = vec2f((f32(gid.x) + 0.5) / U.v0.x * 2.0 - 1.0, 1.0 - (f32(gid.y) + 0.5) / U.v0.y * 2.0);
  let D = U.fwd.xyz + (ndc.x * U.v0.z * U.v0.w) * U.right.xyz + (ndc.y * U.v0.z) * U.up.xyz;
  let k = -normalize(D);
  var pt = 1.0;
  var p = k;
  let vv = U.beta.w;
  if (vv > 0.0) {                                   // boost to the ZAMO frame
    let g = inverseSqrt(1.0 - vv);
    let kv = dot(k, U.beta.xyz);
    pt = g * (1.0 + kv);
    p = k + ((g - 1.0) * kv / vv + g) * U.beta.xyz;
  }
  let a = U.v1.w;
  let a2 = a * a;
  let u0 = U.v1.y;
  let s0 = U.v3.z;
  // Constants of motion, in units of the energy the camera measures (rather than per
  // unit energy at infinity, which can be zero or negative inside the ergosphere):
  // E = -p_t, L = p_phi, Carter's Qc.
  let E = U.v2.z * pt + U.v2.w * U.v3.x * p.z;
  let L = U.v3.x * p.z;
  let ps = U.v3.y * p.z;                            // L / sin(theta), finite on the axis
  let Qc = U.v2.x * p.y * p.y + u0 * u0 * (ps * ps - a2 * E * E);
  let A = a2 * E - a * L;
  let Q = Qc + (L - a * E) * (L - a * E);
  let drdl = sqrt(U.v2.x * U.v2.y) * p.x;
  let dthdl = sqrt(U.v2.x) * p.y;

  var x = 1.0 / U.v1.x;
  var vx = x * x * drdl;                            // backward ray
  var N = vec3f(s0, 0.0, u0);
  var V = vec3f(-u0 * dthdl, -ps, s0 * dthdl);  // backward ray: phi runs backward
  var Ip = 0.0;
  let xh = U.v3.w;
  let h = U.v8.z / max(sqrt(max(Q, 0.0)), max(abs(E), 0.05));
  let max_steps = u32(U.v8.w);
  var order = 0.0;

  for (var step = 0u; step < max_steps; step++) {
    let k1 = acc(x, N, V, A, Q, E, a2);
    let x2 = x + 0.5 * h * vx;           let N2 = N + 0.5 * h * V;
    let x2v = vx + 0.5 * h * k1.ax;      let N2v = V + 0.5 * h * k1.aN;
    let k2 = acc(x2, N2, N2v, A, Q, E, a2);
    let x3 = x + 0.5 * h * x2v;          let N3 = N + 0.5 * h * N2v;
    let x3v = vx + 0.5 * h * k2.ax;      let N3v = V + 0.5 * h * k2.aN;
    let k3 = acc(x3, N3, N3v, A, Q, E, a2);
    let x4 = x + h * x3v;                let N4 = N + h * N3v;
    let x4v = vx + h * k3.ax;            let N4v = V + h * k3.aN;
    let k4 = acc(x4, N4, N4v, A, Q, E, a2);
    let xn = x + h / 6.0 * (vx + 2.0 * x2v + 2.0 * x3v + x4v);
    var Nn = N + h / 6.0 * (V + 2.0 * N2v + 2.0 * N3v + N4v);
    vx = vx + h / 6.0 * (k1.ax + 2.0 * k2.ax + 2.0 * k3.ax + k4.ax);
    V = V + h / 6.0 * (k1.aN + 2.0 * k2.aN + 2.0 * k3.aN + k4.aN);
    Nn = normalize(Nn);
    V = V - dot(V, Nn) * Nn;
    var Ipn = Ip;
    if (xn < xh) {
      Ipn = Ip + h / 6.0 * (drag(x, A, E, a) + 2.0 * drag(x2, A, E, a) + 2.0 * drag(x3, A, E, a) + drag(x4, A, E, a));
    }

    if ((N.z > 0.0) != (Nn.z > 0.0) && x > 0.0 && x < xh) {      // through the disk plane
      let f = N.z / (N.z - Nn.z);
      let r = 1.0 / (x + f * (xn - x));
      if (r >= U.v8.x && r <= U.v8.y) {
        let Nc = mix(N, Nn, f);
        let phi = U.v1.z - (mix(Ip, Ipn, f) - atan2(Nc.y, Nc.x));
        let om = 1.0 / (pow(r, 1.5) + a);
        let ut = inverseSqrt(max(1.0 - 2.0 / r + 4.0 * a * om / r - (r * r + a2 + 2.0 * a2 / r) * om * om, 1e-9));
        let opz = ut * (E - om * L);                               // 1 + z: emitted / camera-measured energy
        let F = disk_flux(r) / (opz * opz * opz * opz);
        out0[idx] = vec4f(log(r), phi - TAU * floor(phi / TAU), F, order);
        out1[idx] = vec4f(1.0 / opz, 0.0, 0.0, 0.0);
        if (F > 0.0) {
          let bin = u32(clamp((log2(F) - HIST_LO) * HIST_PER, 0.0, f32(HIST_BINS - 1u)));
          atomicAdd(&hist[bin], 1u);
          atomicAdd(&hist[HIST_BINS], 1u);
        }
        return;
      }
      order += 1.0;
    }
    if (xn >= xh) {
      out0[idx] = vec4f(0.0, 0.0, 0.0, K_HOLE);
      return;
    }
    if (xn < 0.0) {                                                // reached infinity (x = 0) during this step
      let f = x / (x - xn);
      let Ni = normalize(mix(N, Nn, f));
      let ph = U.v1.z - (mix(Ip, Ipn, f) - atan2(Ni.y, Ni.x));
      let st = sqrt(max(1.0 - Ni.z * Ni.z, 0.0));
      out0[idx] = vec4f(0.0, 0.0, 0.0, K_SKY);
      out1[idx] = vec4f(st * cos(ph), st * sin(ph), Ni.z, 0.0);
      return;
    }
    x = xn; N = Nn; Ip = Ipn;
  }
  out0[idx] = vec4f(0.0, 0.0, 0.0, K_HOLE);                       // still orbiting: count as captured
}
