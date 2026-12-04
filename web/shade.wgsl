// Turns the traced disk coordinates into the picture: either Luminet-style ink dots
// on dark paper, or a plain glow.
//
// Ink dots are attached to the disk. They live on a hierarchy of grids in (ln r, phi),
// level k having cells 2^-k the size of level 0. Each cell holds one dot: either its
// parent cell's dot, if that falls inside it, or a new one jittered inside it. A dot's
// "birth" level is where it first appears, so the dots of levels <= k are a well-spread
// subset of those of level k + 1. The local dot spacing (from brightness, as in
// blackhole.stipple: spacing ~ 1/sqrt(density)) picks a fractional level, and dots
// born at the next level fade in by rank. Moving the camera changes the level smoothly,
// so dots stay put on the gas instead of flickering.
//
// The dots orbit with the gas. Differential rotation shears any pattern, so two copies
// of the pattern alternate: each is laid down, rides the flow for a while and fades
// out, crossfading with the other (the period scales with each radius band's shear rate).

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> tr0: array<vec4f>;
@group(0) @binding(2) var<storage, read> tr1: array<vec4f>;
@group(0) @binding(3) var<storage, read> expo: array<f32>;

const N0 = 16;                       // level-0 cells around the disk
const D0 = 0.392699081698724;        // TAU / N0: level-0 cell size in ln r and phi
const MAX_LEVEL = 17;
const SEARCH = 2;                    // cells searched on each side of the pixel's cell

struct VSOut { @builtin(position) pos: vec4f };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VSOut {
  var o: VSOut;
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

fn texel(p: vec2i) -> vec4f {
  let W = i32(U.v0.x);
  let H = i32(U.v0.y);
  let q = clamp(p, vec2i(0), vec2i(W - 1, H - 1));
  return tr0[u32(q.y * W + q.x)];
}

fn wrap_pi(d: f32) -> f32 {
  return d - TAU * floor(d / TAU + 0.5);
}

// derivative of (ln r, phi) along one screen axis at p, using neighbors of the same image order
fn diff(p: vec2i, c: vec4f, dir: vec2i) -> vec3f {
  let f = texel(p + dir);
  let b = texel(p - dir);
  let okf = f.w == c.w;
  let okb = b.w == c.w;
  if (okf && okb) { return vec3f(0.5 * (f.x - b.x), 0.5 * wrap_pi(f.y - b.y), 1.0); }
  if (okf) { return vec3f(f.x - c.x, wrap_pi(f.y - c.y), 1.0); }
  if (okb) { return vec3f(c.x - b.x, wrap_pi(c.y - b.y), 1.0); }
  return vec3f(0.0);
}

fn density(F: f32, xi: f32) -> f32 {
  let ref_ = expo[0] / U.v10.w;
  if (ref_ <= 0.0) { return 0.0; }
  let band = 1.0 + U.v12.x * cos(TAU * (xi - U.v9.x) / U.v12.y);
  let d = min(U.v11.x * pow(max(F / ref_, 0.0), expo[1]), U.v11.z) * band + U.v11.w;
  return min(d, 1.0);
}

struct Dot { f: vec2f, birth: i32, id: u32 };

// the dot of cell (cx, cy) at level K
fn cell_dot(cx: i32, cy: i32, K: i32, salt: u32) -> Dot {
  var ci = vec2i(cx >> u32(K), cy >> u32(K));
  var h = hash3(bitcast<u32>(ci.x), bitcast<u32>(ci.y), salt);
  var f = vec2f(0.2 + 0.6 * rnd(h), 0.2 + 0.6 * rnd(hash_u(h)));
  var birth = 0;
  for (var k = 1; k <= K; k++) {
    let bit = vec2i(select(0, 1, f.x >= 0.5), select(0, 1, f.y >= 0.5));
    ci = ci * 2 + bit;
    f = f * 2.0 - vec2f(bit);
    let ak = vec2i(cx >> u32(K - k), cy >> u32(K - k));
    if (ci.x != ak.x || ci.y != ak.y) {
      ci = ak;
      h = hash3(bitcast<u32>(ak.x), bitcast<u32>(ak.y), salt + u32(k) * 0x9E3779B9u);
      f = vec2f(0.2 + 0.6 * rnd(h), 0.2 + 0.6 * rnd(hash_u(h)));
      birth = k;
    }
  }
  var d: Dot;
  d.f = f; d.birth = birth; d.id = h;
  return d;
}

fn omega_disk(r: f32) -> f32 {
  return 1.0 / (pow(r, 1.5) + U.v1.w);
}
// d(phi)/d(ln r) shear per unit time from differential rotation
fn shear_rate(r: f32) -> f32 {
  let om = omega_disk(r);
  return 1.5 * pow(r, 1.5) * om * om;
}

fn coverage(dist: f32, R: f32) -> f32 {
  return clamp(R + 0.5 - dist, 0.0, 1.0);
}

// ink coverage at a pixel whose disk coordinates are (xi, phi), with Jacobian
// J = (dxi/dx, dxi/dy, dphi/dx, dphi/dy) per pixel, observed flux F
fn ink_dots(xi: f32, phi: f32, J: vec4f, F: f32, order: f32) -> f32 {
  let det0 = J.x * J.w - J.y * J.z;
  if (abs(det0) < 1e-14) { return 0.0; }
  var d = density(F, xi);
  if (order >= 1.0) { d = max(d, U.v16.z); }      // Luminet inked the thin secondary ring boldly
  if (d <= 0.0) { return 0.0; }
  let spacing_px = U.v10.z / sqrt(d);
  let cell_disk = spacing_px * U.v15.w * sqrt(abs(det0));
  let L = log2(D0 / cell_disk);
  var K = 0;
  var fade_in = 1.0;          // fraction of the newest level's dots shown
  var base = 1.0;             // fraction of level-0 dots shown, when even level 0 is too dense
  if (L < 0.0) {
    base = exp2(2.0 * L);
  } else {
    let Kf = floor(L);
    K = min(i32(Kf) + 1, MAX_LEVEL);
    fade_in = select((exp2(2.0 * (L - Kf)) - 1.0) / 3.0, 1.0, i32(Kf) + 1 > MAX_LEVEL);
  }
  let DK = D0 / f32(1 << u32(K));
  let NK = N0 << u32(K);
  let R = 0.5 * U.v10.y;
  let reach = R * 1.6 + 1.0;
  let r = exp(xi);
  let om = omega_disk(r);
  let sr = shear_rate(r);
  let exi = reach * length(J.xy);
  let t = U.v10.x;
  var ink = 0.0;
  let b_lo = i32(floor((xi - exi) / D0));
  let b_hi = min(i32(floor((xi + exi) / D0)), b_lo + 1);
  for (var j = 0; j < 2; j++) {
    for (var b = b_lo; b <= b_hi; b++) {
      // this radius band's copy j of the pattern: when it was laid down, and its weight now
      let rb = exp((f32(b) + 0.5) * D0);
      let P = U.v12.w / shear_rate(rb);
      let ph = t / P + 0.5 * f32(j);
      let epoch = floor(ph);
      // mostly one copy at a time (best spacing), crossfading over part of the period
      let w = smoothstep(0.3, 0.7, 1.0 - abs(2.0 * (ph - epoch) - 1.0));
      if (w < 0.002) { continue; }
      let age = (ph - epoch) * P;
      let salt = hash3(bitcast<u32>(i32(epoch)), u32(j) + 7u, 0x5bd1e995u);
      var php = phi - om * age;                       // where this gas was when the pattern was laid down
      php = php - TAU * floor(php / TAU);
      let Jp = vec4f(J.x, J.y, J.z + sr * age * J.x, J.w + sr * age * J.y);
      let det = Jp.x * Jp.w - Jp.y * Jp.z;
      let inv = vec4f(Jp.w, -Jp.y, -Jp.z, Jp.x) / det;   // d(px)/d(xi, phi)
      let ephi = reach * length(Jp.zw);
      let cx0 = i32(floor(xi / DK));
      let cy0 = i32(floor(php / DK));
      let band_lo = b << u32(K);
      let band_hi = ((b + 1) << u32(K)) - 1;
      let x_lo = max(max(i32(floor((xi - exi) / DK)), cx0 - SEARCH), band_lo);
      let x_hi = min(min(i32(floor((xi + exi) / DK)), cx0 + SEARCH), band_hi);
      let y_lo = max(i32(floor((php - ephi) / DK)), cy0 - SEARCH);
      let y_hi = min(i32(floor((php + ephi) / DK)), cy0 + SEARCH);
      for (var cx = x_lo; cx <= x_hi; cx++) {
        for (var cy = y_lo; cy <= y_hi; cy++) {
          let cyw = ((cy % NK) + NK) % NK;
          let dt = cell_dot(cx, cyw, K, salt);
          let rank = rnd(hash_u(dt.id ^ 0x68bc21ebu));
          let wrank = rnd(hash_u(dt.id ^ 0x02e5be93u));
          if (wrank >= w) { continue; }
          if (K == 0) {
            if (rank >= base) { continue; }
          } else if (dt.birth == K && rank >= fade_in) {
            continue;
          }
          let cxi = (f32(cx) + dt.f.x) * DK;
          if (cxi < U.v9.x || cxi > U.v9.y) { continue; }   // dot centers lie on the disk
          let dd = vec2f(cxi - xi, (f32(cy) + dt.f.y) * DK - php);
          let o = vec2f(inv.x * dd.x + inv.y * dd.y, inv.z * dd.x + inv.w * dd.y);
          let hs = hash_u(dt.id ^ 0x1b873593u);
          let Rd = R * exp(0.10 * (rnd(hs) + rnd(hash_u(hs)) - 1.0) * 2.4);
          let ang = TAU * rnd(hash_u(hs ^ 0xcc9e2d51u));
          let off = (0.08 + 0.17 * rnd(hash_u(hs ^ 0x85ebca6bu))) * 2.0 * Rd;
          let lobe = o - off * vec2f(cos(ang), sin(ang));
          let c = max(coverage(length(o), Rd), coverage(length(lobe), 0.7 * Rd));
          ink = max(ink, c);
          if (ink >= 1.0) { return 1.0; }
        }
      }
    }
  }
  return ink;
}

fn value_noise(p: vec2f, salt: u32) -> f32 {
  let i = vec2i(floor(p));
  let f = fract(p);
  let s = f * f * (3.0 - 2.0 * f);
  let a = rnd(hash3(bitcast<u32>(i.x), bitcast<u32>(i.y), salt));
  let b = rnd(hash3(bitcast<u32>(i.x + 1), bitcast<u32>(i.y), salt));
  let c = rnd(hash3(bitcast<u32>(i.x), bitcast<u32>(i.y + 1), salt));
  let d = rnd(hash3(bitcast<u32>(i.x + 1), bitcast<u32>(i.y + 1), salt));
  return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

// lensed background stars, sized in screen pixels
fn stars(p: vec2i, dir: vec3f, glow: bool) -> f32 {
  let n = 36.0;
  let c = floor(dir * n);
  let ci = vec3i(c);
  let h = hash3(bitcast<u32>(ci.x), bitcast<u32>(ci.y), bitcast<u32>(ci.z) ^ 0xabcdefu);
  if (rnd(h) > 0.5) { return 0.0; }
  let sp = normalize((c + vec3f(0.2 + 0.6 * rnd(hash_u(h)), 0.2 + 0.6 * rnd(hash_u(h + 1u)), 0.2 + 0.6 * rnd(hash_u(h + 2u)))) / n);
  // angular size of this pixel, from a neighbor that also sees the sky
  var fp = 2.0 * U.v0.z / U.v0.y;
  let nb = texel(p + vec2i(1, 0));
  if (nb.w == K_SKY) {
    let W = i32(U.v0.x);
    let q = clamp(p + vec2i(1, 0), vec2i(0), vec2i(W - 1, i32(U.v0.y) - 1));
    let d2 = tr1[u32(q.y * W + q.x)].xyz;
    fp = max(acos(clamp(dot(dir, d2), -1.0, 1.0)), 1e-7);
  }
  let dist_px = acos(clamp(dot(dir, sp), -1.0, 1.0)) / fp;
  let b = rnd(hash_u(h ^ 0x51ed27u));
  let R = select(0.5 * U.v10.y * (0.7 + 0.6 * b), 0.6 + 1.2 * b * b, glow);
  return coverage(dist_px, R) * select(1.0, 0.25 + 0.75 * b * b, glow);
}

fn glow_color(b: f32) -> vec3f {
  let t = 1.0 - exp(-1.6 * b);
  let c1 = vec3f(0.55, 0.12, 0.03);
  let c2 = vec3f(1.0, 0.55, 0.18);
  let c3 = vec3f(1.0, 0.93, 0.80);
  if (t < 0.5) { return mix(vec3f(0.0), c1, t * 2.0) * (0.3 + 1.4 * t); }
  if (t < 0.85) { return mix(c1, c2, (t - 0.5) / 0.35); }
  return mix(c2, c3, (t - 0.85) / 0.15);
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = vec2i(pos.xy);
  let c = texel(p);
  let glow = U.v9.w > 0.5;

  if (glow) {
    var col = vec3f(0.0);
    if (c.w >= 0.0) {
      col = glow_color(0.6 * c.z / max(expo[0], 1e-30) * U.v10.w);
    } else if (c.w == K_SKY && U.v12.z > 0.5) {
      let W = i32(U.v0.x);
      col = vec3f(stars(p, tr1[u32(p.y * W + p.x)].xyz, true));
    }
    return vec4f(col, 1.0);
  }

  // Ink. Pixels off the disk but near it borrow a nearby disk pixel's coordinates,
  // extended linearly, so dots along the disk's edges are drawn whole.
  var anchor = p;
  var a = c;
  if (c.w < 0.0) {
    let R = i32(ceil(0.5 * U.v10.y * 1.6 + 1.0));
    var best = 1e9;
    for (var dy = -R; dy <= R; dy++) {
      for (var dx = -R; dx <= R; dx++) {
        let d2 = f32(dx * dx + dy * dy);
        if (d2 >= best || d2 > f32(R * R) || (dx == 0 && dy == 0)) { continue; }
        let q = texel(p + vec2i(dx, dy));
        if (q.w >= 0.0) { best = d2; anchor = p + vec2i(dx, dy); a = q; }
      }
    }
  }
  var ink = 0.0;
  if (a.w >= 0.0) {
    let gx = diff(anchor, a, vec2i(1, 0));
    let gy = diff(anchor, a, vec2i(0, 1));
    if (gx.z > 0.0 && gy.z > 0.0) {
      let J = vec4f(gx.x, gy.x, gx.y, gy.y);
      let o = vec2f(p - anchor);
      let xi = a.x + J.x * o.x + J.y * o.y;
      let phi = a.y + J.z * o.x + J.w * o.y;
      ink = ink_dots(xi, phi, J, a.z, a.w);
    }
  }
  if (c.w == K_SKY && U.v12.z > 0.5) {
    let W = i32(U.v0.x);
    ink = max(ink, 0.8 * stars(p, tr1[u32(p.y * W + p.x)].xyz, false));
  }

  // paper: fine grain, mid-scale mottle, slow drift (fixed on the screen)
  let pf = vec2f(p);
  let tex = U.v15.x / 255.0 * (
      3.5 * (rnd(hash3(bitcast<u32>(p.x), bitcast<u32>(p.y), 17u)) - 0.5) * 2.0
    + 2.1 * (value_noise(pf / 9.0, 3u) - 0.5) * 2.0
    + 2.8 * (value_noise(pf / 260.0, 5u) - 0.5) * 2.0);
  // paper fibers eat a little into dot edges
  let rough = 0.07 * (value_noise(pf / 1.7, 11u) - 0.5) * 2.0;
  ink = clamp(ink * (1.0 + rough), 0.0, 1.0);
  let col = mix(U.paper.rgb, U.ink.rgb, ink) + vec3f(tex);
  return vec4f(col, 1.0);
}
