// Shared by every pass. All fields are vec4 so the layout is the same in WGSL and JS.
struct Uniforms {
  v0: vec4f,     // res.x, res.y, tan(fov/2), aspect
  v1: vec4f,     // camera r, cos(theta), phi; spin a
  v2: vec4f,     // camera Sigma, Delta, ZAMO lapse alpha, frame dragging omega
  v3: vec4f,     // camera varpi (cylindrical radius), sqrt(A/Sigma), sin(theta), 1/r_horizon
  fwd: vec4f,    // camera axes, as components along the local ZAMO (r, theta, phi) axes
  right: vec4f,
  up: vec4f,
  beta: vec4f,   // camera velocity relative to the ZAMO, same axes; w = |beta|^2
  v8: vec4f,     // r_in, r_out, ray step, max steps
  v9: vec4f,     // ln r_in, ln r_out, flux table size, mode (0 ink, 1 glow)
  v10: vec4f,    // disk time (M), dot diameter (px), dot spacing at full density (px), exposure
  v11: vec4f,    // dot_gain, dot_gamma, dot_cap, background_density
  v12: vec4f,    // band_depth, ln(ring_step), stars, shear limit
  paper: vec4f,
  ink: vec4f,
  v15: vec4f,    // texture strength, 1/full, exposure smoothing, cell size / dot spacing
  v16: vec4f,    // auto contrast (0/1), its target density at the 90th-percentile disk pixel, ring density floor, 0
};

const PI = 3.14159265358979;
const TAU = 6.28318530717959;
const HIST_BINS = 256u;
const HIST_LO = -48.0;      // log2 of the faintest binned brightness
const HIST_PER = 4.0;       // bins per factor of 2

// Kind of thing each pixel shows (w of the first trace buffer):
// >= 0 the disk, seen in that image order (0 direct, 1 secondary, ...)
const K_HOLE = -1.0;
const K_SKY = -2.0;

fn hash_u(x: u32) -> u32 {
  var v = x * 747796405u + 2891336453u;
  v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
  return (v >> 22u) ^ v;
}
fn hash3(a: u32, b: u32, c: u32) -> u32 {
  return hash_u(a ^ hash_u(b ^ hash_u(c)));
}
fn rnd(h: u32) -> f32 {
  return f32(h >> 8u) * (1.0 / 16777216.0);
}
