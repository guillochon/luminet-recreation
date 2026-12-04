// Auto exposure: the brightest point sets full density, unless that would leave less
// of the disk at full density than in Luminet's drawing (as blackhole.stipple).
@group(0) @binding(0) var<uniform> UR: Uniforms;
@group(0) @binding(1) var<storage, read_write> rhist: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> expo: array<f32>;

@compute @workgroup_size(1)
fn resolve() {
  let total = atomicLoad(&rhist[HIST_BINS]);
  if (total == 0u) { return; }
  let want = max(f32(total) * 0.0105, 1.0);
  var cum = 0.0;
  var top = -1.0;
  var q = -1.0;
  var q90 = -1.0;
  let want90 = max(f32(total) * 0.10, 1.0);
  for (var i = i32(HIST_BINS) - 1; i >= 0; i--) {
    let c = f32(atomicLoad(&rhist[u32(i)]));
    if (c > 0.0 && top < 0.0) { top = f32(i) + 1.0; }
    if (c > 0.0 && cum + c >= want && q < 0.0) {
      q = f32(i) + 1.0 - (want - cum) / c;
    }
    if (c > 0.0 && cum + c >= want90 && q90 < 0.0) {
      q90 = f32(i) + 1.0 - (want90 - cum) / c;
    }
    cum += c;
  }
  let fmax = exp2(top / HIST_PER + HIST_LO);
  let fq = exp2(q / HIST_PER + HIST_LO);
  let goal = min(fmax, fq * UR.v15.y);
  // Auto contrast: Luminet's contrast suits his view, where Doppler beaming spreads the
  // brightness over a wide range. Where the spread is narrower (face-on, say), raise
  // dot_gamma until the 90th-percentile disk pixel is no denser than in his drawing.
  var gam = UR.v11.y;
  if (UR.v16.x > 0.5) {
    let f90 = exp2(q90 / HIST_PER + HIST_LO) / goal * UR.v10.w;
    if (f90 < 0.999) {
      let need = log(UR.v16.y / UR.v11.x) / log(f90);
      gam = clamp(max(gam, need), gam, 8.0);
    } else {
      gam = 8.0;
    }
  }
  let prev = expo[0];
  if (prev <= 0.0 || UR.v15.z >= 1.0) {
    expo[0] = goal;
    expo[1] = gam;
  } else {
    expo[0] = exp(mix(log(prev), log(goal), UR.v15.z));
    expo[1] = mix(expo[1], gam, UR.v15.z);
  }
}
