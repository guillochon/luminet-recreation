import { isco, horizon, fluxTable, toBL, fromBL, cameraFrame } from './physics.js';

// ---------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------
const S = {
  mode: 'ink',            // 'ink' or 'glow'
  spin: 0,
  autoRin: true,
  rIn: 6,
  rOut: 400,
  sharpEdge: true,
  fov: 50,
  beta: 0,                // camera speed through the local frame, as a fraction of c (along the view)
  timeRate: 4,            // disk time, in M per second
  paused: false,
  exposure: 1,
  dotSize: 2.6,           // dot diameter, in render pixels
  dotGain: 2.2,
  dotGamma: 1.3,
  dotCap: 0.96,
  background: 0.0047,
  banded: true,
  boldRing: true,         // ink the secondary (and higher) images at least 0.3 dense, as Luminet's ring
  autoContrast: true,     // raise dot_gamma where the brightness range is narrower than in Luminet's view
  stars: false,
  texture: 1,
  renderScale: 1,         // render pixels per CSS pixel
  step: 0.03,             // ray step, in radians of orbital angle
  cellFactor: 1.0,        // dot-grid cell size / Poisson-disk spacing
};
const PAPER = [0x22 / 255, 0x1f / 255, 0x1b / 255];
const INK = [0xec / 255, 0xe7 / 255, 0xcf / 255];

const PRESETS = {
  'Luminet 1979': { spin: 0, autoRin: true },
  'Spinning (a = 0.9)': { spin: 0.9, autoRin: true },
  'Maximal spin (a = 0.998)': { spin: 0.998, autoRin: true },
  'Retrograde (a = -0.9)': { spin: -0.9, autoRin: true },
  'Truncated disk (r_in = 14M)': { spin: 0, autoRin: false, rIn: 14 },
};

// ---------------------------------------------------------------------------------
// Camera: free flight. Position and axes are kept in Cartesian coordinates around the
// hole (z along the spin axis) and turned into the local frame of a zero-angular-
// momentum observer at that point each frame.
// ---------------------------------------------------------------------------------
const cam = { pos: [0, 0, 0], fwd: [1, 0, 0], up: [0, 0, 1], vel: [0, 0, 0], speedMul: 1 };

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => mul(a, 1 / Math.hypot(...a));
function rotate(v, k, ang) {           // Rodrigues
  const c = Math.cos(ang), s = Math.sin(ang);
  return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c)));
}
function orthonormalize() {
  cam.fwd = norm(cam.fwd);
  cam.up = norm(sub(cam.up, mul(cam.fwd, dot(cam.up, cam.fwd))));
}
function lookAtHole() {
  cam.fwd = norm(mul(cam.pos, -1));
  level();
}
function level() {
  let up = [0, 0, 1];
  if (Math.abs(dot(up, cam.fwd)) > 0.999) up = [0, 1, 0];
  cam.up = up;
  orthonormalize();
}
function resetView() {
  // Luminet's viewpoint: 10 degrees above the disk, approaching side on the left
  cam.pos = fromBL(70, Math.cos(80 * Math.PI / 180), Math.PI, S.spin);
  cam.vel = [0, 0, 0];
  if (rows.length) setSetting('fov', 50);
  lookAtHole();
  markTrace();
}
function minRadius() {
  return horizon(S.spin) * 1.02 + 0.03;
}

// ---------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------
const keys = new Set();
const canvas = document.getElementById('view');
let looking = false, lastX = 0, lastY = 0;
const SENS = 0.0022;

function turn(dx, dy) {
  const right = cross(cam.fwd, cam.up);
  cam.fwd = rotate(cam.fwd, cam.up, -dx * SENS);
  cam.fwd = rotate(cam.fwd, right, -dy * SENS);
  cam.up = rotate(cam.up, right, -dy * SENS);
  orthonormalize();
  markTrace();
}

canvas.addEventListener('click', () => {
  if (document.pointerLockElement !== canvas) canvas.requestPointerLock?.();
  hideHelp();
});
document.addEventListener('mousemove', e => {
  if (document.pointerLockElement === canvas) turn(e.movementX, e.movementY);
  else if (looking) { turn(e.clientX - lastX, e.clientY - lastY); lastX = e.clientX; lastY = e.clientY; }
});
canvas.addEventListener('mousedown', e => { looking = true; lastX = e.clientX; lastY = e.clientY; });
document.addEventListener('mouseup', () => { looking = false; });
canvas.addEventListener('wheel', e => {
  // the wheel zooms (changes the field of view); [ and ] change the flying speed
  e.preventDefault();
  setSetting('fov', Math.min(140, Math.max(5, S.fov * Math.exp(e.deltaY * 0.0012))));
}, { passive: false });
function changeSpeed(f) {
  cam.speedMul = Math.min(16, Math.max(1 / 16, cam.speedMul * f));
}

// touch: one finger looks, two fingers fly forward/back by pinching
let touches = new Map(), pinch0 = 0;
canvas.addEventListener('touchstart', e => {
  hideHelp();
  for (const t of e.changedTouches) touches.set(t.identifier, [t.clientX, t.clientY]);
  if (touches.size === 2) { const [a, b] = [...touches.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); }
}, { passive: true });
canvas.addEventListener('touchmove', e => {
  e.preventDefault();
  if (touches.size === 1) {
    const t = e.changedTouches[0], p = touches.get(t.identifier);
    if (p) { turn(-(t.clientX - p[0]) * 1.5, -(t.clientY - p[1]) * 1.5); }
  }
  for (const t of e.changedTouches) touches.set(t.identifier, [t.clientX, t.clientY]);
  if (touches.size === 2) {
    const [a, b] = [...touches.values()];
    const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    pinchMove = (d - pinch0) * 0.01; pinch0 = d;
  }
}, { passive: false });
canvas.addEventListener('touchend', e => {
  for (const t of e.changedTouches) touches.delete(t.identifier);
  pinchMove = 0;
});
let pinchMove = 0;

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  keys.add(e.code);
  if (k === 'h') lookAtHole(), markTrace();
  else if (k === 'l') level(), markTrace();
  else if (k === 'p') setSetting('paused', !S.paused);
  else if (k === 'm') setSetting('mode', S.mode === 'ink' ? 'glow' : 'ink');
  else if (k === '[') changeSpeed(1 / 1.5);
  else if (k === ']') changeSpeed(1.5);
  else if (k === 'tab') { e.preventDefault(); document.body.classList.toggle('hide-ui'); }
  else if (e.code === 'Home' || k === '0') resetView();
  else if (k === '?' || k === '/') toggleHelp();
  if (e.code === 'Space') e.preventDefault();
});
document.addEventListener('keyup', e => keys.delete(e.code));
window.addEventListener('blur', () => keys.clear());

function updateCamera(dt) {
  const a = S.spin;
  const { r } = toBL(cam.pos, a);
  const right = cross(cam.fwd, cam.up);
  const k = c => keys.has(c) ? 1 : 0;
  const fwd = k('KeyW') - k('KeyS') + pinchMove * 20;
  const side = k('KeyD') - k('KeyA');
  const vert = k('KeyR') + k('Space') - k('KeyF') - k('KeyC');
  const roll = k('KeyE') - k('KeyQ');
  if (roll) {
    cam.up = rotate(cam.up, cam.fwd, roll * 1.4 * dt);
    orthonormalize();
    markTrace();
  }
  // speed scales with the distance from the horizon, so approaching the hole slows down
  let speed = 0.55 * Math.max(r - horizon(a), 0.15) * cam.speedMul;
  if (keys.has('ShiftLeft') || keys.has('ShiftRight')) speed *= 4;
  let target = add(add(mul(cam.fwd, fwd), mul(right, side)), mul(cam.up, vert));
  const tl = Math.hypot(...target);
  target = tl > 0 ? mul(target, speed / Math.max(tl, 1)) : [0, 0, 0];
  const blend = 1 - Math.exp(-dt * 8);
  cam.vel = add(cam.vel, mul(sub(target, cam.vel), blend));
  if (Math.hypot(...cam.vel) > 1e-5 * Math.max(r, 1)) {
    cam.pos = add(cam.pos, mul(cam.vel, dt));
    markTrace();
  } else {
    cam.vel = [0, 0, 0];
  }
  const bl = toBL(cam.pos, a);
  const rmin = minRadius();
  if (bl.r < rmin) {
    cam.pos = fromBL(rmin, bl.cth, bl.phi, a);
    cam.vel = [0, 0, 0];
  }
}

// ---------------------------------------------------------------------------------
// WebGPU
// ---------------------------------------------------------------------------------
let device, ctx, format;
let pipes = {}, bufs = {}, groups = {};
let W = 0, H = 0;
let traceDirty = true, fluxDirty = true;
const LUT_N = 2048;
const markTrace = () => { traceDirty = true; };

async function loadText(url) {
  const r = await fetch(url, { cache: 'no-cache' });
  if (!r.ok) throw new Error(`could not load ${url}`);
  return r.text();
}

async function init() {
  if (!navigator.gpu) throw new Error('This browser does not support WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter is available on this device.');
  device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
    },
  });
  device.lost.then(info => showError(`The GPU device was lost: ${info.message}`));
  ctx = canvas.getContext('webgpu');
  format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });

  const [common, trace, resolve, shade] = await Promise.all(
    ['common.wgsl', 'trace.wgsl', 'resolve.wgsl', 'shade.wgsl'].map(loadText));
  const mod = async (code, label) => {
    const m = device.createShaderModule({ code: common + '\n' + code, label });
    const info = await m.getCompilationInfo();
    const errs = info.messages.filter(x => x.type === 'error');
    if (errs.length) throw new Error(`${label}: ` + errs.map(x => `line ${x.lineNum - common.split('\n').length}: ${x.message}`).join('\n'));
    return m;
  };
  const [mTrace, mResolve, mShade] = await Promise.all([mod(trace, 'trace'), mod(resolve, 'resolve'), mod(shade, 'shade')]);
  pipes.trace = device.createComputePipeline({ layout: 'auto', compute: { module: mTrace, entryPoint: 'trace' } });
  pipes.resolve = device.createComputePipeline({ layout: 'auto', compute: { module: mResolve, entryPoint: 'resolve' } });
  pipes.shade = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: mShade, entryPoint: 'vs' },
    fragment: { module: mShade, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });

  bufs.uni = device.createBuffer({ size: 17 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  bufs.lut = device.createBuffer({ size: LUT_N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  bufs.hist = device.createBuffer({ size: 257 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  bufs.expo = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  groups.resolve = device.createBindGroup({
    layout: pipes.resolve.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: bufs.uni } }, { binding: 1, resource: { buffer: bufs.hist } },
              { binding: 2, resource: { buffer: bufs.expo } }],
  });
}

function resize() {
  let w = Math.max(1, Math.round(canvas.clientWidth * S.renderScale));
  let h = Math.max(1, Math.round(canvas.clientHeight * S.renderScale));
  const maxPx = Math.floor(device.limits.maxStorageBufferBindingSize / 16);
  if (w * h > maxPx) { const f = Math.sqrt(maxPx / (w * h)); w = Math.floor(w * f); h = Math.floor(h * f); }
  if (w === W && h === H) return;
  W = w; H = h;
  canvas.width = W; canvas.height = H;
  bufs.out0?.destroy(); bufs.out1?.destroy();
  bufs.out0 = device.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  bufs.out1 = device.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  groups.trace = device.createBindGroup({
    layout: pipes.trace.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: bufs.uni } }, { binding: 1, resource: { buffer: bufs.lut } },
              { binding: 2, resource: { buffer: bufs.out0 } }, { binding: 3, resource: { buffer: bufs.out1 } },
              { binding: 4, resource: { buffer: bufs.hist } }],
  });
  groups.shade = device.createBindGroup({
    layout: pipes.shade.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: bufs.uni } }, { binding: 1, resource: { buffer: bufs.out0 } },
              { binding: 2, resource: { buffer: bufs.out1 } }, { binding: 3, resource: { buffer: bufs.expo } }],
  });
  traceDirty = true;
}

function diskRin() {
  return S.autoRin ? isco(S.spin) : Math.max(S.rIn, isco(S.spin));
}

let diskTime = 0;
let expoBlend = 1;
const uni = new Float32Array(17 * 4);

function writeUniforms(dt) {
  const a = S.spin;
  const f = cameraFrame(cam.pos, a);
  const right = cross(cam.fwd, cam.up);
  const loc = v => [dot(v, f.er), dot(v, f.eth), dot(v, f.eph), 0];
  const rIn = diskRin(), rOut = Math.max(S.rOut, rIn * 1.01);
  const fwdL = loc(cam.fwd);
  const beta = mul(fwdL, S.beta);
  const full = (S.dotCap / S.dotGain) ** (1 / S.dotGamma);
  const vals = [
    W, H, Math.tan(S.fov * Math.PI / 360), W / H,
    f.r, f.cth, f.phi, a,
    f.Sig, f.Del, f.alpha, f.omega,
    f.varpi, f.sAS, f.sth, 1 / horizon(a),
    ...fwdL, ...loc(right), ...loc(cam.up),
    beta[0], beta[1], beta[2], S.beta * S.beta,
    rIn, rOut, S.step, Math.ceil(18 / S.step),
    Math.log(rIn), Math.log(rOut), LUT_N, S.mode === 'glow' ? 1 : 0,
    diskTime, S.dotSize, S.dotSize * 0.56, S.exposure,
    S.dotGain, S.dotGamma, S.dotCap, S.background,
    S.banded ? 0.10 : 0, Math.log(1.44), S.stars ? 1 : 0, 1.5,
    ...PAPER, 1, ...INK, 1,
    S.texture, 1 / full, expoBlend, S.cellFactor,
    S.autoContrast ? 1 : 0, 0.067, S.boldRing ? 0.3 : 0, 0,
  ];
  uni.set(vals);
  device.queue.writeBuffer(bufs.uni, 0, uni);
}

// ---------------------------------------------------------------------------------
// Frame loop
// ---------------------------------------------------------------------------------
let last = performance.now(), fpsAvg = 60, frames = 0;

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  fpsAvg += (1 / Math.max(dt, 1e-3) - fpsAvg) * 0.05;
  resize();
  updateCamera(dt);
  if (!S.paused) diskTime += dt * S.timeRate;
  if (fluxDirty) {
    const rIn = diskRin();
    device.queue.writeBuffer(bufs.lut, 0, fluxTable({ spin: S.spin, rIn, rOut: Math.max(S.rOut, rIn * 1.01), sharpEdge: S.sharpEdge }, LUT_N));
    fluxDirty = false;
    traceDirty = true;
  }
  expoBlend = frames < 2 ? 1 : 1 - Math.exp(-dt / 0.3);
  writeUniforms(dt);
  const enc = device.createCommandEncoder();
  if (traceDirty || window.luminet.forceTrace) {
    enc.clearBuffer(bufs.hist);
    const pass = enc.beginComputePass();
    pass.setPipeline(pipes.trace);
    pass.setBindGroup(0, groups.trace);
    pass.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8));
    pass.end();
    traceDirty = false;
  }
  {
    const pass = enc.beginComputePass();
    pass.setPipeline(pipes.resolve);
    pass.setBindGroup(0, groups.resolve);
    pass.dispatchWorkgroups(1);
    pass.end();
  }
  {
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    });
    pass.setPipeline(pipes.shade);
    pass.setBindGroup(0, groups.shade);
    pass.draw(3);
    pass.end();
  }
  device.queue.submit([enc.finish()]);
  frames++;
  if (frames % 6 === 0) updateHud();
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------------
const hud = document.getElementById('hud');
function updateHud() {
  const { r, cth } = toBL(cam.pos, S.spin);
  const speed = Math.hypot(...cam.vel);
  hud.textContent =
    `r ${r.toFixed(r < 10 ? 2 : 1)} M   ` +
    `${(Math.acos(cth) * 180 / Math.PI).toFixed(1)}° from axis   ` +
    `height ${(cam.pos[2]).toFixed(1)} M\n` +
    `speed ${speed.toFixed(speed < 1 ? 2 : 1)} M/s ×${cam.speedMul.toFixed(2)}   ` +
    `fov ${S.fov.toFixed(0)}°   ${W}×${H}   ${fpsAvg.toFixed(0)} fps`;
}

const controls = [
  { section: 'Black hole' },
  { key: 'preset', label: 'Preset', type: 'select', options: Object.keys(PRESETS) },
  { key: 'spin', label: 'Spin a/M', min: -0.998, max: 0.998, step: 0.001, fmt: v => v.toFixed(3), flux: true },
  { key: 'autoRin', label: 'Inner edge at ISCO', type: 'check', flux: true },
  { key: 'rIn', label: 'Inner edge (M)', min: 1.2, max: 30, step: 0.1, fmt: v => v.toFixed(1), flux: true, show: () => !S.autoRin },
  { key: 'rOut', label: 'Outer edge (M)', min: 10, max: 1000, step: 1, log: true, fmt: v => v.toFixed(0), flux: true },
  { key: 'sharpEdge', label: 'Sharp inner edge (Luminet)', type: 'check', flux: true },
  { section: 'Camera' },
  { key: 'fov', label: 'Field of view (°)', min: 5, max: 140, step: 1, fmt: v => v.toFixed(0), trace: true },
  { key: 'beta', label: 'Camera velocity (c)', min: 0, max: 0.95, step: 0.01, fmt: v => v.toFixed(2), trace: true },
  { key: 'timeRate', label: 'Disk time (M/s)', min: 0, max: 60, step: 0.5, fmt: v => v.toFixed(1) },
  { key: 'paused', label: 'Pause disk', type: 'check' },
  { section: 'Drawing' },
  { key: 'mode', label: 'Style', type: 'select', options: ['ink', 'glow'] },
  { key: 'exposure', label: 'Exposure', min: 0.1, max: 10, step: 0.01, log: true, fmt: v => '×' + v.toFixed(2) },
  { key: 'dotSize', label: 'Dot size (px)', min: 1.2, max: 8, step: 0.1, fmt: v => v.toFixed(1), show: () => S.mode === 'ink' },
  { key: 'dotGamma', label: 'Contrast (dot_gamma)', min: 0.5, max: 3, step: 0.05, fmt: v => v.toFixed(2), show: () => S.mode === 'ink' },
  { key: 'autoContrast', label: 'Auto contrast', type: 'check', show: () => S.mode === 'ink' },
  { key: 'dotGain', label: 'Gain (dot_gain)', min: 0.3, max: 6, step: 0.05, fmt: v => v.toFixed(2), show: () => S.mode === 'ink' },
  { key: 'boldRing', label: 'Bold inner ring', type: 'check', show: () => S.mode === 'ink' },
  { key: 'banded', label: 'Isoradial banding', type: 'check', show: () => S.mode === 'ink' },
  { key: 'stars', label: 'Background stars', type: 'check' },
  { key: 'texture', label: 'Paper texture', min: 0, max: 2, step: 0.05, fmt: v => v.toFixed(2), show: () => S.mode === 'ink' },
  { section: 'Quality' },
  { key: 'renderScale', label: 'Resolution', min: 0.25, max: 2, step: 0.05, fmt: v => '×' + v.toFixed(2) },
  { key: 'step', label: 'Ray step', min: 0.005, max: 0.08, step: 0.005, fmt: v => v.toFixed(3), trace: true },
];

const panel = document.getElementById('controls');
const rows = [];
function buildControls() {
  for (const c of controls) {
    if (c.section) {
      const h = document.createElement('h3'); h.textContent = c.section; panel.appendChild(h);
      continue;
    }
    const row = document.createElement('label');
    row.className = 'row';
    const name = document.createElement('span'); name.textContent = c.label;
    row.appendChild(name);
    let input, out;
    if (c.type === 'select') {
      input = document.createElement('select');
      if (c.key === 'preset') input.appendChild(new Option('Custom', ''));
      for (const o of c.options) input.appendChild(new Option(o, o));
      input.value = c.key === 'preset' ? currentPreset() : S[c.key];
      input.addEventListener('change', () => {
        if (c.key === 'preset') { if (input.value) applyPreset(input.value); else syncControls(); }
        else setSetting(c.key, input.value);
      });
    } else if (c.type === 'check') {
      input = document.createElement('input'); input.type = 'checkbox'; input.checked = S[c.key];
      input.addEventListener('change', () => setSetting(c.key, input.checked));
    } else {
      input = document.createElement('input'); input.type = 'range';
      const toS = v => c.log ? Math.log(v) : v, fromS = v => c.log ? Math.exp(v) : v;
      input.min = toS(c.min); input.max = toS(c.max); input.step = c.log ? 0.001 : c.step;
      input.value = toS(S[c.key]);
      out = document.createElement('output');
      input.addEventListener('input', () => setSetting(c.key, fromS(parseFloat(input.value))));
      c.sync = () => { input.value = toS(S[c.key]); out.textContent = c.fmt(S[c.key]); };
      row.appendChild(input); row.appendChild(out);
    }
    if (!c.sync) c.sync = () => { if (c.type === 'check') input.checked = S[c.key]; else input.value = c.key === 'preset' ? currentPreset() : S[c.key]; };
    if (c.type) row.appendChild(input);
    panel.appendChild(row);
    rows.push({ c, row });
  }
  syncControls();
}
function syncControls() {
  for (const { c, row } of rows) {
    c.sync();
    row.style.display = c.show && !c.show() ? 'none' : '';
  }
}
function setSetting(key, value) {
  S[key] = value;
  const c = controls.find(x => x.key === key);
  if (c?.flux || key === 'spin') fluxDirty = true;
  if (c?.trace || key === 'renderScale') traceDirty = true;
  if (key === 'spin') {
    const { r, cth, phi } = toBL(cam.pos, value);
    if (r < minRadius()) cam.pos = fromBL(minRadius(), cth, phi, value);
  }
  syncControls();
}
// the preset the current settings match, or '' (shown as Custom)
function currentPreset() {
  for (const [name, p] of Object.entries(PRESETS)) {
    if (Object.entries(p).every(([k, v]) => S[k] === v)) return name;
  }
  return '';
}
function applyPreset(name) {
  for (const [k, v] of Object.entries(PRESETS[name])) S[k] = v;
  fluxDirty = true;
  setSetting('spin', S.spin);
}

const help = document.getElementById('help');
function hideHelp() { help.classList.add('hidden'); }
function toggleHelp() { help.classList.toggle('hidden'); }
document.getElementById('help-close').addEventListener('click', e => { e.stopPropagation(); hideHelp(); });
document.getElementById('toggle-panel').addEventListener('click', () => document.body.classList.toggle('panel-closed'));
document.getElementById('btn-reset').addEventListener('click', resetView);
document.getElementById('btn-look').addEventListener('click', () => { lookAtHole(); markTrace(); });

function showError(msg) {
  const el = document.getElementById('error');
  el.textContent = msg;
  el.classList.remove('hidden');
}

// for testing from the console: read the traced buffer back
window.luminet = {
  S, cam, setSetting, resetView, lookAtHole,
  get device() { return device; },
  get fps() { return fpsAvg; },
  async readTrace() {
    const n = W * H * 16;
    const rb = device.createBuffer({ size: n * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufs.out0, 0, rb, 0, n);
    enc.copyBufferToBuffer(bufs.out1, 0, rb, n, n);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return { W, H, out0: all.subarray(0, W * H * 4), out1: all.subarray(W * H * 4) };
  },
};

init().then(() => {
  buildControls();
  resetView();
  requestAnimationFrame(frame);
}).catch(e => { console.error(e); showError(e.message); });
