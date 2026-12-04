// Disk physics, ported from blackhole.py (units of M).

export function isco(a) {
  const z1 = 1 + Math.cbrt(1 - a * a) * (Math.cbrt(1 + a) + Math.cbrt(1 - a));
  const z2 = Math.sqrt(3 * a * a + z1 * z1);
  return 3 + z2 - Math.sign(a) * Math.sqrt((3 - z1) * (3 + z1 + 2 * z2));
}

export function horizon(a) {
  return 1 + Math.sqrt(1 - a * a);
}

// Page-Thorne flux for a = 0 (with the sqrt(3)/2 correction to Luminet's Eq. 15)
export function pageThorne(r) {
  const s3 = Math.sqrt(3), s6 = Math.sqrt(6), sx = Math.sqrt(r);
  return (3 / (8 * Math.PI)) / ((r - 3) * r ** 2.5) *
    (sx - s6 + (s3 / 2) * Math.log((sx + s3) * (s6 - s3) / ((sx - s3) * (s6 + s3))));
}

// Novikov-Thorne flux for spin a (Page & Thorne 1974, Eq. 15n)
export function novikovThorne(r, a) {
  if (a === 0) return pageThorne(r);
  const x = Math.sqrt(r), x0 = Math.sqrt(isco(a));
  const t = Math.acos(a);
  const xs = [2 * Math.cos((t - Math.PI) / 3), 2 * Math.cos((t + Math.PI) / 3), -2 * Math.cos(t / 3)];
  let term = x - x0 - 1.5 * a * Math.log(x / x0);
  for (let i = 0; i < 3; i++) {
    const xi = xs[i], xj = xs[(i + 1) % 3], xk = xs[(i + 2) % 3];
    term -= 3 * (xi - a) ** 2 / (xi * (xi - xj) * (xi - xk)) * Math.log((x - xi) / (x0 - xi));
  }
  return (3 / (8 * Math.PI)) / (x ** 4 * (x ** 3 - 3 * x + 2 * a)) * term;
}

export function peakRadius(a) {
  if (a === 0) return 9.55;                     // Luminet's value
  const r0 = isco(a);
  let best = r0, bestF = -Infinity;
  for (let i = 0; i <= 20000; i++) {
    const r = r0 + (60 - r0) * i / 20000;
    const F = novikovThorne(r, a);
    if (F > bestF) { bestF = F; best = r; }
  }
  return best;
}

// Emitted flux sampled evenly in ln r from r_in to r_out. With sharpEdge, as Luminet
// drew it, the intrinsic brightness is held at its peak inside r_peak and fades in
// over edgeSoftness from the inner edge.
export function fluxTable({ spin, rIn, rOut, sharpEdge = true, edgeSoftness = 0.4 }, n = 2048) {
  const rPeak = peakRadius(spin);
  const out = new Float32Array(n);
  const l0 = Math.log(rIn), l1 = Math.log(rOut);
  for (let i = 0; i < n; i++) {
    const r = Math.exp(l0 + (l1 - l0) * i / (n - 1));
    let F;
    if (sharpEdge) {
      const fade = 1 - Math.exp(-Math.max(r - rIn, 0) / edgeSoftness);
      F = fade * novikovThorne(Math.max(r, rPeak), spin);
    } else {
      F = novikovThorne(r, spin);
    }
    out[i] = Number.isFinite(F) && F > 0 ? F : 0;
  }
  return out;
}

// Boyer-Lindquist (r, theta, phi) <-> Cartesian, using oblate spheroidal coordinates
export function toBL([x, y, z], a) {
  const rho2 = x * x + y * y + z * z;
  const b = rho2 - a * a;
  const r = Math.sqrt(0.5 * (b + Math.sqrt(b * b + 4 * a * a * z * z)));
  const cth = r > 0 ? Math.max(-1, Math.min(1, z / r)) : 1;
  return { r, cth, phi: Math.atan2(y, x) };
}

export function fromBL(r, cth, phi, a) {
  const sth = Math.sqrt(Math.max(0, 1 - cth * cth));
  const R = Math.sqrt(r * r + a * a);
  return [R * sth * Math.cos(phi), R * sth * Math.sin(phi), r * cth];
}

// metric quantities at the camera, and the local (r, theta, phi) axes as Cartesian vectors
export function cameraFrame(pos, a) {
  const { r, cth, phi } = toBL(pos, a);
  const sth = Math.sqrt(Math.max(0, 1 - cth * cth));
  const Sig = r * r + a * a * cth * cth;
  const Del = r * r - 2 * r + a * a;
  const A = (r * r + a * a) ** 2 - a * a * Del * sth * sth;
  const cp = Math.cos(phi), sp = Math.sin(phi);
  return {
    r, cth, sth, phi, Sig, Del,
    alpha: Math.sqrt(Sig * Del / A),
    omega: 2 * a * r / A,
    varpi: Math.sqrt(A / Sig) * sth,
    sAS: Math.sqrt(A / Sig),
    er: [sth * cp, sth * sp, cth],
    eth: [cth * cp, cth * sp, -sth],
    eph: [-sp, cp, 0],
  };
}
