// Band-wise filtering of an image that does not fit in memory at once (pure: no DOM, no HDF5).
//
// The filter maps an N x N window to its centre, so an (R, C) image gives (R - 2e) x (C - 2e)
// centres, e = floor(N / 2). To keep the shape (R, C) the image is padded by e on every side with
// the mirrored edge (numpy.pad(..., mode="symmetric"), as the Python binding's `same=True`):
//
//   i -> s(i) = k        if k < n,      k = i mod 2n
//          s(i) = 2n-1-k  otherwise,
//
// which is lib::pad::symmetric_index.
//
// A centre depends on more than its own window: the IDW refinement (eqs. 8-11) combines the coarse
// directions of the N x N neighbourhood, each computed on its own N x N window, so the footprint
// of a centre is (4e + 1) x (4e + 1). Output rows [y0, y1) are therefore filtered from the padded
// rows [y0 - e - t, y1 + e + b), with a halo t = min(e, y0) above and b = min(e, R - y1) below;
// the filter's first t and last b output rows are dropped. At the image's top and bottom edges
// t = 0 or b = 0, as in the whole padded image. Filtering band by band then gives the whole
// image's result bit for bit (h5_check.js; with a halo of e only, ~8 % of the centres of a band
// differed).
//
// Source rows are read once, in blocks aligned to the dataset's chunk rows, into a rolling
// buffer that keeps the halo rows between bands; bands are aligned to the same chunk rows, so a
// compressed chunk is decompressed once and written whole.

/** lib::pad::symmetric_index: reflection of index i into [0, n), edge sample repeated. */
export function symIndex(i, n) {
  const k = ((i % (2 * n)) + 2 * n) % (2 * n);
  return k < n ? k : 2 * n - 1 - k;
}

/** Source rows [lo, hi) that the padded rows [a, b) reflect into. */
function sourceSpan(a, b, n) {
  let lo = Infinity, hi = -Infinity;
  for (let y = a; y < b; y++) { const s = symIndex(y, n); if (s < lo) lo = s; if (s > hi) hi = s; }
  return [lo, hi + 1];
}

/**
 * Band height: a multiple of `chunkRows` (1 for contiguous datasets) holding about
 * `bandPixels` pixels, at least one chunk row and at most the image.
 */
export function bandHeight(rows, cols, chunkRows, bandPixels) {
  const c = Math.max(1, chunkRows);
  const h = Math.max(1, Math.round(bandPixels / Math.max(1, cols) / c)) * c;
  return Math.min(rows, h);
}

/**
 * Runs the filter over the image band by band.
 *
 * @param {object} a
 * @param {number} a.rows, a.cols  image shape (R, C)
 * @param {number} a.e             half window floor(N / 2)
 * @param {boolean} a.complex      source holds (re, im) pairs; otherwise wrapped phase in radians
 * @param {boolean} a.hasCoherence a coherence raster is read with the source
 * @param {boolean} a.wantAmplitude the writer needs |z| of every output centre (complex output)
 * @param {number} a.bandRows      output rows per band (see bandHeight)
 * @param {(r0:number, r1:number) => Promise<{z:Float32Array, coh?:Float32Array}>} a.read
 *        source rows [r0, r1): z interleaved (re, im) if complex, else phase; coh |rho|
 * @param {(z:Float32Array, rows:number, cols:number, coh:Float32Array|null) => Promise<Float32Array>} a.filter
 *        filters a padded band of rows x cols samples, resolves to its (rows-2e) x (cols-2e) phase;
 *        it may transfer z and coh to a worker (they are not used after the call)
 * @param {(y0:number, y1:number, phase:Float32Array, amp:Float32Array|null) => Promise<void>} a.write
 *        output rows [y0, y1); phase is NaN where the source sample was not finite
 * @param {{step:number, rows:number, cols:number, input:Float32Array, output:Float32Array}} [a.preview]
 *        decimated previews (every step-th row and column) filled while running
 * @param {(done:number, total:number) => void} [a.progress]
 * @param {() => boolean} [a.cancelled]
 * @returns {Promise<{invalid:number, bands:number}>} number of non-finite source samples
 */
export async function runBands(a) {
  const { rows: R, cols: C, e, complex, bandRows: H } = a;
  const Cp = C + 2 * e;
  const colSrc = Int32Array.from({ length: Cp }, (_, x) => symIndex(x - e, C));
  const bands = [];
  for (let y0 = 0; y0 < R; y0 += H) bands.push([y0, Math.min(R, y0 + H)]);
  /** Padded rows [first, end) of band k and its halo t above (see the module comment). */
  const padded = (k) => {
    const [y0, y1] = bands[k], t = Math.min(e, y0), b = Math.min(e, R - y1);
    return { first: y0 - e - t, end: y1 + e + b, t };
  };

  // rolling buffer of source blocks (rows up to bufEnd), read H rows at a time
  let blocks = [], bufEnd = 0, nextRead = 0, pending = null;
  const startRead = () => {
    if (pending || nextRead >= R) return;
    const r0 = nextRead, r1 = Math.min(R, r0 + H);
    nextRead = r1;
    pending = a.read(r0, r1).then((b) => ({ ...b, r0, r1 }));
  };
  const ensure = async (end) => {
    while (bufEnd < end) {
      startRead();
      const b = await pending;
      pending = null;
      blocks.push(b);
      bufEnd = b.r1;
    }
  };
  const drop = (keepFrom) => { while (blocks.length && blocks[0].r1 <= keepFrom) blocks.shift(); };
  const rowOf = (y) => { for (const b of blocks) if (y < b.r1) return b; throw new Error(`row ${y} not buffered`); };

  let invalid = 0, done = 0;
  let writing = Promise.resolve();
  const pv = a.preview;
  for (let k = 0; k < bands.length; k++) {
    const [y0, y1] = bands[k];
    if (a.cancelled?.()) throw new Error("cancelled");
    const { first, end, t } = padded(k);
    const h = y1 - y0, Hp = end - first;
    await ensure(sourceSpan(first, end, R)[1]);
    startRead(); // read the next block while this band is filtered

    // padded band, sanitised (non-finite -> 0, as the scripts do), and the invalid mask of the centres
    const z = new Float32Array(2 * Hp * Cp);
    const coh = a.hasCoherence ? new Float32Array(Hp * Cp) : null;
    const bad = new Uint8Array(h * C);
    const amp = a.wantAmplitude ? new Float32Array(h * C) : null;
    for (let yp = 0; yp < Hp; yp++) {
      const sy = symIndex(first + yp, R), b = rowOf(sy);
      const rowOff = (sy - b.r0) * C;
      const centreRow = yp - e - t; // >= 0 and < h for the band's own rows
      for (let xp = 0; xp < Cp; xp++) {
        const sx = colSrc[xp], si = rowOff + sx;
        let re, im;
        if (complex) { re = b.z[2 * si]; im = b.z[2 * si + 1]; }
        else { const p = b.z[si]; re = Math.cos(p); im = Math.sin(p); }
        const ok = Number.isFinite(re) && Number.isFinite(im);
        const o = yp * Cp + xp;
        z[2 * o] = ok ? re : 0; z[2 * o + 1] = ok ? im : 0;
        if (coh) { const c = b.coh[si]; coh[o] = Number.isFinite(c) ? c : 0; }
        if (centreRow >= 0 && centreRow < h && xp >= e && xp < e + C) {
          const ci = centreRow * C + (xp - e);
          if (!ok) { bad[ci] = 1; invalid++; }
          if (amp) amp[ci] = ok ? Math.hypot(re, im) : NaN;
        }
      }
    }
    // keep only the rows the next band reflects into (its top halo, or more for tiny images)
    if (k + 1 < bands.length) { const n = padded(k + 1); drop(sourceSpan(n.first, n.end, R)[0]); } else drop(R);

    // previews: every step-th row and column of the band (rows y with y mod step = 0)
    const pvRows = [];
    if (pv) for (let y = y0 + ((pv.step - (y0 % pv.step)) % pv.step); y < y1; y += pv.step) pvRows.push(y);
    for (const y of pvRows) {
      for (let x = 0, px = 0; x < C; x += pv.step, px++) {
        const i = (y - y0) * C + x, sz = (y - y0 + e + t) * Cp + x + e;
        pv.input[(y / pv.step) * pv.cols + px] = bad[i] ? NaN : Math.atan2(z[2 * sz + 1], z[2 * sz]);
      }
    }

    // z and coh may be transferred to a worker by the filter: not used after this call
    const all = await a.filter(z, Hp, Cp, coh);
    if (all.length !== (Hp - 2 * e) * C) throw new Error(`filter returned ${all.length} centres, expected ${(Hp - 2 * e) * C}`);
    const phase = t === 0 && all.length === h * C ? all : all.slice(t * C, (t + h) * C); // drop the halo's centres
    for (let i = 0; i < bad.length; i++) if (bad[i]) phase[i] = NaN;
    for (const y of pvRows) {
      for (let x = 0, px = 0; x < C; x += pv.step, px++) pv.output[(y / pv.step) * pv.cols + px] = phase[(y - y0) * C + x];
    }
    // one write in flight: the next band is filtered while this one is written
    await writing;
    writing = a.write(y0, y1, phase, amp);
    a.progress?.(++done, bands.length);
  }
  await writing;
  return { invalid, bands: bands.length };
}
