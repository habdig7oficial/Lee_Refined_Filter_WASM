// Check of the demo's HDF5 path (www/pipeline.js, www/h5io.js), outside a browser: Deno runs the
// same modules the page's workers load, with h5wasm on MEMFS instead of WORKERFS.
//
//   1. symIndex equals numpy.pad(..., mode="symmetric") (lib::pad::symmetric_index).
//   2. Band-wise filtering equals filtering the whole symmetrically padded image, bit for bit:
//      complex compound {r, i} input with NaN samples and a float64 coherence raster, chunk rows
//      that do not divide the image, a real (phase) input, and an image smaller than the window.
//   3. Both output modes round-trip through HDF5: "dataset" (a new file with the dataset only, as
//      complex64 and as float32 phase) and "copy" (the whole file, dataset overwritten in place,
//      the other datasets and attributes unchanged).
//   4. With a file argument: the whole pipeline on a real product (times, bands, invalid samples).
//
// Usage: deno run --allow-read h5_check.js [file.h5 [dataset [coherence]]] [--cpu] [--deflate]
//        e.g. deno run --allow-read h5_check.js ../../inputs/swiss_alps.h5
// Needs pkg/ and www/vendor/h5wasm/ (./build.sh). Exits 1 on a failure.
import init, { initGpu, gpuAdapter, lee2020Filter, lee2020FilterSync, FilterOptions } from "./pkg/insar_phase_filter.js";
import h5wasm from "./www/vendor/h5wasm/hdf5_hl.js";
import { runBands, bandHeight, symIndex } from "./www/pipeline.js";
import * as io from "./www/h5io.js";

await init({ module_or_path: await Deno.readFile(new URL("./pkg/insar_phase_filter_bg.wasm", import.meta.url)) });
const M = await h5wasm.ready;
const FS = M.FS;
let failed = false;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed = true; };

// ------------------------------------------------------------------ 1. reflection
check(JSON.stringify([...Array(11)].map((_, k) => symIndex(k - 4, 3))) === "[2,2,1,0,0,1,2,2,1,0,0]", "symIndex = numpy symmetric padding");

// ------------------------------------------------------------------ helpers
const S = { looks: 4, model: "vieira", size: 9, width: undefined, variant: "complex", centre: "revised", revise: 3 };
const opts = (s, coh) => { const o = new FilterOptions(); Object.assign(o, s); o.device = "cpu"; o.outputs = "phase"; o.coherence = coh ?? undefined; return o; };
const cpuFilter = (s) => async (z, rows, cols, coh) => { const o = opts(s, coh); const r = lee2020FilterSync(z, rows, cols, o); const p = r.phase; r.free(); o.free(); return p; };

/** Reference: the whole image padded by e (symmetric), filtered at once, NaN where invalid. */
function reference(z, coh, R, C, complex, s) {
  const e = Math.floor(s.size / 2), Rp = R + 2 * e, Cp = C + 2 * e;
  const zp = new Float32Array(2 * Rp * Cp), cp = coh ? new Float32Array(Rp * Cp) : null, bad = new Uint8Array(R * C);
  for (let y = 0; y < Rp; y++) for (let x = 0; x < Cp; x++) {
    const si = symIndex(y - e, R) * C + symIndex(x - e, C), o = y * Cp + x;
    const re = complex ? z[2 * si] : Math.cos(z[si]), im = complex ? z[2 * si + 1] : Math.sin(z[si]);
    const ok = Number.isFinite(re) && Number.isFinite(im);
    zp[2 * o] = ok ? re : 0; zp[2 * o + 1] = ok ? im : 0;
    if (cp) cp[o] = Number.isFinite(coh[si]) ? coh[si] : 0;
    if (!ok) bad[si] = 1;
  }
  const o = opts(s, cp);
  const r = lee2020FilterSync(zp, Rp, Cp, o);
  const p = r.phase;
  r.free(); o.free();
  for (let i = 0; i < p.length; i++) if (bad[i]) p[i] = NaN;
  return p;
}
const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

/** Runs the band pipeline on an open file; returns {phase (whole image), amp, writes}. */
async function bandwise(f, path, cohPath, s, chunkRows, sink) {
  const ds = f.get(path), codec = io.codecOf(ds.metadata, M), [R, C] = ds.shape.map(Number);
  const cc = cohPath ? io.codecOf(f.get(cohPath).metadata, M) : null;
  const phase = new Float32Array(R * C), amp = new Float32Array(R * C);
  const r = await runBands({
    rows: R, cols: C, e: Math.floor(s.size / 2), complex: codec.kind === "complex", hasCoherence: !!cohPath,
    wantAmplitude: true, bandRows: bandHeight(R, C, chunkRows, 1),
    read: async (r0, r1) => ({ z: io.readRows(f, path, codec, r0, r1, C, M), coh: cc ? io.readRows(f, cohPath, cc, r0, r1, C, M) : null }),
    filter: cpuFilter(s),
    write: async (y0, y1, p, a) => { phase.set(p, y0 * C); amp.set(a, y0 * C); await sink?.(y0, y1, p, a); },
  });
  return { phase, amp, ...r };
}

// ------------------------------------------------------------------ 2. synthetic file
const R = 300, C = 257;
let s = 11;
const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
const z = new Float32Array(2 * R * C), coh = new Float64Array(R * C), psi = new Float64Array(R * C);
for (let y = 0; y < R; y++) for (let x = 0; x < C; x++) {
  const i = y * C + x, a = 0.5 + rnd(), p = 0.04 * x * x / C - 0.25 * y + 1.4 * (rnd() - 0.5);
  z[2 * i] = a * Math.cos(p); z[2 * i + 1] = a * Math.sin(p);
  coh[i] = 0.2 + 0.7 * rnd(); psi[i] = Math.atan2(z[2 * i + 1], z[2 * i]);
}
for (let y = 100; y < 130; y++) for (let x = 0; x < 40; x++) { z[2 * (y * C + x)] = NaN; psi[y * C + x] = NaN; }
coh[5] = NaN;

const IN = "/in.h5";
{
  const f = new h5wasm.File(IN, "w");
  io.createDataset(f, "/science/grid/ifg", "complex", R, C, [64, 100], M, 1);
  io.writeRows(f, "/science/grid/ifg", 0, R, C, new Uint8Array(z.buffer), M);
  f.get("/science/grid").create_dataset({ name: "coh", data: coh, shape: [R, C], dtype: "<d", chunks: [64, 100], compression: "gzip" });
  f.get("/science/grid").create_dataset({ name: "psi", data: psi, shape: [R, C], dtype: "<d" });
  f.get("/science/grid").create_dataset({ name: "tiny", data: new Float32Array(2 * 3 * 5), shape: [3, 5, 2], dtype: "<f" });
  f.get("/science/grid/ifg").create_attribute("units", "1");
  f.create_attribute("mission", "test");
  f.close();
}
const f = new h5wasm.File(IN, "r");
const { datasets } = io.scan(f, M);
check(datasets.find((d) => d.path === "/science/grid/ifg")?.kind === "complex" && datasets.find((d) => d.path === "/science/grid/coh")?.kind === "real"
  && datasets.find((d) => d.path === "/science/grid/tiny")?.kind === null, `scan: ${datasets.length} datasets, kinds detected`);
const zRead = io.readRows(f, "/science/grid/ifg", io.codecOf(f.get("/science/grid/ifg").metadata, M), 0, R, C, M);
check(same(zRead, z), "complex compound {r, i} read back bit for bit");

for (const [name, set, coherence] of [
  ["default, coherence raster", S, "/science/grid/coh"],
  ["vieira 11, fixed w = 3, local coherence", { ...S, size: 11, width: 3 }, null],
  ["lee 11, variant anchor, revise 0", { ...S, model: "lee", size: 11, variant: "anchor", revise: 0 }, "/science/grid/coh"],
]) {
  const cohF32 = coherence ? Float32Array.from(coh) : null;
  const ref = reference(z, cohF32, R, C, true, set);
  for (const chunkRows of [64, 37, 1000]) {
    const got = await bandwise(f, "/science/grid/ifg", coherence, set, chunkRows);
    check(same(got.phase, ref), `${name}: bands of ${Math.min(chunkRows, R)} rows (${got.bands} bands) = whole image, ${got.invalid} invalid`);
  }
}
{
  const ref = reference(Float32Array.from(psi), null, R, C, false, S);
  const got = await bandwise(f, "/science/grid/psi", null, S, 50);
  check(same(got.phase, ref), `real phase input (float64): ${got.bands} bands = whole image`);
}
{ // smaller than the window: the reflection wraps more than once
  const n = 3, m = 5, zt = new Float32Array(2 * n * m).map((_, i) => Math.cos(i * 0.7));
  const g = new h5wasm.File("/tiny.h5", "w");
  io.createDataset(g, "/t", "complex", n, m, [1, 5], M);
  io.writeRows(g, "/t", 0, n, m, new Uint8Array(zt.buffer), M);
  const got = await bandwise(g, "/t", null, S, 1);
  check(same(got.phase, reference(zt, null, n, m, true, S)), `3 x 5 image (window 9): ${got.bands} bands = whole image`);
  g.close();
}

// ------------------------------------------------------------------ 3. output modes
const ref = reference(z, Float32Array.from(coh), R, C, true, S);
for (const kind of ["complex", "real"]) { // "dataset": new file, only the filtered dataset
  const o = new h5wasm.File("/out.h5", "w");
  const out = io.createDataset(o, "/science/grid/ifg", kind, R, C, [64, 100], M, kind === "complex" ? 1 : 0);
  const oc = io.codecOf(out.metadata, M);
  io.copyAttrs(f.get("/science/grid/ifg"), out, M);
  io.setAttr(out, "lee2020_filter", JSON.stringify({ test: 1 }));
  const got = await bandwise(f, "/science/grid/ifg", "/science/grid/coh", S, 64,
    async (y0, y1, p, a) => io.writeRows(o, "/science/grid/ifg", y0, y1 - y0, C, io.encode(oc, p, kind === "complex" ? a : null), M));
  o.close();
  const back = new h5wasm.File("/out.h5", "r");
  const d = back.get("/science/grid/ifg");
  const v = io.readRows(back, d.path, io.codecOf(d.metadata, M), 0, R, C, M);
  const want = kind === "real" ? got.phase : new Float32Array(io.encode(oc, got.phase, got.amp).buffer);
  check(same(got.phase, ref) && same(v, want) && d.attrs.units?.value === "1" && JSON.parse(d.attrs.lee2020_filter.value).test === 1,
    `"dataset" mode as ${kind === "complex" ? "complex64" : "float32 phase"}: written and read back, attributes kept (${FS.stat("/out.h5").size} bytes)`);
  back.close();
  FS.unlink("/out.h5");
}
{ // "copy": the whole file, dataset overwritten in place in its own type
  FS.writeFile("/copy.h5", FS.readFile(IN));
  const o = new h5wasm.File("/copy.h5", "a");
  const oc = io.codecOf(o.get("/science/grid/ifg").metadata, M);
  const got = await bandwise(f, "/science/grid/ifg", "/science/grid/coh", S, 64,
    async (y0, y1, p, a) => io.writeRows(o, "/science/grid/ifg", y0, y1 - y0, C, io.encode(oc, p, a), M));
  o.close();
  const back = new h5wasm.File("/copy.h5", "r");
  const v = io.readRows(back, "/science/grid/ifg", oc, 0, R, C, M);
  const cohBack = back.get("/science/grid/coh").value;
  const psiBack = back.get("/science/grid/psi").value;
  check(same(v, new Float32Array(io.encode(oc, got.phase, got.amp).buffer)) && same(cohBack, coh) && same(psiBack, psi)
    && back.attrs.mission.value === "test", `"copy" mode: dataset filtered in place, other datasets and attributes unchanged`);
  back.close();
}
f.close();

// ------------------------------------------------------------------ 4. a real file
const args = Deno.args.filter((a) => !a.startsWith("--"));
if (args[0]) {
  const t0 = performance.now();
  FS.writeFile("/real.h5", await Deno.readFile(args[0]));
  const g = new h5wasm.File("/real.h5", "r");
  const { datasets, looks } = io.scan(g, M);
  const pick = args[1] ?? datasets.filter((d) => d.kind === "complex").sort((a, b) => b.shape[0] * b.shape[1] - a.shape[0] * a.shape[1])[0]?.path;
  const ds = g.get(pick), [Rr, Cr] = ds.shape.map(Number);
  const cohPath = args[2] ?? datasets.find((d) => d.kind === "real" && /coh/i.test(d.path) && d.shape[0] === Rr && d.shape[1] === Cr)?.path ?? null;
  const L = looks ? looks.azimuth.value * looks.range.value : 1;
  const gpu = !Deno.args.includes("--cpu") && await initGpu();
  console.log(`\n${args[0]}: ${datasets.length} datasets, read in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  console.log(`  ${pick} ${Rr} x ${Cr} (${ds.dtype}), coherence ${cohPath ?? "local"}, L = ${L}${looks ? " (from the file)" : ""}, ${gpu ? "WebGPU " + gpuAdapter() : "CPU, 1 thread"}`);
  const codec = io.codecOf(ds.metadata, M), cc = cohPath ? io.codecOf(g.get(cohPath).metadata, M) : null;
  const chunkRows = io.chunksOf(ds.metadata)?.[0] ?? 1;
  const out = new h5wasm.File("/real_out.h5", "w");
  const deflate = Deno.args.includes("--deflate") ? 1 : 0;
  const od = io.createDataset(out, pick, "complex", Rr, Cr, io.chunksOf(ds.metadata) ?? [256, 512], M, deflate);
  const oc = io.codecOf(od.metadata, M);
  const t = { read: 0, filter: 0, write: 0 };
  const timed = (k, fn) => async (...a) => { const s0 = performance.now(); try { return await fn(...a); } finally { t[k] += performance.now() - s0; } };
  const s1 = { ...S, looks: L };
  const t1 = performance.now();
  const r = await runBands({
    rows: Rr, cols: Cr, e: 4, complex: true, hasCoherence: !!cohPath, wantAmplitude: true,
    bandRows: bandHeight(Rr, Cr, chunkRows, 8 << 20),
    read: timed("read", async (r0, r1) => ({ z: io.readRows(g, pick, codec, r0, r1, Cr, M), coh: cc ? io.readRows(g, cohPath, cc, r0, r1, Cr, M) : null })),
    filter: timed("filter", gpu
      ? async (zz, rows, cols, c) => { const o = opts(s1, c); o.device = "gpu"; const x = await lee2020Filter(zz, rows, cols, o); const p = x.phase; x.free(); o.free(); return p; }
      : cpuFilter(s1)),
    write: timed("write", async (y0, y1, p, a) => io.writeRows(out, pick, y0, y1 - y0, Cr, io.encode(oc, p, a), M)),
    progress: (k, n) => Deno.stdout.writeSync(new TextEncoder().encode(`\r  band ${k}/${n}`)),
  });
  out.close();
  const total = (performance.now() - t1) / 1000;
  console.log(`\n  ${r.bands} bands of ${bandHeight(Rr, Cr, chunkRows, 8 << 20)} rows, ${r.invalid} invalid samples; ${total.toFixed(1)} s`
    + ` (read + decode ${(t.read / 1000).toFixed(1)} s, filter ${(t.filter / 1000).toFixed(1)} s, encode + write ${(t.write / 1000).toFixed(1)} s, padding the rest)`);
  console.log(`  output ${(FS.stat("/real_out.h5").size / 2 ** 20).toFixed(0)} MiB (complex64, ${deflate ? "deflate 1" : "uncompressed"})`);
  check(r.invalid < Rr * Cr, "real file filtered");
}

if (failed) Deno.exit(1);
console.log("\nall checks passed");
