// WebGPU check of the browser package outside a browser: Deno implements WebGPU (on wgpu, over
// Metal / Vulkan / DX12), so it runs the same `pkg/` the page loads. For several configurations
// and each GPU precision (f32, df64-sums, df64) it compares the WebGPU result with the wasm CPU
// result and times both: share of centres off by > 1e-3 rad (the tolerance of the native GPU
// tests: at most 0.5 %; none for df64) and the median |dpsi| of the full phase (phase64; below
// 1e-10 rad for df64).
//
// Usage: deno run --allow-read [--allow-write] deno_check.js [size] [out.json]
//   (default 512; with out.json the timings are written there; exits 1 on a failure)
import init, { initGpu, gpuAdapter, df64Check, lee2020Filter, FilterOptions } from "./pkg/insar_phase_filter.js";

await init({ module_or_path: await Deno.readFile(new URL("./pkg/insar_phase_filter_bg.wasm", import.meta.url)) });
const n = Number(Deno.args[0] ?? 512);
const gpu = await initGpu();
const df64 = gpu ? await df64Check() : null;
console.log(`WebGPU: ${gpu ? `${gpuAdapter()}, df64 self-test ${df64}` : "unavailable"}; image ${n}x${n}`);

// noisy fringes (deterministic) and a coherence raster in [0.2, 0.95]
let s = 7;
const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
const z = new Float32Array(2 * n * n), coh = new Float32Array(n * n);
for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
  const a = 0.5 + rnd(), p = 0.05 * x * x / n - 0.3 * y + 1.2 * (rnd() - 0.5);
  z[2 * (y * n + x)] = a * Math.cos(p); z[2 * (y * n + x) + 1] = a * Math.sin(p);
  coh[y * n + x] = 0.2 + 0.75 * (x / n + y / n) / 2;
}

const configs = [
  ["default (vieira 9, adaptive)", {}],
  ["vieira 11", { size: 11 }],
  ["fixed w = 3", { width: 3 }],
  ["lee", { model: "lee", size: 11 }],
  ["coherence raster", { coherence: coh }],
  ["phase only", { outputs: "phase" }],
];
const run = async (device, set, reps) => {
  const o = new FilterOptions(); o.device = device; o.looks = 4;
  for (const [k, v] of Object.entries(set)) o[k] = v;
  let best = Infinity, r;
  for (let i = 0; i < reps; i++) {
    const t = performance.now(); r = await lee2020Filter(z, n, n, o); best = Math.min(best, performance.now() - t);
  }
  return [r, best];
};

// the options object is borrowed: reusing it for a second call keeps its values
{
  const o = new FilterOptions(); o.device = "cpu"; o.size = 11; o.outputs = "phase";
  const m = 64, zz = z.subarray(0, 2 * m * m);
  const [a, b] = [await lee2020Filter(zz, m, m, o), await lee2020Filter(zz, m, m, o)];
  if (a.rows !== m - 10 || b.rows !== m - 10 || b.b.length !== 0) { console.error("FAIL: options not reusable"); Deno.exit(1); }
}

const precisions = ["f32", "df64-sums", "df64"];
const median = (a) => { const b = Float64Array.from(a).sort(); return b.length ? b[b.length >> 1] : 0; };
const rows = [];
let failed = false;
for (const [name, set] of configs) {
  const [c, tc] = await run("cpu", set, 2);
  console.log(`${name.padEnd(30)} cpu (1 thread) ${tc.toFixed(0).padStart(6)} ms`);
  rows.push({ config: name, device: "wasm-cpu", precision: "f64", size: n, ms: tc });
  if (!gpu) continue;
  const pc = c.phase64;
  for (const precision of precisions) {
    let g, tg;
    try {
      [g, tg] = await run("gpu", { ...set, precision }, 5);
    } catch (e) {
      console.log(`  ${precision.padEnd(10)} unavailable (${e.message ?? e})`);
      continue;
    }
    const pg = g.phase64, d = new Float64Array(pg.length);
    let off = 0;
    for (let i = 0; i < pg.length; i++) {
      d[i] = Math.abs(((pg[i] - pc[i] + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
      if (d[i] > 1e-3) off++;
    }
    const med = median(d), max = d.reduce((a, b) => Math.max(a, b), 0);
    const ok = g.device === "gpu" && g.precision === precision && (set.outputs !== "phase" || g.b.length === 0) &&
      (precision === "df64" ? off === 0 && med < 1e-10 : off * 200 <= pg.length);
    failed ||= !ok;
    rows.push({ config: name, device: "webgpu", precision, size: n, ms: tg, median: med, max, off, centres: pg.length });
    console.log(`  ${precision.padEnd(10)} gpu ${tg.toFixed(1).padStart(7)} ms   median ${med.toExponential(1)}   max ${max.toExponential(1)}   ${off} of ${pg.length} > 1e-3 rad ${ok ? "ok" : "FAIL"}`);
  }
}
if (Deno.args[1]) Deno.writeTextFileSync(Deno.args[1], JSON.stringify({ adapter: gpu ? gpuAdapter() : null, df64, runtime: `deno ${Deno.version.deno}`, rows }, null, 2) + "\n");
if (failed) { console.error("FAIL"); Deno.exit(1); }
console.log("ok");
