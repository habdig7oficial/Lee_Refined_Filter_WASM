// Worker of tests/browser/threads.html: the threaded package must run off the main thread (a
// browser's main thread may not block, and rayon's pool waits with Atomics). Runs the CPU filter
// with pkg/ (1 thread) and pkg-threads/ (rayon), checks the results are identical, times both.
// `sync` uses lee2020FilterSync instead of the promise-returning lee2020Filter.
onmessage = async ({ data: { n, threads: t, sync } }) => {
  const stage = (msg) => { postMessage({ stage: msg }); console.log(`threads_worker: ${msg}`); };
  try {
    const single = await import("../../pkg/insar_phase_filter.js");
    const multi = await import("../../pkg-threads/insar_phase_filter.js");
    await single.default();
    await multi.default();
    const threads = t || navigator.hardwareConcurrency;
    await multi.initThreadPool(threads);

    let s = 7;
    const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    const z = new Float32Array(2 * n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const a = 0.5 + rnd(), p = 0.05 * x * x / n - 0.3 * y + 1.2 * (rnd() - 0.5);
      z[2 * (y * n + x)] = a * Math.cos(p); z[2 * (y * n + x) + 1] = a * Math.sin(p);
    }
    const run = async (m, name) => {
      const o = new m.FilterOptions(); o.device = "cpu"; o.looks = 4;
      let best = Infinity, r;
      for (let i = 0; i < 3; i++) {
        stage(`${name} run ${i}`);
        const t0 = performance.now();
        r = sync ? m.lee2020FilterSync(z, n, n, o) : await m.lee2020Filter(z, n, n, o);
        best = Math.min(best, performance.now() - t0);
      }
      // each getter copies the plane out of wasm memory: read every plane once
      return [{ phase: r.phase, b: r.b, rho: r.rho, width: r.width, count: r.count }, best];
    };
    const [a, ta] = await run(single, "single");
    const [b, tb] = await run(multi, "threads");
    stage("comparing");
    const same = ["phase", "b", "rho", "width", "count"].every((k) => a[k].length === b[k].length && a[k].every((v, i) => Object.is(v, b[k][i])));
    postMessage({ ok: same && multi.hasThreads() && !single.hasThreads(), n, threads, sync: !!sync, single_ms: ta, threads_ms: tb, identical: same });
  } catch (e) {
    postMessage({ ok: false, error: String(e) });
  }
};
