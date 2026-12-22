// The demo's CPU filter, in a worker so that the page stays responsive during long runs.
// On a cross-origin-isolated page (serve.py) it loads pkg-threads/ (rayon on Web Workers: the
// caller of a rayon job blocks, which a browser's main thread may not do, hence the worker);
// otherwise, or if the thread pool cannot start, pkg/ on one thread.
// Messages: {z, rows, cols, options} -> {phase} | {error}; first {ready, threads}.
let mod, threads = 1;
if (self.crossOriginIsolated) {
  try {
    mod = await import("../pkg-threads/insar_phase_filter.js");
    await mod.default();
    threads = navigator.hardwareConcurrency || 4;
    await mod.initThreadPool(threads);
  } catch (e) {
    console.warn("pkg-threads unavailable, CPU on 1 thread:", e);
    mod = null;
    threads = 1;
  }
}
if (!mod) {
  mod = await import("../pkg/insar_phase_filter.js");
  await mod.default();
}
postMessage({ ready: true, threads });

onmessage = ({ data: { z, rows, cols, options } }) => {
  const o = new mod.FilterOptions();
  try {
    Object.assign(o, options);
    o.device = "cpu";
    o.outputs = "phase";
    const r = mod.lee2020FilterSync(z, rows, cols, o); // CPU only: no promise needed
    const phase = r.phase;
    r.free();
    postMessage({ phase }, [phase.buffer]);
  } catch (e) {
    postMessage({ error: String(e?.message || e) });
  } finally {
    o.free();
  }
};
