// The demo page: open an HDF5 file, search and pick a dataset, filter it band by band, save the
// result under a new name. Everything stays in this tab:
//   h5_worker.js   HDF5 (h5wasm): reads the user's file lazily, builds the output file in memory;
//   pkg/           the filter on WebGPU (main thread: the GPU work is asynchronous);
//   cpu_worker.js  the filter on the CPU (pkg-threads/ on a cross-origin-isolated page, else pkg/).
// The page's Content-Security-Policy (index.html, serve.py) forbids requests to any other origin.
import { runBands, bandHeight } from "./pipeline.js";

const $ = (id) => document.getElementById(id);
/** Samples per band: about 64 MiB of complex input; bands are rounded to whole chunk rows. */
const BAND_PIXELS = 8 << 20;
/** Long side of the previews, in samples. */
const PREVIEW_SIDE = 1024;

// ---------------------------------------------------------------- workers and filter engines

/** A worker answering {id, op, ...} with {id, ...} | {id, error}, after a first {ready}. */
function rpcWorker(url) {
  const w = new Worker(new URL(url, import.meta.url), { type: "module" });
  const waiting = new Map();
  let seq = 0, readyOk, readyFail;
  const ready = new Promise((ok, fail) => { readyOk = ok; readyFail = fail; });
  w.onerror = (e) => {
    const err = new Error(`${url}: ${e.message || "failed to start"}`);
    readyFail(err);
    for (const p of waiting.values()) p.fail(err);
    waiting.clear();
  };
  w.onmessage = ({ data }) => {
    if (data.ready) return readyOk(data);
    const p = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.error) p.fail(new Error(data.error));
    else p.ok(data);
  };
  const call = (op, args = {}, transfer = []) => new Promise((ok, fail) => {
    const id = ++seq;
    waiting.set(id, { ok, fail });
    w.postMessage({ id, op, ...args }, transfer);
  });
  return { ready, call };
}

const h5 = rpcWorker("./h5_worker.js");

/** The CPU worker answers one request at a time, without ids. */
function cpuWorker() {
  const w = new Worker(new URL("./cpu_worker.js", import.meta.url), { type: "module" });
  const ready = new Promise((ok, fail) => {
    w.onmessage = ({ data }) => (data.ready ? ok(data) : null);
    w.onerror = (e) => fail(new Error(e.message || "CPU worker failed to start"));
  });
  let queue = Promise.resolve();
  const filter = (z, rows, cols, options) => {
    const job = () => new Promise((ok, fail) => {
      w.onmessage = ({ data }) => (data.error ? fail(new Error(data.error)) : ok(data.phase));
      w.postMessage({ z, rows, cols, options }, [z.buffer, ...(options.coherence ? [options.coherence.buffer] : [])]);
    });
    return (queue = queue.then(job, job));
  };
  return { ready, filter };
}

let mod, gpu = false, cpu;
try {
  cpu = cpuWorker();
  mod = await import("../pkg/insar_phase_filter.js");
  await mod.default();
  const [gpuOk, cpuInfo] = await Promise.all([mod.initGpu(), cpu.ready, h5.ready]);
  gpu = gpuOk;
  $("env").textContent = [
    `GPU: ${gpu ? "WebGPU, " + (mod.gpuAdapter() || "available") : "WebGPU unavailable"}`,
    `CPU: ${cpuInfo.threads > 1 ? cpuInfo.threads + " threads" : "1 thread"}`,
    "HDF5: h5wasm",
  ].join(" · ");
} catch (e) {
  $("env").textContent = `Could not start: ${e.message}. Build the packages first (./build.sh), then serve with python3 serve.py.`;
  throw e;
}
if (!gpu) { $("device").value = "cpu"; for (const o of $("device").options) o.disabled = o.value !== "cpu"; }
for (const w of mod.supportedWidths()) $("width").add(new Option(`w = ${w}`, w));

async function gpuFilter(z, rows, cols, coh, s) {
  const o = new mod.FilterOptions();
  try {
    Object.assign(o, s);
    o.device = "gpu";
    o.outputs = "phase";
    o.coherence = coh ?? undefined;
    const r = await mod.lee2020Filter(z, rows, cols, o);
    try { return { phase: r.phase, device: r.device, precision: r.precision }; } finally { r.free(); }
  } finally {
    o.free();
  }
}

// ---------------------------------------------------------------- state and helpers

let file = null;       // {name, size, datasets, looks}
let selected = null;   // an entry of file.datasets
let result = null;     // {blob, saved}
let running = false, cancelRequested = false, previewToken = 0;

const fmtBytes = (n) => n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${(n / 1024).toFixed(0)} kB`;
const fmtShape = (s) => (s.length ? s.join(" × ") : "scalar");
const fmtTime = (s) => (s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
const show = (id, on = true) => { $(id).hidden = !on; };
const status = (t) => { $("status").textContent = t; };

/** Cyclic colour map for phase in (-pi, pi] (the phase wraps, so the map must too); grey: NaN. */
function draw(canvas, phase, rows, cols) {
  if (canvas.width !== cols || canvas.height !== rows) { canvas.width = cols; canvas.height = rows; }
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(cols, rows), d = img.data;
  for (let i = 0; i < rows * cols; i++) {
    const t = phase[i];
    if (Number.isFinite(t)) {
      d[4 * i] = 128 + 110 * Math.cos(t);
      d[4 * i + 1] = 128 + 110 * Math.cos(t - 2.0944);
      d[4 * i + 2] = 128 + 110 * Math.cos(t + 2.0944);
    } else {
      d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = 150;
    }
    d[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function clear(canvas) {
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}

/** Text with every search term highlighted (DOM nodes: dataset names come from the file). */
function highlighted(text, terms) {
  const frag = document.createDocumentFragment();
  const lower = text.toLowerCase();
  const hit = new Uint8Array(text.length);
  for (const t of terms) for (let i = lower.indexOf(t); i >= 0; i = lower.indexOf(t, i + 1)) hit.fill(1, i, i + t.length);
  for (let i = 0; i < text.length;) {
    let j = i;
    while (j < text.length && hit[j] === hit[i]) j++;
    const s = text.slice(i, j);
    if (hit[i]) { const m = document.createElement("mark"); m.textContent = s; frag.append(m); } else frag.append(s);
    i = j;
  }
  return frag;
}

function outputName(name) {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? `${name.slice(0, dot)}_filtered${name.slice(dot)}` : `${name}_filtered.h5`;
}

// ---------------------------------------------------------------- 1. open

async function open(op, args = {}) {
  if (running) return;
  if (result && !result.saved && !confirm("The filtered file has not been saved. Open another file anyway?")) return;
  $("file-info").hidden = false;
  $("file-info").textContent = "opening…";
  try {
    file = await h5.call(op, args);
  } catch (e) {
    $("file-info").textContent = `Could not open the file: ${e.message}`;
    return;
  }
  selected = null;
  result = null;
  const usable = file.datasets.filter((d) => d.kind).length;
  $("file-info").textContent = `${file.name} · ${fmtBytes(file.size)} · ${file.datasets.length} datasets, ${usable} of them 2-D interferograms or phase rasters`;
  $("out-name").value = outputName(file.name);
  $("search").value = "";
  $("show-all").checked = usable === 0;
  ["s-filter", "s-view", "s-save", "picked"].forEach((id) => show(id, false));
  show("s-dataset");
  renderList();
  const best = [...file.datasets].filter((d) => d.kind).sort((a, b) => score(b) - score(a))[0];
  if (best) select(best);
}

/** Which dataset to pick first: complex, named like an interferogram, then the largest. */
function score(d) {
  return (d.kind === "complex" ? 4 : 0) + (/interferogram|ifg|wrapped|phase/i.test(d.path) ? 2 : 0) + d.shape[0] * d.shape[1] / 1e12;
}

$("file").onchange = () => { const f = $("file").files[0]; if (f) open("open", { file: f }); $("file").value = ""; };
$("example").onclick = () => open("example");
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const f = e.dataTransfer.files[0];
  if (f) open("open", { file: f });
};

// ---------------------------------------------------------------- 2. dataset

const MAX_LISTED = 400;

function renderList() {
  const terms = $("search").value.toLowerCase().split(/\s+/).filter(Boolean);
  const all = $("show-all").checked;
  const found = file.datasets.filter((d) => (all || d.kind) && terms.every((t) => d.path.toLowerCase().includes(t)));
  const list = $("list");
  list.replaceChildren();
  for (const d of found.slice(0, MAX_LISTED)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "item" + (d.kind ? "" : " off");
    b.setAttribute("aria-pressed", String(d === selected));
    const path = document.createElement("span");
    path.className = "path";
    path.append(highlighted(d.path, terms));
    const shape = document.createElement("span");
    shape.className = "meta";
    shape.textContent = fmtShape(d.shape);
    const type = document.createElement("span");
    type.className = "meta";
    type.textContent = d.kind === "complex" ? `${d.dtype} · interferogram` : d.kind === "real" ? `${d.dtype} · phase / real` : d.dtype;
    b.append(path, shape, type);
    if (d.kind) b.onclick = () => select(d);
    else { b.disabled = true; b.title = d.shape.length !== 2 ? `${d.shape.length}-D: the filter needs a 2-D raster` : "type not supported (needs complex or float)"; }
    list.append(b);
  }
  if (!found.length) {
    const p = document.createElement("div");
    p.className = "empty";
    p.textContent = terms.length ? "No dataset matches." : "This file has no 2-D complex or float dataset. Tick “show all datasets” to browse it.";
    list.append(p);
  }
  const one = found.length === 1;
  const shown = (all ? "" : "filterable ") + (one ? "dataset" : "datasets");
  $("match-count").textContent = found.length > MAX_LISTED
    ? `${found.length} ${shown} match; showing the first ${MAX_LISTED}, refine the search`
    : `${found.length} ${shown}${terms.length ? (one ? " matches" : " match") : ""}`;
}

$("search").oninput = renderList;
$("show-all").onchange = renderList;

function select(d) {
  if (running) return;
  selected = d;
  renderList();
  const [R, C] = d.shape;
  const facts = [
    ["path", d.path],
    ["shape", `${R} rows × ${C} columns`],
    ["type", d.dtype],
    ["read as", d.kind === "complex" ? "complex interferogram z" : "wrapped phase ψ in radians (z = e^{jψ})"],
  ];
  $("facts").replaceChildren(...facts.flatMap(([k, v]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = v;
    return [dt, dd];
  }));

  // coherence: same-shape real rasters; prefer one named like coherence next to the dataset
  const sel = $("coherence");
  sel.replaceChildren(new Option("none: estimated in the window", ""));
  const parent = d.path.slice(0, d.path.lastIndexOf("/"));
  const cands = file.datasets.filter((c) => c.kind === "real" && c !== d && c.shape[0] === R && c.shape[1] === C);
  for (const c of cands) sel.add(new Option(c.path, c.path));
  const guess = cands.filter((c) => /coh/i.test(c.path)).sort((a, b) => (b.path.startsWith(parent) ? 1 : 0) - (a.path.startsWith(parent) ? 1 : 0))[0];
  sel.value = guess ? guess.path : "";

  if (file.looks) {
    $("looks").value = file.looks.azimuth.value * file.looks.range.value;
    $("looks-hint").textContent = `from the file: ${file.looks.azimuth.value} azimuth × ${file.looks.range.value} range looks`;
  } else {
    $("looks-hint").textContent = "the file does not say: enter the product's number of looks";
  }

  const complexOut = $("out-kind").options[0];
  complexOut.disabled = d.kind !== "complex";
  if (d.kind !== "complex") $("out-kind").value = "real";
  updateOutputNote();

  show("picked");
  show("s-filter");
  show("s-view");
  show("s-save", false);
  result = null;
  status("");
  clear($("after"));
  $("after-cap").textContent = "filtered phase";
  showCompare(false);
  preview(d);
}

async function preview(d) {
  const token = ++previewToken;
  clear($("before"));
  $("before-cap").textContent = "input phase: reading a preview…";
  try {
    const p = await h5.call("preview", { path: d.path, maxSide: PREVIEW_SIDE });
    if (token !== previewToken) return;
    draw($("before"), p.phase, p.rows, p.cols);
    $("before-cap").textContent = `input phase${p.step > 1 ? ` (every ${p.step}th sample)` : ""}`;
  } catch (e) {
    if (token === previewToken) $("before-cap").textContent = `input phase: no preview (${e.message})`;
  }
}

// ---------------------------------------------------------------- 3. filter

const mode = () => document.querySelector("input[name=mode]:checked").value;

function updateOutputNote() {
  if (!selected) return;
  const [R, C] = selected.shape;
  const copy = mode() === "copy";
  $("kind-row").hidden = copy;
  const bytes = R * C * (copy ? 0 : $("out-kind").value === "complex" ? 8 : 4);
  $("mem-note").textContent = copy
    ? `Keeps every other dataset and attribute; the dataset keeps its type (${selected.dtype}). Needs about ${fmtBytes(2.5 * file.size)} of memory for a ${fmtBytes(file.size)} file.`
    : `About ${fmtBytes(bytes)}${$("deflate").value !== "0" ? " before compression; noisy phase compresses little, and deflate makes writing several times slower" : ""}.`;
}

document.querySelectorAll("input[name=mode]").forEach((r) => (r.onchange = updateOutputNote));
$("out-kind").onchange = updateOutputNote;
$("deflate").onchange = updateOutputNote;
$("win").onchange = () => {
  const lee = $("win").value.startsWith("lee");
  $("width").disabled = lee;
  if (lee) $("width").value = "";
};

function settings() {
  const [model, size] = $("win").value.split(":");
  return {
    looks: Number($("looks").value),
    model,
    size: Number(size),
    width: $("width").value ? Number($("width").value) : undefined,
    variant: $("variant").value,
    centre: $("centre").value,
    revise: Number($("revise").value),
  };
}

function setRunning(on) {
  running = on;
  $("run").disabled = on;
  show("cancel", on);
  $("cancel").disabled = false;
  show("progress", on);
  for (const id of ["file", "example", "search", "coherence", "looks", "win", "width", "device", "variant", "centre", "revise", "out-kind", "deflate"]) $(id).disabled = on;
  document.querySelectorAll("input[name=mode], #list button").forEach((b) => (b.disabled = on || b.classList.contains("off")));
  if (!on) $("win").onchange();
}

$("cancel").onclick = () => { cancelRequested = true; $("cancel").disabled = true; status("cancelling after this band…"); };

$("run").onclick = async () => {
  const d = selected;
  const s = settings();
  if (!(s.looks > 0)) { status("The number of looks must be > 0."); return; }
  if (s.revise > s.size) { status(`The centre revision K = ${s.revise} is larger than the window (${s.size}).`); return; }
  const [R, C] = d.shape;
  const e = Math.floor(s.size / 2);
  const m = mode();
  const outKind = m === "copy" ? d.kind : $("out-kind").value;
  const coh = $("coherence").value || null;
  // "gpu:<precision>" or "cpu"; the default df64 falls back to f32 on a GPU that fails its self-test
  const [device, precision] = $("device").value.split(":");
  const used = new Set();

  setRunning(true);
  cancelRequested = false;
  result = null;
  show("s-save", false);
  $("progress").value = 0;
  clear($("after"));
  showCompare(false);
  const t0 = performance.now();
  try {
    status(m === "copy" ? `copying ${fmtBytes(file.size)} into memory…` : "creating the output file…");
    const attrs = {
      lee2020_filter: JSON.stringify({
        software: "insar-phase-filter-wasm 0.1.0 (refined Lee filter, Lee et al. 2020)",
        date: new Date().toISOString(),
        source_file: file.name,
        source_dataset: d.path,
        coherence: coh ?? "local estimate",
        looks: s.looks,
        model: s.model,
        size: s.size,
        width: s.width ?? "adaptive",
        variant: s.variant,
        centre: s.centre,
        revise: s.revise,
        device: device === "gpu" ? `gpu (WebGPU, ${precision})` : "cpu (f64)",
        edges: "symmetric padding by floor(size / 2): same shape as the input",
        invalid: "non-finite input samples are filtered as 0 and written as NaN",
      }),
    };
    const { chunkRows } = await h5.call("prepare", { src: d.path, coh, mode: m, outKind, deflate: Number($("deflate").value), attrs });
    const bandRows = bandHeight(R, C, chunkRows, BAND_PIXELS);
    const step = Math.max(1, Math.ceil(Math.max(R, C) / PREVIEW_SIDE));
    const pr = Math.ceil(R / step), pc = Math.ceil(C / step);
    const pv = { step, rows: pr, cols: pc, input: new Float32Array(pr * pc).fill(NaN), output: new Float32Array(pr * pc).fill(NaN) };
    const tRun = performance.now();

    const filter = async (z, rows, cols, c) => {
      if (device === "gpu") {
        const r = await gpuFilter(z, rows, cols, c, { ...s, precision: precision === "df64" ? undefined : precision });
        used.add(`${r.device} (${r.precision})`);
        return r.phase;
      }
      used.add("cpu");
      return cpu.filter(z, rows, cols, { ...s, coherence: c ?? undefined });
    };
    const { invalid, bands } = await runBands({
      rows: R, cols: C, e,
      complex: d.kind === "complex",
      hasCoherence: !!coh,
      wantAmplitude: outKind === "complex",
      bandRows,
      read: (r0, r1) => h5.call("read", { r0, r1 }),
      filter,
      write: (y0, y1, phase, amp) => h5.call("write", { y0, y1, phase, amp }, [phase.buffer, ...(amp ? [amp.buffer] : [])]),
      preview: pv,
      cancelled: () => cancelRequested,
      progress: (k, n) => {
        $("progress").value = k / n;
        const el = (performance.now() - tRun) / 1000;
        status(`band ${k} of ${n} · ${fmtTime(el)}${k < n ? ` · about ${fmtTime((el / k) * (n - k))} left` : ""}`);
        draw($("after"), pv.output, pr, pc);
      },
    });
    status("closing the file…");
    const { blob } = await h5.call("finish");
    const secs = (performance.now() - t0) / 1000;
    result = { blob, saved: false };
    draw($("before"), pv.input, pr, pc);
    draw($("after"), pv.output, pr, pc);
    $("after-cap").textContent = `filtered phase${step > 1 ? ` (every ${step}th sample)` : ""}`;
    showCompare(true);
    const dev = [...used].join(" + ");
    status(`done in ${fmtTime(secs)}`);
    $("save-info").textContent = [
      `${fmtBytes(blob.size)}`,
      `${R} × ${C} samples in ${bands} band${bands > 1 ? "s" : ""} on ${dev === "cpu" ? "the CPU" : dev === "gpu" ? "the GPU" : dev}`,
      invalid ? `${invalid} invalid input samples written as NaN` : "no invalid input samples",
      m === "copy" ? "whole file, dataset filtered in place" : `only ${d.path}`,
      "settings in the dataset's attribute lee2020_filter",
    ].join(" · ");
    show("s-save");
    $("out-name").focus();
    $("out-name").select();
  } catch (err) {
    await h5.call("discard").catch(() => {});
    status(cancelRequested ? "cancelled" : `failed: ${err.message}`);
    if (!cancelRequested) console.error(err);
  } finally {
    setRunning(false);
  }
};

// ---------------------------------------------------------------- before / after comparison

// After a run the two previews are shown on top of each other, the filtered one clipped to the
// right of a divider that follows the pointer or the slider; "Side by side" returns to the two
// figures (the choice is kept for the next runs). During a run the side-by-side view stays, as it
// shows the bands arriving.
let compareReady = false, sideBySide = false;

function copyCanvas(from, to) {
  if (to.width !== from.width || to.height !== from.height) { to.width = from.width; to.height = from.height; }
  const ctx = to.getContext("2d");
  ctx.clearRect(0, 0, to.width, to.height);
  ctx.drawImage(from, 0, 0);
}

/** on: a finished run (copy the previews into the comparison); off: back to the plain views. */
function showCompare(on) {
  compareReady = on;
  if (on) {
    copyCanvas($("before"), $("cmp-before"));
    copyCanvas($("after"), $("cmp-after"));
    $("cmp-cap").textContent = `${$("before-cap").textContent} (left) · ${$("after-cap").textContent} (right): drag across the image or use the slider`;
  }
  layoutViews();
}

function layoutViews() {
  const cmp = compareReady && !sideBySide;
  show("compare", cmp);
  show("views", !cmp);
  show("view-mode-row", compareReady);
  $("view-mode").textContent = sideBySide ? "Compare with a slider" : "Side by side";
}

function setDivider(frac) {
  const f = Math.min(1, Math.max(0, frac));
  $("cmp-stage").style.setProperty("--pos", `${(100 * f).toFixed(2)}%`);
  $("cmp").value = Math.round(1000 * f);
}

$("view-mode").onclick = () => { sideBySide = !sideBySide; layoutViews(); };
$("cmp").oninput = () => setDivider($("cmp").value / 1000);
{
  const stage = $("cmp-stage");
  const at = (e) => setDivider((e.clientX - stage.getBoundingClientRect().left) / stage.clientWidth);
  stage.onpointerdown = (e) => { stage.setPointerCapture(e.pointerId); at(e); };
  stage.onpointermove = (e) => { if (stage.hasPointerCapture(e.pointerId)) at(e); };
}

// ---------------------------------------------------------------- 4. save

$("save").onclick = async () => {
  if (!result) return;
  let name = $("out-name").value.trim() || outputName(file.name);
  if (!/\.(h5|hdf5|he5|hdf|nc|nc4)$/i.test(name)) name += ".h5";
  $("out-name").value = name;
  // Chrome / Edge: choose where to write it; elsewhere: the browser's download folder
  if (window.showSaveFilePicker) {
    try {
      const handle = await window.showSaveFilePicker({ suggestedName: name });
      const w = await handle.createWritable();
      await result.blob.stream().pipeTo(w);
      result.saved = true;
      status(`saved as ${handle.name}`);
      return;
    } catch (e) {
      if (e.name === "AbortError") return;
      console.warn("save picker failed, downloading instead:", e);
    }
  }
  const url = URL.createObjectURL(result.blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
  result.saved = true;
  status(`saved as ${name} (download folder)`);
};

addEventListener("beforeunload", (e) => {
  if (running || (result && !result.saved)) e.preventDefault();
});
