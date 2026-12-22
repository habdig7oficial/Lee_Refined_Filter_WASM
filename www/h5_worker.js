// The demo's HDF5 side, in a worker: h5wasm reads the user's file through WORKERFS (a read-only
// mount of the File object: HDF5 reads only the bytes it needs, so a file of several GB is never
// loaded whole) and builds the output file in memory (MEMFS). Nothing is sent anywhere: the
// output leaves this worker as a Blob, which the page saves to disk.
//
// Messages {id, op, ...} -> {id, ...result} | {id, error}:
//   open {file} | example {}           -> {name, size, datasets, looks}
//   preview {path, maxSide}            -> {phase, rows, cols, step}
//   prepare {src, coh, mode, outKind, deflate, attrs} -> {chunkRows}
//   read {r0, r1}                      -> {z, coh}       rows [r0, r1) of the source (and coherence)
//   write {y0, y1, phase, amp}         -> {}             rows [y0, y1) of the output
//   finish {}                          -> {blob}
//   discard {}                         -> {}
import h5wasm from "./vendor/h5wasm/hdf5_hl.js";
import * as io from "./h5io.js";

const M = await h5wasm.ready;
const FS = M.FS;
FS.mkdir("/in");
FS.mkdir("/mem");
const OUT = "/mem/out.h5";

let input = null; // {h5, bytes: () => Promise<Uint8Array>, name, size, mounted}
let job = null;   // {src: {path, codec, rows, cols}, coh: {path, codec} | null, out: {h5, path, codec}}

function closeInput() {
  if (!input) return;
  try { input.h5.close(); } catch { /* already closed */ }
  if (input.mounted) FS.unmount("/in");
  else try { FS.unlink(input.fsPath); } catch { /* gone */ }
  input = null;
}

function discard() {
  if (!job) return;
  try { job.out.h5.close(); } catch { /* already closed */ }
  try { FS.unlink(OUT); } catch { /* not created */ }
  job = null;
}

function openPath(fsPath, extra) {
  let h5;
  try {
    h5 = new h5wasm.File(fsPath, "r");
    if (!(h5.file_id > 0n)) throw new Error();
  } catch {
    throw new Error("not an HDF5 file (or HDF5 could not open it)");
  }
  input = { h5, fsPath, ...extra };
  const { datasets, looks } = io.scan(h5, M);
  return { name: input.name, size: input.size, datasets, looks };
}

/** Synthetic example: smooth fringes plus circular-Gaussian speckle of coherence rho, L looks. */
function example() {
  const n = 1024, L = 4;
  let s = 7;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  const gauss = () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
  const z = new Float32Array(2 * n * n), coh = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const u = x / n - 0.5, v = y / n - 0.5;
    const phi = 60 * (u * u + 0.6 * v * v) + 12 * Math.sin(3 * u + 2 * v);
    const rho = 0.25 + 0.6 * (0.5 + 0.5 * Math.cos(5 * u - 3 * v)); // coherence varies over the scene
    const k = Math.sqrt((1 - rho) / rho);
    let re = 0, im = 0;
    for (let l = 0; l < L; l++) { re += Math.cos(phi) + k * gauss() * Math.SQRT1_2; im += Math.sin(phi) + k * gauss() * Math.SQRT1_2; }
    const i = y * n + x;
    z[2 * i] = re / L; z[2 * i + 1] = im / L; coh[i] = rho;
  }
  for (let y = 0; y < 40; y++) for (let x = 0; x < 120; x++) z[2 * (y * n + x)] = z[2 * (y * n + x) + 1] = NaN; // a no-data corner
  const p = "/mem/example.h5";
  const f = new h5wasm.File(p, "w");
  const g = "/science/interferogram";
  io.createDataset(f, g + "/wrappedInterferogram", "complex", n, n, [256, 256], M);
  io.writeRows(f, g + "/wrappedInterferogram", 0, n, n, new Uint8Array(z.buffer), M);
  io.createDataset(f, g + "/coherenceMagnitude", "real", n, n, [256, 256], M);
  io.writeRows(f, g + "/coherenceMagnitude", 0, n, n, new Uint8Array(coh.buffer), M);
  io.ensureGroups(f, "/science/metadata", M);
  const meta = f.get("/science/metadata");
  meta.create_dataset({ name: "numberOfAzimuthLooks", data: new Uint32Array([2]), shape: [], dtype: "<I" });
  meta.create_dataset({ name: "numberOfRangeLooks", data: new Uint32Array([2]), shape: [], dtype: "<I" });
  f.create_attribute("title", "Synthetic interferogram (insar-phase-filter demo)");
  f.close();
  const size = FS.stat(p).size;
  return openPath(p, { name: "example.h5", size, mounted: false, bytes: async () => FS.readFile(p) });
}

/** Writes `bytes` to a MEMFS file without a second copy (MEMFS adopts the array). */
function writeOwned(path, bytes) {
  const s = FS.open(path, "w");
  FS.write(s, bytes, 0, bytes.length, 0, true);
  FS.close(s);
}

async function prepare({ src, coh, mode, outKind, deflate, attrs }) {
  discard();
  const ds = input.h5.get(src);
  const codec = io.codecOf(ds.metadata, M);
  const [rows, cols] = ds.shape.map(Number);
  const srcChunks = io.chunksOf(ds.metadata);
  const c = coh ? { path: coh, codec: io.codecOf(input.h5.get(coh).metadata, M) } : null;
  let h5, outCodec, chunkRows;
  if (mode === "copy") {
    // the whole file, with the dataset overwritten in place in its own type
    writeOwned(OUT, await input.bytes());
    h5 = new h5wasm.File(OUT, "a");
    outCodec = codec;
    chunkRows = srcChunks ? srcChunks[0] : 1;
  } else {
    h5 = new h5wasm.File(OUT, "w");
    const chunks = srcChunks ?? [256, 512];
    io.createDataset(h5, src, outKind, rows, cols, chunks, M, deflate);
    outCodec = io.codecOf(h5.get(src).metadata, M);
    io.copyAttrs(input.h5, h5, M);
    io.copyAttrs(ds, h5.get(src), M);
    chunkRows = chunks[0];
  }
  const out = h5.get(src);
  for (const [k, v] of Object.entries(attrs)) io.setAttr(out, k, v);
  job = { src: { path: src, codec, rows, cols }, coh: c, out: { h5, path: src, codec: outCodec } };
  return { chunkRows };
}

const ops = {
  async open({ file }) {
    discard();
    closeInput();
    FS.mount(FS.filesystems.WORKERFS, { files: [file] }, "/in");
    try {
      return openPath("/in/" + file.name, { name: file.name, size: file.size, mounted: true, bytes: async () => new Uint8Array(await file.arrayBuffer()) });
    } catch (e) {
      if (input) closeInput();
      else FS.unmount("/in");
      throw e;
    }
  },
  example() {
    discard();
    closeInput();
    return example();
  },
  preview({ path, maxSide }) {
    const ds = input.h5.get(path);
    const [rows, cols] = ds.shape.map(Number);
    const step = Math.max(1, Math.ceil(Math.max(rows, cols) / maxSide));
    const r = io.readPreview(input.h5, path, io.codecOf(ds.metadata, M), rows, cols, step, M);
    return { result: { ...r, step }, transfer: [r.phase.buffer] };
  },
  prepare,
  read({ r0, r1 }) {
    const { src, coh } = job;
    const z = io.readRows(input.h5, src.path, src.codec, r0, r1, src.cols, M);
    const c = coh ? io.readRows(input.h5, coh.path, coh.codec, r0, r1, src.cols, M) : null;
    return { result: { z, coh: c }, transfer: [z.buffer, ...(c ? [c.buffer] : [])] };
  },
  write({ y0, y1, phase, amp }) {
    const { out, src } = job;
    io.writeRows(out.h5, out.path, y0, y1 - y0, src.cols, io.encode(out.codec, phase, amp), M);
    return {};
  },
  finish() {
    const { out } = job;
    out.h5.close();
    const node = FS.lookupPath(OUT).node;
    // MEMFS keeps the file in node.contents (Uint8Array, usedBytes long); fall back to a copy
    const bytes = node.contents instanceof Uint8Array ? node.contents.subarray(0, node.usedBytes) : FS.readFile(OUT);
    const blob = new Blob([bytes], { type: "application/x-hdf5" });
    FS.unlink(OUT);
    job = null;
    return { blob };
  },
  discard() {
    discard();
    return {};
  },
};

// one message at a time: an op that awaits (prepare reads the file) must finish before the next
let queue = Promise.resolve();
onmessage = ({ data: { id, op, ...args } }) => {
  queue = queue.then(async () => {
    try {
      const r = (await ops[op](args)) ?? {};
      const { result, transfer } = "result" in r ? r : { result: r, transfer: [] };
      postMessage({ id, ...result }, transfer);
    } catch (e) {
      postMessage({ id, error: e?.message || String(e) });
    }
  });
};
postMessage({ ready: true });
