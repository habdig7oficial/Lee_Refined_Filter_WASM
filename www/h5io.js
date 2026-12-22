// HDF5 access for the demo, on top of h5wasm (the HDF5 C library compiled to WebAssembly).
// Pure functions of an open h5wasm File and the h5wasm Module: used by h5_worker.js in the
// browser and by h5_check.js in Deno.
//
// Bands are read and written as raw bytes (Module.get_dataset_data / set_dataset_data with the
// file's own type as memory type), not through h5wasm's slice(): that converts a compound
// {r, i} element into a JavaScript array per sample, far too slow for 10^8 samples.
//
// Supported datasets (2-D):
//   complex  compound of two floats ({r, i}, {re, im}, {real, imag}: NISAR, h5py complex64 /
//            complex128) or HDF5 2.0's native complex type: the interferogram z;
//   real     float32 / float64: wrapped phase psi in radians (z = e^{j psi}), or a coherence |rho|.

/** Name and class of an HDF5 type, for the dataset list. */
function typeLabel(m, M) {
  const T = M.H5T_class_t;
  switch (m.type) {
    case T.H5T_FLOAT.value: return `float${8 * m.size}`;
    case T.H5T_INTEGER.value: return `${m.signed ? "int" : "uint"}${8 * m.size}`;
    case T.H5T_STRING.value: return "string";
    case T.H5T_COMPOUND.value: return `compound {${m.compound_type.members.map((x) => x.name).join(", ")}}`;
    case T.H5T_ENUM.value: return "enum";
    default: return T.H5T_COMPLEX && m.type === T.H5T_COMPLEX.value ? `complex${8 * m.size}` : "other";
  }
}

const isFloat = (m, M) => m.type === M.H5T_class_t.H5T_FLOAT.value && (m.size === 4 || m.size === 8);

/**
 * How to decode one element: `{kind: "complex" | "real", size, parts: [{off, size}, ...]}`
 * (parts: real then imaginary byte offsets inside the element), or null if unsupported.
 */
export function codecOf(meta, M) {
  const T = M.H5T_class_t;
  if (isFloat(meta, M)) return { kind: "real", size: meta.size, parts: [{ off: 0, size: meta.size }] };
  if (T.H5T_COMPLEX && meta.type === T.H5T_COMPLEX.value && (meta.size === 8 || meta.size === 16)) {
    const h = meta.size / 2;
    return { kind: "complex", size: meta.size, parts: [{ off: 0, size: h }, { off: h, size: h }] };
  }
  if (meta.type === T.H5T_COMPOUND.value) {
    let ms = meta.compound_type.members;
    if (ms.length === 2 && ms.every((x) => isFloat(x, M) && !x.shape?.length)) { // scalar members
      if (/^(i|im|imag|imaginary)$/i.test(ms[0].name)) ms = [ms[1], ms[0]];
      return { kind: "complex", size: meta.size, parts: ms.map((x) => ({ off: x.offset, size: x.size })) };
    }
  }
  return null;
}

/** The interleaved float32 fast path: (re, im) at byte 0 and 4 of an 8-byte element. */
const f32pair = (c) => c.kind === "complex" && c.size === 8 && c.parts[0].off === 0 && c.parts[1].off === 4;

/**
 * Every dataset of the file: `{path, shape, dtype, kind}` (kind "complex" / "real" for 2-D
 * datasets the filter can read, else null), and the number of looks if the file records it
 * (NISAR: numberOfAzimuthLooks x numberOfRangeLooks).
 */
export function scan(file, M) {
  const datasets = [];
  const looks = {};
  const seen = new Set();
  const walk = (path, depth) => {
    if (depth > 64) return;
    for (const name of file.get(path).keys()) {
      const p = (path === "/" ? "" : path) + "/" + name;
      const t = file.get_type(p);
      if (t === M.H5G_GROUP) {
        if (!seen.has(p)) { seen.add(p); walk(p, depth + 1); }
      } else if (t === M.H5G_DATASET) {
        let meta;
        try { meta = file.get(p).metadata; } catch { continue; }
        const shape = (meta.shape ?? []).map(Number);
        const codec = codecOf(meta, M);
        datasets.push({ path: p, shape, dtype: typeLabel(meta, M), kind: shape.length === 2 && codec ? codec.kind : null });
        const m = /numberOf(Azimuth|Range)Looks$/.exec(name);
        if (m && shape.length === 0 && meta.type === M.H5T_class_t.H5T_INTEGER.value) {
          const key = m[1].toLowerCase();
          if (!(key in looks)) looks[key] = { value: Number(file.get(p).value), path: p };
        }
      }
    }
  };
  walk("/", 0);
  return { datasets, looks: looks.azimuth && looks.range ? looks : null };
}

/** Raw bytes of a hyperslab, in the file type's layout (little-endian). */
function rawRead(file, path, offset, count, stride, size, M) {
  const n = count.reduce((a, b) => a * b, 1) * size;
  const p = M._malloc(Math.max(1, n));
  if (!p) throw new Error(`out of memory reading ${path} (${(n / 2 ** 20).toFixed(0)} MiB)`);
  try {
    const s = M.get_dataset_data(file.file_id, path, count.map(BigInt), offset.map(BigInt), stride.map(BigInt), BigInt(p));
    if (s < 0) throw new Error(`could not read ${path}`);
    return M.HEAPU8.slice(p, p + n);
  } finally {
    M._free(p);
  }
}

/** Decodes n elements: Float32Array of 2n (re, im) values for complex, n values for real. */
export function decode(raw, codec, n) {
  const c = codec.kind === "complex" ? 2 : 1;
  if (f32pair(codec) || (codec.kind === "real" && codec.size === 4)) return new Float32Array(raw.buffer, raw.byteOffset, c * n);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const out = new Float32Array(c * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < c; k++) {
      const { off, size } = codec.parts[k], o = i * codec.size + off;
      out[c * i + k] = size === 4 ? dv.getFloat32(o, true) : dv.getFloat64(o, true);
    }
  }
  return out;
}

/** Encodes phase psi (and amplitude for complex: z = |z| e^{j psi}) into the file type's bytes. */
export function encode(codec, phase, amp) {
  const n = phase.length;
  const out = new Uint8Array(n * codec.size);
  if (codec.kind === "real" && codec.size === 4) { new Float32Array(out.buffer).set(phase); return out; }
  if (f32pair(codec)) {
    const f = new Float32Array(out.buffer);
    for (let i = 0; i < n; i++) { f[2 * i] = amp[i] * Math.cos(phase[i]); f[2 * i + 1] = amp[i] * Math.sin(phase[i]); }
    return out;
  }
  const dv = new DataView(out.buffer);
  const put = (o, size, v) => (size === 4 ? dv.setFloat32(o, v, true) : dv.setFloat64(o, v, true));
  for (let i = 0; i < n; i++) {
    const [re, im] = codec.parts, o = i * codec.size;
    if (codec.kind === "real") put(o + re.off, re.size, phase[i]);
    else { put(o + re.off, re.size, amp[i] * Math.cos(phase[i])); put(o + im.off, im.size, amp[i] * Math.sin(phase[i])); }
  }
  return out;
}

/** Rows [r0, r1) of a 2-D dataset, decoded (see decode). */
export function readRows(file, path, codec, r0, r1, cols, M) {
  const raw = rawRead(file, path, [r0, 0], [r1 - r0, cols], [1, 1], codec.size, M);
  return decode(raw, codec, (r1 - r0) * cols);
}

/** Every step-th row and column, as wrapped phase (NaN where not finite). */
export function readPreview(file, path, codec, rows, cols, step, M) {
  const pr = Math.ceil(rows / step), pc = Math.ceil(cols / step);
  const v = decode(rawRead(file, path, [0, 0], [pr, pc], [step, step], codec.size, M), codec, pr * pc);
  const phase = new Float32Array(pr * pc);
  for (let i = 0; i < phase.length; i++) {
    if (codec.kind === "real") phase[i] = Number.isFinite(v[i]) ? v[i] : NaN;
    else phase[i] = Number.isFinite(v[2 * i]) && Number.isFinite(v[2 * i + 1]) ? Math.atan2(v[2 * i + 1], v[2 * i]) : NaN;
  }
  return { phase, rows: pr, cols: pc };
}

/** Writes rows [y0, y0 + n) of a 2-D dataset from bytes in its own type's layout. */
export function writeRows(file, path, y0, n, cols, bytes, M) {
  const p = M._malloc(Math.max(1, bytes.length));
  if (!p) throw new Error(`out of memory writing ${path}`);
  try {
    M.HEAPU8.set(bytes, p);
    const s = M.set_dataset_data(file.file_id, path, [BigInt(n), BigInt(cols)], [BigInt(y0), 0n], [1n, 1n], BigInt(p));
    if (s < 0) throw new Error(`could not write ${path}`);
  } finally {
    M._free(p);
  }
}

/** Chunk shape of a dataset ([rows, cols]), or null if it is contiguous. */
export function chunksOf(meta) {
  return meta.chunks ? meta.chunks.map(Number) : null;
}

/** Creates the groups of `path` that are missing. */
export function ensureGroups(file, path, M) {
  let g = "";
  for (const part of path.split("/").filter(Boolean)) {
    g += "/" + part;
    const t = file.get_type(g);
    if (t === M.H5G_GROUP) continue;
    if (t >= 0) throw new Error(`${g} exists and is not a group`);
    file.get(g.slice(0, g.lastIndexOf("/")) || "/").create_group(part);
  }
}

/**
 * Creates an empty chunked dataset of `rows` x `cols` (complex64 as the compound {r, i} that h5py
 * and NISAR use, or float32), deflate-compressed at level `deflate` (0: none), and returns it;
 * rows are then written band by band. (h5wasm's create_dataset writes all data at once, so the
 * dataset is created with 0 rows and resized.) Deflate costs much and gains little on noisy
 * floats: NISAR's 9120 x 10547 complex64 interferogram, filtered, took 22 s to write at level 1
 * for 688 instead of 770 MiB.
 */
export function createDataset(file, path, kind, rows, cols, chunks, M, deflate = 0) {
  const i = path.lastIndexOf("/");
  const parent = path.slice(0, i) || "/", name = path.slice(i + 1);
  ensureGroups(file, parent, M);
  const complex = kind === "complex";
  const ds = file.get(parent).create_dataset({
    name,
    data: complex ? new Map([["r", new Float32Array(0)], ["i", new Float32Array(0)]]) : new Float32Array(0),
    dtype: complex ? [["r", "<f"], ["i", "<f"]] : "<f",
    shape: [0, cols],
    maxshape: [rows, cols],
    chunks: [Math.max(1, Math.min(rows, chunks[0])), Math.max(1, Math.min(cols, chunks[1]))],
    ...(deflate ? { compression: "gzip", compression_opts: deflate } : {}),
  });
  ds.resize([rows, cols]);
  return file.get(path);
}

/** Copies the string and numeric attributes of `src` to `dst` (others are skipped). */
export function copyAttrs(src, dst, M) {
  const T = M.H5T_class_t;
  for (const name of Object.keys(src.attrs)) {
    try {
      const a = src.attrs[name], m = a.metadata;
      if (![T.H5T_STRING.value, T.H5T_FLOAT.value, T.H5T_INTEGER.value].includes(m.type)) continue;
      setAttr(dst, name, a.value, a.shape, a.dtype);
    } catch { /* an attribute h5wasm cannot rewrite: skipped */ }
  }
}

/** Sets an attribute, replacing one of the same name. */
export function setAttr(obj, name, value, shape, dtype) {
  if (name in obj.attrs) obj.delete_attribute(name);
  obj.create_attribute(name, value, shape, dtype);
}
