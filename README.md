# insar-phase-filter-wasm

The refined Lee InSAR phase filter (Lee et al., 2020) for JavaScript, compiled from the Rust crate
[`insar-phase-filter`](https://crates.io/crates/insar-phase-filter) to WebAssembly, It also includes a alternative window model . It runs in
browsers, in Web Workers and in Deno.

| Device | What runs | Precision |
|---|---|---|
| `"gpu"` | the native WGSL kernels on **WebGPU** (the same shaders as Metal / Vulkan / DX12) | 32-bit floats |
| `"cpu"` | the CPU filter: one thread in `insar-phase-filter-wasm`; rayon on Web Workers in `insar-phase-filter-wasm-threads` | 64-bit floats; equal to native up to the last-bit rounding of `sin` / `cos` / `atan2` |

If `"gpu"` is requested but WebGPU is unavailable, the filter runs on the CPU and logs a console
warning, as the Python binding does.

## Install

```sh
npm install insar-phase-filter-wasm            # any page, main thread or worker
npm install insar-phase-filter-wasm-threads    # multi-threaded CPU (needs cross-origin isolation, see below)
```

The packages are ES modules (`--target web`): `import init, { ... } from "insar-phase-filter-wasm"`,
then `await init()`. From Rust, the crate `insar-phase-filter-wasm` on crates.io is the source of
both packages.

## Build

```sh
cargo install wasm-pack                 # once
rustup component add rust-src           # once, only for pkg-threads (std rebuilt with atomics)
./build.sh                              # -> pkg/, pkg-threads/ and www/vendor/h5wasm/
./build.sh --no-threads                 # -> pkg/ and www/vendor/h5wasm/ only (no nightly rust-src)
python3 serve.py                        # http://localhost:8000/www/
```

### GitHub Pages

`.github/workflows/deploy-docs.yml` publishes the demo with the rustdoc on every push to
`master` (or by hand: *Actions → Run workflow*). The rustdoc stays at the site root and the demo
goes to `/demo/` (`/demo/www/` loads `/demo/pkg/`). Enable it once under *Settings → Pages →
Source: GitHub Actions*.

GitHub Pages cannot send the COOP / COEP headers, so the page is not cross-origin isolated
there. The workflow therefore builds only `pkg/` (`build.sh --no-threads`). WebGPU works as
anywhere else, and the CPU fallback runs on one thread. To check the deployed layout locally,
assemble the site as the workflow does and run `python3 demo_check.py --pages <site dir>`.

## Demo page (`www/`): filter an HDF5 file locally

1. **Open:** choose or drop an `.h5` file, or generate an example.
2. **Find the dataset:** search the datasets by path; the largest complex 2-D dataset named like an
   interferogram is picked first. A coherence raster of the same shape (one named `coh…`) is used
   when there is one. The number of looks is read from the file when it records it (NISAR:
   `numberOfAzimuthLooks × numberOfRangeLooks`).
3. **Filter:** on WebGPU or the CPU.
4. **Save:** as `<file>_filtered.h5` by default; the name can be changed. The output is either the
   whole file with the dataset filtered in place (same type), or only the filtered dataset at the
   same path (complex64 or float32 phase, optionally deflated). Its settings are stored in the
   attribute `lee2020_filter` (JSON).

**Nothing leaves the computer.**
- **HDF5 in the browser:** [h5wasm](https://github.com/usnistgov/h5wasm) (the HDF5 C library in
  WebAssembly) runs in a worker (`h5_worker.js`). It reads the file through a read-only lazy
  mount, so a multi-GB file is never loaded whole, and it builds the output in memory. The output
  reaches the disk through the save dialog (Chrome / Edge) or a download.
- **No other origin:** h5wasm is served from `www/vendor/` (fetched by `build.sh`, pinned). A
  Content-Security-Policy (in the page and in `serve.py`'s headers, so the workers are covered too)
  forbids every request to another origin.

**Band processing** (`pipeline.js`):
- **Shape:** the image is filtered in bands of whole chunk rows. Each band is padded symmetrically,
  so the output has the input's shape, like the Python binding's `same=True`.
- **Halo:** each band also needs **2e rows** above and below, not e. The IDW refinement (eqs. 8–11)
  combines the coarse directions of the N × N neighbourhood, so a centre depends on a
  (4e + 1) × (4e + 1) footprint. With a halo of e only, about 8 % of a band's centres differed.
  With 2e the result equals filtering the whole image, bit for bit.
- **Invalid samples:** non-finite samples are filtered as 0 and written back as NaN.

**Measured** (NISAR RIFG `swiss_alps.h5`, 1.4 GB, 9120 × 10547 complex64, L = 30, coherence
raster, Apple M3 Pro, 2026-12-22):

| run | time |
|---|---|
| Deno, WebGPU, only the dataset (`h5_check.js`) | 10.3 s: read + inflate 5.9 s, filter 1.5 s, write 2.4 s |
| the same with deflate 1 on the output | 29.7 s (22 s writing, for 688 instead of 756 MiB) |
| headless Firefox, page, CPU 11 threads, only the dataset | 16.4 s |
| headless Firefox, page, CPU 11 threads, whole file | 28.0 s (1.33 GB saved) |

Whole-file mode holds the file in memory: about 2.5 × its size.

- **`pkg/`** (npm `insar-phase-filter-wasm`) runs on any page, on the main thread or in a worker.
- **`pkg-threads/`** (npm `insar-phase-filter-wasm-threads`) has three requirements:
  - **Shared memory.** It needs `SharedArrayBuffer`, so the page must be *cross-origin isolated*:
    serve it with `Cross-Origin-Opener-Policy: same-origin` and
    `Cross-Origin-Embedder-Policy: require-corp` (`serve.py` does).
  - **A worker.** Call it from a Web Worker, never from the main thread. The caller of a rayon
    job waits for it, and a browser's main thread may not block (`Atomics.wait`). The demo
    keeps `pkg/` on the main thread and sends CPU runs to `www/cpu_worker.js`.
  - **Two build fixes,** both done by `build.sh`:
    - **Linker flags:** the shared memory is requested explicitly (`--shared-memory`,
      `--import-memory`, `--max-memory`, the TLS exports). `+atomics` alone left the memory
      unshared, and the workers failed with "WebAssembly.Memory object could not be cloned".
    - **Import patch:** wasm-bindgen-rayon's worker helper imports the package as `'../../..'`,
      which only a bundler resolves. The script points it at `insar_phase_filter.js`, so `pkg-threads/`
      also works from a static server.

WebGPU is available in Chrome / Edge 113+, Safari 26+ and Firefox 141+ (Windows, macOS).

## API

```js
import init, { initGpu, lee2020Filter, FilterOptions } from "./pkg/insar_phase_filter.js";

await init();
const gpu = await initGpu();            // true if WebGPU works

const o = new FilterOptions();          // library defaults
o.looks = 4;                            // number of looks L (noise model)
o.device = gpu ? "gpu" : "cpu";
// o.size = 11; o.model = "lee"; o.width = 3.0; o.revise = 0; o.variant = "anchor";
// o.coherence = Float32Array of rows * cols |rho| values (else the local estimate is used)
// o.outputs = "phase";                 // only the phase (GPU: 4 instead of 16 bytes read back per centre, 8 / 20 in df64)
// o.precision = "f32";                 // GPU arithmetic: undefined (= "df64"), "df64-sums", "f32" (see below)

const r = await lee2020Filter(z, rows, cols, o);   // z: Float32Array, interleaved (re, im)
r.rows, r.cols;                         // (rows - 2e) x (cols - 2e) centres, e = floor(N / 2)
const phase = r.phase;                  // Float32Array, filtered phase in (-pi, pi]
const phase64 = r.phase64;              // Float64Array, the same in full (df64 GPU or f64 CPU)
r.b, r.rho, r.count, r.width;           // MMSE weight, coherence used, pixels in range, strip width (0: Omega)
r.device;                               // "gpu" or "cpu": what actually ran
r.precision;                            // "df64", "df64-sums", "f32" (GPU) or "f64" (CPU)
```

- **Options:** `options` is required and only borrowed, so one `FilterOptions` can be reused and
  changed between calls.
- **Getters copy:** each array getter returns a **new copy** out of the wasm memory, so read it
  once into a variable. `r.phase[i]` inside a loop copies the whole plane for every element.
- **`lee2020FilterSync(z, rows, cols, o)`:** the same as `lee2020Filter` without a promise, for
  `device = "cpu"` only (WebGPU must be awaited). It is meant for workers.
- **Noise statistics:** the noise tables (sigma range and noise variance) are built once per
  number of looks and table size, then cached. Building one takes several tens of ms, which every call used to pay.
- **GPU precision:** by default the GPU carries every value as a pair of `f32` ("df64", about 48
  bits), so `phase64` agrees with the CPU to about 1e-14 rad. On WebGPU this costs about 10× the
  plain `f32` kernels on large images (2048²: 405 ms against 41 ms in Deno on an M3 Pro), against about 3× natively;
  set `precision = "f32"` when about 1e-7 rad is enough. `df64Check()` reports the device's
  self-test; if it fails, the default runs in `f32` (with a console warning) and an explicit
  df64 request rejects. Details and measurements: `precision.md` at the repository root.

Multi-threaded CPU, inside a worker:

```js
import init, { initThreadPool, lee2020FilterSync, FilterOptions } from "./pkg-threads/insar_phase_filter.js";
await init();
await initThreadPool(navigator.hardwareConcurrency);
const o = new FilterOptions(); o.device = "cpu"; o.looks = 4;
const r = lee2020FilterSync(z, rows, cols, o);
```

`FilterOptions` fields and defaults:

| field | default | values |
|---|---|---|
| `device` | `"gpu"` | `"gpu"`, `"cpu"` |
| `looks` | 1 | number of looks L > 0 |
| `model` / `size` | `"vieira"` / 9 | vieira 9 or 11, lee 11 |
| `width` | `undefined` (adaptive) | one of `supportedWidths()` (vieira only) |
| `revise` | 3 | 0 (none), 3, 5, 7, 9, 11 (at most `size`) |
| `variant` | `"complex"` | `"complex"`, `"anchor"`, `"literal"`, `"centre"` |
| `centre` | `"revised"` | `"revised"`, `"observed"` |
| `coherence` | none | `Float32Array` of rows × cols values |
| `outputs` | `"all"` | `"all"`, `"phase"` (the other arrays are empty) |
| `precision` | `undefined` (df64, f32 if the self-test fails) | `"df64"`, `"df64-sums"`, `"f32"` (GPU only) |
| `tableSize` | `undefined` (1024; 256 on the f32 GPU) | noise table intervals, at least 2 |

## Tests

Five checks, each covering what the others cannot reach:

```sh
wasm-pack test --headless --firefox --release      # Rust tests in the browser (tests/web.rs)
deno run --allow-read deno_check.js 2048 [out.json]  # WebGPU, every precision, against the wasm CPU (--allow-write for out.json)
python3 browser_check.py 2048 [threads] [--sync]   # pkg-threads/ in headless Firefox
deno run --allow-read h5_check.js [file.h5]        # demo: bands = whole image, HDF5 round trips
python3 demo_check.py [file.h5 [--copy]]           # demo page end to end in headless Firefox
python3 demo_check.py --pages <site dir>           # the same on the GitHub Pages layout (plain server)
```

**`h5_check.js`** (Deno, same modules as the page's workers):
- **Bands:** band-wise = whole padded image, bit for bit, for three window sets, chunk rows
  that do not divide the image, NaN samples, a float64 coherence, a real phase input, and an image
  smaller than the window.
- **Output modes:** both round-trip through HDF5; "copy" keeps every other dataset and attribute.
- **Real file:** with a file argument, the whole real product, timed.

**`demo_check.py`** (headless Firefox, CPU):
- **Steps:** opens the generated example (both output modes) and optionally a real file through the
  file input, filters and saves.
- **Saved file:** checked with `h5ls` / `h5dump`: the datasets and the `lee2020_filter` attribute.
- **Output:** browser console in `demo_check.log`.

**`tests/web.rs`** (8 tests):

| test | what it checks |
|---|---|
| `defaults_are_the_librarys` | `new FilterOptions()` equals `insar-phase-filter`'s defaults |
| `cpu_equals_the_library` | every field bit-identical to calling `insar-phase-filter` directly: all window sets, every MMSE variant, both centre values, revision 0 / 5, with and without a coherence raster |
| `phase_only_output` | `outputs = "phase"` gives the same phase and empty other arrays |
| `sync_equals_async` | `lee2020FilterSync` equals the promise, bit for bit; refuses `"gpu"` |
| `results_are_consistent` | shapes and value ranges; images smaller than the window give an empty result |
| `invalid_arguments_throw` | 14 kinds of bad argument throw instead of running |
| `gpu_request_without_init_falls_back` | `"gpu"` without `initGpu()` runs on the CPU and reports it |
| `gpu_matches_cpu` | WebGPU against the CPU in 6 configurations, with the native GPU tests' tolerance (phase within 1e-3 rad except at ≤ 0.5 % near-tie centres); skipped without a WebGPU adapter |

**`deno_check.js`:**
- **Why Deno:** headless browsers usually expose **no** WebGPU adapter (headless Firefox does not),
  so there `gpu_matches_cpu` only logs that it was skipped. Deno implements WebGPU (on Metal /
  Vulkan / DX12) and loads the same `pkg/`.
- **What it checks:** the share of centres more than 1e-3 rad from the CPU must stay
  ≤ 0.5 %, in 6 configurations. It also checks that one options object can be reused.
- **Output:** the times; exit status 1 on failure.

**`browser_check.py`:**
- **Why Firefox:** Deno cannot share WebAssembly memory with its workers, so `pkg-threads/` is
  checked in a real browser.
- **How:** it starts `serve.py` and geckodriver (from `PATH` or wasm-pack's cache), then opens
  `tests/browser/threads.html` in headless Firefox through plain WebDriver HTTP. The page runs
  `pkg/` and `pkg-threads/` in a module worker (`threads_worker.js`), checks that every output
  is identical, and reports both times.
- **Output:** the browser console goes to `browser_check.log`; exit status 1 on failure.

## Measured (Apple M3 Pro, 2026-12-21)

**CPU** (9×9 adaptive, all outputs, best of 3, headless Firefox, `browser_check.py`):

| size | `pkg/` (1 thread) | `pkg-threads/` (11 threads) | speed-up |
|---|---|---|---|
| 512² | 159 ms | 31 ms | 5.1× |
| 1024² | 630 ms | 124 ms | 5.1× |
| 2048² | 2568 ms | 445 ms (435 ms with `lee2020FilterSync`) | 5.8× |

The threaded results are bit-identical to the single-threaded ones.

**WebGPU in Deno 2.9.5** (2048², `deno_check.js`; the CPU column is `pkg/` on 1 thread):

| configuration | CPU | WebGPU | centres > 1e-3 rad off |
|---|---|---|---|
| default (vieira 9, adaptive) | 2722 ms | 54.8 ms | 35 of 4.16 M |
| vieira 11 | 3071 ms | 60.4 ms | 20 of 4.15 M |
| fixed w = 3 | 2292 ms | 54.0 ms | 34 of 4.16 M |
| lee | 2448 ms | 51.3 ms | 22 of 4.15 M |
| coherence raster | 2760 ms | 61.9 ms | 20 of 4.16 M |
| phase only | 2685 ms | 38.3 ms | 35 of 4.16 M |

On wasm the GPU processes the image as one band. Deno's latency of about 13 ms per readback
costs more than overlapping bands would hide (`optimizations.md` §24). Natively the same filter
takes about 15 ms (phase only, synthetic fringes).

## License

AGPL-3.0-or-later. You may use, modify and distribute it, including as a network service, as
long as the complete source of your version is made available under the same license.

If the AGPL does not suit your use, you can request a **written permission to use it under the
MIT (Expat) license** from the copyright holder, Mateus Felipe da Silveira Vieira. Such a
permission applies only to whoever receives it; see `LICENSING.md` in the repository.
