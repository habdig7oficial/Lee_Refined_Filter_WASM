//! WebAssembly bindings of the refined Lee filter (Lee et al., 2020), detached from the native
//! crates: the same [`lib`] code compiled for `wasm32-unknown-unknown`, with
//!
//! * **CPU**: the $f\_{64}$ CPU filter, single-threaded by default; with the `threads` feature,
//!   rayon runs on Web Workers ([`init_thread_pool`], needs a cross-origin-isolated page, and
//!   must be called from a worker: the caller blocks while rayon works, which a browser's main
//!   thread may not do; [`lee2020_filter_sync`] is the promise-free entry point for that);
//! * **GPU**: the native WGSL kernels through wgpu's WebGPU backend (the same shaders as on
//!   Metal / Vulkan / DX12), driven by the async entry points
//!   [`lib::gpu::lee2020_filter_gpu_async_with_precision`], because a browser never lets a page
//!   block on the GPU. By default the kernels carry every value as an unevaluated pair of
//!   $f\_{32}$, $x = x\_h + x\_l$ ("df64", about 48 significant bits;
//!   [`FilterOptions::precision`]), so the phase agrees with the CPU to about $10^{-14}$ rad;
//!   `"f32"` is the faster plain single-precision path.
//!
//! The filter returns, per interior centre ($(R - 2e) \times (C - 2e)$, $e = \lfloor N/2 \rfloor$),
//! the filtered phase $\hat\psi\_x$, the MMSE weight $b$, the coherence $\vert\rho\vert$ used, the
//! number $n$ of pixels in the sigma range and the MMSE strip width $w$ ($0$ for $\Omega$).
//!
//! ```js
//! import init, { initGpu, lee2020Filter, FilterOptions } from "./pkg/insar_phase_filter.js";
//! await init();
//! const gpu = await initGpu();               // false without WebGPU: use device "cpu"
//! const o = new FilterOptions(); o.looks = 4; o.device = gpu ? "gpu" : "cpu";
//! const r = await lee2020Filter(z, rows, cols, o); // z: Float32Array (re, im) pairs
//! const phase = r.phase;                    // each getter copies: read it once
//! const phase64 = r.phase64;                // Float64Array, the df64 / CPU phase in full
//! r.rows; r.cols; r.device; r.precision;
//! ```

use std::{cell::RefCell, rc::Rc, sync::atomic::AtomicBool};

use js_sys::{Float32Array, Float64Array, Uint32Array};
use lib::{
    FilterOptions as LibOptions,
    gpu::{Df64Check, FilteredPlanes, Gpu, GpuPrecision, Outputs},
    model::{
        lee::LEE2020,
        mmse::{CentreValue, Filtered, MmseVariant},
        vieira::{ADAPTIVE9, ADAPTIVE11, FIXED9, FIXED11, STRIP_WIDTHS},
        windows::WindowSet,
    },
    noise::NoiseConfig,
};
use ndarray::Array2;
use num_complex::Complex;
use wasm_bindgen::prelude::*;

#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

thread_local! {
    /// The WebGPU context, created once by [`init_gpu`] (WebGPU objects live on one thread).
    static GPU: RefCell<Option<Rc<Gpu>>> = const { RefCell::new(None) };
    /// Noise tables by number of looks $L$ (bits of the `f64`) and table size $n$. Building one
    /// integrates the noise model on its grid (several tens of ms in single-threaded wasm, more
    /// than the whole filter of a small image on the GPU), so it is done once per $(L, n)$.
    static NOISE: RefCell<Vec<((u64, usize), Rc<lib::noise::NoiseStats>)>> = const { RefCell::new(Vec::new()) };
}

/// The noise statistics for `looks` on a table of `n` intervals, built on first use and cached
/// ([`NOISE`]).
fn noise_for(looks: f64, n: usize) -> Rc<lib::noise::NoiseStats> {
    let key = (looks.to_bits(), n);
    NOISE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((_, s)) = c.iter().find(|(k, _)| *k == key) {
            return s.clone();
        }
        let s = Rc::new(NoiseConfig::new(looks).table_size(n).build());
        c.push((key, s.clone()));
        s
    })
}

/// Installs a panic hook that prints Rust panics to the browser console.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Requests a WebGPU adapter and compiles the shaders. Resolves to `true` when the GPU is
/// usable, `false` when the browser has no WebGPU (then use `device = "cpu"`).
#[wasm_bindgen(js_name = initGpu)]
pub async fn init_gpu() -> bool {
    if GPU.with(|g| g.borrow().is_some()) {
        return true;
    }
    match Gpu::new_async().await {
        Ok(g) => {
            GPU.with(|c| *c.borrow_mut() = Some(Rc::new(g)));
            true
        }
        Err(e) => {
            web_log(&format!("insar_phase_filter: WebGPU unavailable ({e}); use device \"cpu\""));
            false
        }
    }
}

/// Name of the WebGPU adapter, or `undefined` before a successful [`init_gpu`].
#[wasm_bindgen(js_name = gpuAdapter)]
pub fn gpu_adapter() -> Option<String> {
    GPU.with(|g| g.borrow().as_ref().map(|g| g.adapter().to_owned()))
}

/// Result of the df64 self-test on the WebGPU device (run once, cached): `"ok (fma)"` or
/// `"ok (dekker)"` (how TwoProd $a b = p + e$ is formed), `"failed: ..."` (then the default
/// precision runs in $f\_{32}$), or `undefined` before a successful [`init_gpu`].
#[wasm_bindgen(js_name = df64Check)]
pub async fn df64_check() -> Option<String> {
    let g = GPU.with(|g| g.borrow().clone())?;
    Some(match g.df64_check_async().await {
        Df64Check::Ok { fma: true } => "ok (fma)".into(),
        Df64Check::Ok { fma: false } => "ok (dekker)".into(),
        Df64Check::Failed(e) => format!("failed: {e}"),
    })
}

/// Whether this build runs the CPU filter on several threads (feature `threads`).
#[wasm_bindgen(js_name = hasThreads)]
pub fn has_threads() -> bool {
    cfg!(feature = "threads")
}

/// Supported MMSE strip widths of vieira's windows (`FilterOptions.width`).
#[wasm_bindgen(js_name = supportedWidths)]
pub fn supported_widths() -> Vec<f64> {
    STRIP_WIDTHS.to_vec()
}

/// Settings of [`lee2020_filter`]; the defaults are the library's (vieira 9×9, adaptive MMSE
/// strip width, MMSE variant `"complex"`, revised centre, 3×3 revision, Lee noise model,
/// $\xi = 0.9$).
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct FilterOptions {
    /// `"gpu"` (WebGPU, see [`Self::precision`]) or `"cpu"` ($f\_{64}$). Default `"gpu"`, falling
    /// back to the CPU with a console warning when WebGPU is unavailable.
    #[wasm_bindgen(getter_with_clone)]
    pub device: String,
    /// Number of looks $L$ of the interferogram (noise model). Default 1.
    pub looks: f64,
    /// Window side $N$: 9 or 11 for `"vieira"`, 11 for `"lee"`. Default 9.
    pub size: usize,
    /// `"vieira"` (default) or `"lee"` (the paper's windows, literal eq. 9).
    #[wasm_bindgen(getter_with_clone)]
    pub model: String,
    /// MMSE strip width $w$ of vieira's windows; `undefined` (default) picks it per pixel
    /// (adaptive), a value from [`supported_widths`] fixes it.
    pub width: Option<f64>,
    /// Side $K$ of the centre revision (3, 5, 7, 9, 11), 0 for none. Default 3.
    pub revise: usize,
    /// `"complex"` (default), `"anchor"`, `"literal"` or `"centre"`.
    #[wasm_bindgen(getter_with_clone)]
    pub variant: String,
    /// `"revised"` (default) or `"observed"`: the centre value eq. 6 filters.
    #[wasm_bindgen(getter_with_clone)]
    pub centre: String,
    /// Optional coherence raster $\vert\rho\vert$ ($R \times C$, row-major); without it the local
    /// estimate of the selected window is used.
    #[wasm_bindgen(getter_with_clone)]
    pub coherence: Option<Vec<f32>>,
    /// `"all"` (default): every field of [`FilterResult`]; `"phase"`: only the filtered phase (the
    /// other arrays are empty). On the GPU this reads back 4 (8 in df64) instead of 16 (20) bytes
    /// per centre.
    #[wasm_bindgen(getter_with_clone)]
    pub outputs: String,
    /// GPU arithmetic: `"df64"` (everything as $f\_{32}$ pairs), `"df64-sums"` (the sums, the
    /// comparisons and the result in df64, the per-point angles in $f\_{32}$) or `"f32"`.
    /// `undefined` (default) means `"df64"`, falling back to `"f32"` with a console warning when
    /// the device fails the df64 self-test; an explicit df64 value rejects instead. Ignored on
    /// the CPU.
    #[wasm_bindgen(getter_with_clone)]
    pub precision: Option<String>,
    /// Intervals $n$ of the noise lookup table; `undefined` (default): 1024, or 256 when the GPU
    /// runs in `"f32"` (whose rounding, about $6 \times 10^{-8}$, hides the finer table).
    #[wasm_bindgen(js_name = tableSize)]
    pub table_size: Option<usize>,
}

#[wasm_bindgen]
impl FilterOptions {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            device: "gpu".into(),
            looks: 1.0,
            size: 9,
            model: "vieira".into(),
            width: None,
            revise: 3,
            variant: "complex".into(),
            centre: "revised".into(),
            coherence: None,
            outputs: "all".into(),
            precision: None,
            table_size: None,
        }
    }
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of [`lee2020_filter`]: row-major arrays of the $(R - 2e) \times (C - 2e)$ centres.
///
/// Each array getter (`phase`, `b`, `rho`, `count`, `width`) returns a **new copy** out of the
/// wasm memory, so read it once into a variable: `r.phase[i]` inside a loop copies the whole
/// plane per element.
#[wasm_bindgen]
pub struct FilterResult {
    rows: usize,
    cols: usize,
    device: String,
    precision: String,
    phase: Vec<f64>,
    b: Vec<f32>,
    rho: Vec<f32>,
    count: Vec<u32>,
    width: Vec<f32>,
}

impl FilterResult {
    fn new(p: FilteredPlanes, device: &str, precision: &str, phase: Vec<f64>) -> Self {
        Self { rows: p.rows, cols: p.cols, device: device.into(), precision: precision.into(), phase, b: p.b, rho: p.rho, count: p.count, width: p.width }
    }
}

#[wasm_bindgen]
impl FilterResult {
    /// Output rows $R - 2e$.
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Output columns $C - 2e$.
    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Device that produced the result (`"gpu"` or `"cpu"`).
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> String {
        self.device.clone()
    }
    /// Arithmetic that produced the result: `"f64"` on the CPU; `"df64"`, `"df64-sums"` or
    /// `"f32"` on the GPU (after a fallback, the one actually used).
    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> String {
        self.precision.clone()
    }
    /// Filtered phase $\hat\psi\_x \in (-\pi, \pi]$, rounded to $f\_{32}$.
    #[wasm_bindgen(getter)]
    pub fn phase(&self) -> Float32Array {
        let v: Vec<f32> = self.phase.iter().map(|&x| x as f32).collect();
        Float32Array::from(&v[..])
    }
    /// Filtered phase $\hat\psi\_x$ in full: $f\_{64}$ from the CPU, $x\_h + x\_l$ from the df64
    /// GPU modes (the $f\_{32}$ GPU phase, widened, in `"f32"`).
    #[wasm_bindgen(getter)]
    pub fn phase64(&self) -> Float64Array {
        Float64Array::from(&self.phase[..])
    }
    /// MMSE weight $b \in [0, 1]$.
    #[wasm_bindgen(getter)]
    pub fn b(&self) -> Float32Array {
        Float32Array::from(&self.b[..])
    }
    /// Coherence $\vert\rho\vert$ used for the noise statistics.
    #[wasm_bindgen(getter)]
    pub fn rho(&self) -> Float32Array {
        Float32Array::from(&self.rho[..])
    }
    /// Pixels inside the sigma range.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> Uint32Array {
        Uint32Array::from(&self.count[..])
    }
    /// MMSE strip width $w$ (0 where $\Omega$ was selected).
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> Float32Array {
        Float32Array::from(&self.width[..])
    }
}

fn web_log(msg: &str) {
    web_sys_console(msg);
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = warn)]
    fn web_sys_console(s: &str);
}

/// The refined Lee filter of the interferogram `z` ($R \times C$, row-major, interleaved
/// $(\Re z, \Im z)$ `Float32Array` of length $2RC$). Resolves to a [`FilterResult`]; rejects on
/// invalid arguments (shape, size, width, variant, ...).
///
/// `options` is required (`new FilterOptions()` for the defaults) and **borrowed**: it is copied
/// on the call, so one object can be reused for many calls. (Taking it by value, as the first
/// version did, moved the JS object into Rust: a second call with the same object silently ran
/// with the defaults. wasm-bindgen cannot borrow an optional object, hence required.)
#[wasm_bindgen(js_name = lee2020Filter, unchecked_return_type = "Promise<FilterResult>")]
pub fn lee2020_filter(z: Vec<f32>, rows: usize, cols: usize, options: &FilterOptions) -> js_sys::Promise {
    let o = Some(options.clone());
    wasm_bindgen_futures::future_to_promise(async move { lee2020_filter_async(z, rows, cols, o).await.map(JsValue::from).map_err(JsValue::from) })
}

/// [`lee2020_filter`] without a promise, for the CPU device only (the GPU path must await
/// WebGPU). The CPU path never suspends, so its future is polled once.
#[wasm_bindgen(js_name = lee2020FilterSync)]
pub fn lee2020_filter_sync(z: Vec<f32>, rows: usize, cols: usize, options: &FilterOptions) -> Result<FilterResult, JsError> {
    if options.device != "cpu" {
        return Err(JsError::new("lee2020FilterSync runs on the CPU only: set device = \"cpu\""));
    }
    let mut fut = std::pin::pin!(lee2020_filter_async(z, rows, cols, Some(options.clone())));
    match fut.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
        std::task::Poll::Ready(r) => r,
        std::task::Poll::Pending => Err(JsError::new("the CPU filter suspended (internal error)")),
    }
}

/// [`lee2020_filter`] as a Rust future (used by the tests and by Rust callers).
pub async fn lee2020_filter_async(z: Vec<f32>, rows: usize, cols: usize, options: Option<FilterOptions>) -> Result<FilterResult, JsError> {
    let o = options.unwrap_or_default();
    if z.len() != 2 * rows * cols {
        return Err(JsError::new(&format!("z must hold 2 * rows * cols = {} floats, got {}", 2 * rows * cols, z.len())));
    }
    if let Some(c) = &o.coherence
        && c.len() != rows * cols
    {
        return Err(JsError::new("coherence must hold rows * cols values"));
    }
    if !(o.looks > 0.0 && o.looks.is_finite()) {
        return Err(JsError::new("looks must be > 0"));
    }
    let opts = LibOptions {
        revise: (o.revise != 0).then_some(o.revise),
        variant: match o.variant.as_str() {
            "complex" => MmseVariant::Complex,
            "anchor" => MmseVariant::Anchor,
            "literal" => MmseVariant::Literal,
            "centre" => MmseVariant::Centre,
            v => return Err(JsError::new(&format!("variant must be complex / anchor / literal / centre, got {v:?}"))),
        },
        centre: match o.centre.as_str() {
            "revised" => CentreValue::Revised,
            "observed" => CentreValue::Observed,
            v => return Err(JsError::new(&format!("centre must be revised / observed, got {v:?}"))),
        },
        ..Default::default()
    };
    if let Some(k) = opts.revise
        && (![3, 5, 7, 9, 11].contains(&k) || k > o.size)
    {
        return Err(JsError::new(&format!("revise must be 0 or one of 3, 5, 7, 9, 11 (at most size), got {k}")));
    }
    let width = match o.width {
        None => None,
        Some(w) => match STRIP_WIDTHS.iter().position(|&v| v == w) {
            Some(i) => Some(i),
            None => return Err(JsError::new(&format!("width must be one of {STRIP_WIDTHS:?}, got {w}"))),
        },
    };
    let outputs = match o.outputs.as_str() {
        "all" => Outputs::All,
        "phase" => Outputs::PhaseOnly,
        v => return Err(JsError::new(&format!("outputs must be all / phase, got {v:?}"))),
    };
    let device = match o.device.as_str() {
        "gpu" | "cpu" => o.device.clone(),
        d => return Err(JsError::new(&format!("device must be gpu / cpu, got {d:?}"))),
    };
    let z: Vec<Complex<f32>> = z.chunks_exact(2).map(|p| Complex::new(p[0], p[1])).collect();
    let precision = match o.precision.as_deref() {
        None => None,
        Some(s) => Some(GpuPrecision::parse(s).ok_or_else(|| JsError::new(&format!("precision must be df64 / df64-sums / f32, got {s:?}")))?),
    };
    if let Some(n) = o.table_size
        && n < 2
    {
        return Err(JsError::new("tableSize must be at least 2"));
    }
    let coh: Option<Vec<f64>> = o.coherence.as_ref().map(|c| c.iter().map(|&v| v as f64).collect());
    let job = Job { z: &z, coh: coh.as_deref(), rows, cols, looks: o.looks, table_size: o.table_size, precision, opts: &opts, device, outputs };
    match (o.model.as_str(), o.size, width) {
        ("vieira", 9, None) => job.run(&ADAPTIVE9).await,
        ("vieira", 11, None) => job.run(&ADAPTIVE11).await,
        ("vieira", 9, Some(i)) => job.run(&FIXED9[i]).await,
        ("vieira", 11, Some(i)) => job.run(&FIXED11[i]).await,
        ("lee", 11, None) => job.run(&LEE2020).await,
        ("lee", _, Some(_)) => Err(JsError::new("width applies to vieira's windows only")),
        (m, s, _) => Err(JsError::new(&format!("unsupported model / size: {m:?} {s} (vieira 9 or 11, lee 11)"))),
    }
}

/// One call's inputs, so the window-set dispatch stays one generic function.
struct Job<'a> {
    z: &'a [Complex<f32>],
    coh: Option<&'a [f64]>,
    rows: usize,
    cols: usize,
    looks: f64,
    table_size: Option<usize>,
    precision: Option<GpuPrecision>,
    opts: &'a LibOptions,
    device: String,
    outputs: Outputs,
}

impl Job<'_> {
    async fn run<W: WindowSet>(self, w: &W) -> Result<FilterResult, JsError> {
        let (r, c) = W::interior(self.rows, self.cols);
        let gpu = if self.device == "gpu" {
            let g = GPU.with(|g| g.borrow().clone());
            if g.is_none() {
                web_log("insar_phase_filter: device \"gpu\" requested but initGpu() did not succeed; running on the CPU");
            }
            g
        } else {
            None
        };
        let cfg = NoiseConfig::new(self.looks);
        let cfg = match self.table_size {
            Some(n) => cfg.table_size(n),
            None => cfg,
        };
        match gpu {
            Some(g) => {
                let prec = match self.precision {
                    Some(p) => {
                        if p.is_df64()
                            && let Df64Check::Failed(e) = g.df64_check_async().await
                        {
                            return Err(JsError::new(&format!("precision {:?} unavailable: the df64 self-test failed on this device ({e})", p.name())));
                        }
                        p
                    }
                    None => {
                        let (p, _) = g.effective_precision_async().await;
                        if p != g.precision() {
                            web_log("insar_phase_filter: df64 failed its self-test on this GPU; running in f32");
                        }
                        p
                    }
                };
                let noise = noise_for(self.looks, cfg.resolved_table_size(prec == GpuPrecision::F32));
                let p = lib::gpu::lee2020_filter_gpu_async_with_precision(w, self.z, self.coh, self.rows, self.cols, &noise, self.opts, &g, self.outputs, Some(prec)).await;
                let phase = p.phase_f64();
                let name = p.precision.name();
                Ok(FilterResult::new(p, "gpu", name, phase))
            }
            None => {
                let noise = noise_for(self.looks, cfg.resolved_table_size(false));
                let out: Array2<Filtered> = lib::lee2020_filter_cancellable(
                    w, self.z, self.coh, self.rows, self.cols, &noise, self.opts, cfg!(feature = "threads"), &AtomicBool::new(false),
                )
                .map_err(|_| JsError::new("cancelled"))?;
                let all = self.outputs == Outputs::All;
                let col = |f: fn(&Filtered) -> f32| if all { out.iter().map(f).collect::<Vec<f32>>() } else { Vec::new() };
                let p = FilteredPlanes {
                    rows: r,
                    cols: c,
                    phase: Vec::new(),
                    phase_lo: Vec::new(),
                    precision: GpuPrecision::F32,
                    b: col(|f| f.b as f32),
                    rho: col(|f| f.rho as f32),
                    count: if all { out.iter().map(|f| f.count).collect() } else { Vec::new() },
                    width: col(|f| f.width as f32),
                };
                Ok(FilterResult::new(p, "cpu", "f64", out.iter().map(|f| f.phase).collect()))
            }
        }
    }
}
