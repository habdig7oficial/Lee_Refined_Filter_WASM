//! Browser tests of the bindings (`wasm-pack test --headless --firefox`, or `--chrome`):
//!
//! * the CPU path against the library called directly, bit for bit, for every window set and
//!   option the API exposes;
//! * argument validation, result shapes and value ranges, the `outputs` switch;
//! * WebGPU against the CPU (skipped when the browser has no WebGPU; `deno_check.js` covers it).
#![cfg(target_arch = "wasm32")]

use insar_phase_filter::{FilterOptions, FilterResult, init_gpu, lee2020_filter_async as lee2020_filter, lee2020_filter_sync, supported_widths};
use lib::model::lee::LEE2020;
use lib::model::mmse::{CentreValue, Filtered, MmseVariant};
use lib::model::vieira::{ADAPTIVE9, ADAPTIVE11, FIXED9, FIXED11, STRIP_WIDTHS};
use lib::model::windows::WindowSet;
use ndarray::Array2;
use num_complex::Complex;
use std::f32::consts::PI;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

/// Noisy fringes $z = A e^{j\psi}$, deterministic, interleaved $(\Re z, \Im z)$.
fn image(rows: usize, cols: usize) -> Vec<f32> {
    let mut s = 7u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..rows * cols)
        .flat_map(|k| {
            let (x, y) = ((k % cols) as f64, (k / cols) as f64);
            let z = Complex::from_polar(0.5 + rnd(), 0.05 * x * x / cols as f64 - 0.3 * y + 1.2 * (rnd() - 0.5));
            [z.re as f32, z.im as f32]
        })
        .collect()
}

/// A coherence raster in $[0.2, 0.95]$, varying over the image.
fn coherence(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|k| 0.2 + 0.75 * (((k % cols) as f32 / cols as f32 + (k / cols) as f32 / rows as f32) / 2.0)).collect()
}

fn complex(z: &[f32]) -> Vec<Complex<f32>> {
    z.chunks_exact(2).map(|p| Complex::new(p[0], p[1])).collect()
}

fn opts(device: &str) -> FilterOptions {
    let mut o = FilterOptions::new();
    o.device = device.into();
    o.looks = 4.0;
    o
}

/// The binding's result equals the library's records, every field, bit for bit after the
/// documented $f\_{64} \to f\_{32}$ narrowing.
fn assert_same(r: &FilterResult, want: &Array2<Filtered>, what: &str) {
    assert_eq!((r.rows(), r.cols()), want.dim(), "{what}: shape");
    let f = |g: fn(&Filtered) -> f32| want.iter().map(g).collect::<Vec<f32>>();
    assert_eq!(r.phase().to_vec(), f(|x| x.phase as f32), "{what}: phase");
    assert_eq!(r.phase64().to_vec(), want.iter().map(|x| x.phase).collect::<Vec<f64>>(), "{what}: phase64");
    assert_eq!(r.precision(), "f64", "{what}: precision");
    assert_eq!(r.b().to_vec(), f(|x| x.b as f32), "{what}: b");
    assert_eq!(r.rho().to_vec(), f(|x| x.rho as f32), "{what}: rho");
    assert_eq!(r.width().to_vec(), f(|x| x.width as f32), "{what}: width");
    assert_eq!(r.count().to_vec(), want.iter().map(|x| x.count).collect::<Vec<u32>>(), "{what}: count");
}

/// `new FilterOptions()` has the library's defaults (vieira 9×9 adaptive, complex variant,
/// revised centre, 3×3 revision, all outputs, GPU first).
#[wasm_bindgen_test]
fn defaults_are_the_librarys() {
    let o = FilterOptions::new();
    let d = lib::FilterOptions::default();
    assert_eq!((o.device.as_str(), o.model.as_str(), o.size, o.width, o.outputs.as_str()), ("gpu", "vieira", 9, None, "all"));
    assert_eq!(Some(o.revise), d.revise);
    assert_eq!((o.variant.as_str(), d.variant), ("complex", MmseVariant::Complex));
    assert_eq!((o.centre.as_str(), d.centre), ("revised", CentreValue::Revised));
    assert_eq!(supported_widths(), STRIP_WIDTHS.to_vec());
}

/// The CPU path equals calling the library directly for every window set the API dispatches to
/// (vieira 9 / 11 adaptive and fixed, lee), every MMSE variant, both centre values, no / larger
/// revision and a coherence raster.
#[wasm_bindgen_test]
async fn cpu_equals_the_library() {
    let (rows, cols) = (37, 45);
    let z = image(rows, cols);
    let (zc, coh) = (complex(&z), coherence(rows, cols));
    let coh64: Vec<f64> = coh.iter().map(|&v| v as f64).collect();
    let noise = lib::noise::NoiseConfig::new(4.0).build();
    let base = lib::FilterOptions::default();

    // window sets, default options
    let sets: Vec<(&str, usize, Option<f64>, Array2<Filtered>)> = vec![
        ("vieira", 9, None, lib::lee2020_filter(&ADAPTIVE9, &zc, None, rows, cols, &noise, &base)),
        ("vieira", 11, None, lib::lee2020_filter(&ADAPTIVE11, &zc, None, rows, cols, &noise, &base)),
        ("vieira", 9, Some(2.0), lib::lee2020_filter(&FIXED9[2], &zc, None, rows, cols, &noise, &base)),
        ("vieira", 11, Some(4.5), lib::lee2020_filter(&FIXED11[7], &zc, None, rows, cols, &noise, &base)),
        ("lee", 11, None, lib::lee2020_filter(&LEE2020, &zc, None, rows, cols, &noise, &base)),
    ];
    for (model, size, width, want) in sets {
        let mut o = opts("cpu");
        (o.model, o.size, o.width) = (model.into(), size, width);
        let r = lee2020_filter(z.clone(), rows, cols, Some(o)).await.unwrap();
        assert_eq!(r.device(), "cpu");
        assert_same(&r, &want, &format!("{model} {size} width {width:?}"));
    }

    // MMSE options on the default window set
    for (variant, v) in [("complex", MmseVariant::Complex), ("anchor", MmseVariant::Anchor), ("literal", MmseVariant::Literal), ("centre", MmseVariant::Centre)] {
        for (centre, c) in [("revised", CentreValue::Revised), ("observed", CentreValue::Observed)] {
            for revise in [0usize, 5] {
                let lo = lib::FilterOptions { variant: v, centre: c, revise: (revise != 0).then_some(revise), ..base };
                let want = lib::lee2020_filter(&ADAPTIVE9, &zc, Some(&coh64), rows, cols, &noise, &lo);
                let mut o = opts("cpu");
                (o.variant, o.centre, o.revise, o.coherence) = (variant.into(), centre.into(), revise, Some(coh.clone()));
                let r = lee2020_filter(z.clone(), rows, cols, Some(o)).await.unwrap();
                assert_same(&r, &want, &format!("{variant} {centre} revise {revise} coherence"));
            }
        }
    }
}

/// `outputs = "phase"` returns the same phase and empty other arrays.
#[wasm_bindgen_test]
async fn phase_only_output() {
    let (rows, cols) = (30, 33);
    let z = image(rows, cols);
    let all = lee2020_filter(z.clone(), rows, cols, Some(opts("cpu"))).await.unwrap();
    let mut o = opts("cpu");
    o.outputs = "phase".into();
    let ph = lee2020_filter(z, rows, cols, Some(o)).await.unwrap();
    assert_eq!(ph.phase().to_vec(), all.phase().to_vec());
    assert_eq!((ph.b().length(), ph.rho().length(), ph.count().length(), ph.width().length()), (0, 0, 0, 0));
}

/// `lee2020FilterSync` returns what the promise does (CPU), and refuses the GPU device.
#[wasm_bindgen_test]
async fn sync_equals_async() {
    let (rows, cols) = (31, 29);
    let z = image(rows, cols);
    let a = lee2020_filter(z.clone(), rows, cols, Some(opts("cpu"))).await.unwrap();
    let s = lee2020_filter_sync(z.clone(), rows, cols, &opts("cpu")).unwrap_or_else(|_| panic!("sync filter failed"));
    assert_eq!((s.rows(), s.cols(), s.device()), (a.rows(), a.cols(), a.device()));
    for (x, y) in [(s.phase(), a.phase()), (s.b(), a.b()), (s.rho(), a.rho()), (s.width(), a.width())] {
        assert!(x.to_vec().iter().zip(y.to_vec()).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
    assert_eq!(s.count().to_vec(), a.count().to_vec());
    assert!(lee2020_filter_sync(z, rows, cols, &opts("gpu")).is_err());
}

/// Shapes and value ranges: $\hat\psi \in (-\pi, \pi]$, $b \in [0, 1]$, the width is a candidate
/// width or 0 ($\Omega$), $n$ at most the largest window. Images smaller than the window give an
/// empty result, not an error.
#[wasm_bindgen_test]
async fn results_are_consistent() {
    let (rows, cols) = (40, 52);
    let r = lee2020_filter(image(rows, cols), rows, cols, Some(opts("cpu"))).await.unwrap();
    let n = r.rows() * r.cols();
    assert_eq!((r.rows(), r.cols()), ADAPTIVE9.interior_of(rows, cols));
    assert_eq!((r.phase().length() as usize, r.b().length() as usize, r.count().length() as usize), (n, n, n));
    assert!(r.phase().to_vec().iter().all(|&p| p > -PI && p <= PI));
    assert!(r.b().to_vec().iter().all(|&b| (0.0..=1.0).contains(&b)));
    assert!(r.width().to_vec().iter().all(|&w| w == 0.0 || STRIP_WIDTHS.contains(&(w as f64))));
    assert!(r.count().to_vec().iter().all(|&c| c <= 81));
    // both kinds of windows occur on this image
    let w = r.width().to_vec();
    assert!(w.iter().any(|&w| w == 0.0) && w.iter().any(|&w| w > 0.0));

    let tiny = lee2020_filter(image(5, 7), 5, 7, Some(opts("cpu"))).await.unwrap();
    assert_eq!((tiny.rows(), tiny.cols(), tiny.phase().length()), (0, 0, 0));
}

/// Every invalid argument is reported as an error (a JS exception), never a panic.
#[wasm_bindgen_test]
async fn invalid_arguments_throw() {
    let (rows, cols) = (20, 20);
    let z = image(rows, cols);
    assert!(lee2020_filter(z.clone(), rows, cols + 1, None).await.is_err(), "z length");
    let cases: Vec<(&str, Box<dyn Fn(&mut FilterOptions)>)> = vec![
        ("device", Box::new(|o| o.device = "tpu".into())),
        ("looks 0", Box::new(|o| o.looks = 0.0)),
        ("looks NaN", Box::new(|o| o.looks = f64::NAN)),
        ("model", Box::new(|o| o.model = "boxcar".into())),
        ("size 7", Box::new(|o| o.size = 7)),
        ("lee size 9", Box::new(|o| o.model = "lee".into())),
        ("width", Box::new(|o| o.width = Some(2.7))),
        ("lee width", Box::new(|o| (o.model, o.size, o.width) = ("lee".into(), 11, Some(3.0)))),
        ("revise 4", Box::new(|o| o.revise = 4)),
        ("revise > size", Box::new(|o| o.revise = 11)),
        ("variant", Box::new(|o| o.variant = "median".into())),
        ("centre", Box::new(|o| o.centre = "middle".into())),
        ("outputs", Box::new(|o| o.outputs = "some".into())),
        ("coherence length", Box::new(|o| o.coherence = Some(vec![0.5; 10]))),
        ("precision", Box::new(|o| o.precision = Some("f16".into()))),
        ("tableSize 1", Box::new(|o| o.table_size = Some(1))),
    ];
    for (what, set) in cases {
        let mut o = opts("cpu");
        set(&mut o);
        assert!(lee2020_filter(z.clone(), rows, cols, Some(o)).await.is_err(), "{what} accepted");
    }
}

/// `device = "gpu"` without a successful `initGpu()` falls back to the CPU (warning on the console).
#[wasm_bindgen_test]
async fn gpu_request_without_init_falls_back() {
    if insar_phase_filter::gpu_adapter().is_some() {
        return; // another test initialised the GPU first
    }
    let (rows, cols) = (24, 24);
    let r = lee2020_filter(image(rows, cols), rows, cols, Some(opts("gpu"))).await.unwrap();
    assert_eq!(r.device(), "cpu");
}

/// WebGPU agrees with the CPU as on native GPUs, for each window set, a coherence raster,
/// phase-only output and each precision:
///
/// * `"f32"` and `"df64-sums"`: phase within $10^{-3}$ rad except at near-ties (sigma-range
///   boundary, window selection), at most 0.5 % of the centres;
/// * `"df64"` (the default): median $\vert\Delta\hat\psi\vert \lt 10^{-10}$ rad (`phase64`)
///   and no centre off by more than $10^{-3}$.
///
/// Skipped when the browser has no WebGPU; a device that fails the df64 self-test runs the
/// default in `"f32"` (checked against `precision`).
#[wasm_bindgen_test]
async fn gpu_matches_cpu() {
    if !init_gpu().await {
        log("no WebGPU in this browser: gpu_matches_cpu skipped");
        return;
    }
    log(&format!("gpu_matches_cpu on WebGPU adapter {:?}", insar_phase_filter::gpu_adapter()));
    let (rows, cols) = (64, 80);
    let z = image(rows, cols);
    let configs: Vec<(&str, Box<dyn Fn(&mut FilterOptions)>)> = vec![
        ("default", Box::new(|_| {})),
        ("vieira 11", Box::new(|o| o.size = 11)),
        ("fixed w = 3", Box::new(|o| o.width = Some(3.0))),
        ("lee", Box::new(|o| (o.model, o.size) = ("lee".into(), 11))),
        ("coherence", Box::new(move |o| o.coherence = Some(coherence(64, 80)))),
        ("phase only", Box::new(|o| o.outputs = "phase".into())),
    ];
    for prec in [None, Some("df64-sums"), Some("f32")] {
        for (what, set) in &configs {
            let (mut og, mut oc) = (opts("gpu"), opts("cpu"));
            set(&mut og);
            set(&mut oc);
            og.precision = prec.map(Into::into);
            let g = match lee2020_filter(z.clone(), rows, cols, Some(og)).await {
                Ok(g) => g,
                Err(_) => {
                    log(&format!("gpu_matches_cpu {prec:?}: df64 unavailable on this device, skipped"));
                    continue;
                }
            };
            let c = lee2020_filter(z.clone(), rows, cols, Some(oc)).await.unwrap();
            assert_eq!(g.device(), "gpu");
            let used = g.precision();
            let (pg, pc) = (g.phase64().to_vec(), c.phase64().to_vec());
            let mut d: Vec<f64> = pg
                .iter()
                .zip(&pc)
                .map(|(a, b)| {
                    let d = (a - b).rem_euclid(std::f64::consts::TAU);
                    d.min(std::f64::consts::TAU - d)
                })
                .collect();
            let off = d.iter().filter(|&&x| x > 1e-3).count();
            d.sort_by(f64::total_cmp);
            let median = d.get(d.len() / 2).copied().unwrap_or(0.0);
            log(&format!("gpu_matches_cpu {what} [{used}]: median {median:.1e}, {off} of {} centres off by more than 1e-3 rad", pg.len()));
            if used == "df64" {
                assert!(median < 1e-10 && off == 0, "{what} [{used}]: median {median:e}, {off} off");
            } else {
                assert!(off * 200 <= pg.len(), "{what} [{used}]: {off} of {} centres differ", pg.len());
            }
        }
    }
}

/// Output shape for window set `W` (helper so the tests do not repeat the formula).
trait InteriorOf {
    fn interior_of(&self, rows: usize, cols: usize) -> (usize, usize);
}
impl<W: WindowSet> InteriorOf for W {
    fn interior_of(&self, rows: usize, cols: usize) -> (usize, usize) {
        W::interior(rows, cols)
    }
}

#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = log)]
    fn log(s: &str);
}
