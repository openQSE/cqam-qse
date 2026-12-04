//! The wgpu engine against the CPU engine: lowered kernels at the engine
//! level, and whole backend scenarios (kernels, gates, measurement, noise,
//! structure) with the same seed, in f32 and in df64. Skipped without a GPU
//! adapter.

#![cfg(feature = "gpu")]

use std::sync::{Arc, OnceLock};

use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId, ObserveMode};
use cqam_core::kernel_spec::{ControlledUSpec, KernelSpec};
use cqam_core::quantum_backend::{
    KernelParams, ObserveResult, Precision, QRegHandle, QuantumBackend,
};
use cqam_engine::engine::StateEngine;
use cqam_engine::lower::lower;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::engine::{CpuEngine, WgpuEngine};
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};

fn engine(precision: Precision) -> Option<WgpuEngine> {
    match WgpuEngine::with_precision(precision) {
        Ok(engine) => Some(engine),
        Err(e) => {
            eprintln!("skipped: {}", e);
            None
        }
    }
}

fn gpu() -> Option<WgpuEngine> {
    static GPU: OnceLock<Option<WgpuEngine>> = OnceLock::new();
    GPU.get_or_init(|| engine(Precision::F32)).clone()
}

fn df64() -> Option<WgpuEngine> {
    static GPU: OnceLock<Option<WgpuEngine>> = OnceLock::new();
    GPU.get_or_init(|| engine(Precision::Df64)).clone()
}

/// The f32 tolerance; df64's is 1e-7 of it.
const TOL: f64 = 1e-4;

fn close(a: &[f64], b: &[f64], what: &str) {
    close_within(a, b, TOL, what);
}

fn close_within(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{}: lengths", what);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < tol, "{}: entry {}: gpu {} cpu {}", what, i, x, y);
    }
}

fn flat(z: &[C64]) -> Vec<f64> {
    z.iter().flat_map(|z| [z.0, z.1]).collect()
}

/// Deterministic pseudo-random normalised amplitudes.
fn state(dim: usize, seed: u64) -> Vec<C64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let v: Vec<C64> = (0..dim).map(|_| C64(next(), next())).collect();
    let norm = v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    v.into_iter().map(|z| z.scale(1.0 / norm)).collect()
}

fn unit_diagonal(dim: usize, seed: u64) -> Vec<C64> {
    state(dim, seed).into_iter().map(|z| z.scale(1.0 / z.norm())).collect()
}

/// Kernels on 4 qubits, plain and controlled at several powers.
fn specs() -> Vec<KernelSpec> {
    let plain = || {
        vec![
            KernelSpec::Entangle,
            KernelSpec::Fourier,
            KernelSpec::FourierInv,
            KernelSpec::Diffuse,
            KernelSpec::GroverIter { targets: vec![2, 9, 2, 14] },
            KernelSpec::Rotate { theta: 0.37 },
            KernelSpec::PhaseShift { amplitude: C64(0.3, -0.4) },
            KernelSpec::DiagonalUnitary { diagonal: unit_diagonal(16, 1) },
            KernelSpec::Permutation {
                table: vec![3, 0, 7, 1, 2, 15, 4, 5, 6, 8, 9, 10, 11, 14, 12, 13],
            },
        ]
    };
    let subs = || {
        vec![
            KernelSpec::Fourier,
            KernelSpec::Diffuse,
            KernelSpec::GroverIter { targets: vec![6] },
            KernelSpec::Rotate { theta: 0.9 },
            KernelSpec::DiagonalUnitary { diagonal: unit_diagonal(8, 2) },
            KernelSpec::Permutation { table: vec![2, 5, 0, 7, 1, 3, 6, 4] },
        ]
    };
    let mut specs = plain();
    for power in 0..4 {
        for sub in subs() {
            specs.push(KernelSpec::ControlledU(ControlledUSpec {
                control: power as u8 % 4,
                target_qubits: 3,
                power,
                sub: Box::new(sub),
            }));
        }
    }
    specs
}

#[test]
fn lowered_kernels_match_the_cpu_engine() {
    let Some(gpu) = gpu() else { return };
    let n = 4u8;
    for (i, spec) in specs().iter().enumerate() {
        let prims = lower(spec, n).unwrap();
        let what = format!("{:?}", spec);

        let psi = state(16, i as u64);
        let mut c = CpuEngine.prepare_amplitudes(psi.clone()).unwrap();
        let mut g = gpu.prepare_amplitudes(psi).unwrap();
        CpuEngine.apply(&mut c, &prims).unwrap();
        gpu.apply(&mut g, &prims).unwrap();
        close(
            &flat(&gpu.amplitudes(&g, 0..16).unwrap()),
            &flat(&CpuEngine.amplitudes(&c, 0..16).unwrap()),
            &what,
        );

        let (a, b) = (state(16, 100 + i as u64), state(16, 200 + i as u64));
        let mixture = [(0.7, a.as_slice()), (0.3, b.as_slice())];
        let mut c = CpuEngine.prepare_mixture(&mixture).unwrap();
        let mut g = gpu.prepare_mixture(&mixture).unwrap();
        CpuEngine.apply(&mut c, &prims).unwrap();
        gpu.apply(&mut g, &prims).unwrap();
        for row in [0, 5, 15] {
            close(
                &flat(&gpu.row(&g, row, 0..16).unwrap()),
                &flat(&CpuEngine.row(&c, row, 0..16).unwrap()),
                &format!("mixed {} row {}", what, row),
            );
        }
        assert!((gpu.purity(&g) - CpuEngine.purity(&c)).abs() < TOL, "{}: purity", what);
    }
}

const H: [C64; 4] = {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [C64(s, 0.0), C64(s, 0.0), C64(s, 0.0), C64(-s, 0.0)]
};

fn cx() -> [C64; 16] {
    let mut g = [C64::ZERO; 16];
    for (r, c) in [(0, 0), (1, 1), (2, 3), (3, 2)] {
        g[r * 4 + c] = C64::ONE;
    }
    g
}

fn int(param0: i64) -> KernelParams {
    KernelParams::Int { param0, param1: 0, cmem_data: vec![] }
}

/// Everything a run reads, in order: probabilities, outcomes, purities.
fn scenario<B: QuantumBackend>(b: &mut B, mixed: bool) -> Vec<f64> {
    let mut trace = vec![];
    let read = |b: &mut B, h: QRegHandle, trace: &mut Vec<f64>| {
        trace.extend(b.diagonal_probabilities(h).unwrap());
        trace.push(b.purity(h).unwrap());
    };
    b.set_rng_seed(42);
    let (mut h, _) = b.prep(DistId::Uniform, 5, mixed).unwrap();
    let kernels: [(KernelId, KernelParams); 6] = [
        (KernelId::Entangle, int(0)),
        (KernelId::Fourier, int(0)),
        (KernelId::Rotate, KernelParams::Float { param0: 0.7, param1: 0.0 }),
        (KernelId::PhaseShift, KernelParams::Complex { param0: C64(0.2, 0.5), param1: C64::ZERO }),
        (KernelId::GroverIter, int(11)),
        (KernelId::Diffuse, int(0)),
    ];
    for (kernel, params) in kernels {
        h = b.apply_kernel(h, kernel, &params).unwrap().0;
        read(b, h, &mut trace);
    }
    h = b.apply_single_gate(h, 0, &H).unwrap().0;
    h = b.apply_two_qubit_gate(h, 0, 3, &cx()).unwrap().0;
    read(b, h, &mut trace);
    for q in [2, 0, 4] {
        let (next, meas) = b.measure_qubit(h, q).unwrap();
        trace.push(meas.outcome as f64);
        h = next;
        read(b, h, &mut trace);
    }
    h = b.reset_qubit(h, 1).unwrap().0;
    read(b, h, &mut trace);
    let (bell, _) = b.prep(DistId::Bell, 2, false).unwrap();
    h = b.tensor_product(h, bell).unwrap().0;
    read(b, h, &mut trace);
    trace.extend(flat(&b.row_elements(h, 3, 0..8).unwrap()));
    let reduced = b.partial_trace(h, 4).unwrap().0;
    read(b, reduced, &mut trace);
    let (post, meas) = b.measure_qubit(reduced, 1).unwrap();
    trace.push(meas.outcome as f64);
    read(b, post, &mut trace);
    let copy = b.clone_state(post).unwrap();
    match b.observe(copy, ObserveMode::Sample, 0, 0).unwrap() {
        ObserveResult::Sample(k) => trace.push(k as f64),
        other => panic!("{:?}", other),
    }
    match b.observe(post, ObserveMode::Prob, 6, 0).unwrap() {
        ObserveResult::Prob(p) => trace.push(p),
        other => panic!("{:?}", other),
    }
    trace
}

fn backends(gpu: &WgpuEngine) -> (SimulationBackend, SimulationBackend<WgpuEngine>) {
    (SimulationBackend::new(), SimulationBackend::with_engine(gpu.clone()))
}

#[test]
fn backend_scenarios_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    for mixed in [false, true] {
        let (mut c, mut g) = backends(&gpu);
        close(&scenario(&mut g, mixed), &scenario(&mut c, mixed), &format!("mixed {}", mixed));
    }
}

#[test]
fn noisy_scenarios_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let noise = Arc::new(SuperconductingNoise::default());
    for method in [NoiseMethod::DensityMatrix, NoiseMethod::Trajectory] {
        let (mut c, mut g) = backends(&gpu);
        c.set_noise_model(Some(noise.clone()), method);
        g.set_noise_model(Some(noise.clone()), method);
        c.set_idle_noise(true);
        g.set_idle_noise(true);
        close(&scenario(&mut g, false), &scenario(&mut c, false), &format!("{:?}", method));
    }
}

#[test]
fn the_engine_reports_f32_and_errors_like_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let (mut c, mut g) = backends(&gpu);
    let caps = g.capabilities();
    assert!(caps.name.starts_with("wgpu"), "{}", caps.name);
    assert_eq!(caps.precision, Precision::F32);
    // The device's binding limit, within the simulator's own limits.
    let bits = gpu.gpu().max_bits();
    assert_eq!(caps.max_pure_qubits as u32, bits.min(24));
    assert_eq!(caps.max_mixed_qubits as u32, (bits / 2).min(16));

    fn errors<B: QuantumBackend>(b: &mut B) -> Vec<String> {
        let kind = |e: CqamError| format!("{:?}", e);
        let (h, _) = b.prep(DistId::Ghz, 3, true).unwrap();
        let (big, _) = b.prep(DistId::Zero, 13, false).unwrap();
        let (big2, _) = b.prep(DistId::Zero, 13, false).unwrap();
        vec![
            kind(b.partial_trace(h, 0).unwrap_err()),
            kind(b.partial_trace(h, 3).unwrap_err()),
            kind(b.tensor_product(big, big2).unwrap_err()),
            kind(b.measure_qubit(h, 3).unwrap_err()),
            kind(b.prep_from_amplitudes(&[C64::ONE; 3]).unwrap_err()),
        ]
    }
    assert_eq!(errors(&mut g), errors(&mut c));
}

/// The distribution of a GHZ state after unitaries and their inverses:
/// enough arithmetic for f32 to leave rounding noise on every zero.
fn round_trip<B: QuantumBackend>(b: &mut B, mixed: bool, n: u8) -> Vec<(u64, f64)> {
    let (mut h, _) = b.prep(DistId::Ghz, n, mixed).unwrap();
    for i in 0..10 {
        let theta = KernelParams::Float { param0: 0.3 + i as f64, param1: 0.0 };
        let back = KernelParams::Float { param0: -0.3 - i as f64, param1: 0.0 };
        h = b.apply_kernel(h, KernelId::Fourier, &int(0)).unwrap().0;
        h = b.apply_kernel(h, KernelId::Rotate, &theta).unwrap().0;
        h = b.apply_kernel(h, KernelId::Diffuse, &int(0)).unwrap().0;
        h = b.apply_kernel(h, KernelId::Diffuse, &int(0)).unwrap().0;
        h = b.apply_kernel(h, KernelId::Rotate, &back).unwrap().0;
        h = b.apply_kernel(h, KernelId::FourierInv, &int(0)).unwrap().0;
    }
    match b.observe(h, ObserveMode::Dist, 0, 0).unwrap() {
        ObserveResult::Dist(d) => d,
        ObserveResult::DeviceDist(d) => d.0.read().unwrap(),
        other => panic!("{:?}", other),
    }
}

/// Where the exact distribution has zeros, an f32 one has rounding noise
/// (distributions keep every outcome down to 1e-15 on every engine: no
/// floor separates the noise from real small probabilities, such as the
/// tails of a Fourier transform). The real outcomes are all there, and the
/// noise carries a negligible total probability.
#[test]
fn distributions_differ_only_by_rounding_noise() {
    let Some(gpu) = gpu() else { return };
    for (mixed, n) in [(false, 6), (false, 16), (true, 6), (true, 10)] {
        let (mut c, mut g) = backends(&gpu);
        let exact = round_trip(&mut c, mixed, n);
        assert_eq!(exact.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, (1 << n) - 1]);
        let approx: std::collections::HashMap<u64, f64> =
            round_trip(&mut g, mixed, n).into_iter().collect();
        for (k, p) in &exact {
            assert!((approx[k] - p).abs() < TOL, "mixed {} n {}: outcome {}", mixed, n, k);
        }
        let noise: f64 =
            approx.iter().filter(|(k, _)| !exact.iter().any(|x| x.0 == **k)).map(|x| x.1).sum();
        let bound = if mixed { 1e-5 } else { 1e-9 };
        assert!(noise < bound, "mixed {} n {}: noise {:e}", mixed, n, noise);
    }
}

/// Draws from blocks of probabilities summed on the device give the CPU's
/// outcomes, except where r falls within rounding of a boundary.
#[test]
fn samples_match_the_cpu_draw() {
    let Some(gpu) = gpu() else { return };
    // Four blocks of a pure state; one block of a mixed state.
    let (a, b) = (state(64, 5), state(64, 6));
    let mixture = [(0.6, a.as_slice()), (0.4, b.as_slice())];
    let cases = [
        (
            CpuEngine.prepare_amplitudes(state(1 << 14, 4)).unwrap(),
            gpu.prepare_amplitudes(state(1 << 14, 4)).unwrap(),
        ),
        (CpuEngine.prepare_mixture(&mixture).unwrap(), gpu.prepare_mixture(&mixture).unwrap()),
    ];
    for (c, g) in &cases {
        let dim = 1usize << CpuEngine.num_qubits(c);
        let mut cumulative = CpuEngine.probabilities(c, 0..dim).unwrap();
        for k in 1..dim {
            cumulative[k] += cumulative[k - 1];
        }
        let mut draws: Vec<f64> = (0..2000).map(|i| i as f64 / 2000.0).collect();
        // Draws on the boundaries themselves, and the largest one.
        draws.extend(cumulative.iter().step_by(97).copied().filter(|&x| x < 1.0));
        draws.push(1.0 - f64::EPSILON);
        for r in draws {
            let (kc, kg) = (CpuEngine.sample(c, r).unwrap(), gpu.sample(g, r).unwrap());
            if kc != kg {
                let (lo, hi) = (kc.min(kg) as usize, kc.max(kg) as usize);
                let near = |k: usize| (cumulative[k] - r).abs() < 1e-5;
                assert!(near(lo) || near(hi - 1), "r {}: cpu {} gpu {}", r, kc, kg);
            }
        }
    }
}

/// QOBSERVE's distribution stays on the GPU; reading it back gives the
/// CPU's, and its reductions and draws agree with the CPU's on the host.
#[test]
fn observed_distributions_stay_on_the_device() {
    let Some(gpu) = gpu() else { return };
    for mixed in [false, true] {
        let (mut c, mut g) = backends(&gpu);
        let observe = |b: &mut dyn QuantumBackend| {
            let (mut h, _) = b.prep(DistId::Uniform, 9, mixed).unwrap();
            let theta = KernelParams::Float { param0: 0.4, param1: 0.0 };
            h = b.apply_kernel(h, KernelId::Rotate, &theta).unwrap().0;
            h = b.apply_kernel(h, KernelId::Fourier, &int(0)).unwrap().0;
            b.observe(h, ObserveMode::Dist, 0, 0).unwrap()
        };
        let ObserveResult::Dist(exact) = observe(&mut c) else { panic!("cpu") };
        let ObserveResult::DeviceDist(dist) = observe(&mut g) else { panic!("gpu") };
        let read: std::collections::HashMap<u64, f64> =
            dist.0.read().unwrap().into_iter().collect();
        for (k, p) in &exact {
            assert!((read.get(k).copied().unwrap_or(0.0) - p).abs() < TOL, "outcome {}", k);
        }
        let mean: f64 = exact.iter().map(|&(k, p)| k as f64 * p).sum();
        let var: f64 = exact.iter().map(|&(k, p)| (k as f64 - mean).powi(2) * p).sum();
        let mode = exact.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
        assert!((dist.0.mean().unwrap() - mean).abs() < 1e-3, "mean");
        assert!((dist.0.variance(mean).unwrap() - var).abs() < 1e-3 * var, "variance");
        assert_eq!(dist.0.mode().unwrap(), mode);
        let cumulative: Vec<f64> = exact
            .iter()
            .scan(0.0, |s, &(_, p)| {
                *s += p;
                Some(*s)
            })
            .collect();
        for i in 0..200 {
            let r = i as f64 / 200.0;
            let k = exact[cqam_core::sampling::pick(exact.iter().map(|x| x.1), r).unwrap()].0;
            let got = dist.0.sample(r).unwrap();
            let near = cumulative.iter().any(|&c| (c - r).abs() < 1e-5);
            assert!(got == k || near, "r {}: gpu {} cpu {}", r, got, k);
        }
    }

    // Readout error mixes outcomes on the host: the distribution comes back.
    let (_, mut g) = backends(&gpu);
    let noise = Arc::new(cqam_sim::noise::TrappedIonNoise::default());
    g.set_noise_model(Some(noise), NoiseMethod::DensityMatrix);
    let (h, _) = g.prep(DistId::Uniform, 3, false).unwrap();
    assert!(matches!(g.observe(h, ObserveMode::Dist, 0, 0).unwrap(), ObserveResult::Dist(_)));
}

/// In df64 the scenarios match the CPU to 1e-11. Distributions of pure
/// states list exactly the CPU's outcomes; mixed ones may list rounding
/// noise at the 1e-15 floor (a density matrix's diagonal is linear in the
/// rounding, which df64 leaves near 1e-15).
#[test]
fn df64_matches_the_cpu_to_double_precision() {
    let Some(gpu) = df64() else { return };
    let caps = SimulationBackend::with_engine(gpu.clone()).capabilities();
    assert_eq!(caps.precision, Precision::Df64);
    // Twice f32's bytes per amplitude: one qubit fewer than f32 fits.
    let bits = gpu.gpu().max_bits();
    if let Some(f32) = self::gpu() {
        assert_eq!(bits, f32.gpu().max_bits() - 1);
    }
    assert_eq!(caps.max_pure_qubits as u32, bits.min(24));

    let tol = TOL * 1e-7;
    for mixed in [false, true] {
        let (mut c, mut g) = backends(&gpu);
        let what = format!("mixed {}", mixed);
        close_within(&scenario(&mut g, mixed), &scenario(&mut c, mixed), tol, &what);
    }
    let noise = Arc::new(SuperconductingNoise::default());
    for method in [NoiseMethod::DensityMatrix, NoiseMethod::Trajectory] {
        let (mut c, mut g) = backends(&gpu);
        c.set_noise_model(Some(noise.clone()), method);
        g.set_noise_model(Some(noise.clone()), method);
        c.set_idle_noise(true);
        g.set_idle_noise(true);
        let what = format!("{:?}", method);
        close_within(&scenario(&mut g, false), &scenario(&mut c, false), tol, &what);
    }
    for (mixed, n) in [(false, 6), (false, 16), (true, 6), (true, 10)] {
        let (mut c, mut g) = backends(&gpu);
        let what = format!("mixed {} n {}", mixed, n);
        let exact = round_trip(&mut c, mixed, n);
        let approx: std::collections::HashMap<u64, f64> =
            round_trip(&mut g, mixed, n).into_iter().collect();
        for (k, p) in &exact {
            assert!((approx[k] - p).abs() < tol, "{}: outcome {}", what, k);
        }
        let noise: f64 =
            approx.iter().filter(|(k, _)| !exact.iter().any(|x| x.0 == **k)).map(|x| x.1).sum();
        assert!(noise < 1e-13, "{}: noise {:e}", what, noise);
        if !mixed {
            assert_eq!(approx.len(), exact.len(), "{}", what);
        }
    }
}
