//! The noise profiles: every channel they build is a channel, and the
//! trajectory method, averaged over runs, gives the density-matrix method's
//! state.

use std::sync::Arc;

use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::complex::C64;
use cqam_sim::noise::profile::BUILTIN_PROFILES;
use cqam_sim::noise::{
    NeutralAtomNoise, NoiseMethod, NoiseModel, PhotonicNoise, SpinQubitNoise, SuperconductingNoise,
    TrappedIonNoise, build_noise_model,
};

/// sum_i K_i^dagger K_i for `d` x `d` operators.
fn completeness(kraus: &[Vec<C64>], d: usize) -> Vec<C64> {
    let mut sum = vec![C64::ZERO; d * d];
    for k in kraus {
        for r in 0..d {
            for c in 0..d {
                sum[r * d + c] +=
                    (0..d).fold(C64::ZERO, |s, i| s + k[i * d + r].conj() * k[i * d + c]);
            }
        }
    }
    sum
}

fn assert_trace_preserving<const N: usize>(kraus: &[[C64; N]], what: &str) {
    let d = (N as f64).sqrt() as usize;
    let kraus: Vec<Vec<C64>> = kraus.iter().map(|k| k.to_vec()).collect();
    let sum = completeness(&kraus, d);
    for r in 0..d {
        for c in 0..d {
            let want = if r == c { C64::ONE } else { C64::ZERO };
            assert!(sum[r * d + c].approx_eq(want, 1e-10), "{what}: sum K^dagger K = {sum:?}");
        }
    }
}

/// Every channel of every built-in profile is trace-preserving, at the
/// profile's own gate times and at 100 times them, and readout error keeps
/// probabilities a distribution.
#[test]
fn every_profile_channel_is_trace_preserving() {
    for name in BUILTIN_PROFILES {
        let model = build_noise_model(name).unwrap();
        let times = [model.single_gate_time(), model.two_gate_time()];
        for t in times.into_iter().flat_map(|t| [t, 100.0 * t]) {
            for (i, k) in model.kraus_single_gate(1, t).iter().enumerate() {
                assert_trace_preserving(k, &format!("{name}: single gate channel {i}, t = {t}"));
            }
            for (i, k) in model.kraus_two_qubit_per_qubit(t).iter().enumerate() {
                assert_trace_preserving(k, &format!("{name}: per-qubit channel {i}, t = {t}"));
            }
            for (i, k) in model.kraus_two_qubit_gate(0, 1, t).iter().enumerate() {
                assert_trace_preserving(k, &format!("{name}: two-qubit channel {i}, t = {t}"));
            }
            assert_trace_preserving(&model.kraus_idle(t), &format!("{name}: idle, t = {t}"));
        }
        for (i, k) in model.kraus_prep().iter().enumerate() {
            assert_trace_preserving(k, &format!("{name}: preparation channel {i}"));
        }
        let mut probabilities = [0.1, 0.2, 0.3, 0.4];
        model.readout_noise(&mut probabilities, 0);
        let total: f64 = probabilities.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "{name}: readout gives {probabilities:?}");
        assert!(probabilities.iter().all(|p| (0.0..=1.0).contains(p)), "{name}: {probabilities:?}");
    }
}

/// One model per modality, with errors large enough for sampling to show.
fn noisy_models() -> Vec<Arc<dyn NoiseModel>> {
    vec![
        Arc::new(SuperconductingNoise {
            t1: 1e-6,
            t2: 1.5e-6,
            single_gate_error: 0.2,
            two_gate_error: 0.3,
            thermal_population: 0.1,
            ..Default::default()
        }),
        Arc::new(TrappedIonNoise {
            single_gate_error: 0.2,
            ms_gate_error: 0.3,
            ..Default::default()
        }),
        Arc::new(NeutralAtomNoise {
            atom_loss_rate: 0.2,
            rydberg_error: 0.3,
            single_gate_error: 0.1,
            ..Default::default()
        }),
        Arc::new(PhotonicNoise { loss_per_component: 0.05, ..Default::default() }),
        Arc::new(SpinQubitNoise {
            single_gate_error: 0.2,
            exchange_error: 0.3,
            ..Default::default()
        }),
    ]
}

/// The 2-qubit register after preparation, H on qubit 1, CNOT 0 -> 1 and S
/// on qubit 0, as its 4 x 4 density matrix (for a pure register,
/// |psi><psi|).
fn run(backend: &mut SimulationBackend) -> Vec<C64> {
    let h = Gate1q::H.matrix().unwrap();
    let s = Gate1q::S.matrix().unwrap();
    let (q, _) = backend.prep(DistId::Uniform, 2, false).unwrap();
    let (q1, _) = backend.apply_single_gate(q, 1, &h).unwrap();
    let (q2, _) = backend.apply_two_qubit_gate(q1, 0, 1, &Gate2q::Cx.matrix()).unwrap();
    let (q3, _) = backend.apply_single_gate(q2, 0, &s).unwrap();
    let rho = (0..4).flat_map(|r| backend.row_elements(q3, r, 0..4).unwrap()).collect();
    for handle in [q, q1, q2, q3] {
        backend.release(handle);
    }
    rho
}

/// The trajectory method samples one branch of each channel on a pure
/// register; averaged over runs, |psi><psi| must approach the state the
/// density-matrix method computes. 4000 runs give each entry a standard
/// error below 0.008; the tolerance is 0.04.
#[test]
fn averaged_trajectories_give_the_density_matrix() {
    let runs = 4000;
    for model in noisy_models() {
        let backend = |method| {
            let mut b = SimulationBackend::new();
            b.set_rng_seed(7);
            b.set_noise_model(Some(model.clone()), method);
            b
        };
        let exact = run(&mut backend(NoiseMethod::DensityMatrix));
        let mut sampled = backend(NoiseMethod::Trajectory);
        let mut mean = vec![C64::ZERO; 16];
        for _ in 0..runs {
            for (m, x) in mean.iter_mut().zip(run(&mut sampled)) {
                *m += x.scale(1.0 / runs as f64);
            }
        }
        for (i, (m, e)) in mean.iter().zip(&exact).enumerate() {
            assert!(
                m.approx_eq(*e, 0.04),
                "{}: entry {i}: trajectories {m:?}, density matrix {e:?}",
                model.name()
            );
        }
    }
}
