//! The predicted decoherence monitor: a register's estimated success
//! probability, the product of its noise's chances of no error, as
//! calibration predicts it.

use std::sync::Arc;

use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend};
use cqam_engine::prim::{Prim, no_jump_probability};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::complex::C64;
use cqam_sim::noise::{NoiseMethod, NoiseModel, SuperconductingNoise, channels};

const IDENTITY: [C64; 4] = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

fn kraus<const N: usize>(ops: &[[C64; N]]) -> Vec<Vec<C64>> {
    ops.iter().map(|k| k.to_vec()).collect()
}

#[test]
fn a_channel_s_chance_of_no_jump_is_its_calibration_figure() {
    let p = 0.03;
    assert!(close(no_jump_probability(&kraus(&channels::depolarizing_single(p))), 1.0 - p));
    assert!(close(no_jump_probability(&kraus(&channels::depolarizing_two_qubit(p))), 1.0 - p));
    assert!(close(no_jump_probability(&kraus(&channels::bit_flip(p))), 1.0 - p));
    // Amplitude damping: |0> never decays, |1> with probability gamma.
    assert!(close(no_jump_probability(&kraus(&channels::amplitude_damping(p))), 1.0 - p / 2.0));
}

/// The superconducting profile, with no preparation noise.
fn noise() -> SuperconductingNoise {
    SuperconductingNoise {
        single_gate_error: 0.01,
        thermal_population: 0.0,
        leakage_rate: 0.0,
        ..Default::default()
    }
}

fn backend(method: NoiseMethod) -> SimulationBackend {
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(7);
    backend.set_noise_model(Some(Arc::new(noise())), method);
    backend
}

/// The predicted chance that a single-qubit gate's noise causes no error.
fn gate_success() -> f64 {
    let n = noise();
    let product = |channels: Vec<Prim>| {
        channels
            .iter()
            .map(|c| match c {
                Prim::Channel { kraus, .. } => no_jump_probability(kraus),
                _ => 1.0,
            })
            .product::<f64>()
    };
    product(n.single_gate_channels(0, n.single_gate_time()))
}

/// A one-qubit register after `gates` identity gates, and its ESP.
fn after_gates(b: &mut SimulationBackend, gates: i32) -> (QRegHandle, f64) {
    let (mut h, mut result) = b.prep(DistId::Zero, 1, false).unwrap();
    for _ in 0..gates {
        let (next, r) = b.apply_single_gate(h, 0, &IDENTITY).unwrap();
        b.release(h);
        (h, result) = (next, r);
    }
    (h, result.esp.unwrap())
}

#[test]
fn the_esp_is_the_product_over_the_noise_whatever_the_method() {
    let f = gate_success();
    assert!(f < 0.99 && f > 0.98, "{}", f);
    for method in [NoiseMethod::DensityMatrix, NoiseMethod::Trajectory] {
        let (_, esp) = after_gates(&mut backend(method), 10);
        assert!(close(esp, f.powi(10)), "{:?}: {} vs {}", method, esp, f.powi(10));
    }
    // A noiseless simulator predicts no error.
    let (_, esp) = after_gates(&mut SimulationBackend::new(), 10);
    assert_eq!(esp, 1.0);
}

#[test]
fn qtensor_multiplies_and_qptrace_keeps_the_esp() {
    let mut b = backend(NoiseMethod::DensityMatrix);
    let (a, ea) = after_gates(&mut b, 3);
    let (c, ec) = after_gates(&mut b, 5);
    let (t, r) = b.tensor_product(a, c).unwrap();
    assert!(close(r.esp.unwrap(), ea * ec));
    let (_, r) = b.partial_trace(t, 1).unwrap();
    assert!(close(r.esp.unwrap(), ea * ec));
}

#[test]
fn a_mid_circuit_readout_counts_its_chance_of_being_right() {
    let mut b = backend(NoiseMethod::Trajectory);
    let (h, before) = after_gates(&mut b, 2);
    let (p01, p10) = noise().readout_error;
    let (_, m) = b.measure_qubit(h, 0).unwrap();
    assert!(close(m.esp.unwrap(), before * (1.0 - (p01 + p10) / 2.0)));
}

/// A drifted calibration: the noise comes from the noise model, the
/// estimate from the calibration.
#[test]
fn a_calibration_sets_the_estimate_not_the_noise() {
    let drifted = SuperconductingNoise { single_gate_error: 0.001, ..noise() };
    let product = |model: &SuperconductingNoise| {
        model
            .single_gate_channels(0, model.single_gate_time())
            .iter()
            .map(|c| match c {
                Prim::Channel { kraus, .. } => no_jump_probability(kraus),
                _ => 1.0,
            })
            .product::<f64>()
    };
    let mut b = backend(NoiseMethod::DensityMatrix);
    b.set_calibration(Some(Arc::new(SuperconductingNoise { ..drifted }) as Arc<dyn NoiseModel>));
    let (h, esp) = after_gates(&mut b, 10);
    assert!(close(esp, product(&drifted).powi(10)), "{} vs {}", esp, product(&drifted).powi(10));
    // The state took the noise model's noise: its purity is that of the
    // run without a calibration.
    let mut plain = backend(NoiseMethod::DensityMatrix);
    let (p, plain_esp) = after_gates(&mut plain, 10);
    assert!(close(plain_esp, gate_success().powi(10)));
    assert!(close(b.purity(h).unwrap(), plain.purity(p).unwrap()));
    assert!(esp > plain_esp, "the drifted calibration is optimistic");
}
