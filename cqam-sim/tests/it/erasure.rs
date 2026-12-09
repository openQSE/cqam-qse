//! Leakage as erasure: after each gate, each qubit it touches leaks with
//! the model's rate and its state is lost. The density-matrix method
//! applies the erasure channel; the trajectory method samples each
//! erasure and the herald the device sees with the model's efficiency.

use std::sync::Arc;

use cqam_core::complex::C64;
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, NoiseModel, SuperconductingNoise};

const X: [C64; 4] = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
const CZ: [C64; 16] = {
    let mut m = [C64::ZERO; 16];
    m[0] = C64::ONE;
    m[5] = C64::ONE;
    m[10] = C64::ONE;
    m[15] = C64(-1.0, 0.0);
    m
};

/// Only leakage: every other error off, and coherence times too long to
/// matter.
fn leaky(rate: f64, herald_efficiency: f64) -> SuperconductingNoise {
    SuperconductingNoise {
        t1: 1e9,
        t2: 1e9,
        single_gate_error: 0.0,
        two_gate_error: 0.0,
        readout_error: (0.0, 0.0),
        thermal_population: 0.0,
        crosstalk_zz: 0.0,
        leakage_rate: rate,
        erasure_herald_efficiency: herald_efficiency,
        ..Default::default()
    }
}

fn backend(noise: SuperconductingNoise, method: NoiseMethod) -> SimulationBackend {
    let mut b = SimulationBackend::new();
    b.set_rng_seed(11);
    b.set_noise_model(Some(Arc::new(noise) as Arc<dyn NoiseModel>), method);
    b
}

/// The density-matrix method applies the erasure channel: |1> keeps
/// 1 - p/2 of its weight, and no herald is seen.
#[test]
fn the_density_matrix_method_averages_erasures() {
    let mut b = backend(leaky(0.1, 0.0), NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
    let p1 = b.diagonal_probabilities(h).unwrap()[1];
    assert!((p1 - 0.95).abs() < 1e-9, "{p1}");
    assert_eq!(b.heralded_erasures(h).unwrap(), 0, "a model with no herald reads none");
    // Heralds a density matrix cannot show are an error, not a zero.
    let mut b = backend(leaky(0.1, 1.0), NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let err = b.heralded_erasures(h).unwrap_err().to_string();
    assert!(err.contains("trajectory method"), "{err}");
}

/// Under the trajectory method a certain erasure is a jump on record and,
/// with a perfect herald, a herald on its qubit; with none, no herald.
#[test]
fn a_trajectory_samples_erasures_and_their_heralds() {
    let mut b = backend(leaky(1.0, 1.0), NoiseMethod::Trajectory);
    let (h, _) = b.prep(DistId::Zero, 3, false).unwrap();
    assert_eq!(b.heralded_erasures(h).unwrap(), 0);
    let (h, r) = b.apply_single_gate(h, 1, &X).unwrap();
    assert_eq!(b.heralded_erasures(h).unwrap(), 1 << 1);
    assert_eq!(r.jumps, Some(1));
    let (h, _) = b.apply_two_qubit_gate(h, 0, 2, &CZ).unwrap();
    assert_eq!(b.heralded_erasures(h).unwrap(), 0b111);
    // A reset qubit's herald is spent.
    let (h, _) = b.reset_qubit(h, 2).unwrap();
    assert_eq!(b.heralded_erasures(h).unwrap(), 0b011);

    let mut b = backend(leaky(1.0, 0.0), NoiseMethod::Trajectory);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (h, r) = b.apply_single_gate(h, 0, &X).unwrap();
    assert_eq!((b.heralded_erasures(h).unwrap(), r.jumps), (0, Some(1)));
}

/// Heralds follow the qubits: a product's second register's qubits come
/// after the first's, and a partial trace keeps those of the qubits kept.
#[test]
fn heralds_follow_tensor_products_and_partial_traces() {
    let mut b = backend(leaky(1.0, 1.0), NoiseMethod::Trajectory);
    let (a, _) = b.prep(DistId::Zero, 2, false).unwrap();
    let (a, _) = b.apply_single_gate(a, 1, &X).unwrap();
    let (c, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (c, _) = b.apply_single_gate(c, 0, &X).unwrap();
    let (product, _) = b.tensor_product(a, c).unwrap();
    // Qubit 1 of a, and qubit 0 of c, now qubit 2.
    assert_eq!(b.heralded_erasures(product).unwrap(), 0b110);
    let (reduced, _) = b.partial_trace(product, 2).unwrap();
    assert_eq!(b.heralded_erasures(reduced).unwrap(), 0b010);
}

/// Over many trajectories, a herald is seen on the erasures in proportion
/// to the efficiency.
#[test]
fn heralds_are_seen_with_the_efficiency() {
    let mut b = backend(leaky(1.0, 0.25), NoiseMethod::Trajectory);
    let mut seen = 0;
    let runs = 4000;
    for _ in 0..runs {
        let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
        let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
        seen += b.heralded_erasures(h).unwrap();
        b.release(h);
    }
    let fraction = seen as f64 / runs as f64;
    assert!((fraction - 0.25).abs() < 0.03, "{fraction}");
}
