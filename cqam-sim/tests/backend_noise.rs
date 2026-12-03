//! SimulationBackend: trajectory-method noise on mixed registers.

use std::sync::Arc;

use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::complex::C64;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};

const IDENTITY: [C64; 4] = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];

fn identity_2q() -> [C64; 16] {
    let mut gate = [C64::ZERO; 16];
    for i in 0..4 {
        gate[i * 4 + i] = C64::ONE;
    }
    gate
}

/// Strong depolarizing noise (single 0.75 makes one qubit maximally mixed),
/// and no thermal population: the density-matrix method applies it as
/// preparation noise, the trajectory method does not.
fn backend(method: NoiseMethod) -> SimulationBackend {
    let noise = SuperconductingNoise {
        single_gate_error: 0.75,
        two_gate_error: 0.5,
        thermal_population: 0.0,
        ..SuperconductingNoise::default()
    };
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(1);
    backend.set_noise_model(Some(Arc::new(noise)), method);
    backend
}

/// A mixed (density-matrix) register in |0...0>.
fn mixed_zero(backend: &mut SimulationBackend, qubits: u8) -> QRegHandle {
    let (h, _) = backend.prep(DistId::Zero, qubits, true).unwrap();
    assert!(!backend.is_pure(h).unwrap());
    h
}

fn assert_close(a: &[f64], b: &[f64]) {
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-12, "{:?} != {:?}", a, b);
    }
}

#[test]
fn trajectory_noise_applies_to_mixed_registers() {
    // Single-qubit gate: the noise used to be skipped (purity stayed 1).
    let mut traj = backend(NoiseMethod::Trajectory);
    let h = mixed_zero(&mut traj, 1);
    let (h, result) = traj.apply_single_gate(h, 0, &IDENTITY).unwrap();
    assert!(result.purity < 0.6, "purity {}", result.purity);
    // Exactly what the density-matrix method gives.
    let mut dm = backend(NoiseMethod::DensityMatrix);
    let h_dm = mixed_zero(&mut dm, 1);
    let (h_dm, _) = dm.apply_single_gate(h_dm, 0, &IDENTITY).unwrap();
    assert_close(
        &traj.diagonal_probabilities(h).unwrap(),
        &dm.diagonal_probabilities(h_dm).unwrap(),
    );

    // Two-qubit gate.
    let h = mixed_zero(&mut traj, 2);
    let (h, result) = traj.apply_two_qubit_gate(h, 0, 1, &identity_2q()).unwrap();
    assert!(result.purity < 0.9, "purity {}", result.purity);
    let h_dm = mixed_zero(&mut dm, 2);
    let (h_dm, _) = dm.apply_two_qubit_gate(h_dm, 0, 1, &identity_2q()).unwrap();
    assert_close(
        &traj.diagonal_probabilities(h).unwrap(),
        &dm.diagonal_probabilities(h_dm).unwrap(),
    );

    // Teleportation noise (depolarizing with p = 1 - Bell pair fidelity).
    let h = mixed_zero(&mut traj, 1);
    traj.apply_teleportation_noise(h).unwrap();
    assert!(traj.purity(h).unwrap() < 1.0 - 1e-6);
}
