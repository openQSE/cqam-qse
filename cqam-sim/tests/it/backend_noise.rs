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
/// and no thermal population, so preparation adds no noise.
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

/// Superconducting noise whose only effect at preparation is thermal
/// population (a bit flip with that probability on every qubit).
fn thermal_backend(method: NoiseMethod, seed: u64) -> SimulationBackend {
    let noise = SuperconductingNoise { thermal_population: 0.3, ..SuperconductingNoise::default() };
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(seed);
    backend.set_noise_model(Some(Arc::new(noise)), method);
    backend
}

#[test]
fn trajectory_preparation_samples_thermal_population() {
    // The trajectory method used to skip preparation noise, so every
    // register started in exactly |0...0>.
    let mut traj = thermal_backend(NoiseMethod::Trajectory, 5);
    let runs = 4000;
    let mut excited = 0usize;
    for _ in 0..runs {
        let (h, _) = traj.prep(DistId::Zero, 2, false).unwrap();
        assert!(traj.is_pure(h).unwrap(), "a trajectory stays a statevector");
        let probs = traj.diagonal_probabilities(h).unwrap();
        // One sampled trajectory: a basis state.
        let state = probs.iter().position(|&p| p > 0.5).unwrap();
        excited += (state >> 1) & 1;
        traj.release(h);
    }
    let fraction = excited as f64 / runs as f64;
    assert!((fraction - 0.3).abs() < 0.03, "qubit 0 excited in {fraction} of runs");

    // The density-matrix method applies the same channel exactly.
    let mut dm = thermal_backend(NoiseMethod::DensityMatrix, 5);
    let (h, _) = dm.prep(DistId::Zero, 2, false).unwrap();
    let probs = dm.diagonal_probabilities(h).unwrap();
    assert!((probs[0] - 0.49).abs() < 1e-12, "{probs:?}");
}

const PAULI_X: [C64; 4] = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];

/// Pure T1/T2 decay (T1 = T2 = 1 us), 100 ns single-qubit gates, no other
/// noise.
fn decay_backend(method: NoiseMethod, idle: bool, seed: u64) -> SimulationBackend {
    let noise = SuperconductingNoise {
        t1: 1e-6,
        t2: 1e-6,
        single_gate_error: 0.0,
        single_gate_time: 1e-7,
        readout_error: (0.0, 0.0),
        thermal_population: 0.0,
        leakage_rate: 0.0,
        ..SuperconductingNoise::default()
    };
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(seed);
    backend.set_noise_model(Some(Arc::new(noise)), method);
    backend.set_idle_noise(idle);
    backend
}

/// P(qubit 1 = 1) after X on both qubits, then ten identity gates on qubit 0.
fn excited_after_idling(backend: &mut SimulationBackend) -> f64 {
    let (mut h, _) = backend.prep(DistId::Zero, 2, false).unwrap();
    for (q, gate) in [(1u8, PAULI_X), (0, PAULI_X)].into_iter().chain([(0u8, IDENTITY); 10]) {
        h = backend.apply_single_gate(h, q, &gate).unwrap().0;
    }
    let probs = backend.diagonal_probabilities(h).unwrap();
    backend.release(h);
    probs[1] + probs[3]
}

#[test]
fn idle_noise_decays_the_qubits_a_gate_does_not_act_on() {
    // Off (the default): qubit 1 decays only during its own 100 ns X gate
    // (T1 = 1 us).
    let off = excited_after_idling(&mut decay_backend(NoiseMethod::DensityMatrix, false, 1));
    assert!((off - (-0.1f64).exp()).abs() < 1e-9, "{off}");
    // On: it also idles through the eleven gates on qubit 0.
    let expected = (-1.2f64).exp();
    let on = excited_after_idling(&mut decay_backend(NoiseMethod::DensityMatrix, true, 1));
    assert!((on - expected).abs() < 1e-9, "{on} vs {expected}");
    // The trajectory method samples the same decay.
    let mut traj = decay_backend(NoiseMethod::Trajectory, true, 9);
    let runs = 3000;
    let mean = (0..runs).map(|_| excited_after_idling(&mut traj)).sum::<f64>() / runs as f64;
    assert!((mean - expected).abs() < 0.03, "{mean} vs {expected}");
}

#[test]
fn both_noise_methods_apply_the_same_two_qubit_channels() {
    use cqam_sim::noise::{
        NeutralAtomNoise, NoiseModel, PhotonicNoise, SpinQubitNoise, TrappedIonNoise,
    };
    // On a mixed register the trajectory method applies its channels
    // exactly, so it must give the density-matrix method's state. Neutral
    // atoms applied atom loss after the Rydberg depolarization in one and
    // before it in the other; those channels do not commute.
    let models: Vec<Arc<dyn NoiseModel>> = vec![
        Arc::new(NeutralAtomNoise {
            atom_loss_rate: 0.3,
            rydberg_error: 0.4,
            ..Default::default()
        }),
        Arc::new(SuperconductingNoise { two_gate_error: 0.4, ..Default::default() }),
        Arc::new(TrappedIonNoise::default()),
        Arc::new(PhotonicNoise::default()),
        Arc::new(SpinQubitNoise::default()),
    ];
    let mut cnot = [C64::ZERO; 16];
    for (r, c) in [(0, 0), (1, 1), (2, 3), (3, 2)] {
        cnot[r * 4 + c] = C64::ONE;
    }
    for model in models {
        let state = |method: NoiseMethod| {
            let mut b = SimulationBackend::new();
            b.set_rng_seed(1);
            b.set_noise_model(Some(model.clone()), method);
            let (h, _) = b.prep(DistId::Uniform, 2, true).unwrap();
            let (h, _) = b.apply_two_qubit_gate(h, 0, 1, &cnot).unwrap();
            (0..4).flat_map(|r| b.row_elements(h, r, 0..4).unwrap()).collect::<Vec<_>>()
        };
        let (dm, traj) = (state(NoiseMethod::DensityMatrix), state(NoiseMethod::Trajectory));
        for (a, b) in dm.iter().zip(&traj) {
            assert!(a.approx_eq(*b, 1e-12), "{}: {:?} != {:?}", model.name(), dm, traj);
        }
    }
}

/// Under the density-matrix method with no size limit, a register too
/// large to become a density matrix is an error when noise would promote
/// it. Promotion used to `expect` success and panicked.
#[test]
fn promoting_a_register_over_the_qubit_limit_is_an_error() {
    let mut backend = backend(NoiseMethod::DensityMatrix);
    backend.set_density_matrix_limit(None);
    let err = backend.prep(DistId::Zero, 17, false).unwrap_err();
    assert!(
        matches!(err, cqam_core::error::CqamError::QubitLimitExceeded { required: 17, .. }),
        "{:?}",
        err
    );
}

/// QOBSERVE PROB reports the probability DIST reports for the same
/// outcome, readout error included. It returned the noiseless probability.
#[test]
fn probability_observations_include_readout_error() {
    use cqam_core::instruction::ObserveMode;
    use cqam_core::quantum_backend::ObserveResult;
    let noise = Arc::new(SuperconductingNoise {
        readout_error: (0.1, 0.2),
        thermal_population: 0.0,
        ..SuperconductingNoise::default()
    });
    for method in [NoiseMethod::DensityMatrix, NoiseMethod::Trajectory] {
        let mut backend = SimulationBackend::new();
        backend.set_noise_model(Some(noise.clone()), method);
        let (a, _) = backend.prep(DistId::Zero, 2, false).unwrap();
        let b = backend.clone_state(a).unwrap();
        let Ok(ObserveResult::Dist(dist)) = backend.observe(a, ObserveMode::Dist, 0, 0) else {
            panic!("no distribution")
        };
        let Ok(ObserveResult::Prob(p)) = backend.observe(b, ObserveMode::Prob, 1, 0) else {
            panic!("no probability")
        };
        // |00> read as 01: the second qubit flips (0.1), the first does not.
        let expected = 0.9 * 0.1;
        let from_dist = dist.iter().find(|&&(k, _)| k == 1).map_or(0.0, |&(_, p)| p);
        assert!((from_dist - expected).abs() < 1e-12, "{:?}", dist);
        assert!((p - expected).abs() < 1e-12, "{:?}: PROB {} != {}", method, p, expected);
    }
}

/// QMEAS reports its outcome through the readout error; the register
/// collapses to the true outcome. Readout error used to apply only to
/// QOBSERVE.
#[test]
fn qubit_measurements_include_readout_error() {
    // Every 0 reads as 1; a 1 always reads correctly.
    let noise = Arc::new(SuperconductingNoise {
        readout_error: (1.0, 0.0),
        thermal_population: 0.0,
        ..SuperconductingNoise::default()
    });
    for method in [NoiseMethod::DensityMatrix, NoiseMethod::Trajectory] {
        let mut backend = SimulationBackend::new();
        backend.set_noise_model(Some(noise.clone()), method);
        for dist in [DistId::Zero, DistId::Uniform] {
            let (h, _) = backend.prep(dist, 1, false).unwrap();
            let (post, meas) = backend.measure_qubit(h, 0).unwrap();
            assert_eq!(meas.outcome, 1, "{:?} {:?}", method, dist);
            let probs = backend.diagonal_probabilities(post).unwrap();
            assert!(probs.iter().any(|p| (p - 1.0).abs() < 1e-12), "collapsed: {:?}", probs);
        }
    }

    // A 10% 0->1 error on |0>: about one read in ten is wrong.
    let noise = Arc::new(SuperconductingNoise {
        readout_error: (0.1, 0.0),
        thermal_population: 0.0,
        ..SuperconductingNoise::default()
    });
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(7);
    backend.set_noise_model(Some(noise), NoiseMethod::Trajectory);
    let ones: u32 = (0..4000)
        .map(|_| {
            let (h, _) = backend.prep(DistId::Zero, 1, false).unwrap();
            let (post, meas) = backend.measure_qubit(h, 0).unwrap();
            assert!((backend.diagonal_probabilities(post).unwrap()[0] - 1.0).abs() < 1e-12);
            backend.release(post);
            meas.outcome as u32
        })
        .sum();
    assert!((300..500).contains(&ones), "{} of 4000 read as 1", ones);
}
