//! The trajectory noise method's jump record: which Kraus branches are
//! quantum jumps, and how the count follows a register.

use std::sync::Arc;

use cqam_core::circuit_ir::Gate1q;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::quantum_backend::{KernelParams, QRegHandle, QuantumBackend, RegisterOp};
use cqam_engine::prim::is_jump;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::complex::C64;
use cqam_sim::noise::channels;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};

const IDENTITY: [C64; 4] = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];

/// Which of a channel's Kraus operators are jumps.
fn jumps(kraus: &[[C64; 4]]) -> Vec<bool> {
    kraus.iter().map(|k| is_jump(k)).collect()
}

#[test]
fn a_jump_is_a_branch_that_flips_dephases_or_projects() {
    // Pauli channels: the identity branch is the only no-jump one.
    assert_eq!(jumps(&channels::depolarizing_single(0.1)), [false, true, true, true]);
    assert_eq!(jumps(&channels::bit_flip(0.1)), [false, true]);
    // Decay and dephasing: the branch in which nothing is lost or learnt.
    assert_eq!(jumps(&channels::amplitude_damping(0.3)), [false, true]);
    assert_eq!(jumps(&channels::phase_damping(0.3)), [false, true]);
    // Complete decay: even "no photon" projects the qubit onto |0>.
    assert_eq!(jumps(&channels::amplitude_damping(1.0)), [true, true]);
    // Generalized amplitude damping has a no-jump branch per thermal
    // branch, so "every branch but the first" would count the thermal
    // one as an error.
    let thermal = channels::thermal_relaxation(50e-6, 70e-6, 1e-6, 0.01);
    assert_eq!(jumps(&thermal).iter().filter(|&&j| !j).count(), 2, "{:?}", jumps(&thermal));
    // Two-qubit depolarizing: the identity, then 15 Paulis.
    let two = channels::depolarizing_two_qubit(0.1);
    let two: Vec<bool> = two.iter().map(|k| is_jump(k)).collect();
    assert_eq!(two.iter().filter(|&&j| !j).count(), 1);
    assert!(!two[0]);
}

/// Strong depolarizing noise on gates and none at preparation.
fn noisy(method: NoiseMethod) -> SimulationBackend {
    let noise = SuperconductingNoise {
        single_gate_error: 0.75,
        two_gate_error: 0.5,
        thermal_population: 0.0,
        ..SuperconductingNoise::default()
    };
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(3);
    backend.set_noise_model(Some(Arc::new(noise)), method);
    backend
}

/// A one-qubit register after `gates` identity gates, and its record.
fn after_gates(backend: &mut SimulationBackend, gates: usize) -> (QRegHandle, Option<u64>) {
    let (mut h, mut result) = backend.prep(DistId::Zero, 1, false).unwrap();
    assert_eq!(result.jumps.map(|_| 0), result.jumps, "no prep noise");
    for _ in 0..gates {
        let (next, r) = backend.apply_single_gate(h, 0, &IDENTITY).unwrap();
        // The record only grows.
        assert!(r.jumps >= result.jumps, "{:?} after {:?}", r.jumps, result.jumps);
        backend.release(h);
        (h, result) = (next, r);
    }
    (h, result.jumps)
}

#[test]
fn a_trajectory_counts_its_jumps_since_preparation() {
    let mut b = noisy(NoiseMethod::Trajectory);
    let (h, record) = after_gates(&mut b, 0);
    assert_eq!(record, Some(0));
    b.release(h);
    // Each gate jumps with probability 3/4 (a Pauli of depolarizing 0.75):
    // 30 gates without a jump would have probability 4^-30.
    let (h, record) = after_gates(&mut b, 30);
    assert!(record.unwrap() > 0, "{:?}", record);
    // The state is still pure: its purity says nothing.
    assert!(b.is_pure(h).unwrap());
    assert_eq!(b.purity(h).unwrap(), 1.0);
}

#[test]
fn there_is_no_record_without_sampled_trajectories() {
    let (_, record) = after_gates(&mut noisy(NoiseMethod::DensityMatrix), 3);
    assert_eq!(record, None, "the density matrix's purity is the monitor");
    let mut noiseless = SimulationBackend::new();
    let (_, result) = noiseless.prep(DistId::Zero, 1, false).unwrap();
    assert_eq!(result.jumps, None);
}

#[test]
fn the_record_follows_the_register() {
    let mut b = noisy(NoiseMethod::Trajectory);
    let (a, ja) = after_gates(&mut b, 10);
    let (c, jc) = after_gates(&mut b, 10);
    let (ja, jc) = (ja.unwrap(), jc.unwrap());

    // A noiseless kernel keeps it; so do a copy and a measurement.
    let theta = KernelParams::Float { param0: 0.0, param1: 0.0 };
    let (a, r) = b.apply_kernel(a, KernelId::Rotate, &theta).unwrap();
    assert_eq!(r.jumps, Some(ja));
    let copy = b.clone_state(a).unwrap();
    let (_, r) = b.apply_kernel(copy, KernelId::Rotate, &theta).unwrap();
    assert_eq!(r.jumps, Some(ja));
    let (a, m) = b.measure_qubit(a, 0).unwrap();
    assert_eq!(m.jumps, Some(ja));

    // qtensor adds the sources' records; qptrace keeps its source's.
    let (t, r) = b.tensor_product(a, c).unwrap();
    assert_eq!(r.jumps, Some(ja + jc));
    let (_, r) = b.partial_trace(t, 1).unwrap();
    assert_eq!(r.jumps, Some(ja + jc));
}

#[test]
fn in_place_operations_add_their_jumps() {
    let mut b = noisy(NoiseMethod::Trajectory);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let ops: Vec<RegisterOp<'_>> =
        (0..30).map(|_| RegisterOp::SingleGate { qubit: 0, gate: Gate1q::H }).collect();
    let first = b.apply_in_place(h, &ops).unwrap().jumps.unwrap();
    assert!(first > 0);
    let second = b.apply_in_place(h, &ops).unwrap().jumps.unwrap();
    assert!(second > first, "{} then {}", first, second);
}
