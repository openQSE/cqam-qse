//! SimulationBackend::apply_in_place updates a register without copying it,
//! and agrees with the copying methods.

use cqam_core::circuit_ir::{Gate1q, Gate2q, Param};
use cqam_core::complex::C64;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::quantum_backend::{KernelParams, QRegHandle, QuantumBackend, RegisterOp};
use cqam_sim::backend::SimulationBackend;

const H: Gate1q = Gate1q::H;
const CNOT: Gate2q = Gate2q::Cx;

fn amplitudes(backend: &SimulationBackend, h: QRegHandle) -> Vec<C64> {
    (0..backend.dimension(h).unwrap()).map(|k| backend.amplitude(h, k).unwrap()).collect()
}

#[test]
fn in_place_matches_copying_application() {
    let theta = KernelParams::Float { param0: 0.3, param1: 0.0 };
    let ops = [
        RegisterOp::SingleGate { qubit: 0, gate: H },
        RegisterOp::TwoQubitGate { qubit_a: 0, qubit_b: 2, gate: CNOT },
        RegisterOp::Kernel { kernel: KernelId::Rotate, params: &theta },
        RegisterOp::Kernel { kernel: KernelId::Fourier, params: &theta },
    ];

    let mut copying = SimulationBackend::new();
    let (mut h, _) = copying.prep(DistId::Zero, 3, false).unwrap();
    for op in &ops {
        let (next, _) = copying.apply(h, op).unwrap();
        copying.release(h);
        h = next;
    }

    let mut in_place = SimulationBackend::new();
    let (g, _) = in_place.prep(DistId::Zero, 3, false).unwrap();
    let result = in_place.apply_in_place(g, &ops).unwrap();

    assert_eq!(result.num_qubits, 3);
    for (a, b) in amplitudes(&copying, h).iter().zip(amplitudes(&in_place, g)) {
        assert!(a.approx_eq(b, 1e-12), "{:?} != {:?}", a, b);
    }
}

#[test]
fn a_failing_op_keeps_the_ops_before_it() {
    let bad = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Zero, 2, false).unwrap();
    let ops = [
        RegisterOp::SingleGate { qubit: 1, gate: H },
        // Rotate takes no integer parameters: an error.
        RegisterOp::Kernel { kernel: KernelId::Rotate, params: &bad },
        RegisterOp::SingleGate { qubit: 0, gate: H },
    ];
    assert!(backend.apply_in_place(h, &ops).is_err());
    // |0> (|0> + |1>) / sqrt(2): only the first gate ran.
    let probs = backend.diagonal_probabilities(h).unwrap();
    assert!((probs[0] - 0.5).abs() < 1e-12 && (probs[1] - 0.5).abs() < 1e-12, "{:?}", probs);
}

#[test]
fn replace_state_moves_the_state_and_frees_the_source() {
    let mut backend = SimulationBackend::new();
    let (zero, _) = backend.prep(DistId::Zero, 1, false).unwrap();
    let (uniform, _) = backend.prep(DistId::Uniform, 1, false).unwrap();
    backend.replace_state(zero, uniform).unwrap();
    assert!((backend.diagonal_probabilities(zero).unwrap()[1] - 0.5).abs() < 1e-12);
    assert!(backend.num_qubits(uniform).is_err());
}

/// Tr(rho^2) from the matrix elements, independently of the backend's cache.
fn purity_from_elements(backend: &SimulationBackend, h: QRegHandle) -> f64 {
    let dim = backend.dimension(h).unwrap();
    (0..dim)
        .flat_map(|i| (0..dim).map(move |j| (i, j)))
        .map(|(i, j)| backend.get_element(h, i, j).unwrap().norm_sq())
        .sum()
}

fn mixed_register(backend: &mut SimulationBackend) -> QRegHandle {
    // 3/4 |00><00| + 1/4 |++><++|
    let zero = [C64(1.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0)];
    let plus = [C64(0.5, 0.0); 4];
    backend.prep_mixed(&[(0.75, &zero), (0.25, &plus)]).unwrap().0
}

#[test]
fn purity_is_carried_through_unitaries_and_recomputed_after_noise() {
    use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
    use std::sync::Arc;

    let rotate = KernelParams::Float { param0: 0.7, param1: 0.0 };
    let empty = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
    let ops = [
        RegisterOp::SingleGate { qubit: 0, gate: H },
        RegisterOp::TwoQubitGate { qubit_a: 0, qubit_b: 1, gate: CNOT },
        RegisterOp::Kernel { kernel: KernelId::Rotate, params: &rotate },
    ];
    for noisy in [false, true] {
        let mut backend = SimulationBackend::new();
        if noisy {
            backend.set_noise_model(
                Some(Arc::new(SuperconductingNoise::default())),
                NoiseMethod::DensityMatrix,
            );
        }
        let h = mixed_register(&mut backend);
        for op in &ops {
            let result = backend.apply_in_place(h, std::slice::from_ref(op)).unwrap();
            let exact = purity_from_elements(&backend, h);
            assert!((result.purity - exact).abs() < 1e-12, "noisy {}: {:?}", noisy, op);
            assert!((backend.purity(h).unwrap() - exact).abs() < 1e-12);
            let (copy, result) = backend.apply(h, op).unwrap();
            assert!((result.purity - purity_from_elements(&backend, copy)).abs() < 1e-12);
        }
        if !noisy {
            // INIT discards the input: the result is pure.
            let init = RegisterOp::Kernel { kernel: KernelId::Init, params: &empty };
            assert!((backend.apply_in_place(h, &[init]).unwrap().purity - 1.0).abs() < 1e-12);
            assert!((purity_from_elements(&backend, h) - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn teleportation_noise_invalidates_the_cached_purity() {
    use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
    use std::sync::Arc;

    let mut backend = SimulationBackend::new();
    backend.set_noise_model(
        Some(Arc::new(SuperconductingNoise::default())),
        NoiseMethod::DensityMatrix,
    );
    let h = mixed_register(&mut backend);
    let before = backend.purity(h).unwrap();
    backend.apply_teleportation_noise(h).unwrap();
    let exact = purity_from_elements(&backend, h);
    assert!(exact < before);
    assert!((backend.purity(h).unwrap() - exact).abs() < 1e-12);
}

#[test]
fn structured_gates_match_their_matrices() {
    let gates =
        [Gate1q::H, Gate1q::S, Gate1q::Ry(Param::Resolved(0.4)), Gate1q::Rz(Param::Resolved(1.2))];
    let mut structured = SimulationBackend::new();
    let mut dense = SimulationBackend::new();
    let (s, _) = structured.prep(DistId::Uniform, 2, false).unwrap();
    let (d, _) = dense.prep(DistId::Uniform, 2, false).unwrap();
    for gate in gates {
        structured
            .apply_in_place(s, &[RegisterOp::SingleGate { qubit: 1, gate: gate.clone() }])
            .unwrap();
        let (next, _) = dense.apply_single_gate(d, 1, &gate.matrix().unwrap()).unwrap();
        dense.replace_state(d, next).unwrap();
    }
    structured
        .apply_in_place(s, &[RegisterOp::TwoQubitGate { qubit_a: 1, qubit_b: 0, gate: Gate2q::Cz }])
        .unwrap();
    let (next, _) = dense.apply_two_qubit_gate(d, 1, 0, &Gate2q::Cz.matrix()).unwrap();
    dense.replace_state(d, next).unwrap();
    for (a, b) in amplitudes(&structured, s).iter().zip(amplitudes(&dense, d)) {
        assert!(a.approx_eq(b, 1e-12), "{:?} != {:?}", a, b);
    }
}
