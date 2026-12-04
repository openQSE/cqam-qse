//! SimulationBackend::apply_in_place updates a register without copying it,
//! and agrees with the copying methods.

use cqam_core::complex::C64;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::quantum_backend::{KernelParams, QRegHandle, QuantumBackend, RegisterOp};
use cqam_sim::backend::SimulationBackend;

const H: [C64; 4] = {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [C64(s, 0.0), C64(s, 0.0), C64(s, 0.0), C64(-s, 0.0)]
};

#[rustfmt::skip]
const CNOT: [C64; 16] = {
    let (o, l) = (C64(0.0, 0.0), C64(1.0, 0.0));
    [l, o, o, o,
     o, l, o, o,
     o, o, o, l,
     o, o, l, o]
};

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
    for &op in &ops {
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
    let bad = KernelParams::Int { param0: 0, param1: 0, cmem_data: vec![] };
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
