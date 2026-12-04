//! Ranged state reads agree with the per-element ones and check bounds.

use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::quantum_backend::{KernelParams, QRegHandle, QuantumBackend};
use cqam_sim::backend::SimulationBackend;

/// A pure 3-qubit state with distinct amplitudes, and its density matrix.
fn states(backend: &mut SimulationBackend) -> [QRegHandle; 2] {
    let params = KernelParams::Float { param0: 0.7, param1: 0.0 };
    let (h, _) = backend.prep(DistId::Uniform, 3, false).unwrap();
    let (pure, _) = backend.apply_kernel(h, KernelId::Rotate, &params).unwrap();
    let (h, _) = backend.prep(DistId::Uniform, 3, true).unwrap();
    let (mixed, _) = backend.apply_kernel(h, KernelId::Rotate, &params).unwrap();
    [pure, mixed]
}

#[test]
fn ranged_reads_match_single_reads() {
    let mut backend = SimulationBackend::new();
    for h in states(&mut backend) {
        let probs = backend.diagonal_probabilities(h).unwrap();
        assert_eq!(backend.probabilities_in(h, 2..6).unwrap(), &probs[2..6]);
        let amps: Vec<_> = (1..7).map(|k| backend.amplitude(h, k).unwrap()).collect();
        assert_eq!(backend.amplitudes_in(h, 1..7).unwrap(), amps);
        for row in 0..8 {
            let elements: Vec<_> =
                (0..8).map(|c| backend.get_element(h, row, c).unwrap()).collect();
            assert_eq!(backend.row_elements(h, row, 0..8).unwrap(), elements);
        }
        assert!(backend.probabilities_in(h, 8..8).unwrap().is_empty());
    }
}

/// A handle the backend does not hold is an `UnknownHandle` error naming it:
/// one never allocated, and one already consumed.
#[test]
fn unknown_handles_are_named() {
    let mut backend = SimulationBackend::new();
    let [a, b] = states(&mut backend);
    let unknown = |r: Result<(), CqamError>, h: QRegHandle| matches!(r, Err(CqamError::UnknownHandle { handle }) if handle == h.0);
    let never = QRegHandle(9999);
    assert!(unknown(backend.num_qubits(never).map(|_| ()), never));
    assert!(unknown(backend.replace_state(never, a), never));
    backend.release(b);
    assert!(unknown(backend.num_qubits(b).map(|_| ()), b));
    assert!(unknown(backend.replace_state(a, b), b));
}

#[test]
fn reads_past_the_dimension_are_errors() {
    let mut backend = SimulationBackend::new();
    for h in states(&mut backend) {
        let out_of_range = |r: Result<_, CqamError>| {
            matches!(r, Err(CqamError::QuantumIndexOutOfRange { limit: 8, .. }))
        };
        // get_element(0, 8) used to return rho[1][0] for a density matrix.
        assert!(out_of_range(backend.get_element(h, 0, 8).map(|_| ())));
        assert!(out_of_range(backend.get_element(h, 8, 0).map(|_| ())));
        assert!(out_of_range(backend.amplitude(h, 8).map(|_| ())));
        assert!(out_of_range(backend.probabilities_in(h, 4..9).map(|_| ())));
        assert!(out_of_range(backend.amplitudes_in(h, 9..9).map(|_| ())));
        assert!(out_of_range(backend.row_elements(h, 8, 0..1).map(|_| ())));
        assert!(out_of_range(backend.row_elements(h, 0, 0..9).map(|_| ())));
    }
}
