//! The key compiled circuits are cached by ([`ProgramKey`]): the input
//! `MicroProgram` itself, its wire count and every op with all of its
//! parameter values, bit for bit, and what the passes read from the
//! device's calibration ([`calibration_bits`]). A hit compares the whole
//! key, so it returns a circuit compiled from an identical program with
//! the same calibration, never one whose hash merely collides. The cache
//! is a [`cqam_core::lru::Lru`].

use std::hash::Hash;

use cqam_core::circuit_ir::MicroProgram;
use cqam_core::lru::ExactKey;
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph};

/// A program as the cache sees it: its encoding, with the calibration's,
/// compared in full.
pub type ProgramKey = ExactKey;

/// What the passes read from `calibration`, bit for bit: routing's
/// two-qubit error on each edge of the device (see the router), in the
/// graph's order; `None` without calibration. A pass that reads more must
/// add it here, or a cached circuit could outlive the calibration it was
/// compiled for.
pub fn calibration_bits(
    connectivity: &ConnectivityGraph,
    calibration: Option<&dyn CalibrationData>,
) -> Option<Vec<u64>> {
    let size = connectivity.num_qubits;
    calibration.map(|calibration| {
        connectivity
            .edges()
            .iter()
            .filter(|&&(a, b)| a != b && b < size)
            .map(|&(a, b)| calibration.two_gate_error(a, b).to_bits())
            .collect()
    })
}

/// The key of a program compiled with `calibration` (its
/// [`calibration_bits`]): the program ([`MicroProgram::encode`]) and the
/// calibration, bit for bit.
pub fn program_key(program: &MicroProgram, calibration: Option<&[u64]>) -> ProgramKey {
    ExactKey::of(|e| {
        program.encode(e);
        calibration.hash(e);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{ApplyGate1q as CApplyGate1q, Gate1q, Op, Param, QWire};

    fn rz_program(angle: f64) -> MicroProgram {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(CApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rz(Param::Resolved(angle)),
        }));
        mp
    }

    #[test]
    fn test_program_key_depends_on_parameter_values() {
        assert_eq!(program_key(&rz_program(1.0), None), program_key(&rz_program(1.0), None));
        assert_ne!(program_key(&rz_program(1.0), None), program_key(&rz_program(2.0), None));
    }

    #[test]
    fn test_program_key_depends_on_the_calibration() {
        let program = rz_program(1.0);
        let key = |bits: Option<&[u64]>| program_key(&program, bits);
        assert_eq!(key(Some(&[1, 2])), key(Some(&[1, 2])));
        assert_ne!(key(Some(&[1, 2])), key(Some(&[1, 3])));
        assert_ne!(key(None), key(Some(&[])));
    }
}
