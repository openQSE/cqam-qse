//! The key compiled circuits are cached by ([`ProgramKey`]): the input
//! `MicroProgram` itself, its wire count and every op with all of its
//! parameter values, bit for bit, and what the passes read from the
//! device's calibration ([`calibration_bits`]). A hit compares the whole
//! key, so it returns a circuit compiled from an identical program with
//! the same calibration, never one whose hash merely collides. The cache
//! is a [`cqam_core::lru::Lru`].
//!
//! The op cache ([`OpCache`]) holds what compiling one op gives: its
//! standard-gate decomposition, and the native circuit of a program of
//! that op alone (the predicted monitor's).

use std::hash::Hash;
use std::sync::{Mutex, MutexGuard};

use cqam_core::circuit_ir::{MicroProgram, Op};
use cqam_core::lru::{CacheLimits, CacheStats, ExactKey, Lru, MIB};
use cqam_core::native_ir::{self, Circuit};
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph};

use crate::error::MicroError;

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

/// The bytes a compiled circuit holds, for a cache's byte limit.
pub(crate) fn circuit_size(circuit: &Circuit) -> usize {
    size_of::<Circuit>()
        + circuit.ops.len() * size_of::<native_ir::Op>()
        + circuit.qubit_map.len() * size_of::<native_ir::PhysicalQubit>()
}

/// The op cache's limits: 256 entries in 64 MiB.
pub const OP_CACHE: CacheLimits = CacheLimits::new(256, 64 * MIB);

/// What compiling one op gave, by the op: its standard-gate decomposition
/// (an expensive one, a unitary's synthesis or a large permutation's, is
/// then done once for programs that differ elsewhere), and the native
/// circuit of a program of that op alone (the predicted monitor compiles
/// each op so, and its circuits would otherwise crowd programs out of the
/// circuit cache). Shared by a pipeline's clones. It is not locked while
/// compiling: a compile looks its decompositions up in it.
pub struct OpCache(Mutex<Lru<ExactKey, OpEntry>>);

/// An entry of the op cache. A key's first byte says which kind it holds.
#[derive(Clone)]
enum OpEntry {
    Gates(Vec<Op>),
    Circuit(Circuit),
}

impl OpCache {
    /// An empty cache, bounded by `limits` ([`OP_CACHE`] by default).
    pub fn new(limits: CacheLimits) -> Self {
        Self(Mutex::new(Lru::new(limits)))
    }

    /// Bound the cache by `limits` from now on ([`CacheLimits::OFF`]:
    /// compile every op anew).
    pub fn set_limits(&self, limits: CacheLimits) {
        self.lock().set_limits(limits);
    }

    /// The cache's limits.
    pub fn limits(&self) -> CacheLimits {
        self.lock().limits()
    }

    /// What the cache did.
    pub fn stats(&self) -> CacheStats {
        self.lock().stats()
    }

    /// The decomposition of `op`, offered `ancillas` (as their wires; an
    /// op that is offered none, `None`): the one kept, or `decompose()`'s,
    /// which is kept if it succeeds.
    pub(crate) fn gates(
        &self,
        op: &Op,
        ancillas: Option<[Option<u32>; 2]>,
        decompose: impl FnOnce() -> Result<Vec<Op>, MicroError>,
    ) -> Result<Vec<Op>, MicroError> {
        let key = ExactKey::of(|e| {
            0u8.hash(e);
            op.encode(e);
            ancillas.hash(e);
        });
        if let Some(OpEntry::Gates(gates)) = self.lock().get(&key) {
            return Ok(gates.clone());
        }
        let gates = decompose()?;
        let size = key.size() + gates.len() * size_of::<Op>();
        self.lock().insert(key, OpEntry::Gates(gates.clone()), size);
        Ok(gates)
    }

    /// The native circuit of `program`, one op on its own, compiled with
    /// `calibration` (its [`calibration_bits`]): the one kept, or
    /// `compile()`'s, which is kept if it succeeds.
    pub(crate) fn circuit(
        &self,
        program: &MicroProgram,
        calibration: Option<&[u64]>,
        compile: impl FnOnce() -> Result<Circuit, MicroError>,
    ) -> Result<Circuit, MicroError> {
        let key = ExactKey::of(|e| {
            1u8.hash(e);
            program.encode(e);
            calibration.hash(e);
        });
        if let Some(OpEntry::Circuit(circuit)) = self.lock().get(&key) {
            return Ok(circuit.clone());
        }
        let circuit = compile()?;
        let size = key.size() + circuit_size(&circuit);
        self.lock().insert(key, OpEntry::Circuit(circuit.clone()), size);
        Ok(circuit)
    }

    /// The entries. A panic elsewhere leaves them consistent: every change
    /// is a single call.
    fn lock(&self) -> MutexGuard<'_, Lru<ExactKey, OpEntry>> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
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
