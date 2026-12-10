//! The key compiled circuits are cached by ([`ProgramKey`]): the input
//! `MicroProgram` itself, its wire count and every op with all of its
//! parameter values, bit for bit, and what the passes read from the
//! device's calibration ([`calibration_bits`]). A hit compares the whole
//! key, so it returns a circuit compiled from an identical program with
//! the same calibration, never one whose hash merely collides. The cache
//! is a [`cqam_core::lru::Lru`].

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use cqam_core::circuit_ir::{Gate1q, Gate2q, MicroProgram, Op, Param};
use cqam_core::complex::C64;
use cqam_core::quantum_backend::KernelParams;
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph};

/// A program as the cache sees it: its encoding (the wire count and every
/// op with its parameter values, bit for bit) and a hash of the encoding,
/// compared first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramKey {
    hash: u64,
    bytes: Vec<u8>,
}

impl ProgramKey {
    /// The bytes the key holds, for the cache's byte limit.
    pub fn size(&self) -> usize {
        size_of::<Self>() + self.bytes.len()
    }
}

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
/// [`calibration_bits`]): the program's wire count and every op with all
/// of its parameter values, and the calibration, encoded bit for bit,
/// and a hash of that encoding.
pub fn program_key(program: &MicroProgram, calibration: Option<&[u64]>) -> ProgramKey {
    let mut record = Recorder(Vec::new());
    program.num_wires.hash(&mut record);
    program.ops.len().hash(&mut record);
    for op in &program.ops {
        hash_op(op, &mut record);
    }
    calibration.hash(&mut record);
    let mut h = DefaultHasher::new();
    record.0.hash(&mut h);
    ProgramKey { hash: h.finish(), bytes: record.0 }
}

/// A `Hasher` that keeps every byte written to it: feeding it a program
/// through `Hash` encodes the program.
struct Recorder(Vec<u8>);

impl Hasher for Recorder {
    fn write(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn finish(&self) -> u64 {
        unreachable!("a Recorder encodes; it does not hash")
    }
}

fn hash_c64<H: Hasher>(c: &C64, h: &mut H) {
    c.0.to_bits().hash(h);
    c.1.to_bits().hash(h);
}

fn hash_param<H: Hasher>(p: &Param, h: &mut H) {
    match p {
        Param::Resolved(v) => {
            0u8.hash(h);
            v.to_bits().hash(h);
        }
        Param::Symbolic { name, tier } => {
            1u8.hash(h);
            name.hash(h);
            tier.hash(h);
        }
    }
}

fn hash_kernel_params<H: Hasher>(p: &KernelParams, h: &mut H) {
    match p {
        KernelParams::Int { param0, param1, param2, cmem_data } => {
            0u8.hash(h);
            param0.hash(h);
            param1.hash(h);
            param2.hash(h);
            cmem_data.hash(h);
        }
        KernelParams::Float { param0, param1 } => {
            1u8.hash(h);
            param0.to_bits().hash(h);
            param1.to_bits().hash(h);
        }
        KernelParams::Complex { param0, param1 } => {
            2u8.hash(h);
            hash_c64(param0, h);
            hash_c64(param1, h);
        }
    }
}

fn hash_gate1q<H: Hasher>(g: &Gate1q, h: &mut H) {
    std::mem::discriminant(g).hash(h);
    match g {
        Gate1q::Rx(p) | Gate1q::Ry(p) | Gate1q::Rz(p) => hash_param(p, h),
        Gate1q::U3(a, b, c) => {
            hash_param(a, h);
            hash_param(b, h);
            hash_param(c, h);
        }
        Gate1q::Custom(m) => m.iter().for_each(|c| hash_c64(c, h)),
        _ => {}
    }
}

fn hash_gate2q<H: Hasher>(g: &Gate2q, h: &mut H) {
    std::mem::discriminant(g).hash(h);
    if let Gate2q::Custom(m) = g {
        m.iter().for_each(|c| hash_c64(c, h));
    }
}

fn hash_op<H: Hasher>(op: &Op, h: &mut H) {
    std::mem::discriminant(op).hash(h);
    match op {
        Op::Prep(p) => {
            p.wires.hash(h);
            (p.dist as u8).hash(h);
        }
        Op::Kernel(k) => {
            k.wires.hash(h);
            (k.kernel as u8).hash(h);
            hash_kernel_params(&k.params, h);
        }
        Op::Gate1q(g) => {
            g.wire.hash(h);
            hash_gate1q(&g.gate, h);
        }
        Op::Gate2q(g) => {
            g.wire_a.hash(h);
            g.wire_b.hash(h);
            hash_gate2q(&g.gate, h);
        }
        Op::CustomUnitary { wires, matrix } => {
            wires.hash(h);
            matrix.len().hash(h);
            matrix.iter().for_each(|c| hash_c64(c, h));
        }
        Op::Measure(o) => {
            o.wires.hash(h);
            (o.mode as u8).hash(h);
            o.ctx0.hash(h);
            o.ctx1.hash(h);
        }
        Op::Barrier(b) => b.wires.hash(h),
        Op::MeasQubit { wire } => wire.hash(h),
        Op::Reset(r) => r.wire.hash(h),
        Op::GlobalPhase(phi) => phi.to_bits().hash(h),
        Op::Conditioned(c) => {
            c.control.hash(h);
            c.nth.hash(h);
            c.target.hash(h);
            hash_gate1q(&c.gate, h);
        }
        Op::PrepProduct(pp) => {
            pp.wires.hash(h);
            pp.amplitudes.len().hash(h);
            for (a, b) in &pp.amplitudes {
                hash_c64(a, h);
                hash_c64(b, h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{ApplyGate1q as CApplyGate1q, QWire};

    fn rz_program(angle: f64) -> MicroProgram {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(CApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rz(Param::Resolved(angle)),
        }));
        mp
    }

    /// Keys with equal hashes but different programs are not equal: a hit
    /// needs the same encoding, not only the same hash.
    #[test]
    fn test_a_hash_collision_is_not_equal() {
        let a = ProgramKey { hash: 7, bytes: vec![1, 2, 3] };
        let b = ProgramKey { hash: 7, bytes: vec![1, 2, 4] };
        assert_ne!(a, b);
        assert_eq!(a, a.clone());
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
