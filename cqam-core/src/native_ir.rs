//! Native (hardware-resolved) circuit IR for the QPU pipeline.
//!
//! Types in this module represent quantum operations after decomposition
//! and routing -- they reference physical qubits and modality-specific gates.
//! Produced by `cqam-micro`'s synthesis pipeline, consumed by `QpuBackend`.

use crate::complex::C64;
use std::hash::{Hash, Hasher};

// =============================================================================
// Physical qubit
// =============================================================================

/// A physical qubit index on the target device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalQubit(pub u32);

// =============================================================================
// Native gate enums
// =============================================================================

/// Native single-qubit gate on a specific hardware modality.
#[derive(Debug, Clone)]
pub enum NativeGate1 {
    /// sqrt(X) gate -- native on superconducting.
    Sx,
    /// Pauli-X gate -- native on superconducting.
    X,
    /// Virtual Z-rotation -- native on superconducting.
    Rz(f64),
    /// Identity (delay/idle).
    Id,
}

/// Native two-qubit gate on a specific hardware modality.
#[derive(Debug, Clone)]
pub enum NativeGate2 {
    /// CNOT / CX gate -- native on superconducting.
    Cx,
}

impl NativeGate1 {
    /// The gate's 2x2 matrix, row-major: SX is (1/2) [[1+i, 1-i], [1-i, 1+i]]
    /// and Rz(θ) is exp(-i θ Z / 2), as [`crate::circuit_ir::Gate1q`]'s.
    #[rustfmt::skip]
    pub fn matrix(&self) -> [C64; 4] {
        let (o, l) = (C64::ZERO, C64::ONE);
        match self {
            NativeGate1::Sx => {
                let (p, m) = (C64(0.5, 0.5), C64(0.5, -0.5));
                [p, m, m, p]
            }
            NativeGate1::X => [o, l, l, o],
            NativeGate1::Rz(theta) => {
                [C64::exp_i(-theta / 2.0), o, o, C64::exp_i(theta / 2.0)]
            }
            NativeGate1::Id => [l, o, o, l],
        }
    }
}

impl NativeGate2 {
    /// The gate's 4x4 matrix, row-major over |ab>, `a` being the first qubit
    /// (CX's control).
    pub fn matrix(&self) -> [C64; 16] {
        match self {
            NativeGate2::Cx => crate::circuit_ir::Gate2q::Cx.matrix(),
        }
    }
}

/// A gate set that circuits are lowered to.
///
/// `{SX, X, Rz, CX}` is the only one, and the gates of [`NativeGate1`] and
/// [`NativeGate2`]. Backends whose hardware runs other gates translate
/// from it: IonQ submits it as its QIS gate set, and IQM rewrites it as
/// PRX and CZ. A gate set of its own for such a target, with its gates
/// here and a lowering in `cqam-micro`, would let the optimizer work on
/// the gates the hardware runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeGateSet {
    /// `{SX, X, Rz, CX}`, the gates of IBM's superconducting devices.
    Superconducting,
}

// =============================================================================
// Operation wrapper structs (verb-oriented, mirror circuit_ir convention)
// =============================================================================

/// Apply a native single-qubit gate to a physical qubit.
#[derive(Debug, Clone)]
pub struct ApplyGate1q {
    pub qubit: PhysicalQubit,
    pub gate: NativeGate1,
}

/// Apply a native two-qubit gate to a physical qubit pair.
#[derive(Debug, Clone)]
pub struct ApplyGate2q {
    pub qubit_a: PhysicalQubit,
    pub qubit_b: PhysicalQubit,
    pub gate: NativeGate2,
}

/// Measure a physical qubit into a classical bit.
#[derive(Debug, Clone)]
pub struct Observe {
    pub qubit: PhysicalQubit,
    pub clbit: u32,
}

/// Reset a physical qubit to |0>.
#[derive(Debug, Clone)]
pub struct QubitReset {
    pub qubit: PhysicalQubit,
}

/// Synchronization barrier on a set of physical qubits.
#[derive(Debug, Clone)]
pub struct Barrier {
    pub qubits: Vec<PhysicalQubit>,
}

// =============================================================================
// Op enum
// =============================================================================

/// A native operation on physical qubits.
#[derive(Debug, Clone)]
pub enum Op {
    Gate1q(ApplyGate1q),
    Gate2q(ApplyGate2q),
    Measure(Observe),
    Reset(QubitReset),
    Barrier(Barrier),
}

// =============================================================================
// Circuit container
// =============================================================================

/// A fully resolved circuit ready for hardware submission.
#[derive(Debug, Clone)]
pub struct Circuit {
    /// Physical qubit count.
    pub num_physical_qubits: u32,
    /// Virtual -> physical qubit mapping.
    pub qubit_map: Vec<PhysicalQubit>,
    /// Ops in the native gate set, fully parameterized.
    pub ops: Vec<Op>,
    /// Circuit depth (for metrics).
    pub depth: u32,
    /// SWAP overhead (number of inserted routing SWAPs).
    pub swap_count: u32,
}

impl Circuit {
    /// Write the circuit to `h`: every field, angles bit for bit. Equal
    /// writes mean equal circuits, so a [`crate::lru::Encoder`] makes a
    /// cache key of them.
    pub fn encode<H: Hasher>(&self, h: &mut H) {
        self.num_physical_qubits.hash(h);
        self.qubit_map.hash(h);
        self.depth.hash(h);
        self.swap_count.hash(h);
        self.ops.len().hash(h);
        for op in &self.ops {
            match op {
                Op::Gate1q(g) => {
                    0u8.hash(h);
                    g.qubit.hash(h);
                    match g.gate {
                        NativeGate1::Sx => 0u8.hash(h),
                        NativeGate1::X => 1u8.hash(h),
                        NativeGate1::Rz(theta) => {
                            2u8.hash(h);
                            theta.to_bits().hash(h);
                        }
                        NativeGate1::Id => 3u8.hash(h),
                    }
                }
                Op::Gate2q(g) => {
                    1u8.hash(h);
                    g.qubit_a.hash(h);
                    g.qubit_b.hash(h);
                    match g.gate {
                        NativeGate2::Cx => 0u8.hash(h),
                    }
                }
                Op::Measure(m) => {
                    2u8.hash(h);
                    m.qubit.hash(h);
                    m.clbit.hash(h);
                }
                Op::Reset(r) => {
                    3u8.hash(h);
                    r.qubit.hash(h);
                }
                Op::Barrier(b) => {
                    4u8.hash(h);
                    b.qubits.hash(h);
                }
            }
        }
    }

    /// Create a new empty native circuit.
    pub fn new(num_physical_qubits: u32) -> Self {
        Self {
            num_physical_qubits,
            qubit_map: Vec::new(),
            ops: Vec::new(),
            depth: 0,
            swap_count: 0,
        }
    }

    /// Number of operations in the circuit.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the circuit is empty.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Count of single-qubit gates.
    pub fn gate1q_count(&self) -> usize {
        self.ops.iter().filter(|op| matches!(op, Op::Gate1q(_))).count()
    }

    /// Count of two-qubit gates.
    pub fn gate2q_count(&self) -> usize {
        self.ops.iter().filter(|op| matches!(op, Op::Gate2q(_))).count()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_circuit_construction() {
        let c = Circuit::new(5);
        assert_eq!(c.num_physical_qubits, 5);
        assert!(c.is_empty());
        assert_eq!(c.len(), 0);
        assert_eq!(c.depth, 0);
        assert_eq!(c.swap_count, 0);
    }

    #[test]
    fn test_physical_qubit_equality() {
        assert_eq!(PhysicalQubit(3), PhysicalQubit(3));
        assert_ne!(PhysicalQubit(3), PhysicalQubit(4));
    }

    #[test]
    fn test_circuit_gate_counts() {
        let mut c = Circuit::new(3);
        c.ops.push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::Sx }));
        c.ops
            .push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(1), gate: NativeGate1::Rz(1.57) }));
        c.ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(1),
            gate: NativeGate2::Cx,
        }));
        c.ops.push(Op::Measure(Observe { qubit: PhysicalQubit(0), clbit: 0 }));
        assert_eq!(c.len(), 4);
        assert_eq!(c.gate1q_count(), 2);
        assert_eq!(c.gate2q_count(), 1);
    }
}
