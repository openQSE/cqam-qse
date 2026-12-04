//! High-level circuit IR for the QPU pipeline.
//!
//! Types in this module represent quantum operations before decomposition
//! into hardware-native gates. They are produced by `CircuitBackend` during
//! eager buffering and consumed by `cqam-micro`'s synthesis pipeline.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::complex::C64;
use crate::instruction::{DistId, KernelId, ObserveMode};
use crate::quantum_backend::{KernelParams, QRegHandle};

// =============================================================================
// Wire and parameter types
// =============================================================================

/// A logical qubit wire in the circuit IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QWire(pub u32);

/// When a symbolic parameter is resolved during compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingTier {
    /// Resolved during decomposition (before routing).
    Early,
    /// Resolved after routing but before optimization.
    Semi,
    /// Resolved at submission time (latest possible).
    Late,
}

/// A parameter that may be resolved immediately or bound later.
#[derive(Debug, Clone)]
pub enum Param {
    /// Resolved at buffer time.
    Resolved(f64),
    /// Symbolic placeholder resolved at a later pipeline stage.
    Symbolic { name: String, tier: Option<BindingTier> },
}

impl Param {
    /// Returns true if this parameter is resolved.
    pub fn is_resolved(&self) -> bool {
        matches!(self, Param::Resolved(_))
    }

    /// Returns the resolved value, or None if symbolic.
    pub fn value(&self) -> Option<f64> {
        match self {
            Param::Resolved(v) => Some(*v),
            Param::Symbolic { .. } => None,
        }
    }

    /// Returns the binding tier, or None if resolved or unspecified.
    pub fn tier(&self) -> Option<BindingTier> {
        match self {
            Param::Resolved(_) => None,
            Param::Symbolic { tier, .. } => *tier,
        }
    }
}

// =============================================================================
// Gate enums
// =============================================================================

/// Symbolic single-qubit gate types.
/// Terse names for well-known gates, descriptive for uncommon ones.
#[derive(Debug, Clone)]
pub enum Gate1q {
    H,
    X,
    Y,
    Z,
    S,
    Sdg,
    T,
    Tdg,
    Rx(Param),
    Ry(Param),
    Rz(Param),
    U3(Param, Param, Param),
    /// Explicit 2x2 matrix (fallback for non-standard gates).
    Custom(Box<[C64; 4]>),
}

/// Symbolic two-qubit gate types.
#[derive(Debug, Clone)]
pub enum Gate2q {
    Cx,
    Cz,
    Swap,
    EchoCrossResonance,
    /// Explicit 4x4 matrix (fallback for non-standard gates).
    Custom(Box<[C64; 16]>),
}

impl Gate1q {
    /// The gate's 2x2 matrix, row-major, or `None` while a parameter is
    /// symbolic. Rx, Ry and Rz are exp(-i * theta * P / 2) for P = X, Y, Z;
    /// U3 is OpenQASM's U(theta, phi, lambda).
    #[rustfmt::skip]
    pub fn matrix(&self) -> Option<[C64; 4]> {
        let (o, l) = (C64::ZERO, C64::ONE);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        Some(match self {
            Gate1q::H => [C64(h, 0.0), C64(h, 0.0), C64(h, 0.0), C64(-h, 0.0)],
            Gate1q::X => [o, l, l, o],
            Gate1q::Y => [o, C64(0.0, -1.0), C64::I, o],
            Gate1q::Z => [l, o, o, C64(-1.0, 0.0)],
            Gate1q::S => [l, o, o, C64::I],
            Gate1q::Sdg => [l, o, o, C64(0.0, -1.0)],
            Gate1q::T => [l, o, o, C64(h, h)],
            Gate1q::Tdg => [l, o, o, C64(h, -h)],
            Gate1q::Rx(theta) => {
                let (s, c) = (theta.value()? / 2.0).sin_cos();
                [C64(c, 0.0), C64(0.0, -s), C64(0.0, -s), C64(c, 0.0)]
            }
            Gate1q::Ry(theta) => {
                let (s, c) = (theta.value()? / 2.0).sin_cos();
                [C64(c, 0.0), C64(-s, 0.0), C64(s, 0.0), C64(c, 0.0)]
            }
            Gate1q::Rz(theta) => {
                let half = theta.value()? / 2.0;
                [C64::exp_i(-half), o, o, C64::exp_i(half)]
            }
            Gate1q::U3(theta, phi, lambda) => {
                let (s, c) = (theta.value()? / 2.0).sin_cos();
                let (phi, lambda) = (phi.value()?, lambda.value()?);
                [
                    C64(c, 0.0),                C64::exp_i(lambda) * -s,
                    C64::exp_i(phi) * s,        C64::exp_i(phi + lambda) * c,
                ]
            }
            Gate1q::Custom(m) => **m,
        })
    }

    /// [`Self::matrix`], or a `TypeMismatch` naming the gate while a
    /// parameter is symbolic.
    pub fn try_matrix(&self) -> Result<[C64; 4], crate::error::CqamError> {
        self.matrix().ok_or_else(|| crate::error::CqamError::TypeMismatch {
            instruction: "gate".to_string(),
            detail: format!("{:?} has an unresolved symbolic parameter", self),
        })
    }
}

impl Gate2q {
    /// The gate's 4x4 matrix, row-major over |ab>, `a` being the first
    /// qubit (the control of Cx and Cz). EchoCrossResonance is Qiskit's ECR.
    #[rustfmt::skip]
    pub fn matrix(&self) -> [C64; 16] {
        let (o, l) = (C64::ZERO, C64::ONE);
        match self {
            Gate2q::Cx => [
                l, o, o, o,
                o, l, o, o,
                o, o, o, l,
                o, o, l, o,
            ],
            Gate2q::Cz => [
                l, o, o, o,
                o, l, o, o,
                o, o, l, o,
                o, o, o, C64(-1.0, 0.0),
            ],
            Gate2q::Swap => [
                l, o, o, o,
                o, o, l, o,
                o, l, o, o,
                o, o, o, l,
            ],
            Gate2q::EchoCrossResonance => {
                let h = std::f64::consts::FRAC_1_SQRT_2;
                let (r, i) = (C64(h, 0.0), C64(0.0, h));
                [
                    o,  r,  o,  i,
                    r,  o,  -i, o,
                    o,  i,  o,  r,
                    -i, o,  r,  o,
                ]
            }
            Gate2q::Custom(m) => **m,
        }
    }
}

// =============================================================================
// Operation wrapper structs (verb-oriented)
// =============================================================================

/// Prepare wire(s) in a known state distribution.
#[derive(Debug, Clone)]
pub struct Prepare {
    pub wires: Vec<QWire>,
    pub dist: DistId,
}

/// Apply a named kernel to a contiguous wire group.
#[derive(Debug, Clone)]
pub struct ApplyKernel {
    pub wires: Vec<QWire>,
    pub kernel: KernelId,
    pub params: KernelParams,
}

/// Apply a single-qubit gate.
#[derive(Debug, Clone)]
pub struct ApplyGate1q {
    pub wire: QWire,
    pub gate: Gate1q,
}

/// Apply a two-qubit gate.
#[derive(Debug, Clone)]
pub struct ApplyGate2q {
    pub wire_a: QWire,
    pub wire_b: QWire,
    pub gate: Gate2q,
}

/// Observe (measure) wires.
#[derive(Debug, Clone)]
pub struct Observe {
    pub wires: Vec<QWire>,
    pub mode: ObserveMode,
    pub ctx0: usize,
    pub ctx1: usize,
}

/// Synchronization barrier.
#[derive(Debug, Clone)]
pub struct Barrier {
    pub wires: Vec<QWire>,
}

/// Conditional qubit reset.
#[derive(Debug, Clone)]
pub struct Reset {
    pub wire: QWire,
}

/// Product-state preparation: each qubit is independently rotated from |0>.
#[derive(Debug, Clone)]
pub struct PrepProduct {
    /// Wires to prepare (one per qubit).
    pub wires: Vec<QWire>,
    /// Per-qubit (alpha, beta) pairs. Already normalized by caller.
    pub amplitudes: Vec<(C64, C64)>,
}

// =============================================================================
// Op enum
// =============================================================================

/// A high-level operation in the circuit IR.
/// Each variant wraps a verb-oriented struct for ergonomic access.
#[derive(Debug, Clone)]
pub enum Op {
    Prep(Prepare),
    Kernel(ApplyKernel),
    Gate1q(ApplyGate1q),
    Gate2q(ApplyGate2q),
    CustomUnitary {
        wires: Vec<QWire>,
        matrix: Vec<C64>,
    },
    Measure(Observe),
    Barrier(Barrier),
    MeasQubit {
        wire: QWire,
    },
    Reset(Reset),
    PrepProduct(PrepProduct),
    /// Multiply the state by e^{i*phi}.
    ///
    /// Unobservable on its own, but decompositions emit it so that their gate
    /// sequences equal the kernel's unitary exactly: once the sequence is
    /// controlled by another qubit, a global phase becomes a relative phase.
    GlobalPhase(f64),
}

// =============================================================================
// MicroProgram container
// =============================================================================

/// A quantum micro-program at any abstraction level.
/// Buffered by CircuitBackend from QPREP through QOBSERVE.
#[derive(Debug, Clone)]
pub struct MicroProgram {
    /// Number of logical qubits (wires).
    pub num_wires: u32,
    /// Wire allocation table: QWire -> (QRegHandle, qubit_index).
    pub wire_map: Vec<(QRegHandle, u8)>,
    /// Ordered sequence of operations.
    pub ops: Vec<Op>,
    /// Structure hash for template caching. Two circuits with the same
    /// structure_key differ only in Param::Resolved values.
    pub structure_key: Option<u64>,
}

impl MicroProgram {
    /// Create a new empty micro-program.
    pub fn new(num_wires: u32) -> Self {
        Self { num_wires, wire_map: Vec::new(), ops: Vec::new(), structure_key: None }
    }

    /// Push an operation onto the program.
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
        self.structure_key = None; // invalidate cache
    }

    /// Compute (or retrieve cached) structure key.
    /// The key captures op sequence and structure but normalizes
    /// all Param::Resolved values so that circuits differing only
    /// in parameter values share the same key.
    pub fn compute_structure_key(&mut self) -> u64 {
        if let Some(key) = self.structure_key {
            return key;
        }
        let mut hasher = DefaultHasher::new();
        self.num_wires.hash(&mut hasher);
        for op in &self.ops {
            structural_hash_op(op, &mut hasher);
        }
        let key = hasher.finish();
        self.structure_key = Some(key);
        key
    }
}

// =============================================================================
// Structural hashing (normalizes parameter values)
// =============================================================================

fn structural_hash_op<H: Hasher>(op: &Op, state: &mut H) {
    std::mem::discriminant(op).hash(state);
    match op {
        Op::Prep(p) => {
            p.wires.hash(state);
            (p.dist as u8).hash(state);
        }
        Op::Kernel(k) => {
            k.wires.hash(state);
            (k.kernel as u8).hash(state);
            std::mem::discriminant(&k.params).hash(state);
        }
        Op::Gate1q(g) => {
            g.wire.hash(state);
            structural_hash_gate1q(&g.gate, state);
        }
        Op::Gate2q(g) => {
            g.wire_a.hash(state);
            g.wire_b.hash(state);
            structural_hash_gate2q(&g.gate, state);
        }
        Op::CustomUnitary { wires, matrix } => {
            wires.hash(state);
            matrix.len().hash(state);
        }
        Op::Measure(o) => {
            o.wires.hash(state);
            (o.mode as u8).hash(state);
        }
        Op::Barrier(b) => {
            b.wires.hash(state);
        }
        Op::MeasQubit { wire } => {
            wire.hash(state);
        }
        Op::Reset(r) => {
            r.wire.hash(state);
        }
        Op::GlobalPhase(_) => {
            // The phase value is parameter-like: normalized away.
        }
        Op::PrepProduct(pp) => {
            pp.wires.hash(state);
            pp.amplitudes.len().hash(state);
            // Amplitude values are "parameter-like" -- hash them for uniqueness
            for (a, b) in &pp.amplitudes {
                a.0.to_bits().hash(state);
                a.1.to_bits().hash(state);
                b.0.to_bits().hash(state);
                b.1.to_bits().hash(state);
            }
        }
    }
}

fn structural_hash_gate1q<H: Hasher>(gate: &Gate1q, state: &mut H) {
    std::mem::discriminant(gate).hash(state);
    // Only hash Custom matrix data -- parameter VALUES are normalized away
    if let Gate1q::Custom(m) = gate {
        for c in m.iter() {
            c.0.to_bits().hash(state);
            c.1.to_bits().hash(state);
        }
    }
}

fn structural_hash_gate2q<H: Hasher>(gate: &Gate2q, state: &mut H) {
    std::mem::discriminant(gate).hash(state);
    if let Gate2q::Custom(m) = gate {
        for c in m.iter() {
            c.0.to_bits().hash(state);
            c.1.to_bits().hash(state);
        }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn is_unitary(m: &[C64], dim: usize) -> bool {
        (0..dim).all(|i| {
            (0..dim).all(|j| {
                let dot =
                    (0..dim).fold(C64::ZERO, |acc, k| acc + m[k * dim + i].conj() * m[k * dim + j]);
                dot.approx_eq(if i == j { C64::ONE } else { C64::ZERO }, 1e-12)
            })
        })
    }

    #[test]
    fn gate_matrices_are_unitary() {
        let r = |v| Param::Resolved(v);
        let gates1 = [
            Gate1q::H,
            Gate1q::X,
            Gate1q::Y,
            Gate1q::Z,
            Gate1q::S,
            Gate1q::Sdg,
            Gate1q::T,
            Gate1q::Tdg,
            Gate1q::Rx(r(0.3)),
            Gate1q::Ry(r(1.1)),
            Gate1q::Rz(r(-2.0)),
            Gate1q::U3(r(0.4), r(1.3), r(-0.7)),
        ];
        for g in gates1 {
            assert!(is_unitary(&g.matrix().unwrap(), 2), "{:?}", g);
        }
        for g in [Gate2q::Cx, Gate2q::Cz, Gate2q::Swap, Gate2q::EchoCrossResonance] {
            assert!(is_unitary(&g.matrix(), 4), "{:?}", g);
        }
    }

    #[test]
    fn gate_matrix_conventions() {
        let r = |v| Param::Resolved(v);
        let close =
            |a: [C64; 4], b: [C64; 4]| a.iter().zip(&b).all(|(x, y)| x.approx_eq(*y, 1e-12));
        let pi = std::f64::consts::PI;
        // Rz(pi/2) = e^{-i pi/4} S; S^2 = Z; T^2 = S.
        let rz = Gate1q::Rz(r(pi / 2.0)).matrix().unwrap();
        assert!(close(rz.map(|z| C64::exp_i(pi / 4.0) * z), Gate1q::S.matrix().unwrap()));
        let sq = |m: [C64; 4]| {
            [
                m[0] * m[0] + m[1] * m[2],
                m[0] * m[1] + m[1] * m[3],
                m[2] * m[0] + m[3] * m[2],
                m[2] * m[1] + m[3] * m[3],
            ]
        };
        assert!(close(sq(Gate1q::S.matrix().unwrap()), Gate1q::Z.matrix().unwrap()));
        assert!(close(sq(Gate1q::T.matrix().unwrap()), Gate1q::S.matrix().unwrap()));
        // U3(pi/2, 0, pi) = H; U3(theta, 0, 0) = Ry(theta).
        assert!(close(
            Gate1q::U3(r(pi / 2.0), r(0.0), r(pi)).matrix().unwrap(),
            Gate1q::H.matrix().unwrap()
        ));
        assert!(close(
            Gate1q::U3(r(0.8), r(0.0), r(0.0)).matrix().unwrap(),
            Gate1q::Ry(r(0.8)).matrix().unwrap()
        ));
        // A symbolic parameter has no matrix yet.
        assert!(Gate1q::Rx(Param::Symbolic { name: "t".into(), tier: None }).matrix().is_none());
    }

    #[test]
    fn test_micro_program_construction() {
        let mp = MicroProgram::new(4);
        assert_eq!(mp.num_wires, 4);
        assert!(mp.ops.is_empty());
        assert!(mp.structure_key.is_none());
    }

    #[test]
    fn test_push_ops() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Prep(Prepare {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            dist: DistId::Zero,
        }));
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate: Gate2q::Cx }));
        mp.push(Op::Measure(Observe {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            mode: ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        assert_eq!(mp.ops.len(), 4);
    }

    #[test]
    fn test_structure_key_same_for_different_param_values() {
        let mut mp1 = MicroProgram::new(1);
        mp1.push(Op::Gate1q(ApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rx(Param::Resolved(1.0)),
        }));

        let mut mp2 = MicroProgram::new(1);
        mp2.push(Op::Gate1q(ApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rx(Param::Resolved(2.0)),
        }));

        assert_eq!(mp1.compute_structure_key(), mp2.compute_structure_key());
    }

    #[test]
    fn test_structure_key_differs_for_different_op_sequences() {
        let mut mp1 = MicroProgram::new(1);
        mp1.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));

        let mut mp2 = MicroProgram::new(1);
        mp2.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::X }));

        assert_ne!(mp1.compute_structure_key(), mp2.compute_structure_key());
    }

    #[test]
    fn test_structure_key_invalidated_on_push() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        let _key = mp.compute_structure_key();
        assert!(mp.structure_key.is_some());
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(1), gate: Gate1q::X }));
        assert!(mp.structure_key.is_none());
    }

    #[test]
    fn test_structure_key_differs_for_different_wires() {
        let mut mp1 = MicroProgram::new(2);
        mp1.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));

        let mut mp2 = MicroProgram::new(2);
        mp2.push(Op::Gate1q(ApplyGate1q { wire: QWire(1), gate: Gate1q::H }));

        assert_ne!(mp1.compute_structure_key(), mp2.compute_structure_key());
    }

    #[test]
    fn test_structure_key_cached() {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        let key1 = mp.compute_structure_key();
        let key2 = mp.compute_structure_key();
        assert_eq!(key1, key2);
    }

    #[test]
    fn test_param_helpers() {
        let resolved = Param::Resolved(2.5);
        assert!(resolved.is_resolved());
        assert_eq!(resolved.value(), Some(2.5));
        assert_eq!(resolved.tier(), None);

        let symbolic = Param::Symbolic { name: "theta".to_string(), tier: Some(BindingTier::Late) };
        assert!(!symbolic.is_resolved());
        assert_eq!(symbolic.value(), None);
        assert_eq!(symbolic.tier(), Some(BindingTier::Late));

        let untiered = Param::Symbolic { name: "phi".to_string(), tier: None };
        assert_eq!(untiered.tier(), None);
    }

    #[test]
    fn test_qwire_equality() {
        assert_eq!(QWire(0), QWire(0));
        assert_ne!(QWire(0), QWire(1));
    }

    #[test]
    fn test_binding_tier_equality() {
        assert_eq!(BindingTier::Early, BindingTier::Early);
        assert_ne!(BindingTier::Early, BindingTier::Late);
    }

    #[test]
    fn test_gate2q_custom_boxed() {
        let matrix = Box::new([C64::ZERO; 16]);
        let gate = Gate2q::Custom(matrix);
        let _cloned = gate.clone();
    }

    #[test]
    fn test_structure_key_symbolic_same_as_resolved() {
        // Structural hash normalizes params: Resolved and Symbolic with same
        // gate discriminant should produce the same key
        let mut mp1 = MicroProgram::new(1);
        mp1.push(Op::Gate1q(ApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rx(Param::Resolved(1.0)),
        }));

        let mut mp2 = MicroProgram::new(1);
        mp2.push(Op::Gate1q(ApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rx(Param::Symbolic {
                name: "theta".to_string(),
                tier: Some(BindingTier::Late),
            }),
        }));

        assert_eq!(mp1.compute_structure_key(), mp2.compute_structure_key());
    }

    #[test]
    fn test_complex_microprogram() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Prep(Prepare {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            dist: DistId::Zero,
        }));
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate: Gate2q::Cx }));
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(1), wire_b: QWire(2), gate: Gate2q::Cx }));
        mp.push(Op::Measure(Observe {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            mode: ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        assert_eq!(mp.ops.len(), 5);
        let key = mp.compute_structure_key();
        assert!(key != 0);
    }
}
