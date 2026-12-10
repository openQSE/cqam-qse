//! High-level circuit IR for the QPU pipeline.
//!
//! Types in this module represent quantum operations before decomposition
//! into hardware-native gates. They are produced by `CircuitBackend` during
//! eager buffering and consumed by `cqam-micro`'s synthesis pipeline.

use crate::complex::C64;
use crate::instruction::{DistId, KernelId, ObserveMode};
use crate::quantum_backend::{KernelParams, QRegHandle};
use std::hash::{Hash, Hasher};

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
    /// A resolved value the compiler traces through its passes, `node`
    /// being where its tape records it (`cqam_micro::trace`). It is
    /// `Resolved(value)` to everything else.
    Traced { value: f64, node: u32 },
}

impl Param {
    /// Returns true if this parameter is resolved (traced or not).
    pub fn is_resolved(&self) -> bool {
        matches!(self, Param::Resolved(_) | Param::Traced { .. })
    }

    /// Returns the resolved value, or None if symbolic.
    pub fn value(&self) -> Option<f64> {
        match self {
            Param::Resolved(v) | Param::Traced { value: v, .. } => Some(*v),
            Param::Symbolic { .. } => None,
        }
    }

    /// Returns the binding tier, or None if resolved or unspecified.
    pub fn tier(&self) -> Option<BindingTier> {
        match self {
            Param::Resolved(_) | Param::Traced { .. } => None,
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

/// A 2x2 unitary as Euler angles and a global phase:
/// U = e^{i phase} U3(theta, phi, lambda), with U3 as [`Gate1q::U3`]:
///
/// ```text
/// U3 = | cos(θ/2)           -e^{iλ} sin(θ/2)     |
///      | e^{iφ} sin(θ/2)     e^{i(φ+λ)} cos(θ/2) |
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Zyz {
    pub theta: f64,
    pub phi: f64,
    pub lambda: f64,
    pub phase: f64,
}

impl Zyz {
    /// The decomposition of the unitary `u` (row-major [a, b, c, d]).
    ///
    /// With g the phase: a = e^{ig} cos(θ/2), b = -e^{i(g+λ)} sin(θ/2),
    /// c = e^{i(g+φ)} sin(θ/2), d = e^{i(g+φ+λ)} cos(θ/2).
    ///
    /// θ = 2 atan2(|b, c|, |a, d|), which stays accurate near 0 and π, where
    /// acos(|a|) turns rounding of |a| into an angle of order 1e-8. The
    /// phases are read from the larger pair (a, d or b, c), so the phase of a
    /// vanishing entry, which rounding makes arbitrary, only ever multiplies
    /// a vanishing magnitude. With b and c zero, λ = 0; with a and d zero,
    /// likewise.
    pub fn of(u: &[C64; 4]) -> Zyz {
        let arg = |z: C64| if z.norm() == 0.0 { 0.0 } else { z.1.atan2(z.0) };
        let [a, b, c, d] = *u;
        let cos = a.norm().hypot(d.norm());
        let sin = b.norm().hypot(c.norm());
        let theta = 2.0 * sin.atan2(cos);
        let tiny = 1e-12 * cos.hypot(sin);
        let (phase, phi, lambda) = if cos >= sin {
            let g = arg(a);
            if sin <= tiny {
                (g, arg(d) - g, 0.0)
            } else {
                let phi = arg(c) - g;
                (g, phi, arg(d) - g - phi)
            }
        } else {
            let minus_b = arg(-b);
            if cos <= tiny {
                (minus_b, arg(c) - minus_b, 0.0)
            } else {
                let g = arg(c) + minus_b - arg(d);
                (g, arg(c) - g, minus_b - g)
            }
        };
        Zyz { theta, phi, lambda, phase }
    }

    /// The U3 gate, without the phase.
    pub fn gate(&self) -> Gate1q {
        Gate1q::U3(
            Param::Resolved(self.theta),
            Param::Resolved(self.phi),
            Param::Resolved(self.lambda),
        )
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

/// `gate` on `target`, on the shots where the `nth` mid-circuit
/// measurement (`Op::MeasQubit`, counted from 0) of `control` before it
/// read 1. `control` is only read: the measurement's classical bit decides.
#[derive(Debug, Clone)]
pub struct Conditioned {
    pub control: QWire,
    pub nth: u32,
    pub target: QWire,
    pub gate: Gate1q,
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
    /// A gate applied only on the shots where an earlier mid-circuit
    /// measurement read 1: a dynamic circuit's classically controlled gate.
    /// Only a device that runs dynamic circuits takes it; native mapping
    /// refuses it.
    Conditioned(Conditioned),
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
}

impl MicroProgram {
    /// Create a new empty micro-program.
    pub fn new(num_wires: u32) -> Self {
        Self { num_wires, wire_map: Vec::new(), ops: Vec::new() }
    }

    /// Push an operation onto the program.
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
    }
}

// =============================================================================
// Tests
// =============================================================================

// =============================================================================
// Exact encoding
// =============================================================================

impl MicroProgram {
    /// Write the program to `h`: its wire count and every op with all of
    /// its parameter values, bit for bit. Equal writes mean equal programs,
    /// so a [`crate::lru::Encoder`] makes a cache key of them.
    pub fn encode<H: Hasher>(&self, h: &mut H) {
        self.num_wires.hash(h);
        self.ops.len().hash(h);
        for op in &self.ops {
            encode_op(op, h);
        }
    }
}

impl Op {
    /// Write the op to `h`, as [`MicroProgram::encode`] does: equal
    /// writes mean equal ops, wires and parameter values included.
    pub fn encode<H: Hasher>(&self, h: &mut H) {
        encode_op(self, h);
    }
}

fn encode_c64<H: Hasher>(c: &C64, h: &mut H) {
    c.0.to_bits().hash(h);
    c.1.to_bits().hash(h);
}

fn encode_param<H: Hasher>(p: &Param, h: &mut H) {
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
        Param::Traced { value, node } => {
            2u8.hash(h);
            value.to_bits().hash(h);
            node.hash(h);
        }
    }
}

fn encode_kernel_params<H: Hasher>(p: &KernelParams, h: &mut H) {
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
            encode_c64(param0, h);
            encode_c64(param1, h);
        }
    }
}

fn encode_gate1q<H: Hasher>(g: &Gate1q, h: &mut H) {
    std::mem::discriminant(g).hash(h);
    match g {
        Gate1q::Rx(p) | Gate1q::Ry(p) | Gate1q::Rz(p) => encode_param(p, h),
        Gate1q::U3(a, b, c) => {
            encode_param(a, h);
            encode_param(b, h);
            encode_param(c, h);
        }
        Gate1q::Custom(m) => m.iter().for_each(|c| encode_c64(c, h)),
        _ => {}
    }
}

fn encode_gate2q<H: Hasher>(g: &Gate2q, h: &mut H) {
    std::mem::discriminant(g).hash(h);
    if let Gate2q::Custom(m) = g {
        m.iter().for_each(|c| encode_c64(c, h));
    }
}

fn encode_op<H: Hasher>(op: &Op, h: &mut H) {
    std::mem::discriminant(op).hash(h);
    match op {
        Op::Prep(p) => {
            p.wires.hash(h);
            (p.dist as u8).hash(h);
        }
        Op::Kernel(k) => {
            k.wires.hash(h);
            (k.kernel as u8).hash(h);
            encode_kernel_params(&k.params, h);
        }
        Op::Gate1q(g) => {
            g.wire.hash(h);
            encode_gate1q(&g.gate, h);
        }
        Op::Gate2q(g) => {
            g.wire_a.hash(h);
            g.wire_b.hash(h);
            encode_gate2q(&g.gate, h);
        }
        Op::CustomUnitary { wires, matrix } => {
            wires.hash(h);
            matrix.len().hash(h);
            matrix.iter().for_each(|c| encode_c64(c, h));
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
            encode_gate1q(&c.gate, h);
        }
        Op::PrepProduct(pp) => {
            pp.wires.hash(h);
            pp.amplitudes.len().hash(h);
            for (a, b) in &pp.amplitudes {
                encode_c64(a, h);
                encode_c64(b, h);
            }
        }
    }
}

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

    /// e^{i phase} U3 rebuilds the matrix exactly, phase included: in the
    /// general case and where theta is 0 or pi.
    #[test]
    fn test_zyz_rebuilds_the_unitary_with_its_phase() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let r = Param::Resolved;
        let mut cases: Vec<[C64; 4]> = vec![
            [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE],
            [C64(h, 0.0), C64(h, 0.0), C64(h, 0.0), C64(-h, 0.0)],
            Gate1q::X.matrix().unwrap(),
            Gate1q::Y.matrix().unwrap(),
            Gate1q::S.matrix().unwrap(),
            Gate1q::Rx(r(1.0)).matrix().unwrap(),
            Gate1q::Rz(r(-2.2)).matrix().unwrap(),
            [C64::ZERO, C64::exp_i(0.3), C64::exp_i(-1.4), C64::ZERO],
            [C64::exp_i(2.5), C64::ZERO, C64::ZERO, C64::exp_i(-0.9)],
        ];
        for (t, p, l, g) in [(0.7, 1.9, -0.4, 0.6), (2.9, -2.8, 3.0, -3.1), (1.5, 0.0, 0.0, 1.0)] {
            let u = Gate1q::U3(r(t), r(p), r(l)).matrix().unwrap();
            cases.push(u.map(|z| C64::exp_i(g) * z));
        }
        for u in cases {
            let z = Zyz::of(&u);
            let rebuilt = z.gate().matrix().unwrap().map(|x| C64::exp_i(z.phase) * x);
            for (got, want) in rebuilt.iter().zip(&u) {
                assert!((*got - *want).norm() < 1e-12, "{:?}: rebuilt {:?}", u, rebuilt);
            }
        }
    }

    #[test]
    fn test_micro_program_construction() {
        let mp = MicroProgram::new(4);
        assert_eq!(mp.num_wires, 4);
        assert!(mp.ops.is_empty());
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
    }
}
