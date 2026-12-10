//! Kernel decomposition: transforms high-level kernel ops into standard gates.
//!
//! Each CQAM kernel (Init, Entangle, Fourier, etc.) is decomposed into a
//! sequence of standard gates (H, X, Z, S, Sdg, T, Tdg, Rx, Ry, Rz, CX, CZ,
//! SWAP) that can subsequently be mapped to hardware-native gate sets.
//!
//! Qubit ordering follows the cqam-sim big-endian convention: qubit 0 is the
//! most significant bit.

mod controlled;
mod diagonal;
mod fourier;
mod grover;
mod permutation;
mod rotation;
mod unitary;

use crate::cache::OpCache;
use crate::error::MicroError;
use cqam_core::circuit_ir::{self, ApplyGate1q, ApplyGate2q, Gate1q, Gate2q, Op, Param, QWire};
use cqam_core::complex::C64;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::kernel_spec::KernelSpec;
use cqam_core::quantum_backend::KernelParams;

// =============================================================================
// Top-level decomposition
// =============================================================================

/// Decompose all high-level ops in a MicroProgram to the standard gate set.
///
/// Walks the ops list. For each op:
/// - Gate1q/Gate2q already in standard set: pass through unchanged.
/// - Kernel ops: dispatch to kernel-specific decomposer.
/// - Prep: a Zero-state prep (hardware assumes |0> reset), then the gates
///   that create the distribution.
/// - PrepProduct: one U3 and its global phase per qubit.
/// - CustomUnitary: on one qubit, a U3 and its global phase; on two, and a
///   custom two-qubit gate, at most three CX gates (the KAK decomposition);
///   on more, the quantum Shannon decomposition (see `unitary`). A matrix
///   that is not unitary is refused.
/// - Measure, Barrier, Reset, MeasQubit, GlobalPhase: pass through unchanged.
///
/// Decompositions are exact, global phase included.
pub fn decompose_to_standard(
    program: &circuit_ir::MicroProgram,
) -> Result<circuit_ir::MicroProgram, MicroError> {
    decompose_to_standard_cached(program, None)
}

/// [`decompose_to_standard`], taking each kernel's and custom unitary's
/// decomposition from `cache` if it holds it, and keeping it there if not.
/// A decomposition is a function of the op and the ancillas offered to it,
/// which its key holds, so the program is the one compiled without.
pub fn decompose_to_standard_cached(
    program: &circuit_ir::MicroProgram,
    cache: Option<&OpCache>,
) -> Result<circuit_ir::MicroProgram, MicroError> {
    type Decompose<'a> = &'a dyn Fn() -> Result<Vec<Op>, MicroError>;
    let through = |op: &Op, ancillas: Option<Ancillas>, decompose: Decompose<'_>| match cache {
        Some(cache) => {
            let offered = ancillas.map(|a| [a.clean.map(|w| w.0), a.dirty.map(|w| w.0)]);
            cache.gates(op, offered, decompose)
        }
        None => decompose(),
    };
    let mut out = circuit_ir::MicroProgram::new(program.num_wires);
    out.wire_map = program.wire_map.clone();

    // Every kernel's parameters are decoded up front, so a malformed one fails
    // before any gate is emitted.
    let specs = program
        .ops
        .iter()
        .map(|op| match op {
            Op::Kernel(k) => decode(&k.wires, k.kernel, &k.params).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>, _>>()?;

    // One clean ancilla, the wire after the program's own, is offered to
    // every kernel; each decomposition that uses it returns it to |0>, so
    // all of them can share it. It joins the program only if one does.
    let ancilla = QWire(program.num_wires);
    let mut ancilla_used = false;
    // A program wire the kernel does not act on, which it may borrow.
    let idle = |wires: &[QWire]| (0..program.num_wires).map(QWire).find(|w| !wires.contains(w));

    for (op, spec) in program.ops.iter().zip(&specs) {
        match op {
            Op::Prep(p) => {
                // Always emit a Zero prep (hardware reset to |0...0>).
                out.push(Op::Prep(circuit_ir::Prepare {
                    wires: p.wires.clone(),
                    dist: DistId::Zero,
                }));
                // Then emit gates to create the target distribution.
                let gates = decompose_prep_dist(&p.wires, p.dist);
                for g in gates {
                    out.push(g);
                }
            }
            Op::Kernel(k) => {
                let spec = spec.as_ref().expect("kernel ops are decoded above");
                let ancillas = Ancillas { clean: Some(ancilla), dirty: idle(&k.wires) };
                let gates =
                    through(op, Some(ancillas), &|| decompose_spec(&k.wires, spec, ancillas))?;
                ancilla_used |= gates.iter().any(|g| match g {
                    Op::Gate1q(g) => g.wire == ancilla,
                    Op::Gate2q(g) => g.wire_a == ancilla || g.wire_b == ancilla,
                    _ => false,
                });
                for g in gates {
                    out.push(g);
                }
            }
            Op::CustomUnitary { wires, matrix } => {
                for g in through(op, None, &|| unitary::decompose_unitary(wires, matrix))? {
                    out.push(g);
                }
            }
            Op::Gate2q(ApplyGate2q { wire_a, wire_b, gate: Gate2q::Custom(m) }) => {
                for g in through(op, None, &|| unitary::decompose_two_qubit(*wire_a, *wire_b, m))? {
                    out.push(g);
                }
            }
            Op::PrepProduct(pp) => {
                // One U3 per qubit from |0>: U3(theta, phi, 0)|0> is
                // (cos(theta/2), e^{i phi} sin(theta/2)), so theta sets the
                // magnitudes, phi = arg(beta) - arg(alpha) the relative phase,
                // and a global phase arg(alpha) makes the state exactly
                // (alpha, beta).
                for (wire, (alpha, beta)) in pp.wires.iter().zip(&pp.amplitudes) {
                    let arg = |z: &C64| if z.norm() < 1e-12 { 0.0 } else { z.1.atan2(z.0) };
                    let theta = 2.0 * alpha.norm().clamp(0.0, 1.0).acos();
                    out.push(Op::Gate1q(ApplyGate1q {
                        wire: *wire,
                        gate: Gate1q::U3(
                            Param::Resolved(theta),
                            Param::Resolved(arg(beta) - arg(alpha)),
                            Param::Resolved(0.0),
                        ),
                    }));
                    out.push(Op::GlobalPhase(arg(alpha)));
                }
            }
            other => out.push(other.clone()),
        }
    }
    if ancilla_used {
        out.num_wires += 1;
    }
    Ok(out)
}

/// Decompose a distribution prep into standard gates (applied after |0...0> reset).
///
/// - Zero: no gates needed (already |0...0>).
/// - Uniform: H on every wire → equal superposition.
/// - Bell: H on `wire[0]`, `CX(wire[0], wire[1])`. Requires >= 2 wires.
/// - Ghz: H on `wire[0]`, `CX(wire[0], wire[k])` for k in 1..n.
fn decompose_prep_dist(wires: &[QWire], dist: DistId) -> Vec<Op> {
    match dist {
        DistId::Zero => vec![],
        DistId::Uniform => {
            wires.iter().map(|&w| Op::Gate1q(ApplyGate1q { wire: w, gate: Gate1q::H })).collect()
        }
        DistId::Bell => {
            if wires.len() < 2 {
                return vec![];
            }
            vec![
                Op::Gate1q(ApplyGate1q { wire: wires[0], gate: Gate1q::H }),
                Op::Gate2q(ApplyGate2q { wire_a: wires[0], wire_b: wires[1], gate: Gate2q::Cx }),
            ]
        }
        DistId::Ghz => {
            if wires.len() < 2 {
                return wires
                    .iter()
                    .map(|&w| Op::Gate1q(ApplyGate1q { wire: w, gate: Gate1q::H }))
                    .collect();
            }
            let mut ops = Vec::with_capacity(wires.len());
            ops.push(Op::Gate1q(ApplyGate1q { wire: wires[0], gate: Gate1q::H }));
            for &w in &wires[1..] {
                ops.push(Op::Gate2q(ApplyGate2q { wire_a: wires[0], wire_b: w, gate: Gate2q::Cx }));
            }
            ops
        }
    }
}

/// Decode a kernel op's parameters for its wires, as the simulator does.
fn decode(
    wires: &[QWire],
    kernel: KernelId,
    params: &KernelParams,
) -> Result<KernelSpec, MicroError> {
    let num_qubits = u8::try_from(wires.len()).map_err(|_| MicroError::DecompositionFailed {
        kernel,
        detail: format!("{} wires exceed the 255-qubit register limit", wires.len()),
    })?;
    KernelSpec::decode(kernel, params, num_qubits).map_err(MicroError::InvalidParams)
}

/// Spare wires a decomposition may use for its multi-controlled gates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ancillas {
    /// A wire in |0>, which the decomposition returns to |0>.
    pub clean: Option<QWire>,
    /// A wire in any state, entangled with others or not, which the
    /// decomposition returns to that state: a program wire the kernel does
    /// not act on. Using it costs no qubit.
    pub dirty: Option<QWire>,
}

impl Ancillas {
    /// No spare wire.
    pub const NONE: Ancillas = Ancillas { clean: None, dirty: None };

    /// Only a clean wire.
    pub fn clean(wire: QWire) -> Ancillas {
        Ancillas { clean: Some(wire), dirty: None }
    }

    /// The ancilla a multi-controlled X with `controls` >= 3 controls uses,
    /// if any. Three controls need a clean one (relative-phase Toffolis
    /// compute into it); four or more work with either, and take a dirty
    /// one first.
    pub fn for_mcx(&self, controls: usize) -> Option<QWire> {
        if controls == 3 { self.clean } else { self.dirty.or(self.clean) }
    }
}

/// The `count` wires from `first`, the qubits a kernel with a range acts on.
fn range(wires: &[QWire], kernel: KernelId, first: u8, count: u8) -> Result<&[QWire], MicroError> {
    let (first, count) = (usize::from(first), usize::from(count));
    wires.get(first..first + count).filter(|w| !w.is_empty()).ok_or_else(|| {
        MicroError::DecompositionFailed {
            kernel,
            detail: format!("{} qubits from qubit {} of {}", count, first, wires.len()),
        }
    })
}

/// The wires a table of `len` entries acts on from wire `first`: k wires
/// for 2^k entries.
fn table_range(
    wires: &[QWire],
    kernel: KernelId,
    first: u8,
    len: usize,
) -> Result<&[QWire], MicroError> {
    match u8::try_from(len.trailing_zeros()) {
        Ok(count) if len.is_power_of_two() && count > 0 => range(wires, kernel, first, count),
        _ => Err(MicroError::DecompositionFailed {
            kernel,
            detail: format!("a table of {} entries is not one of 2^k, k >= 1", len),
        }),
    }
}

/// Decompose a decoded kernel, offering the ancillas to the
/// Grover/Diffuse/Permutation decomposers when they act on n >= 4 wires, for
/// their multi-controlled gates.
///
/// `decompose_to_standard` offers one clean ancilla to every kernel of a
/// program, and adds it to the program if any decomposition uses it, and
/// one dirty one, a program wire the kernel does not touch. A permutation
/// with a range may also borrow a wire of its register outside the range.
pub(super) fn decompose_spec(
    wires: &[QWire],
    spec: &KernelSpec,
    shared_ancilla: Ancillas,
) -> Result<Vec<Op>, MicroError> {
    let ancilla = if wires.len() >= 4 { shared_ancilla } else { Ancillas::NONE };
    match spec {
        KernelSpec::Init => decompose_init(wires),
        KernelSpec::Entangle => decompose_entangle(wires),
        &KernelSpec::Fourier { first, count } => {
            fourier::decompose_fourier(range(wires, KernelId::Fourier, first, count)?)
        }
        &KernelSpec::FourierInv { first, count } => {
            fourier::decompose_fourier_inv(range(wires, KernelId::FourierInv, first, count)?)
        }
        KernelSpec::Diffuse => grover::decompose_diffuse(wires, ancilla),
        KernelSpec::GroverIter { targets } => grover::decompose_grover(wires, targets, ancilla),
        KernelSpec::Rotate { theta } => Ok(rotation::decompose_rotate(wires, *theta)),
        KernelSpec::PhaseShift { amplitude } => {
            Ok(rotation::decompose_phase_shift(wires, *amplitude))
        }
        &KernelSpec::DiagonalUnitary { first, ref diagonal } => {
            let on = table_range(wires, KernelId::DiagonalUnitary, first, diagonal.len())?;
            diagonal::decompose_diagonal_unitary(on, diagonal)
        }
        &KernelSpec::Permutation { first, ref table } => {
            let on = table_range(wires, KernelId::Permutation, first, table.len())?;
            // The register's wires outside the range are idle too.
            let dirty =
                shared_ancilla.dirty.or_else(|| wires.iter().find(|w| !on.contains(w)).copied());
            let ancilla =
                if on.len() >= 4 { Ancillas { dirty, ..shared_ancilla } } else { Ancillas::NONE };
            permutation::decompose_permutation(on, table, ancilla)
        }
        // The sub-kernel acts on the targets only; it applies the n >= 4 rule
        // to its own width.
        KernelSpec::ControlledU(cu) => rotation::decompose_controlled_u(wires, cu, shared_ancilla),
    }
}

// =============================================================================
// Helper constructors (shared across sub-modules)
// =============================================================================

pub(super) mod helpers {
    use cqam_core::circuit_ir::{ApplyGate1q, ApplyGate2q, Gate1q, Gate2q, Op, Param, QWire};

    pub fn h(wire: QWire) -> Op {
        Op::Gate1q(ApplyGate1q { wire, gate: Gate1q::H })
    }
    pub fn x(wire: QWire) -> Op {
        Op::Gate1q(ApplyGate1q { wire, gate: Gate1q::X })
    }
    #[allow(dead_code)]
    pub fn z(wire: QWire) -> Op {
        Op::Gate1q(ApplyGate1q { wire, gate: Gate1q::Z })
    }
    pub fn t_gate(wire: QWire) -> Op {
        Op::Gate1q(ApplyGate1q { wire, gate: Gate1q::T })
    }
    pub fn tdg(wire: QWire) -> Op {
        Op::Gate1q(ApplyGate1q { wire, gate: Gate1q::Tdg })
    }
    pub fn rz(wire: QWire, theta: f64) -> Op {
        Op::Gate1q(ApplyGate1q { wire, gate: Gate1q::Rz(Param::Resolved(theta)) })
    }
    pub fn cx(control: QWire, target: QWire) -> Op {
        Op::Gate2q(ApplyGate2q { wire_a: control, wire_b: target, gate: Gate2q::Cx })
    }
    #[allow(dead_code)]
    pub fn cz(a: QWire, b: QWire) -> Op {
        Op::Gate2q(ApplyGate2q { wire_a: a, wire_b: b, gate: Gate2q::Cz })
    }
    pub fn swap(a: QWire, b: QWire) -> Op {
        Op::Gate2q(ApplyGate2q { wire_a: a, wire_b: b, gate: Gate2q::Swap })
    }
}

// =============================================================================
// Kernel: Init
// =============================================================================

/// Decompose Init kernel: reset each wire, then H on each wire.
///
/// INIT produces the uniform superposition H^n|0> whatever the input state
/// (reference/isa.md), so it is not a unitary: the wires are reset first.
/// QKERNEL can apply it to any register, not only one fresh from QPREP.
fn decompose_init(wires: &[QWire]) -> Result<Vec<Op>, MicroError> {
    let resets = wires.iter().map(|&w| Op::Reset(circuit_ir::Reset { wire: w }));
    Ok(resets.chain(wires.iter().map(|&w| helpers::h(w))).collect())
}

// =============================================================================
// Kernel: Entangle
// =============================================================================

/// Decompose Entangle kernel: `CX(wires[0], wires[1])`.
fn decompose_entangle(wires: &[QWire]) -> Result<Vec<Op>, MicroError> {
    if wires.len() < 2 {
        return Err(MicroError::DecompositionFailed {
            kernel: KernelId::Entangle,
            detail: format!("requires >= 2 wires, got {}", wires.len()),
        });
    }
    Ok(vec![helpers::cx(wires[0], wires[1])])
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cqam_core::gate_sim::{apply_1q, apply_2q, qubit_mask};

    /// Decode and decompose one kernel, as `decompose_to_standard` does.
    fn decompose_kernel(
        wires: &[QWire],
        kernel: KernelId,
        params: &KernelParams,
        ancilla: Ancillas,
    ) -> Result<Vec<Op>, MicroError> {
        decompose_spec(wires, &decode(wires, kernel, params)?, ancilla)
    }
    use cqam_core::circuit_ir::{ApplyGate1q, ApplyGate2q, Gate1q, Gate2q};
    use cqam_core::complex::C64;
    use cqam_core::quantum_backend::KernelParams;
    use cqam_sim::kernel::Kernel as SimKernel;
    use cqam_sim::kernels::diffuse::Diffuse;
    use cqam_sim::kernels::entangle::Entangle;
    use cqam_sim::kernels::fourier::Fourier;
    use cqam_sim::kernels::fourier_inv::FourierInv;
    use cqam_sim::kernels::grover::GroverIter;
    use cqam_sim::kernels::init::Init;
    use cqam_sim::kernels::phase::PhaseShift;
    use cqam_sim::kernels::rotate::Rotate;
    use cqam_sim::statevector::Statevector;

    // =========================================================================
    // Mini statevector simulator for test verification
    // =========================================================================

    /// Apply a sequence of circuit_ir Ops to a statevector (big-endian convention).
    pub(crate) fn apply_ops_to_sv(amps: &[C64], ops: &[Op], n: u8) -> Vec<C64> {
        let mut state = amps.to_vec();
        for op in ops {
            match op {
                Op::Gate1q(g) => {
                    let q = qubit_mask(n as usize, g.wire.0 as usize);
                    apply_1q(&mut state, q, &gate1q_matrix(&g.gate));
                }
                Op::Gate2q(g) => {
                    let a = qubit_mask(n as usize, g.wire_a.0 as usize);
                    let b = qubit_mask(n as usize, g.wire_b.0 as usize);
                    apply_2q(&mut state, a, b, &gate2q_matrix(&g.gate));
                }
                Op::GlobalPhase(phi) => {
                    let f = C64::exp_i(*phi);
                    state.iter_mut().for_each(|a| *a = f * *a);
                }
                Op::Reset(r) => {
                    // Moves the wire's |1> amplitudes onto |0>. This equals a
                    // reset only when the wire is in a basis state, which is
                    // all the tests use it for.
                    let bit = 1usize << (n as usize - 1 - r.wire.0 as usize);
                    for i in 0..state.len() {
                        if i & bit != 0 {
                            let a = state[i];
                            state[i & !bit] += a;
                            state[i] = C64::ZERO;
                        }
                    }
                }
                _ => {} // Prep, Measure, etc. don't affect unitary
            }
        }
        state
    }

    /// Get the 2x2 unitary matrix for a single-qubit gate.
    /// The gate's matrix (cqam-core's), refusing gates the decomposer should not emit.
    pub(super) fn gate1q_matrix(gate: &Gate1q) -> [C64; 4] {
        match gate {
            Gate1q::Custom(_) => panic!("Custom gate not expected in decomposition output"),
            _ => gate.matrix().expect("decomposition output has resolved parameters"),
        }
    }

    /// Get the 4x4 unitary matrix for a two-qubit gate (big-endian ordering).
    /// The gate's matrix (cqam-core's), refusing gates the decomposer should not emit.
    pub(super) fn gate2q_matrix(gate: &Gate2q) -> [C64; 16] {
        match gate {
            Gate2q::EchoCrossResonance => panic!("ECR not expected in decomposition output"),
            Gate2q::Custom(_) => panic!("Custom gate not expected in decomposition output"),
            _ => gate.matrix(),
        }
    }

    /// Compute the unitary matrix of a gate sequence by probing each basis state.
    pub(super) fn gate_sequence_unitary(ops: &[Op], n: u8) -> Vec<C64> {
        let dim = 1usize << n;
        let mut unitary = vec![C64::ZERO; dim * dim];
        for col in 0..dim {
            let mut amps = vec![C64::ZERO; dim];
            amps[col] = C64::ONE;
            let result = apply_ops_to_sv(&amps, ops, n);
            for row in 0..dim {
                unitary[row * dim + col] = result[row];
            }
        }
        unitary
    }

    /// Get the reference unitary by probing a sim kernel with basis states.
    pub(super) fn kernel_unitary(kernel: &dyn SimKernel, n: u8) -> Vec<C64> {
        let dim = 1usize << n;
        let mut unitary = vec![C64::ZERO; dim * dim];
        for col in 0..dim {
            let mut amps = vec![C64::ZERO; dim];
            amps[col] = C64::ONE;
            let sv = Statevector::from_amplitudes(amps).unwrap();
            let result = kernel.apply_sv(&sv).unwrap();
            let result_amps = result.amplitudes();
            for row in 0..dim {
                unitary[row * dim + col] = result_amps[row];
            }
        }
        unitary
    }

    /// Compare two unitaries exactly, global phase included:
    /// ||A - B||_F < tol. Decompositions record their global phase
    /// (`Op::GlobalPhase`), so a dropped or wrong phase fails here; once a
    /// gate is controlled, that phase is a relative one.
    pub(super) fn unitaries_equal(a: &[C64], b: &[C64], tol: f64) -> bool {
        assert_eq!(a.len(), b.len());
        let frob_sq: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sq()).sum();
        frob_sq.sqrt() < tol
    }

    pub(super) fn make_wires(n: usize) -> Vec<QWire> {
        (0..n).map(|i| QWire(i as u32)).collect()
    }

    // =========================================================================
    // Init tests
    // =========================================================================

    #[test]
    fn test_decompose_init_1q() {
        let wires = make_wires(1);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Init, &params, Ancillas::NONE).unwrap();
        assert_eq!(ops.len(), 2);

        // Apply to |0> and compare with Init kernel
        let zero = vec![C64::ONE, C64::ZERO];
        let decomp_result = apply_ops_to_sv(&zero, &ops, 1);
        let sv = Statevector::new_zero_state(1);
        let ref_result = Init.apply_sv(&sv).unwrap();
        assert_eq!(decomp_result.len(), 2);
        for (d, r) in decomp_result.iter().zip(ref_result.amplitudes()) {
            assert!((d.0 - r.0).abs() < 1e-10);
            assert!((d.1 - r.1).abs() < 1e-10);
        }
    }

    #[test]
    fn test_decompose_init_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Init, &params, Ancillas::NONE).unwrap();
        assert_eq!(ops.len(), 4);

        let zero = vec![C64::ONE, C64::ZERO, C64::ZERO, C64::ZERO];
        let decomp_result = apply_ops_to_sv(&zero, &ops, 2);
        let sv = Statevector::new_zero_state(2);
        let ref_result = Init.apply_sv(&sv).unwrap();
        assert_eq!(decomp_result.len(), 4);
        for (d, r) in decomp_result.iter().zip(ref_result.amplitudes()) {
            assert!((d.0 - r.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_decompose_init_3q() {
        let wires = make_wires(3);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Init, &params, Ancillas::NONE).unwrap();
        assert_eq!(ops.len(), 6);

        let zero = vec![
            C64::ONE,
            C64::ZERO,
            C64::ZERO,
            C64::ZERO,
            C64::ZERO,
            C64::ZERO,
            C64::ZERO,
            C64::ZERO,
        ];
        let decomp_result = apply_ops_to_sv(&zero, &ops, 3);
        let sv = Statevector::new_zero_state(3);
        let ref_result = Init.apply_sv(&sv).unwrap();
        assert_eq!(decomp_result.len(), 8);
        for (d, r) in decomp_result.iter().zip(ref_result.amplitudes()) {
            assert!((d.0 - r.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_decompose_init_ignores_the_input_state() {
        // INIT gives the uniform superposition from any input; H alone
        // would send |k> to a state with signs.
        let n = 3u8;
        let wires = make_wires(n as usize);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Init, &params, Ancillas::NONE).unwrap();
        let uniform = C64(1.0 / 8f64.sqrt(), 0.0);
        for k in 0..8 {
            let mut basis = vec![C64::ZERO; 8];
            basis[k] = C64::ONE;
            let out = apply_ops_to_sv(&basis, &ops, n);
            for (i, a) in out.iter().enumerate() {
                assert!((*a - uniform).norm() < 1e-12, "input |{k}>: amplitude {i} = {a:?}");
            }
        }
    }

    // =========================================================================
    // Entangle tests
    // =========================================================================

    #[test]
    fn test_decompose_entangle_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Entangle, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&Entangle, 2);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10));
    }

    #[test]
    fn test_decompose_entangle_3q() {
        let wires = make_wires(3);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Entangle, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 3);
        let ref_u = kernel_unitary(&Entangle, 3);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10));
    }

    #[test]
    fn test_decompose_entangle_1q_error() {
        let wires = make_wires(1);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        assert!(decompose_kernel(&wires, KernelId::Entangle, &params, Ancillas::NONE).is_err());
    }

    // =========================================================================
    // Fourier tests
    // =========================================================================

    #[test]
    fn test_decompose_fourier_1q() {
        let wires = make_wires(1);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Fourier, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 1);
        let ref_u = kernel_unitary(&Fourier, 1);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10));
    }

    #[test]
    fn test_decompose_fourier_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Fourier, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&Fourier, 2);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "QFT 2-qubit unitary mismatch");
    }

    #[test]
    fn test_decompose_fourier_3q() {
        let wires = make_wires(3);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Fourier, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 3);
        let ref_u = kernel_unitary(&Fourier, 3);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "QFT 3-qubit unitary mismatch");
    }

    #[test]
    fn test_decompose_fourier_4q() {
        let wires = make_wires(4);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Fourier, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 4);
        let ref_u = kernel_unitary(&Fourier, 4);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "QFT 4-qubit unitary mismatch");
    }

    // =========================================================================
    // FourierInv tests
    // =========================================================================

    #[test]
    fn test_decompose_fourier_inv_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::FourierInv, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&FourierInv, 2);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "IQFT 2-qubit unitary mismatch");
    }

    #[test]
    fn test_decompose_fourier_inv_3q() {
        let wires = make_wires(3);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::FourierInv, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 3);
        let ref_u = kernel_unitary(&FourierInv, 3);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "IQFT 3-qubit unitary mismatch");
    }

    // =========================================================================
    // Diffuse tests
    // =========================================================================

    #[test]
    fn test_decompose_diffuse_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Diffuse, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&Diffuse, 2);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "Diffuse 2-qubit unitary mismatch");
    }

    #[test]
    fn test_decompose_diffuse_3q() {
        let wires = make_wires(3);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::Diffuse, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 3);
        let ref_u = kernel_unitary(&Diffuse, 3);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "Diffuse 3-qubit unitary mismatch");
    }

    // =========================================================================
    // Grover tests
    // =========================================================================

    #[test]
    fn test_decompose_grover_2q_target0() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::GroverIter, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&GroverIter::single(0), 2);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "GroverIter 2q target=0 unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_grover_2q_target3() {
        let wires = make_wires(2);
        let params = KernelParams::Int { param0: 3, param1: 0, param2: None, cmem_data: vec![] };
        let ops = decompose_kernel(&wires, KernelId::GroverIter, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&GroverIter::single(3), 2);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "GroverIter 2q target=3 unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_grover_3q_multi() {
        let wires = make_wires(3);
        // The VM's layout: param1 is the list's CMEM address, cmem_data is
        // [count, t0, t1].
        let params =
            KernelParams::Int { param0: 0, param1: 100, param2: None, cmem_data: vec![2, 2, 5] };
        let ops = decompose_kernel(&wires, KernelId::GroverIter, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 3);
        let ref_u = kernel_unitary(&GroverIter::multi(vec![2, 5]), 3);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "GroverIter 3q multi-target unitary mismatch"
        );
    }

    // =========================================================================
    // Rotate tests
    // =========================================================================

    #[test]
    fn test_decompose_rotate_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Float { param0: 1.0, param1: 0.0 };
        let ops = decompose_kernel(&wires, KernelId::Rotate, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&Rotate { theta: 1.0 }, 2);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "Rotate 2q theta=1.0 unitary mismatch");
    }

    #[test]
    fn test_decompose_rotate_3q() {
        use std::f64::consts::PI;
        let wires = make_wires(3);
        let params = KernelParams::Float { param0: PI, param1: 0.0 };
        let ops = decompose_kernel(&wires, KernelId::Rotate, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 3);
        let ref_u = kernel_unitary(&Rotate { theta: PI }, 3);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "Rotate 3q theta=pi unitary mismatch");
    }

    // =========================================================================
    // PhaseShift tests
    // =========================================================================

    #[test]
    fn test_decompose_phase_shift_2q() {
        let wires = make_wires(2);
        let params = KernelParams::Complex { param0: C64(1.0, 0.0), param1: C64::ZERO };
        let ops = decompose_kernel(&wires, KernelId::PhaseShift, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&PhaseShift { amplitude: C64(1.0, 0.0) }, 2);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "PhaseShift 2q amp=(1,0) unitary mismatch"
        );
    }

    // =========================================================================
    // DiagonalUnitary tests
    // =========================================================================

    #[test]
    fn test_decompose_diagonal_2q() {
        use cqam_sim::kernels::diagonal::DiagonalUnitary;
        use std::f64::consts::PI;

        let wires = make_wires(2);
        // Diagonal with phases [0, pi/4, pi/2, 3pi/4]
        let diag = vec![
            C64::exp_i(0.0),
            C64::exp_i(PI / 4.0),
            C64::exp_i(PI / 2.0),
            C64::exp_i(3.0 * PI / 4.0),
        ];
        // Encode as cmem_data: pairs of f64-as-i64
        let mut cmem_data = Vec::new();
        for &d in &diag {
            cmem_data.push(d.0.to_bits() as i64);
            cmem_data.push(d.1.to_bits() as i64);
        }
        let params = KernelParams::Int { param0: 0, param1: 4, param2: None, cmem_data };
        let ops =
            decompose_kernel(&wires, KernelId::DiagonalUnitary, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let ref_u = kernel_unitary(&DiagonalUnitary { first: 0, diagonal: diag }, 2);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "DiagonalUnitary 2q unitary mismatch");
    }

    // =========================================================================
    // Permutation tests
    // =========================================================================

    #[test]
    fn test_decompose_permutation_1q() {
        use cqam_sim::kernels::permutation::Permutation;

        let wires = make_wires(1);
        let table = vec![1i64, 0];
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 1);
        let perm = Permutation::new(vec![1, 0]).unwrap();
        let ref_u = kernel_unitary(&perm, 1);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-10), "Permutation 1q [1,0] unitary mismatch");
    }

    #[test]
    fn test_decompose_permutation_identity() {
        let wires = make_wires(2);
        let table = vec![0i64, 1, 2, 3];
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();
        assert!(ops.is_empty(), "Identity permutation should produce no gates");
    }

    #[test]
    fn test_decompose_permutation_2q() {
        use cqam_sim::kernels::permutation::Permutation;

        let wires = make_wires(2);
        // Swap states |01> and |10>: table = [0, 2, 1, 3]
        let table = vec![0i64, 2, 1, 3];
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();

        let decomp_u = gate_sequence_unitary(&ops, 2);
        let perm = Permutation::new(vec![0, 2, 1, 3]).unwrap();
        let ref_u = kernel_unitary(&perm, 2);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "Permutation 2q [0,2,1,3] unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_permutation_3q_cycle() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(3);
        // Cyclic shift: |k> -> |(k+1) mod 8>
        let table = vec![1i64, 2, 3, 4, 5, 6, 7, 0];
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();
        let decomp_u = gate_sequence_unitary(&ops, 3);
        let perm = Permutation::new(vec![1, 2, 3, 4, 5, 6, 7, 0]).unwrap();
        let ref_u = kernel_unitary(&perm, 3);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "Permutation 3q cyclic shift unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_permutation_3q_disjoint_swaps() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(3);
        // Swap (0,1) and (2,3), rest fixed: [1,0,3,2,4,5,6,7]
        let table = vec![1i64, 0, 3, 2, 4, 5, 6, 7];
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();
        let decomp_u = gate_sequence_unitary(&ops, 3);
        let perm = Permutation::new(vec![1, 0, 3, 2, 4, 5, 6, 7]).unwrap();
        let ref_u = kernel_unitary(&perm, 3);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-10),
            "Permutation 3q disjoint swaps unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_permutation_4q_walk_shift() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(4);
        // 4-qubit (1 coin + 3 position = 8-node cycle)
        // Coin=0 (left shift): sigma(k) = (k-1) mod 8 for k=0..7
        // Coin=1 (right shift): sigma(k) = 8 + (k-8+1) mod 8 for k=8..15
        let table = vec![
            7i64, 0, 1, 2, 3, 4, 5, 6, // coin=0: left shift
            9, 10, 11, 12, 13, 14, 15, 8, // coin=1: right shift
        ];
        let params =
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table.clone() };
        let ancilla = QWire(4);
        let ops =
            decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::clean(ancilla))
                .unwrap();
        // Simulate on 5 qubits (4 + ancilla), project out ancilla=|0>
        let total_n = 5u8;
        let dim_full = 1usize << total_n;
        let dim_n = 1usize << 4usize;
        let u_full = gate_sequence_unitary(&ops, total_n);
        let indices: Vec<usize> = (0..dim_full).filter(|i| i % 2 == 0).collect();
        let mut decomp_u = vec![C64::ZERO; dim_n * dim_n];
        for (ri, &row) in indices.iter().enumerate() {
            for (ci, &col) in indices.iter().enumerate() {
                decomp_u[ri * dim_n + ci] = u_full[row * dim_full + col];
            }
        }
        let perm = Permutation::new(table.iter().map(|&v| v as usize).collect()).unwrap();
        let ref_u = kernel_unitary(&perm, 4);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-6),
            "Permutation 4q walk shift unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_permutation_5q_walk_shift() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(5);
        // 5-qubit (1 coin + 4 position = 16-node cycle)
        // Coin=0 (left shift): sigma(k) = (k-1) mod 16 for k=0..15
        // Coin=1 (right shift): sigma(k) = 16 + (k-16+1) mod 16 for k=16..31
        #[rustfmt::skip]
        let table: Vec<i64> = vec![
            15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 16,
        ];
        let params =
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table.clone() };
        let ancilla = QWire(5);
        let ops =
            decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::clean(ancilla))
                .unwrap();
        // Simulate on 6 qubits (5 + ancilla), project out ancilla=|0>
        let total_n = 6u8;
        let dim_full = 1usize << total_n;
        let dim_n = 1usize << 5usize;
        let u_full = gate_sequence_unitary(&ops, total_n);
        let indices: Vec<usize> = (0..dim_full).filter(|i| i % 2 == 0).collect();
        let mut decomp_u = vec![C64::ZERO; dim_n * dim_n];
        for (ri, &row) in indices.iter().enumerate() {
            for (ci, &col) in indices.iter().enumerate() {
                decomp_u[ri * dim_n + ci] = u_full[row * dim_full + col];
            }
        }
        let perm = Permutation::new(table.iter().map(|&v| v as usize).collect()).unwrap();
        let ref_u = kernel_unitary(&perm, 5);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-5),
            "Permutation 5q walk shift unitary mismatch"
        );
    }

    #[test]
    fn test_decompose_permutation_5q_gate_count() {
        let wires = make_wires(5);
        #[rustfmt::skip]
        let table: Vec<i64> = vec![
            15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 16,
        ];
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let ancilla = QWire(5);
        let ops =
            decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::clean(ancilla))
                .unwrap();
        assert!(!ops.is_empty(), "5q walk shift should not be empty");
        assert!(ops.len() < 50_000, "gate count {} exceeds sanity bound", ops.len());
    }

    #[test]
    fn test_decompose_permutation_too_large() {
        let wires = make_wires(11);
        let dim = 1usize << 11;
        let table: Vec<i64> = (0..dim as i64).collect();
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table };
        let result = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE);
        assert!(result.is_err());
    }

    /// Diagnostic: verify MCX(3 controls) correctly swaps |1110> and |1111>.
    /// This is the single-bit transposition (14, 15) in a 4-qubit system.
    #[test]
    fn test_mcx_3controls_correctness() {
        use super::grover::decompose_multi_cx;
        let wires = make_wires(4);
        let controls = &wires[0..3]; // wires 0,1,2 as controls
        let target = wires[3]; // wire 3 as target

        let ops = decompose_multi_cx(controls, target, Ancillas::NONE);
        // MCX should flip the target when all controls are |1>.
        // State |1111> (index 15) should map to |1110> (index 14) and vice versa.
        // All other states should be unchanged.
        let n = 4u8;
        let dim = 16usize;
        for col in 0..dim {
            let mut amps = vec![C64::ZERO; dim];
            amps[col] = C64::ONE;
            let result = apply_ops_to_sv(&amps, &ops, n);
            let expected_col = if col == 15 {
                14
            } else if col == 14 {
                15
            } else {
                col
            };
            let mut expected = vec![C64::ZERO; dim];
            expected[expected_col] = C64::ONE;
            // Allow global phase
            let ok = unitaries_equal(&result, &expected, 1e-9);
            assert!(
                ok,
                "MCX(3ctrl) wrong on input |{:04b}>: got nonzero at unexpected position",
                col
            );
        }
    }

    /// Diagnostic: test a simple 4-qubit single transposition (0,15) to isolate
    /// whether decompose_transposition produces the correct circuit.
    #[test]
    fn test_4q_single_transposition_0_15() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(4);
        // Permutation: swap states |0000>=0 and |1111>=15, rest fixed.
        let mut table: Vec<i64> = (0..16).collect();
        table[0] = 15;
        table[15] = 0;
        let params =
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table.clone() };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();
        let decomp_u = gate_sequence_unitary(&ops, 4);
        let perm = Permutation::new(table.iter().map(|&v| v as usize).collect()).unwrap();
        let ref_u = kernel_unitary(&perm, 4);
        assert!(
            unitaries_equal(&decomp_u, &ref_u, 1e-9),
            "4q single transposition (0,15) unitary mismatch"
        );
    }

    /// Diagnostic: test a 4-qubit permutation with a single 4-cycle to see
    /// at what cycle length correctness breaks.
    #[test]
    fn test_4q_4cycle() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(4);
        // 4-cycle: 0->1->2->3->0, rest fixed
        let mut table: Vec<i64> = (0..16).collect();
        table[0] = 1;
        table[1] = 2;
        table[2] = 3;
        table[3] = 0;
        let params =
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table.clone() };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();
        let decomp_u = gate_sequence_unitary(&ops, 4);
        let perm = Permutation::new(table.iter().map(|&v| v as usize).collect()).unwrap();
        let ref_u = kernel_unitary(&perm, 4);
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-9), "4q 4-cycle unitary mismatch");
    }

    /// Diagnostic: test a 4-qubit SWAP of adjacent states (0,1) - uses 3 control bits, all 0-controlled.
    #[test]
    fn test_4q_swap_0_1() {
        use cqam_sim::kernels::permutation::Permutation;
        let wires = make_wires(4);
        let mut table: Vec<i64> = (0..16).collect();
        table[0] = 1;
        table[1] = 0;
        let params =
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table.clone() };
        let ops = decompose_kernel(&wires, KernelId::Permutation, &params, Ancillas::NONE).unwrap();
        println!("4q swap (0,1): {} gates", ops.len());
        let decomp_u = gate_sequence_unitary(&ops, 4);
        let perm = Permutation::new(table.iter().map(|&v| v as usize).collect()).unwrap();
        let ref_u = kernel_unitary(&perm, 4);
        // Debug: print the first few rows if there's a mismatch
        if !unitaries_equal(&decomp_u, &ref_u, 1e-9) {
            println!("MISMATCH in 4q swap (0,1):");
            for row in 0..4 {
                println!(
                    "  decomp row {}: {:?}",
                    row,
                    (0..4).map(|c| decomp_u[row * 16 + c]).collect::<Vec<_>>()
                );
                println!(
                    "  ref    row {}: {:?}",
                    row,
                    (0..4).map(|c| ref_u[row * 16 + c]).collect::<Vec<_>>()
                );
            }
            // Print phase of each diagonal element
            println!("Diagonal phases (decomp vs ref):");
            for i in 0..16 {
                let d = decomp_u[i * 16 + i];
                let r = ref_u[i * 16 + i];
                if d.norm() > 1e-9 || r.norm() > 1e-9 {
                    println!(
                        "  [{},{}]: decomp={:?} phase={:.4}, ref={:?}",
                        i,
                        i,
                        d,
                        d.1.atan2(d.0),
                        r
                    );
                }
            }
        }
        assert!(unitaries_equal(&decomp_u, &ref_u, 1e-9), "4q swap (0,1) unitary mismatch");
    }

    /// Generic diagonals on 1 to 6 qubits (past the old cap of 4) decompose
    /// exactly, global phase included, into 2^n - 2 CX gates; one with
    /// only one-qubit terms needs none.
    #[test]
    fn test_diagonal_gray_code_network() {
        use cqam_sim::kernels::diagonal::DiagonalUnitary;
        let mut seed = 5u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in 1..=6u8 {
            let diag: Vec<C64> = (0..1 << n).map(|_| C64::exp_i(6.0 * next() - 3.0)).collect();
            let ops = diagonal::decompose_diagonal_unitary(&make_wires(n as usize), &diag).unwrap();
            let cx = ops.iter().filter(|op| matches!(op, Op::Gate2q(_))).count();
            assert_eq!(cx, (1 << n) - 2, "n = {n}");
            let reference = kernel_unitary(&DiagonalUnitary { first: 0, diagonal: diag }, n);
            assert!(unitaries_equal(&gate_sequence_unitary(&ops, n), &reference, 1e-10), "n = {n}");
        }
        // A product of one-qubit phases, 0.3, 0.8 and 1.3 (summing below pi,
        // so that no entry's phase wraps around).
        let product: Vec<C64> = (0..8)
            .map(|k: u32| {
                C64::exp_i(
                    (0..3).map(|b| if k >> b & 1 == 1 { 0.3 + 0.5 * b as f64 } else { 0.0 }).sum(),
                )
            })
            .collect();
        let ops = diagonal::decompose_diagonal_unitary(&make_wires(3), &product).unwrap();
        assert!(!ops.iter().any(|op| matches!(op, Op::Gate2q(_))));
        let reference = kernel_unitary(&DiagonalUnitary { first: 0, diagonal: product }, 3);
        assert!(unitaries_equal(&gate_sequence_unitary(&ops, 3), &reference, 1e-10));
    }

    /// Diagnostic: verify diagonal_to_gates directly for MCZ phases (4 wires).
    #[test]
    fn test_diagonal_to_gates_mcz_4wire() {
        use super::diagonal::diagonal_to_gates;
        use std::f64::consts::PI;
        // All-zero phases except last entry = π: exactly MCZ.
        let wires = make_wires(4);
        let mut phases = vec![0.0f64; 16];
        phases[15] = PI;
        let ops = diagonal_to_gates(&wires, &phases);
        let decomp_u = gate_sequence_unitary(&ops, 4);
        // Check diagonal: should be all e^{ig} except entry 15 = e^{i(π+g)} for some global g
        let phase_0 = decomp_u[0].1.atan2(decomp_u[0].0); // phase of [0,0]
        println!("MCZ diagonal phases (should be uniform except entry 15 diff by π):");
        let mut ok = true;
        for i in 0..16 {
            let d = decomp_u[i * 16 + i];
            let phase_i = d.1.atan2(d.0);
            let diff = (phase_i - phase_0).abs() % (2.0 * PI);
            let diff = if diff > PI { 2.0 * PI - diff } else { diff };
            let expected_diff = if i == 15 { PI } else { 0.0 };
            println!(
                "  [{},{}]: phase={:.4} diff_from_0={:.4} expected={:.4}",
                i, i, phase_i, diff, expected_diff
            );
            if (diff - expected_diff).abs() > 1e-9 {
                ok = false;
            }
        }
        assert!(ok, "diagonal_to_gates MCZ 4-wire has wrong phases");
    }

    /// Diagnostic: verify standalone MCX([w2,w1,w0], w3) works correctly.
    /// This tests the SAME control order used by decompose_single_bit_transposition.
    #[test]
    fn test_mcx_reversed_controls() {
        use super::grover::decompose_multi_cx;
        let wires = make_wires(4);
        // Controls in reverse order: [w2, w1, w0], target = w3
        // Should still flip w3 when w0=w1=w2=1 (i.e., state |1110> <-> |1111>)
        let controls = vec![wires[2], wires[1], wires[0]];
        let target = wires[3];

        let ops = decompose_multi_cx(&controls, target, Ancillas::NONE);
        let n = 4u8;
        let dim = 16usize;
        for col in 0..dim {
            let mut amps = vec![C64::ZERO; dim];
            amps[col] = C64::ONE;
            let result = apply_ops_to_sv(&amps, &ops, n);
            let expected_col = if col == 15 {
                14
            } else if col == 14 {
                15
            } else {
                col
            };
            let mut expected = vec![C64::ZERO; dim];
            expected[expected_col] = C64::ONE;
            let ok = unitaries_equal(&result, &expected, 1e-9);
            assert!(ok, "MCX(rev) wrong on input |{:04b}>: got {:?}", col, result);
        }
    }

    /// Diagnostic: test the MCX with X-bracket (the transposition building block).
    /// Directly tests what decompose_single_bit_transposition does for (0,1) swap.
    #[test]
    fn test_transposition_building_block_0_1() {
        use super::grover::decompose_multi_cx;
        use super::helpers::x;
        // Manually build the circuit for transposing |0000>=0 and |0001>=1 in 4 qubits.
        // target_bit = 0 (LSB), target_wire = 3, control bits = 1,2,3 (all must be 0 in a/b)
        let wires = make_wires(4);
        // a = 0, so all control bits (1,2,3) are 0 → we need X-bracket on control wires
        let w0 = wires[0];
        let w1 = wires[1];
        let w2 = wires[2];
        let w3 = wires[3];
        let target_wire = w3;
        let control_wires = vec![w2, w1, w0]; // matches decompose_single_bit_transposition order

        let mut ops = Vec::new();
        // pre-X for bits 1,2,3 (all are 0 in a=0):
        ops.push(x(w2));
        ops.push(x(w1));
        ops.push(x(w0));
        ops.extend(decompose_multi_cx(&control_wires, target_wire, Ancillas::NONE));
        ops.push(x(w2));
        ops.push(x(w1));
        ops.push(x(w0));

        let n = 4u8;
        let dim = 16;
        let decomp_u = gate_sequence_unitary(&ops, n);
        println!("transposition (0,1) building block unitary (first 4x4):");
        for row in 0..4 {
            let phases: Vec<f64> = (0..4)
                .map(|c| {
                    let v = decomp_u[row * 16 + c];
                    if v.norm() > 1e-9 { v.1.atan2(v.0) } else { 0.0 }
                })
                .collect();
            println!(
                "  row {}: {:?}",
                row,
                (0..4).map(|c| decomp_u[row * 16 + c]).collect::<Vec<_>>()
            );
            println!("         phases: {:?}", phases);
        }
        // The transposition swaps 0 and 1 and fixes the rest, exactly.
        for col in 0..dim {
            let mut amps = vec![C64::ZERO; dim];
            amps[col] = C64::ONE;
            let result = apply_ops_to_sv(&amps, &ops, n);
            let expected_col = if col == 0 {
                1
            } else if col == 1 {
                0
            } else {
                col
            };
            let mut expected = vec![C64::ZERO; dim];
            expected[expected_col] = C64::ONE;
            let ok = unitaries_equal(&result, &expected, 1e-9);
            assert!(
                ok,
                "transposition (0,1) wrong on input |{:04b}>={}. result: {:?}",
                col,
                col,
                result
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.norm() > 1e-9)
                    .map(|(i, v)| (i, *v))
                    .collect::<Vec<_>>()
            );
        }
    }

    // =========================================================================
    // Passthrough tests
    // =========================================================================

    #[test]
    fn test_decompose_passthrough_h() {
        let mut mp = circuit_ir::MicroProgram::new(1);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        let result = decompose_to_standard(&mp).unwrap();
        assert_eq!(result.ops.len(), 1);
    }

    #[test]
    fn test_decompose_passthrough_cx() {
        let mut mp = circuit_ir::MicroProgram::new(2);
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate: Gate2q::Cx }));
        let result = decompose_to_standard(&mp).unwrap();
        assert_eq!(result.ops.len(), 1);
    }

    #[test]
    fn test_decompose_custom_unitary_1q_succeeds() {
        // A 1-qubit CustomUnitary becomes a U3 gate and its global phase.
        let mut mp = circuit_ir::MicroProgram::new(1);
        mp.push(Op::CustomUnitary {
            wires: vec![QWire(0)],
            matrix: vec![C64::ONE, C64::ZERO, C64::ZERO, C64::ONE],
        });
        let result = decompose_to_standard(&mp).unwrap();
        assert_eq!(result.ops.len(), 2);
        assert!(matches!(&result.ops[0], Op::Gate1q(g) if matches!(g.gate, Gate1q::U3(_, _, _))));
        assert!(matches!(result.ops[1], Op::GlobalPhase(_)));
    }

    /// A two-qubit CustomUnitary and a custom two-qubit gate decompose
    /// exactly, global phase included, into standard gates with three CX,
    /// and a three-qubit CustomUnitary with 24; a matrix that is not
    /// unitary, or of the wrong size, is refused.
    #[test]
    fn test_decompose_custom_unitary_2q() {
        let u = unitary::tests::random_unitary(4, 11);
        let m: [C64; 16] = u.clone().try_into().unwrap();
        let mut custom = circuit_ir::MicroProgram::new(2);
        custom.push(Op::CustomUnitary { wires: vec![QWire(0), QWire(1)], matrix: u.clone() });
        let mut gate = circuit_ir::MicroProgram::new(2);
        gate.push(Op::Gate2q(ApplyGate2q {
            wire_a: QWire(0),
            wire_b: QWire(1),
            gate: Gate2q::Custom(Box::new(m)),
        }));
        for mp in [custom, gate] {
            let ops = decompose_to_standard(&mp).unwrap().ops;
            assert_eq!(ops.iter().filter(|op| matches!(op, Op::Gate2q(_))).count(), 3);
            assert!(unitaries_equal(&gate_sequence_unitary(&ops, 2), &u, 1e-9));
        }

        let mut not_unitary = circuit_ir::MicroProgram::new(2);
        not_unitary.push(Op::CustomUnitary {
            wires: vec![QWire(0), QWire(1)],
            matrix: vec![C64::ONE; 16],
        });
        assert!(decompose_to_standard(&not_unitary).is_err());
        let mut three = circuit_ir::MicroProgram::new(3);
        let u3 = unitary::tests::random_unitary(8, 12);
        three.push(Op::CustomUnitary { wires: make_wires(3), matrix: u3.clone() });
        let ops = decompose_to_standard(&three).unwrap().ops;
        assert_eq!(ops.iter().filter(|op| matches!(op, Op::Gate2q(_))).count(), 24);
        assert!(unitaries_equal(&gate_sequence_unitary(&ops, 3), &u3, 1e-9));
        let mut short = circuit_ir::MicroProgram::new(3);
        short.push(Op::CustomUnitary { wires: make_wires(3), matrix: u });
        assert!(decompose_to_standard(&short).is_err());
    }

    // =========================================================================
    // Prep distribution decomposition tests
    // =========================================================================

    /// A product state's preparation gives each qubit exactly (alpha, beta),
    /// relative phase included, whatever the phase of alpha.
    #[test]
    fn test_prep_product_prepares_each_qubit_exactly() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let pairs = [
            (C64(0.0, h), C64(h, 0.0)),
            (C64(0.0, h), C64(0.0, h)),
            (C64(h, 0.0), C64(0.0, -h)),
            (C64::exp_i(0.7).scale(0.6), C64::exp_i(-1.9).scale(0.8)),
            (C64::ZERO, C64::exp_i(1.1)),
            (C64::exp_i(2.2), C64::ZERO),
        ];
        for (alpha, beta) in pairs {
            let mut mp = circuit_ir::MicroProgram::new(1);
            mp.push(Op::PrepProduct(circuit_ir::PrepProduct {
                wires: vec![QWire(0)],
                amplitudes: vec![(alpha, beta)],
            }));
            let result = decompose_to_standard(&mp).unwrap();
            let got = apply_ops_to_sv(&[C64::ONE, C64::ZERO], &result.ops, 1);
            for (g, want) in got.iter().zip([alpha, beta]) {
                assert!((*g - want).norm() < 1e-12, "({:?}, {:?}): got {:?}", alpha, beta, got);
            }
        }
    }

    /// The ancilla wire is added only when a decomposition uses it: a
    /// 4-wire permutation that needs no multi-controlled gate (here the
    /// identity) leaves the program 4 wires wide, while a 4-wire Diffuse,
    /// whose MCZ uses it, makes it 5.
    #[test]
    fn test_the_ancilla_is_added_only_when_used() {
        let width = |kernel, params| {
            let mut mp = circuit_ir::MicroProgram::new(4);
            mp.push(Op::Kernel(circuit_ir::ApplyKernel { wires: make_wires(4), kernel, params }));
            let out = decompose_to_standard(&mp).unwrap();
            let widest = out
                .ops
                .iter()
                .flat_map(|op| match op {
                    Op::Gate1q(g) => vec![g.wire.0],
                    Op::Gate2q(g) => vec![g.wire_a.0, g.wire_b.0],
                    _ => vec![],
                })
                .max();
            assert!(widest.is_none_or(|w| w < out.num_wires), "{:?}", out.ops);
            out.num_wires
        };
        let identity =
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: (0..16).collect() };
        assert_eq!(width(KernelId::Permutation, identity), 4);
        let none = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        assert_eq!(width(KernelId::Diffuse, none), 5);
    }

    /// A one-qubit custom unitary (QCUSTOM on a one-qubit register)
    /// decomposes to exactly its matrix, global phase included: diagonal and
    /// off-diagonal ones too, whose zero entries have no phase to read.
    #[test]
    fn test_one_qubit_custom_unitary_is_exact() {
        let r = Param::Resolved;
        let cases: Vec<[C64; 4]> = vec![
            [C64::exp_i(2.5), C64::ZERO, C64::ZERO, C64::exp_i(-0.9)],
            [C64::ZERO, C64::exp_i(0.3), C64::exp_i(-1.4), C64::ZERO],
            Gate1q::Rx(r(1.0)).matrix().unwrap().map(|z| C64::exp_i(0.4) * z),
            Gate1q::U3(r(2.9), r(-2.8), r(3.0)).matrix().unwrap().map(|z| C64::exp_i(-3.1) * z),
        ];
        for m in cases {
            let mut mp = circuit_ir::MicroProgram::new(1);
            mp.push(Op::CustomUnitary { wires: vec![QWire(0)], matrix: m.to_vec() });
            let result = decompose_to_standard(&mp).unwrap();
            let u = gate_sequence_unitary(&result.ops, 1);
            assert!(unitaries_equal(&u, &m, 1e-12), "{:?}: got {:?}", m, u);
        }
    }

    #[test]
    fn test_prep_zero_no_gates() {
        let mut mp = circuit_ir::MicroProgram::new(2);
        mp.push(Op::Prep(circuit_ir::Prepare { wires: make_wires(2), dist: DistId::Zero }));
        let result = decompose_to_standard(&mp).unwrap();
        // Should only have the Prep op, no extra gates
        assert_eq!(result.ops.len(), 1);
        assert!(matches!(&result.ops[0], Op::Prep(_)));
    }

    #[test]
    fn test_prep_uniform_produces_hadamards() {
        let n = 3;
        let mut mp = circuit_ir::MicroProgram::new(n);
        mp.push(Op::Prep(circuit_ir::Prepare {
            wires: make_wires(n as usize),
            dist: DistId::Uniform,
        }));
        let result = decompose_to_standard(&mp).unwrap();
        // Prep + n Hadamard gates
        assert_eq!(result.ops.len(), 1 + n as usize);
        // Verify the statevector is uniform
        let dim = 1 << n;
        let zero = vec![C64::ZERO; dim];
        let mut sv = zero.clone();
        sv[0] = C64::ONE;
        let sv = apply_ops_to_sv(&sv, &result.ops, n as u8);
        let expected = 1.0 / (dim as f64).sqrt();
        for amp in &sv {
            assert!(
                (amp.0 - expected).abs() < 1e-10,
                "expected uniform amplitude {expected}, got {}",
                amp.0
            );
            assert!(amp.1.abs() < 1e-10);
        }
    }

    #[test]
    fn test_prep_bell_produces_bell_state() {
        let mut mp = circuit_ir::MicroProgram::new(2);
        mp.push(Op::Prep(circuit_ir::Prepare { wires: make_wires(2), dist: DistId::Bell }));
        let result = decompose_to_standard(&mp).unwrap();
        // Prep + H + CX = 3 ops
        assert_eq!(result.ops.len(), 3);
        let sv = apply_ops_to_sv(&[C64::ONE, C64::ZERO, C64::ZERO, C64::ZERO], &result.ops, 2);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        // Bell state: (|00> + |11>) / sqrt(2)
        assert!((sv[0].0 - h).abs() < 1e-10, "|00> amplitude wrong");
        assert!(sv[1].norm_sq() < 1e-10, "|01> should be zero");
        assert!(sv[2].norm_sq() < 1e-10, "|10> should be zero");
        assert!((sv[3].0 - h).abs() < 1e-10, "|11> amplitude wrong");
    }

    #[test]
    fn test_prep_ghz_3q() {
        let mut mp = circuit_ir::MicroProgram::new(3);
        mp.push(Op::Prep(circuit_ir::Prepare { wires: make_wires(3), dist: DistId::Ghz }));
        let result = decompose_to_standard(&mp).unwrap();
        // Prep + H + 2 CX = 4 ops
        assert_eq!(result.ops.len(), 4);
        let mut sv = vec![C64::ZERO; 8];
        sv[0] = C64::ONE;
        let sv = apply_ops_to_sv(&sv, &result.ops, 3);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        // GHZ: (|000> + |111>) / sqrt(2)
        assert!((sv[0].0 - h).abs() < 1e-10, "|000> amplitude wrong");
        for (i, amp) in sv.iter().enumerate().take(7).skip(1) {
            assert!(amp.norm_sq() < 1e-10, "|{i:03b}> should be zero");
        }
        assert!((sv[7].0 - h).abs() < 1e-10, "|111> amplitude wrong");
    }
}
