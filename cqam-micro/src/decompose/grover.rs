//! Grover diffusion operator and GroverIter kernel decomposers.

use super::Ancillas;
use super::controlled::toffoli;
use super::diagonal::diagonal_to_gates;
use super::helpers::{cx, cz, h, rz, t_gate, tdg, x};
use crate::error::MicroError;
use cqam_core::circuit_ir::{Op, QWire};
use cqam_core::instruction::KernelId;
use std::f64::consts::PI;

// =============================================================================
// Building blocks
// =============================================================================

/// RCCX: relative-phase Toffoli (Maslov 2016).
///
/// Implements CCX up to relative phases on |01,*⟩ and |10,*⟩ subspaces.
/// Uses 3 CX gates (vs 6 for standard Toffoli). The relative phases cancel
/// in specific compute-uncompute patterns with CLEAN ancillae.
///
/// Gate sequence (9 gates: 2 H, 2 T, 2 Tdg, 3 CX):
///   H(target), T(target),
///   CX(c1, target), Tdg(target),
///   CX(c0, target), T(target),
///   CX(c1, target), Tdg(target),
///   H(target)
fn rccx(c0: QWire, c1: QWire, target: QWire) -> Vec<Op> {
    vec![
        h(target),
        t_gate(target),
        cx(c1, target),
        tdg(target),
        cx(c0, target),
        t_gate(target),
        cx(c1, target),
        tdg(target),
        h(target),
    ]
}

/// "Action gadget" — the first half of RCCX (used by Iten dirty-ancilla algorithm).
///
/// action_gadget(c0, c1, target):
///   H(target), T(target), CX(c0, target), Tdg(target), CX(c1, target)
///
/// Together with reset_gadget, this constitutes one RCCX:
///   action_gadget + reset_gadget = RCCX
fn action_gadget(c0: QWire, c1: QWire, target: QWire) -> Vec<Op> {
    vec![h(target), t_gate(target), cx(c0, target), tdg(target), cx(c1, target)]
}

/// "Reset gadget" — the second half of RCCX (used by Iten dirty-ancilla algorithm).
///
/// reset_gadget(c0, c1, target):
///   CX(c1, target), T(target), CX(c0, target), Tdg(target), H(target)
fn reset_gadget(c0: QWire, c1: QWire, target: QWire) -> Vec<Op> {
    vec![cx(c1, target), t_gate(target), cx(c0, target), tdg(target), h(target)]
}

/// MCX with dirty ancillae (Iten et al. 2016, Lemma 8 / Qiskit synth_mcx_n_dirty_i15).
///
/// Decomposes MCX with m = controls.len() controls using m-2 dirty ancilla
/// qubits (`dirty` slice, any initial state including superposition; restored
/// after use).
///
/// Requires: controls.len() >= 2.
///
/// For m == 2: standard Toffoli.
/// For m == 3: 4-Toffoli construction (24 CX), correct for dirty ancilla.
/// For m >= 4: double-pass action/reset cascade (Iten 2016), ~8m CX.
///
/// The algorithm uses TWO passes over the cascade. Each pass:
///   1. `Toffoli(c[m-1], d[m-3], target)`    — fires when controls[-1] AND dirty[-1] set
///   2. action_gadget cascade (reverse order)
///   3. `RCCX(c[0], c[1], d[0])`
///   4. reset_gadget cascade (forward order)
///
/// The two passes together produce the exact MCX action despite dirty ancillae.
fn mcx_dirty(controls: &[QWire], target: QWire, dirty: &[QWire]) -> Vec<Op> {
    let m = controls.len();
    debug_assert!(m >= 2, "mcx_dirty requires >= 2 controls");

    match m {
        2 => {
            // Standard Toffoli — always exact.
            toffoli(controls[0], controls[1], target)
        }
        3 => {
            // 4-Toffoli construction for 1 dirty ancilla.
            // Net effect: target XOR AND(c0,c1,c2) regardless of dirty state.
            //   Toffoli(c0, c1, d0)  → d0 = d0 XOR AND(c0,c1)
            //   Toffoli(c2, d0, t)   → t = t XOR AND(c2, d0_new)
            //   Toffoli(c0, c1, d0)  → restore d0
            //   Toffoli(c2, d0, t)   → t XOR AND(c2, d0_orig) again
            //   net: t XOR (c2 AND AND(c0,c1) XOR c2 AND d0) XOR (c2 AND d0)
            //      = t XOR c2 AND AND(c0,c1) = t XOR AND(c0,c1,c2) ✓
            debug_assert!(!dirty.is_empty(), "mcx_dirty(m=3) needs 1 dirty ancilla");
            let d0 = dirty[0];
            let mut ops = Vec::new();
            ops.extend(toffoli(controls[0], controls[1], d0));
            ops.extend(toffoli(controls[2], d0, target));
            ops.extend(toffoli(controls[0], controls[1], d0));
            ops.extend(toffoli(controls[2], d0, target));
            ops
        }
        _ => {
            // m >= 4: Iten 2016 double-pass algorithm.
            // Uses m-2 dirty ancillae (in dirty[0..m-3]).
            debug_assert!(
                dirty.len() >= m - 2,
                "mcx_dirty: need {} dirty ancillae, got {}",
                m - 2,
                dirty.len()
            );
            let mut ops = Vec::new();
            for _pass in 0..2 {
                // Core Toffoli: fires when c[m-1] AND d[m-3] are both 1.
                ops.extend(toffoli(controls[m - 1], dirty[m - 3], target));

                // Action gadget cascade (reverse order, i from m-4 down to 0):
                for i in (0..(m - 3)).rev() {
                    ops.extend(action_gadget(controls[i + 2], dirty[i], dirty[i + 1]));
                }

                // RCCX at the bottom of the chain:
                ops.extend(rccx(controls[0], controls[1], dirty[0]));

                // Reset gadget cascade (forward order, i from 0 to m-4):
                for i in 0..(m - 3) {
                    ops.extend(reset_gadget(controls[i + 2], dirty[i], dirty[i + 1]));
                }
            }
            ops
        }
    }
}

/// MCX with one ancilla qubit (Barenco 1995 Lemma 7.3 + Iten 2016).
///
/// Decomposes MCX with m = controls.len() >= 3 controls using one ancilla.
/// For m = 3 it must start in |0⟩ (relative-phase Toffolis compute into
/// it). For m >= 4 it may be in any state: 4 calls to mcx_dirty, each exact,
/// with the two halves of controls providing dirty ancillae for each other,
/// XOR AND(first half) into the ancilla and back, and AND(second half,
/// ancilla) into the target twice, which leaves the target XOR AND(all
/// controls) whatever the ancilla held.
///
/// Gate count: roughly 4 × mcx_dirty(m/2) ≈ 4 × 8(m/2) = 16m CX.
fn mcx_with_one_ancilla(controls: &[QWire], target: QWire, ancilla: QWire) -> Vec<Op> {
    let m = controls.len();
    debug_assert!(m >= 3, "mcx_with_one_ancilla requires >= 3 controls");

    if m == 3 {
        // Special case from spec section 5 for n=4 MCZ, 3 controls:
        // RCCX(c0,c1,anc) + Toffoli(c2,anc,target) + RCCX(c0,c1,anc)
        // Correct because ancilla starts clean (|0>).
        let mut ops = rccx(controls[0], controls[1], ancilla);
        ops.extend(toffoli(controls[2], ancilla, target));
        ops.extend(rccx(controls[0], controls[1], ancilla));
        return ops;
    }

    let k = m.div_ceil(2); // k = ceil(m/2)
    let first = &controls[..k]; // first half controls
    let second = &controls[k..]; // second half controls

    let mut ops = Vec::new();

    // Step 1: AND first half into ancilla, using second as dirty.
    // ancilla starts clean (|0>) so mcx_dirty is correct for any initial state of second.
    ops.extend(mcx_dirty(first, ancilla, second));

    // Step 2: MCX conditioned on second ++ [ancilla] → target, using first as dirty.
    // After step 1, ancilla = AND(first) if first is all-1 (w/ dirty second).
    // With Iten's dirty ancilla algorithm, this correctly computes:
    //   target XOR AND(second, ancilla) = target XOR AND(second, AND(first)) = target XOR AND(all controls)
    let second_plus_anc: Vec<QWire> =
        second.iter().copied().chain(std::iter::once(ancilla)).collect();
    ops.extend(mcx_dirty(&second_plus_anc, target, first));

    // Step 3: Uncompute ancilla (identical to step 1).
    ops.extend(mcx_dirty(first, ancilla, second));

    // Step 4: Repeat step 2 (required for exact Barenco 4-step construction).
    ops.extend(mcx_dirty(&second_plus_anc, target, first));

    ops
}

// =============================================================================
// Public decomposers
// =============================================================================

/// Decompose a multi-controlled-Z gate on the given wires.
///
/// MCZ flips the phase of |1...1⟩.
///
/// | n | Method                                         | CX count  |
/// |---|------------------------------------------------|-----------|
/// | 0 | no-op                                          | 0         |
/// | 1 | Rz(π)                                          | 0         |
/// | 2 | CZ(w0, w1)                                     | 0         |
/// | 3 | H(w2) · Toffoli · H(w2)                        | 6         |
/// | 4 | H(w3) · RCCX · Toffoli · RCCX · H(w3)         | 12        |
/// | ≥4, no ancilla | diagonal synthesis of diag(1,…,1,−1) | O(n·2^n) |
/// | ≥5 | H(wn-1) · mcx_with_one_ancilla · H(wn-1)     | ~16(n-1)  |
///
/// n = 4 needs a clean ancilla; n >= 5 borrows a dirty one if offered
/// (see [`Ancillas::for_mcx`]).
pub(super) fn decompose_mcz(wires: &[QWire], ancilla: Ancillas) -> Vec<Op> {
    let n = wires.len();
    match n {
        0 => vec![],
        1 => {
            // Z gate on single qubit = phase flip on |1⟩; Z = e^{i*pi/2} Rz(pi)
            vec![rz(wires[0], PI), Op::GlobalPhase(PI / 2.0)]
        }
        2 => {
            // CZ gate
            vec![cz(wires[0], wires[1])]
        }
        3 => {
            // MCZ = H(target) · Toffoli(c0, c1, target) · H(target)
            let mut ops = vec![h(wires[2])];
            ops.extend(toffoli(wires[0], wires[1], wires[2]));
            ops.push(h(wires[2]));
            ops
        }
        _ if ancilla.for_mcx(n - 1).is_none() => {
            // n >= 4 without a usable ancilla: synthesise diag(1, ..., 1, -1)
            // directly (exponential in n, but correct).
            let mut phases = vec![0.0f64; 1usize << n];
            phases[(1usize << n) - 1] = PI;
            diagonal_to_gates(wires, &phases)
        }
        _ => {
            // H(wn-1) · MCX(w0..wn-2 -> wn-1) · H(wn-1); with n = 4 the MCX is
            // RCCX(w0,w1,a) · Toffoli(w2,a,w3) · RCCX(w0,w1,a), 12 CX.
            let target = wires[n - 1];
            let mut ops = vec![h(target)];
            ops.extend(decompose_multi_cx(&wires[..n - 1], target, ancilla));
            ops.push(h(target));
            ops
        }
    }
}

/// Decompose a multi-controlled-X gate.
///
/// | controls | Method                                |
/// |----------|---------------------------------------|
/// | 0        | X(target)                             |
/// | 1        | CX(c0, target)                        |
/// | 2        | Toffoli(c0, c1, target)               |
/// | ≥ 3      | mcx_with_one_ancilla (if ancilla)     |
/// | ≥ 3      | fallback via decompose_mcz (no ancilla)|
///
/// 3 controls need a clean ancilla, 4 or more borrow a dirty one if offered
/// ([`Ancillas::for_mcx`]).
pub(super) fn decompose_multi_cx(controls: &[QWire], target: QWire, ancilla: Ancillas) -> Vec<Op> {
    let n = controls.len();
    match n {
        0 => vec![x(target)],
        1 => vec![cx(controls[0], target)],
        2 => toffoli(controls[0], controls[1], target),
        _ => {
            if let Some(anc) = ancilla.for_mcx(n) {
                mcx_with_one_ancilla(controls, target, anc)
            } else {
                // Fallback: no ancilla available. Use the Gray-code diagonal
                // decomposition (exponential but correct for small n).
                // MCX = H(tgt) · MCZ(controls ++ [tgt]) · H(tgt)
                // MCZ expressed as diagonal with phase pi on |1..1⟩.
                let all_wires: Vec<QWire> =
                    controls.iter().copied().chain(std::iter::once(target)).collect();
                let m = all_wires.len();
                let dim = 1usize << m;
                let mut phases = vec![0.0f64; dim];
                phases[dim - 1] = PI;
                let mut ops = vec![h(target)];
                ops.extend(diagonal_to_gates(&all_wires, &phases));
                ops.push(h(target));
                ops
            }
        }
    }
}

/// Decompose the Diffuse (Grover diffusion) kernel.
///
/// D = H^n · X^n · MCZ · X^n · H^n
pub fn decompose_diffuse(wires: &[QWire], ancilla: Ancillas) -> Result<Vec<Op>, MicroError> {
    let n = wires.len();
    if n == 0 {
        return Ok(vec![]);
    }

    let mut ops = Vec::new();

    // Step 1: H on all wires
    for &w in wires {
        ops.push(h(w));
    }

    // Step 2: X on all wires
    for &w in wires {
        ops.push(x(w));
    }

    // Step 3: MCZ
    ops.extend(decompose_mcz(wires, ancilla));

    // Step 4: X on all wires
    for &w in wires {
        ops.push(x(w));
    }

    // Step 5: H on all wires
    for &w in wires {
        ops.push(h(w));
    }

    // Steps 1-5 give H X MCZ X H = I - 2|s><s|, the negative of the
    // kernel's inversion about the mean 2|s><s| - I.
    ops.push(Op::GlobalPhase(PI));

    Ok(ops)
}

// =============================================================================
// Kernel: GroverIter
// =============================================================================

/// Decompose the GroverIter kernel: Oracle + Diffusion.
///
/// The oracle marks each distinct target once: a target listed twice is
/// marked once, as the simulator's kernel has it.
pub fn decompose_grover(
    wires: &[QWire],
    targets: &[usize],
    ancilla: Ancillas,
) -> Result<Vec<Op>, MicroError> {
    let n = wires.len();
    if n == 0 {
        return Err(MicroError::DecompositionFailed {
            kernel: KernelId::GroverIter,
            detail: "requires >= 1 wire".to_string(),
        });
    }

    let dim = 1usize << n;

    if targets.is_empty() {
        return Err(MicroError::DecompositionFailed {
            kernel: KernelId::GroverIter,
            detail: "no targets specified".to_string(),
        });
    }

    for &t in targets {
        if t >= dim {
            return Err(MicroError::DecompositionFailed {
                kernel: KernelId::GroverIter,
                detail: format!("target {} >= dimension {}", t, dim),
            });
        }
    }

    // Each oracle flips its target's sign, so a target listed twice would be
    // flipped back.
    let mut distinct = targets.to_vec();
    distinct.sort_unstable();
    distinct.dedup();

    let mut ops = Vec::new();

    // Oracle phase: for each target, flip its sign using X + MCZ + X
    for &target in &distinct {
        // Apply X to each qubit where the target bit is 0
        for (i, &wire) in wires.iter().enumerate() {
            let bit_pos = n - 1 - i; // big-endian: qubit i corresponds to bit n-1-i
            if (target >> bit_pos) & 1 == 0 {
                ops.push(x(wire));
            }
        }

        // MCZ on all wires (ancilla shared across oracle and diffusion)
        ops.extend(decompose_mcz(wires, ancilla));

        // Undo X gates
        for (i, &wire) in wires.iter().enumerate() {
            let bit_pos = n - 1 - i;
            if (target >> bit_pos) & 1 == 0 {
                ops.push(x(wire));
            }
        }
    }

    // Diffusion phase
    ops.extend(decompose_diffuse(wires, ancilla)?);

    Ok(ops)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::super::tests::{gate_sequence_unitary, unitaries_equal};
    use super::*;
    use cqam_core::circuit_ir::QWire;
    use cqam_core::complex::C64;

    // -----------------------------------------------------------------------
    // Helper: count CX gates in a Vec<Op>
    // -----------------------------------------------------------------------

    fn count_cx(ops: &[Op]) -> usize {
        use cqam_core::circuit_ir::{ApplyGate2q, Gate2q};
        ops.iter()
            .filter(|op| matches!(op, Op::Gate2q(ApplyGate2q { gate: Gate2q::Cx, .. })))
            .count()
    }

    // -----------------------------------------------------------------------
    // Helper: build the ideal MCZ matrix (diag(1,...,1,-1)) for n qubits
    // -----------------------------------------------------------------------

    fn mcz_matrix(n: usize) -> Vec<C64> {
        let dim = 1usize << n;
        let mut m = vec![C64::ZERO; dim * dim];
        for i in 0..dim {
            m[i * dim + i] = C64::ONE;
        }
        m[(dim - 1) * dim + (dim - 1)] = C64(-1.0, 0.0);
        m
    }

    // -----------------------------------------------------------------------
    // RCCX: self-inverse test
    // -----------------------------------------------------------------------

    #[test]
    fn test_rccx_self_inverse() {
        // Apply RCCX twice on 3 qubits; result should be identity.
        let c0 = QWire(0);
        let c1 = QWire(1);
        let t = QWire(2);
        let mut ops = rccx(c0, c1, t);
        ops.extend(rccx(c0, c1, t));
        let u = gate_sequence_unitary(&ops, 3);
        // Identity 8x8
        let dim = 8;
        let mut expected = vec![C64::ZERO; dim * dim];
        for i in 0..dim {
            expected[i * dim + i] = C64::ONE;
        }
        assert!(unitaries_equal(&u, &expected, 1e-9), "RCCX applied twice should equal identity");
    }

    // -----------------------------------------------------------------------
    // RCCX: computational-basis action (maps |110⟩ ↔ |111⟩)
    // -----------------------------------------------------------------------

    #[test]
    fn test_rccx_computational_action() {
        let c0 = QWire(0);
        let c1 = QWire(1);
        let t = QWire(2);
        let ops = rccx(c0, c1, t);
        let u = gate_sequence_unitary(&ops, 3);
        let dim = 8;
        // |110⟩ = index 6 (big-endian), |111⟩ = index 7
        // Column 6 of U should map |110⟩ → |111⟩ (up to phase)
        let col6_row7 = u[7 * dim + 6];
        assert!(
            col6_row7.norm() > 0.99,
            "RCCX should flip |110⟩ ↔ |111⟩, got amplitude {col6_row7:?}"
        );
        let col7_row6 = u[6 * dim + 7];
        assert!(
            col7_row6.norm() > 0.99,
            "RCCX should flip |110⟩ ↔ |111⟩ (reverse), got amplitude {col7_row6:?}"
        );
    }

    // -----------------------------------------------------------------------
    // MCZ unitary equivalence: n = 2, 3
    // (No ancilla needed for these cases)
    // -----------------------------------------------------------------------

    #[test]
    fn test_mcz_n2() {
        let wires = [QWire(0), QWire(1)];
        let ops = decompose_mcz(&wires, Ancillas::NONE);
        let u = gate_sequence_unitary(&ops, 2);
        let expected = mcz_matrix(2);
        assert!(unitaries_equal(&u, &expected, 1e-9), "MCZ(n=2) unitary mismatch");
    }

    #[test]
    fn test_mcz_n3() {
        let wires = [QWire(0), QWire(1), QWire(2)];
        let ops = decompose_mcz(&wires, Ancillas::NONE);
        let u = gate_sequence_unitary(&ops, 3);
        let expected = mcz_matrix(3);
        assert!(unitaries_equal(&u, &expected, 1e-9), "MCZ(n=3) unitary mismatch");
    }

    // -----------------------------------------------------------------------
    // MCZ unitary equivalence: n = 4, 5
    // (Ancilla = QWire(n), simulate on n+1 qubits, project onto ancilla=|0⟩)
    // -----------------------------------------------------------------------

    fn mcz_ancilla_test(n: usize) {
        let wires: Vec<QWire> = (0..n).map(|i| QWire(i as u32)).collect();
        let ancilla = QWire(n as u32);
        let ops = decompose_mcz(&wires, Ancillas::clean(ancilla));
        let total_qubits = n + 1; // ancilla is the last qubit (LSB in big-endian)
        let u = gate_sequence_unitary(&ops, total_qubits as u8);

        // Extract the n-qubit unitary by projecting onto ancilla = |0⟩.
        // Ancilla = QWire(n) is qubit index n (LSB = bit 0 of state index).
        // ancilla=0 → even-indexed basis states (last bit = 0).
        let dim_full = 1usize << total_qubits;
        let dim_n = 1usize << n;

        let indices: Vec<usize> = (0..dim_full).filter(|i| i % 2 == 0).collect();
        assert_eq!(indices.len(), dim_n);

        let mut proj = vec![C64::ZERO; dim_n * dim_n];
        for (ri, &row) in indices.iter().enumerate() {
            for (ci, &col) in indices.iter().enumerate() {
                proj[ri * dim_n + ci] = u[row * dim_full + col];
            }
        }

        let expected = mcz_matrix(n);
        assert!(
            unitaries_equal(&proj, &expected, 1e-9),
            "MCZ(n={n}) unitary mismatch (ancilla projection)"
        );
    }

    #[test]
    fn test_mcz_n4() {
        mcz_ancilla_test(4);
    }

    #[test]
    fn test_mcz_n5() {
        mcz_ancilla_test(5);
    }

    // -----------------------------------------------------------------------
    // MCX equivalence: n = 3, 4 controls with ancilla
    // -----------------------------------------------------------------------

    fn mcx_matrix(n_controls: usize) -> Vec<C64> {
        // MCX on (n_controls + 1) qubits: identity except |1..10⟩ ↔ |1..11⟩
        let total = n_controls + 1;
        let dim = 1usize << total;
        let mut m = vec![C64::ZERO; dim * dim];
        for i in 0..dim {
            m[i * dim + i] = C64::ONE;
        }
        // |1..10⟩ = dim-2, |1..11⟩ = dim-1
        m[(dim - 2) * dim + (dim - 2)] = C64::ZERO;
        m[(dim - 1) * dim + (dim - 1)] = C64::ZERO;
        m[(dim - 2) * dim + (dim - 1)] = C64::ONE;
        m[(dim - 1) * dim + (dim - 2)] = C64::ONE;
        m
    }

    fn mcx_ancilla_test(n_controls: usize) {
        let controls: Vec<QWire> = (0..n_controls).map(|i| QWire(i as u32)).collect();
        let target = QWire(n_controls as u32);
        let ancilla = QWire((n_controls + 1) as u32);
        let ops = decompose_multi_cx(&controls, target, Ancillas::clean(ancilla));
        let total_qubits = n_controls + 2; // +1 target, +1 ancilla
        let u = gate_sequence_unitary(&ops, total_qubits as u8);

        // Project out ancilla (last qubit, ancilla=|0⟩ → even indices)
        let dim_full = 1usize << total_qubits;
        let dim_n = 1usize << (n_controls + 1);
        let indices: Vec<usize> = (0..dim_full).filter(|i| i % 2 == 0).collect();
        assert_eq!(indices.len(), dim_n);

        let mut proj = vec![C64::ZERO; dim_n * dim_n];
        for (ri, &row) in indices.iter().enumerate() {
            for (ci, &col) in indices.iter().enumerate() {
                proj[ri * dim_n + ci] = u[row * dim_full + col];
            }
        }

        let expected = mcx_matrix(n_controls);
        assert!(
            unitaries_equal(&proj, &expected, 1e-9),
            "MCX({n_controls} controls) unitary mismatch"
        );
    }

    /// A dirty ancilla is used only where any state of it works: an MCX with
    /// 3 controls leaves it alone (no clean one offered, it falls back), with
    /// 4 and 5 controls uses it. Either way the gates are exactly
    /// MCX x identity on it, so they act correctly whatever it holds.
    #[test]
    fn test_mcx_with_a_dirty_ancilla_is_exact() {
        for m in [3usize, 4, 5] {
            let controls: Vec<QWire> = (0..m as u32).map(QWire).collect();
            let (target, dirty) = (QWire(m as u32), QWire(m as u32 + 1));
            let ancillas = Ancillas { clean: None, dirty: Some(dirty) };
            let ops = decompose_multi_cx(&controls, target, ancillas);
            let touches = ops.iter().any(|op| match op {
                Op::Gate1q(g) => g.wire == dirty,
                Op::Gate2q(g) => g.wire_a == dirty || g.wire_b == dirty,
                _ => false,
            });
            assert_eq!(touches, m >= 4, "{m} controls");
            // The dirty wire is the LSB: MCX x I.
            let (mcx, dim) = (mcx_matrix(m), 1usize << (m + 1));
            let mut want = vec![C64::ZERO; 4 * dim * dim];
            for (r, c, a) in
                (0..dim).flat_map(|r| (0..dim).flat_map(move |c| [(r, c, 0), (r, c, 1)]))
            {
                want[(r << 1 | a) * 2 * dim + (c << 1 | a)] = mcx[r * dim + c];
            }
            let u = gate_sequence_unitary(&ops, m as u8 + 2);
            assert!(unitaries_equal(&u, &want, 1e-10), "{m} controls");
        }
    }

    #[test]
    fn test_mcx_n3_controls() {
        mcx_ancilla_test(3);
    }

    #[test]
    fn test_mcx_n4_controls() {
        mcx_ancilla_test(4);
    }

    // -----------------------------------------------------------------------
    // Gate count regression: MCZ(16) should produce far fewer CX than old
    // diagonal_to_gates approach (old: 917,508 CX, new: O(n))
    // -----------------------------------------------------------------------

    #[test]
    fn test_mcz_n16_gate_count() {
        let wires: Vec<QWire> = (0..16u32).map(QWire).collect();
        let ancilla = QWire(16);
        let ops = decompose_mcz(&wires, Ancillas::clean(ancilla));
        let cx_count = count_cx(&ops);
        // Old diagonal: 917,508 CX. New V-chain: << 5000.
        assert!(cx_count < 5000, "MCZ(16) should use < 5000 CX gates, got {cx_count}");
        assert!(ops.len() < 20_000, "MCZ(16) should use < 20,000 total gates, got {}", ops.len());
    }

    // -----------------------------------------------------------------------
    // Grover integration: n=4 and n=5 complete without panic and produce
    // a bounded gate count
    // -----------------------------------------------------------------------

    #[test]
    fn test_grover_n4_completes() {
        let wires: Vec<QWire> = (0..4u32).map(QWire).collect();
        let ancilla = QWire(4);
        let ops = decompose_grover(&wires, &[0b1111], Ancillas::clean(ancilla)).unwrap();
        assert!(ops.len() < 50_000, "Grover(n=4) produced too many gates: {}", ops.len());
    }

    #[test]
    fn test_grover_n5_completes() {
        let wires: Vec<QWire> = (0..5u32).map(QWire).collect();
        let ancilla = QWire(5);
        let ops = decompose_grover(&wires, &[0b11111], Ancillas::clean(ancilla)).unwrap();
        assert!(ops.len() < 50_000, "Grover(n=5) produced too many gates: {}", ops.len());
    }

    #[test]
    fn test_mcz_without_ancilla_is_exact() {
        // n >= 4 used to panic without an ancilla; it now synthesises the
        // diagonal directly.
        for n in [4usize, 5] {
            let wires: Vec<QWire> = (0..n as u32).map(QWire).collect();
            let ops = decompose_mcz(&wires, Ancillas::NONE);
            let u = gate_sequence_unitary(&ops, n as u8);
            let dim = 1usize << n;
            for r in 0..dim {
                for c in 0..dim {
                    let want = if r != c {
                        C64::ZERO
                    } else if r == dim - 1 {
                        C64(-1.0, 0.0)
                    } else {
                        C64::ONE
                    };
                    assert!((u[r * dim + c] - want).norm() < 1e-10, "n={n} entry ({r},{c})");
                }
            }
        }
    }
}
