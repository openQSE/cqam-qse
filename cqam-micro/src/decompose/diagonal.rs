//! DiagonalUnitary kernel decomposer.
//!
//! Implements the Walsh-Hadamard Rz+CNOT synthesis for diagonal unitary
//! matrices, as a Gray-code parity network (Welch, Greenbaum, Mostame and
//! Aspuru-Guzik, "Efficient quantum circuits for diagonal unitaries without
//! ancillas", New J. Phys. 16, 2014): 2^n - 2 CX gates and at most 2^n - 1
//! Rz gates on n qubits.

use super::helpers::{cx, rz};
use crate::error::MicroError;
use cqam_core::circuit_ir::{Op, QWire};
use cqam_core::complex::C64;
use cqam_core::instruction::KernelId;

// =============================================================================
// Kernel: DiagonalUnitary
// =============================================================================

/// Decompose a diagonal unitary using the Walsh-Hadamard Rz+CNOT synthesis.
pub fn decompose_diagonal_unitary(
    wires: &[QWire],
    diagonal: &[C64],
) -> Result<Vec<Op>, MicroError> {
    let n = wires.len();
    if n == 0 {
        return Ok(vec![]);
    }
    let dim = 1usize << n;
    if diagonal.len() != dim {
        return Err(MicroError::DecompositionFailed {
            kernel: KernelId::DiagonalUnitary,
            detail: format!("expected {} entries, got {}", dim, diagonal.len()),
        });
    }
    // The entries have unit modulus (KernelSpec::decode checks), so each is
    // e^{i*phase}.
    let phases: Vec<f64> = diagonal.iter().map(|d| d.1.atan2(d.0)).collect();
    Ok(diagonal_to_gates(wires, &phases))
}

/// Convert a phase vector into an Rz+CNOT gate sequence implementing
/// the diagonal unitary `diag(e^{i*phases[0]}, ..., e^{i*phases[2^n-1]})`.
///
/// Uses the Walsh-Hadamard synthesis; the mean phase is emitted as a
/// GlobalPhase, so the sequence is exact.
///
/// Convention: `wires[0]` is the MSB qubit. `phases[k]` is indexed where
/// the MSB of k corresponds to `wires[0]` and LSB to `wires[n-1]`.
pub(super) fn diagonal_to_gates(wires: &[QWire], phases: &[f64]) -> Vec<Op> {
    let n = wires.len();
    if n == 0 || phases.is_empty() {
        return vec![];
    }
    let dim = 1usize << n;
    assert_eq!(phases.len(), dim, "phases length must equal 2^n");

    // Compute Walsh-Hadamard coefficients alpha[k] such that:
    //   phases[j] = sum_k alpha[k] * (-1)^{popcount(j & k)}
    //
    // Each alpha[k] (for k >= 1) corresponds to the operator
    //   exp(i * alpha[k] * Z_{b0} otimes ... otimes Z_{bm-1})
    // where {b0,...,bm-1} are the bits set in k.
    //
    // Each term is an Rz on a wire holding the parity of the bits in k
    // (see gray_code_synthesis).
    //
    // Rz convention: Rz(t) = diag(e^{-it/2}, e^{+it/2}).
    // For a target qubit holding parity p = parity(j & k) in {0,1}:
    //   p=0 → phase e^{-i*(-alpha)} = e^{+i*alpha} = exp(i*alpha*(-1)^0). ✓
    //   p=1 → phase e^{+i*(-alpha)} = e^{-i*alpha} = exp(i*alpha*(-1)^1). ✓
    // So Rz(-2*alpha) correctly implements exp(i*alpha*(-1)^{parity}).
    let alpha = wht_coefficients(phases);
    let mut ops = gray_code_synthesis(wires, &alpha);
    // alpha[0] is the mean phase, common to every basis state.
    ops.push(Op::GlobalPhase(alpha[0]));
    ops
}

/// Compute Walsh-Hadamard coefficients.
/// `alpha[k] = (1/dim) * sum_j phases[j] * (-1)^{popcount(j & k)}`
fn wht_coefficients(phases: &[f64]) -> Vec<f64> {
    let dim = phases.len();
    let mut alpha = phases.to_vec();
    // In-place fast Walsh-Hadamard transform (butterfly).
    let mut h = 1;
    while h < dim {
        for i in (0..dim).step_by(h * 2) {
            for j in i..(i + h) {
                let x = alpha[j];
                let y = alpha[j + h];
                alpha[j] = x + y;
                alpha[j + h] = x - y;
            }
        }
        h *= 2;
    }
    // Normalize.
    let inv_dim = 1.0 / dim as f64;
    for a in alpha.iter_mut() {
        *a *= inv_dim;
    }
    alpha
}

/// Gray-code parity network for the terms `alpha[1..]` of a Walsh-Hadamard
/// expansion: each term k becomes `Rz(-2 alpha[k])` on a wire holding the
/// parity of the bits set in k (bit b is wire `wires[n-1-b]`).
///
/// The terms whose highest bit is t are taken together, on the wire of bit
/// t: the lower bits of their k, in Gray-code order, change by one bit from
/// each term to the next, so one CX from that bit's wire updates the parity
/// the wire holds. The last code word has only bit t-1 set, so one more CX
/// restores the wire. That is 2^t CX gates for t >= 1, and 2^n - 2 in all,
/// against n 2^n - 2^(n+1) + 2 for computing each parity separately (34
/// against 14 on four qubits). A group with no nonzero term but its
/// one-qubit one needs no CX.
fn gray_code_synthesis(wires: &[QWire], alpha: &[f64]) -> Vec<Op> {
    let n = wires.len();
    let wire = |b: usize| wires[n - 1 - b];
    let mut ops = Vec::new();
    for t in 0..n {
        let terms = 1usize << t;
        let angle = |i: usize| -2.0 * alpha[(i ^ (i >> 1)) | terms];
        if (1..terms).all(|i| angle(i).abs() <= 1e-15) {
            // Only the one-qubit term, which needs no parity.
            if angle(0).abs() > 1e-15 {
                ops.push(rz(wire(t), angle(0)));
            }
            continue;
        }
        for i in 0..terms {
            if i > 0 {
                // Code words i-1 and i differ in the lowest set bit of i.
                ops.push(cx(wire(i.trailing_zeros() as usize), wire(t)));
            }
            if angle(i).abs() > 1e-15 {
                ops.push(rz(wire(t), angle(i)));
            }
        }
        if t > 0 {
            ops.push(cx(wire(t - 1), wire(t)));
        }
    }
    ops
}
