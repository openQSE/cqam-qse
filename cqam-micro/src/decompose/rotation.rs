//! Rotate, PhaseShift, and ControlledU kernel decomposers.

use super::controlled::add_control;
use super::helpers::{cx, rz};
use super::{Ancillas, decompose_spec};
use crate::error::MicroError;
use cqam_core::circuit_ir::{Op, QWire};
use cqam_core::complex::C64;
use cqam_core::instruction::KernelId;
use cqam_core::kernel_spec::{ControlledUSpec, KernelSpec};

// =============================================================================
// Kernel: Rotate
// =============================================================================

/// Decompose the Rotate kernel diag(e^{i*theta*k}): Rz(theta * 2^{n-1-j}) on
/// each qubit j.
pub fn decompose_rotate(wires: &[QWire], theta: f64) -> Vec<Op> {
    binary_phase_ramp(wires, theta)
}

/// `diag(e^{i*theta*k})` over the wires (`wires[0]` = MSB), exactly.
///
/// The phase of basis state k is theta * sum_j 2^{n-1-j} k_j, one phase gate
/// P(theta * 2^{n-1-j}) per qubit. Each is emitted as Rz, which is P times
/// e^{-i*angle/2}; the GlobalPhase restores the sum of those factors,
/// theta * (2^n - 1) / 2.
fn binary_phase_ramp(wires: &[QWire], theta: f64) -> Vec<Op> {
    let n = wires.len();
    let mut ops: Vec<Op> = wires
        .iter()
        .enumerate()
        .map(|(j, &w)| rz(w, theta * (1u64 << (n - 1 - j)) as f64))
        .collect();
    if n > 0 {
        ops.push(Op::GlobalPhase(theta * ((1u64 << n) - 1) as f64 / 2.0));
    }
    ops
}

// =============================================================================
// Kernel: PhaseShift
// =============================================================================

/// Decompose the PhaseShift kernel: same as Rotate with theta = |amplitude|.
pub fn decompose_phase_shift(wires: &[QWire], amplitude: C64) -> Vec<Op> {
    binary_phase_ramp(wires, amplitude.norm())
}

// =============================================================================
// Kernel: ControlledU
// =============================================================================

/// Decompose the ControlledU kernel: the sub-kernel, raised to 2^power, on the
/// target wires, controlled by the control wire.
///
/// Controlled Rotate and PhaseShift (the QPE sub-kernels) become controlled
/// phase ramps directly; every other sub-kernel is decomposed to standard
/// gates and a control added to each gate.
///
/// `ancilla` holds the program's spare wires ([`Ancillas`]); the sub-kernel
/// uses them when it acts on >= 4 targets. Neither is the control: the
/// dirty one is a wire the whole ControlledU does not act on.
pub fn decompose_controlled_u(
    wires: &[QWire],
    cu: &ControlledUSpec,
    ancilla: Ancillas,
) -> Result<Vec<Op>, MicroError> {
    let n = wires.len();
    let control = cu.control as usize;
    if n < 2 || control >= n {
        return Err(MicroError::DecompositionFailed {
            kernel: KernelId::ControlledU,
            detail: format!("control qubit {} needs a register of >= 2 wires, got {}", control, n),
        });
    }
    let ctrl_wire = wires[control];

    // The targets are the last `target_count` wires other than the control.
    let others: Vec<QWire> =
        wires.iter().enumerate().filter(|&(i, _)| i != control).map(|(_, &w)| w).collect();
    let t = (cu.target_count(n as u8) as usize).min(others.len());
    let targets = &others[others.len() - t..];

    let scale = (1u64 << cu.power) as f64;
    match &*cu.sub {
        // A controlled phase CP(theta * 2^{t-1-j}) per target j.
        KernelSpec::Rotate { theta } => {
            Ok(controlled_phase_ramp(ctrl_wire, targets, theta * scale))
        }
        KernelSpec::PhaseShift { amplitude } => {
            Ok(controlled_phase_ramp(ctrl_wire, targets, amplitude.norm() * scale))
        }
        sub => {
            let powered = decompose_power_of_two(targets, sub, cu.power, ancilla)?;
            add_control(ctrl_wire, &powered)
        }
    }
}

/// Controlled diag(e^{i*theta*k}) over the target wires: CP(theta * 2^{t-1-j})
/// from the control to target j.
///
/// Each CP is Rz(a/2) on the target, CX, Rz(-a/2) on the target, CX and
/// Rz(a/2) on the control, which equals e^{-i*a/4} CP(a); the GlobalPhase
/// makes the sequence exact.
fn controlled_phase_ramp(ctrl_wire: QWire, targets: &[QWire], theta: f64) -> Vec<Op> {
    let t_n = targets.len();
    let mut ops = Vec::new();
    for (j, &tgt_wire) in targets.iter().enumerate() {
        let angle = theta * (1u64 << (t_n - 1 - j)) as f64;
        ops.push(rz(tgt_wire, angle / 2.0));
        ops.push(cx(ctrl_wire, tgt_wire));
        ops.push(rz(tgt_wire, -angle / 2.0));
        ops.push(cx(ctrl_wire, tgt_wire));
        ops.push(rz(ctrl_wire, angle / 2.0));
        ops.push(Op::GlobalPhase(angle / 4.0));
    }
    ops
}

/// Largest gate count `decompose_power_of_two` builds by repeating a circuit.
const MAX_REPEATED_OPS: usize = 1 << 18;

/// Standard gates for U^(2^power), U being `spec` on `wires`.
///
/// Powers are folded wherever the algebra of the decomposed circuit allows,
/// so the result equals repeating that circuit 2^power times without growing
/// with it:
/// - Fourier and FourierInv: F^2 is the permutation |x> -> |-x mod N> and
///   F^4 = I.
/// - Diffuse (inversion about the mean) and Entangle (CX) are involutions.
/// - Permutation: the table is squared `power` times.
/// - DiagonalUnitary: each entry is squared `power` times.
/// - GroverIter has no such identity; its circuit is repeated 2^power times,
///   up to MAX_REPEATED_OPS gates.
fn decompose_power_of_two(
    wires: &[QWire],
    spec: &KernelSpec,
    power: u32,
    ancilla: Ancillas,
) -> Result<Vec<Op>, MicroError> {
    let once = |spec: &KernelSpec| decompose_spec(wires, spec, ancilla);
    if power == 0 {
        return once(spec);
    }
    match spec {
        // F^2 maps |k> to |-k mod N> on its qubits, and F^4 = I.
        &KernelSpec::Fourier { first, count } | &KernelSpec::FourierInv { first, count } => {
            let wires = super::range(wires, spec.id(), first, count)?;
            if power >= 2 {
                return Ok(vec![]);
            }
            let dim = 1usize << wires.len();
            let table = (0..dim).map(|x| (dim - x) % dim).collect();
            decompose_spec(wires, &KernelSpec::Permutation { first: 0, table }, ancilla)
        }
        KernelSpec::Diffuse | KernelSpec::Entangle => Ok(vec![]),
        &KernelSpec::Permutation { first, ref table } => {
            let mut table = table.clone();
            for _ in 0..power {
                table = table.iter().map(|&v| table[v]).collect();
            }
            once(&KernelSpec::Permutation { first, table })
        }
        &KernelSpec::DiagonalUnitary { first, ref diagonal } => {
            let mut diagonal = diagonal.clone();
            for _ in 0..power {
                for d in &mut diagonal {
                    // Renormalised so that 63 squarings do not drift off the
                    // unit circle.
                    let sq = *d * *d;
                    *d = sq.scale(1.0 / sq.norm());
                }
            }
            once(&KernelSpec::DiagonalUnitary { first, diagonal })
        }
        _ => {
            let ops = once(spec)?;
            let copies = 1usize.checked_shl(power).unwrap_or(usize::MAX);
            match ops.len().checked_mul(copies) {
                Some(total) if total <= MAX_REPEATED_OPS => {
                    Ok(std::iter::repeat_n(ops, copies).flatten().collect())
                }
                _ => Err(MicroError::DecompositionFailed {
                    kernel: KernelId::ControlledU,
                    detail: format!(
                        "{:?}^(2^{}) would repeat a {}-gate circuit 2^{} times (limit {} gates)",
                        spec.id(),
                        power,
                        ops.len(),
                        power,
                        MAX_REPEATED_OPS
                    ),
                }),
            }
        }
    }
}
