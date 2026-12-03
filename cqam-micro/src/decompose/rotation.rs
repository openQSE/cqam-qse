//! Rotate, PhaseShift, and ControlledU kernel decomposers.

use cqam_core::circuit_ir::{Op, QWire};
use cqam_core::instruction::KernelId;
use cqam_core::quantum_backend::KernelParams;
use crate::error::MicroError;
use super::helpers::{rz, cx};
use super::params::{extract_float_param0, extract_complex_param0, extract_int_params};
use super::controlled::add_control;
use super::decompose_kernel_with_ancilla;

// =============================================================================
// Kernel: Rotate
// =============================================================================

/// Decompose the Rotate kernel diag(e^{i*theta*k}): Rz(theta * 2^{n-1-j}) on
/// each qubit j.
pub fn decompose_rotate(wires: &[QWire], params: &KernelParams) -> Result<Vec<Op>, MicroError> {
    let theta = extract_float_param0(params, "Rotate")?;
    Ok(binary_phase_ramp(wires, theta))
}

/// diag(e^{i*theta*k}) over the wires (wires[0] = MSB), exactly.
///
/// The phase of basis state k is theta * sum_j 2^{n-1-j} k_j, one phase gate
/// P(theta * 2^{n-1-j}) per qubit. Each is emitted as Rz, which is P times
/// e^{-i*angle/2}; the GlobalPhase restores the sum of those factors,
/// theta * (2^n - 1) / 2.
fn binary_phase_ramp(wires: &[QWire], theta: f64) -> Vec<Op> {
    let n = wires.len();
    let mut ops: Vec<Op> = wires.iter().enumerate()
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
pub fn decompose_phase_shift(wires: &[QWire], params: &KernelParams) -> Result<Vec<Op>, MicroError> {
    let amplitude = extract_complex_param0(params, "PhaseShift")?;
    Ok(binary_phase_ramp(wires, amplitude.norm()))
}

// =============================================================================
// Kernel: ControlledU
// =============================================================================

/// Decompose the ControlledU kernel.
///
/// Phase 2 MVP supports controlled-Rotate and controlled-PhaseShift
/// (the common sub-kernels for QPE). Other sub-kernels return an error.
///
/// `ancilla` is the program's shared clean ancilla, if one was allocated; the
/// sub-kernel uses it when it acts on >= 4 targets.
pub fn decompose_controlled_u(
    wires: &[QWire],
    params: &KernelParams,
    ancilla: Option<QWire>,
) -> Result<Vec<Op>, MicroError> {
    if wires.len() < 2 {
        return Err(MicroError::DecompositionFailed {
            kernel: "ControlledU".to_string(),
            detail: format!("requires >= 2 wires, got {}", wires.len()),
        });
    }

    let (param0, _param1, cmem_data) = extract_int_params(params, "ControlledU")?;

    // The VM passes ControlledU parameters as:
    //   param0 = control qubit index (from ctx0 register)
    //   param1 = CMEM base address (from ctx1 register)
    //   cmem_data = [sub_kernel_id, power, param_re_bits, param_im_bits, target_qubits, ...]
    let control_qubit = param0 as u8;

    if cmem_data.len() < 5 {
        return Err(MicroError::DecompositionFailed {
            kernel: "ControlledU".to_string(),
            detail: format!("cmem_data too short: {} < 5", cmem_data.len()),
        });
    }

    let sub_kernel_id_raw = cmem_data[0] as u8;
    // U is raised to 2^power; 2^power must fit in a u64.
    let power = match cmem_data[1] {
        p @ 0..=63 => p as u32,
        p => {
            return Err(MicroError::DecompositionFailed {
                kernel: "ControlledU".to_string(),
                detail: format!("power {} outside 0..=63", p),
            });
        }
    };
    let target_qubits_field = cmem_data[4] as u8;

    let sub_kernel_id = KernelId::try_from(sub_kernel_id_raw).map_err(|_| {
        MicroError::DecompositionFailed {
            kernel: "ControlledU".to_string(),
            detail: format!("invalid sub-kernel ID {}", sub_kernel_id_raw),
        }
    })?;

    let n = wires.len();
    if (control_qubit as usize) >= n {
        return Err(MicroError::DecompositionFailed {
            kernel: "ControlledU".to_string(),
            detail: format!("control_qubit {} out of range for {} wires", control_qubit, n),
        });
    }

    let ctrl_wire = wires[control_qubit as usize];
    let effective_target_qubits = if target_qubits_field == 0 {
        (n - 1) as u8
    } else {
        target_qubits_field
    };

    // Target wires are the last `effective_target_qubits` wires, excluding control.
    let target_wires: Vec<QWire> = wires.iter()
        .enumerate()
        .filter(|&(i, _)| i != control_qubit as usize)
        .map(|(_, &w)| w)
        .collect();

    // Only take the last effective_target_qubits wires from the non-control wires
    let t = effective_target_qubits as usize;
    let actual_target_wires = if t >= target_wires.len() {
        &target_wires[..]
    } else {
        &target_wires[target_wires.len() - t..]
    };

    // Compute effective angle with power folding
    let scale = (1u64 << power) as f64;
    let sub_param = f64::from_bits(cmem_data[2] as u64);

    match sub_kernel_id {
        KernelId::Rotate => {
            // Controlled-Rotate: a controlled phase CP(theta * 2^{t-1-j}) per target j.
            Ok(controlled_phase_ramp(ctrl_wire, actual_target_wires, sub_param * scale))
        }
        KernelId::PhaseShift => {
            // Same as controlled-Rotate with theta = |z|, z = param_re + i*param_im.
            let sub_param_im = f64::from_bits(cmem_data[3] as u64);
            let theta = sub_param.hypot(sub_param_im) * scale;
            Ok(controlled_phase_ramp(ctrl_wire, actual_target_wires, theta))
        }
        other_kernel => {
            // Generic path: decompose the sub-kernel to standard gates,
            // then add a control qubit to every gate.
            //
            // Step 1: Reconstruct KernelParams for the sub-kernel.
            let sub_params = reconstruct_sub_params(other_kernel, cmem_data)?;

            // Step 2: Decompose U^(2^power) into standard gates.
            let powered_ops = decompose_power_of_two(
                actual_target_wires, other_kernel, &sub_params, power, ancilla,
            )?;

            // Step 3: Add control qubit to every gate.
            add_control(ctrl_wire, &powered_ops)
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

/// Standard gates for U^(2^power), U being `kernel` on `wires`.
///
/// Powers are folded wherever the algebra of the decomposed circuit allows,
/// so the result equals repeating that circuit 2^power times without growing
/// with it:
/// - Fourier and FourierInv: F^2 is the permutation |x> -> |-x mod N> and
///   F^4 = I.
/// - Diffuse (inversion about the mean) and Entangle (CX) are involutions.
/// - Permutation: the table is squared `power` times.
/// - GroverIter has no such identity; its circuit is repeated 2^power times,
///   up to MAX_REPEATED_OPS gates.
fn decompose_power_of_two(
    wires: &[QWire],
    kernel: KernelId,
    params: &KernelParams,
    power: u32,
    ancilla: Option<QWire>,
) -> Result<Vec<Op>, MicroError> {
    let once = |params: &KernelParams| decompose_kernel_with_ancilla(wires, &kernel, params, ancilla);
    if power == 0 {
        return once(params);
    }
    match kernel {
        KernelId::Fourier | KernelId::FourierInv => {
            if power >= 2 {
                return Ok(vec![]);
            }
            let dim = 1i64 << wires.len();
            let negation: Vec<i64> = (0..dim).map(|x| (dim - x) % dim).collect();
            decompose_kernel_with_ancilla(
                wires, &KernelId::Permutation,
                &KernelParams::Int { param0: 0, param1: 0, cmem_data: negation },
                ancilla,
            )
        }
        KernelId::Diffuse | KernelId::Entangle => Ok(vec![]),
        KernelId::Permutation => {
            let KernelParams::Int { cmem_data, .. } = params else { return once(params) };
            let dim = 1usize << wires.len();
            let mut table = super::permutation::validate_permutation_table(cmem_data, dim)?;
            for _ in 0..power {
                table = table.iter().map(|&v| table[v]).collect();
            }
            let cmem_data = table.into_iter().map(|v| v as i64).collect();
            once(&KernelParams::Int { param0: 0, param1: 0, cmem_data })
        }
        _ => {
            let ops = once(params)?;
            let copies = 1usize.checked_shl(power).unwrap_or(usize::MAX);
            match ops.len().checked_mul(copies) {
                Some(total) if total <= MAX_REPEATED_OPS => {
                    Ok(std::iter::repeat_n(ops, copies).flatten().collect())
                }
                _ => Err(MicroError::DecompositionFailed {
                    kernel: "ControlledU".to_string(),
                    detail: format!(
                        "{:?}^(2^{}) would repeat a {}-gate circuit 2^{} times (limit {} gates)",
                        kernel, power, ops.len(), power, MAX_REPEATED_OPS
                    ),
                }),
            }
        }
    }
}

/// The sub-kernel of a ControlledU op and the number of target wires it acts
/// on, or None if the params are malformed (the decomposer reports that).
pub(super) fn controlled_u_sub_kernel(wires: &[QWire], params: &KernelParams) -> Option<(KernelId, usize)> {
    let KernelParams::Int { cmem_data, .. } = params else { return None };
    if wires.len() < 2 || cmem_data.len() < 5 {
        return None;
    }
    let sub = KernelId::try_from(cmem_data[0] as u8).ok()?;
    let non_control = wires.len() - 1;
    let field = cmem_data[4] as u8 as usize;
    let targets = if field == 0 { non_control } else { field.min(non_control) };
    Some((sub, targets))
}

// =============================================================================
// Helper: reconstruct KernelParams for a sub-kernel from cmem_data
// =============================================================================

/// Reconstruct KernelParams for a sub-kernel from the ControlledU cmem_data.
///
/// The cmem_data layout (set by the VM's ControlledU handler):
///   [0] = sub_kernel_id (u8 discriminant of KernelId)
///   [1] = power (u32 -- number of times to square the sub-kernel application)
///   [2] = param_re_bits (f64 as u64 cast to i64, the real part of the parameter)
///   [3] = param_im_bits (f64 as u64 cast to i64, the imaginary part)
///   [4] = target_qubits (u8 -- number of target qubits, 0 means all non-control)
///   [5..] = sub-kernel-specific extra data (e.g., target state indices)
fn reconstruct_sub_params(
    kernel: KernelId,
    cmem_data: &[i64],
) -> Result<KernelParams, MicroError> {
    match kernel {
        KernelId::GroverIter => {
            // For GroverIter, cmem_data[5] holds the target state index if present;
            // otherwise fall back to interpreting cmem_data[2] bits as the index.
            let target = if cmem_data.len() > 5 {
                cmem_data[5]
            } else {
                f64::from_bits(cmem_data[2] as u64) as i64
            };
            Ok(KernelParams::Int {
                param0: target,
                param1: 0,
                cmem_data: vec![],
            })
        }
        KernelId::Fourier | KernelId::FourierInv => Ok(KernelParams::Float {
            param0: 0.0,
            param1: 0.0,
        }),
        // INIT discards its input (reset, then H^n): it is not unitary, so
        // there is nothing to control.
        KernelId::Init => Err(MicroError::DecompositionFailed {
            kernel: "ControlledU".to_string(),
            detail: "INIT is not unitary (it ignores its input state) and cannot be controlled".to_string(),
        }),
        KernelId::Entangle | KernelId::Diffuse => Ok(KernelParams::Int {
            param0: 0,
            param1: 0,
            cmem_data: vec![],
        }),
        KernelId::Rotate => {
            let theta = f64::from_bits(cmem_data[2] as u64);
            Ok(KernelParams::Float {
                param0: theta,
                param1: 0.0,
            })
        }
        KernelId::PhaseShift => {
            let re = f64::from_bits(cmem_data[2] as u64);
            let im = f64::from_bits(cmem_data[3] as u64);
            Ok(KernelParams::Complex {
                param0: cqam_core::complex::C64(re, im),
                param1: cqam_core::complex::C64::ZERO,
            })
        }
        KernelId::Permutation => {
            // cmem_data[5..] contains the permutation table entries.
            // The table has 2^target_qubits entries.
            let table_data: Vec<i64> = if cmem_data.len() > 5 {
                cmem_data[5..].to_vec()
            } else {
                vec![]
            };
            Ok(KernelParams::Int {
                param0: 0,
                param1: 0,
                cmem_data: table_data,
            })
        }
        _ => Err(MicroError::DecompositionFailed {
            kernel: "ControlledU".to_string(),
            detail: format!(
                "sub-kernel {:?}: cannot reconstruct params for generic controlled path",
                kernel,
            ),
        }),
    }
}
