//! Quantum operation handlers for the CQAM virtual machine.
//!
//! Dispatches quantum instructions to the QuantumBackend trait, extracts
//! parameters from registers/CMEM, and updates PSW flags from operation results.

use crate::context::ExecutionContext;
use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, FileSel, Instruction, KernelId, RotAxis};
use cqam_core::quantum_backend::{
    KernelParams, ObserveResult, QOpResult, QRegHandle, QuantumBackend, RegisterOp,
};
use cqam_core::register::HybridValue;
use cqam_sim::complex::C64;

// =============================================================================
// Intent flag functions (ISA-level, not backend-specific)
// =============================================================================

/// Return (SF, EF, IF) intent flags for a kernel ID.
fn kernel_intent(kid: KernelId) -> (bool, bool, bool) {
    match kid {
        KernelId::Init => (true, false, false),
        KernelId::Entangle => (true, true, false),
        KernelId::Fourier => (true, false, true),
        KernelId::Diffuse => (true, false, true),
        KernelId::GroverIter => (true, false, true),
        KernelId::PhaseShift => (false, false, true),
        KernelId::Rotate => (true, false, false),
        KernelId::FourierInv => (true, false, true),
        KernelId::ControlledU => (true, true, false),
        KernelId::Permutation => (false, false, false),
        KernelId::DiagonalUnitary => (false, false, true),
    }
}

/// Return (SF, EF) intent flags for a distribution ID.
/// IF is always false for preparation instructions.
fn dist_intent(dist: DistId) -> (bool, bool) {
    match dist {
        DistId::Uniform => (true, false),
        DistId::Zero => (false, false),
        DistId::Bell => (true, true),
        DistId::Ghz => (true, true),
    }
}

// =============================================================================
// Gate matrices for masked register-level operations
// =============================================================================

/// Hadamard gate: (1/sqrt(2)) * [[1,1],[1,-1]]
fn hadamard() -> [C64; 4] {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    [C64(h, 0.0), C64(h, 0.0), C64(h, 0.0), C64(-h, 0.0)]
}

/// Pauli-X (bit flip): [[0,1],[1,0]]
fn pauli_x() -> [C64; 4] {
    [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO]
}

/// Pauli-Z (phase flip): [[1,0],[0,-1]]
fn pauli_z() -> [C64; 4] {
    [C64::ONE, C64::ZERO, C64::ZERO, C64(-1.0, 0.0)]
}

/// CZ gate (4x4): diag(1, 1, 1, -1)
#[rustfmt::skip]
fn cz_gate() -> [C64; 16] {
    [
        C64::ONE,  C64::ZERO, C64::ZERO, C64::ZERO,
        C64::ZERO, C64::ONE,  C64::ZERO, C64::ZERO,
        C64::ZERO, C64::ZERO, C64::ONE,  C64::ZERO,
        C64::ZERO, C64::ZERO, C64::ZERO, C64(-1.0, 0.0),
    ]
}

/// SWAP gate (4x4): swaps |01> <-> |10>
#[rustfmt::skip]
fn swap_gate() -> [C64; 16] {
    [
        C64::ONE,  C64::ZERO, C64::ZERO, C64::ZERO,
        C64::ZERO, C64::ZERO, C64::ONE,  C64::ZERO,
        C64::ZERO, C64::ONE,  C64::ZERO, C64::ZERO,
        C64::ZERO, C64::ZERO, C64::ZERO, C64::ONE,
    ]
}

/// CNOT gate (4x4)
#[rustfmt::skip]
fn cnot_gate() -> [C64; 16] {
    [
        C64::ONE,  C64::ZERO, C64::ZERO, C64::ZERO,
        C64::ZERO, C64::ONE,  C64::ZERO, C64::ZERO,
        C64::ZERO, C64::ZERO, C64::ZERO, C64::ONE,
        C64::ZERO, C64::ZERO, C64::ONE,  C64::ZERO,
    ]
}

/// Build Rx(theta)
#[rustfmt::skip]
fn rotation_x(theta: f64) -> [C64; 4] {
    let half = theta / 2.0;
    let c = half.cos();
    let s = half.sin();
    [
        C64(c, 0.0), C64(0.0, -s),
        C64(0.0, -s), C64(c, 0.0),
    ]
}

/// Build Ry(theta)
#[rustfmt::skip]
fn rotation_y(theta: f64) -> [C64; 4] {
    let half = theta / 2.0;
    let c = half.cos();
    let s = half.sin();
    [
        C64(c, 0.0), C64(-s, 0.0),
        C64(s, 0.0), C64(c, 0.0),
    ]
}

/// Build Rz(theta)
#[rustfmt::skip]
fn rotation_z(theta: f64) -> [C64; 4] {
    let half = theta / 2.0;
    [
        C64(half.cos(), -half.sin()), C64::ZERO,
        C64::ZERO, C64(half.cos(), half.sin()),
    ]
}

/// Execute a quantum instruction using the given backend.
///
/// Returns `Ok(())` on success, or `Err(CqamError)` on runtime errors.
pub fn execute_qop<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    instr: &Instruction,
    backend: &mut B,
) -> Result<(), CqamError> {
    match instr {
        Instruction::QPrep { dst, dist } => {
            let num_qubits = ctx.config.default_qubits;
            let force_dm = ctx.config.force_density_matrix;
            let (handle, _result) = backend.prep(*dist, num_qubits, force_dm)?;
            let (sf, ef) = dist_intent(*dist);
            ctx.set_qreg(*dst, handle, backend);
            ctx.psw.qf = true;
            ctx.psw.sf = sf;
            ctx.psw.ef = ef;
            ctx.psw.inf = false;
            ctx.psw.clear_decoherence();
            ctx.psw.cf = false;
            Ok(())
        }

        Instruction::QPrepR { dst, dist_reg } => {
            // The ISA defines the distribution as R[dist_reg] as u8.
            let dist_id_val = DistId::try_from(ctx.iregs.get(*dist_reg)? as u8)?;
            let num_qubits = ctx.config.default_qubits;
            let force_dm = ctx.config.force_density_matrix;
            let (handle, _result) = backend.prep(dist_id_val, num_qubits, force_dm)?;
            let (sf, ef) = dist_intent(dist_id_val);
            ctx.set_qreg(*dst, handle, backend);
            ctx.psw.qf = true;
            ctx.psw.sf = sf;
            ctx.psw.ef = ef;
            ctx.psw.inf = false;
            ctx.psw.clear_decoherence();
            ctx.psw.cf = false;
            Ok(())
        }

        Instruction::QPrepN { dst, dist, qubit_count_reg } => {
            let count_raw = ctx.iregs.get(*qubit_count_reg)?;
            let force_dm = ctx.config.force_density_matrix;
            let max_qubits = backend.max_qubits();

            // A count beyond u8 is reported as 255, the most a register holds.
            let num_qubits = count_raw.clamp(0, 255) as u8;
            if count_raw != num_qubits as i64 || num_qubits == 0 || num_qubits > max_qubits {
                return Err(CqamError::QubitLimitExceeded {
                    instruction: "QPREPN".to_string(),
                    required: num_qubits,
                    max: max_qubits,
                });
            }

            let (handle, _result) = backend.prep(*dist, num_qubits, force_dm)?;
            let (sf, ef) = dist_intent(*dist);
            ctx.set_qreg(*dst, handle, backend);
            ctx.psw.qf = true;
            ctx.psw.sf = sf;
            ctx.psw.ef = ef;
            ctx.psw.inf = false;
            ctx.psw.clear_decoherence();
            ctx.psw.cf = false;
            Ok(())
        }

        Instruction::QKernel { dst, src, kernel, ctx0, ctx1 } => {
            let param0 = ctx.iregs.get(*ctx0)?;
            let param1 = ctx.iregs.get(*ctx1)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                // Pre-read CMEM data for kernels that need it
                let cmem_data = pre_read_cmem_int(ctx, *kernel, param0, param1, handle, backend)?;

                let params = KernelParams::Int { param0, param1, cmem_data };
                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::Kernel { kernel: *kernel, params: &params }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                let (sf, ef, inf) = kernel_intent(*kernel);
                ctx.psw.sf = sf;
                ctx.psw.ef = ef;
                ctx.psw.inf = inf;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QKernelF { dst, src, kernel, fctx0, fctx1 } => {
            let fparam0 = ctx.fregs.get(*fctx0)?;
            let fparam1 = ctx.fregs.get(*fctx1)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let params = KernelParams::Float { param0: fparam0, param1: fparam1 };
                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::Kernel { kernel: *kernel, params: &params }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                let (sf, ef, inf) = kernel_intent(*kernel);
                ctx.psw.sf = sf;
                ctx.psw.ef = ef;
                ctx.psw.inf = inf;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QKernelZ { dst, src, kernel, zctx0, zctx1 } => {
            let zparam0 = ctx.zregs.get(*zctx0)?;
            let zparam1 = ctx.zregs.get(*zctx1)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let params = KernelParams::Complex {
                    param0: C64(zparam0.0, zparam0.1),
                    param1: C64(zparam1.0, zparam1.1),
                };
                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::Kernel { kernel: *kernel, params: &params }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                let (sf, ef, inf) = kernel_intent(*kernel);
                ctx.psw.sf = sf;
                ctx.psw.ef = ef;
                ctx.psw.inf = inf;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QObserve { dst_h, src_q, mode, ctx0, ctx1 } => {
            if let Some(handle) = ctx.take_qreg(*src_q) {
                let c0 = ctx.iregs.get(*ctx0)? as usize;
                let c1 = ctx.iregs.get(*ctx1)? as usize;
                let obs_result = backend.observe(handle, *mode, c0, c1)?;
                // observe consumes the handle; no need to release

                let hval = match obs_result {
                    ObserveResult::Dist(pairs) => HybridValue::Dist(pairs),
                    ObserveResult::Prob(p) => HybridValue::Float(p),
                    ObserveResult::Sample(k) => {
                        ctx.psw.zf = k == 0;
                        HybridValue::Int(k)
                    }
                };
                ctx.hregs.set(*dst_h, hval)?;
                ctx.psw.sf = false;
                ctx.psw.ef = false;
                ctx.psw.inf = false;
                ctx.psw.mark_decohered();
                ctx.psw.mark_collapsed();
                ctx.psw.qf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src_q })
            }
        }

        Instruction::QLoad { dst_q, addr } => {
            // Teleportation semantics: MOVE from QMEM[addr] to Q[dst] (consumes QMEM slot)
            let handle = ctx.qmem.take(*addr).ok_or_else(|| CqamError::UninitializedRegister {
                file: "QMEM".to_string(),
                index: *addr,
            })?;

            // Check Bell pair budget (0 = unlimited)
            if ctx.bell_pair_budget == 0 && ctx.config.bell_pair_budget != 0 {
                // Put handle back before returning error
                ctx.qmem.store(*addr, handle);
                ctx.psw.int_quantum_err = true;
                return Err(CqamError::BellPairExhausted { instruction: "QLOAD".to_string() });
            }
            if ctx.config.bell_pair_budget != 0 {
                ctx.bell_pair_budget -= 1;
            }

            // Release old Q register occupant if any
            if let Some(old) = ctx.qregs[*dst_q as usize].take() {
                backend.release(old);
            }

            // MOVE handle from QMEM[addr] to Q[dst] (teleportation -- consumes QMEM slot)
            ctx.qregs[*dst_q as usize] = Some(handle);

            // Apply teleportation noise if noise model is active
            backend.apply_teleportation_noise(handle)?;

            // PSW: quantum register now active
            ctx.psw.qf = true;
            ctx.psw.sf = false;
            ctx.psw.ef = false;
            ctx.psw.inf = false;

            Ok(())
        }

        Instruction::QStore { src_q, addr } => {
            // Teleportation semantics: MOVE from Q[src] to QMEM[addr] (consumes source)
            let handle = ctx.qregs[*src_q as usize].ok_or_else(|| {
                CqamError::UninitializedRegister { file: "Q".to_string(), index: *src_q }
            })?;

            // Check Bell pair budget (0 = unlimited)
            if ctx.bell_pair_budget == 0 && ctx.config.bell_pair_budget != 0 {
                ctx.psw.int_quantum_err = true;
                return Err(CqamError::BellPairExhausted { instruction: "QSTORE".to_string() });
            }
            if ctx.config.bell_pair_budget != 0 {
                ctx.bell_pair_budget -= 1;
            }

            // Release old QMEM occupant if any
            if let Some(old) = ctx.qmem.take(*addr) {
                backend.release(old);
            }

            // MOVE handle from Q[src] to QMEM[addr] (teleportation -- consumes source)
            ctx.qregs[*src_q as usize] = None;
            ctx.qmem.store(*addr, handle);

            // Apply teleportation noise if noise model is active
            backend.apply_teleportation_noise(handle)?;

            // PSW: quantum memory active, no measurement occurred
            ctx.psw.sf = false;
            ctx.psw.ef = false;
            ctx.psw.inf = false;

            Ok(())
        }

        Instruction::QHadM { dst, src, mask_reg } => execute_masked_gate_backend(
            ctx,
            backend,
            *dst,
            *src,
            *mask_reg,
            hadamard,
            "QHADM",
            (true, false, false),
        ),

        Instruction::QFlip { dst, src, mask_reg } => execute_masked_gate_backend(
            ctx,
            backend,
            *dst,
            *src,
            *mask_reg,
            pauli_x,
            "QFLIP",
            (false, false, false),
        ),

        Instruction::QPhase { dst, src, mask_reg } => execute_masked_gate_backend(
            ctx,
            backend,
            *dst,
            *src,
            *mask_reg,
            pauli_z,
            "QPHASE",
            (false, false, false),
        ),

        Instruction::QEncode { dst, src_base, count, file_sel: fs } => {
            let count_val = *count as usize;

            if count_val == 0 || (count_val & (count_val - 1)) != 0 {
                return Err(CqamError::TypeMismatch {
                    instruction: "QENCODE".to_string(),
                    detail: format!("count must be a power of 2, got {}", count_val),
                });
            }

            let mut psi: Vec<C64> = Vec::with_capacity(count_val);
            for i in 0..count_val {
                let reg_idx = src_base + i as u8;
                let amplitude: C64 = match *fs {
                    FileSel::RFile => {
                        let val = ctx.iregs.get(reg_idx)?;
                        C64(val as f64, 0.0)
                    }
                    FileSel::FFile => {
                        let val = ctx.fregs.get(reg_idx)?;
                        C64(val, 0.0)
                    }
                    FileSel::ZFile => {
                        let z = ctx.zregs.get(reg_idx)?;
                        C64(z.0, z.1)
                    }
                };
                psi.push(amplitude);
            }

            let norm_sq: f64 = psi.iter().map(|c| c.0 * c.0 + c.1 * c.1).sum();
            if norm_sq < 1e-30 {
                return Err(CqamError::TypeMismatch {
                    instruction: "QENCODE".to_string(),
                    detail: "statevector has zero norm".to_string(),
                });
            }

            let (handle, _result) = backend.prep_from_amplitudes(&psi)?;
            ctx.set_qreg(*dst, handle, backend);
            ctx.psw.qf = true;
            ctx.psw.sf = true;
            ctx.psw.ef = false;
            ctx.psw.inf = false;
            Ok(())
        }

        Instruction::QCnot { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
            let ctrl_raw = ctx.iregs.get(*ctrl_qubit_reg)?;
            let tgt_raw = ctx.iregs.get(*tgt_qubit_reg)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let n = backend.num_qubits(handle)?;
                let ctrl = qubit_arg(ctrl_raw, n, "QCNOT")?;
                let tgt = qubit_arg(tgt_raw, n, "QCNOT")?;
                if ctrl == tgt {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QCNOT".to_string(),
                        detail: format!("ctrl ({}) == tgt ({})", ctrl, tgt),
                    });
                }

                let gate = cnot_gate();
                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::TwoQubitGate { qubit_a: ctrl, qubit_b: tgt, gate }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = false;
                ctx.psw.ef = true;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QRot { dst, src, qubit_reg, axis, angle_freg } => {
            let qubit_raw = ctx.iregs.get(*qubit_reg)?;
            let theta = ctx.fregs.get(*angle_freg)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let n = backend.num_qubits(handle)?;
                let qubit = qubit_arg(qubit_raw, n, "QROT")?;

                let gate = match *axis {
                    RotAxis::X => rotation_x(theta),
                    RotAxis::Y => rotation_y(theta),
                    RotAxis::Z => rotation_z(theta),
                };

                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::SingleGate { qubit, gate }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = true;
                ctx.psw.ef = false;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QMeas { dst_r, src_q, qubit_reg } => {
            let qubit_raw = ctx.iregs.get(*qubit_reg)?;

            if let Some(handle) = ctx.take_qreg(*src_q) {
                let n = backend.num_qubits(handle)?;
                let qubit = match qubit_arg(qubit_raw, n, "QMEAS") {
                    Ok(qubit) => qubit,
                    Err(e) => {
                        ctx.qregs[*src_q as usize] = Some(handle);
                        return Err(e);
                    }
                };

                let (new_handle, meas) = backend.measure_qubit(handle, qubit)?;
                // Old handle consumed by measure_qubit

                ctx.iregs.set(*dst_r, meas.outcome as i64)?;
                ctx.qregs[*src_q as usize] = Some(new_handle);

                ctx.psw.update_from_qmeta(meas.purity, ctx.config.min_purity);
                ctx.psw.sf = false;
                ctx.psw.ef = false;
                ctx.psw.inf = false;
                ctx.psw.mark_decohered();
                ctx.psw.mark_collapsed();
                ctx.psw.zf = meas.outcome == 0;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src_q })
            }
        }

        Instruction::QTensor { dst, src0, src1 } => {
            let h0 = ctx.take_qreg(*src0).ok_or_else(|| CqamError::UninitializedRegister {
                file: "Q".to_string(),
                index: *src0,
            })?;
            let h1 = ctx.take_qreg(*src1).ok_or_else(|| {
                // Put h0 back
                ctx.qregs[*src0 as usize] = Some(h0);
                CqamError::UninitializedRegister { file: "Q".to_string(), index: *src1 }
            })?;

            let (new_handle, result) = backend.tensor_product(h0, h1)?;
            // tensor_product consumes both handles

            ctx.set_qreg(*dst, new_handle, backend);
            ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
            ctx.psw.sf = false;
            ctx.psw.ef = false;
            ctx.psw.inf = false;
            Ok(())
        }

        Instruction::QCustom { dst, src, base_addr_reg, dim_reg } => {
            let base_addr = ctx.iregs.get(*base_addr_reg)?;
            let dim_raw = ctx.iregs.get(*dim_reg)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                // R[dim_reg] sizes the read: check it first. U is the size of
                // Q[src], and its 2 * dim * dim cells must fit in CMEM.
                let dim_val = backend.dimension(handle)?;
                if dim_raw != dim_val as i64 {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QCUSTOM".to_string(),
                        detail: format!("dim={} but Q[src] dimension={}", dim_raw, dim_val),
                    });
                }
                if 2 * dim_val * dim_val > CMEM_SIZE {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QCUSTOM".to_string(),
                        detail: format!(
                            "a {0}x{0} unitary takes {1} CMEM cells; CMEM has {2}",
                            dim_val,
                            2 * dim_val * dim_val,
                            CMEM_SIZE
                        ),
                    });
                }

                // Read unitary from CMEM: 2 * dim * dim cells (re, im pairs)
                let cells = cmem_block(ctx, "QCUSTOM", base_addr, 2 * dim_val * dim_val)?;
                let unitary: Vec<C64> = cells
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[re, im]| C64(f64::from_bits(re as u64), f64::from_bits(im as u64)))
                    .collect();

                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::CustomUnitary { unitary: &unitary, dim: dim_val }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = true;
                ctx.psw.ef = true;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QCz { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
            let ctrl_raw = ctx.iregs.get(*ctrl_qubit_reg)?;
            let tgt_raw = ctx.iregs.get(*tgt_qubit_reg)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let n = backend.num_qubits(handle)?;
                let ctrl = qubit_arg(ctrl_raw, n, "QCZ")?;
                let tgt = qubit_arg(tgt_raw, n, "QCZ")?;
                if ctrl == tgt {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QCZ".to_string(),
                        detail: format!("ctrl ({}) == tgt ({})", ctrl, tgt),
                    });
                }

                let gate = cz_gate();
                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::TwoQubitGate { qubit_a: ctrl, qubit_b: tgt, gate }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = false;
                ctx.psw.ef = true;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QSwap { dst, src, qubit_a_reg, qubit_b_reg } => {
            let qubit_a_raw = ctx.iregs.get(*qubit_a_reg)?;
            let qubit_b_raw = ctx.iregs.get(*qubit_b_reg)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let n = backend.num_qubits(handle)?;
                let qubit_a = qubit_arg(qubit_a_raw, n, "QSWAP")?;
                let qubit_b = qubit_arg(qubit_b_raw, n, "QSWAP")?;
                if qubit_a == qubit_b {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QSWAP".to_string(),
                        detail: format!("qubit_a ({}) == qubit_b ({})", qubit_a, qubit_b),
                    });
                }

                let gate = swap_gate();
                let result = apply_to_qreg(
                    ctx,
                    backend,
                    *dst,
                    *src,
                    handle,
                    &[RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate }],
                )?;
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = false;
                ctx.psw.ef = false;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QMixed { dst, base_addr_reg, count_reg } => {
            let base = ctx.iregs.get(*base_addr_reg)?;
            let count_raw = ctx.iregs.get(*count_reg)?;

            // The count and each entry's dim size the reads: check them
            // first. Every entry takes 2 + 2 * dim cells (dim >= 1), and all
            // of them must fit in CMEM.
            let max_count = CMEM_SIZE / 4;
            let count = match usize::try_from(count_raw) {
                Ok(n) if (1..=max_count).contains(&n) => n,
                _ => {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QMIXED".to_string(),
                        detail: format!("count must be 1..={}, got {}", max_count, count_raw),
                    });
                }
            };

            let mut states: Vec<(f64, Vec<C64>)> = Vec::with_capacity(count);
            let mut cells = 0usize;
            for entry in 0..count {
                let header = cmem_block(ctx, "QMIXED", base.saturating_add(cells as i64), 2)?;
                let weight = f64::from_bits(header[0] as u64);
                let dim_raw = header[1];
                cells += 2;
                let dim = match usize::try_from(dim_raw) {
                    Ok(d) if d >= 1 && d <= CMEM_SIZE.saturating_sub(cells) / 2 => d,
                    _ => {
                        return Err(CqamError::TypeMismatch {
                            instruction: "QMIXED".to_string(),
                            detail: format!(
                                "entry {}: dim {} must be at least 1, and the entries must fit in CMEM ({} cells)",
                                entry, dim_raw, CMEM_SIZE
                            ),
                        });
                    }
                };
                let amplitudes =
                    cmem_block(ctx, "QMIXED", base.saturating_add(cells as i64), 2 * dim)?;
                cells += 2 * dim;
                let psi = amplitudes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[re, im]| C64(f64::from_bits(re as u64), f64::from_bits(im as u64)))
                    .collect();
                states.push((weight, psi));
            }

            let refs: Vec<(f64, &[C64])> =
                states.iter().map(|(w, psi)| (*w, psi.as_slice())).collect();

            let (handle, _result) = backend.prep_mixed(&refs)?;

            ctx.set_qreg(*dst, handle, backend);
            ctx.psw.qf = true;
            ctx.psw.sf = true;
            ctx.psw.ef = false;
            ctx.psw.inf = false;
            Ok(())
        }

        Instruction::QPtrace { dst, src, num_qubits_a_reg } => {
            let num_qubits_a_raw = ctx.iregs.get(*num_qubits_a_reg)?;

            if let Some(handle) = ctx.qregs[*src as usize] {
                let n = backend.num_qubits(handle)?;
                let Some(num_qubits_a) =
                    u8::try_from(num_qubits_a_raw).ok().filter(|&a| a >= 1 && a < n)
                else {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QPTRACE".to_string(),
                        detail: format!("num_qubits_a must be 1..{}, got {}", n, num_qubits_a_raw),
                    });
                };

                let (new_handle, result) = backend.partial_trace(handle, num_qubits_a)?;

                ctx.set_qreg(*dst, new_handle, backend);
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = false;
                ctx.psw.ef = false;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QReset { dst, src, qubit_reg } => {
            let qubit_raw = ctx.iregs.get(*qubit_reg)?;

            if let Some(handle) = ctx.take_qreg(*src) {
                let n = backend.num_qubits(handle)?;
                let qubit = match qubit_arg(qubit_raw, n, "QRESET") {
                    Ok(qubit) => qubit,
                    Err(e) => {
                        ctx.qregs[*src as usize] = Some(handle);
                        return Err(e);
                    }
                };

                let (new_handle, result) = backend.reset_qubit(handle, qubit)?;

                ctx.set_qreg(*dst, new_handle, backend);
                ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
                ctx.psw.sf = false;
                ctx.psw.ef = false;
                ctx.psw.inf = false;
                Ok(())
            } else {
                Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: *src })
            }
        }

        Instruction::QPreps { dst, z_start, count } => {
            let count_val = *count as usize;

            // Validate Qdst holds a valid handle
            let handle = ctx.qregs[*dst as usize].ok_or_else(|| {
                CqamError::UninitializedRegister { file: "Q".to_string(), index: *dst }
            })?;

            // Validate count does not exceed register qubit count
            let n = backend.num_qubits(handle)?;
            if count_val > n as usize {
                return Err(CqamError::QuantumIndexOutOfRange {
                    instruction: "QPREPS".to_string(),
                    index: count_val,
                    limit: n as usize,
                });
            }

            // Clear norm_warn before processing
            ctx.psw.norm_warn = false;
            let mut any_beta_nonzero = false;

            // Extract and normalize amplitudes from Z-registers
            let mut amplitudes: Vec<(C64, C64)> = Vec::with_capacity(count_val);
            for i in 0..count_val {
                let alpha_reg = *z_start + (2 * i) as u8;
                let beta_reg = *z_start + (2 * i + 1) as u8;
                let alpha_z = ctx.zregs.get(alpha_reg)?;
                let beta_z = ctx.zregs.get(beta_reg)?;
                let mut alpha = C64(alpha_z.0, alpha_z.1);
                let mut beta = C64(beta_z.0, beta_z.1);

                // Zero check
                let norm_sq =
                    alpha.0 * alpha.0 + alpha.1 * alpha.1 + beta.0 * beta.0 + beta.1 * beta.1;
                if norm_sq < 1e-30 {
                    ctx.psw.trap_arith = true;
                    return Err(CqamError::TypeMismatch {
                        instruction: "QPREPS".to_string(),
                        detail: format!("qubit {}: (alpha, beta) = (0, 0)", i),
                    });
                }

                // Normalization check
                if (norm_sq - 1.0).abs() > 1e-10 {
                    let inv_norm = 1.0 / norm_sq.sqrt();
                    alpha = C64(alpha.0 * inv_norm, alpha.1 * inv_norm);
                    beta = C64(beta.0 * inv_norm, beta.1 * inv_norm);
                    ctx.psw.norm_warn = true;
                }

                if beta.0 * beta.0 + beta.1 * beta.1 > 1e-30 {
                    any_beta_nonzero = true;
                }

                amplitudes.push((alpha, beta));
            }

            // Call backend
            let old_handle = ctx.take_qreg(*dst).unwrap();
            let (new_handle, result) = backend.prep_product_state(old_handle, &amplitudes)?;
            ctx.set_qreg(*dst, new_handle, backend);

            // PSW updates
            ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
            ctx.psw.sf = any_beta_nonzero;
            ctx.psw.ef = false;
            ctx.psw.inf = false;
            Ok(())
        }

        Instruction::QPrepsm { dst, r_base, r_count } => {
            let base = ctx.iregs.get(*r_base)?;
            let count_val = ctx.iregs.get(*r_count)? as usize;

            // Validate Qdst holds a valid handle
            let handle = ctx.qregs[*dst as usize].ok_or_else(|| {
                CqamError::UninitializedRegister { file: "Q".to_string(), index: *dst }
            })?;

            // Validate count does not exceed register qubit count
            let n = backend.num_qubits(handle)?;
            if count_val > n as usize {
                return Err(CqamError::QuantumIndexOutOfRange {
                    instruction: "QPREPSM".to_string(),
                    index: count_val,
                    limit: n as usize,
                });
            }

            // (alpha.re, alpha.im, beta.re, beta.im) per qubit, inside CMEM
            let cells = cmem_block(ctx, "QPREPSM", base, 4 * count_val)?;

            // Clear norm_warn before processing
            ctx.psw.norm_warn = false;
            let mut any_beta_nonzero = false;

            // Extract and normalize amplitudes from CMEM
            let mut amplitudes: Vec<(C64, C64)> = Vec::with_capacity(count_val);
            for (i, &[re_a, im_a, re_b, im_b]) in cells.as_chunks::<4>().0.iter().enumerate() {
                let [re_a, im_a, re_b, im_b] =
                    [re_a, im_a, re_b, im_b].map(|bits| f64::from_bits(bits as u64));
                let mut alpha = C64(re_a, im_a);
                let mut beta = C64(re_b, im_b);

                // Zero check
                let norm_sq =
                    alpha.0 * alpha.0 + alpha.1 * alpha.1 + beta.0 * beta.0 + beta.1 * beta.1;
                if norm_sq < 1e-30 {
                    ctx.psw.trap_arith = true;
                    return Err(CqamError::TypeMismatch {
                        instruction: "QPREPSM".to_string(),
                        detail: format!("qubit {}: (alpha, beta) = (0, 0)", i),
                    });
                }

                // Normalization check
                if (norm_sq - 1.0).abs() > 1e-10 {
                    let inv_norm = 1.0 / norm_sq.sqrt();
                    alpha = C64(alpha.0 * inv_norm, alpha.1 * inv_norm);
                    beta = C64(beta.0 * inv_norm, beta.1 * inv_norm);
                    ctx.psw.norm_warn = true;
                }

                if beta.0 * beta.0 + beta.1 * beta.1 > 1e-30 {
                    any_beta_nonzero = true;
                }

                amplitudes.push((alpha, beta));
            }

            // Call backend
            let old_handle = ctx.take_qreg(*dst).unwrap();
            let (new_handle, result) = backend.prep_product_state(old_handle, &amplitudes)?;
            ctx.set_qreg(*dst, new_handle, backend);

            // PSW updates
            ctx.psw.update_from_qmeta(result.purity, ctx.config.min_purity);
            ctx.psw.sf = any_beta_nonzero;
            ctx.psw.ef = false;
            ctx.psw.inf = false;
            Ok(())
        }

        _ => Err(CqamError::TypeMismatch {
            instruction: format!("{:?}", instr),
            detail: "Invalid instruction passed to execute_qop".to_string(),
        }),
    }
}

// =============================================================================
// Proper masked gate implementation
// =============================================================================

/// Execute a masked single-qubit gate across selected qubits using the backend.
#[allow(clippy::too_many_arguments)]
fn execute_masked_gate_backend<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    dst: u8,
    src: u8,
    mask_reg: u8,
    gate_fn: fn() -> [C64; 4],
    _instr_name: &str,
    intent: (bool, bool, bool),
) -> Result<(), CqamError> {
    if let Some(handle) = ctx.qregs[src as usize] {
        let mask = ctx.iregs.get(mask_reg)? as u64;
        let n = backend.num_qubits(handle)?;
        let gate = gate_fn();

        let ops: Vec<RegisterOp<'_>> =
            masked_qubits(mask, n).map(|qubit| RegisterOp::SingleGate { qubit, gate }).collect();
        // An empty mask leaves the state as it was, mixed or not.
        let purity = apply_to_qreg(ctx, backend, dst, src, handle, &ops)?.purity;
        ctx.psw.update_from_qmeta(purity, ctx.config.min_purity);
        ctx.psw.sf = intent.0;
        ctx.psw.ef = intent.1;
        ctx.psw.inf = intent.2;
        Ok(())
    } else {
        Err(CqamError::UninitializedRegister { file: "Q".to_string(), index: src })
    }
}

// =============================================================================
// CMEM pre-reading for integer-context kernels
// =============================================================================

/// Apply `ops` to Q[`src`] (holding `handle`) and put the result in
/// Q[`dst`]. When they are the same register the backend updates the state
/// in place; otherwise the first op makes the copy that Q[`dst`] receives.
/// On error Q[`dst`] is unchanged unless it is Q[`src`] (see
/// [`QuantumBackend::apply_in_place`]).
fn apply_to_qreg<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    dst: u8,
    src: u8,
    handle: QRegHandle,
    ops: &[RegisterOp<'_>],
) -> Result<QOpResult, CqamError> {
    if dst == src {
        return backend.apply_in_place(handle, ops);
    }
    let Some((&first, rest)) = ops.split_first() else {
        // Nothing to apply: Q[dst] gets a copy.
        let copy = backend.clone_state(handle)?;
        let result =
            QOpResult { purity: backend.purity(copy)?, num_qubits: backend.num_qubits(copy)? };
        ctx.set_qreg(dst, copy, backend);
        return Ok(result);
    };
    let (copy, mut result) = backend.apply(handle, first)?;
    if !rest.is_empty() {
        match backend.apply_in_place(copy, rest) {
            Ok(last) => result = last,
            Err(err) => {
                backend.release(copy);
                return Err(err);
            }
        }
    }
    ctx.set_qreg(dst, copy, backend);
    Ok(result)
}

/// The qubits of an `n`-qubit register that bit i of `mask` selects. A
/// 64-bit mask reaches qubits 0..64 only; wider registers' upper qubits are
/// never selected (a shift by 64 or more would overflow).
fn masked_qubits(mask: u64, n: u8) -> impl Iterator<Item = u8> {
    (0..n.min(64)).filter(move |&qubit| (mask >> qubit) & 1 == 1)
}

/// R-register value `raw` as a qubit of a register of `n` qubits. A value
/// outside `0..n` is out of range; it is not narrowed, so 256 is not qubit 0.
fn qubit_arg(raw: i64, n: u8, instruction: &str) -> Result<u8, CqamError> {
    u8::try_from(raw).ok().filter(|&q| q < n).ok_or_else(|| CqamError::QuantumIndexOutOfRange {
        instruction: instruction.to_string(),
        index: raw as usize,
        limit: n as usize,
    })
}

/// Pre-read CMEM data needed for integer-context kernels.
///
/// Returns a Vec<i64> of pre-read data. For kernels that don't need CMEM data,
/// returns an empty vec. Blocks that leave CMEM are `AddressOutOfRange`;
/// the values read are validated by the backend's kernel decoder
/// ([`cqam_core::kernel_spec::KernelSpec::decode`]).
fn pre_read_cmem_int<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    kernel: KernelId,
    param0: i64,
    param1: i64,
    handle: QRegHandle,
    backend: &B,
) -> Result<Vec<i64>, CqamError> {
    match kernel {
        KernelId::GroverIter => {
            const INSTR: &str = "QKERNEL/GROVER_ITER";
            // R[ctx1] = 0: single target in R[ctx0]; otherwise the CMEM
            // address of [count, t0, t1, ...].
            if param1 == 0 {
                return Ok(vec![]);
            }
            let count_raw = cmem_block(ctx, INSTR, param1, 1)?[0];
            let count = match usize::try_from(count_raw) {
                Ok(n) if n < CMEM_SIZE => n,
                _ => {
                    return Err(CqamError::TypeMismatch {
                        instruction: INSTR.to_string(),
                        detail: format!(
                            "target count must be 0..={}, got {}",
                            CMEM_SIZE - 1,
                            count_raw
                        ),
                    });
                }
            };
            let mut data = Vec::with_capacity(1 + count);
            data.push(count_raw);
            data.extend(cmem_block(ctx, INSTR, param1 + 1, count)?);
            Ok(data)
        }
        KernelId::ControlledU => {
            const INSTR: &str = "QKERNEL/CONTROLLED_U";
            // R[ctx0] = control qubit index
            // R[ctx1] = CMEM base of [sub_kernel, power, param_re_bits,
            //           param_im_bits, target_qubits]
            let mut data = cmem_block(ctx, INSTR, param1, 5)?;
            // A DiagonalUnitary or Permutation sub-kernel reads its diagonal
            // or table at the address in CMEM[base+2], sized by its target
            // qubits. Values that name neither are left to the decoder.
            let sub = u8::try_from(data[0]).ok().and_then(|id| KernelId::try_from(id).ok());
            let entry_cells = match sub {
                Some(KernelId::DiagonalUnitary) => 2,
                Some(KernelId::Permutation) => 1,
                _ => return Ok(data),
            };
            let n = backend.num_qubits(handle)?;
            let Some(t) = u8::try_from(data[4]).ok().filter(|&t| t < n) else {
                return Ok(data);
            };
            let t = if t == 0 { n - 1 } else { t };
            let cells = 1usize
                .checked_shl(t.into())
                .and_then(|dim| dim.checked_mul(entry_cells))
                .unwrap_or(usize::MAX);
            let sub_data = cmem_block(ctx, INSTR, data[2], cells)?;
            data.extend(sub_data);
            Ok(data)
        }
        KernelId::DiagonalUnitary => {
            const INSTR: &str = "QKERNEL/DIAGONAL_UNITARY";
            // R[ctx0] = CMEM base, R[ctx1] = dimension, that of Q[src]
            let dim = backend.dimension(handle)?;
            if param1 != dim as i64 {
                return Err(CqamError::TypeMismatch {
                    instruction: INSTR.to_string(),
                    detail: format!("dim_reg={} but Q[src] dimension={}", param1, dim),
                });
            }
            cmem_block(ctx, INSTR, param0, dim.saturating_mul(2))
        }
        KernelId::Permutation => {
            // R[ctx0] = CMEM base
            cmem_block(ctx, "QKERNEL/PERMUTATION", param0, backend.dimension(handle)?)
        }
        _ => Ok(vec![]),
    }
}

/// The CMEM address `base + offset`; an address outside CMEM is
/// `AddressOutOfRange` rather than wrapping around.
pub(crate) fn cmem_addr(instruction: &str, base: i64, offset: usize) -> Result<u16, CqamError> {
    let address = i64::try_from(offset).ok().and_then(|offset| base.checked_add(offset));
    address.and_then(|a| u16::try_from(a).ok()).ok_or_else(|| CqamError::AddressOutOfRange {
        instruction: instruction.to_string(),
        address: address.unwrap_or(i64::MAX),
    })
}

/// The `len` CMEM cells from `base`. A block that starts or ends outside
/// CMEM is `AddressOutOfRange` rather than wrapping around.
pub(crate) fn cmem_block(
    ctx: &ExecutionContext,
    instruction: &str,
    base: i64,
    len: usize,
) -> Result<Vec<i64>, CqamError> {
    let start = usize::try_from(base)
        .ok()
        .filter(|&start| start.checked_add(len).is_some_and(|end| end <= CMEM_SIZE))
        .ok_or_else(|| CqamError::AddressOutOfRange {
            instruction: instruction.to_string(),
            address: base,
        })?;
    Ok((start..start + len).map(|addr| ctx.cmem.load(addr as u16)).collect())
}

#[cfg(test)]
mod tests {
    use super::masked_qubits;

    #[test]
    fn masks_select_only_qubits_they_reach() {
        assert_eq!(masked_qubits(0b1011, 3).collect::<Vec<_>>(), vec![0, 1]);
        // Qubit 64 of a 100-qubit register used to shift by 64: a panic in
        // debug builds, bit 0 again in release builds.
        assert_eq!(masked_qubits(1, 100).collect::<Vec<_>>(), vec![0]);
        assert_eq!(masked_qubits(u64::MAX, 100).count(), 64);
    }
}
