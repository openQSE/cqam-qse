//! Quantum operation handlers for the CQAM virtual machine.
//!
//! Dispatches quantum instructions to the QuantumBackend trait, extracts
//! parameters from registers/CMEM, and updates PSW flags from operation results.

use crate::context::ExecutionContext;
use crate::decoherence;
use crate::deferred::{self, Plan};
use crate::feedforward;
use crate::frame;
use crate::structure::{self, Frame};
use cqam_core::circuit_ir::{Gate1q, Gate2q, Param};
use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::CqamError;
use cqam_core::instruction::{
    DistId, FileSel, InfoSel, Instruction, KernelId, ObserveMode, RotAxis,
};
use cqam_core::kernel_spec::table_range;
use cqam_core::quantum_backend::{
    KernelParams, MonitorReadings, ObserveResult, QOpResult, QRegHandle, QuantumBackend,
    RegisterOp, parity_qubits,
};
use cqam_core::register::{HybridValue, RegFile};
use cqam_core::tag::MeasTag;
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

/// The state in `Q[q]`.
///
/// # Errors
///
/// `UninitializedRegister` if `Q[q]` holds none.
fn require_qreg(ctx: &ExecutionContext, q: u8) -> Result<QRegHandle, CqamError> {
    ctx.qregs[q as usize].ok_or(CqamError::UninitializedRegister { file: RegFile::Q, index: q })
}

/// The state in `Q[q]`, taken out of it: `Q[q]` is then empty.
///
/// # Errors
///
/// `UninitializedRegister` if `Q[q]` holds none.
fn take_required_qreg(ctx: &mut ExecutionContext, q: u8) -> Result<QRegHandle, CqamError> {
    ctx.take_qreg(q).ok_or(CqamError::UninitializedRegister { file: RegFile::Q, index: q })
}

/// The flags an operation that leaves a state the decoherence monitors read
/// as `readings` (on `backend`) sets: the decoherence flags from the
/// selected monitor's reading ([`decoherence::update`]), and its intent
/// flags (SF, EF, IF).
fn finish_qop<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &B,
    readings: MonitorReadings,
    (sf, ef, inf): (bool, bool, bool),
) {
    decoherence::update(ctx, backend.reports_purity(), readings);
    ctx.psw.sf = sf;
    ctx.psw.ef = ef;
    ctx.psw.inf = inf;
}

/// The tag of the outcome of the mid-circuit measurement just made: this
/// cycle's; unavailable on a backend without feedback, with the slot
/// postselection can fix it through, if it has one.
fn outcome_tag<B: QuantumBackend + ?Sized>(ctx: &ExecutionContext, backend: &B) -> MeasTag {
    if backend.mid_circuit_feedback() {
        return MeasTag::outcome(ctx.cycle_count, true);
    }
    match backend.measurement_slot() {
        Some(slot) => MeasTag::pending(ctx.cycle_count, slot),
        None => MeasTag::outcome(ctx.cycle_count, false),
    }
}

/// The tag of the value a measurement of the qubits `mask` writes: the
/// outcome's (`outcome`), joined with the instruction's `inputs` and the
/// frame's outcomes on those qubits. It stays exactly the outcome (for
/// [`crate::deferred`]) only when nothing else enters it: no tagged input,
/// and no frame bit flipping it.
fn measured_tag(inputs: MeasTag, outcome: MeasTag, pauli: &Frame, mask: u64) -> MeasTag {
    let frame = pauli.tag_of_x(mask);
    let flipped = (pauli.x & mask).count_ones() % 2 == 1;
    if inputs == MeasTag::NONE && frame == MeasTag::NONE && !flipped {
        outcome
    } else {
        inputs.join(outcome).join(frame)
    }
}

/// Execute a quantum instruction using the given backend.
///
/// Returns `Ok(())` on success, or `Err(CqamError)` on runtime errors. On
/// success the registers' tracked structure follows (see
/// [`crate::structure`]).
pub fn execute_qop<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    instr: &Instruction,
    backend: &mut B,
) -> Result<(), CqamError> {
    frame::flush_before(ctx, instr, backend)?;
    let pending = structure::before(ctx, instr, backend);
    execute(ctx, instr, backend)?;
    if let Some(pending) = pending {
        structure::after(ctx, pending, backend);
    }
    Ok(())
}

fn execute<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    instr: &Instruction,
    backend: &mut B,
) -> Result<(), CqamError> {
    match instr {
        Instruction::QPrep { dst, dist } => {
            prep_qreg(ctx, backend, *dst, *dist, ctx.config.default_qubits)
        }

        Instruction::QPrepR { dst, dist_reg } => {
            // The ISA defines the distribution as R[dist_reg] as u8.
            let dist = DistId::try_from(ctx.iregs.get(*dist_reg)? as u8)?;
            prep_qreg(ctx, backend, *dst, dist, ctx.config.default_qubits)
        }

        Instruction::QPrepN { dst, dist, qubit_count_reg } => {
            let count_raw = ctx.iregs.get(*qubit_count_reg)?;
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
            prep_qreg(ctx, backend, *dst, *dist, num_qubits)
        }

        Instruction::QKernel { dst, src, kernel, ctx0, ctx1, ctx2 } => {
            let param0 = ctx.iregs.get(*ctx0)?;
            let param1 = ctx.iregs.get(*ctx1)?;
            let param2 = ctx2.map(|r| ctx.iregs.get(r)).transpose()?;
            let handle = require_qreg(ctx, *src)?;
            // Pre-read CMEM data for kernels that need it
            let cmem_data =
                pre_read_cmem_int(ctx, *kernel, [param0, param1], param2, handle, backend)?;
            let params = KernelParams::Int { param0, param1, param2, cmem_data };
            apply_kernel(ctx, backend, (*dst, *src, handle), *kernel, &params)
        }

        Instruction::QKernelF { dst, src, kernel, fctx0, fctx1 } => {
            let param0 = ctx.fregs.get(*fctx0)?;
            let param1 = ctx.fregs.get(*fctx1)?;
            let handle = require_qreg(ctx, *src)?;
            let params = KernelParams::Float { param0, param1 };
            apply_kernel(ctx, backend, (*dst, *src, handle), *kernel, &params)
        }

        Instruction::QKernelZ { dst, src, kernel, zctx0, zctx1 } => {
            let param0 = ctx.zregs.get(*zctx0)?;
            let param1 = ctx.zregs.get(*zctx1)?;
            let handle = require_qreg(ctx, *src)?;
            let params = KernelParams::Complex { param0, param1 };
            apply_kernel(ctx, backend, (*dst, *src, handle), *kernel, &params)
        }

        Instruction::QObserve { dst_h, src_q, mode, ctx0, ctx1 } => {
            let handle = take_required_qreg(ctx, *src_q)?;
            let c0 = ctx.iregs.get(*ctx0)? as usize;
            let c1 = ctx.iregs.get(*ctx1)? as usize;
            // The frame's X relabels the basis states (its Z is a phase).
            let n = backend.num_qubits(handle)?;
            let flip = frame::index_mask(frame::of(ctx, handle, n).x, n);
            let c0 = if *mode == ObserveMode::Prob { c0 ^ flip as usize } else { c0 };
            let obs_result = backend.observe(handle, *mode, c0, c1)?;
            // A distribution's frequencies, on a QPU, come from these shots.
            let shots = match obs_result {
                ObserveResult::Dist(_) | ObserveResult::DeviceDist(_) => backend.observed_shots(),
                ObserveResult::Prob(_) | ObserveResult::Sample(_) => None,
            };
            let (kept, run) = backend.take_postselected_shots();
            ctx.postselection.shots_kept += kept;
            ctx.postselection.shots_run += run;
            // observe consumes the handle; no need to release
            if flip != 0 {
                ctx.structures.frame_stats.outcomes += 1;
            }

            let relabel = |pairs: Vec<(u64, f64)>| -> Vec<(u64, f64)> {
                let mut pairs: Vec<(u64, f64)> =
                    pairs.into_iter().map(|(k, p)| (k ^ flip, p)).collect();
                pairs.sort_by_key(|&(k, _)| k);
                pairs
            };
            let hval = match obs_result {
                ObserveResult::Dist(pairs) if flip != 0 => HybridValue::Dist(relabel(pairs)),
                ObserveResult::Dist(pairs) => HybridValue::Dist(pairs),
                ObserveResult::DeviceDist(dist) if flip != 0 => {
                    HybridValue::Dist(relabel(dist.0.read()?))
                }
                ObserveResult::DeviceDist(dist) => HybridValue::DeviceDist(dist),
                ObserveResult::Prob(p) => HybridValue::Float(p),
                ObserveResult::Sample(k) => {
                    let k = k ^ flip as i64;
                    ctx.psw.set_zf(k == 0);
                    HybridValue::Int(k)
                }
            };
            ctx.hregs.set(*dst_h, hval)?;
            ctx.hreg_shots[usize::from(*dst_h)] = shots;
            ctx.psw.sf = false;
            ctx.psw.ef = false;
            ctx.psw.inf = false;
            ctx.psw.mark_decohered();
            ctx.psw.mark_collapsed();
            ctx.psw.qf = false;
            Ok(())
        }

        Instruction::QLoad { dst_q, addr } => {
            // Teleportation semantics: MOVE from QMEM[addr] to Q[dst] (consumes QMEM slot)
            let handle = ctx.qmem.take(*addr).ok_or(CqamError::EmptyQMemSlot { addr: *addr })?;

            // Spend the Bell pairs; on failure the state stays in QMEM.
            if let Err(e) = spend_bell_pairs(ctx, backend, handle, "QLOAD") {
                ctx.qmem.store(*addr, handle);
                return Err(e);
            }

            // Release old Q register occupant if any
            if let Some(old) = ctx.qregs[*dst_q as usize].take() {
                backend.release(old);
            }

            // MOVE handle from QMEM[addr] to Q[dst] (teleportation -- consumes QMEM slot)
            ctx.qregs[*dst_q as usize] = Some(handle);

            // The state decayed in memory for its stay, then is teleported.
            backend.load_from_memory(handle)?;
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
            let handle = require_qreg(ctx, *src_q)?;

            spend_bell_pairs(ctx, backend, handle, "QSTORE")?;

            // Release old QMEM occupant if any
            if let Some(old) = ctx.qmem.take(*addr) {
                backend.release(old);
            }

            // MOVE handle from Q[src] to QMEM[addr] (teleportation -- consumes source)
            ctx.qregs[*src_q as usize] = None;
            ctx.qmem.store(*addr, handle);

            // Apply teleportation noise if noise model is active; from now
            // the state decays as the memory does.
            backend.apply_teleportation_noise(handle)?;
            backend.store_in_memory(handle)?;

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
            Gate1q::H,
            (true, false, false),
        ),

        Instruction::QFlip { dst, src, mask_reg } => execute_masked_gate_backend(
            ctx,
            backend,
            *dst,
            *src,
            *mask_reg,
            Gate1q::X,
            (false, false, false),
        ),

        Instruction::QPhase { dst, src, mask_reg } => execute_masked_gate_backend(
            ctx,
            backend,
            *dst,
            *src,
            *mask_reg,
            Gate1q::Z,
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

            let (handle, result) = backend.prep_from_amplitudes(&psi)?;
            ctx.set_qreg(*dst, handle, backend);
            finish_qop(ctx, backend, result.readings(), (true, false, false));
            Ok(())
        }

        Instruction::QCnot { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
            let qubits = [ctx.iregs.get(*ctrl_qubit_reg)?, ctx.iregs.get(*tgt_qubit_reg)?];
            let gate = PairGate {
                name: "QCNOT",
                gate: Gate2q::Cx,
                labels: ["ctrl", "tgt"],
                intent: (false, true, false),
            };
            apply_two_qubit_gate(ctx, backend, *dst, *src, qubits, gate)
        }

        Instruction::QRot { dst, src, qubit_reg, axis, angle_freg } => {
            let qubit_raw = ctx.iregs.get(*qubit_reg)?;
            let theta = ctx.fregs.get(*angle_freg)?;

            let handle = require_qreg(ctx, *src)?;
            let n = backend.num_qubits(handle)?;
            let qubit = qubit_arg(qubit_raw, n, "QROT")?;
            let theta = frame::rotation(ctx, backend, instr, (handle, qubit), *axis, theta)?;

            let gate = match *axis {
                RotAxis::X => Gate1q::Rx(Param::Resolved(theta)),
                RotAxis::Y => Gate1q::Ry(Param::Resolved(theta)),
                RotAxis::Z => Gate1q::Rz(Param::Resolved(theta)),
            };

            let result = apply_to_qreg(
                ctx,
                backend,
                *dst,
                *src,
                handle,
                &[RegisterOp::SingleGate { qubit, gate }],
            )?;
            finish_qop(ctx, backend, result.readings(), (true, false, false));
            Ok(())
        }

        Instruction::QMeas { dst_r, src_q, qubit_reg } => {
            let qubit_raw = ctx.iregs.get(*qubit_reg)?;

            let handle = take_required_qreg(ctx, *src_q)?;
            let n = backend.num_qubits(handle)?;
            let qubit = match qubit_arg(qubit_raw, n, "QMEAS") {
                Ok(qubit) => qubit,
                Err(e) => {
                    ctx.qregs[*src_q as usize] = Some(handle);
                    return Err(e);
                }
            };

            let pauli = frame::of(ctx, handle, n);
            let (new_handle, mut meas) = backend.measure_qubit(handle, qubit)?;
            // Old handle consumed by measure_qubit
            feedforward::measured(ctx, ctx.cycle_count, backend.clock());
            let qubit_mask = 1u64.checked_shl(u32::from(qubit)).unwrap_or(0);
            meas.outcome = frame::correct_outcome(ctx, meas.outcome, pauli.x, qubit_mask);

            // The outcome, and zf from it, are tagged with this cycle (and
            // owe the frame's outcomes).
            let inputs = ctx.iregs.write_tag();
            ctx.tags_live = true;
            let outcome_tag = outcome_tag(ctx, backend);
            ctx.set_write_tag(measured_tag(inputs, outcome_tag, &pauli, qubit_mask));
            ctx.iregs.set(*dst_r, meas.outcome as i64)?;
            ctx.qregs[*src_q as usize] = Some(new_handle);

            finish_qop(ctx, backend, meas.readings(), (false, false, false));
            ctx.psw.mark_decohered();
            ctx.psw.mark_collapsed();
            ctx.psw.set_zf(meas.outcome == 0);
            ctx.set_write_tag(inputs);
            Ok(())
        }

        Instruction::QMeasP { dst_r, src_q, mask_reg } => {
            let mask = ctx.iregs.get(*mask_reg)? as u64;
            let handle = take_required_qreg(ctx, *src_q)?;
            let n = backend.num_qubits(handle)?;
            let qubits = match parity_qubits(mask, n, "QMEASP") {
                Ok(qubits) => qubits.len(),
                Err(e) => {
                    ctx.qregs[*src_q as usize] = Some(handle);
                    return Err(e);
                }
            };

            let pauli = frame::of(ctx, handle, n);
            let (new_handle, mut meas) = backend.measure_parity(handle, mask)?;
            ctx.parity_stats.count(qubits);
            feedforward::measured(ctx, ctx.cycle_count, backend.clock());
            meas.outcome = frame::correct_outcome(ctx, meas.outcome, pauli.x, mask);

            // As for QMEAS: the outcome, and zf from it, are tagged.
            let inputs = ctx.iregs.write_tag();
            ctx.tags_live = true;
            let outcome_tag = outcome_tag(ctx, backend);
            ctx.set_write_tag(measured_tag(inputs, outcome_tag, &pauli, mask));
            ctx.iregs.set(*dst_r, meas.outcome as i64)?;
            ctx.qregs[*src_q as usize] = Some(new_handle);

            finish_qop(ctx, backend, meas.readings(), (false, false, false));
            ctx.psw.mark_decohered();
            ctx.psw.mark_collapsed();
            ctx.psw.set_zf(meas.outcome == 0);
            ctx.set_write_tag(inputs);
            Ok(())
        }

        Instruction::QInfo { dst_r, src_q, sel, arg_reg } => {
            let handle = require_qreg(ctx, *src_q)?;
            let n = backend.num_qubits(handle)?;
            let s = ctx.structures.of(handle, n);
            let value = match sel {
                InfoSel::Block => {
                    let raw = ctx.iregs.get(*arg_reg)?;
                    let qubit = qubit_arg(raw, n, "QINFO")?;
                    s.block_mask(qubit).unwrap_or(0)
                }
                InfoSel::Known => s.known(),
                InfoSel::Values => s.values(),
                InfoSel::XFrame => s.frame().x,
                InfoSel::ZFrame => s.frame().z,
                InfoSel::Erased => backend.heralded_erasures(handle)?,
            } as i64;
            // The result owes what the structure owes to outcomes, and the
            // frame's bits what the frame owes.
            let owed = match sel {
                InfoSel::XFrame | InfoSel::ZFrame => s.tag().join(s.frame().tag),
                _ => s.tag(),
            };
            let inputs = ctx.iregs.write_tag();
            ctx.set_write_tag(inputs.join(owed));
            ctx.iregs.set(*dst_r, value)?;
            ctx.set_write_tag(inputs);
            ctx.psw.update_from_arithmetic(value);
            Ok(())
        }

        Instruction::QFrame { src_q, x_reg, z_reg } => {
            let handle = require_qreg(ctx, *src_q)?;
            let n = backend.num_qubits(handle)?;
            let x = ctx.iregs.get(*x_reg)? as u64;
            let z = ctx.iregs.get(*z_reg)? as u64;
            frame::check_masks(x, z, n)?;
            // The frame itself changes with the structure (crate::structure).
            ctx.structures.frame_stats.corrections += 1;
            Ok(())
        }

        Instruction::QInfoF { dst_f, src_q } => {
            let handle = require_qreg(ctx, *src_q)?;
            let readings = backend.monitor_readings(handle)?;
            let monitor = ctx.config.monitor;
            let value = decoherence::reading(monitor, backend.reports_purity(), &readings)
                .ok_or_else(|| CqamError::MonitorUnavailable {
                    instruction: instr.to_string(),
                    monitor: monitor.name().to_string(),
                })?;
            ctx.fregs.set(*dst_f, value)?;
            Ok(())
        }

        Instruction::QTensor { dst, src0, src1 } => {
            // The parser refuses this; a binary may still hold it (every
            // opcode's all-zero word decodes). Taking Q[src0] twice used to
            // report the second take as an uninitialized register.
            if src0 == src1 {
                return Err(CqamError::TypeMismatch {
                    instruction: "QTENSOR".to_string(),
                    detail: format!(
                        "Q[{src0}] with itself would copy its state, which no-cloning forbids"
                    ),
                });
            }
            let h0 = take_required_qreg(ctx, *src0)?;
            // Without Q[src1], Q[src0] gets its state back.
            let h1 = take_required_qreg(ctx, *src1)
                .inspect_err(|_| ctx.qregs[*src0 as usize] = Some(h0))?;

            // tensor_product consumes both handles, unless it fails.
            let (new_handle, result) = backend.tensor_product(h0, h1).inspect_err(|_| {
                ctx.qregs[*src0 as usize] = Some(h0);
                ctx.qregs[*src1 as usize] = Some(h1);
            })?;

            ctx.set_qreg(*dst, new_handle, backend);
            finish_qop(ctx, backend, result.readings(), (false, false, false));
            Ok(())
        }

        Instruction::QCustom { dst, src, base_addr_reg, dim_reg } => {
            let base_addr = ctx.iregs.get(*base_addr_reg)?;
            let dim_raw = ctx.iregs.get(*dim_reg)?;

            let handle = require_qreg(ctx, *src)?;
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
            finish_qop(ctx, backend, result.readings(), (true, true, false));
            Ok(())
        }

        Instruction::QCz { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
            let qubits = [ctx.iregs.get(*ctrl_qubit_reg)?, ctx.iregs.get(*tgt_qubit_reg)?];
            let gate = PairGate {
                name: "QCZ",
                gate: Gate2q::Cz,
                labels: ["ctrl", "tgt"],
                intent: (false, true, false),
            };
            apply_two_qubit_gate(ctx, backend, *dst, *src, qubits, gate)
        }

        Instruction::QSwap { dst, src, qubit_a_reg, qubit_b_reg } => {
            let qubits = [ctx.iregs.get(*qubit_a_reg)?, ctx.iregs.get(*qubit_b_reg)?];
            let gate = PairGate {
                name: "QSWAP",
                gate: Gate2q::Swap,
                labels: ["qubit_a", "qubit_b"],
                intent: (false, false, false),
            };
            apply_two_qubit_gate(ctx, backend, *dst, *src, qubits, gate)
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

            let (handle, result) = backend.prep_mixed(&refs)?;

            ctx.set_qreg(*dst, handle, backend);
            finish_qop(ctx, backend, result.readings(), (true, false, false));
            Ok(())
        }

        Instruction::QPtrace { dst, src, num_qubits_a_reg } => {
            let num_qubits_a_raw = ctx.iregs.get(*num_qubits_a_reg)?;

            let handle = require_qreg(ctx, *src)?;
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

            // The traced-out qubits are discarded: the source is consumed,
            // as an operation into another register consumes its own.
            ctx.take_qreg(*src);
            backend.release(handle);
            ctx.set_qreg(*dst, new_handle, backend);
            finish_qop(ctx, backend, result.readings(), (false, false, false));
            Ok(())
        }

        Instruction::QReset { dst, src, qubit_reg } => {
            let qubit_raw = ctx.iregs.get(*qubit_reg)?;

            let handle = take_required_qreg(ctx, *src)?;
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
            finish_qop(ctx, backend, result.readings(), (false, false, false));
            Ok(())
        }

        Instruction::QPreps { dst, z_start, count } => {
            let count = *count as usize;
            check_product_target(ctx, backend, "QPREPS", *dst, count)?;
            prep_product(ctx, backend, "QPREPS", *dst, count, |ctx, i| {
                let alpha = ctx.zregs.get(*z_start + (2 * i) as u8)?;
                let beta = ctx.zregs.get(*z_start + (2 * i + 1) as u8)?;
                Ok((C64(alpha.0, alpha.1), C64(beta.0, beta.1)))
            })
        }

        Instruction::QPrepsm { dst, r_base, r_count } => {
            let base = ctx.iregs.get(*r_base)?;
            let count = ctx.iregs.get(*r_count)? as usize;
            check_product_target(ctx, backend, "QPREPSM", *dst, count)?;
            // (alpha.re, alpha.im, beta.re, beta.im) per qubit, inside CMEM
            let cells = cmem_block(ctx, "QPREPSM", base, 4 * count)?;
            let qubits = cells.as_chunks::<4>().0;
            prep_product(ctx, backend, "QPREPSM", *dst, count, |_, i| {
                let [re_a, im_a, re_b, im_b] = qubits[i].map(|bits| f64::from_bits(bits as u64));
                Ok((C64(re_a, im_a), C64(re_b, im_b)))
            })
        }

        _ => Err(CqamError::TypeMismatch {
            instruction: format!("{:?}", instr),
            detail: "Invalid instruction passed to execute_qop".to_string(),
        }),
    }
}

/// A two-qubit gate instruction: its name, its gate, what its two qubit
/// operands are called in errors, and its intent flags (SF, EF, IF).
struct PairGate {
    name: &'static str,
    gate: Gate2q,
    labels: [&'static str; 2],
    intent: (bool, bool, bool),
}

/// Apply `gate` to the two distinct qubits of `Q[src]` numbered by
/// `qubits`, into `Q[dst]` (QCNOT, QCZ, QSWAP).
fn apply_two_qubit_gate<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    dst: u8,
    src: u8,
    qubits: [i64; 2],
    gate: PairGate,
) -> Result<(), CqamError> {
    let PairGate { name, gate, labels, intent } = gate;
    let handle = require_qreg(ctx, src)?;
    let n = backend.num_qubits(handle)?;
    let qubit_a = qubit_arg(qubits[0], n, name)?;
    let qubit_b = qubit_arg(qubits[1], n, name)?;
    if qubit_a == qubit_b {
        return Err(CqamError::TypeMismatch {
            instruction: name.to_string(),
            detail: format!("{} ({}) == {} ({})", labels[0], qubit_a, labels[1], qubit_b),
        });
    }
    let ops = [RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate }];
    let result = apply_to_qreg(ctx, backend, dst, src, handle, &ops)?;
    finish_qop(ctx, backend, result.readings(), intent);
    Ok(())
}

/// Apply `kernel` with `params` to `Q[src]` (holding `handle`), into
/// `Q[dst]` (QKERNEL, QKERNELF, QKERNELZ), with the kernel's intent flags.
fn apply_kernel<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    (dst, src, handle): (u8, u8, QRegHandle),
    kernel: KernelId,
    params: &KernelParams,
) -> Result<(), CqamError> {
    let ops = [RegisterOp::Kernel { kernel, params }];
    let result = apply_to_qreg(ctx, backend, dst, src, handle, &ops)?;
    finish_qop(ctx, backend, result.readings(), kernel_intent(kernel));
    Ok(())
}

// =============================================================================
// Preparation
// =============================================================================

/// Prepare `dist` on `num_qubits` qubits in `Q[dst]` (QPREP, QPREPR,
/// QPREPN): a new quantum section, with the distribution's intent flags.
fn prep_qreg<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    dst: u8,
    dist: DistId,
    num_qubits: u8,
) -> Result<(), CqamError> {
    // Checked here, for every backend alike.
    if matches!(dist, DistId::Bell | DistId::Ghz) && num_qubits < 2 {
        return Err(CqamError::TypeMismatch {
            instruction: "QPREP".to_string(),
            detail: format!(
                "{} needs at least 2 qubits; the register has {}",
                dist.name(),
                num_qubits
            ),
        });
    }
    let (handle, _result) = backend.prep(dist, num_qubits, ctx.config.force_density_matrix)?;
    let (sf, ef) = dist_intent(dist);
    ctx.set_qreg(dst, handle, backend);
    ctx.psw.qf = true;
    ctx.psw.sf = sf;
    ctx.psw.ef = ef;
    ctx.psw.inf = false;
    ctx.psw.clear_decoherence();
    // nw is sticky until a named preparation, as df is.
    ctx.psw.norm_warn = false;
    ctx.psw.cf = false;
    Ok(())
}

/// Spend the Bell pairs of one teleportation (`qstore`, `qload`) of the
/// register `handle`: one a qubit, each every attempt the backend took to
/// share it ([`QuantumBackend::share_bell_pair`]), from the budget (0:
/// unlimited).
/// A budget that cannot pay for them raises the quantum error interrupt
/// and fails with `BellPairExhausted`.
fn spend_bell_pairs<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    handle: QRegHandle,
    instruction: &str,
) -> Result<(), CqamError> {
    let exhausted = |ctx: &mut ExecutionContext| {
        ctx.bell_pair_budget = 0;
        ctx.psw.int_quantum_err = true;
        Err(CqamError::BellPairExhausted { instruction: instruction.to_string() })
    };
    let limited = ctx.config.bell_pair_budget != 0;
    if limited && ctx.bell_pair_budget == 0 {
        return exhausted(ctx);
    }
    // Teleportation sends a qubit on a pair: a register takes one a qubit.
    let mut attempts = 0u32;
    for _ in 0..backend.num_qubits(handle)? {
        attempts = attempts.saturating_add(backend.share_bell_pair()?);
    }
    if limited {
        if ctx.bell_pair_budget < attempts {
            return exhausted(ctx);
        }
        ctx.bell_pair_budget -= attempts;
    }
    ctx.bell_pairs.transfers += 1;
    ctx.bell_pairs.pairs += u64::from(attempts);
    Ok(())
}

/// Check that `Q[dst]` holds a state of at least `count` qubits, for a
/// product-state preparation of `count` of them (QPREPS, QPREPSM).
fn check_product_target<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    backend: &B,
    instruction: &str,
    dst: u8,
    count: usize,
) -> Result<(), CqamError> {
    let n = backend.num_qubits(require_qreg(ctx, dst)?)?;
    if count > n as usize {
        return Err(CqamError::QuantumIndexOutOfRange {
            instruction: instruction.to_string(),
            index: count,
            limit: n as usize,
        });
    }
    Ok(())
}

/// Prepare the first `count` qubits of `Q[dst]` in a product state, qubit
/// i in alpha|0> + beta|1> with (alpha, beta) = `amplitudes(ctx, i)`. A
/// pair that is not normalised is normalised, and sets NW; a (0, 0) pair
/// raises the arithmetic trap and fails. SF is set when some qubit has a
/// |1> part.
fn prep_product<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    instruction: &str,
    dst: u8,
    count: usize,
    mut amplitudes: impl FnMut(&ExecutionContext, usize) -> Result<(C64, C64), CqamError>,
) -> Result<(), CqamError> {
    let mut any_beta_nonzero = false;
    let mut pairs: Vec<(C64, C64)> = Vec::with_capacity(count);
    for i in 0..count {
        let (mut alpha, mut beta) = amplitudes(ctx, i)?;
        let norm_sq = alpha.0 * alpha.0 + alpha.1 * alpha.1 + beta.0 * beta.0 + beta.1 * beta.1;
        if norm_sq < 1e-30 {
            ctx.psw.trap_arith = true;
            return Err(CqamError::TypeMismatch {
                instruction: instruction.to_string(),
                detail: format!("qubit {}: (alpha, beta) = (0, 0)", i),
            });
        }
        if (norm_sq - 1.0).abs() > 1e-10 {
            let inv_norm = 1.0 / norm_sq.sqrt();
            alpha = C64(alpha.0 * inv_norm, alpha.1 * inv_norm);
            beta = C64(beta.0 * inv_norm, beta.1 * inv_norm);
            ctx.psw.norm_warn = true;
        }
        if beta.0 * beta.0 + beta.1 * beta.1 > 1e-30 {
            any_beta_nonzero = true;
        }
        pairs.push((alpha, beta));
    }

    let old_handle = take_required_qreg(ctx, dst)?;
    let (new_handle, result) = backend.prep_product_state(old_handle, &pairs)?;
    ctx.set_qreg(dst, new_handle, backend);
    finish_qop(ctx, backend, result.readings(), (any_beta_nonzero, false, false));
    Ok(())
}

// =============================================================================
// Proper masked gate implementation
// =============================================================================

/// Execute a masked single-qubit gate across selected qubits using the backend.
fn execute_masked_gate_backend<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    dst: u8,
    src: u8,
    mask_reg: u8,
    gate: Gate1q,
    intent: (bool, bool, bool),
) -> Result<(), CqamError> {
    let handle = require_qreg(ctx, src)?;
    let mask = ctx.iregs.get(mask_reg)? as u64;
    let n = backend.num_qubits(handle)?;

    // A mask that is exactly outcomes the backend has not fed back: the
    // gate conditioned on them inside the circuit, or controlled by the
    // qubits that hold them (crate::deferred).
    let ops: Vec<RegisterOp<'_>> = match deferred::masked_plan(ctx, &*backend, src, mask_reg) {
        Some(Plan::Conditioned(conditions)) => {
            ctx.deferral.conditioned_uses += 1;
            ctx.deferral.conditioned_gates += conditions.len() as u64;
            conditions
                .into_iter()
                .map(|(slot, qubit)| RegisterOp::Conditioned { slot, qubit, gate: gate.clone() })
                .collect()
        }
        Some(Plan::Controlled(pairs)) => {
            let gate2 =
                deferred::controlled(&gate).ok_or_else(|| CqamError::QpuUnsupportedOperation {
                    operation: "controlled gate".to_string(),
                    detail: format!("{gate:?} has no matrix"),
                })?;
            ctx.deferral.uses += 1;
            ctx.deferral.gates += pairs.len() as u64;
            pairs
                .into_iter()
                .map(|(qubit_a, qubit_b)| RegisterOp::TwoQubitGate {
                    qubit_a,
                    qubit_b,
                    gate: gate2.clone(),
                })
                .collect()
        }
        None => masked_qubits(mask, n)
            .map(|qubit| RegisterOp::SingleGate { qubit, gate: gate.clone() })
            .collect(),
    };
    // An empty mask leaves the state as it was, mixed or not.
    let result = apply_to_qreg(ctx, backend, dst, src, handle, &ops)?;
    finish_qop(ctx, backend, result.readings(), intent);
    Ok(())
}

// =============================================================================
// CMEM pre-reading for integer-context kernels
// =============================================================================

/// Apply `ops` to the state in `Q[src]` (holding `handle`), which then
/// lives in `Q[dst]`. A quantum state cannot be copied: when `Q[dst]` is
/// another register the state moves there and `Q[src]` is left empty, as
/// `qreset` and `qstore` leave theirs. On error the state stays in
/// `Q[src]`, as the operations before the failing one left it (see
/// [`QuantumBackend::apply_in_place`]).
fn apply_to_qreg<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    dst: u8,
    src: u8,
    handle: QRegHandle,
    ops: &[RegisterOp<'_>],
) -> Result<QOpResult, CqamError> {
    let result = backend.apply_in_place(handle, ops)?;
    if dst != src {
        ctx.take_qreg(src);
        ctx.set_qreg(dst, handle, backend);
    }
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
/// Returns a `Vec<i64>` of pre-read data. For kernels that don't need CMEM data,
/// returns an empty vec. Blocks that leave CMEM are `AddressOutOfRange`;
/// the values read are validated by the backend's kernel decoder
/// ([`cqam_core::kernel_spec::KernelSpec::decode`]).
fn pre_read_cmem_int<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    kernel: KernelId,
    [param0, param1]: [i64; 2],
    param2: Option<i64>,
    handle: QRegHandle,
    backend: &B,
) -> Result<Vec<i64>, CqamError> {
    // A table kernel with a range: R[ctx0] = CMEM base, R[ctx1] = the
    // table's size, R[ctx2] = the first qubit it acts on.
    if let Some(first) = param2.filter(|_| kernel.takes_range()) {
        let n = backend.num_qubits(handle)?;
        let (_, count) = table_range(kernel, param1, first, n)?;
        let entry_cells: usize = if kernel == KernelId::DiagonalUnitary { 2 } else { 1 };
        let instruction = format!("QKERNEL/{}", kernel.name().to_uppercase());
        return cmem_block(ctx, &instruction, param0, entry_cells << count);
    }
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
pub(crate) fn cmem_addr(instruction: &str, base: i64, offset: usize) -> Result<u32, CqamError> {
    let address = i64::try_from(offset).ok().and_then(|offset| base.checked_add(offset));
    let inside = |a: i64| u32::try_from(a).ok().filter(|&a| (a as usize) < CMEM_SIZE);
    address.and_then(inside).ok_or_else(|| CqamError::AddressOutOfRange {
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
    Ok((start..start + len).map(|addr| ctx.cmem.load(addr as u32)).collect())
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
