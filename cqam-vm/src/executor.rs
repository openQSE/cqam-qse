//! Instruction dispatch for the CQAM virtual machine.
//!
//! `execute_instruction` is the central dispatch function: it handles all
//! classical instructions inline and delegates quantum operations to `qop.rs`
//! and hybrid fork/merge operations to `hybrid.rs`. PC advancement is the
//! exclusive responsibility of this module.

use cqam_core::complex::C64;
use cqam_core::constants::CMEM_SIZE;

use crate::context::ExecutionContext;
use crate::fork::ForkManager;
use crate::hybrid::execute_hybrid;
use crate::isr::{MaskableTrap, Trap};
use crate::qop::execute_qop;
use crate::resource::resource_cost;
use cqam_core::error::CqamError;
use cqam_core::instruction::{InstrClass, Instruction, ProcId};
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::register::RegFile;

/// Execute a single instruction in the given context.
///
/// Returns `Ok(())` on success, or `Err(CqamError)` on runtime errors
/// (division by zero, unknown kernel, etc.).
///
/// # PC Ownership Contract
///
/// This function is the SOLE authority on PC advancement. The runner loop
/// must NOT call `ctx.advance_pc()` independently.
pub fn execute_instruction<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    instr: &Instruction,
    fork_mgr: &mut ForkManager,
    backend: &mut B,
) -> Result<(), CqamError> {
    ctx.cycle_count += 1;

    // spec.md 8.3: no quantum instruction inside an atomic section.
    if ctx.in_atomic_section && instr.class() == InstrClass::Quantum {
        return Err(quantum_in_atomic_section(instr));
    }

    match instr {
        // =====================================================================
        // Integer arithmetic (R-file)
        // =====================================================================
        Instruction::IAdd { dst, lhs, rhs } => {
            let (result, overflowed) = ctx.iregs.get(*lhs)?.overflowing_add(ctx.iregs.get(*rhs)?);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        Instruction::ISub { dst, lhs, rhs } => {
            let (result, overflowed) = ctx.iregs.get(*lhs)?.overflowing_sub(ctx.iregs.get(*rhs)?);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        Instruction::IMul { dst, lhs, rhs } => {
            let (result, overflowed) = ctx.iregs.get(*lhs)?.overflowing_mul(ctx.iregs.get(*rhs)?);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        // Division by zero, and i64::MIN / -1 (whose quotient overflows),
        // are arithmetic faults: R[dst] = 0 and the Arithmetic trap.
        Instruction::IDiv { dst, lhs, rhs } => {
            let divisor = ctx.iregs.get(*rhs)?;
            match ctx.iregs.get(*lhs)?.checked_div(divisor) {
                Some(result) => {
                    ctx.iregs.set(*dst, result)?;
                    ctx.psw.update_from_arithmetic(result);
                }
                None => {
                    ctx.iregs.set(*dst, 0)?;
                    ctx.psw.trap_arith = true;
                }
            }
        }

        Instruction::IMod { dst, lhs, rhs } => {
            let divisor = ctx.iregs.get(*rhs)?;
            match ctx.iregs.get(*lhs)?.checked_rem(divisor) {
                Some(result) => {
                    ctx.iregs.set(*dst, result)?;
                    ctx.psw.update_from_arithmetic(result);
                }
                None => {
                    ctx.iregs.set(*dst, 0)?;
                    ctx.psw.trap_arith = true;
                }
            }
        }

        // =====================================================================
        // Integer bitwise (R-file)
        // =====================================================================
        Instruction::IAnd { dst, lhs, rhs } => {
            let result = ctx.iregs.get(*lhs)? & ctx.iregs.get(*rhs)?;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        Instruction::IOr { dst, lhs, rhs } => {
            let result = ctx.iregs.get(*lhs)? | ctx.iregs.get(*rhs)?;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        Instruction::IXor { dst, lhs, rhs } => {
            let result = ctx.iregs.get(*lhs)? ^ ctx.iregs.get(*rhs)?;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        Instruction::INot { dst, src } => {
            let result = !ctx.iregs.get(*src)?;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        Instruction::IInc { dst, src } => {
            let (result, overflowed) = ctx.iregs.get(*src)?.overflowing_add(1);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        Instruction::IDec { dst, src } => {
            let (result, overflowed) = ctx.iregs.get(*src)?.overflowing_sub(1);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        Instruction::IMov { dst, src } => {
            let result = ctx.iregs.get(*src)?;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        Instruction::FMov { dst, src } => {
            let result = ctx.fregs.get(*src)?;
            ctx.fregs.set(*dst, result)?;
            // FMOV does NOT update PSW
        }

        Instruction::ZMov { dst, src } => {
            let result = ctx.zregs.get(*src)?;
            ctx.zregs.set(*dst, result)?;
            // ZMOV does NOT update PSW
        }

        Instruction::IShl { dst, src, amt } => {
            let safe_amt = std::cmp::min(*amt, 63) as u32;
            let result = ctx.iregs.get(*src)? << safe_amt;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        Instruction::IShr { dst, src, amt } => {
            let safe_amt = std::cmp::min(*amt, 63) as u32;
            let result = ctx.iregs.get(*src)? >> safe_amt;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_arithmetic(result);
        }

        // =====================================================================
        // Integer memory
        // =====================================================================
        Instruction::ILdi { dst, imm } => {
            let result = *imm as i64;
            ctx.iregs.set(*dst, result)?;
            ctx.psw.set_zf(result == 0);
        }

        Instruction::ILdm { dst, addr } => {
            let addr = cmem_address(i64::from(*addr), 1, "ILDM")?;
            let result = ctx.cmem_load(addr);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.set_zf(result == 0);
        }

        Instruction::IStr { src, addr } => {
            let addr = cmem_address(i64::from(*addr), 1, "ISTR")?;
            let val = ctx.iregs.get(*src)?;
            ctx.cmem_store(addr, val)?;
        }

        // =====================================================================
        // Integer comparison
        // =====================================================================
        Instruction::IEq { dst, lhs, rhs } => {
            let a = ctx.iregs.get(*lhs)?;
            let b = ctx.iregs.get(*rhs)?;
            let result = if a == b { 1i64 } else { 0 };
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_predicate(result != 0);
            ctx.psw.set_zf(a == b);
            ctx.psw.set_nf(a < b);
        }

        Instruction::ILt { dst, lhs, rhs } => {
            let a = ctx.iregs.get(*lhs)?;
            let b = ctx.iregs.get(*rhs)?;
            let result = if a < b { 1i64 } else { 0 };
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_predicate(result != 0);
            ctx.psw.set_zf(a == b);
            ctx.psw.set_nf(a < b);
        }

        Instruction::IGt { dst, lhs, rhs } => {
            let a = ctx.iregs.get(*lhs)?;
            let b = ctx.iregs.get(*rhs)?;
            let result = if a > b { 1i64 } else { 0 };
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_predicate(result != 0);
            ctx.psw.set_zf(a == b);
            ctx.psw.set_nf(a < b);
        }

        Instruction::ICmp { lhs, rhs } => {
            let a = ctx.iregs.get(*lhs)?;
            let b = ctx.iregs.get(*rhs)?;
            let (result, overflowed) = a.overflowing_sub(b);
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        Instruction::ICmpI { src, imm } => {
            let a = ctx.iregs.get(*src)?;
            let b = *imm as i64;
            let (result, overflowed) = a.overflowing_sub(b);
            ctx.psw.update_from_arithmetic_with_overflow(result, overflowed);
        }

        // =====================================================================
        // Float arithmetic (F-file)
        // =====================================================================
        Instruction::FAdd { dst, lhs, rhs } => {
            let result = ctx.fregs.get(*lhs)? + ctx.fregs.get(*rhs)?;
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FSub { dst, lhs, rhs } => {
            let result = ctx.fregs.get(*lhs)? - ctx.fregs.get(*rhs)?;
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FMul { dst, lhs, rhs } => {
            let result = ctx.fregs.get(*lhs)? * ctx.fregs.get(*rhs)?;
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FDiv { dst, lhs, rhs } => {
            let divisor = ctx.fregs.get(*rhs)?;
            if divisor == 0.0 {
                return Err(CqamError::DivisionByZero { instruction: "FDIV".to_string() });
            }
            let result = ctx.fregs.get(*lhs)? / divisor;
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FLdi { dst, imm } => {
            let result = *imm as f64;
            ctx.fregs.set(*dst, result)?;
            ctx.psw.set_zf(result == 0.0);
        }

        Instruction::FLdm { dst, addr } => {
            let addr = cmem_address(i64::from(*addr), 1, "FLDM")?;
            let result = ctx.cmem_load_f64(addr);
            ctx.fregs.set(*dst, result)?;
            ctx.psw.set_zf(result == 0.0);
        }

        Instruction::FStr { src, addr } => {
            let addr = cmem_address(i64::from(*addr), 1, "FSTR")?;
            let val = ctx.fregs.get(*src)?;
            ctx.cmem_store_f64(addr, val)?;
        }

        Instruction::FEq { dst, lhs, rhs } => {
            let a = ctx.fregs.get(*lhs)?;
            let b = ctx.fregs.get(*rhs)?;
            let result = if a == b { 1i64 } else { 0 };
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_predicate(result != 0);
            ctx.psw.set_zf(a == b);
            ctx.psw.set_nf(a < b);
        }

        Instruction::FLt { dst, lhs, rhs } => {
            let a = ctx.fregs.get(*lhs)?;
            let b = ctx.fregs.get(*rhs)?;
            let result = if a < b { 1i64 } else { 0 };
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_predicate(result != 0);
            ctx.psw.set_zf(a == b);
            ctx.psw.set_nf(a < b);
        }

        Instruction::FGt { dst, lhs, rhs } => {
            let a = ctx.fregs.get(*lhs)?;
            let b = ctx.fregs.get(*rhs)?;
            let result = if a > b { 1i64 } else { 0 };
            ctx.iregs.set(*dst, result)?;
            ctx.psw.update_from_predicate(result != 0);
            ctx.psw.set_zf(a == b);
            ctx.psw.set_nf(a < b);
        }

        // =====================================================================
        // Complex arithmetic (Z-file)
        // =====================================================================
        Instruction::ZAdd { dst, lhs, rhs } => {
            let C64(ar, ai) = ctx.zregs.get(*lhs)?;
            let C64(br, bi) = ctx.zregs.get(*rhs)?;
            let (re, im) = (ar + br, ai + bi);
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.update_from_complex_arithmetic(re, im);
        }

        Instruction::ZSub { dst, lhs, rhs } => {
            let C64(ar, ai) = ctx.zregs.get(*lhs)?;
            let C64(br, bi) = ctx.zregs.get(*rhs)?;
            let (re, im) = (ar - br, ai - bi);
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.update_from_complex_arithmetic(re, im);
        }

        Instruction::ZMul { dst, lhs, rhs } => {
            let C64(ar, ai) = ctx.zregs.get(*lhs)?;
            let C64(br, bi) = ctx.zregs.get(*rhs)?;
            let (re, im) = (ar * br - ai * bi, ar * bi + ai * br);
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.update_from_complex_arithmetic(re, im);
        }

        Instruction::ZDiv { dst, lhs, rhs } => {
            let C64(ar, ai) = ctx.zregs.get(*lhs)?;
            let C64(br, bi) = ctx.zregs.get(*rhs)?;
            let denom = br * br + bi * bi;
            if denom == 0.0 {
                return Err(CqamError::DivisionByZero { instruction: "ZDIV".to_string() });
            }
            let re = (ar * br + ai * bi) / denom;
            let im = (ai * br - ar * bi) / denom;
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.update_from_complex_arithmetic(re, im);
        }

        Instruction::ZLdi { dst, imm_re, imm_im } => {
            let (re, im) = (*imm_re as f64, *imm_im as f64);
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.set_zf(re == 0.0 && im == 0.0);
        }

        Instruction::ZLdm { dst, addr } => {
            let addr = cmem_address(i64::from(*addr), 2, "ZLDM")?;
            let C64(re, im) = ctx.cmem_load_c64(addr);
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.set_zf(re == 0.0 && im == 0.0);
        }

        Instruction::ZStr { src, addr } => {
            let addr = cmem_address(i64::from(*addr), 2, "ZSTR")?;
            let val = ctx.zregs.get(*src)?;
            ctx.cmem_store_c64(addr, val)?;
        }

        // =====================================================================
        // Register-indirect memory
        // =====================================================================
        Instruction::ILdx { dst, addr_reg } => {
            let raw_addr = ctx.iregs.get(*addr_reg)?;
            let addr = cmem_address(raw_addr, 1, "ILDX")?;
            let result = ctx.cmem_load(addr);
            ctx.iregs.set(*dst, result)?;
            ctx.psw.set_zf(result == 0);
        }

        Instruction::IStrx { src, addr_reg } => {
            let raw_addr = ctx.iregs.get(*addr_reg)?;
            let addr = cmem_address(raw_addr, 1, "ISTRX")?;
            let val = ctx.iregs.get(*src)?;
            ctx.cmem_store(addr, val)?;
        }

        Instruction::FLdx { dst, addr_reg } => {
            let raw_addr = ctx.iregs.get(*addr_reg)?;
            let addr = cmem_address(raw_addr, 1, "FLDX")?;
            let result = ctx.cmem_load_f64(addr);
            ctx.fregs.set(*dst, result)?;
            ctx.psw.set_zf(result == 0.0);
        }

        Instruction::FStrx { src, addr_reg } => {
            let raw_addr = ctx.iregs.get(*addr_reg)?;
            let addr = cmem_address(raw_addr, 1, "FSTRX")?;
            let val = ctx.fregs.get(*src)?;
            ctx.cmem_store_f64(addr, val)?;
        }

        Instruction::ZLdx { dst, addr_reg } => {
            let raw_addr = ctx.iregs.get(*addr_reg)?;
            let addr = cmem_address(raw_addr, 2, "ZLDX")?;
            let C64(re, im) = ctx.cmem_load_c64(addr);
            ctx.zregs.set(*dst, C64(re, im))?;
            ctx.psw.set_zf(re == 0.0 && im == 0.0);
        }

        Instruction::ZStrx { src, addr_reg } => {
            let raw_addr = ctx.iregs.get(*addr_reg)?;
            let addr = cmem_address(raw_addr, 2, "ZSTRX")?;
            let val = ctx.zregs.get(*src)?;
            ctx.cmem_store_c64(addr, val)?;
        }

        // =====================================================================
        // Type conversion
        // =====================================================================
        Instruction::CvtIF { dst_f, src_i } => {
            let ival = ctx.iregs.get(*src_i)?;
            let result = ival as f64;
            ctx.fregs.set(*dst_f, result)?;
            ctx.psw.set_zf(result == 0.0);
            ctx.psw.set_of((result as i64) != ival); // precision loss
        }

        Instruction::CvtFI { dst_i, src_f } => {
            let fval = ctx.fregs.get(*src_f)?;
            let result = fval as i64;
            ctx.iregs.set(*dst_i, result)?;
            ctx.psw.set_zf(result == 0);
            ctx.psw.set_of((result as f64) != fval); // truncation
        }

        Instruction::CvtFZ { dst_z, src_f } => {
            let result = ctx.fregs.get(*src_f)?;
            ctx.zregs.set(*dst_z, C64(result, 0.0))?;
            ctx.psw.set_zf(result == 0.0);
        }

        Instruction::CvtZF { dst_f, src_z } => {
            let C64(re, im) = ctx.zregs.get(*src_z)?;
            ctx.fregs.set(*dst_f, re)?;
            ctx.psw.set_zf(re == 0.0);
            ctx.psw.set_of(im != 0.0); // imaginary part discarded
        }

        // =====================================================================
        // Configuration query
        // =====================================================================
        Instruction::ICCfg { dst } => {
            let n = ctx.thread_count;
            ctx.iregs.set(*dst, n as i64)?;
            ctx.psw.set_zf(n == 0);
            ctx.psw.set_nf(false);
        }

        Instruction::ITid { dst } => {
            let tid = ctx.thread_id;
            ctx.iregs.set(*dst, tid as i64)?;
            ctx.psw.set_zf(tid == 0);
            ctx.psw.set_nf(false);
        }

        Instruction::IQCfg { dst } => {
            let n = ctx.config.default_qubits;
            let max_allowed = backend.max_qubits();
            if n == 0 || n > max_allowed {
                ctx.psw.trap_arith = true;
                ctx.iregs.set(*dst, 0)?;
            } else {
                ctx.iregs.set(*dst, n as i64)?;
                ctx.psw.set_zf(false);
                ctx.psw.set_nf(false);
            }
        }

        // =====================================================================
        // Environment call
        // =====================================================================
        Instruction::Ecall { proc_id: ProcId::Exit } => {
            let code = ctx.iregs.get(0)?;
            let status = u8::try_from(code).map_err(|_| CqamError::TypeMismatch {
                instruction: "ECALL EXIT".to_string(),
                detail: format!("r0 = {} is not an exit status (0-255)", code),
            })?;
            ctx.exit_status = ctx.exit_status.max(Some(status));
            ctx.psw.trap_halt = true;
            return Ok(()); // Do NOT advance PC, as HALT
        }
        Instruction::Ecall { proc_id } => {
            let mut output = crate::ecall::render(ctx, *proc_id, &*backend)?;
            if ctx.json_output {
                output = crate::jsonl::record(ctx, *proc_id, output)?;
            }
            ctx.emit(output);
        }

        // =====================================================================
        // Control flow
        // =====================================================================
        Instruction::Jmp { target } => {
            ctx.jump_to_label(target)?;
            return Ok(()); // Do NOT advance PC
        }

        Instruction::Jif { pred, target } => {
            if ctx.iregs.get(*pred)? != 0 {
                ctx.jump_to_label(target)?;
                return Ok(()); // Jump taken: do NOT advance PC
            }
            // Fall through: advance PC normally
        }

        Instruction::Call { target } => {
            ctx.push_call();
            ctx.jump_to_label(target)?;
            return Ok(()); // Do NOT advance PC
        }

        Instruction::Ret => {
            if let Some(addr) = ctx.pop_call() {
                ctx.pc = addr;
            } else {
                // Empty call stack: RET from top-level acts as HALT
                ctx.psw.trap_halt = true;
            }
            return Ok(()); // Do NOT advance PC (already set)
        }

        Instruction::Halt => {
            ctx.psw.trap_halt = true;
            return Ok(()); // Do NOT advance PC
        }

        Instruction::Reti => {
            if let Some(addr) = ctx.pop_call() {
                ctx.pc = addr;
                ctx.psw.clear_maskable_traps();
            } else {
                // Empty call stack: RETI from top-level acts as HALT
                ctx.psw.trap_halt = true;
            }
            return Ok(()); // Do NOT advance PC (already set)
        }

        Instruction::SetIV { trap_id, target } => {
            let mt = trap_id_to_maskable(*trap_id);
            let addr = ctx.resolve_target(target)?;
            ctx.isr_table.set_handler(&Trap::Maskable(mt), addr);
        }

        // =====================================================================
        // Transcendental float operations (FSIN, FCOS, FATAN2, FSQRT)
        // =====================================================================
        Instruction::FSin { dst, src } => {
            let result = ctx.fregs.get(*src)?.sin();
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FCos { dst, src } => {
            let result = ctx.fregs.get(*src)?.cos();
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FAtan2 { dst, lhs, rhs } => {
            let y = ctx.fregs.get(*lhs)?;
            let x = ctx.fregs.get(*rhs)?;
            let result = y.atan2(x);
            ctx.fregs.set(*dst, result)?;
            ctx.psw.update_from_float_arithmetic(result);
        }

        Instruction::FSqrt { dst, src } => {
            let val = ctx.fregs.get(*src)?;
            if val < 0.0 {
                ctx.psw.trap_arith = true;
                ctx.fregs.set(*dst, f64::NAN)?;
            } else {
                let result = val.sqrt();
                ctx.fregs.set(*dst, result)?;
                ctx.psw.update_from_float_arithmetic(result);
            }
        }

        // =====================================================================
        // QXCH -- quantum register handle swap (zero gates, handle-level only)
        // =====================================================================
        // spec.md: qxch(a, a) is the identity, whatever Q[a] holds (the
        // assembler writes it as nop). Only a hand-built binary has one.
        Instruction::QXch { qa, qb } if qa == qb => {}
        Instruction::QXch { qa, qb } => {
            let handle_a = ctx.qregs[*qa as usize]
                .ok_or(CqamError::UninitializedRegister { file: RegFile::Q, index: *qa })?;
            let handle_b = ctx.qregs[*qb as usize]
                .ok_or(CqamError::UninitializedRegister { file: RegFile::Q, index: *qb })?;
            ctx.qregs[*qa as usize] = Some(handle_b);
            ctx.qregs[*qb as usize] = Some(handle_a);
            // PSW untouched
        }

        // =====================================================================
        // Quantum -- delegate to qop.rs
        // =====================================================================
        Instruction::QPrep { .. }
        | Instruction::QPrepR { .. }
        | Instruction::QEncode { .. }
        | Instruction::QKernel { .. }
        | Instruction::QKernelF { .. }
        | Instruction::QKernelZ { .. }
        | Instruction::QObserve { .. }
        | Instruction::QLoad { .. }
        | Instruction::QStore { .. }
        | Instruction::QHadM { .. }
        | Instruction::QFlip { .. }
        | Instruction::QPhase { .. }
        | Instruction::QCnot { .. }
        | Instruction::QRot { .. }
        | Instruction::QMeas { .. }
        | Instruction::QMeasP { .. }
        | Instruction::QInfo { .. }
        | Instruction::QInfoF { .. }
        | Instruction::QFrame { .. }
        | Instruction::QTensor { .. }
        | Instruction::QCustom { .. }
        | Instruction::QCz { .. }
        | Instruction::QSwap { .. }
        | Instruction::QMixed { .. }
        | Instruction::QPrepN { .. }
        | Instruction::QPtrace { .. }
        | Instruction::QReset { .. }
        | Instruction::QPreps { .. }
        | Instruction::QPrepsm { .. } => {
            execute_qop(ctx, instr, backend)?;
        }

        // =====================================================================
        // Hybrid -- delegate to hybrid.rs
        // =====================================================================
        Instruction::HFork
        | Instruction::HMerge
        | Instruction::JmpF { .. }
        | Instruction::JmpFN { .. }
        | Instruction::Jgt { .. }
        | Instruction::Jle { .. }
        | Instruction::HReduce { .. }
        | Instruction::HAtmS
        | Instruction::HAtmE => {
            let jumped = execute_hybrid(ctx, instr, fork_mgr, backend)?;
            if jumped {
                return Ok(()); // jump taken: do NOT advance PC
            }
        }

        // =====================================================================
        // Labels and Nops -- no execution, just advance PC
        // =====================================================================
        Instruction::Label(_) | Instruction::Nop => {}
    }

    // Apply resource cost and advance PC
    let delta = resource_cost(instr);
    ctx.resource_tracker.apply_delta(&delta);
    ctx.advance_pc();
    Ok(())
}

/// Convert a TrapId enum to a MaskableTrap variant.
fn trap_id_to_maskable(trap_id: cqam_core::instruction::TrapId) -> MaskableTrap {
    match trap_id {
        cqam_core::instruction::TrapId::Arithmetic => MaskableTrap::Arithmetic,
        cqam_core::instruction::TrapId::QuantumError => MaskableTrap::QuantumError,
        cqam_core::instruction::TrapId::SyncFailure => MaskableTrap::SyncFailure,
    }
}

/// spec.md 8.3: an hatms/hatme atomic section is for shared memory; a
/// quantum instruction there is an error.
fn quantum_in_atomic_section(instr: &Instruction) -> CqamError {
    CqamError::QuantumInAtomicSection { instruction: format!("{:?}", instr) }
}

/// `val`, an instruction's address or a register's value, as the CMEM
/// address of an access to `cells` cells (2 for a complex number), all of
/// them in CMEM; `AddressOutOfRange` otherwise. An access never wraps
/// around the end of CMEM.
fn cmem_address(val: i64, cells: usize, instruction: &str) -> Result<u32, CqamError> {
    match u32::try_from(val) {
        Ok(addr) if addr as usize + cells <= CMEM_SIZE => Ok(addr),
        _ => {
            Err(CqamError::AddressOutOfRange { instruction: instruction.to_string(), address: val })
        }
    }
}
