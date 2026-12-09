//! Instruction decoding: 32-bit word -> `Instruction`.
//!
//! Contains the main `decode()` and `decode_with_debug()` functions,
//! the `mnemonic()` lookup, and all bit-field extraction helpers.

use std::collections::HashMap;

use crate::error::CqamError;
use crate::instruction::*;

use super::constants::{mnemonic, op};

/// Decode a 32-bit instruction word into an `Instruction`.
///
/// Jump and call targets are represented as address strings of the form
/// `@NNNN` where NNNN is the decimal word address. Label pseudo-instructions
/// are decoded with synthetic names `_L{id}`.
///
/// # Errors
///
/// Returns `CqamError::InvalidOpcode` if the opcode byte is not recognized,
/// an invalid-ID error if a selector field (distribution, kernel, flag...)
/// holds no valid value, and `CqamError::DecodeError` (with `pc` 0, for the
/// caller to fill in) if a bit the instruction's format does not use is
/// set: a word decodes only if it is exactly what its instruction encodes
/// to.
pub fn decode(word: u32) -> Result<Instruction, CqamError> {
    decode_with_debug(word, &HashMap::new())
}

/// Decode a 32-bit instruction word with debug symbol resolution.
///
/// If the word is a LABEL instruction and the label's numeric ID appears
/// in `debug_map`, the original label name is restored. Otherwise, a
/// synthetic name `_L{id}` is generated.
///
/// For jump/call instructions, addresses are formatted as `@{addr}` strings.
/// (cqam-as's `disassemble`, which sees the whole program, names a target
/// that lands on a label.)
///
/// # Errors
///
/// Same as `decode()`.
pub fn decode_with_debug(
    word: u32,
    debug_map: &HashMap<u16, String>,
) -> Result<Instruction, CqamError> {
    let instruction = decode_fields(word, debug_map)?;
    // Encoding the instruction gives back every bit it uses; any other bit
    // set in the word is reserved. A label encodes its own id.
    let mut labels = HashMap::new();
    if let Instruction::Label(name) = &instruction {
        labels.insert(name.clone(), u32::from(extract_u16_at(word, 8)));
    }
    let canonical =
        super::encode::encode(&instruction, &labels).map_err(|e| CqamError::DecodeError {
            pc: 0,
            message: format!("word {word:#010x} does not re-encode: {e}"),
        })?;
    if canonical != word {
        return Err(CqamError::DecodeError {
            pc: 0,
            message: format!(
                "word {word:#010x} ({}) has reserved bits set: {:#010x}",
                mnemonic(extract_opcode(word)).unwrap_or("?"),
                word ^ canonical
            ),
        });
    }
    Ok(instruction)
}

/// The instruction a word's opcode and operand fields describe, ignoring
/// the bits its format does not use.
fn decode_fields(word: u32, debug_map: &HashMap<u16, String>) -> Result<Instruction, CqamError> {
    let opcode = extract_opcode(word);

    match opcode {
        // -- N-format (no operands) -------------------------------------------
        op::NOP => Ok(Instruction::Nop),
        op::RET => Ok(Instruction::Ret),
        op::HALT => Ok(Instruction::Halt),
        op::HFORK => Ok(Instruction::HFork),
        op::HMERGE => Ok(Instruction::HMerge),
        op::HATMS => Ok(Instruction::HAtmS),
        op::HATME => Ok(Instruction::HAtmE),
        op::RETI => Ok(Instruction::Reti),
        op::ECALL => {
            let raw = extract_reg4(word, 20);
            let proc_id = ProcId::try_from(raw)?;
            Ok(Instruction::Ecall { proc_id })
        }

        // -- RRR-format (3-register) ------------------------------------------
        op::IADD => decode_rrr(word, |dst, lhs, rhs| Instruction::IAdd { dst, lhs, rhs }),
        op::ISUB => decode_rrr(word, |dst, lhs, rhs| Instruction::ISub { dst, lhs, rhs }),
        op::IMUL => decode_rrr(word, |dst, lhs, rhs| Instruction::IMul { dst, lhs, rhs }),
        op::IDIV => decode_rrr(word, |dst, lhs, rhs| Instruction::IDiv { dst, lhs, rhs }),
        op::IMOD => decode_rrr(word, |dst, lhs, rhs| Instruction::IMod { dst, lhs, rhs }),
        op::IAND => decode_rrr(word, |dst, lhs, rhs| Instruction::IAnd { dst, lhs, rhs }),
        op::IOR => decode_rrr(word, |dst, lhs, rhs| Instruction::IOr { dst, lhs, rhs }),
        op::IXOR => decode_rrr(word, |dst, lhs, rhs| Instruction::IXor { dst, lhs, rhs }),
        op::IEQ => decode_rrr(word, |dst, lhs, rhs| Instruction::IEq { dst, lhs, rhs }),
        op::ILT => decode_rrr(word, |dst, lhs, rhs| Instruction::ILt { dst, lhs, rhs }),
        op::IGT => decode_rrr(word, |dst, lhs, rhs| Instruction::IGt { dst, lhs, rhs }),
        op::FADD => decode_rrr(word, |dst, lhs, rhs| Instruction::FAdd { dst, lhs, rhs }),
        op::FSUB => decode_rrr(word, |dst, lhs, rhs| Instruction::FSub { dst, lhs, rhs }),
        op::FMUL => decode_rrr(word, |dst, lhs, rhs| Instruction::FMul { dst, lhs, rhs }),
        op::FDIV => decode_rrr(word, |dst, lhs, rhs| Instruction::FDiv { dst, lhs, rhs }),
        op::FEQ => decode_rrr(word, |dst, lhs, rhs| Instruction::FEq { dst, lhs, rhs }),
        op::FLT => decode_rrr(word, |dst, lhs, rhs| Instruction::FLt { dst, lhs, rhs }),
        op::FGT => decode_rrr(word, |dst, lhs, rhs| Instruction::FGt { dst, lhs, rhs }),
        op::ZADD => decode_rrr(word, |dst, lhs, rhs| Instruction::ZAdd { dst, lhs, rhs }),
        op::ZSUB => decode_rrr(word, |dst, lhs, rhs| Instruction::ZSub { dst, lhs, rhs }),
        op::ZMUL => decode_rrr(word, |dst, lhs, rhs| Instruction::ZMul { dst, lhs, rhs }),
        op::ZDIV => decode_rrr(word, |dst, lhs, rhs| Instruction::ZDiv { dst, lhs, rhs }),

        // -- RR-format (2-register) -------------------------------------------
        op::INOT => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::INot { dst, src })
        }
        op::IINC => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::IInc { dst, src })
        }
        op::IDEC => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::IDec { dst, src })
        }
        op::IMOV => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::IMov { dst, src })
        }
        op::FMOV => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::FMov { dst, src })
        }
        op::ZMOV => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::ZMov { dst, src })
        }
        op::CVTIF => {
            let dst_f = extract_reg4(word, 20);
            let src_i = extract_reg4(word, 16);
            Ok(Instruction::CvtIF { dst_f, src_i })
        }
        op::CVTFI => {
            let dst_i = extract_reg4(word, 20);
            let src_f = extract_reg4(word, 16);
            Ok(Instruction::CvtFI { dst_i, src_f })
        }
        op::CVTFZ => {
            let dst_z = extract_reg4(word, 20);
            let src_f = extract_reg4(word, 16);
            Ok(Instruction::CvtFZ { dst_z, src_f })
        }
        op::CVTZF => {
            let dst_f = extract_reg4(word, 20);
            let src_z = extract_reg4(word, 16);
            Ok(Instruction::CvtZF { dst_f, src_z })
        }

        // -- Configuration query (R1-format) ----------------------------------
        op::IQCFG => {
            let dst = extract_reg4(word, 20);
            Ok(Instruction::IQCfg { dst })
        }
        op::ICCFG => {
            let dst = extract_reg4(word, 20);
            Ok(Instruction::ICCfg { dst })
        }
        op::ITID => {
            let dst = extract_reg4(word, 20);
            Ok(Instruction::ITid { dst })
        }

        // -- RR-format (register-indirect memory) -----------------------------
        op::ILDX => {
            let dst = extract_reg4(word, 20);
            let addr_reg = extract_reg4(word, 16);
            Ok(Instruction::ILdx { dst, addr_reg })
        }
        op::ISTRX => {
            let src = extract_reg4(word, 20);
            let addr_reg = extract_reg4(word, 16);
            Ok(Instruction::IStrx { src, addr_reg })
        }
        op::FLDX => {
            let dst = extract_reg4(word, 20);
            let addr_reg = extract_reg4(word, 16);
            Ok(Instruction::FLdx { dst, addr_reg })
        }
        op::FSTRX => {
            let src = extract_reg4(word, 20);
            let addr_reg = extract_reg4(word, 16);
            Ok(Instruction::FStrx { src, addr_reg })
        }
        op::ZLDX => {
            let dst = extract_reg4(word, 20);
            let addr_reg = extract_reg4(word, 16);
            Ok(Instruction::ZLdx { dst, addr_reg })
        }
        op::ZSTRX => {
            let src = extract_reg4(word, 20);
            let addr_reg = extract_reg4(word, 16);
            Ok(Instruction::ZStrx { src, addr_reg })
        }

        // -- RRS-format (2-register + shift) ----------------------------------
        op::ISHL => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            let amt = extract_u6(word, 10);
            Ok(Instruction::IShl { dst, src, amt })
        }
        op::ISHR => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            let amt = extract_u6(word, 10);
            Ok(Instruction::IShr { dst, src, amt })
        }

        // -- RI-format (register + 16-bit immediate) --------------------------
        op::ILDI => {
            let dst = extract_reg4(word, 20);
            let imm = extract_i16(word);
            Ok(Instruction::ILdi { dst, imm })
        }
        op::FLDI => {
            let dst = extract_reg4(word, 20);
            let imm = extract_i16(word);
            Ok(Instruction::FLdi { dst, imm })
        }

        // -- ZI-format (complex immediate) ------------------------------------
        op::ZLDI => {
            let dst = extract_reg4(word, 20);
            let imm_re = extract_u8(word, 8) as i8;
            let imm_im = extract_u8(word, 0) as i8;
            Ok(Instruction::ZLdi { dst, imm_re, imm_im })
        }

        // -- RA-format (register + 20-bit CMEM address) -----------------------
        op::ILDM => {
            let dst = extract_reg4(word, 20);
            let addr = extract_u20(word);
            Ok(Instruction::ILdm { dst, addr })
        }
        op::ISTR => {
            let src = extract_reg4(word, 20);
            let addr = extract_u20(word);
            Ok(Instruction::IStr { src, addr })
        }
        op::FLDM => {
            let dst = extract_reg4(word, 20);
            let addr = extract_u20(word);
            Ok(Instruction::FLdm { dst, addr })
        }
        op::FSTR => {
            let src = extract_reg4(word, 20);
            let addr = extract_u20(word);
            Ok(Instruction::FStr { src, addr })
        }
        op::ZLDM => {
            let dst = extract_reg4(word, 20);
            let addr = extract_u20(word);
            Ok(Instruction::ZLdm { dst, addr })
        }
        op::ZSTR => {
            let src = extract_reg4(word, 20);
            let addr = extract_u20(word);
            Ok(Instruction::ZStr { src, addr })
        }

        // -- J-format (24-bit jump address) -----------------------------------
        op::JMP => {
            let addr = extract_u24(word);
            Ok(Instruction::Jmp { target: format!("@{}", addr) })
        }
        op::CALL => {
            let addr = extract_u24(word);
            Ok(Instruction::Call { target: format!("@{}", addr) })
        }

        // -- JR-format (predicate + 16-bit address) ---------------------------
        op::JIF => {
            let pred = extract_reg4(word, 20);
            let addr = extract_u16(word);
            Ok(Instruction::Jif { pred, target: format!("@{}", addr) })
        }
        op::JMPF => {
            let raw = extract_reg4(word, 20);
            let flag = FlagId::try_from(raw)?;
            let addr = extract_u16(word);
            Ok(Instruction::JmpF { flag, target: format!("@{}", addr) })
        }
        op::JMPFN => {
            let raw = extract_reg4(word, 20);
            let flag = FlagId::try_from(raw)?;
            let addr = extract_u16(word);
            Ok(Instruction::JmpFN { flag, target: format!("@{}", addr) })
        }
        op::JGT => {
            let addr = extract_u24(word);
            Ok(Instruction::Jgt { target: format!("@{}", addr) })
        }
        op::JLE => {
            let addr = extract_u24(word);
            Ok(Instruction::Jle { target: format!("@{}", addr) })
        }
        op::ICMP => {
            // lhs at bit 16, rhs at bit 12 (dst=0 is ignored)
            let lhs = extract_reg4(word, 16);
            let rhs = extract_reg4(word, 12);
            Ok(Instruction::ICmp { lhs, rhs })
        }
        op::ICMPI => {
            let src = extract_reg4(word, 20);
            let imm = extract_i16(word);
            Ok(Instruction::ICmpI { src, imm })
        }
        op::SETIV => {
            let raw = extract_reg4(word, 20);
            let trap_id = TrapId::try_from(raw)?;
            let addr = extract_u16(word);
            Ok(Instruction::SetIV { trap_id, target: format!("@{}", addr) })
        }

        // -- QP-format (quantum prepare) --------------------------------------
        op::QPREP => {
            let dst = extract_reg3(word, 21);
            let raw_dist = extract_reg3(word, 18);
            let dist = DistId::try_from(raw_dist)?;
            Ok(Instruction::QPrep { dst, dist })
        }

        // -- Q-format (quantum kernel) ----------------------------------------
        op::QKERNEL => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let raw_kernel = extract_u5(word, 13);
            let kernel = KernelId::try_from(raw_kernel)?;
            let ctx0 = extract_reg4(word, 9);
            let ctx1 = extract_reg4(word, 5);
            // Bit 4 marks a range, its first qubit in R[bits 3..0].
            let ctx2 = (word >> 4 & 1 == 1).then(|| extract_reg4(word, 0));
            Ok(Instruction::QKernel { dst, src, kernel, ctx0, ctx1, ctx2 })
        }

        // -- Q-format (quantum kernel with float context) ---------------------
        op::QKERNELF => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let raw_kernel = extract_u5(word, 13);
            let kernel = KernelId::try_from(raw_kernel)?;
            let fctx0 = extract_reg4(word, 9);
            let fctx1 = extract_reg4(word, 5);
            Ok(Instruction::QKernelF { dst, src, kernel, fctx0, fctx1 })
        }

        // -- Q-format (quantum kernel with complex context) -------------------
        op::QKERNELZ => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let raw_kernel = extract_u5(word, 13);
            let kernel = KernelId::try_from(raw_kernel)?;
            let zctx0 = extract_reg4(word, 9);
            let zctx1 = extract_reg4(word, 5);
            Ok(Instruction::QKernelZ { dst, src, kernel, zctx0, zctx1 })
        }

        // -- QXch-format (quantum register handle swap) ---------------------------
        op::QXCH => {
            let qa = extract_reg3(word, 21);
            let qb = extract_reg3(word, 18);
            Ok(Instruction::QXch { qa, qb })
        }

        // -- QR-format (quantum prepare from register) ----------------------------
        op::QPREPR => {
            let dst = extract_reg3(word, 21);
            let dist_reg = extract_reg4(word, 16);
            Ok(Instruction::QPrepR { dst, dist_reg })
        }

        // -- QE-format (quantum encode from registers) ----------------------------
        op::QENCODE => {
            let dst = extract_reg3(word, 21);
            let src_base = extract_reg4(word, 16);
            let count = extract_reg4(word, 12);
            let raw_file_sel = extract_u2(word, 10);
            let file_sel = FileSel::try_from(raw_file_sel)?;
            Ok(Instruction::QEncode { dst, src_base, count, file_sel })
        }

        // -- QMK-format (masked gate operations) ----------------------------------
        op::QHADM => {
            let dst_q = extract_reg3(word, 21);
            let src_q = extract_reg3(word, 18);
            let mask_reg = extract_reg4(word, 10);
            Ok(Instruction::QHadM { dst: dst_q, src: src_q, mask_reg })
        }
        op::QFLIP => {
            let dst_q = extract_reg3(word, 21);
            let src_q = extract_reg3(word, 18);
            let mask_reg = extract_reg4(word, 10);
            Ok(Instruction::QFlip { dst: dst_q, src: src_q, mask_reg })
        }
        op::QPHASE => {
            let dst_q = extract_reg3(word, 21);
            let src_q = extract_reg3(word, 18);
            let mask_reg = extract_reg4(word, 10);
            Ok(Instruction::QPhase { dst: dst_q, src: src_q, mask_reg })
        }

        // -- Q2R2-format (two-qubit CNOT gate) ------------------------------------
        op::QCNOT => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let ctrl_qubit_reg = extract_reg4(word, 14);
            let tgt_qubit_reg = extract_reg4(word, 10);
            Ok(Instruction::QCnot { dst, src, ctrl_qubit_reg, tgt_qubit_reg })
        }

        // -- QROT-format (parameterized rotation) ---------------------------------
        op::QROT => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let qubit_reg = extract_reg4(word, 14);
            let raw_axis = ((word >> 12) & 0x3) as u8;
            let axis = RotAxis::try_from(raw_axis)?;
            let angle_freg = extract_reg4(word, 8);
            Ok(Instruction::QRot { dst, src, qubit_reg, axis, angle_freg })
        }

        // -- QMEAS-format (partial and parity measurement) ------------------------
        op::QMEAS => {
            let dst_r = extract_reg4(word, 20);
            let src_q = extract_reg3(word, 17);
            let qubit_reg = extract_reg4(word, 13);
            Ok(Instruction::QMeas { dst_r, src_q, qubit_reg })
        }
        // -- QINFO-format: [opcode:8][dst_r:4][src_q:3][sel:3][arg_reg:4][_:10] --
        op::QINFO => {
            let dst_r = extract_reg4(word, 20);
            let src_q = extract_reg3(word, 17);
            let sel = InfoSel::try_from(((word >> 14) & 0x7) as u8)?;
            let arg_reg = extract_reg4(word, 10);
            Ok(Instruction::QInfo { dst_r, src_q, sel, arg_reg })
        }
        // -- QINFOF-format: [opcode:8][dst_f:4][src_q:3][_:17] -------------------
        op::QINFOF => {
            let dst_f = extract_reg4(word, 20);
            let src_q = extract_reg3(word, 17);
            Ok(Instruction::QInfoF { dst_f, src_q })
        }
        // -- QFRAME-format: [opcode:8][src_q:3][x_reg:4][z_reg:4][_:13] ---------
        op::QFRAME => {
            let src_q = extract_reg3(word, 21);
            let x_reg = extract_reg4(word, 17);
            let z_reg = extract_reg4(word, 13);
            Ok(Instruction::QFrame { src_q, x_reg, z_reg })
        }
        op::QMEASP => {
            let dst_r = extract_reg4(word, 20);
            let src_q = extract_reg3(word, 17);
            let mask_reg = extract_reg4(word, 13);
            Ok(Instruction::QMeasP { dst_r, src_q, mask_reg })
        }

        // -- QQQ-format (tensor product) ------------------------------------------
        op::QTENSOR => {
            let dst = extract_reg3(word, 21);
            let src0 = extract_reg3(word, 18);
            let src1 = extract_reg3(word, 15);
            Ok(Instruction::QTensor { dst, src0, src1 })
        }

        // -- Q2R2-format (custom unitary, CZ, SWAP) ------------------------------
        op::QCUSTOM => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let base_addr_reg = extract_reg4(word, 14);
            let dim_reg = extract_reg4(word, 10);
            Ok(Instruction::QCustom { dst, src, base_addr_reg, dim_reg })
        }

        op::QCZ => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let ctrl_qubit_reg = extract_reg4(word, 14);
            let tgt_qubit_reg = extract_reg4(word, 10);
            Ok(Instruction::QCz { dst, src, ctrl_qubit_reg, tgt_qubit_reg })
        }

        op::QSWAP => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let qubit_a_reg = extract_reg4(word, 14);
            let qubit_b_reg = extract_reg4(word, 10);
            Ok(Instruction::QSwap { dst, src, qubit_a_reg, qubit_b_reg })
        }

        // -- QMIXED: mixed-state preparation from classical memory --
        op::QMIXED => {
            let dst = extract_reg3(word, 21);
            let base_addr_reg = extract_reg4(word, 17);
            let count_reg = extract_reg4(word, 13);
            Ok(Instruction::QMixed { dst, base_addr_reg, count_reg })
        }

        // -- QPREPN: variable qubit count state preparation --
        op::QPREPN => {
            let dst = extract_reg3(word, 21);
            let raw_dist = extract_reg3(word, 18);
            let dist = DistId::try_from(raw_dist)?;
            let qubit_count_reg = extract_reg4(word, 14);
            Ok(Instruction::QPrepN { dst, dist, qubit_count_reg })
        }

        // -- Transcendental float operations (FSIN, FCOS, FATAN2, FSQRT) --
        op::FSIN => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::FSin { dst, src })
        }
        op::FCOS => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::FCos { dst, src })
        }
        op::FATAN2 => decode_rrr(word, |dst, lhs, rhs| Instruction::FAtan2 { dst, lhs, rhs }),
        op::FSQRT => {
            let dst = extract_reg4(word, 20);
            let src = extract_reg4(word, 16);
            Ok(Instruction::FSqrt { dst, src })
        }

        // -- QPTRACE: partial trace over subsystem B --
        op::QPTRACE => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let num_qubits_a_reg = extract_reg4(word, 10);
            Ok(Instruction::QPtrace { dst, src, num_qubits_a_reg })
        }

        // -- QRESET: measure and conditionally flip a qubit to |0> --
        op::QRESET => {
            let dst = extract_reg3(word, 21);
            let src = extract_reg3(word, 18);
            let qubit_reg = extract_reg4(word, 10);
            Ok(Instruction::QReset { dst, src, qubit_reg })
        }

        // -- QPREPS: register-direct product state prep --
        op::QPREPS => {
            let dst = extract_reg3(word, 21);
            let z_start = extract_reg3(word, 18);
            let count = extract_reg3(word, 15);
            Ok(Instruction::QPreps { dst, z_start, count })
        }

        // -- QPREPSM: CMEM-indirect product state prep --
        op::QPREPSM => {
            let dst = extract_reg3(word, 21);
            let r_base = extract_reg4(word, 17);
            let r_count = extract_reg4(word, 13);
            Ok(Instruction::QPrepsm { dst, r_base, r_count })
        }

        // -- QO-format (quantum observe, extended) --------------------------------
        op::QOBSERVE => {
            let dst_h = extract_reg3(word, 21);
            let src_q = extract_reg3(word, 18);
            let raw_mode = extract_u2(word, 16);
            let mode = ObserveMode::try_from(raw_mode)?;
            let ctx0 = extract_reg4(word, 12);
            let ctx1 = extract_reg4(word, 8);
            Ok(Instruction::QObserve { dst_h, src_q, mode, ctx0, ctx1 })
        }
        // 0x40 reserved (was QSAMPLE, removed)

        // -- QS-format (quantum memory) ---------------------------------------
        op::QLOAD => {
            let dst_q = extract_reg3(word, 21);
            let addr = extract_u8(word, 8);
            Ok(Instruction::QLoad { dst_q, addr })
        }
        op::QSTORE => {
            let src_q = extract_reg3(word, 21);
            let addr = extract_u8(word, 8);
            Ok(Instruction::QStore { src_q, addr })
        }

        // -- HR-format (hybrid reduce) ----------------------------------------
        op::HREDUCE => {
            let src = extract_reg4(word, 20);
            let dst = extract_reg4(word, 16);
            let raw_func = extract_u5(word, 11);
            let func = ReduceFn::try_from(raw_func)?;
            Ok(Instruction::HReduce { src, dst, func })
        }

        // -- L-format (label pseudo-instruction) ------------------------------
        op::LABEL => {
            let label_id = extract_u16_at(word, 8);
            let name =
                debug_map.get(&label_id).cloned().unwrap_or_else(|| format!("_L{}", label_id));
            Ok(Instruction::Label(name))
        }

        // -- Unknown opcode ---------------------------------------------------
        _ => Err(CqamError::InvalidOpcode(opcode)),
    }
}

// =============================================================================
// Internal decoding helpers
// =============================================================================

/// Extract the 8-bit opcode from a 32-bit instruction word.
fn extract_opcode(word: u32) -> u8 {
    ((word >> 24) & 0xFF) as u8
}

/// Extract a 4-bit field at the given bit position (MSB-relative).
fn extract_reg4(word: u32, shift: u32) -> u8 {
    ((word >> shift) & 0x0F) as u8
}

/// Extract a 3-bit field at the given bit position.
fn extract_reg3(word: u32, shift: u32) -> u8 {
    ((word >> shift) & 0x07) as u8
}

/// Extract a 2-bit field at the given bit position.
fn extract_u2(word: u32, shift: u32) -> u8 {
    ((word >> shift) & 0x03) as u8
}

/// Extract a 5-bit field at the given bit position.
fn extract_u5(word: u32, shift: u32) -> u8 {
    ((word >> shift) & 0x1F) as u8
}

/// Extract a 6-bit field at the given bit position.
fn extract_u6(word: u32, shift: u32) -> u8 {
    ((word >> shift) & 0x3F) as u8
}

/// Extract an 8-bit field at the given bit position.
fn extract_u8(word: u32, shift: u32) -> u8 {
    ((word >> shift) & 0xFF) as u8
}

/// Extract a 20-bit unsigned field from the low 20 bits.
fn extract_u20(word: u32) -> u32 {
    word & 0x000F_FFFF
}

/// Extract a 16-bit unsigned field from the low 16 bits.
fn extract_u16(word: u32) -> u16 {
    (word & 0xFFFF) as u16
}

/// Extract a 16-bit signed field from the low 16 bits.
fn extract_i16(word: u32) -> i16 {
    (word & 0xFFFF) as u16 as i16
}

/// Extract a 24-bit unsigned field from the low 24 bits.
fn extract_u24(word: u32) -> u32 {
    word & 0x00FF_FFFF
}

/// Extract a 16-bit field at a given bit position.
fn extract_u16_at(word: u32, shift: u32) -> u16 {
    ((word >> shift) & 0xFFFF) as u16
}

/// Decode helper for RRR-format instructions.
fn decode_rrr<F>(word: u32, make: F) -> Result<Instruction, CqamError>
where
    F: FnOnce(u8, u8, u8) -> Instruction,
{
    let dst = extract_reg4(word, 20);
    let lhs = extract_reg4(word, 16);
    let rhs = extract_reg4(word, 12);
    Ok(make(dst, lhs, rhs))
}
