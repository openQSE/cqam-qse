//! Instruction and program parsers.
//!
//! Contains `parse_instruction()`, `parse_instruction_at()` (the giant opcode
//! match), and `parse_program()` (the multi-pass orchestrator).

use super::helpers::*;
use super::sections::{
    check_no_overlap, parse_data_section, parse_pragma, parse_private_section, parse_shared_section,
};
use super::symbols::{
    Constants, Symbols, is_identifier, parse_equ, split_plain_label, substitute_refs,
};
use super::types::{DataSection, ParseResult, ParseWarning, ParsedProgram, ProgramMetadata};
use crate::error::CqamError;
use crate::instruction::{FlagId, Instruction, address_target};
use crate::opcode::constants::QPREPS_Z_REGS;
use crate::register::RegFile;

// =============================================================================
// Public API
// =============================================================================

/// Parse a single line of CQAM source into an Instruction.
///
/// Comments (`#` and `//`) are stripped. Blank lines return `Ok(Nop)`.
/// Unknown instructions return `Err(CqamError::ParseError { ... })`.
/// Missing or invalid operands return `Err(CqamError::ParseError { ... })`.
///
/// The text is one line, so an error is at line 1. Use
/// [`parse_instruction_at`] to give the line's number in a larger source.
pub fn parse_instruction(line: &str) -> ParseResult {
    parse_instruction_at(line, 1)
}

/// Parse a single line with a line number for error reporting.
///
/// A line with no instruction (blank or comment only) gives `Ok(Nop)`; use
/// [`parse_line_at`] to tell it apart from an explicit `nop`.
pub fn parse_instruction_at(line: &str, line_num: usize) -> ParseResult {
    parse_line_at(line, line_num).map(|instr| instr.unwrap_or(Instruction::Nop))
}

/// Parse a single line: `Ok(None)` when it holds no instruction (blank or
/// comment only), `Ok(Some(..))` for an instruction or label, `nop` included.
///
/// A single line's warnings are dropped; [`parse_program`] collects them.
pub fn parse_line_at(line: &str, line_num: usize) -> Result<Option<Instruction>, CqamError> {
    parse_line_into(line, line_num, &mut Vec::new())
}

/// [`parse_line_at`], adding any warning about the line to `warnings`.
fn parse_line_into(
    line: &str,
    line_num: usize,
    warnings: &mut Vec<ParseWarning>,
) -> Result<Option<Instruction>, CqamError> {
    let line = strip_comments(line).trim();

    if line.is_empty() {
        return Ok(None);
    }

    parse_code_at(line, line_num, warnings).map(Some)
}

/// Parse a non-empty, comment-free line.
fn parse_code_at(line: &str, line_num: usize, warnings: &mut Vec<ParseWarning>) -> ParseResult {
    // Special case: LABEL: prefix (any case; the label name keeps its case)
    if let Some(rest) = strip_prefix_ignore_case(line, "LABEL:") {
        let name = rest.trim();
        if name.is_empty() {
            return Err(CqamError::ParseError {
                line: line_num,
                message: "LABEL requires a name".to_string(),
            });
        }
        if !is_identifier(name) {
            return Err(CqamError::ParseError {
                line: line_num,
                message: format!(
                    "LABEL: '{}' is not a name (a letter or _, then letters, digits or _)",
                    name
                ),
            });
        }
        return Ok(Instruction::Label(name.to_string()));
    }

    // A plain label: `name:`. (`name: instruction` on one line is split by
    // `parse_program`.)
    if let Some((name, rest)) = split_plain_label(line) {
        if !rest.is_empty() {
            return Err(CqamError::ParseError {
                line: line_num,
                message: format!(
                    "'{}:' and '{}' are two instructions; parse them separately",
                    name, rest
                ),
            });
        }
        return Ok(Instruction::Label(name.to_string()));
    }

    let (written, remainder) = extract_opcode_and_remainder(line);
    let ops = parse_operands(remainder);

    // Mnemonics are case-insensitive: `iadd`, `Iadd` and `IADD` are the same.
    let opcode = written.to_ascii_uppercase();
    let opcode = opcode.as_str();

    // Flag-jump aliases: `jz l` is `jmpf zf, l`.
    if let Some((flag, set)) = flag_jump_alias(opcode) {
        let target = label_operand(remainder, opcode, line_num)?;
        return Ok(if set {
            Instruction::JmpF { flag, target }
        } else {
            Instruction::JmpFN { flag, target }
        });
    }

    match opcode {
        // -- Integer arithmetic (3-register) ----------------------------------
        "IADD" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IAdd { dst, lhs, rhs },
            "IADD",
            line_num,
        ),
        "ISUB" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::ISub { dst, lhs, rhs },
            "ISUB",
            line_num,
        ),
        "IMUL" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IMul { dst, lhs, rhs },
            "IMUL",
            line_num,
        ),
        "IDIV" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IDiv { dst, lhs, rhs },
            "IDIV",
            line_num,
        ),
        "IMOD" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IMod { dst, lhs, rhs },
            "IMOD",
            line_num,
        ),

        // -- Integer bitwise --------------------------------------------------
        "IAND" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IAnd { dst, lhs, rhs },
            "IAND",
            line_num,
        ),
        "IOR" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IOr { dst, lhs, rhs },
            "IOR",
            line_num,
        ),
        "IXOR" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IXor { dst, lhs, rhs },
            "IXOR",
            line_num,
        ),
        "INOT" => {
            let o = Operands::exactly(&ops, 2, "INOT", line_num)?;
            let dst = o.reg(0, RegFile::R)?;
            let src = o.reg(1, RegFile::R)?;
            Ok(Instruction::INot { dst, src })
        }
        "IINC" => match ops.len() {
            1 => {
                let dst = reg(ops[0], RegFile::R, "IINC", line_num)?;
                Ok(Instruction::IInc { dst, src: dst })
            }
            2 => {
                let dst = reg(ops[0], RegFile::R, "IINC", line_num)?;
                let src = reg(ops[1], RegFile::R, "IINC", line_num)?;
                Ok(Instruction::IInc { dst, src })
            }
            _ => Err(CqamError::ParseError {
                line: line_num,
                message: format!("IINC requires 1 or 2 operands, got {}", ops.len()),
            }),
        },
        "IDEC" => match ops.len() {
            1 => {
                let dst = reg(ops[0], RegFile::R, "IDEC", line_num)?;
                Ok(Instruction::IDec { dst, src: dst })
            }
            2 => {
                let dst = reg(ops[0], RegFile::R, "IDEC", line_num)?;
                let src = reg(ops[1], RegFile::R, "IDEC", line_num)?;
                Ok(Instruction::IDec { dst, src })
            }
            _ => Err(CqamError::ParseError {
                line: line_num,
                message: format!("IDEC requires 1 or 2 operands, got {}", ops.len()),
            }),
        },
        "IMOV" => parse_rr(
            &ops,
            [RegFile::R, RegFile::R],
            |dst, src| Instruction::IMov { dst, src },
            "IMOV",
            line_num,
        ),
        "FMOV" => parse_rr(
            &ops,
            [RegFile::F, RegFile::F],
            |dst, src| Instruction::FMov { dst, src },
            "FMOV",
            line_num,
        ),
        "ZMOV" => parse_rr(
            &ops,
            [RegFile::Z, RegFile::Z],
            |dst, src| Instruction::ZMov { dst, src },
            "ZMOV",
            line_num,
        ),
        "ISHL" => {
            parse_rr_u8(&ops, |dst, src, amt| Instruction::IShl { dst, src, amt }, "ISHL", line_num)
        }
        "ISHR" => {
            parse_rr_u8(&ops, |dst, src, amt| Instruction::IShr { dst, src, amt }, "ISHR", line_num)
        }

        // -- Integer memory ---------------------------------------------------
        "ILDI" => parse_reg_i16(
            &ops,
            RegFile::R,
            |dst, imm| Instruction::ILdi { dst, imm },
            "ILDI",
            line_num,
        ),
        "ILDM" => parse_reg_addr(
            &ops,
            RegFile::R,
            |dst, addr| Instruction::ILdm { dst, addr },
            "ILDM",
            line_num,
        ),
        "ISTR" => parse_reg_addr(
            &ops,
            RegFile::R,
            |src, addr| Instruction::IStr { src, addr },
            "ISTR",
            line_num,
        ),

        // -- Integer comparison -----------------------------------------------
        "IEQ" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IEq { dst, lhs, rhs },
            "IEQ",
            line_num,
        ),
        "ILT" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::ILt { dst, lhs, rhs },
            "ILT",
            line_num,
        ),
        "IGT" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::R, RegFile::R],
            |dst, lhs, rhs| Instruction::IGt { dst, lhs, rhs },
            "IGT",
            line_num,
        ),
        "ICMP" => {
            let o = Operands::exactly(&ops, 2, "ICMP", line_num)?;
            let lhs = o.reg(0, RegFile::R)?;
            let rhs = o.reg(1, RegFile::R)?;
            Ok(Instruction::ICmp { lhs, rhs })
        }
        "ICMPI" => {
            let o = Operands::exactly(&ops, 2, "ICMPI", line_num)?;
            let src = o.reg(0, RegFile::R)?;
            let imm = o.value(1, "immediate", parse_i16)?;
            Ok(Instruction::ICmpI { src, imm })
        }

        // -- Float arithmetic ------------------------------------------------
        "FADD" => parse_rrr(
            &ops,
            [RegFile::F, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FAdd { dst, lhs, rhs },
            "FADD",
            line_num,
        ),
        "FSUB" => parse_rrr(
            &ops,
            [RegFile::F, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FSub { dst, lhs, rhs },
            "FSUB",
            line_num,
        ),
        "FMUL" => parse_rrr(
            &ops,
            [RegFile::F, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FMul { dst, lhs, rhs },
            "FMUL",
            line_num,
        ),
        "FDIV" => parse_rrr(
            &ops,
            [RegFile::F, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FDiv { dst, lhs, rhs },
            "FDIV",
            line_num,
        ),
        "FLDI" => parse_reg_i16(
            &ops,
            RegFile::F,
            |dst, imm| Instruction::FLdi { dst, imm },
            "FLDI",
            line_num,
        ),
        "FLDM" => parse_reg_addr(
            &ops,
            RegFile::F,
            |dst, addr| Instruction::FLdm { dst, addr },
            "FLDM",
            line_num,
        ),
        "FSTR" => parse_reg_addr(
            &ops,
            RegFile::F,
            |src, addr| Instruction::FStr { src, addr },
            "FSTR",
            line_num,
        ),
        "FEQ" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FEq { dst, lhs, rhs },
            "FEQ",
            line_num,
        ),
        "FLT" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FLt { dst, lhs, rhs },
            "FLT",
            line_num,
        ),
        "FGT" => parse_rrr(
            &ops,
            [RegFile::R, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FGt { dst, lhs, rhs },
            "FGT",
            line_num,
        ),

        // -- Complex arithmetic -----------------------------------------------
        "ZADD" => parse_rrr(
            &ops,
            [RegFile::Z, RegFile::Z, RegFile::Z],
            |dst, lhs, rhs| Instruction::ZAdd { dst, lhs, rhs },
            "ZADD",
            line_num,
        ),
        "ZSUB" => parse_rrr(
            &ops,
            [RegFile::Z, RegFile::Z, RegFile::Z],
            |dst, lhs, rhs| Instruction::ZSub { dst, lhs, rhs },
            "ZSUB",
            line_num,
        ),
        "ZMUL" => parse_rrr(
            &ops,
            [RegFile::Z, RegFile::Z, RegFile::Z],
            |dst, lhs, rhs| Instruction::ZMul { dst, lhs, rhs },
            "ZMUL",
            line_num,
        ),
        "ZDIV" => parse_rrr(
            &ops,
            [RegFile::Z, RegFile::Z, RegFile::Z],
            |dst, lhs, rhs| Instruction::ZDiv { dst, lhs, rhs },
            "ZDIV",
            line_num,
        ),
        "ZLDI" => {
            let o = Operands::exactly(&ops, 3, "ZLDI", line_num)?;
            let dst = o.reg(0, RegFile::Z)?;
            let imm_re = o.value(1, "real immediate", parse_i8)?;
            let imm_im = o.value(2, "imaginary immediate", parse_i8)?;
            Ok(Instruction::ZLdi { dst, imm_re, imm_im })
        }
        "ZLDM" => parse_reg_addr(
            &ops,
            RegFile::Z,
            |dst, addr| Instruction::ZLdm { dst, addr },
            "ZLDM",
            line_num,
        ),
        "ZSTR" => parse_reg_addr(
            &ops,
            RegFile::Z,
            |src, addr| Instruction::ZStr { src, addr },
            "ZSTR",
            line_num,
        ),

        // -- Register-indirect memory -----------------------------------------
        "ILDX" => parse_rr(
            &ops,
            [RegFile::R, RegFile::R],
            |dst, addr_reg| Instruction::ILdx { dst, addr_reg },
            "ILDX",
            line_num,
        ),
        "ISTRX" => parse_rr(
            &ops,
            [RegFile::R, RegFile::R],
            |src, addr_reg| Instruction::IStrx { src, addr_reg },
            "ISTRX",
            line_num,
        ),
        "FLDX" => parse_rr(
            &ops,
            [RegFile::F, RegFile::R],
            |dst, addr_reg| Instruction::FLdx { dst, addr_reg },
            "FLDX",
            line_num,
        ),
        "FSTRX" => parse_rr(
            &ops,
            [RegFile::F, RegFile::R],
            |src, addr_reg| Instruction::FStrx { src, addr_reg },
            "FSTRX",
            line_num,
        ),
        "ZLDX" => parse_rr(
            &ops,
            [RegFile::Z, RegFile::R],
            |dst, addr_reg| Instruction::ZLdx { dst, addr_reg },
            "ZLDX",
            line_num,
        ),
        "ZSTRX" => parse_rr(
            &ops,
            [RegFile::Z, RegFile::R],
            |src, addr_reg| Instruction::ZStrx { src, addr_reg },
            "ZSTRX",
            line_num,
        ),

        // -- Type conversion --------------------------------------------------
        "CVTIF" => parse_rr(
            &ops,
            [RegFile::F, RegFile::R],
            |dst_f, src_i| Instruction::CvtIF { dst_f, src_i },
            "CVTIF",
            line_num,
        ),
        "CVTFI" => parse_rr(
            &ops,
            [RegFile::R, RegFile::F],
            |dst_i, src_f| Instruction::CvtFI { dst_i, src_f },
            "CVTFI",
            line_num,
        ),
        "CVTFZ" => parse_rr(
            &ops,
            [RegFile::Z, RegFile::F],
            |dst_z, src_f| Instruction::CvtFZ { dst_z, src_f },
            "CVTFZ",
            line_num,
        ),
        "CVTZF" => parse_rr(
            &ops,
            [RegFile::F, RegFile::Z],
            |dst_f, src_z| Instruction::CvtZF { dst_f, src_z },
            "CVTZF",
            line_num,
        ),

        // -- Configuration query ----------------------------------------------
        "IQCFG" => {
            let o = Operands::exactly(&ops, 1, "IQCFG", line_num)?;
            let dst = o.reg(0, RegFile::R)?;
            Ok(Instruction::IQCfg { dst })
        }
        "ICCFG" => {
            let o = Operands::exactly(&ops, 1, "ICCFG", line_num)?;
            let dst = o.reg(0, RegFile::R)?;
            Ok(Instruction::ICCfg { dst })
        }
        "ITID" => {
            let o = Operands::exactly(&ops, 1, "ITID", line_num)?;
            let dst = o.reg(0, RegFile::R)?;
            Ok(Instruction::ITid { dst })
        }

        // -- Environment call -------------------------------------------------
        "ECALL" => {
            let arg = remainder.trim();
            if arg.is_empty() {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: "ECALL requires a procedure name or ID".to_string(),
                });
            }
            use crate::instruction::ProcId;
            let pid = if let Some(p) = ProcId::from_name(arg) {
                p
            } else {
                let raw = arg.parse::<u8>().map_err(|_| CqamError::ParseError {
                    line: line_num,
                    message: format!("ECALL: unknown procedure '{}'", arg),
                })?;
                ProcId::try_from(raw).map_err(|_| CqamError::ParseError {
                    line: line_num,
                    message: format!("ECALL: invalid proc_id {}", raw),
                })?
            };
            Ok(Instruction::Ecall { proc_id: pid })
        }

        // -- Control flow -----------------------------------------------------
        "JMP" => Ok(Instruction::Jmp { target: label_operand(remainder, opcode, line_num)? }),
        "JIF" => {
            let o = Operands::exactly(&ops, 2, "JIF", line_num)?;
            let pred = o.reg(0, RegFile::R)?;
            let target = label_operand(ops[1], opcode, line_num)?;
            Ok(Instruction::Jif { pred, target })
        }
        "CALL" => Ok(Instruction::Call { target: label_operand(remainder, opcode, line_num)? }),
        "RET" => Ok(Instruction::Ret),
        "RETI" => Ok(Instruction::Reti),
        "HALT" => Ok(Instruction::Halt),
        "SETIV" => {
            Operands::exactly(&ops, 2, "SETIV", line_num)?;
            let trap_id = crate::instruction::TrapId::from_token(ops[0]).ok_or_else(|| {
                CqamError::ParseError {
                    line: line_num,
                    message: format!("SETIV: invalid trap ID '{}'", ops[0]),
                }
            })?;
            let target = label_operand(ops[1], opcode, line_num)?;
            Ok(Instruction::SetIV { trap_id, target })
        }

        // -- Quantum ----------------------------------------------------------
        "QPREP" => {
            let o = Operands::exactly(&ops, 2, "QPREP", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let dist = crate::instruction::DistId::from_token(ops[1]).ok_or_else(|| {
                CqamError::ParseError {
                    line: line_num,
                    message: format!("QPREP: invalid distribution ID '{}'", ops[1]),
                }
            })?;
            Ok(Instruction::QPrep { dst, dist })
        }
        "QKERNEL" => {
            // diag and perm take a sixth operand: the first qubit of the
            // range their table acts on.
            let ranged = ops.len() == 6;
            let o = Operands::exactly(&ops, if ranged { 6 } else { 5 }, "QKERNEL", line_num)?;
            let kernel = parse_kernel_id(ops[0], "QKERNEL", line_num)?;
            if ranged && !kernel.takes_range() {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        "QKERNEL: {} takes 5 operands; only diag and perm take a sixth, the first qubit of their range",
                        kernel.mnemonic().to_lowercase()
                    ),
                });
            }
            let dst = o.reg(1, RegFile::Q)?;
            let src = o.reg(2, RegFile::Q)?;
            let ctx0 = o.reg(3, RegFile::R)?;
            let ctx1 = o.reg(4, RegFile::R)?;
            let ctx2 = if ranged { Some(o.reg(5, RegFile::R)?) } else { None };
            Ok(Instruction::QKernel { dst, src, kernel, ctx0, ctx1, ctx2 })
        }
        "QKERNELF" => {
            let o = Operands::exactly(&ops, 5, "QKERNELF", line_num)?;
            let kernel = parse_kernel_id(ops[0], "QKERNELF", line_num)?;
            let dst = o.reg(1, RegFile::Q)?;
            let src = o.reg(2, RegFile::Q)?;
            let fctx0 = o.reg(3, RegFile::F)?;
            let fctx1 = o.reg(4, RegFile::F)?;
            Ok(Instruction::QKernelF { dst, src, kernel, fctx0, fctx1 })
        }
        "QKERNELZ" => {
            let o = Operands::exactly(&ops, 5, "QKERNELZ", line_num)?;
            let kernel = parse_kernel_id(ops[0], "QKERNELZ", line_num)?;
            let dst = o.reg(1, RegFile::Q)?;
            let src = o.reg(2, RegFile::Q)?;
            let zctx0 = o.reg(3, RegFile::Z)?;
            let zctx1 = o.reg(4, RegFile::Z)?;
            Ok(Instruction::QKernelZ { dst, src, kernel, zctx0, zctx1 })
        }
        "QOBSERVE" => parse_qobserve(&ops, "QOBSERVE", line_num),
        "QLOAD" => {
            let o = Operands::exactly(&ops, 2, "QLOAD", line_num)?;
            let dst_q = o.reg(0, RegFile::Q)?;
            let addr = o.value(1, "address", parse_u8)?;
            Ok(Instruction::QLoad { dst_q, addr })
        }
        "QSTORE" => {
            let o = Operands::exactly(&ops, 2, "QSTORE", line_num)?;
            let src_q = o.reg(0, RegFile::Q)?;
            let addr = o.value(1, "address", parse_u8)?;
            Ok(Instruction::QStore { src_q, addr })
        }

        "QPREPR" => {
            let o = Operands::exactly(&ops, 2, "QPREPR", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let dist_reg = o.reg(1, RegFile::R)?;
            Ok(Instruction::QPrepR { dst, dist_reg })
        }
        "QHADM" => parse_qqr(
            &ops,
            |dst, src, mask_reg| Instruction::QHadM { dst, src, mask_reg },
            "QHADM",
            line_num,
        ),
        "QFLIP" => parse_qqr(
            &ops,
            |dst, src, mask_reg| Instruction::QFlip { dst, src, mask_reg },
            "QFLIP",
            line_num,
        ),
        "QPHASE" => parse_qqr(
            &ops,
            |dst, src, mask_reg| Instruction::QPhase { dst, src, mask_reg },
            "QPHASE",
            line_num,
        ),
        "QCNOT" => {
            let o = Operands::exactly(&ops, 4, "QCNOT", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let src = o.reg(1, RegFile::Q)?;
            let ctrl_qubit_reg = o.reg(2, RegFile::R)?;
            let tgt_qubit_reg = o.reg(3, RegFile::R)?;
            Ok(Instruction::QCnot { dst, src, ctrl_qubit_reg, tgt_qubit_reg })
        }
        "QROT" => {
            let o = Operands::exactly(&ops, 5, "QROT", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let src = o.reg(1, RegFile::Q)?;
            let qubit_reg = o.reg(2, RegFile::R)?;
            let axis = parse_rot_axis(ops[3]).ok_or_else(|| CqamError::ParseError {
                line: line_num,
                message: format!("QROT: invalid axis '{}' (expected 0/X, 1/Y, 2/Z)", ops[3]),
            })?;
            let angle_freg = o.reg(4, RegFile::F)?;
            Ok(Instruction::QRot { dst, src, qubit_reg, axis, angle_freg })
        }
        "QMEAS" => {
            let o = Operands::exactly(&ops, 3, "QMEAS", line_num)?;
            let dst_r = o.reg(0, RegFile::R)?;
            let src_q = o.reg(1, RegFile::Q)?;
            let qubit_reg = o.reg(2, RegFile::R)?;
            Ok(Instruction::QMeas { dst_r, src_q, qubit_reg })
        }
        "QINFO" => {
            let o = Operands::exactly(&ops, 4, "QINFO", line_num)?;
            let dst_r = o.reg(0, RegFile::R)?;
            let src_q = o.reg(1, RegFile::Q)?;
            let sel = o.value(2, "selector", crate::instruction::InfoSel::parse)?;
            let arg_reg = o.reg(3, RegFile::R)?;
            Ok(Instruction::QInfo { dst_r, src_q, sel, arg_reg })
        }
        "QFRAME" => {
            let o = Operands::exactly(&ops, 3, "QFRAME", line_num)?;
            let src_q = o.reg(0, RegFile::Q)?;
            let x_reg = o.reg(1, RegFile::R)?;
            let z_reg = o.reg(2, RegFile::R)?;
            Ok(Instruction::QFrame { src_q, x_reg, z_reg })
        }
        "QINFOF" => {
            let o = Operands::exactly(&ops, 2, "QINFOF", line_num)?;
            let dst_f = o.reg(0, RegFile::F)?;
            let src_q = o.reg(1, RegFile::Q)?;
            Ok(Instruction::QInfoF { dst_f, src_q })
        }
        "QMEASP" => {
            let o = Operands::exactly(&ops, 3, "QMEASP", line_num)?;
            let dst_r = o.reg(0, RegFile::R)?;
            let src_q = o.reg(1, RegFile::Q)?;
            let mask_reg = o.reg(2, RegFile::R)?;
            Ok(Instruction::QMeasP { dst_r, src_q, mask_reg })
        }
        "QTENSOR" => {
            let o = Operands::exactly(&ops, 3, "QTENSOR", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let src0 = o.reg(1, RegFile::Q)?;
            let src1 = o.reg(2, RegFile::Q)?;
            if src0 == src1 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        "QTENSOR: q{src0} with itself would copy its state, which no-cloning forbids; the sources must be two registers"
                    ),
                });
            }
            Ok(Instruction::QTensor { dst, src0, src1 })
        }
        "QCUSTOM" => {
            let o = Operands::exactly(&ops, 4, "QCUSTOM", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let src = o.reg(1, RegFile::Q)?;
            let base_addr_reg = o.reg(2, RegFile::R)?;
            let dim_reg = o.reg(3, RegFile::R)?;
            Ok(Instruction::QCustom { dst, src, base_addr_reg, dim_reg })
        }
        "QCZ" => {
            let o = Operands::exactly(&ops, 4, "QCZ", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let src = o.reg(1, RegFile::Q)?;
            let ctrl_qubit_reg = o.reg(2, RegFile::R)?;
            let tgt_qubit_reg = o.reg(3, RegFile::R)?;
            Ok(Instruction::QCz { dst, src, ctrl_qubit_reg, tgt_qubit_reg })
        }
        "QSWAP" => {
            let o = Operands::exactly(&ops, 4, "QSWAP", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let src = o.reg(1, RegFile::Q)?;
            let qubit_a_reg = o.reg(2, RegFile::R)?;
            let qubit_b_reg = o.reg(3, RegFile::R)?;
            Ok(Instruction::QSwap { dst, src, qubit_a_reg, qubit_b_reg })
        }
        "QENCODE" => {
            let o = Operands::exactly(&ops, 4, "QENCODE", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let count = o.value(2, "count", parse_u8)?;
            let file_sel = {
                let raw = parse_u8(ops[3]).ok_or_else(|| CqamError::ParseError {
                    line: line_num,
                    message: format!("QENCODE: invalid file_sel '{}'", ops[3]),
                })?;
                crate::instruction::FileSel::try_from(raw).map_err(|_| CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        "QENCODE: file_sel must be 0 (R), 1 (F), or 2 (Z), got {}",
                        raw
                    ),
                })?
            };
            // src_base names a register of the file that file_sel selects.
            let src_base = reg(ops[1], RegFile::from(file_sel), "QENCODE", line_num)?;
            Ok(Instruction::QEncode { dst, src_base, count, file_sel })
        }

        // -- Mixed-state, partial-trace, reset, and float math instructions -------
        "QMIXED" => {
            let o = Operands::exactly(&ops, 3, "QMIXED", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let base_addr_reg = o.reg(1, RegFile::R)?;
            let count_reg = o.reg(2, RegFile::R)?;
            Ok(Instruction::QMixed { dst, base_addr_reg, count_reg })
        }
        "QPREPN" => {
            let o = Operands::exactly(&ops, 3, "QPREPN", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let dist = crate::instruction::DistId::from_token(ops[1]).ok_or_else(|| {
                CqamError::ParseError {
                    line: line_num,
                    message: format!("QPREPN: invalid distribution ID '{}'", ops[1]),
                }
            })?;
            let qubit_count_reg = o.reg(2, RegFile::R)?;
            Ok(Instruction::QPrepN { dst, dist, qubit_count_reg })
        }
        "FSIN" => parse_rr(
            &ops,
            [RegFile::F, RegFile::F],
            |dst, src| Instruction::FSin { dst, src },
            "FSIN",
            line_num,
        ),
        "FCOS" => parse_rr(
            &ops,
            [RegFile::F, RegFile::F],
            |dst, src| Instruction::FCos { dst, src },
            "FCOS",
            line_num,
        ),
        "FATAN2" => parse_rrr(
            &ops,
            [RegFile::F, RegFile::F, RegFile::F],
            |dst, lhs, rhs| Instruction::FAtan2 { dst, lhs, rhs },
            "FATAN2",
            line_num,
        ),
        "FSQRT" => parse_rr(
            &ops,
            [RegFile::F, RegFile::F],
            |dst, src| Instruction::FSqrt { dst, src },
            "FSQRT",
            line_num,
        ),
        "QPTRACE" => parse_qqr(
            &ops,
            |dst, src, num_qubits_a_reg| Instruction::QPtrace { dst, src, num_qubits_a_reg },
            "QPTRACE",
            line_num,
        ),
        "QRESET" => parse_qqr(
            &ops,
            |dst, src, qubit_reg| Instruction::QReset { dst, src, qubit_reg },
            "QRESET",
            line_num,
        ),

        "QPREPS" => {
            // QPREPS Qdst, Z_start, count
            let o = Operands::exactly(&ops, 3, "QPREPS", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let z_start = o.reg(1, RegFile::Z)?;
            let count = o.value(2, "count", parse_u8)?;
            // The amplitude pairs lie in z0-z7 (the encoder checks it too).
            let end = u32::from(z_start) + 2 * u32::from(count);
            if end > QPREPS_Z_REGS {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        "QPREPS: z_start({}) + 2*count({}) = {} is past z7 (qpreps reads z0-z7)",
                        z_start, count, end
                    ),
                });
            }
            Ok(Instruction::QPreps { dst, z_start, count })
        }

        "QPREPSM" => {
            // QPREPSM Qdst, Rbase, Rcount
            let o = Operands::exactly(&ops, 3, "QPREPSM", line_num)?;
            let dst = o.reg(0, RegFile::Q)?;
            let r_base = o.reg(1, RegFile::R)?;
            let r_count = o.reg(2, RegFile::R)?;
            Ok(Instruction::QPrepsm { dst, r_base, r_count })
        }

        "QXCH" => {
            let o = Operands::exactly(&ops, 2, "QXCH", line_num)?;
            let qa = o.reg(0, RegFile::Q)?;
            let qb = o.reg(1, RegFile::Q)?;
            if qa == qb {
                // isa.md: a self-swap is encoded as nop.
                warnings.push(ParseWarning {
                    line: line_num,
                    message: format!("qxch q{qa}, q{qb} swaps a register with itself; it is a nop"),
                });
                return Ok(Instruction::Nop);
            }
            Ok(Instruction::QXch { qa, qb })
        }

        // -- Hybrid -----------------------------------------------------------
        "HFORK" => Ok(Instruction::HFork),
        "HMERGE" => Ok(Instruction::HMerge),
        "HATMS" => Ok(Instruction::HAtmS),
        "HATME" => Ok(Instruction::HAtmE),
        "JMPF" | "JMPFN" => {
            Operands::exactly(&ops, 2, opcode, line_num)?;
            let flag = if let Some(id) = FlagId::from_mnemonic(ops[0]) {
                id
            } else {
                let raw = parse_u8(ops[0]).ok_or_else(|| CqamError::ParseError {
                    line: line_num,
                    message: format!("{}: unknown flag '{}' (expected ZF, NF, OF, PF, QF, SF, EF, HF, DF, CF, FK, MG, IF, AF, NW, or numeric ID)", opcode, ops[0]),
                })?;
                FlagId::try_from(raw).map_err(|_| CqamError::ParseError {
                    line: line_num,
                    message: format!("{}: invalid flag ID {}", opcode, raw),
                })?
            };
            let target = label_operand(ops[1], opcode, line_num)?;
            Ok(if opcode == "JMPF" {
                Instruction::JmpF { flag, target }
            } else {
                Instruction::JmpFN { flag, target }
            })
        }
        "JGT" => Ok(Instruction::Jgt { target: label_operand(remainder, opcode, line_num)? }),
        "JLE" => Ok(Instruction::Jle { target: label_operand(remainder, opcode, line_num)? }),

        "HREDUCE" => {
            let o = Operands::exactly(&ops, 3, "HREDUCE", line_num)?;
            let func = if let Some(id) = crate::instruction::ReduceFn::from_mnemonic(ops[0]) {
                id
            } else {
                let raw = parse_u8(ops[0]).ok_or_else(|| CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        "HREDUCE: unknown function '{}' (expected ROUND, FLOOR, CEILI, TRUNC, ABSOL, NEGAT, MAGNI, PHASE, REALP, IMAGP, MEANT, MODEV, ARGMX, VARNC, CONJZ, NEGTZ, EXPCT, or numeric ID)",
                        ops[0]
                    ),
                })?;
                crate::instruction::ReduceFn::try_from(raw).map_err(|_| CqamError::ParseError {
                    line: line_num,
                    message: format!("HREDUCE: invalid function ID {}", raw),
                })?
            };
            let src = o.reg(1, RegFile::H)?;
            // The result goes to R, F or Z depending on the function.
            let dst = reg(ops[2], RegFile::from(func.output_file()), "HREDUCE", line_num)?;
            Ok(Instruction::HReduce { src, dst, func })
        }

        // NOP explicitly
        "NOP" => Ok(Instruction::Nop),

        // Unknown instruction
        _ => Err(CqamError::ParseError {
            line: line_num,
            message: format!("Unknown instruction: '{}'", written),
        }),
    }
}

/// Parse a complete multi-line CQAM program into a vector of instructions.
///
/// - Iterates over each line of `source`
/// - Calls `parse_line_at()` on each line with 1-based line number
/// - Skips lines with no instruction (blank lines, comments); an explicit
///   `nop` is kept, so it takes its address like any other instruction
/// - Propagates parse errors
///
/// # Errors
///
/// Returns `Err(CqamError::ParseError { line, message })` on the first
/// malformed instruction. All subsequent lines are not parsed after the first
/// error.
///
/// # Examples
///
/// ```
/// use cqam_core::parser::parse_program;
/// use cqam_core::instruction::Instruction;
///
/// // Comments (# or //) and blank lines are ignored.
/// let source = "ildi r0, 3\nildi r1, 4\niadd r2, r0, r1\nhalt\n";
///
/// let parsed = parse_program(source).unwrap();
/// assert_eq!(parsed.instructions.len(), 4);
/// assert!(matches!(parsed.instructions[2], Instruction::IAdd { dst: 2, lhs: 0, rhs: 1 }));
/// ```
pub fn parse_program(source: &str) -> Result<ParsedProgram, CqamError> {
    let mut metadata = ProgramMetadata::default();
    let mut constants = Constants::new();

    // --- Pass 1: Split lines into sections, extract pragmas and .equ ------
    #[derive(PartialEq)]
    enum Section {
        Code,
        Data,
        Shared,
        Private,
    }
    let mut current_section = Section::Code;
    let mut data_lines: Vec<(usize, &str)> = Vec::new(); // (1-based line num, line)
    let mut shared_lines: Vec<(usize, &str)> = Vec::new();
    let mut private_lines: Vec<(usize, &str)> = Vec::new();
    let mut code_lines: Vec<(usize, &str)> = Vec::new();

    for (idx, line) in source.lines().enumerate() {
        let line_num = idx + 1;
        let trimmed = line.trim();

        // Pragma directives belong to no section
        if let Some(stripped) = trimmed.strip_prefix("#!") {
            parse_pragma(stripped.trim(), line_num, &mut metadata)?;
            continue;
        }

        // Section directives
        if trimmed.eq_ignore_ascii_case(".data") {
            current_section = Section::Data;
            continue;
        }
        if trimmed.eq_ignore_ascii_case(".shared") {
            current_section = Section::Shared;
            continue;
        }
        if trimmed.eq_ignore_ascii_case(".private") {
            current_section = Section::Private;
            continue;
        }
        if trimmed.eq_ignore_ascii_case(".code") {
            current_section = Section::Code;
            continue;
        }

        // Named constants, in any section: `.equ NAME, value`
        if parse_equ(strip_comments(trimmed).trim(), line_num, &mut constants)? {
            continue;
        }

        match current_section {
            Section::Data => data_lines.push((line_num, line)),
            Section::Shared => shared_lines.push((line_num, line)),
            Section::Private => private_lines.push((line_num, line)),
            Section::Code => code_lines.push((line_num, line)),
        }
    }

    // Data directives may use constants and the labels defined above them
    // (`.org @BASE`, `.i64 @N, @table`); `.shared` may use any `.data` label.
    let in_data = |line: &str, n: usize, so_far: &DataSection| {
        let symbols =
            Symbols { constants: &constants, data: None, shared: None, partial: Some(so_far) };
        substitute_refs(line, n, &symbols)
    };

    // --- Pass 2: Parse data directives, build label table ------------------
    let (data_section, data_cells) = parse_data_section(&data_lines, &in_data)?;

    // --- Pass 2b: Parse .shared section (reuses data directive parser) -----
    let in_shared = |line: &str, n: usize, so_far: &DataSection| {
        let symbols = Symbols {
            constants: &constants,
            data: Some(&data_section),
            shared: None,
            partial: Some(so_far),
        };
        substitute_refs(line, n, &symbols)
    };
    let (shared_section, shared_cells) = parse_shared_section(&shared_lines, &in_shared)?;
    if let Some((_, line)) = shared_cells.first() {
        check_no_overlap(&data_cells, &shared_section, *line)?;
    }

    // --- Pass 2c: Parse .private section ----------------------------------
    let only_constants = Symbols { constants: &constants, data: None, shared: None, partial: None };
    let private_lines = private_lines
        .iter()
        .map(|&(n, l)| substitute_refs(l, n, &only_constants).map(|l| (n, l)))
        .collect::<Result<Vec<_>, _>>()?;
    let private_lines: Vec<(usize, &str)> =
        private_lines.iter().map(|(n, l)| (*n, l.as_str())).collect();
    let private_section = parse_private_section(&private_lines)?;

    // A name means one thing: a constant or a data label, not both.
    for (name, (_, line)) in &constants {
        if data_section.labels.contains_key(name) || shared_section.labels.contains_key(name) {
            return Err(CqamError::ParseError {
                line: *line,
                message: format!(".equ {}: '{}' is also a data label", name, name),
            });
        }
    }

    // --- Pass 3: Substitute @ references, parse instructions ---------------
    let symbols = Symbols {
        constants: &constants,
        data: Some(&data_section),
        shared: Some(&shared_section),
        partial: None,
    };
    let mut instructions = Vec::new();
    let mut source_lines = Vec::new();
    let mut warnings = Vec::new();
    for (line_num, line) in code_lines {
        let substituted = substitute_refs(line, line_num, &symbols)?;
        let code = strip_comments(&substituted).trim();
        // `name: instruction`: the label, then the instruction.
        let (label, code) = match split_plain_label(code) {
            Some((name, rest)) => (Some(Instruction::Label(name.to_string())), rest),
            None => (None, code),
        };
        let instr = parse_line_into(code, line_num, &mut warnings)?;
        for instr in label.into_iter().chain(instr) {
            instructions.push(instr);
            source_lines.push(line_num);
        }
    }

    Ok(ParsedProgram {
        instructions,
        source_lines,
        metadata,
        data_section,
        shared_section,
        private_section,
        warnings,
    })
}

/// The flag a jump alias tests, and whether it jumps when the flag is set
/// (`jmpf`) or clear (`jmpfn`).
fn flag_jump_alias(mnemonic: &str) -> Option<(FlagId, bool)> {
    Some(match mnemonic {
        // Signed comparisons
        "JEQ" | "JZ" => (FlagId::Zf, true),
        "JNE" | "JNZ" => (FlagId::Zf, false),
        "JLT" => (FlagId::Nf, true),
        "JGE" => (FlagId::Nf, false),
        "JOV" => (FlagId::Of, true),
        "JNO" => (FlagId::Of, false),
        // Quantum conditions
        "JQACT" => (FlagId::Qf, true),
        "JSUP" => (FlagId::Sf, true),
        "JENT" => (FlagId::Ef, true),
        "JINF" => (FlagId::If, true),
        "JCOL" => (FlagId::Cf, true),
        "JDEC" => (FlagId::Df, true),
        "JNRM" => (FlagId::Nw, true),
        _ => return None,
    })
}

/// A jump, call or handler target: a label name, or `@` and a word address
/// (as the disassembler writes an address with no label).
fn label_operand(operand: &str, mnemonic: &str, line_num: usize) -> Result<String, CqamError> {
    let label = operand.trim();
    if label.is_empty() {
        return Err(CqamError::ParseError {
            line: line_num,
            message: format!("{} requires a target label", mnemonic),
        });
    }
    if !is_identifier(label) && address_target(label).is_none() {
        return Err(CqamError::ParseError {
            line: line_num,
            message: format!(
                "{}: '{}' is not a target (a label name, or @ and a word address)",
                mnemonic, label
            ),
        });
    }
    Ok(label.to_string())
}
