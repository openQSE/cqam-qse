//! Instructions as assembly text: `impl Display for Instruction`.

use std::fmt;

use super::{Instruction, ObserveMode};
use crate::register::RegFile;

/// A keyword written in lowercase.
struct Lower<'a>(&'a str);

impl fmt::Display for Lower<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.chars().try_for_each(|c| fmt::Write::write_char(f, c.to_ascii_lowercase()))
    }
}

/// One line of assembly, in lowercase, that `parse_instruction` reads back
/// as the same instruction: mnemonics, registers and keywords in lowercase,
/// label names and targets as they are, a label as `name:`. Every field is
/// written, so the text assembles to the same word; qobserve leaves out
/// only context registers that are 0 and that its mode does not read.
impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instruction::Nop => f.write_str("nop"),
            // A label named `label` is written `label: label`: alone,
            // `label:` reads as that keyword with no name.
            Instruction::Label(name) if name.eq_ignore_ascii_case("label") => {
                write!(f, "label: {}", name)
            }
            Instruction::Label(name) => write!(f, "{}:", name),

            // Integer arithmetic
            Instruction::IAdd { dst, lhs, rhs } => write!(f, "iadd r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::ISub { dst, lhs, rhs } => write!(f, "isub r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::IMul { dst, lhs, rhs } => write!(f, "imul r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::IDiv { dst, lhs, rhs } => write!(f, "idiv r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::IMod { dst, lhs, rhs } => write!(f, "imod r{}, r{}, r{}", dst, lhs, rhs),

            // Integer bitwise
            Instruction::IAnd { dst, lhs, rhs } => write!(f, "iand r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::IOr { dst, lhs, rhs } => write!(f, "ior r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::IXor { dst, lhs, rhs } => write!(f, "ixor r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::INot { dst, src } => write!(f, "inot r{}, r{}", dst, src),
            Instruction::IInc { dst, src } => write!(f, "iinc r{}, r{}", dst, src),
            Instruction::IDec { dst, src } => write!(f, "idec r{}, r{}", dst, src),
            Instruction::IMov { dst, src } => write!(f, "imov r{}, r{}", dst, src),
            Instruction::IShl { dst, src, amt } => write!(f, "ishl r{}, r{}, {}", dst, src, amt),
            Instruction::IShr { dst, src, amt } => write!(f, "ishr r{}, r{}, {}", dst, src, amt),

            // Integer memory
            Instruction::ILdi { dst, imm } => write!(f, "ildi r{}, {}", dst, imm),
            Instruction::ILdm { dst, addr } => write!(f, "ildm r{}, {}", dst, addr),
            Instruction::IStr { src, addr } => write!(f, "istr r{}, {}", src, addr),

            // Integer comparison
            Instruction::IEq { dst, lhs, rhs } => write!(f, "ieq r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::ILt { dst, lhs, rhs } => write!(f, "ilt r{}, r{}, r{}", dst, lhs, rhs),
            Instruction::IGt { dst, lhs, rhs } => write!(f, "igt r{}, r{}, r{}", dst, lhs, rhs),

            // Float arithmetic
            Instruction::FAdd { dst, lhs, rhs } => write!(f, "fadd f{}, f{}, f{}", dst, lhs, rhs),
            Instruction::FSub { dst, lhs, rhs } => write!(f, "fsub f{}, f{}, f{}", dst, lhs, rhs),
            Instruction::FMul { dst, lhs, rhs } => write!(f, "fmul f{}, f{}, f{}", dst, lhs, rhs),
            Instruction::FDiv { dst, lhs, rhs } => write!(f, "fdiv f{}, f{}, f{}", dst, lhs, rhs),
            Instruction::FLdi { dst, imm } => write!(f, "fldi f{}, {}", dst, imm),
            Instruction::FLdm { dst, addr } => write!(f, "fldm f{}, {}", dst, addr),
            Instruction::FMov { dst, src } => write!(f, "fmov f{}, f{}", dst, src),
            Instruction::FStr { src, addr } => write!(f, "fstr f{}, {}", src, addr),
            Instruction::FEq { dst, lhs, rhs } => write!(f, "feq r{}, f{}, f{}", dst, lhs, rhs),
            Instruction::FLt { dst, lhs, rhs } => write!(f, "flt r{}, f{}, f{}", dst, lhs, rhs),
            Instruction::FGt { dst, lhs, rhs } => write!(f, "fgt r{}, f{}, f{}", dst, lhs, rhs),

            // Complex arithmetic
            Instruction::ZAdd { dst, lhs, rhs } => write!(f, "zadd z{}, z{}, z{}", dst, lhs, rhs),
            Instruction::ZSub { dst, lhs, rhs } => write!(f, "zsub z{}, z{}, z{}", dst, lhs, rhs),
            Instruction::ZMul { dst, lhs, rhs } => write!(f, "zmul z{}, z{}, z{}", dst, lhs, rhs),
            Instruction::ZDiv { dst, lhs, rhs } => write!(f, "zdiv z{}, z{}, z{}", dst, lhs, rhs),
            Instruction::ZMov { dst, src } => write!(f, "zmov z{}, z{}", dst, src),
            Instruction::ZLdi { dst, imm_re, imm_im } => {
                write!(f, "zldi z{}, {}, {}", dst, imm_re, imm_im)
            }
            Instruction::ZLdm { dst, addr } => write!(f, "zldm z{}, {}", dst, addr),
            Instruction::ZStr { src, addr } => write!(f, "zstr z{}, {}", src, addr),

            // Register-indirect memory
            Instruction::ILdx { dst, addr_reg } => write!(f, "ildx r{}, r{}", dst, addr_reg),
            Instruction::IStrx { src, addr_reg } => write!(f, "istrx r{}, r{}", src, addr_reg),
            Instruction::FLdx { dst, addr_reg } => write!(f, "fldx f{}, r{}", dst, addr_reg),
            Instruction::FStrx { src, addr_reg } => write!(f, "fstrx f{}, r{}", src, addr_reg),
            Instruction::ZLdx { dst, addr_reg } => write!(f, "zldx z{}, r{}", dst, addr_reg),
            Instruction::ZStrx { src, addr_reg } => write!(f, "zstrx z{}, r{}", src, addr_reg),

            // Type conversion
            Instruction::CvtIF { dst_f, src_i } => write!(f, "cvtif f{}, r{}", dst_f, src_i),
            Instruction::CvtFI { dst_i, src_f } => write!(f, "cvtfi r{}, f{}", dst_i, src_f),
            Instruction::CvtFZ { dst_z, src_f } => write!(f, "cvtfz z{}, f{}", dst_z, src_f),
            Instruction::CvtZF { dst_f, src_z } => write!(f, "cvtzf f{}, z{}", dst_f, src_z),

            // Configuration query
            Instruction::IQCfg { dst } => write!(f, "iqcfg r{}", dst),
            Instruction::ICCfg { dst } => write!(f, "iccfg r{}", dst),
            Instruction::ITid { dst } => write!(f, "itid r{}", dst),
            Instruction::Ecall { proc_id } => {
                write!(f, "ecall {}", Lower(proc_id.name()))
            }

            // Control flow
            Instruction::Jmp { target } => write!(f, "jmp {}", target),
            Instruction::Jif { pred, target } => write!(f, "jif r{}, {}", pred, target),
            Instruction::Call { target } => write!(f, "call {}", target),
            Instruction::Ret => f.write_str("ret"),
            Instruction::Halt => f.write_str("halt"),

            // Quantum
            Instruction::QPrep { dst, dist } => write!(f, "qprep q{}, {}", dst, dist),
            Instruction::QKernel { dst, src, kernel, ctx0, ctx1, ctx2 } => {
                write!(
                    f,
                    "qkernel {}, q{}, q{}, r{}, r{}",
                    Lower(kernel.mnemonic()),
                    dst,
                    src,
                    ctx0,
                    ctx1
                )?;
                match ctx2 {
                    Some(r) => write!(f, ", r{}", r),
                    None => Ok(()),
                }
            }
            Instruction::QKernelF { dst, src, kernel, fctx0, fctx1 } => {
                write!(
                    f,
                    "qkernelf {}, q{}, q{}, f{}, f{}",
                    Lower(kernel.mnemonic()),
                    dst,
                    src,
                    fctx0,
                    fctx1
                )
            }
            Instruction::QKernelZ { dst, src, kernel, zctx0, zctx1 } => {
                write!(
                    f,
                    "qkernelz {}, q{}, q{}, z{}, z{}",
                    Lower(kernel.mnemonic()),
                    dst,
                    src,
                    zctx0,
                    zctx1
                )
            }
            Instruction::QObserve { dst_h, src_q, mode, ctx0, ctx1 } => {
                // A short form leaves out the context registers its mode does
                // not read, so only when they are 0: the word keeps them.
                if *mode == ObserveMode::Dist && *ctx0 == 0 && *ctx1 == 0 {
                    write!(f, "qobserve h{}, q{}", dst_h, src_q)
                } else if *mode == ObserveMode::Sample && *ctx0 == 0 && *ctx1 == 0 {
                    write!(f, "qobserve h{}, q{}, sample", dst_h, src_q)
                } else if *mode == ObserveMode::Prob && *ctx1 == 0 {
                    write!(f, "qobserve h{}, q{}, {}, r{}", dst_h, src_q, u8::from(*mode), ctx0)
                } else {
                    write!(
                        f,
                        "qobserve h{}, q{}, {}, r{}, r{}",
                        dst_h,
                        src_q,
                        u8::from(*mode),
                        ctx0,
                        ctx1
                    )
                }
            }
            Instruction::QLoad { dst_q, addr } => write!(f, "qload q{}, {}", dst_q, addr),
            Instruction::QStore { src_q, addr } => write!(f, "qstore q{}, {}", src_q, addr),
            Instruction::QPrepR { dst, dist_reg } => write!(f, "qprepr q{}, r{}", dst, dist_reg),
            Instruction::QHadM { dst, src, mask_reg } => {
                write!(f, "qhadm q{}, q{}, r{}", dst, src, mask_reg)
            }
            Instruction::QFlip { dst, src, mask_reg } => {
                write!(f, "qflip q{}, q{}, r{}", dst, src, mask_reg)
            }
            Instruction::QPhase { dst, src, mask_reg } => {
                write!(f, "qphase q{}, q{}, r{}", dst, src, mask_reg)
            }
            Instruction::QCnot { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
                write!(f, "qcnot q{}, q{}, r{}, r{}", dst, src, ctrl_qubit_reg, tgt_qubit_reg)
            }
            Instruction::QRot { dst, src, qubit_reg, axis, angle_freg } => {
                write!(
                    f,
                    "qrot q{}, q{}, r{}, {}, f{}",
                    dst,
                    src,
                    qubit_reg,
                    Lower(axis.name()),
                    angle_freg
                )
            }
            Instruction::QMeas { dst_r, src_q, qubit_reg } => {
                write!(f, "qmeas r{}, q{}, r{}", dst_r, src_q, qubit_reg)
            }
            Instruction::QMeasP { dst_r, src_q, mask_reg } => {
                write!(f, "qmeasp r{}, q{}, r{}", dst_r, src_q, mask_reg)
            }
            Instruction::QInfo { dst_r, src_q, sel, arg_reg } => {
                write!(f, "qinfo r{}, q{}, {}, r{}", dst_r, src_q, sel, arg_reg)
            }
            Instruction::QInfoF { dst_f, src_q } => write!(f, "qinfof f{}, q{}", dst_f, src_q),
            Instruction::QFrame { src_q, x_reg, z_reg } => {
                write!(f, "qframe q{}, r{}, r{}", src_q, x_reg, z_reg)
            }
            Instruction::QTensor { dst, src0, src1 } => {
                write!(f, "qtensor q{}, q{}, q{}", dst, src0, src1)
            }
            Instruction::QCustom { dst, src, base_addr_reg, dim_reg } => {
                write!(f, "qcustom q{}, q{}, r{}, r{}", dst, src, base_addr_reg, dim_reg)
            }
            Instruction::QCz { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
                write!(f, "qcz q{}, q{}, r{}, r{}", dst, src, ctrl_qubit_reg, tgt_qubit_reg)
            }
            Instruction::QSwap { dst, src, qubit_a_reg, qubit_b_reg } => {
                write!(f, "qswap q{}, q{}, r{}, r{}", dst, src, qubit_a_reg, qubit_b_reg)
            }
            Instruction::QEncode { dst, src_base, count, file_sel } => {
                write!(
                    f,
                    "qencode q{}, {}{}, {}, {}",
                    dst,
                    Lower(file_sel.name()),
                    src_base,
                    count,
                    u8::from(*file_sel)
                )
            }

            // Mixed-state, partial-trace, reset, and float math instructions
            Instruction::QMixed { dst, base_addr_reg, count_reg } => {
                write!(f, "qmixed q{}, r{}, r{}", dst, base_addr_reg, count_reg)
            }
            Instruction::QPrepN { dst, dist, qubit_count_reg } => {
                write!(f, "qprepn q{}, {}, r{}", dst, dist, qubit_count_reg)
            }
            Instruction::FSin { dst, src } => write!(f, "fsin f{}, f{}", dst, src),
            Instruction::FCos { dst, src } => write!(f, "fcos f{}, f{}", dst, src),
            Instruction::FAtan2 { dst, lhs, rhs } => {
                write!(f, "fatan2 f{}, f{}, f{}", dst, lhs, rhs)
            }
            Instruction::FSqrt { dst, src } => write!(f, "fsqrt f{}, f{}", dst, src),
            Instruction::QPtrace { dst, src, num_qubits_a_reg } => {
                write!(f, "qptrace q{}, q{}, r{}", dst, src, num_qubits_a_reg)
            }
            Instruction::QReset { dst, src, qubit_reg } => {
                write!(f, "qreset q{}, q{}, r{}", dst, src, qubit_reg)
            }
            Instruction::QPreps { dst, z_start, count } => {
                write!(f, "qpreps q{}, z{}, {}", dst, z_start, count)
            }
            Instruction::QPrepsm { dst, r_base, r_count } => {
                write!(f, "qprepsm q{}, r{}, r{}", dst, r_base, r_count)
            }
            Instruction::QXch { qa, qb } => write!(f, "qxch q{}, q{}", qa, qb),

            // Integer compare (flag-only)
            Instruction::ICmp { lhs, rhs } => write!(f, "icmp r{}, r{}", lhs, rhs),
            Instruction::ICmpI { src, imm } => write!(f, "icmpi r{}, {}", src, imm),

            // Hybrid
            Instruction::HFork => f.write_str("hfork"),
            Instruction::HMerge => f.write_str("hmerge"),
            Instruction::HAtmS => f.write_str("hatms"),
            Instruction::HAtmE => f.write_str("hatme"),
            Instruction::JmpF { flag, target } => {
                write!(f, "jmpf {}, {}", Lower(flag.mnemonic()), target)
            }
            Instruction::JmpFN { flag, target } => {
                write!(f, "jmpfn {}, {}", Lower(flag.mnemonic()), target)
            }
            Instruction::Jgt { target } => write!(f, "jgt {}", target),
            Instruction::Jle { target } => write!(f, "jle {}", target),
            Instruction::HReduce { src, dst, func } => {
                // The result goes to R, F or Z depending on the function.
                let file = RegFile::from(func.output_file()).prefix().to_ascii_lowercase();
                write!(f, "hreduce {}, h{}, {}{}", Lower(func.mnemonic()), src, file, dst)
            }

            // Interrupt handling
            Instruction::Reti => f.write_str("reti"),
            Instruction::SetIV { trap_id, target } => {
                write!(f, "setiv {}, {}", trap_id, target)
            }
        }
    }
}
