//! Instruction-level QASM emission and program-level pipeline orchestrator.
//!
//! Contains the `QasmFormat` trait implementation for `Instruction` (the giant
//! `to_qasm()` match) and the `emit_qasm_program()` entry point that
//! orchestrates the scan-declare-emit pipeline.

use super::circuits::{fourier_range_lines, is_fourier, kernel_call, prep_circuit, render};
use super::declare::{emit_declarations, emit_gate_definitions, emit_kernel_definitions};
use super::helpers::{emit_comparison, hreduce_dst_file};
use super::indexed::Indexed;
use super::layout::{Layout, QReg, Step, sized};
use super::scan::scan_registers;
use super::structured::{self, Branch};
use super::support::{Unsupported, unsupported};
use super::types::{EmitConfig, EmitMode, QasmFormat};
use cqam_core::instruction::{Instruction, ObserveMode};
use cqam_core::parser::ParsedProgram;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// QasmFormat implementation for Instruction
// ---------------------------------------------------------------------------

impl QasmFormat for Instruction {
    /// The instruction alone, as a whole program: its registers are `q0`
    /// to `q7`, of the configured size.
    fn to_qasm(&self, config: &EmitConfig) -> Vec<String> {
        let layout = Layout::of(std::slice::from_ref(self), config.register_qubits());
        instruction_lines(self, config, &layout.steps[0])
    }
}

/// The QASM lines of `instr`, whose quantum registers are those of `step`.
fn instruction_lines(instr: &Instruction, config: &EmitConfig, step: &Step) -> Vec<String> {
    let reg = |r: u8| &step.regs[usize::from(r)];
    match instr {
        // -- Integer arithmetic ------------------------------------------
        Instruction::IAdd { dst, lhs, rhs } => {
            vec![format!("R{} = R{} + R{};", dst, lhs, rhs)]
        }
        Instruction::ISub { dst, lhs, rhs } => {
            vec![format!("R{} = R{} - R{};", dst, lhs, rhs)]
        }
        Instruction::IMul { dst, lhs, rhs } => {
            vec![format!("R{} = R{} * R{};", dst, lhs, rhs)]
        }
        Instruction::IDiv { dst, lhs, rhs } => {
            vec![format!("R{} = R{} / R{};", dst, lhs, rhs)]
        }
        Instruction::IMod { dst, lhs, rhs } => {
            vec![format!("R{} = R{} % R{};", dst, lhs, rhs)]
        }

        // -- Integer bitwise ---------------------------------------------
        Instruction::IAnd { dst, lhs, rhs } => {
            vec![format!("R{} = R{} & R{};", dst, lhs, rhs)]
        }
        Instruction::IOr { dst, lhs, rhs } => {
            vec![format!("R{} = R{} | R{};", dst, lhs, rhs)]
        }
        Instruction::IXor { dst, lhs, rhs } => {
            vec![format!("R{} = R{} ^ R{};", dst, lhs, rhs)]
        }
        Instruction::INot { dst, src } => {
            vec![format!("R{} = R{} ^ -1;", dst, src)]
        }
        Instruction::IInc { dst, src } => {
            vec![format!("R{} = R{} + 1;", dst, src)]
        }
        Instruction::IDec { dst, src } => {
            vec![format!("R{} = R{} - 1;", dst, src)]
        }
        Instruction::IMov { dst, src } => {
            vec![format!("R{} = R{};", dst, src)]
        }
        Instruction::FMov { dst, src } => {
            vec![format!("F{} = F{};", dst, src)]
        }
        Instruction::ZMov { dst, src } => {
            vec![format!("Z{}_re = Z{}_re;", dst, src), format!("Z{}_im = Z{}_im;", dst, src)]
        }
        Instruction::IShl { dst, src, amt } => {
            vec![format!("R{} = R{} << {};", dst, src, amt)]
        }
        Instruction::IShr { dst, src, amt } => {
            vec![format!("R{} = R{} >> {};", dst, src, amt)]
        }

        // -- Integer memory ----------------------------------------------
        Instruction::ILdi { dst, imm } => {
            vec![format!("R{} = {};", dst, imm)]
        }
        Instruction::ILdm { dst, addr } => {
            vec![format!("// @cqam.ldm R{}, CMEM[{}]", dst, addr)]
        }
        Instruction::IStr { src, addr } => {
            vec![format!("// @cqam.str CMEM[{}], R{}", addr, src)]
        }

        // -- Integer comparison ------------------------------------------
        Instruction::IEq { dst, lhs, rhs } => emit_comparison(*dst, "R", *lhs, "==", "R", *rhs),
        Instruction::ILt { dst, lhs, rhs } => emit_comparison(*dst, "R", *lhs, "<", "R", *rhs),
        Instruction::IGt { dst, lhs, rhs } => emit_comparison(*dst, "R", *lhs, ">", "R", *rhs),

        // -- Float arithmetic --------------------------------------------
        Instruction::FAdd { dst, lhs, rhs } => {
            vec![format!("F{} = F{} + F{};", dst, lhs, rhs)]
        }
        Instruction::FSub { dst, lhs, rhs } => {
            vec![format!("F{} = F{} - F{};", dst, lhs, rhs)]
        }
        Instruction::FMul { dst, lhs, rhs } => {
            vec![format!("F{} = F{} * F{};", dst, lhs, rhs)]
        }
        Instruction::FDiv { dst, lhs, rhs } => {
            vec![format!("F{} = F{} / F{};", dst, lhs, rhs)]
        }
        Instruction::FLdi { dst, imm } => {
            vec![format!("F{} = {}.0;", dst, imm)]
        }
        Instruction::FLdm { dst, addr } => {
            vec![format!("// @cqam.ldm F{}, CMEM[{}]", dst, addr)]
        }
        Instruction::FStr { src, addr } => {
            vec![format!("// @cqam.str CMEM[{}], F{}", addr, src)]
        }

        // -- Float comparison (result to int register) -------------------
        Instruction::FEq { dst, lhs, rhs } => emit_comparison(*dst, "F", *lhs, "==", "F", *rhs),
        Instruction::FLt { dst, lhs, rhs } => emit_comparison(*dst, "F", *lhs, "<", "F", *rhs),
        Instruction::FGt { dst, lhs, rhs } => emit_comparison(*dst, "F", *lhs, ">", "F", *rhs),

        // -- Complex arithmetic (lowered to paired floats) ---------------
        Instruction::ZAdd { dst, lhs, rhs } => {
            vec![
                format!("Z{}_re = Z{}_re + Z{}_re;", dst, lhs, rhs),
                format!("Z{}_im = Z{}_im + Z{}_im;", dst, lhs, rhs),
            ]
        }
        Instruction::ZSub { dst, lhs, rhs } => {
            vec![
                format!("Z{}_re = Z{}_re - Z{}_re;", dst, lhs, rhs),
                format!("Z{}_im = Z{}_im - Z{}_im;", dst, lhs, rhs),
            ]
        }
        Instruction::ZMul { dst, lhs, rhs } => {
            vec![
                format!("// ZMUL: Z{} = Z{} * Z{}", dst, lhs, rhs),
                format!("_tmp_re = Z{}_re * Z{}_re - Z{}_im * Z{}_im;", lhs, rhs, lhs, rhs),
                format!("_tmp_im = Z{}_re * Z{}_im + Z{}_im * Z{}_re;", lhs, rhs, lhs, rhs),
                format!("Z{}_re = _tmp_re;", dst),
                format!("Z{}_im = _tmp_im;", dst),
            ]
        }
        Instruction::ZDiv { dst, lhs, rhs } => {
            vec![
                format!("// ZDIV: Z{} = Z{} / Z{}", dst, lhs, rhs),
                format!("_denom = Z{}_re * Z{}_re + Z{}_im * Z{}_im;", rhs, rhs, rhs, rhs),
                format!(
                    "_tmp_re = (Z{}_re * Z{}_re + Z{}_im * Z{}_im) / _denom;",
                    lhs, rhs, lhs, rhs
                ),
                format!(
                    "_tmp_im = (Z{}_im * Z{}_re - Z{}_re * Z{}_im) / _denom;",
                    lhs, rhs, lhs, rhs
                ),
                format!("Z{}_re = _tmp_re;", dst),
                format!("Z{}_im = _tmp_im;", dst),
            ]
        }

        // -- Complex memory ----------------------------------------------
        Instruction::ZLdi { dst, imm_re, imm_im } => {
            vec![format!("Z{}_re = {}.0;", dst, imm_re), format!("Z{}_im = {}.0;", dst, imm_im)]
        }
        Instruction::ZLdm { dst, addr } => {
            vec![
                format!("// @cqam.ldm Z{}_re, CMEM[{}]", dst, addr),
                format!("// @cqam.ldm Z{}_im, CMEM[{}]", dst, addr + 1),
            ]
        }
        Instruction::ZStr { src, addr } => {
            vec![
                format!("// @cqam.str CMEM[{}], Z{}_re", addr, src),
                format!("// @cqam.str CMEM[{}], Z{}_im", addr + 1, src),
            ]
        }

        // -- Register-indirect memory ------------------------------------
        Instruction::ILdx { dst, addr_reg } => {
            vec![format!("// @cqam.ldx R{}, CMEM[R{}]", dst, addr_reg)]
        }
        Instruction::IStrx { src, addr_reg } => {
            vec![format!("// @cqam.strx CMEM[R{}], R{}", addr_reg, src)]
        }
        Instruction::FLdx { dst, addr_reg } => {
            vec![format!("// @cqam.ldx F{}, CMEM[R{}]", dst, addr_reg)]
        }
        Instruction::FStrx { src, addr_reg } => {
            vec![format!("// @cqam.strx CMEM[R{}], F{}", addr_reg, src)]
        }
        Instruction::ZLdx { dst, addr_reg } => {
            vec![
                format!("// @cqam.ldx Z{}_re, CMEM[R{}]", dst, addr_reg),
                format!("// @cqam.ldx Z{}_im, CMEM[R{} + 1]", dst, addr_reg),
            ]
        }
        Instruction::ZStrx { src, addr_reg } => {
            vec![
                format!("// @cqam.strx CMEM[R{}], Z{}_re", addr_reg, src),
                format!("// @cqam.strx CMEM[R{} + 1], Z{}_im", addr_reg, src),
            ]
        }

        // -- Type conversion ---------------------------------------------
        Instruction::CvtIF { dst_f, src_i } => {
            vec![format!("F{} = float[64](R{});", dst_f, src_i)]
        }
        Instruction::CvtFI { dst_i, src_f } => {
            vec![format!("R{} = int[64](F{});", dst_i, src_f)]
        }
        Instruction::CvtFZ { dst_z, src_f } => {
            vec![format!("Z{}_re = F{};", dst_z, src_f), format!("Z{}_im = 0.0;", dst_z)]
        }
        Instruction::CvtZF { dst_f, src_z } => {
            vec![format!("F{} = Z{}_re;", dst_f, src_z)]
        }

        // -- Configuration query -----------------------------------------
        Instruction::IQCfg { dst } => {
            vec![format!("// R{} = IQCFG (qubit count from pragma)", dst)]
        }

        Instruction::Ecall { proc_id } => {
            vec![format!("// ECALL {} (host I/O)", proc_id.name())]
        }

        // -- Integer compare (flag-only) ---------------------------------
        Instruction::ICmp { lhs, rhs } => {
            vec![format!("// @cqam.cmp R{}, R{}", lhs, rhs)]
        }
        Instruction::ICmpI { src, imm } => {
            vec![format!("// @cqam.cmpi R{}, {}", src, imm)]
        }

        // -- Control flow ------------------------------------------------
        Instruction::Jmp { target } => {
            vec![format!("// @cqam.jmp {}", target)]
        }
        Instruction::Jif { pred, target } => {
            vec![format!("// @cqam.jif R{}, {}", pred, target)]
        }
        Instruction::Call { target } => {
            vec![format!("// CALL {} [no QASM equivalent]", target)]
        }
        Instruction::Ret => {
            vec!["// RET [no QASM equivalent]".to_string()]
        }
        Instruction::Halt => {
            vec!["// HALT".to_string()]
        }
        Instruction::JmpFN { flag, target } => {
            vec![format!("// @cqam.jmpfn {}, {}", flag.mnemonic(), target)]
        }
        Instruction::Jgt { target } => {
            vec![format!("// @cqam.jgt {}", target)]
        }
        Instruction::Jle { target } => {
            vec![format!("// @cqam.jle {}", target)]
        }

        // -- Quantum operations ------------------------------------------
        Instruction::QPrep { dst, dist } => {
            let mut lines =
                vec![format!("// QPrep: initialize q{} with distribution '{}'", dst, dist.name())];
            let reg = reg(*dst);
            match prep_circuit(*dist, reg.qubits) {
                Ok(gates) => lines.extend(gates.iter().map(|gate| render(gate, &reg.name, ""))),
                Err(reason) => lines.push(format!("// no QASM circuit: {}", reason)),
            }
            lines
        }
        Instruction::QKernel { dst, src, kernel, ctx0, ctx1, ctx2 } => {
            let range = ctx2.map(|r| format!(", R{}", r)).unwrap_or_default();
            let header = format!(
                "// QKernel: q{} = {}(q{}, ctx=[R{}, R{}{}])",
                dst,
                kernel.name(),
                src,
                ctx0,
                ctx1,
                range
            );
            kernel_lines(header, instr, reg(*dst), config)
        }
        Instruction::QKernelF { dst, src, kernel, fctx0, fctx1 } => {
            let header = format!(
                "// QKernelF: q{} = {}(q{}, ctx=[F{}, F{}])",
                dst,
                kernel.name(),
                src,
                fctx0,
                fctx1
            );
            kernel_lines(header, instr, reg(*dst), config)
        }
        Instruction::QKernelZ { dst, src, kernel, zctx0, zctx1 } => {
            let header = format!(
                "// QKernelZ: q{} = {}(q{}, ctx=[Z{}, Z{}])",
                dst,
                kernel.name(),
                src,
                zctx0,
                zctx1
            );
            kernel_lines(header, instr, reg(*dst), config)
        }
        Instruction::QObserve { dst_h, src_q, mode, ctx0, ctx1: _ } => match *mode {
            ObserveMode::Dist => {
                let src = reg(*src_q);
                let h = sized(&format!("H{}", dst_h), src.qubits, config.register_qubits());
                vec![format!("{} = measure {};", h, src.name)]
            }
            ObserveMode::Prob => {
                vec![format!("// @cqam.observe_prob H{} = prob(q{}, R{});", dst_h, src_q, ctx0)]
            }
            ObserveMode::Sample => {
                vec![format!("// @cqam.observe H{} = observe(q{}, mode={});", dst_h, src_q, mode)]
            }
        },
        Instruction::QLoad { dst_q, addr } => {
            vec![format!("// QLOAD q{} from QMEM[{}] [no QASM equivalent]", dst_q, addr)]
        }
        Instruction::QStore { src_q, addr } => {
            vec![format!("// QSTORE q{} to QMEM[{}] [no QASM equivalent]", src_q, addr)]
        }
        // Gates on qubits that registers name: subroutine calls.
        Instruction::QHadM { .. }
        | Instruction::QFlip { .. }
        | Instruction::QPhase { .. }
        | Instruction::QCnot { .. }
        | Instruction::QRot { .. }
        | Instruction::QMeas { .. }
        | Instruction::QMeasP { .. }
        | Instruction::QCz { .. }
        | Instruction::QSwap { .. }
        | Instruction::QReset { .. }
        | Instruction::QFrame { .. } => {
            let kind = Indexed::of(instr).expect("a gate on indexed qubits");
            vec![kind.call(instr, reg(Indexed::register(instr)), config.register_qubits())]
        }
        // The product's qubits are its sources', the first source's
        // first: an alias of their concatenation.
        Instruction::QTensor { dst, src0, src1 } => match &step.alias {
            Some(alias) => vec![
                format!("// QTensor: q{} = q{} tensor q{}", dst, src0, src1),
                format!("let {} = {} ++ {};", alias.name, reg(*src0).name, reg(*src1).name),
            ],
            None => vec![format!(
                "// @cqam.qtensor Q{} = Q{} tensor Q{}: a register with itself [no QASM equivalent]",
                dst, src0, src1
            )],
        },
        Instruction::QCustom { dst, src, base_addr_reg, dim_reg } => {
            vec![format!(
                "// @cqam.qcustom Q{} = custom_unitary(Q{}, CMEM[R{}], dim=R{})",
                dst, src, base_addr_reg, dim_reg
            )]
        }
        Instruction::QPrepR { dst, dist_reg } => {
            vec![format!("// @cqam.qprepr Q{} = prep(R[{}]);", dst, dist_reg)]
        }
        Instruction::QEncode { dst, src_base, count, file_sel } => {
            let file = file_sel.name();
            vec![format!(
                "// @cqam.qencode Q{} = encode({}, base={}, count={});",
                dst, file, src_base, count
            )]
        }

        // -- QASM emission for mixed-state and partial-trace instructions --
        Instruction::QMixed { dst, base_addr_reg, count_reg } => {
            vec![format!(
                "// @cqam.qmixed Q{} = mixed_state(CMEM[R{}], count=R{}) [no QASM equivalent]",
                dst, base_addr_reg, count_reg
            )]
        }
        Instruction::QPrepN { dst, dist, qubit_count_reg } => {
            vec![format!(
                "// @cqam.qprepn Q{} = prep(dist={}, qubits=R{})",
                dst,
                dist.name(),
                qubit_count_reg
            )]
        }
        Instruction::FSin { dst, src } => {
            vec![format!("F{} = sin(F{});", dst, src)]
        }
        Instruction::FCos { dst, src } => {
            vec![format!("F{} = cos(F{});", dst, src)]
        }
        // QASM's arctan takes one argument: atan2(y, x), y = F[lhs] and
        // x = F[rhs], by quadrant. Each branch reads its operands before
        // writing F[dst], which may be one of them.
        Instruction::FAtan2 { dst, lhs: y, rhs: x } => vec![
            format!("if (F{x} > 0.0) {{ F{dst} = arctan(F{y} / F{x}); }}"),
            format!("else if (F{x} < 0.0 && F{y} >= 0.0) {{ F{dst} = arctan(F{y} / F{x}) + pi; }}"),
            format!("else if (F{x} < 0.0) {{ F{dst} = arctan(F{y} / F{x}) - pi; }}"),
            format!("else if (F{y} > 0.0) {{ F{dst} = pi / 2.0; }}"),
            format!("else if (F{y} < 0.0) {{ F{dst} = -pi / 2.0; }}"),
            format!("else {{ F{dst} = 0.0; }}"),
        ],
        Instruction::FSqrt { dst, src } => {
            vec![format!("F{} = sqrt(F{});", dst, src)]
        }
        Instruction::QPtrace { dst, src, num_qubits_a_reg } => {
            vec![format!(
                "// @cqam.qptrace Q{} = Tr_B(Q{}, qubits_a=R{}) [no QASM equivalent]",
                dst, src, num_qubits_a_reg
            )]
        }

        // -- Hybrid operations (CQAM-specific annotations) ---------------
        Instruction::HFork => {
            vec!["// @cqam.hfork: begin parallel execution region".to_string()]
        }
        Instruction::HMerge => {
            vec!["// @cqam.hmerge: end parallel execution region, merge results".to_string()]
        }
        Instruction::JmpF { flag, target } => {
            vec![format!("// @cqam.jmpf: if PSW.{} goto {}", flag.mnemonic(), target)]
        }
        Instruction::HReduce { src, dst, func } => {
            let dst_file = hreduce_dst_file(*func);
            let fname = func.name();
            vec![format!("// @cqam.hreduce: {}{} = {}(H{})", dst_file, dst, fname, src)]
        }

        // -- Pseudo-instructions -----------------------------------------
        Instruction::Nop => {
            vec![]
        }
        Instruction::Label(name) => {
            vec![format!("// @cqam.label {}", name)]
        }

        // -- Interrupt handling (no QASM equivalent) ---------------------
        Instruction::Reti => {
            vec!["// @cqam.reti".to_string()]
        }
        Instruction::SetIV { trap_id, target } => {
            vec![format!("// @cqam.setiv trap={}, target={}", trap_id, target)]
        }

        // -- Thread configuration (no QASM equivalent) --------------------
        Instruction::ICCfg { dst } => {
            vec![format!("// @cqam.iccfg R{}", dst)]
        }
        Instruction::ITid { dst } => {
            vec![format!("// @cqam.itid R{}", dst)]
        }
        Instruction::HAtmS => {
            vec!["// @cqam.hatms".to_string()]
        }
        Instruction::HAtmE => {
            vec!["// @cqam.hatme".to_string()]
        }

        // -- Product state preparation -----------------------------------
        Instruction::QPreps { dst, z_start, count } => {
            vec![format!("// @cqam.qpreps Q{} from Z{} count {}", dst, z_start, count)]
        }
        Instruction::QPrepsm { dst, r_base, r_count } => {
            vec![format!("// @cqam.qprepsm Q{} base R{} count R{}", dst, r_base, r_count)]
        }
        Instruction::QXch { qa, qb } => {
            vec![format!("// @cqam.qxch Q{} <-> Q{} [handle swap, no gates]", qa, qb)]
        }
        Instruction::QInfo { dst_r, src_q, sel, arg_reg } => {
            vec![format!("// @cqam.qinfo R{} = {}(Q{}, R{})", dst_r, sel, src_q, arg_reg)]
        }
        Instruction::QInfoF { dst_f, src_q } => {
            vec![format!("// @cqam.qinfof F{} = monitor(Q{})", dst_f, src_q)]
        }
    }
}

/// The QASM of a kernel instruction: `header`, then the kernel's circuit on
/// `dst`, its destination register, when expanding, or else a call of the
/// subroutine that [`emit_kernel_definitions`] defines (for a register of
/// another size than the program's, the one named with its size). A kernel
/// without a circuit gets a comment saying why. A Fourier transform on a
/// range known at run time expands to gates under conditions on that range;
/// its subroutine takes the range, `0, 0` for the whole register.
fn kernel_lines(
    header: String,
    instr: &Instruction,
    dst: &QReg,
    config: &EmitConfig,
) -> Vec<String> {
    let mut lines = vec![header];
    let reg = &dst.name;
    let qubits = dst.qubits;
    match kernel_call(instr, qubits).expect("a kernel instruction") {
        Ok(call) if config.expand_kernels => match &call.range {
            Some((first, count)) => {
                lines.extend(fourier_range_lines(call.kernel, reg, (first, count), qubits))
            }
            None => {
                let angle = call.angle.as_deref().unwrap_or_default();
                lines.extend(call.gates.iter().map(|gate| render(gate, reg, angle)));
            }
        },
        Ok(call) => {
            let name = sized(call.kernel.name(), qubits, config.register_qubits());
            lines.push(match (call.angle, call.range) {
                (Some(angle), _) => format!("{}({}, {});", name, reg, angle),
                (None, Some((first, count))) => format!("{}({}, {}, {});", name, reg, first, count),
                (None, None) if is_fourier(call.kernel) => format!("{}({}, 0, 0);", name, reg),
                (None, None) => format!("{}({});", name, reg),
            });
        }
        Err(reason) => lines.push(format!("// no QASM circuit: {}", reason)),
    }
    lines
}

// ---------------------------------------------------------------------------
// Program emission (pipeline orchestrator)
// ---------------------------------------------------------------------------

/// Emit a full OpenQASM 3.0 program from a CQAM instruction sequence.
///
/// Orchestrates the three-phase pipeline:
///   1. Scan: collect used registers, kernels, labels
///   2. Declare: emit type declarations (standalone mode only)
///   3. Emit: translate each instruction to QASM body lines
///
/// In Standalone mode, the output includes:
///   - OPENQASM 3.0 header and include
///   - Register declarations
///   - Kernel subroutine definitions (when not expanding kernels)
///   - Program body
///   - Footer comment
///
/// In Fragment mode, the output contains only the program body lines.
///
/// The QASM of [`emit_qasm`] for a program without pragmas, whose quantum
/// registers have the VM's default size (2 qubits), without the list of
/// what it does not implement.
pub fn emit_qasm_program(program: &[Instruction], config: &EmitConfig) -> String {
    emit(program, config).qasm
}

/// QASM for a program, and what it does not implement.
#[derive(Debug, Clone)]
pub struct Emitted {
    /// The OpenQASM 3.0 text, as [`emit_qasm_program`] describes it.
    pub qasm: String,
    /// The instructions written as comments, or otherwise not carried
    /// out by the QASM, in program order. Empty when the QASM does what
    /// the program does.
    pub unsupported: Vec<Unsupported>,
}

/// Emit a program as OpenQASM 3.0, listing each instruction the QASM does
/// not implement (see [`Emitted::unsupported`]).
///
/// Each quantum register is a `qubit[n]` and each hybrid register a
/// `bit[n]`, where n is [`EmitConfig::qubits`], or else the `#! qubits`
/// pragma, or else the VM's default of 2 qubits.
pub fn emit_qasm(program: &ParsedProgram, config: &EmitConfig) -> Emitted {
    let config = EmitConfig { qubits: config.qubits.or(program.metadata.qubits), ..config.clone() };
    emit(&program.instructions, &config)
}

/// The QASM of `program`, and what it does not implement.
fn emit(program: &[Instruction], config: &EmitConfig) -> Emitted {
    let layout = Layout::of(program, config.register_qubits());
    let branches = structured::branches(program, &layout);
    // The jumps of a branch written as an `if` are implemented.
    let in_if = |index: usize| branches.values().any(|b| b.span.contains(&index));
    let unsupported = program
        .iter()
        .zip(&layout.steps)
        .enumerate()
        .filter(|&(index, (instr, _))| {
            !(matches!(instr, Instruction::Jif { .. } | Instruction::Jmp { .. }) && in_if(index))
        })
        .filter_map(|(index, (instr, step))| {
            unsupported(instr, step).map(|reason| Unsupported { index, reason })
        })
        .collect();
    Emitted { qasm: emit_lines(program, &layout, &branches, config), unsupported }
}

/// The QASM text of [`emit`], the registers as `layout` gives them.
fn emit_lines(
    program: &[Instruction],
    layout: &Layout,
    branches: &HashMap<usize, Branch>,
    config: &EmitConfig,
) -> String {
    let qubits = config.register_qubits();
    // 1. Scan, and the registers that follow from the sizes
    let mut used = scan_registers(program);
    for (instr, step) in program.iter().zip(&layout.steps) {
        if let Some(fresh) = &step.declare {
            used.fresh_quantum.push((fresh.name.clone(), fresh.qubits));
        }
        if let Instruction::QObserve { dst_h, src_q, mode: ObserveMode::Dist, .. } = *instr {
            let size = step.regs[usize::from(src_q)].qubits;
            if size != qubits {
                used.sized_hybrid.insert((dst_h, size));
            }
        }
    }

    // 2. Build output
    let mut lines: Vec<String> = Vec::new();

    // 2a. Header (standalone only)
    if config.mode == EmitMode::Standalone {
        lines.push("OPENQASM 3.0;".to_string());
        lines.push("include \"stdgates.inc\";".to_string());
        lines.push(String::new());

        // Declarations
        let decls = emit_declarations(&used, qubits);
        if !decls.is_empty() {
            lines.push("// === CQAM Register Declarations ===".to_string());
            lines.push(decls);
            lines.push(String::new());
        }

        // Subroutines for gates on qubits that registers name
        let gates = emit_gate_definitions(program, config);
        if !gates.is_empty() {
            lines.push("// === Gate Subroutines ===".to_string());
            lines.push(gates);
            lines.push(String::new());
        }

        // Kernel subroutines (only when not expanding kernels inline)
        let definitions = emit_kernel_definitions(program, config);
        if !definitions.is_empty() {
            lines.push("// === Kernel Definitions ===".to_string());
            lines.push(definitions);
            lines.push(String::new());
        }

        lines.push("// === Program Body ===".to_string());
    }

    // 2b. Body. A fragment declares the fresh qubits where it needs them
    // (in the global scope, which takes qubit declarations): it has no
    // declarations of its own. A forward branch over straight code is an
    // `if` (structured); other jumps are comments.
    let mut index = 0;
    while index < program.len() {
        if let Some(branch) = branches.get(&index) {
            let lines_of = |i: usize| instruction_lines(&program[i], config, &layout.steps[i]);
            lines.extend(structured::if_lines(branch, lines_of));
            index = branch.span.end;
            continue;
        }
        let step = &layout.steps[index];
        if let (EmitMode::Fragment, Some(fresh)) = (config.mode, &step.declare) {
            lines.push(format!("qubit[{}] {};", fresh.qubits, fresh.name));
        }
        lines.extend(instruction_lines(&program[index], config, step));
        index += 1;
    }

    // 2c. Footer (standalone only)
    if config.mode == EmitMode::Standalone {
        lines.push(String::new());
        lines.push("// === End CQAM Generated QASM ===".to_string());
    }

    lines.join("\n")
}
