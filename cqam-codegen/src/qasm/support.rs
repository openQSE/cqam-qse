//! What the QASM output does not implement.
//!
//! Many CQAM instructions have no OpenQASM 3.0 equivalent: classical
//! memory, jumps, threads, hybrid reductions. The emitter writes them as
//! `// @cqam...` comments, so the program still reads in order, but the
//! QASM then does not do what the CQAM program does. [`unsupported`] says
//! which instructions those are, and why; [`emit_qasm`](super::emit_qasm)
//! returns them with the QASM.

use super::kernels::kernel_call;
use super::types::EmitConfig;
use cqam_core::instruction::{DistId, Instruction, ObserveMode};

/// An instruction the QASM output does not implement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported {
    /// The instruction's index in the program.
    pub index: usize,
    /// What is lost, starting with the mnemonic: "ildm: classical memory
    /// (CMEM) has no QASM equivalent".
    pub reason: String,
}

/// Why the QASM for `instr` does not do what `instr` does, or `None` if
/// it does. The match has no catch-all arm: a new instruction must be
/// placed.
pub(super) fn unsupported(instr: &Instruction, config: &EmitConfig) -> Option<String> {
    let mnemonic = || instr.to_string().split_whitespace().next().unwrap_or_default().to_string();
    let none = |what: &str| Some(format!("{}: {} no QASM equivalent", mnemonic(), what));
    // `dst = op(src)` moves the state from Q[src]; the QASM applies the
    // gate to q{dst} in place.
    let moved = |dst: u8, src: u8| {
        (dst != src).then(|| {
            format!(
                "{}: q{} = op(q{}) moves the state between registers; QASM applies the gate to q{} in place",
                mnemonic(),
                dst,
                src,
                dst
            )
        })
    };
    match instr {
        Instruction::Nop
        | Instruction::Label(_)
        | Instruction::Halt
        | Instruction::IAdd { .. }
        | Instruction::ISub { .. }
        | Instruction::IMul { .. }
        | Instruction::IDiv { .. }
        | Instruction::IMod { .. }
        | Instruction::IAnd { .. }
        | Instruction::IOr { .. }
        | Instruction::IXor { .. }
        | Instruction::INot { .. }
        | Instruction::IInc { .. }
        | Instruction::IDec { .. }
        | Instruction::IMov { .. }
        | Instruction::IShl { .. }
        | Instruction::IShr { .. }
        | Instruction::ILdi { .. }
        | Instruction::IEq { .. }
        | Instruction::ILt { .. }
        | Instruction::IGt { .. }
        | Instruction::FAdd { .. }
        | Instruction::FSub { .. }
        | Instruction::FMul { .. }
        | Instruction::FDiv { .. }
        | Instruction::FLdi { .. }
        | Instruction::FMov { .. }
        | Instruction::FEq { .. }
        | Instruction::FLt { .. }
        | Instruction::FGt { .. }
        | Instruction::FSin { .. }
        | Instruction::FCos { .. }
        | Instruction::FAtan2 { .. }
        | Instruction::FSqrt { .. }
        | Instruction::ZAdd { .. }
        | Instruction::ZSub { .. }
        | Instruction::ZMul { .. }
        | Instruction::ZDiv { .. }
        | Instruction::ZMov { .. }
        | Instruction::ZLdi { .. }
        | Instruction::CvtIF { .. }
        | Instruction::CvtFI { .. }
        | Instruction::CvtFZ { .. }
        | Instruction::CvtZF { .. } => None,

        Instruction::ILdm { .. }
        | Instruction::IStr { .. }
        | Instruction::FLdm { .. }
        | Instruction::FStr { .. }
        | Instruction::ZLdm { .. }
        | Instruction::ZStr { .. }
        | Instruction::ILdx { .. }
        | Instruction::IStrx { .. }
        | Instruction::FLdx { .. }
        | Instruction::FStrx { .. }
        | Instruction::ZLdx { .. }
        | Instruction::ZStrx { .. } => none("classical memory (CMEM) has"),
        Instruction::IQCfg { .. } | Instruction::ICCfg { .. } | Instruction::ITid { .. } => {
            none("the machine configuration has")
        }
        Instruction::Ecall { .. } => none("a host call has"),
        Instruction::ICmp { .. } | Instruction::ICmpI { .. } => none("the PSW flags have"),
        Instruction::Jmp { .. }
        | Instruction::Jif { .. }
        | Instruction::Call { .. }
        | Instruction::Ret
        | Instruction::Jgt { .. }
        | Instruction::Jle { .. }
        | Instruction::JmpF { .. }
        | Instruction::JmpFN { .. } => none("a jump has"),
        Instruction::HFork | Instruction::HMerge | Instruction::HAtmS | Instruction::HAtmE => {
            none("threads have")
        }
        Instruction::HReduce { .. } => none("a hybrid reduction has"),
        Instruction::Reti | Instruction::SetIV { .. } => none("an interrupt has"),

        Instruction::QPrep { dist: DistId::Zero, .. } => None,
        Instruction::QPrep { dist, .. } => Some(format!(
            "{}: the {} distribution is emitted as reset to |0>",
            mnemonic(),
            dist.name()
        )),
        Instruction::QKernel { dst, src, .. }
        | Instruction::QKernelF { dst, src, .. }
        | Instruction::QKernelZ { dst, src, .. } => moved(*dst, *src).or_else(|| {
            let call = kernel_call(instr, config.register_qubits())?;
            call.err().map(|reason| format!("{}: {}", mnemonic(), reason))
        }),
        Instruction::QObserve { mode: ObserveMode::Dist, .. } => None,
        Instruction::QObserve { mode, .. } => none(&format!("{} observation has", mode.name())),
        Instruction::QLoad { .. } | Instruction::QStore { .. } => none("quantum memory (QMEM) has"),
        Instruction::QHadM { .. } | Instruction::QFlip { .. } | Instruction::QPhase { .. } => {
            Some(format!("{}: masked gates are emitted as a comment", mnemonic()))
        }
        Instruction::QCnot { dst, src, .. }
        | Instruction::QCz { dst, src, .. }
        | Instruction::QSwap { dst, src, .. }
        | Instruction::QRot { dst, src, .. }
        | Instruction::QReset { dst, src, .. } => moved(*dst, *src),
        Instruction::QMeas { .. } => None,
        Instruction::QTensor { .. }
        | Instruction::QCustom { .. }
        | Instruction::QPrepR { .. }
        | Instruction::QEncode { .. }
        | Instruction::QMixed { .. }
        | Instruction::QPrepN { .. }
        | Instruction::QPtrace { .. }
        | Instruction::QPreps { .. }
        | Instruction::QPrepsm { .. }
        | Instruction::QXch { .. } => none("it has"),
    }
}
