//! What the QASM output does not implement.
//!
//! Many CQAM instructions have no OpenQASM 3.0 equivalent: classical
//! memory, jumps (but forward ones the emitter writes as `if`s), threads,
//! hybrid reductions. The emitter writes them as
//! `// @cqam...` comments, so the program still reads in order, but the
//! QASM then does not do what the CQAM program does. [`unsupported`] says
//! which instructions those are, and why; [`emit_qasm`](super::emit_qasm)
//! returns them with the QASM.

use super::circuits::{kernel_call, prep_circuit};
use super::layout::Step;
use cqam_core::instruction::{Instruction, ObserveMode};

/// An instruction the QASM output does not implement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported {
    /// The instruction's index in the program.
    pub index: usize,
    /// What is lost, starting with the mnemonic: "ildm: classical memory
    /// (CMEM) has no QASM equivalent".
    pub reason: String,
}

/// Why the QASM for `instr`, whose quantum registers are those of `step`,
/// does not do what `instr` does, or `None` if it does. The match has no
/// catch-all arm: a new instruction must be placed.
pub(super) fn unsupported(instr: &Instruction, step: &Step) -> Option<String> {
    let qubits = |r: u8| step.regs[usize::from(r)].qubits;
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
        Instruction::QInfo { .. } | Instruction::QInfoF { .. } => {
            none("a query of the VM's bookkeeping or decoherence monitor has")
        }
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

        Instruction::QPrep { dist, dst } => prep_circuit(*dist, qubits(*dst))
            .err()
            .map(|reason| format!("{}: {}", mnemonic(), reason)),
        Instruction::QKernel { dst, src, .. }
        | Instruction::QKernelF { dst, src, .. }
        | Instruction::QKernelZ { dst, src, .. } => moved(*dst, *src).or_else(|| {
            let call = kernel_call(instr, qubits(*dst))?;
            call.err().map(|reason| format!("{}: {}", mnemonic(), reason))
        }),
        Instruction::QObserve { mode: ObserveMode::Dist, .. } => None,
        Instruction::QObserve { mode, .. } => none(&format!("{} observation has", mode.name())),
        Instruction::QLoad { .. } | Instruction::QStore { .. } => none("quantum memory (QMEM) has"),
        // The frame's corrections, applied at once: the same results.
        Instruction::QFrame { .. } => None,
        Instruction::QHadM { dst, src, .. }
        | Instruction::QFlip { dst, src, .. }
        | Instruction::QPhase { dst, src, .. }
        | Instruction::QCnot { dst, src, .. }
        | Instruction::QCz { dst, src, .. }
        | Instruction::QSwap { dst, src, .. }
        | Instruction::QRot { dst, src, .. }
        | Instruction::QReset { dst, src, .. } => moved(*dst, *src),
        Instruction::QMeas { .. } | Instruction::QMeasP { .. } => None,
        // `++` refuses a register with itself, as the VM does.
        Instruction::QTensor { src0, src1, .. } => (src0 == src1).then(|| {
            format!(
                "{}: a register with itself would copy its state; the VM refuses it",
                mnemonic()
            )
        }),
        Instruction::QCustom { .. }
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
