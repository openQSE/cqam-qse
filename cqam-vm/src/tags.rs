//! Measurement tags at run time: the tag of what an instruction reads, and
//! the uses a program makes of mid-circuit measurement outcomes.
//!
//! A `qmeas` outcome is tagged with the cycle it was measured at (see
//! [`cqam_core::tag`]). Before each instruction, [`step`](crate::step::step)
//! joins the tags of everything the instruction reads ([`input_tag`]) and
//! makes it the tag of everything the instruction writes; between
//! instructions the write tag is [`MeasTag::NONE`], so the host's own
//! writes are untagged. An instruction that reads a tagged value and acts
//! on it outside the classical registers is a *use* of an outcome
//! ([`UseKind`]): a branch, a quantum operation (feedback into the state),
//! an output, or a memory access at a tagged address. Uses are counted in
//! [`OutcomeUses`]; they are what a QPU must support in real time to run
//! the program as written.

use cqam_core::error::{CqamError, NoPostselection};
use cqam_core::instruction::{InstrClass, Instruction, ProcId, ReduceFn};
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::register::{HybridValue, RegFile};
use cqam_core::tag::MeasTag;

use crate::context::ExecutionContext;
use crate::ecall;

/// What an instruction does with a mid-circuit measurement outcome it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UseKind {
    /// A branch decided by an outcome: `jif`, `jgt`, `jle`, `jmpf`,
    /// `jmpfn`.
    Branch,
    /// A quantum operation with an operand from an outcome (a mask, a
    /// qubit, an angle, a count, a table): feedback into the state.
    Quantum,
    /// An outcome leaves the thread: an `ecall`, or a store to shared
    /// memory.
    Output,
    /// A load or store at an address computed from an outcome.
    Address,
}

/// How a thread has used mid-circuit measurement outcomes: the number of
/// instructions of each [`UseKind`] that read a tagged value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OutcomeUses {
    /// Branches decided by an outcome.
    pub branches: u64,
    /// Quantum operations with an operand from an outcome.
    pub quantum: u64,
    /// Outputs of an outcome.
    pub outputs: u64,
    /// Memory accesses at an address from an outcome.
    pub addresses: u64,
}

impl OutcomeUses {
    /// Count one use of `kind`.
    pub fn count(&mut self, kind: UseKind) {
        match kind {
            UseKind::Branch => self.branches += 1,
            UseKind::Quantum => self.quantum += 1,
            UseKind::Output => self.outputs += 1,
            UseKind::Address => self.addresses += 1,
        }
    }

    /// All the uses.
    pub fn total(&self) -> u64 {
        self.branches + self.quantum + self.outputs + self.addresses
    }

    /// Add another thread's uses.
    pub fn add(&mut self, other: &OutcomeUses) {
        self.branches += other.branches;
        self.quantum += other.quantum;
        self.outputs += other.outputs;
        self.addresses += other.addresses;
    }
}

/// How the run fixed unavailable outcomes by postselection (the emulated
/// tier of measurement feedback on a backend without it).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Postselection {
    /// Uses of unavailable outcomes postselection resolved.
    pub uses: u64,
    /// The outcomes fixed at 0.
    pub outcomes: u64,
    /// This thread's fixed slots (the backend's numbering).
    fixed: u64,
    /// The shots the fixed outcomes' circuits kept, and those they ran
    /// (taken from the backend after each observation).
    pub shots_kept: u64,
    /// See `shots_kept`.
    pub shots_run: u64,
}

impl Postselection {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &Postselection) {
        self.uses += other.uses;
        self.outcomes += other.outcomes;
        self.shots_kept += other.shots_kept;
        self.shots_run += other.shots_run;
    }
}

/// Make the value tagged `tag` that `instruction` uses available: nothing
/// if it is; else fix the unavailable outcomes it depends on at their
/// placeholders by postselection ([`QuantumBackend::postselect`]).
///
/// # Errors
///
/// [`unavailable`] if some outcome cannot be fixed: it has no slot, or its
/// circuit has run.
pub fn resolve<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    instruction: impl FnOnce() -> String,
    tag: MeasTag,
) -> Result<(), CqamError> {
    if !tag.is_unavailable() {
        return Ok(());
    }
    let Some(slots) = tag.postselectable() else {
        return Err(unavailable(instruction(), tag, NoPostselection::NoSlot));
    };
    for slot in (0..64u8).filter(|&s| (slots >> s) & 1 == 1) {
        if !backend.postselect(slot)? {
            return Err(unavailable(instruction(), tag, NoPostselection::TooLate));
        }
    }
    let p = &mut ctx.postselection;
    p.uses += 1;
    p.outcomes += u64::from((slots & !p.fixed).count_ones());
    p.fixed |= slots;
    Ok(())
}

/// The error for `instruction`'s use of an outcome tagged `tag`, which is
/// unavailable and cannot be postselected, for `why`:
/// [`CqamError::OutcomeUnavailable`], naming the latest measurement the
/// value depends on.
pub fn unavailable(
    instruction: impl Into<String>,
    tag: MeasTag,
    why: NoPostselection,
) -> CqamError {
    CqamError::OutcomeUnavailable {
        instruction: instruction.into(),
        cycle: tag.latest().unwrap_or_default(),
        why,
    }
}

/// The tag of register `index` of `file` (Q registers hold no classical
/// value: [`MeasTag::NONE`]).
pub fn register_tag(ctx: &ExecutionContext, file: RegFile, index: u8) -> MeasTag {
    match file {
        RegFile::R => ctx.iregs.tag(index),
        RegFile::F => ctx.fregs.tag(index),
        RegFile::Z => ctx.zregs.tag(index),
        RegFile::H => ctx.hregs.tag(index),
        RegFile::Q => MeasTag::NONE,
    }
}

/// The join of the tags of everything `instr` reads in `ctx`: its source
/// registers, the registers an `ecall` chooses, the flags it tests, and
/// the CMEM cells it reads.
pub fn input_tag(ctx: &ExecutionContext, instr: &Instruction) -> MeasTag {
    if let Some(tag) = exact_tag(ctx, instr) {
        return tag;
    }
    let mut tag = MeasTag::NONE;
    instr.for_each_source(|file, index| tag = tag.join(register_tag(ctx, file, index)));
    instr.for_each_flag_read(|flag| tag = tag.join(ctx.psw.flag_tag(flag)));
    if let Instruction::Ecall { proc_id } = instr {
        for (file, index) in ecall::registers_read(ctx, *proc_id) {
            tag = tag.join(register_tag(ctx, file, index));
        }
        if *proc_id == ProcId::DumpRegs {
            for flag in ecall::flags_set(ctx) {
                tag = tag.join(ctx.psw.flag_tag(flag));
            }
        }
    }
    tag.join(memory_tag(ctx, instr))
}

/// The tag of what `instr` writes when it keeps an input's exact form
/// ([`MeasTag::exact_bits`], for [`crate::deferred`]): a copy (`imov`, or
/// through CMEM by `istr`/`istrx` and `ildm`/`ildx` at an address no
/// outcome chose), a shift by a constant (`ishl`), or a sum whose bits do
/// not overlap (`ior`, `ixor`, `iadd`), one side possibly an untagged 0.
/// `None` otherwise.
fn exact_tag(ctx: &ExecutionContext, instr: &Instruction) -> Option<MeasTag> {
    let tag = |r: u8| ctx.iregs.tag(r);
    let exact = |r: u8| !ctx.iregs.tag(r).exact_bits().is_empty();
    let zero = |r: u8| tag(r) == MeasTag::NONE && ctx.iregs.get(r).ok() == Some(0);
    // The cell at an untagged address held in `r`, if its value is exact.
    let exact_cell = |addr: Option<u32>| {
        let cell = ctx.cmem_tags.get(&addr?)?;
        (!cell.exact_bits().is_empty()).then_some(*cell)
    };
    let untagged_addr = |r: u8| {
        (tag(r) == MeasTag::NONE)
            .then(|| ctx.iregs.get(r).ok().and_then(|a| u32::try_from(a).ok()))?
    };
    match *instr {
        Instruction::IMov { src, .. } if exact(src) => Some(tag(src)),
        Instruction::IStr { src, .. } if exact(src) => Some(tag(src)),
        Instruction::IStrx { src, addr_reg } if exact(src) && tag(addr_reg) == MeasTag::NONE => {
            Some(tag(src))
        }
        Instruction::ILdm { addr, .. } => exact_cell(Some(addr)),
        Instruction::ILdx { addr_reg, .. } => exact_cell(untagged_addr(addr_reg)),
        Instruction::IShl { src, amt, .. } if exact(src) => Some(tag(src).shifted(u32::from(amt))),
        Instruction::IOr { lhs, rhs, .. }
        | Instruction::IXor { lhs, rhs, .. }
        | Instruction::IAdd { lhs, rhs, .. } => match (exact(lhs), exact(rhs)) {
            (true, true) => Some(tag(lhs).combined(tag(rhs))),
            (true, false) if zero(rhs) => Some(tag(lhs)),
            (false, true) if zero(lhs) => Some(tag(rhs)),
            _ => None,
        },
        _ => None,
    }
}

/// The join of the tags of the CMEM cells `instr` reads. `qprepsm`'s
/// amplitudes are 4 cells a qubit from its base, and `hreduce expct`'s
/// eigenvalues one cell an outcome from its base, up to the distribution's
/// largest outcome. A table whose extent the VM does not know in advance
/// (a kernel's, `qcustom`'s matrix, `qmixed`'s states, the eigenvalues
/// for a distribution left on a GPU) is taken to be anywhere: the join of
/// every tagged cell.
fn memory_tag(ctx: &ExecutionContext, instr: &Instruction) -> MeasTag {
    if ctx.cmem_tags.is_empty() {
        return MeasTag::NONE;
    }
    let indexed = |addr_reg: u8, cells: u32| {
        let addr = ctx.iregs.get(addr_reg).ok().and_then(|a| u32::try_from(a).ok());
        addr.map_or(MeasTag::NONE, |addr| ctx.cmem_tag(addr, cells))
    };
    match instr {
        Instruction::ILdm { addr, .. } | Instruction::FLdm { addr, .. } => ctx.cmem_tag(*addr, 1),
        Instruction::ZLdm { addr, .. } => ctx.cmem_tag(*addr, 2),
        Instruction::ILdx { addr_reg, .. } | Instruction::FLdx { addr_reg, .. } => {
            indexed(*addr_reg, 1)
        }
        Instruction::ZLdx { addr_reg, .. } => indexed(*addr_reg, 2),
        Instruction::Ecall { proc_id: ProcId::PrintArray } => {
            ecall::array_cells(ctx).map_or(MeasTag::NONE, |(addr, cells)| ctx.cmem_tag(addr, cells))
        }
        Instruction::Ecall { proc_id: ProcId::PrintStr | ProcId::EprintStr } => {
            // The format string, and the strings its `%s` specifiers print.
            let len = ctx.iregs.get(1).ok().and_then(|n| u32::try_from(n).ok()).unwrap_or(0);
            let strings = ecall::strings_read(ctx).into_iter();
            strings.fold(indexed(0, len), |tag, (addr, cells)| tag.join(ctx.cmem_tag(addr, cells)))
        }
        Instruction::QPrepsm { r_base, r_count, .. } => {
            let count = ctx.iregs.get(*r_count).ok().and_then(|n| u32::try_from(n).ok());
            indexed(*r_base, count.unwrap_or(0).saturating_mul(4))
        }
        Instruction::HReduce { func: ReduceFn::Expect, src, dst } => {
            match outcome_span(ctx, *src) {
                Some(cells) => indexed(*dst, cells),
                None => ctx.cmem_tags.values().copied().collect(),
            }
        }
        Instruction::QKernel { .. } | Instruction::QCustom { .. } | Instruction::QMixed { .. } => {
            ctx.cmem_tags.values().copied().collect()
        }
        _ => MeasTag::NONE,
    }
}

/// The cells `hreduce expct` reads for the distribution in `H[src]`: its
/// largest outcome plus one. `None` for one left on a GPU, whose outcomes
/// the VM does not read in advance.
fn outcome_span(ctx: &ExecutionContext, src: u8) -> Option<u32> {
    let largest = match ctx.hregs.get(src).ok()? {
        HybridValue::Dist(entries) => entries.iter().map(|&(k, _)| k).max(),
        HybridValue::Hist(hist) => hist.counts.keys().next_back().copied(),
        HybridValue::DeviceDist(_) => return None,
        _ => Some(0),
    };
    // No outcome reads no cell; an outcome past CMEM fails the reduction.
    Some(largest.map_or(0, |k| u32::try_from(k).unwrap_or(u32::MAX).saturating_add(1)))
}

/// What `instr` does with an outcome when what it reads is tagged `input`:
/// `None` for an instruction that only computes from it (its result takes
/// the tag), or for an untagged `input`.
pub fn use_kind(ctx: &ExecutionContext, instr: &Instruction, input: MeasTag) -> Option<UseKind> {
    if !input.is_measured() {
        return None;
    }
    match instr {
        Instruction::Jif { .. }
        | Instruction::Jgt { .. }
        | Instruction::Jle { .. }
        | Instruction::JmpF { .. }
        | Instruction::JmpFN { .. } => Some(UseKind::Branch),
        Instruction::Ecall { .. } => Some(UseKind::Output),
        Instruction::ILdx { addr_reg, .. }
        | Instruction::FLdx { addr_reg, .. }
        | Instruction::ZLdx { addr_reg, .. }
        | Instruction::IStrx { addr_reg, .. }
        | Instruction::FStrx { addr_reg, .. }
        | Instruction::ZStrx { addr_reg, .. } => {
            ctx.iregs.tag(*addr_reg).is_measured().then_some(UseKind::Address)
        }
        // The host's bookkeeping, not the state: queries, and corrections
        // kept as bits (the frame takes their tag).
        Instruction::QInfo { .. } | Instruction::QInfoF { .. } | Instruction::QFrame { .. } => None,
        _ if instr.class() == InstrClass::Quantum => Some(UseKind::Quantum),
        _ => None,
    }
}
