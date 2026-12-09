//! Measurement feedback emulated by deferred measurement.
//!
//! On a backend without mid-circuit feedback, `qflip`, `qphase` or `qhadm`
//! whose mask is exactly some unavailable outcomes, each at a qubit's bit
//! ([`MeasTag::exact_bits`](cqam_core::tag::MeasTag::exact_bits)), applies
//! its gate controlled by the measured qubits instead: CX, CZ or
//! controlled-H from each measured qubit onto the qubit its outcome's bit
//! selects. A measured qubit still holds its outcome while only gates
//! diagonal on it have touched it since
//! ([`QuantumBackend::outcome_qubit`]), so the controlled gate acts on every
//! shot as the classically controlled one would: the principle of deferred
//! measurement. It needs no feedback and discards no shot; its cost is the
//! controlled gates. Where it does not apply, a use of the outcome is
//! postselected instead ([`crate::tags::resolve`]).
//!
//! A mask is exact when it is an outcome (`qmeas`), a copy of one
//! (`imov`), one shifted by a constant (`ishl`), or a sum of such whose
//! bits do not overlap (`ior`, `ixor`, `iadd`; see
//! [`crate::tags::input_tag`]).

use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::complex::C64;
use cqam_core::instruction::Instruction;
use cqam_core::quantum_backend::QuantumBackend;

use crate::context::ExecutionContext;

/// The uses of outcomes the run turned into controlled gates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Deferral {
    /// Uses of outcomes made controlled gates.
    pub uses: u64,
    /// The controlled gates.
    pub gates: u64,
}

impl Deferral {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &Deferral) {
        self.uses += other.uses;
        self.gates += other.gates;
    }
}

/// The controlled gates `instr` becomes, as (measured qubit, target)
/// pairs of its source register, if it is a masked gate whose mask
/// deferral covers (see [`masked_pairs`]).
pub fn pairs<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    instr: &Instruction,
    backend: &B,
) -> Option<Vec<(u8, u8)>> {
    match *instr {
        Instruction::QHadM { src, mask_reg, .. }
        | Instruction::QFlip { src, mask_reg, .. }
        | Instruction::QPhase { src, mask_reg, .. } => masked_pairs(ctx, backend, src, mask_reg),
        _ => None,
    }
}

/// The controlled gates a masked gate on `Q[src]` with the mask `R[mask]`
/// becomes, as (measured qubit, target) pairs: one for each outcome the
/// mask is exactly, from the qubit that still holds it onto the qubit its
/// bit selects (none for a bit past the register, which selects nothing).
/// `None` if the backend feeds outcomes back, the mask is not exactly
/// outcomes, some outcome has no qubit holding it in the register, or a
/// target is also a measured qubit.
pub fn masked_pairs<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    backend: &B,
    src: u8,
    mask: u8,
) -> Option<Vec<(u8, u8)>> {
    if backend.mid_circuit_feedback() {
        return None;
    }
    let tag = ctx.iregs.tag(mask);
    let terms = tag.exact_bits();
    if terms.is_empty() {
        return None;
    }
    let handle = ctx.qregs[usize::from(src)]?;
    let n = backend.num_qubits(handle).ok()?;
    let mut pairs = Vec::with_capacity(terms.len());
    for &(slot, position) in terms {
        let control = backend.outcome_qubit(handle, slot)?;
        if position < n {
            pairs.push((control, position));
        }
    }
    let controls = pairs.iter().fold(0u64, |m, &(c, _)| m | 1 << c);
    (targets(&pairs) & controls == 0).then_some(pairs)
}

/// The qubits `pairs` target, as a mask (bit q: qubit q).
pub fn targets(pairs: &[(u8, u8)]) -> u64 {
    pairs.iter().fold(0, |m, &(_, t)| m | 1 << t)
}

/// `gate` controlled by another qubit: its 4x4 matrix, the control the
/// more significant bit. `None` for a gate with no matrix.
pub fn controlled(gate: &Gate1q) -> Option<Gate2q> {
    match gate {
        Gate1q::X => Some(Gate2q::Cx),
        Gate1q::Z => Some(Gate2q::Cz),
        _ => {
            let u = gate.matrix()?;
            let (o, l) = (C64::ZERO, C64::ONE);
            #[rustfmt::skip]
            let m = [
                l, o, o,    o,
                o, l, o,    o,
                o, o, u[0], u[1],
                o, o, u[2], u[3],
            ];
            Some(Gate2q::Custom(Box::new(m)))
        }
    }
}
