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
//! controlled gates. On a device that runs dynamic circuits the gate is
//! conditioned on the outcome inside the circuit instead (native feedback;
//! [`QuantumBackend::can_condition`]), which also serves a measured qubit
//! reset or disturbed since. Where neither applies, a use of the outcome
//! is postselected ([`crate::tags::resolve`]).
//!
//! A mask is exact when it is an outcome (`qmeas`), a copy of one
//! (`imov`, or kept in CMEM at an address no outcome chose), one shifted by a constant (`ishl`), or a sum of such whose
//! bits do not overlap (`ior`, `ixor`, `iadd`; see
//! [`crate::tags::input_tag`]).

use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::complex::C64;
use cqam_core::instruction::Instruction;
use cqam_core::quantum_backend::QuantumBackend;

use crate::context::ExecutionContext;

/// The uses of outcomes the run turned into gates inside the circuit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Deferral {
    /// Uses of outcomes made gates controlled by the measured qubits.
    pub uses: u64,
    /// Those controlled gates.
    pub gates: u64,
    /// Uses of outcomes made gates conditioned on them inside the circuit
    /// (a dynamic circuit's).
    pub conditioned_uses: u64,
    /// Those conditioned gates.
    pub conditioned_gates: u64,
}

impl Deferral {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &Deferral) {
        self.uses += other.uses;
        self.gates += other.gates;
        self.conditioned_uses += other.conditioned_uses;
        self.conditioned_gates += other.conditioned_gates;
    }
}

/// What a masked gate whose mask is exactly outcomes becomes, as pairs
/// over its source register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// (slot, target): the gate on `target` conditioned, inside the
    /// circuit, on the outcome in `slot`: native feedback, on a device
    /// that runs dynamic circuits.
    Conditioned(Vec<(u8, u8)>),
    /// (measured qubit, target): the gate on `target` controlled by the
    /// qubit that still holds the outcome: deferred measurement.
    Controlled(Vec<(u8, u8)>),
}

impl Plan {
    /// The qubits the gates target, as a mask (bit q: qubit q).
    pub fn targets(&self) -> u64 {
        let (Plan::Conditioned(pairs) | Plan::Controlled(pairs)) = self;
        pairs.iter().fold(0, |m, &(_, t)| m | 1 << t)
    }

    /// Whether the gates are conditioned on the outcomes: a reaction the
    /// device makes in real time, unlike a controlled gate.
    pub fn is_conditioned(&self) -> bool {
        matches!(self, Plan::Conditioned(_))
    }
}

/// What `instr` becomes, if it is a masked gate whose mask is exactly
/// outcomes the backend has not fed back (see [`masked_plan`]).
pub fn plan<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    instr: &Instruction,
    backend: &B,
) -> Option<Plan> {
    match *instr {
        Instruction::QHadM { src, mask_reg, .. }
        | Instruction::QFlip { src, mask_reg, .. }
        | Instruction::QPhase { src, mask_reg, .. } => masked_plan(ctx, backend, src, mask_reg),
        _ => None,
    }
}

/// What a masked gate on `Q[src]` with the mask `R[mask]` becomes when the
/// mask is exactly outcomes the backend has not fed back, one pair per
/// outcome whose bit selects a qubit of the register (a bit past it
/// selects nothing):
///
/// - gates conditioned on the outcomes, if the backend
///   [`can_condition`](QuantumBackend::can_condition) on each (the target
///   may then be the measured qubit itself: an active reset);
/// - else gates controlled by the qubits that still hold the outcomes
///   ([`QuantumBackend::outcome_qubit`]), if each has one and none is also
///   a target;
/// - else `None`: a use to postselect.
pub fn masked_plan<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    backend: &B,
    src: u8,
    mask: u8,
) -> Option<Plan> {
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
    let terms: Vec<(u8, u8)> = terms.iter().copied().filter(|&(_, at)| at < n).collect();
    if terms.iter().all(|&(slot, _)| backend.can_condition(handle, slot)) {
        return Some(Plan::Conditioned(terms));
    }
    let pairs = terms
        .iter()
        .map(|&(slot, at)| Some((backend.outcome_qubit(handle, slot)?, at)))
        .collect::<Option<Vec<_>>>()?;
    let controls = pairs.iter().fold(0u64, |m, &(c, _)| m | 1 << c);
    let plan = Plan::Controlled(pairs);
    (plan.targets() & controls == 0).then_some(plan)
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
