//! The Pauli frame: corrections kept as bits instead of gates.
//!
//! Teleportation, gate injection, error correction and measurement-based
//! computation all end a step with a Pauli correction that depends on an
//! outcome. Applied as a gate, it is a reaction: it waits for the outcome
//! (see [`crate::feedforward`]) and needs real-time feedback, which a QPU
//! may lack. Controllers keep it instead as bits, X^x Z^z per register, and
//! never apply it while only Clifford gates follow:
//!
//! - `qframe qS, rX, rZ` records `X^R[rX] Z^R[rZ]` in `Q[qS]`'s frame;
//! - a Clifford gate U carries the frame P through, as U P U^dagger: `qhadm`
//!   exchanges X and Z, `qcnot` and `entg` copy X from control to target
//!   and Z back, `qcz` turns X on one qubit into Z on the other, `qswap`
//!   exchanges the qubits, `qflip` and `qphase` leave it (Paulis commute up
//!   to a phase);
//! - a measurement reads through it: `qmeas` flips its outcome where an X
//!   is pending, `qmeasp` where an odd number of the masked qubits have one,
//!   and `qobserve` relabels its result; a Z on a measured qubit is a phase
//!   and is dropped, and `qreset` drops both;
//! - a rotation under a frame that anticommutes with its axis becomes the
//!   rotation by -theta: no gate;
//! - any other operation (a kernel other than `init` and `entg`, `qcustom`,
//!   `qpreps`) first applies the frame on the qubits it acts on, as gates (a
//!   diagonal one, only the X part): a flush.
//!
//! The frame is kept from the program, so the same on every backend. It
//! also keeps which bits may depend on outcomes (a mask computed from one
//! may have any bit). A flush or a rotation over such bits is a reaction:
//! what it does waits for the outcomes, whatever their values on this run,
//! and on a backend without mid-circuit feedback (the QPUs) it is an error
//! (`OutcomeUnavailable`), the gap the frame cannot close. The hardware-gap
//! report counts the corrections recorded, the results corrected, and the
//! flushes and rotations, the reactions the frame could not avoid.

use cqam_core::circuit_ir::Gate1q;
use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, KernelId, RotAxis};
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend, RegisterOp};
use cqam_core::tag::MeasTag;

use crate::context::ExecutionContext;
use crate::deferred;
use crate::feedforward;
use crate::structure::{self, range};
use crate::tags::{self, UseKind};

/// How the program's Pauli frames were used.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameStats {
    /// `qframe`s run.
    pub corrections: u64,
    /// Measurement results the frame changed.
    pub outcomes: u64,
    /// Flushes: the frame applied as gates before an operation it cannot
    /// pass.
    pub flushes: u64,
    /// Of those, the ones whose Paulis depend on outcomes: reactions.
    pub waiting_flushes: u64,
    /// The Pauli gates the flushes took.
    pub paulis: u64,
    /// Rotations whose angle (theta or -theta) depends on the frame's
    /// outcomes: reactions without a gate.
    pub rotations: u64,
}

impl FrameStats {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &FrameStats) {
        self.corrections += other.corrections;
        self.outcomes += other.outcomes;
        self.flushes += other.flushes;
        self.waiting_flushes += other.waiting_flushes;
        self.paulis += other.paulis;
        self.rotations += other.rotations;
    }
}

/// The frame of the register `handle` of `n` qubits: its x bits, z bits and
/// tag.
pub fn of(ctx: &ExecutionContext, handle: QRegHandle, n: u8) -> structure::Frame {
    ctx.structures.of(handle, n).frame()
}

/// A reaction to the outcomes `tag` holds, by `instruction`: an error where
/// they are unavailable, else counted as a quantum use, and waiting for
/// them (see [`feedforward::react`]).
fn react<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    instruction: &Instruction,
    tag: MeasTag,
) -> Result<(), CqamError> {
    tags::resolve(ctx, backend, || format!("{instruction} (under the Pauli frame)"), tag)?;
    if tag.is_measured() {
        ctx.outcome_uses.count(UseKind::Quantum);
        feedforward::react(ctx, backend, tag)?;
    }
    Ok(())
}

/// The register `instr` acts on, and the frame bits (x, z) there it cannot
/// carry through, or `None`.
fn barrier<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    instr: &Instruction,
    backend: &B,
) -> Option<(u8, u64, u64)> {
    let n_of = |reg: u8| backend.num_qubits(ctx.qregs[usize::from(reg)]?).ok();
    let all = |reg: u8| -> Option<(u8, u64, u64)> {
        let mask = range(0, n_of(reg)?);
        Some((reg, mask, mask))
    };
    match *instr {
        Instruction::QKernel { src, kernel, .. }
        | Instruction::QKernelF { src, kernel, .. }
        | Instruction::QKernelZ { src, kernel, .. } => match kernel {
            // init discards its input; entg is a CNOT.
            KernelId::Init | KernelId::Entangle => None,
            // Diagonal: Z commutes with them.
            KernelId::Rotate | KernelId::PhaseShift => Some((src, range(0, n_of(src)?), 0)),
            KernelId::DiagonalUnitary => {
                Some((src, structure::kernel_qubits(ctx, instr, n_of(src)?)?, 0))
            }
            _ => {
                let mask = structure::kernel_qubits(ctx, instr, n_of(src)?)?;
                Some((src, mask, mask))
            }
        },
        Instruction::QCustom { src, .. } => all(src),
        // H conditioned on outcomes or controlled by measured qubits
        // (crate::deferred): the frame on its targets cannot pass it.
        Instruction::QHadM { src, .. } => {
            let targets = deferred::plan(ctx, instr, backend)?.targets();
            Some((src, targets, targets))
        }
        Instruction::QPreps { dst, count, .. } => Some((dst, range(0, count), range(0, count))),
        Instruction::QPrepsm { dst, r_count, .. } => {
            let count = u8::try_from(ctx.iregs.get(r_count).ok()?).ok()?;
            Some((dst, range(0, count), range(0, count)))
        }
        _ => None,
    }
}

/// Before `instr`, apply the frame where it cannot pass `instr`: X and Z
/// gates on those qubits, a reaction to the frame's outcomes.
///
/// # Errors
///
/// `OutcomeUnavailable` if the frame holds outcomes the backend has not
/// read yet; a backend error from the gates.
pub fn flush_before<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    instr: &Instruction,
    backend: &mut B,
) -> Result<(), CqamError> {
    let Some((reg, x_mask, z_mask)) = barrier(ctx, instr, backend) else { return Ok(()) };
    let Some(handle) = ctx.qregs[usize::from(reg)] else { return Ok(()) };
    let n = backend.num_qubits(handle)?;
    let frame = of(ctx, handle, n);
    let (x, z) = (frame.x & x_mask, frame.z & z_mask);
    let waits = (frame.dep_x & x_mask) | (frame.dep_z & z_mask) != 0;
    if x == 0 && z == 0 && !waits {
        return Ok(());
    }
    if waits {
        react(ctx, backend, instr, frame.tag)?;
        ctx.structures.frame_stats.waiting_flushes += 1;
    }
    let qubits = |m: u64| (0..n.min(64)).filter(move |&q| (m >> q) & 1 == 1);
    let ops: Vec<RegisterOp<'_>> = qubits(z)
        .map(|qubit| RegisterOp::SingleGate { qubit, gate: Gate1q::Z })
        .chain(qubits(x).map(|qubit| RegisterOp::SingleGate { qubit, gate: Gate1q::X }))
        .collect();
    if !ops.is_empty() {
        backend.apply_in_place(handle, &ops)?;
    }
    if let Some(s) = ctx.structures.get_mut(handle) {
        s.flush(x_mask, z_mask);
    }
    let stats = &mut ctx.structures.frame_stats;
    stats.flushes += 1;
    stats.paulis += u64::from(x.count_ones() + z.count_ones());
    Ok(())
}

/// The angle a rotation of `qubit` of the register `handle` about `axis`
/// by `theta` runs with under the frame: -theta where the frame
/// anticommutes with the axis (an X or Z frame for Y, X for Z, Z for X).
/// Where the bits that decide it depend on outcomes, it is a reaction.
///
/// # Errors
///
/// `OutcomeUnavailable`, as for a flush.
pub fn rotation<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    instr: &Instruction,
    (handle, qubit): (QRegHandle, u8),
    axis: RotAxis,
    theta: f64,
) -> Result<f64, CqamError> {
    let n = backend.num_qubits(handle)?;
    let frame = of(ctx, handle, n);
    let at = |m: u64| (m >> qubit) & 1 == 1;
    let (x, z) = (at(frame.x), at(frame.z));
    let (anticommutes, waits) = match axis {
        RotAxis::X => (z, at(frame.dep_z)),
        RotAxis::Y => (x != z, at(frame.dep_x) || at(frame.dep_z)),
        RotAxis::Z => (x, at(frame.dep_x)),
    };
    if waits {
        react(ctx, backend, instr, frame.tag)?;
        ctx.structures.frame_stats.rotations += 1;
    }
    Ok(if anticommutes { -theta } else { theta })
}

/// `qframe`'s check: Paulis only on qubits of the register.
///
/// # Errors
///
/// `QuantumIndexOutOfRange` naming the first bit past the register.
pub fn check_masks(x: u64, z: u64, n: u8) -> Result<(), CqamError> {
    let past = (x | z) & !range(0, n);
    if past == 0 {
        return Ok(());
    }
    Err(CqamError::QuantumIndexOutOfRange {
        instruction: "QFRAME".to_string(),
        index: past.trailing_zeros() as usize,
        limit: usize::from(n),
    })
}

/// A measurement outcome read through the frame's x bits `x`: flipped
/// where the X pending on the measured qubits (`mask`) has odd parity,
/// counted when it is.
pub fn correct_outcome(ctx: &mut ExecutionContext, outcome: u8, x: u64, mask: u64) -> u8 {
    let flip = ((x & mask).count_ones() % 2) as u8;
    if flip == 1 {
        ctx.structures.frame_stats.outcomes += 1;
    }
    outcome ^ flip
}

/// The basis-state index whose bits are the frame's x bits `x` on `n`
/// qubits (qubit 0 the most significant): an observation's results are
/// relabelled by XOR with it.
pub fn index_mask(x: u64, n: u8) -> u64 {
    (0..n.min(64))
        .filter(|&q| (x >> q) & 1 == 1)
        .fold(0, |m, q| m | 1u64.checked_shl(u32::from(n - 1 - q)).unwrap_or(0))
}
