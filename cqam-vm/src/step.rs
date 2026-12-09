//! One fetch-execute step of a thread, the step every run loop takes:
//! cqam-run's whole runs, shot sections and replays, HFORK's workers and
//! the debugger. A thread's cycles are `ctx.cycle_count`, counted by
//! [`execute_instruction`], and its limit is `ctx.config.max_cycles`.
//!
//! A step takes the thread's program as well as its context: the caller
//! holds `ctx.program` for its whole run, since HFORK's threads share it,
//! and taking a reference to it at each step would make them contend for
//! its count.

use std::sync::Arc;

use cqam_core::error::CqamError;
use cqam_core::instruction::Instruction;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::tag::MeasTag;

use crate::context::ExecutionContext;
use crate::decoherence;
use crate::deferred;
use crate::executor::execute_instruction;
use crate::feedforward;
use crate::fork::ForkManager;
use crate::isr::{self, MaskableTrap, UnhandledAction, UnhandledTrap};
use crate::tags::{self, UseKind};

/// What a step did.
#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome {
    /// The instruction ran, and the thread goes on.
    Ran,
    /// The instruction ran, and the thread halted: at HALT, or at a trap
    /// with no handler (`trap`).
    Halted { trap: Option<UnhandledTrap> },
    /// The instruction was the HMERGE that ends an HFORK worker's thread.
    Merged,
    /// Nothing ran: the program counter is past the end of the program.
    End,
    /// Nothing ran: the thread has used its `limit` cycles.
    CycleLimit { limit: usize },
}

/// Why the thread cannot step, if it cannot: it is past the end of the
/// program ([`StepOutcome::End`]) or out of cycles
/// ([`StepOutcome::CycleLimit`]).
pub fn cannot_step(ctx: &ExecutionContext) -> Option<StepOutcome> {
    if ctx.pc >= ctx.program.len() {
        return Some(StepOutcome::End);
    }
    match ctx.config.max_cycles {
        Some(limit) if ctx.cycle_count >= limit => Some(StepOutcome::CycleLimit { limit }),
        _ => None,
    }
}

/// Take one step of `ctx`'s thread, whose program is `program`: unless it
/// cannot ([`cannot_step`]), execute the instruction at its program
/// counter, then dispatch the traps it raised; a trap with no handler halts
/// the thread.
///
/// # Errors
///
/// The instruction's error. The thread's state is then as the instruction
/// left it.
pub fn step<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    program: &[Instruction],
    fork_mgr: &mut ForkManager,
    backend: &mut B,
) -> Result<StepOutcome, CqamError> {
    step_with(ctx, program, fork_mgr, backend, |_| UnhandledAction::Halt)
}

/// [`step`], with `on_unhandled` deciding about each trap that has no
/// handler (see [`isr::dispatch_pending_traps_with`]).
///
/// # Errors
///
/// As [`step`].
pub fn step_with<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    program: &[Instruction],
    fork_mgr: &mut ForkManager,
    backend: &mut B,
    on_unhandled: impl FnMut(&MaskableTrap) -> UnhandledAction,
) -> Result<StepOutcome, CqamError> {
    debug_assert!(std::ptr::eq(program, &*ctx.program), "not the thread's program");
    if let Some(outcome) = cannot_step(ctx) {
        return Ok(outcome);
    }
    let pc = ctx.pc;
    let instr = &program[pc];
    decoherence::check_df_read(ctx, instr)?;
    // What the instruction writes takes the tag of what it reads (see
    // crate::tags); the tags are skipped until a qmeas has run.
    if ctx.tags_live {
        let input = tags::input_tag(ctx, instr);
        if let Some(kind) = tags::use_kind(ctx, instr, input) {
            // A masked gate on outcomes becomes gates conditioned on them
            // inside the circuit, or controlled by the measured qubits: no
            // outcome is needed now (crate::deferred).
            let plan = match kind {
                UseKind::Quantum => deferred::plan(ctx, instr, &*backend),
                _ => None,
            };
            if plan.is_none() {
                tags::resolve(ctx, backend, || instr.to_string(), input)?;
            }
            ctx.outcome_uses.count(kind);
            // A conditioned gate is a reaction the device makes in real
            // time; a controlled one is not.
            let reacts = match &plan {
                Some(plan) => plan.is_conditioned(),
                None => matches!(kind, UseKind::Branch | UseKind::Quantum),
            };
            if reacts {
                feedforward::react(ctx, backend, input)?;
            }
        }
        ctx.set_write_tag(input);
    }
    let executed = execute_instruction(ctx, instr, fork_mgr, backend);
    if ctx.tags_live {
        ctx.set_write_tag(MeasTag::NONE);
    }
    executed?;
    let trap = isr::dispatch_pending_traps_with(ctx, pc, on_unhandled);
    Ok(if ctx.psw.trap_halt {
        StepOutcome::Halted { trap }
    } else if ctx.psw.merged && ctx.thread_id != 0 {
        StepOutcome::Merged
    } else {
        StepOutcome::Ran
    })
}

/// Step `ctx`'s thread until a step does anything but run on; that step's
/// outcome.
///
/// # Errors
///
/// As [`step`].
pub fn run<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    fork_mgr: &mut ForkManager,
    backend: &mut B,
) -> Result<StepOutcome, CqamError> {
    let program = Arc::clone(&ctx.program);
    loop {
        match step(ctx, &program, fork_mgr, backend)? {
            StepOutcome::Ran => {}
            outcome => return Ok(outcome),
        }
    }
}
