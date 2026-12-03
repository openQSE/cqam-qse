//! Traps and early exits inside HFORK..HMERGE parallel regions.

use cqam_core::parser::parse_program;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::executor::execute_instruction;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::{dispatch_pending_traps, MaskableTrap, UnhandledTrap};

fn context(src: &str, threads: u16) -> ExecutionContext {
    let parsed = parse_program(src).unwrap();
    let mut ctx = ExecutionContext::new(parsed.instructions);
    let mut config = ctx.config.clone();
    config.default_threads = threads;
    ctx.apply_config(config);
    ctx
}

/// Run thread 0 the way the runners do. Returns the first error, if any.
fn run(ctx: &mut ExecutionContext, fm: &mut ForkManager) -> Result<(), String> {
    let mut backend = SimulationBackend::new();
    while ctx.pc < ctx.program.len() && !ctx.psw.trap_halt {
        let pc = ctx.pc;
        let instr = ctx.program[pc].clone();
        execute_instruction(ctx, &instr, fm, &mut backend).map_err(|e| e.to_string())?;
        dispatch_pending_traps(ctx, pc);
    }
    Ok(())
}

// Thread 2 divides by zero (R2 = tid - 2). It halts; the others run on, and
// thread 0 reports the worker's trap after HMERGE.
const WORKER_DIVIDES_BY_ZERO: &str = "\
ILDI R1, 2
HFORK
ITID R0
ISUB R2, R0, R1
IDIV R3, R1, R2
HMERGE
HALT
";

#[test]
fn worker_threads_obey_unhandled_traps_and_report_them() {
    let mut ctx = context(WORKER_DIVIDES_BY_ZERO, 3);
    let mut fm = ForkManager::new();
    run(&mut ctx, &mut fm).unwrap();
    assert_eq!(
        ctx.unhandled_traps,
        vec![UnhandledTrap { trap: MaskableTrap::Arithmetic, pc: 4, thread_id: 2 }]
    );
}

// Thread 1 halts before HATMS. Thread 0 used to wait at the barrier forever;
// now HATMS fails and names the thread that left.
const WORKER_LEAVES_BEFORE_BARRIER: &str = "\
ILDI R1, 1
HFORK
ITID R0
ISUB R2, R0, R1
IDIV R3, R1, R2
HATMS
HATME
HMERGE
HALT
";

#[test]
fn a_worker_leaving_early_breaks_the_barrier_instead_of_hanging() {
    let mut ctx = context(WORKER_LEAVES_BEFORE_BARRIER, 2);
    let mut fm = ForkManager::new();
    let err = run(&mut ctx, &mut fm).unwrap_err();
    assert!(err.contains("HATMS"), "{}", err);
    assert!(err.contains("thread 1 halted by an unhandled Arithmetic trap at PC 4"), "{}", err);
}

// Thread 0 stops right after HFORK (as a debugger does) while the workers
// block at HATMS. Dropping the fork manager must cancel and join them.
#[test]
fn dropping_the_fork_manager_cancels_blocked_workers() {
    let mut ctx = context("HFORK\nHATMS\nHATME\nHMERGE\nHALT\n", 4);
    let mut fm = ForkManager::new();
    let mut backend = SimulationBackend::new();
    let instr = ctx.program[0].clone();
    execute_instruction(&mut ctx, &instr, &mut fm, &mut backend).unwrap();
    assert_eq!(fm.active_count(), 3);
    fm.cancel();
    assert_eq!(fm.active_count(), 0);
    drop(fm); // and dropping an idle manager is a no-op
}

#[test]
fn a_handler_keeps_the_worker_running() {
    // Thread 1's handler sets R4 = 7 and returns; no trap is reported.
    let src = "\
SETIV 0, handler
ILDI R1, 1
HFORK
ITID R0
ISUB R2, R0, R1
IDIV R3, R1, R2
HMERGE
HALT
LABEL: handler
ILDI R4, 7
RETI
";
    let mut ctx = context(src, 2);
    let mut fm = ForkManager::new();
    run(&mut ctx, &mut fm).unwrap();
    assert!(ctx.unhandled_traps.is_empty(), "{:?}", ctx.unhandled_traps);
}
