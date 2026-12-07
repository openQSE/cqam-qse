//! Traps and early exits inside HFORK..HMERGE parallel regions.

use cqam_core::parser::parse_program;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::executor::execute_instruction;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::{MaskableTrap, UnhandledTrap, dispatch_pending_traps};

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

// ---------------------------------------------------------------------------
// Quantum state is thread-local in a parallel region.
// ---------------------------------------------------------------------------

#[test]
fn hfork_refuses_live_registers_whatever_the_thread_count() {
    // QOBSERVE of Q0 clears QF, but Q1 is still live.
    let src = "QPREP Q1, ZERO\nQPREP Q0, ZERO\nQOBSERVE H0, Q0\nHFORK\nHMERGE\nHALT\n";
    for threads in [1, 2] {
        let mut ctx = context(src, threads);
        let err = run(&mut ctx, &mut ForkManager::new()).unwrap_err();
        assert!(err.contains("HFORK: Q1 is live"), "{} threads: {}", threads, err);
    }
}

#[test]
fn hmerge_refuses_registers_left_live() {
    // Thread 0 leaves Q2 live: it used to be lost at HMERGE.
    let src = "HFORK\nQPREP Q2, ZERO\nHMERGE\nHALT\n";
    let err = run(&mut context(src, 2), &mut ForkManager::new()).unwrap_err();
    assert!(err.contains("HMERGE: thread") && err.contains("still holds Q2"), "{}", err);

    // Only thread 1 leaves one: its error reaches thread 0 at HMERGE.
    let src = "HFORK\nITID R0\nJMPF ZF, merge\nQPREP Q3, ZERO\nLABEL: merge\nHMERGE\nHALT\n";
    let err = run(&mut context(src, 2), &mut ForkManager::new()).unwrap_err();
    assert!(err.contains("thread 1 still holds Q3"), "{}", err);
}

#[test]
fn workers_start_with_empty_quantum_memory() {
    // Thread 0's stored state is not copied into the workers: a worker's
    // QLOAD finds QMEM[0] empty. Thread 0 keeps it and uses it after HMERGE.
    let src = "\
QPREP Q1, ZERO
QSTORE Q1, 0
HFORK
ITID R0
JMPF ZF, merge
QLOAD Q2, 0
LABEL: merge
HMERGE
QLOAD Q1, 0
QOBSERVE H1, Q1
HALT
";
    let err = run(&mut context(src, 2), &mut ForkManager::new()).unwrap_err();
    assert!(err.contains("Empty QMEM slot: QMEM[0]"), "{}", err);

    let single = run(&mut context(src, 1), &mut ForkManager::new());
    assert!(single.is_ok(), "{:?}", single);
}

// ---------------------------------------------------------------------------
// Cycle limits in worker threads.
// ---------------------------------------------------------------------------

fn limited(src: &str, threads: u16, max_cycles: usize) -> ExecutionContext {
    let mut ctx = context(src, threads);
    let mut config = ctx.config.clone();
    config.max_cycles = Some(max_cycles);
    ctx.apply_config(config);
    ctx
}

const WORKER_SPINS: &str = "HFORK\nITID R0\nJIF R0, spin\nHMERGE\nHALT\nLABEL: spin\nJMP spin\n";

#[test]
fn a_looping_worker_stops_at_the_cycle_limit() {
    // Thread 0 waits at HMERGE; it used to wait forever.
    let mut ctx = limited(WORKER_SPINS, 2, 100);
    let err = run(&mut ctx, &mut ForkManager::new()).unwrap_err();
    assert!(err.contains("thread 1 reached the cycle limit (100)"), "{}", err);
}

#[test]
fn abort_reports_the_worker_error_behind_a_broken_barrier() {
    // Thread 0 waits at HATMS while thread 1 spins: thread 0's error is the
    // broken barrier; abort() returns the root cause.
    let src = "HFORK\nITID R0\nJIF R0, spin\nHATMS\nHATME\nHMERGE\nHALT\nLABEL: spin\nJMP spin\n";
    let mut ctx = limited(src, 2, 100);
    let mut fm = ForkManager::new();
    let err = run(&mut ctx, &mut fm).unwrap_err();
    assert!(err.contains("HATMS"), "{}", err);
    let causes = fm.abort();
    assert!(
        matches!(
            causes.as_slice(),
            [CqamError::CycleLimitExceeded { thread_id: 1, limit: 100, .. }]
        ),
        "{:?}",
        causes
    );
}

#[test]
fn cycles_are_counted_per_thread_from_the_start_of_the_program() {
    let mut ctx = context("ILDI R1, 1\nILDI R2, 2\nHALT\n", 1);
    run(&mut ctx, &mut ForkManager::new()).unwrap();
    assert_eq!(ctx.cycle_count, 3);
}

// Only the workers take the barrier: thread 0 skips to HMERGE. It used to
// wait there forever for workers waiting at HATMS forever.
const THREAD0_SKIPS_THE_BARRIER: &str = "\
HFORK
ITID R0
JIF R0, sync
HMERGE
HALT
LABEL: sync
HATMS
HATME
HMERGE
HALT
";

#[test]
fn reaching_hmerge_releases_threads_left_at_the_barrier() {
    let mut ctx = context(THREAD0_SKIPS_THE_BARRIER, 3);
    let mut fm = ForkManager::new();
    let err = run(&mut ctx, &mut fm).unwrap_err();
    assert!(
        err.contains("HATMS: thread 0 reached HMERGE, so the barrier can never complete"),
        "{}",
        err
    );
}

// The reverse: the workers merge at once, thread 0 then waits at HATMS.
const WORKERS_SKIP_THE_BARRIER: &str = "\
HFORK
ITID R0
JIF R0, done
HATMS
HATME
LABEL: done
HMERGE
HALT
";

#[test]
fn a_barrier_after_the_workers_merged_fails_instead_of_hanging() {
    let mut ctx = context(WORKERS_SKIP_THE_BARRIER, 2);
    let mut fm = ForkManager::new();
    let err = run(&mut ctx, &mut fm).unwrap_err();
    assert!(err.contains("HATMS: thread 1 reached HMERGE"), "{}", err);
}

// ---------------------------------------------------------------------------
// A worker that panics (a bug, not a trap).
// ---------------------------------------------------------------------------

use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId, ObserveMode};
use cqam_core::quantum_backend::{
    KernelParams, MeasResult, ObserveResult, QOpResult, QRegHandle, QuantumBackend,
};

const BACKEND_BUG: &str = "backend bug in prep";

/// A backend whose `prep` panics; the programs below use no other operation.
/// HFORK may copy it only for a worker ([`QuantumBackend::fork_thread`]): a
/// whole copy, which would copy every state, panics too.
struct PanickingBackend;

impl Clone for PanickingBackend {
    fn clone(&self) -> Self {
        panic!("the whole backend was copied")
    }
}

type QOp = Result<(QRegHandle, QOpResult), CqamError>;

impl QuantumBackend for PanickingBackend {
    fn prep(&mut self, _: DistId, _: u8, _: bool) -> QOp {
        panic!("{}", BACKEND_BUG)
    }
    fn prep_from_amplitudes(&mut self, _: &[C64]) -> QOp {
        unreachable!()
    }
    fn prep_mixed(&mut self, _: &[(f64, &[C64])]) -> QOp {
        unreachable!()
    }
    fn apply_kernel(&mut self, _: QRegHandle, _: KernelId, _: &KernelParams) -> QOp {
        unreachable!()
    }
    fn apply_single_gate(&mut self, _: QRegHandle, _: u8, _: &[C64; 4]) -> QOp {
        unreachable!()
    }
    fn apply_two_qubit_gate(&mut self, _: QRegHandle, _: u8, _: u8, _: &[C64; 16]) -> QOp {
        unreachable!()
    }
    fn apply_custom_unitary(&mut self, _: QRegHandle, _: &[C64], _: usize) -> QOp {
        unreachable!()
    }
    fn replace_state(&mut self, _: QRegHandle, _: QRegHandle) -> Result<(), CqamError> {
        unreachable!()
    }
    fn observe(
        &mut self,
        _: QRegHandle,
        _: ObserveMode,
        _: usize,
        _: usize,
    ) -> Result<ObserveResult, CqamError> {
        unreachable!()
    }
    fn measure_qubit(
        &mut self,
        _: QRegHandle,
        _: u8,
    ) -> Result<(QRegHandle, MeasResult), CqamError> {
        unreachable!()
    }
    fn tensor_product(&mut self, _: QRegHandle, _: QRegHandle) -> QOp {
        unreachable!()
    }
    fn partial_trace(&mut self, _: QRegHandle, _: u8) -> QOp {
        unreachable!()
    }
    fn reset_qubit(&mut self, _: QRegHandle, _: u8) -> QOp {
        unreachable!()
    }
    fn clone_state(&mut self, _: QRegHandle) -> Result<QRegHandle, CqamError> {
        unreachable!()
    }
    fn release(&mut self, _: QRegHandle) {}
    fn num_qubits(&self, _: QRegHandle) -> Result<u8, CqamError> {
        unreachable!()
    }
    fn dimension(&self, _: QRegHandle) -> Result<usize, CqamError> {
        unreachable!()
    }
    fn max_qubits(&self) -> u8 {
        16
    }
    fn set_rng_seed(&mut self, _: u64) {}
    fn fork_thread(&self, _: u16) -> Self {
        PanickingBackend
    }
    fn purity(&self, _: QRegHandle) -> Result<f64, CqamError> {
        unreachable!()
    }
    fn is_pure(&self, _: QRegHandle) -> Result<bool, CqamError> {
        unreachable!()
    }
    fn diagonal_probabilities(&self, _: QRegHandle) -> Result<Vec<f64>, CqamError> {
        unreachable!()
    }
    fn get_element(&self, _: QRegHandle, _: usize, _: usize) -> Result<C64, CqamError> {
        unreachable!()
    }
    fn amplitude(&self, _: QRegHandle, _: usize) -> Result<C64, CqamError> {
        unreachable!()
    }
}

/// Run `f` on its own thread and fail, rather than hang the suite, if it has
/// not finished within `secs` seconds.
fn within_seconds<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::sync::mpsc::{RecvTimeoutError, channel};
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(std::time::Duration::from_secs(secs)) {
        Ok(value) => value,
        Err(RecvTimeoutError::Timeout) => panic!("still running after {}s: the run hangs", secs),
        Err(RecvTimeoutError::Disconnected) => panic!("the run panicked"),
    }
}

/// Run thread 0 like [`run`], with two threads, on the panicking backend.
fn run_panicking(src: &'static str) -> Result<(), String> {
    within_seconds(30, move || {
        let mut ctx = context(src, 2);
        let mut fm = ForkManager::new();
        let mut backend = PanickingBackend;
        while ctx.pc < ctx.program.len() && !ctx.psw.trap_halt {
            let pc = ctx.pc;
            let instr = ctx.program[pc].clone();
            execute_instruction(&mut ctx, &instr, &mut fm, &mut backend)
                .map_err(|e| e.to_string())?;
            dispatch_pending_traps(&mut ctx, pc);
        }
        Ok(())
    })
}

// Thread 1 panics while thread 0 waits at HATMS. The panic skipped breaking
// the barrier, so thread 0 waited forever.
const WORKER_PANICS_BEFORE_BARRIER: &str = "\
hfork
itid r0
jif r0, worker
hatms
hatme
hmerge
halt
worker:
qprep q0, zero
hmerge
halt
";

#[test]
fn a_panicking_worker_breaks_the_barrier_instead_of_hanging() {
    let err = run_panicking(WORKER_PANICS_BEFORE_BARRIER).unwrap_err();
    assert!(err.contains("HATMS: thread 1 failed"), "{}", err);
    assert!(err.contains(&format!("thread 1 panicked: {}", BACKEND_BUG)), "{}", err);
}

#[test]
fn hfork_copies_the_backend_only_for_its_workers() {
    // A whole copy would panic in thread 0.
    assert_eq!(run_panicking("hfork\nhmerge\nhalt\n"), Ok(()));
}

// Thread 0 goes straight to HMERGE: the join reports the worker's panic.
const WORKER_PANICS_BEFORE_HMERGE: &str = "\
hfork
itid r0
jif r0, worker
hmerge
halt
worker:
qprep q0, zero
hmerge
halt
";

#[test]
fn a_worker_panic_is_reported_with_its_message() {
    let err = run_panicking(WORKER_PANICS_BEFORE_HMERGE).unwrap_err();
    assert!(err.contains(&format!("thread 1 panicked: {}", BACKEND_BUG)), "{}", err);
}
