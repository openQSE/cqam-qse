//! Debugger monitoring of HFORK workers: all-stop pausing, stepping one
//! worker, breakpoints in workers, inspections, and cancellation.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use cqam_core::parser::parse_program;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::executor::execute_instruction;
use cqam_vm::fork::ForkManager;
use cqam_vm::monitor::{WorkerBreak, WorkerState};

const WAIT: Duration = Duration::from_secs(5);

// Thread i computes R1 = i + 10, R2 = R1 + 1.
const PROGRAM: &str = "HFORK\nITID R0\nILDI R3, 10\nIADD R1, R0, R3\nIINC R2, R1\nHMERGE\nHALT\n";

/// Thread 0 executes HFORK with monitoring on; workers start paused.
fn forked(threads: u16) -> (ExecutionContext, ForkManager, SimulationBackend) {
    let parsed = parse_program(PROGRAM).unwrap();
    let mut ctx = ExecutionContext::new(parsed.instructions);
    let mut config = ctx.config.clone();
    config.default_threads = threads;
    ctx.apply_config(config);
    let mut fm = ForkManager::new();
    fm.set_monitoring(true);
    let mut backend = SimulationBackend::new();
    let hfork = ctx.program[0].clone();
    execute_instruction(&mut ctx, &hfork, &mut fm, &mut backend).unwrap();
    (ctx, fm, backend)
}

fn wait_paused(fm: &ForkManager, tid: u16) -> cqam_vm::monitor::WorkerStatus {
    fm.monitor().unwrap().wait_for(tid, WAIT, |w| w.state == WorkerState::Paused).unwrap()
}

fn wait_done(fm: &ForkManager, tid: u16) -> cqam_vm::monitor::WorkerStatus {
    fm.monitor().unwrap().wait_for(tid, WAIT, |w| w.state.is_done()).unwrap()
}

#[test]
fn workers_start_paused_and_run_when_resumed() {
    let (mut ctx, mut fm, mut backend) = forked(3);
    for tid in 1..3 {
        let status = wait_paused(&fm, tid);
        assert_eq!(status.state, WorkerState::Paused, "thread {}", tid);
        assert_eq!(status.pc, 1, "paused before its first instruction");
        assert!(status.snapshot.is_some());
    }
    assert!(!fm.workers_finished());

    fm.monitor().unwrap().resume_all();
    for tid in 1..3 {
        let status = wait_done(&fm, tid);
        assert_eq!(status.state, WorkerState::Finished, "thread {}", tid);
        let snap = status.snapshot.unwrap();
        assert_eq!(snap.iregs.get(2).unwrap(), tid as i64 + 11);
    }
    // Thread 0 runs to HMERGE; joining does not block.
    while !matches!(ctx.program[ctx.pc], cqam_core::instruction::Instruction::HMerge) {
        let instr = ctx.program[ctx.pc].clone();
        execute_instruction(&mut ctx, &instr, &mut fm, &mut backend).unwrap();
    }
    // A worker reports Finished just before its thread exits.
    let deadline = std::time::Instant::now() + WAIT;
    while !fm.workers_finished() {
        assert!(std::time::Instant::now() < deadline, "worker threads did not exit");
        std::thread::yield_now();
    }
    let instr = ctx.program[ctx.pc].clone();
    execute_instruction(&mut ctx, &instr, &mut fm, &mut backend).unwrap();
    assert!(fm.monitor().is_none(), "the region is over");
}

#[test]
fn stepping_one_worker_leaves_the_others_paused() {
    let (_ctx, fm, _backend) = forked(3);
    let monitor = Arc::clone(fm.monitor().unwrap());
    wait_paused(&fm, 1);
    wait_paused(&fm, 2);
    monitor.step(2, 3); // ITID, ILDI, IADD
    let status = monitor.wait_until_stopped(2, WAIT).unwrap();
    assert_eq!((status.state, status.pc), (WorkerState::Paused, 4));
    assert_eq!(status.snapshot.unwrap().iregs.get(1).unwrap(), 12);
    assert_eq!(monitor.status(1).unwrap().pc, 1, "thread 1 did not move");
    drop(fm); // cancels and joins the paused workers
}

#[test]
fn a_worker_breakpoint_pauses_the_region() {
    let (_ctx, fm, _backend) = forked(3);
    let monitor = Arc::clone(fm.monitor().unwrap());
    // Break at PC 4 (IINC) in thread 2 only.
    monitor.set_breakpoints(Some(Arc::new(|ctx: &ExecutionContext| {
        (ctx.pc == 4 && ctx.thread_id == 2).then_some(7)
    })));
    monitor.resume_all();
    let status =
        monitor.wait_for(2, WAIT, |w| w.pc == 4 && w.state == WorkerState::Paused).unwrap();
    assert_eq!((status.state, status.pc), (WorkerState::Paused, 4));
    assert_eq!(monitor.take_hit(), Some(WorkerBreak { thread_id: 2, pc: 4, breakpoint: 7 }));
    assert!(monitor.is_paused(), "all-stop");

    // Resuming executes the instruction at the breakpoint instead of
    // stopping there again.
    monitor.resume_all();
    let status = monitor.wait_for(2, WAIT, |w| w.state.is_done()).unwrap();
    assert_eq!(status.state, WorkerState::Finished);
    assert_eq!(monitor.take_hit(), None);
}

#[test]
fn a_paused_worker_runs_inspections_on_its_own_backend() {
    let (_ctx, fm, _backend) = forked(2);
    let monitor = fm.monitor().unwrap();
    wait_paused(&fm, 1);
    let (tx, rx) = mpsc::channel();
    assert!(monitor.inspect(
        1,
        Box::new(move |ctx, backend| {
            let _ = tx.send((
                ctx.thread_id,
                backend.purity(cqam_core::quantum_backend::QRegHandle(0)).is_err(),
            ));
        })
    ));
    assert_eq!(rx.recv_timeout(WAIT).unwrap(), (1, true));
}

#[test]
fn cancelling_releases_paused_workers() {
    let (_ctx, mut fm, _backend) = forked(4);
    for tid in 1..4 {
        wait_paused(&fm, tid);
    }
    fm.cancel();
    assert_eq!(fm.active_count(), 0);
}
