//! Observing and pausing HFORK worker threads, for debuggers.
//!
//! A [`ForkManager`](crate::fork::ForkManager) with monitoring enabled gives
//! each parallel region a [`SpmdMonitor`]. Workers then stop at a gate
//! before each instruction when the region is paused ("all-stop", as in
//! gdb), report their PC, cycle count and state, keep a copy of their
//! context while stopped, and check the debugger's breakpoints. A paused
//! worker can also run an [`Inspection`] on its own quantum backend.
//!
//! Monitoring is off unless a front end turns it on; cqam-run does not, and
//! its workers run exactly as before.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use cqam_core::quantum_backend::QuantumBackend;

use crate::context::ExecutionContext;

/// What a worker thread is doing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerState {
    /// Executing instructions.
    Running,
    /// Stopped at the gate, before the instruction at its PC.
    Paused,
    /// Blocked at the HATMS or HATME barrier.
    AtBarrier(&'static str),
    /// Reached HMERGE; joined by thread 0 at its HMERGE.
    Finished,
    /// Halted before HMERGE (an unhandled trap, HALT).
    Halted,
    /// Stopped with an error.
    Failed(String),
}

impl WorkerState {
    /// Whether the worker will not execute anything more.
    pub fn is_done(&self) -> bool {
        matches!(self, WorkerState::Finished | WorkerState::Halted | WorkerState::Failed(_))
    }
}

/// A worker thread's last reported status.
#[derive(Clone)]
pub struct WorkerStatus {
    pub thread_id: u16,
    /// Next instruction (or the one it is blocked in, at a barrier).
    pub pc: usize,
    pub cycles: usize,
    pub state: WorkerState,
    /// The worker's context, kept while it is not running (paused, at a
    /// barrier, done). `None` while it runs.
    pub snapshot: Option<Arc<ExecutionContext>>,
    /// Bumped whenever the snapshot is replaced.
    pub version: u64,
}

impl std::fmt::Debug for WorkerStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerStatus")
            .field("thread_id", &self.thread_id)
            .field("pc", &self.pc)
            .field("cycles", &self.cycles)
            .field("state", &self.state)
            .field("snapshot", &self.snapshot.is_some())
            .field("version", &self.version)
            .finish()
    }
}

/// Breakpoint test for worker threads: the ID of a breakpoint that fires
/// before the instruction at `ctx.pc`, if any.
pub type BreakpointTest = Arc<dyn Fn(&ExecutionContext) -> Option<usize> + Send + Sync>;

/// Work run on a paused worker's own thread, with its context and quantum
/// backend (e.g. reading a quantum register for display). Send results back
/// through a channel captured by the closure.
pub type Inspection = Box<dyn FnOnce(&ExecutionContext, &dyn QuantumBackend) + Send>;

/// A worker stopped at a breakpoint; the whole region paused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerBreak {
    pub thread_id: u16,
    pub pc: usize,
    pub breakpoint: usize,
}

/// Status and control of the worker threads of one parallel region.
pub struct SpmdMonitor {
    state: Mutex<MonitorState>,
    changed: Condvar,
}

struct MonitorState {
    /// Index `thread_id - 1`.
    workers: Vec<WorkerStatus>,
    /// All-stop: workers wait at the gate (unless they hold step permits).
    paused: bool,
    permits: Vec<u32>,
    /// Skip a breakpoint at this PC once: the worker stopped there.
    resume_pc: Vec<Option<usize>>,
    breakpoints: Option<BreakpointTest>,
    hit: Option<WorkerBreak>,
    inspections: Vec<Vec<Inspection>>,
    cancelled: bool,
}

impl SpmdMonitor {
    /// A monitor for workers 1..`thread_count`. Workers start paused, before
    /// their first instruction; call [`resume_all`](Self::resume_all) to let
    /// them run.
    pub fn new(thread_count: u16, fork_pc: usize, cycles: usize) -> Self {
        let n = thread_count.saturating_sub(1) as usize;
        let workers = (1..thread_count)
            .map(|thread_id| WorkerStatus {
                thread_id,
                pc: fork_pc,
                cycles,
                state: WorkerState::Running,
                snapshot: None,
                version: 0,
            })
            .collect();
        SpmdMonitor {
            state: Mutex::new(MonitorState {
                workers,
                paused: true,
                permits: vec![0; n],
                resume_pc: vec![None; n],
                breakpoints: None,
                hit: None,
                inspections: (0..n).map(|_| Vec::new()).collect(),
                cancelled: false,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, MonitorState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ------------------------------------------------------------------
    // Front-end side
    // ------------------------------------------------------------------

    /// The workers' statuses, in thread order (thread 1 first).
    pub fn statuses(&self) -> Vec<WorkerStatus> {
        self.lock().workers.clone()
    }

    /// One worker's status.
    pub fn status(&self, thread_id: u16) -> Option<WorkerStatus> {
        let st = self.lock();
        st.workers.get((thread_id as usize).checked_sub(1)?).cloned()
    }

    /// Stop every worker at its next instruction.
    pub fn pause_all(&self) {
        let mut st = self.lock();
        st.paused = true;
        self.changed.notify_all();
    }

    /// Wait until no worker is running (each is paused, at a barrier, or
    /// done), at most `timeout`. Returns whether they all stopped.
    pub fn wait_all_stopped(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.lock();
        loop {
            if st.cancelled || st.workers.iter().all(|w| w.state != WorkerState::Running) {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = self.changed.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Let every worker run freely.
    pub fn resume_all(&self) {
        let mut st = self.lock();
        st.paused = false;
        st.permits.iter_mut().for_each(|p| *p = 0);
        self.changed.notify_all();
    }

    /// Whether the region is paused (all-stop).
    pub fn is_paused(&self) -> bool {
        self.lock().paused
    }

    /// Let one paused worker execute `count` more instructions.
    pub fn step(&self, thread_id: u16, count: u32) {
        let mut st = self.lock();
        if let Some(i) = (thread_id as usize).checked_sub(1)
            && i < st.permits.len()
        {
            st.permits[i] += count;
            self.changed.notify_all();
        }
    }

    /// Wait until a worker has used its step permits and stopped again
    /// (paused, at a barrier, or done), at most `timeout`. Returns its
    /// status; it may still be running if the timeout expired.
    pub fn wait_until_stopped(&self, thread_id: u16, timeout: Duration) -> Option<WorkerStatus> {
        let i = (thread_id as usize).checked_sub(1)?;
        self.wait_with(i, timeout, |st, w| {
            (w.state != WorkerState::Running && st.permits[i] == 0) || w.state.is_done()
        })
    }

    /// Wait until a worker's status satisfies `ready` (or it is done, or
    /// the region is cancelled), at most `timeout`. Returns its status.
    pub fn wait_for(
        &self,
        thread_id: u16,
        timeout: Duration,
        ready: impl Fn(&WorkerStatus) -> bool,
    ) -> Option<WorkerStatus> {
        let i = (thread_id as usize).checked_sub(1)?;
        self.wait_with(i, timeout, |_, w| ready(w) || w.state.is_done())
    }

    fn wait_with(
        &self,
        i: usize,
        timeout: Duration,
        ready: impl Fn(&MonitorState, &WorkerStatus) -> bool,
    ) -> Option<WorkerStatus> {
        let deadline = Instant::now() + timeout;
        let mut st = self.lock();
        loop {
            let worker = st.workers.get(i)?;
            let now = Instant::now();
            if ready(&st, worker) || st.cancelled || now >= deadline {
                return Some(worker.clone());
            }
            st = self.changed.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Breakpoints workers check before each instruction (when running
    /// freely; stepping a worker executes the instruction regardless).
    pub fn set_breakpoints(&self, test: Option<BreakpointTest>) {
        self.lock().breakpoints = test;
    }

    /// The breakpoint a worker stopped at since the last call, if any. The
    /// region is paused when this is `Some`.
    pub fn take_hit(&self) -> Option<WorkerBreak> {
        self.lock().hit.take()
    }

    /// Whether a worker stopped at a breakpoint not yet taken.
    pub fn has_hit(&self) -> bool {
        self.lock().hit.is_some()
    }

    /// Run `inspection` on a paused worker's thread. Returns `false` (and
    /// drops it) if the worker is not paused at the gate.
    pub fn inspect(&self, thread_id: u16, inspection: Inspection) -> bool {
        let mut st = self.lock();
        let Some(i) = (thread_id as usize).checked_sub(1) else { return false };
        if st.workers.get(i).map(|w| &w.state) != Some(&WorkerState::Paused) {
            return false;
        }
        st.inspections[i].push(inspection);
        self.changed.notify_all();
        true
    }

    /// Release every waiting worker; they leave the region with an error.
    pub fn cancel(&self) {
        let mut st = self.lock();
        st.cancelled = true;
        self.changed.notify_all();
    }

    // ------------------------------------------------------------------
    // Worker side
    // ------------------------------------------------------------------

    /// Called by a worker before each instruction. Blocks while the region
    /// is paused (running inspections meanwhile), and pauses the region at
    /// a breakpoint. Returns `false` if the region was cancelled.
    pub(crate) fn checkpoint(&self, ctx: &ExecutionContext, backend: &dyn QuantumBackend) -> bool {
        let Some(i) = (ctx.thread_id as usize).checked_sub(1) else { return true };
        let mut st = self.lock();
        if i >= st.workers.len() {
            return true;
        }
        st.workers[i].pc = ctx.pc;
        st.workers[i].cycles = ctx.cycle_count;
        loop {
            if st.cancelled {
                return false;
            }
            let inspections = std::mem::take(&mut st.inspections[i]);
            if !inspections.is_empty() {
                drop(st);
                for inspection in inspections {
                    inspection(ctx, backend);
                }
                st = self.lock();
                continue;
            }
            if !st.paused {
                let resuming = st.resume_pc[i].take() == Some(ctx.pc);
                let hit =
                    if resuming { None } else { st.breakpoints.as_ref().and_then(|t| t(ctx)) };
                if let Some(breakpoint) = hit {
                    st.paused = true;
                    st.resume_pc[i] = Some(ctx.pc);
                    st.hit.get_or_insert(WorkerBreak {
                        thread_id: ctx.thread_id,
                        pc: ctx.pc,
                        breakpoint,
                    });
                    self.changed.notify_all();
                    continue;
                }
                Self::set_running(&mut st.workers[i]);
                return true;
            }
            if st.permits[i] > 0 {
                st.permits[i] -= 1;
                st.resume_pc[i] = None;
                Self::set_running(&mut st.workers[i]);
                self.changed.notify_all();
                return true;
            }
            if st.workers[i].state != WorkerState::Paused {
                Self::stopped(&mut st.workers[i], ctx, WorkerState::Paused);
                self.changed.notify_all();
            }
            st = self.changed.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Called by a worker about to wait at the HATMS/HATME barrier.
    ///
    /// Stepping ends here: a worker stepped into a barrier stops after it
    /// (if the region is still paused then), whatever steps were left.
    pub(crate) fn at_barrier(&self, ctx: &ExecutionContext, name: &'static str) {
        let Some(i) = (ctx.thread_id as usize).checked_sub(1) else { return };
        let mut st = self.lock();
        if i < st.workers.len() {
            st.permits[i] = 0;
            Self::stopped(&mut st.workers[i], ctx, WorkerState::AtBarrier(name));
            self.changed.notify_all();
        }
    }

    /// Called by a worker leaving the region (HMERGE, halt, error).
    pub(crate) fn finished(&self, ctx: &ExecutionContext, state: WorkerState) {
        let Some(i) = (ctx.thread_id as usize).checked_sub(1) else { return };
        let mut st = self.lock();
        if let Some(worker) = st.workers.get_mut(i) {
            Self::stopped(worker, ctx, state);
            self.changed.notify_all();
        }
    }

    fn set_running(worker: &mut WorkerStatus) {
        worker.state = WorkerState::Running;
        worker.snapshot = None;
    }

    fn stopped(worker: &mut WorkerStatus, ctx: &ExecutionContext, state: WorkerState) {
        worker.pc = ctx.pc;
        worker.cycles = ctx.cycle_count;
        worker.state = state;
        worker.snapshot = Some(Arc::new(ctx.clone()));
        worker.version += 1;
    }
}
