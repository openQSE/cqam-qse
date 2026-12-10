//! Thread lifecycle coordinator for HFORK/HMERGE parallelism.
//!
//! `ForkManager` spawns Rust threads at HFORK and joins them at HMERGE.
//! Regions do not nest (HFORK in one is an error), so a region's workers
//! fork no threads of their own. It is intentionally not `Clone` because
//! it owns `JoinHandle` values.

use crate::context::ExecutionContext;
use crate::ecall::RegionOutput;
use crate::monitor::SpmdMonitor;
use crate::thread_pool::{SharedMemory, ThreadBarrier};
use cqam_core::error::CqamError;
use std::sync::Arc;
use std::thread::JoinHandle;

/// Error message of a worker stopped by [`ForkManager::cancel`].
pub(crate) const WORKER_CANCELLED: &str = "parallel region cancelled";

/// The message a thread panicked with, from its panic payload.
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        msg.to_string()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "(no message)".to_string()
    }
}

/// Manages the lifecycle of forked execution threads.
///
/// Created by the runner at the top level. Passed by mutable reference
/// through the execution chain: runner -> executor -> hybrid.
///
/// Each HFORK worker has one of its own, which holds the region's shared
/// memory, barrier and monitor.
pub struct ForkManager {
    /// Currently active fork threads awaiting HMERGE.
    pub(crate) active_forks: Vec<JoinHandle<Result<ExecutionContext, CqamError>>>,

    /// Completed fork contexts collected after HMERGE join.
    pub completed_forks: Vec<ExecutionContext>,

    /// Shared memory for the current HFORK/HMERGE block.
    shared_mem: Option<Arc<SharedMemory>>,

    /// Thread barrier for HATMS/HATME synchronization.
    barrier: Option<Arc<ThreadBarrier>>,

    /// Whether HFORK gives the region a [`SpmdMonitor`] (debuggers).
    monitoring: bool,

    /// The current region's monitor (thread 0), or the one this worker
    /// reports to.
    monitor: Option<Arc<SpmdMonitor>>,

    /// The current region's output, held back until the region ends
    /// (thread 0's manager only).
    output: Option<RegionOutput>,
}

impl ForkManager {
    /// Create a ForkManager with no region.
    pub fn new() -> Self {
        Self {
            active_forks: Vec::new(),
            completed_forks: Vec::new(),
            shared_mem: None,
            barrier: None,
            monitoring: false,
            monitor: None,
            output: None,
        }
    }

    /// Join all active fork threads, moving the final context of each that
    /// finished into `self.completed_forks`, whatever the others did: a
    /// worker halted by a trap is reported even when another failed.
    ///
    /// # Errors
    ///
    /// The first failed worker's error, after every thread is joined.
    pub fn join_all(&mut self) -> Result<(), CqamError> {
        let handles: Vec<_> = std::mem::take(&mut self.active_forks);
        let mut first_error: Option<CqamError> = None;

        for handle in handles {
            match handle.join() {
                Ok(Ok(ctx)) => self.completed_forks.push(ctx),
                Ok(Err(e)) => {
                    if first_error.is_none() {
                        first_error = Some(match e {
                            // Kept as is, so front ends can report it as a
                            // cycle limit rather than as a failure.
                            e @ CqamError::CycleLimitExceeded { .. } => e,
                            e => CqamError::ForkError(format!("Fork thread returned error: {}", e)),
                        });
                    }
                }
                Err(panic) => {
                    if first_error.is_none() {
                        first_error = Some(CqamError::ForkError(format!(
                            "Fork thread panicked: {}",
                            panic_message(&*panic)
                        )));
                    }
                }
            }
        }

        match first_error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Cancel the current parallel region (if any) and wait for its worker
    /// threads to exit. Workers stop before their next instruction, or
    /// wake from a barrier wait, and return an error that is discarded.
    /// What the threads printed is written, in thread order.
    ///
    /// Front ends call this to abandon a run in the middle of HFORK..HMERGE
    /// (the debugger's restart); dropping the manager does it too.
    pub fn cancel(&mut self) {
        let _ = self.abort();
    }

    /// Like [`cancel`](Self::cancel), but returns the errors workers had
    /// stopped with before the cancellation, in thread order. When thread 0
    /// fails at a barrier because a worker left the region, this is the
    /// worker's own error (e.g. `CycleLimitExceeded`), the root cause.
    pub fn abort(&mut self) -> Vec<CqamError> {
        if let Some(barrier) = &self.barrier {
            barrier.cancel();
        }
        if let Some(monitor) = self.monitor.take() {
            monitor.cancel();
        }
        let mut errors = Vec::new();
        for handle in self.active_forks.drain(..) {
            match handle.join() {
                Ok(Err(CqamError::ForkError(msg))) if msg == WORKER_CANCELLED => {}
                Ok(Err(e)) => errors.push(e),
                Ok(Ok(_)) => {}
                Err(panic) => errors.push(CqamError::ForkError(format!(
                    "Fork thread panicked: {}",
                    panic_message(&*panic)
                ))),
            }
        }
        self.shared_mem = None;
        self.barrier = None;
        self.write_output();
        errors
    }

    /// Number of currently active (unjoined) fork threads.
    pub fn active_count(&self) -> usize {
        self.active_forks.len()
    }

    /// Drain and return all completed fork contexts.
    pub fn take_completed(&mut self) -> Vec<ExecutionContext> {
        std::mem::take(&mut self.completed_forks)
    }

    /// Store shared resources for thread 0 during an HFORK/HMERGE block.
    pub fn set_shared_resources(&mut self, mem: Arc<SharedMemory>, barrier: Arc<ThreadBarrier>) {
        self.shared_mem = Some(mem);
        self.barrier = Some(barrier);
    }

    /// Take the shared memory (consumes the stored reference).
    pub fn take_shared_mem(&mut self) -> Option<Arc<SharedMemory>> {
        self.shared_mem.take()
    }

    /// Get a reference to the shared memory (non-consuming).
    pub fn get_shared_mem(&self) -> Option<&Arc<SharedMemory>> {
        self.shared_mem.as_ref()
    }

    /// Give each HFORK region an [`SpmdMonitor`]: workers then report their
    /// state, stop when the region is paused (they start paused), and check
    /// breakpoints. Off by default; for debuggers.
    pub fn set_monitoring(&mut self, on: bool) {
        self.monitoring = on;
    }

    /// Whether monitoring is on.
    pub fn monitoring(&self) -> bool {
        self.monitoring
    }

    /// The current parallel region's monitor, if monitoring is on.
    pub fn monitor(&self) -> Option<&Arc<SpmdMonitor>> {
        self.monitor.as_ref()
    }

    pub(crate) fn set_monitor(&mut self, monitor: Option<Arc<SpmdMonitor>>) {
        self.monitor = monitor;
    }

    /// Whether every worker thread of the current region has exited, so
    /// joining them (HMERGE) will not block.
    pub fn workers_finished(&self) -> bool {
        self.active_forks.iter().all(|h| h.is_finished())
    }

    pub(crate) fn set_output(&mut self, output: RegionOutput) {
        self.output = Some(output);
    }

    /// Write what the current region's threads printed, in thread order,
    /// once their workers are joined.
    pub(crate) fn write_output(&mut self) {
        if let Some(output) = self.output.take() {
            output.write();
        }
    }

    /// Get a reference to the barrier.
    pub fn get_barrier(&self) -> Option<&Arc<ThreadBarrier>> {
        self.barrier.as_ref()
    }
}

impl Drop for ForkManager {
    /// Workers of an HFORK region that never reached HMERGE (the program
    /// halted or failed first) would otherwise be left running or blocked
    /// at a barrier, and what the region printed would be lost.
    fn drop(&mut self) {
        if self.barrier.is_some() && !self.active_forks.is_empty() {
            self.cancel();
        }
        self.write_output();
    }
}

impl Default for ForkManager {
    fn default() -> Self {
        Self::new()
    }
}

// Compile-time assertions: ExecutionContext and CqamError must be Send.
const _: () = {
    #[allow(dead_code)]
    fn assert_send<T: Send>() {}
    fn _assert_bounds() {
        assert_send::<ExecutionContext>();
        assert_send::<CqamError>();
    }
};
