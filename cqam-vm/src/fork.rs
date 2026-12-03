//! Thread lifecycle coordinator for HFORK/HMERGE parallelism.
//!
//! `ForkManager` spawns Rust threads at HFORK and joins them at HMERGE,
//! enforcing a configurable nesting-depth limit to prevent exponential
//! thread growth. It is intentionally not `Clone` because it owns
//! `JoinHandle` values.

use crate::context::ExecutionContext;
use crate::executor::run_program;
use crate::monitor::SpmdMonitor;
use crate::thread_pool::{SharedMemory, ThreadBarrier};
use cqam_core::error::CqamError;
use cqam_core::quantum_backend::QuantumBackend;
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Maximum fork nesting depth. Prevents exponential thread spawning.
pub const DEFAULT_MAX_FORK_DEPTH: u8 = 4;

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
/// Each fork thread creates its own ForkManager with incremented depth.
pub struct ForkManager {
    /// Currently active fork threads awaiting HMERGE.
    pub(crate) active_forks: Vec<JoinHandle<Result<ExecutionContext, CqamError>>>,

    /// Completed fork contexts collected after HMERGE join.
    pub completed_forks: Vec<ExecutionContext>,

    /// Current fork nesting depth. Top-level is 0.
    depth: u8,

    /// Maximum allowed fork nesting depth.
    max_depth: u8,

    /// Shared memory for the current HFORK/HMERGE block.
    shared_mem: Option<Arc<SharedMemory>>,

    /// Thread barrier for HATMS/HATME synchronization.
    barrier: Option<Arc<ThreadBarrier>>,

    /// Whether HFORK gives the region a [`SpmdMonitor`] (debuggers).
    monitoring: bool,

    /// The current region's monitor (thread 0), or the one this worker
    /// reports to.
    monitor: Option<Arc<SpmdMonitor>>,
}

impl ForkManager {
    /// Create a new top-level ForkManager with default depth limit.
    pub fn new() -> Self {
        Self {
            active_forks: Vec::new(),
            completed_forks: Vec::new(),
            depth: 0,
            max_depth: DEFAULT_MAX_FORK_DEPTH,
            shared_mem: None,
            barrier: None,
            monitoring: false,
            monitor: None,
        }
    }

    /// Create a ForkManager for a nested fork context.
    ///
    /// Used inside the fork thread's execution loop.
    pub fn nested(parent_depth: u8, max_depth: u8) -> Self {
        Self {
            active_forks: Vec::new(),
            completed_forks: Vec::new(),
            depth: parent_depth.saturating_add(1),
            max_depth,
            shared_mem: None,
            barrier: None,
            monitoring: false,
            monitor: None,
        }
    }

    /// Check whether another fork can be spawned (depth < max_depth).
    pub fn can_fork(&self) -> bool {
        self.depth < self.max_depth
    }

    /// Current nesting depth.
    pub fn depth(&self) -> u8 {
        self.depth
    }

    /// Maximum allowed depth.
    pub fn max_depth(&self) -> u8 {
        self.max_depth
    }

    /// Spawn a fork thread running the given context to completion.
    ///
    /// The context and a clone of the backend are moved into the spawned thread.
    /// The thread creates its own nested ForkManager and calls `run_program`.
    pub fn spawn_fork<B: QuantumBackend + Clone + Send + 'static>(
        &mut self,
        fork_ctx: ExecutionContext,
        mut backend: B,
    ) -> Result<(), CqamError> {
        if !self.can_fork() {
            return Err(CqamError::ForkError(format!(
                "Fork depth limit exceeded (max: {})",
                self.max_depth
            )));
        }

        let depth = self.depth;
        let max_depth = self.max_depth;

        let handle = thread::Builder::new()
            .name(format!("cqam-fork-d{}", depth + 1))
            .spawn(move || {
                let mut ctx = fork_ctx;
                let mut fm = ForkManager::nested(depth, max_depth);
                run_program(&mut ctx, &mut fm, &mut backend)?;
                Ok(ctx)
            })
            .map_err(CqamError::IoError)?;

        self.active_forks.push(handle);
        Ok(())
    }

    /// Join all active fork threads and collect their final contexts.
    ///
    /// On success, moves all results into `self.completed_forks`.
    /// On first error, remaining threads are still joined to avoid leaks.
    pub fn join_all(&mut self) -> Result<(), CqamError> {
        let handles: Vec<_> = std::mem::take(&mut self.active_forks);
        let mut first_error: Option<CqamError> = None;

        for handle in handles {
            match handle.join() {
                Ok(Ok(ctx)) => {
                    if first_error.is_none() {
                        self.completed_forks.push(ctx);
                    }
                }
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

    /// Get a reference to the barrier.
    pub fn get_barrier(&self) -> Option<&Arc<ThreadBarrier>> {
        self.barrier.as_ref()
    }
}

impl Drop for ForkManager {
    /// Workers of an HFORK region that never reached HMERGE (the program
    /// halted or failed first) would otherwise be left running or blocked
    /// at a barrier. Only HFORK workers can be cancelled; threads from
    /// `spawn_fork` are detached as before.
    fn drop(&mut self) {
        if self.barrier.is_some() && !self.active_forks.is_empty() {
            self.cancel();
        }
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
