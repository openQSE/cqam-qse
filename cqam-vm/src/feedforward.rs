//! Feedforward latency: the time a controller takes to act on a mid-circuit
//! outcome.
//!
//! A reaction is a use of an outcome that the controller must carry out
//! while the circuit runs: a branch on it, or a quantum instruction that
//! takes it as an operand ([`UseKind::Branch`](crate::tags::UseKind::Branch),
//! [`UseKind::Quantum`](crate::tags::UseKind::Quantum)). Its outcome is ready
//! [`QuantumBackend::feedforward_latency`] after its readout ended, on the
//! backend's clock ([`QuantumBackend::clock`]); a reaction before then
//! stalls, and the backend lets every live register idle for the rest of
//! the latency ([`QuantumBackend::wait`]). Gates that run between the
//! readout and the reaction overlap the latency.
//!
//! The reaction depth is the longest chain of reactions each of which
//! waits on an outcome measured after the one before: a measurement is
//! taken to depend on every reaction before it, which is conservative.

use std::collections::BTreeMap;

use cqam_core::error::CqamError;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::tag::MeasTag;

use crate::context::ExecutionContext;

/// The measurements a reaction may wait on, kept per thread: at most this
/// many, the oldest dropped first. A reaction to a dropped one does not
/// stall (its latency has long passed) and counts from depth 0.
const REMEMBERED: usize = 4096;

/// A thread's feedforward state: when each recent outcome was read out,
/// the reaction depth reached, and the counts for the gap report.
#[derive(Debug, Clone, Default)]
pub struct Feedforward {
    /// Each recent measurement's cycle: its readout's end on the backend's
    /// clock, and the reaction depth before it.
    measured: BTreeMap<usize, (f64, u32)>,
    /// The deepest reaction chain so far, which later measurements extend.
    depth: u32,
    /// The counts for the gap report.
    pub stats: FeedforwardStats,
}

impl Feedforward {
    /// The state a worker thread starts with at HFORK: thread 0's outcomes
    /// and depth, no counts.
    pub fn for_worker(&self) -> Self {
        Self { measured: self.measured.clone(), depth: self.depth, stats: Default::default() }
    }

    /// Join a worker's state at HMERGE.
    pub fn join(&mut self, worker: &Feedforward) {
        self.depth = self.depth.max(worker.depth);
        self.stats.add(&worker.stats);
    }
}

/// A thread's reactions to mid-circuit outcomes, and the stalls they took.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeedforwardStats {
    /// Reactions: branches on outcomes, and quantum operands from them.
    pub reactions: u64,
    /// Those that waited for their outcome.
    pub stalls: u64,
    /// Seconds spent waiting.
    pub stalled: f64,
    /// The probability that no register suffered a quantum jump while
    /// waiting (the product of the waits' factors).
    pub stall_success: f64,
    /// The longest chain of dependent reactions.
    pub depth: u32,
    /// The latency the reactions waited for (the last one's).
    pub latency: f64,
}

impl Default for FeedforwardStats {
    fn default() -> Self {
        Self { reactions: 0, stalls: 0, stalled: 0.0, stall_success: 1.0, depth: 0, latency: 0.0 }
    }
}

impl FeedforwardStats {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &FeedforwardStats) {
        self.reactions += other.reactions;
        self.stalls += other.stalls;
        self.stalled += other.stalled;
        self.stall_success *= other.stall_success;
        self.depth = self.depth.max(other.depth);
        if other.reactions > 0 {
            self.latency = other.latency;
        }
    }
}

/// Record that the outcome measured at `cycle` was read out at `time` on
/// the backend's clock.
pub fn measured(ctx: &mut ExecutionContext, cycle: usize, time: f64) {
    let ff = &mut ctx.feedforward;
    ff.measured.insert(cycle, (time, ff.depth));
    if ff.measured.len() > REMEMBERED {
        ff.measured.pop_first();
    }
}

/// A reaction to a value tagged `tag`: wait, if its youngest outcome is
/// not ready yet, and count it.
pub fn react<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    tag: MeasTag,
) -> Result<(), CqamError> {
    let Some(cycle) = tag.latest() else { return Ok(()) };
    let latency = backend.feedforward_latency();
    let ff = &mut ctx.feedforward;
    let (ready, depth) = match ff.measured.get(&cycle) {
        Some(&(time, depth)) => (time + latency, depth),
        None => (f64::NEG_INFINITY, 0),
    };
    let wait = ready - backend.clock();
    ff.stats.reactions += 1;
    ff.stats.latency = latency;
    if wait > 0.0 {
        ff.stats.stall_success *= backend.wait(wait)?;
        ff.stats.stalls += 1;
        ff.stats.stalled += wait;
    }
    ff.depth = ff.depth.max(depth + 1);
    ff.stats.depth = ff.stats.depth.max(depth + 1);
    Ok(())
}
