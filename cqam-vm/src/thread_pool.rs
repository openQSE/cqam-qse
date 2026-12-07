//! Shared state types for HFORK/HMERGE parallel execution.
//!
//! Two abstractions support multi-threaded execution (quantum registers are
//! thread-local, so there is no shared quantum state):
//!
//! - [`SharedMemory`]: snapshot-commit model for `.shared` classical memory.
//! - [`ThreadBarrier`]: reusable barrier for HATMS/HATME synchronization.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, RwLock};

use crate::sync;

// =============================================================================
// SharedMemory
// =============================================================================

/// Configuration for the shared memory region.
#[derive(Debug, Clone)]
pub struct SharedRegionConfig {
    /// Base address in CMEM.
    pub base: u16,
    /// Size in cells.
    pub size: u16,
}

/// Shared memory region with snapshot-commit consistency.
///
/// Writes only permitted inside HATMS/HATME atomic sections.
/// Reads outside atomic sections return the last-committed snapshot.
pub struct SharedMemory {
    /// Live data (written during atomic sections).
    data: RwLock<Vec<i64>>,
    /// Region bounds.
    config: SharedRegionConfig,
    /// Snapshot from most recent HATME (or HFORK for initial).
    snapshot: RwLock<Vec<i64>>,
}

impl SharedMemory {
    pub fn new(config: SharedRegionConfig, initial_data: &[i64]) -> Self {
        let data = initial_data.to_vec();
        let snapshot = data.clone();
        Self { data: RwLock::new(data), config, snapshot: RwLock::new(snapshot) }
    }

    /// Check if an address falls within the shared region.
    pub fn contains(&self, addr: u16) -> bool {
        addr >= self.config.base && addr < self.config.base + self.config.size
    }

    /// Read a cell. Uses snapshot outside atomic sections, live data inside.
    pub fn read(&self, addr: u16, in_atomic: bool) -> Option<i64> {
        let offset = self.addr_to_offset(addr)?;
        if in_atomic {
            Some(sync::read(&self.data)[offset])
        } else {
            Some(sync::read(&self.snapshot)[offset])
        }
    }

    /// Write a cell. Only valid inside atomic sections.
    /// Returns `None` if the address is outside the shared region.
    pub fn write(&self, addr: u16, value: i64) -> Option<()> {
        let offset = self.addr_to_offset(addr)?;
        sync::write(&self.data)[offset] = value;
        Some(())
    }

    /// Commit current data as the new snapshot (called at HATME).
    pub fn commit_snapshot(&self) {
        let data = sync::read(&self.data);
        sync::write(&self.snapshot).copy_from_slice(&data);
    }

    /// Copy final shared state back into a CMEM slice (at HMERGE).
    pub fn write_back(&self, cmem: &mut cqam_core::memory::CMem) {
        let data = sync::read(&self.data);
        for (i, &val) in data.iter().enumerate() {
            let addr = self.config.base.wrapping_add(i as u16);
            cmem.store(addr, val);
        }
    }

    /// Get the region config.
    pub fn config(&self) -> &SharedRegionConfig {
        &self.config
    }

    fn addr_to_offset(&self, addr: u16) -> Option<usize> {
        if addr >= self.config.base && addr < self.config.base + self.config.size {
            Some((addr - self.config.base) as usize)
        } else {
            None
        }
    }
}

// =============================================================================
// ThreadBarrier
// =============================================================================

/// Result of arriving at a barrier.
pub struct BarrierWaitResult {
    /// True if this thread was elected to execute the atomic section.
    pub is_leader: bool,
}

/// Reusable barrier for HATMS/HATME synchronization, and the turns of the
/// atomic section between them.
///
/// All N threads must arrive before any can proceed. Between the barriers
/// of HATMS and HATME, the threads take turns in thread-ID order
/// ([`ThreadBarrier::wait_turn`], [`ThreadBarrier::end_turn`]). If a thread leaves the
/// parallel region early (error, halt, cancellation) the barrier is
/// *broken*: every current and future wait fails with the reason instead of
/// blocking forever.
pub struct ThreadBarrier {
    inner: Mutex<BarrierState>,
    cvar: Condvar,
    thread_count: u16,
    /// Set by [`ThreadBarrier::cancel`]: workers stop at their next instruction.
    cancelled: AtomicBool,
}

struct BarrierState {
    arrived: u16,
    generation: u64,
    /// The lowest thread ID to arrive during the current gathering phase.
    elected: Option<u16>,
    /// The resolved leader ID, set by the last arriver for woken threads.
    /// Each generation writes this before notify_all, and woken threads
    /// read it before any new generation can overwrite `elected`.
    resolved_leader: u16,
    /// Why the barrier can no longer complete, once a thread has left.
    broken: Option<String>,
    /// The thread whose turn it is in the atomic section.
    turn: u16,
}

impl ThreadBarrier {
    pub fn new(thread_count: u16) -> Self {
        Self {
            inner: Mutex::new(BarrierState {
                arrived: 0,
                generation: 0,
                elected: None,
                resolved_leader: 0,
                broken: None,
                turn: 0,
            }),
            cvar: Condvar::new(),
            thread_count,
            cancelled: AtomicBool::new(false),
        }
    }

    /// Mark the barrier as unable to complete because a thread left the
    /// parallel region, waking every waiting thread. The first reason wins.
    pub fn break_with(&self, reason: String) {
        let mut state = sync::lock(&self.inner);
        state.broken.get_or_insert(reason);
        self.cvar.notify_all();
    }

    /// Cancel the parallel region: break the barrier and ask every worker to
    /// stop before its next instruction.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.break_with("parallel region cancelled".to_string());
    }

    /// Whether [`ThreadBarrier::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// How many threads are waiting at the barrier now. A thread that finds
    /// `thread_count - 1` waiting will not block: it completes the barrier.
    pub fn arrived(&self) -> u16 {
        sync::lock(&self.inner).arrived
    }

    /// Whether a thread left the region, so the barrier can never complete
    /// (waiting fails at once).
    pub fn is_broken(&self) -> bool {
        sync::lock(&self.inner).broken.is_some()
    }

    /// Number of threads that take part.
    pub fn thread_count(&self) -> u16 {
        self.thread_count
    }

    /// Wait for `thread_id`'s turn in the atomic section: the threads take
    /// turns in thread-ID order, from thread 0. Fails with the reason if the
    /// barrier is broken.
    pub fn wait_turn(&self, thread_id: u16) -> Result<(), String> {
        let mut state = sync::lock(&self.inner);
        loop {
            if let Some(reason) = &state.broken {
                return Err(reason.clone());
            }
            if state.turn == thread_id {
                return Ok(());
            }
            state = sync::wait(&self.cvar, state);
        }
    }

    /// End `thread_id`'s turn: the next thread's begins. Returns whether it
    /// was the last thread's; the turns then start again from thread 0, for
    /// the next atomic section.
    pub fn end_turn(&self, thread_id: u16) -> bool {
        let mut state = sync::lock(&self.inner);
        debug_assert_eq!(state.turn, thread_id, "a thread ended another's turn");
        state.turn += 1;
        let last = state.turn >= self.thread_count;
        if last {
            state.turn = 0;
        }
        self.cvar.notify_all();
        last
    }

    /// Wait at the barrier. Returns whether this thread is the elected leader.
    ///
    /// The thread with the lowest ID is elected leader, whatever the order
    /// of arrival: every thread takes part, so it is thread 0. All threads
    /// block until the last thread arrives. Each thread then checks whether
    /// it was the elected leader. Fails with the reason if the barrier is
    /// broken.
    pub fn wait(&self, thread_id: u16) -> Result<BarrierWaitResult, String> {
        let mut state = sync::lock(&self.inner);
        if let Some(reason) = &state.broken {
            return Err(reason.clone());
        }
        let my_generation = state.generation;

        state.arrived += 1;
        state.elected = Some(state.elected.map_or(thread_id, |tid| tid.min(thread_id)));

        if state.arrived == self.thread_count {
            // Last to arrive: resolve leader, reset for next generation
            let elected = state.elected.take().unwrap();
            state.resolved_leader = elected;
            state.arrived = 0;
            state.generation += 1;
            self.cvar.notify_all();
            Ok(BarrierWaitResult { is_leader: thread_id == elected })
        } else {
            // Wait for all threads
            while state.generation == my_generation {
                if let Some(reason) = &state.broken {
                    return Err(reason.clone());
                }
                state = sync::wait(&self.cvar, state);
            }
            // Read the resolved leader (safe: set before generation changed)
            Ok(BarrierWaitResult { is_leader: thread_id == state.resolved_leader })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Poison `lock`'s data: a thread panics holding it.
    fn poison(lock: impl FnOnce() + Send) {
        std::thread::scope(|scope| assert!(scope.spawn(lock).join().is_err()));
    }

    #[test]
    fn threads_take_turns_in_id_order() {
        let barrier = ThreadBarrier::new(3);
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for tid in [2, 0, 1] {
                let (barrier, order) = (&barrier, &order);
                scope.spawn(move || {
                    barrier.wait_turn(tid).unwrap();
                    sync::lock(order).push(tid);
                    let last = barrier.end_turn(tid);
                    assert_eq!(last, tid == 2);
                });
            }
        });
        assert_eq!(*sync::lock(&order), [0, 1, 2]);
        // The next section starts again from thread 0.
        barrier.wait_turn(0).unwrap();
        // A broken barrier wakes a thread waiting for its turn.
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| barrier.wait_turn(1));
            barrier.break_with("thread 0 failed".into());
            assert_eq!(waiting.join().unwrap(), Err("thread 0 failed".to_string()));
        });
    }

    #[test]
    fn a_poisoned_barrier_still_works() {
        let barrier = ThreadBarrier::new(1);
        poison(|| {
            let _state = barrier.inner.lock();
            panic!("poisoning the barrier");
        });
        assert!(barrier.inner.is_poisoned());
        assert!(barrier.wait(0).unwrap().is_leader);
        barrier.break_with("left".to_string());
        assert_eq!(barrier.wait(0).err().as_deref(), Some("left"));
    }

    #[test]
    fn the_lowest_thread_leads_whoever_arrives_first() {
        let barrier = ThreadBarrier::new(3);
        let waiting = |n| {
            while barrier.arrived() < n {
                std::thread::yield_now();
            }
        };
        std::thread::scope(|scope| {
            let two = scope.spawn(|| barrier.wait(2).unwrap().is_leader);
            waiting(1);
            let one = scope.spawn(|| barrier.wait(1).unwrap().is_leader);
            waiting(2);
            assert!(barrier.wait(0).unwrap().is_leader, "thread 0 arrived last");
            assert!(!one.join().unwrap() && !two.join().unwrap());
        });
    }

    #[test]
    fn poisoned_shared_memory_still_works() {
        let shared = SharedMemory::new(SharedRegionConfig { base: 10, size: 2 }, &[1, 2]);
        poison(|| {
            let _data = shared.data.write();
            let _snapshot = shared.snapshot.write();
            panic!("poisoning shared memory");
        });
        assert!(shared.data.is_poisoned() && shared.snapshot.is_poisoned());
        shared.write(11, 5);
        assert_eq!(shared.read(11, true), Some(5));
        shared.commit_snapshot();
        assert_eq!(shared.read(11, false), Some(5));
    }
}
