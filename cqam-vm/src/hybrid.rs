//! Hybrid operation handlers (HFORK, HMERGE, JMPF, HREDUCE, HATMS, HATME).
//!
//! Provides fork/merge parallelism and reduction operations that bridge
//! quantum measurement results into classical register values.

use crate::context::ExecutionContext;
use crate::fork::ForkManager;
use crate::qop::cmem_addr;
use crate::thread_pool::{SharedMemory, SharedRegionConfig, ThreadBarrier};
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, ReduceFn};
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::register::{DeviceDist, HybridValue};
use cqam_sim::par::ordered_sum;
use rayon::prelude::*;
use std::sync::Arc;

use cqam_sim::constants::PAR_THRESHOLD;

/// Execute a hybrid instruction with fork/merge support.
///
/// Returns `Ok(true)` if a jump was taken (JmpF with condition true), in which
/// case the caller should NOT advance the PC. Returns `Ok(false)` otherwise.
/// Returns `Err(CqamError)` on runtime errors (unknown reduce function, type mismatch).
pub fn execute_hybrid<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    instr: &Instruction,
    fork_mgr: &mut ForkManager,
    backend: &mut B,
) -> Result<bool, CqamError> {
    match instr {
        Instruction::HFork => {
            // Validate: not already forked
            if ctx.psw.forked {
                return Err(CqamError::ForkError("nested HFORK is not allowed".to_string()));
            }

            // Quantum registers are thread-local in a parallel region: none
            // may be live when it starts (whatever the thread count, so a
            // program valid with 1 thread stays valid with N).
            if let Some(q) = live_qreg(ctx) {
                return Err(CqamError::ForkError(format!(
                    "HFORK: Q{} is live; observe it (QOBSERVE) before the parallel region \
                     (quantum registers are thread-local between HFORK and HMERGE)",
                    q
                )));
            }

            let n = ctx.thread_count;

            if n <= 1 {
                // Single-threaded: just set flags, no actual threading
                ctx.psw.hf = true;
                ctx.psw.forked = true;
                ctx.psw.merged = false;
                return Ok(false);
            }

            // 1. Create SharedMemory from .shared CMEM region
            let shared_mem = if let Some((base, size)) = ctx.shared_region {
                let initial: Vec<i64> = (0..size).map(|i| ctx.cmem.load(base + i)).collect();
                Arc::new(SharedMemory::new(SharedRegionConfig { base, size }, &initial))
            } else {
                Arc::new(SharedMemory::new(SharedRegionConfig { base: 0, size: 0 }, &[]))
            };

            // 2. Create barrier
            let barrier = Arc::new(ThreadBarrier::new(n));

            // 3. Spawn N-1 worker threads
            let fork_pc = ctx.pc + 1;
            // Debuggers watch and pause the workers (they start paused).
            let monitor = fork_mgr
                .monitoring()
                .then(|| Arc::new(crate::monitor::SpmdMonitor::new(n, fork_pc, ctx.cycle_count)));

            for tid in 1..n {
                let mut worker_ctx = ctx.clone();
                worker_ctx.pc = fork_pc;
                worker_ctx.thread_id = tid;
                worker_ctx.psw.hf = true;
                worker_ctx.psw.forked = true;
                worker_ctx.psw.merged = false;
                worker_ctx.skip_to_hatme = false;
                // Quantum state is thread-local: a worker starts with no Q
                // registers (none are live at HFORK) and an empty QMEM.
                // Copying thread 0's QMEM would clone its stored states.
                worker_ctx.qregs = Default::default();
                worker_ctx.qmem = Default::default();
                // Workers get a reference to shared memory for load/store interception
                worker_ctx.shared_memory = Some(Arc::clone(&shared_mem));

                // Traps recorded before the fork belong to thread 0.
                worker_ctx.unhandled_traps.clear();

                let sm = Arc::clone(&shared_mem);
                let b = Arc::clone(&barrier);
                let exit_barrier = Arc::clone(&barrier);
                let depth = fork_mgr.depth();
                let max_depth = fork_mgr.max_depth();
                // Each thread draws its own random numbers (measurements,
                // noise trajectories); a plain clone would replay thread 0's.
                let mut worker_backend = backend.clone();
                worker_backend.fork_rng(tid);
                let worker_monitor = monitor.clone();

                let handle = std::thread::Builder::new()
                    .name(format!("cqam-spmd-t{}", tid))
                    .spawn(move || {
                        let mut fm = ForkManager::nested(depth, max_depth);
                        fm.set_shared_resources(sm, b);
                        fm.set_monitor(worker_monitor.clone());
                        // A panic must not skip the exit below: the barrier
                        // would stay whole and the other threads would wait
                        // at HATMS/HATME forever. It fails the thread instead.
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            run_spmd_thread(&mut worker_ctx, &mut fm, &mut worker_backend)
                        }))
                        .unwrap_or_else(|payload| {
                            Err(CqamError::ForkError(format!(
                                "thread {} panicked: {}",
                                tid,
                                crate::fork::panic_message(&*payload)
                            )))
                        });
                        if let Some(m) = &worker_monitor {
                            use crate::monitor::WorkerState;
                            let state = match &result {
                                Err(e) => WorkerState::Failed(e.to_string()),
                                Ok(()) if worker_ctx.psw.merged => WorkerState::Finished,
                                Ok(()) => WorkerState::Halted,
                            };
                            m.finished(&worker_ctx, state);
                        }
                        if !worker_ctx.psw.merged {
                            // Leaving before HMERGE: threads waiting at
                            // HATMS/HATME would otherwise wait forever.
                            exit_barrier.break_with(early_exit_reason(&worker_ctx, &result));
                        }
                        result?;
                        Ok(worker_ctx)
                    })
                    .map_err(CqamError::IoError)?;

                fork_mgr.active_forks.push(handle);
            }

            // 4. Configure thread 0
            backend.fork_rng(0);
            ctx.thread_id = 0;
            ctx.psw.hf = true;
            ctx.psw.forked = true;
            ctx.psw.merged = false;
            ctx.skip_to_hatme = false;
            ctx.shared_memory = Some(Arc::clone(&shared_mem));

            fork_mgr.set_shared_resources(Arc::clone(&shared_mem), Arc::clone(&barrier));
            fork_mgr.set_monitor(monitor);

            Ok(false)
        }

        Instruction::HMerge => {
            if !ctx.psw.forked {
                return Err(CqamError::ForkError("HMERGE without prior HFORK".into()));
            }

            // Each thread's quantum state ends with the region: a register
            // left live would be lost, so it is an error.
            if let Some(q) = live_qreg(ctx) {
                return Err(CqamError::ForkError(format!(
                    "HMERGE: thread {} still holds Q{}; observe it (QOBSERVE) before HMERGE",
                    ctx.thread_id, q
                )));
            }
            if ctx.thread_id != 0
                && let Some(addr) = (0..=u8::MAX).find(|&a| ctx.qmem.is_occupied(a))
            {
                return Err(CqamError::ForkError(format!(
                    "HMERGE: thread {} still holds QMEM[{}]; load and observe it before HMERGE",
                    ctx.thread_id, addr
                )));
            }

            // Set merge flags (both leader and workers)
            ctx.psw.hf = true;
            ctx.psw.merged = true;
            ctx.psw.forked = false;
            ctx.in_atomic_section = false;
            ctx.psw.af = false;
            ctx.skip_to_hatme = false;

            if ctx.thread_count <= 1 {
                return Ok(false);
            }

            // A thread past HMERGE never waits at the barrier again, so
            // threads waiting there now or later could never be released.
            if let Some(barrier) = fork_mgr.get_barrier() {
                barrier.break_with(format!(
                    "thread {} reached HMERGE, so the barrier can never complete",
                    ctx.thread_id
                ));
            }

            if ctx.thread_id == 0 {
                // Thread 0: join all workers
                fork_mgr.join_all()?;
                fork_mgr.set_monitor(None);

                // Workers halted by unhandled traps are reported with thread 0's.
                for worker in fork_mgr.take_completed() {
                    ctx.unhandled_traps.extend(worker.unhandled_traps);
                }

                // Write back shared memory to thread 0's CMEM
                if let Some(sm) = fork_mgr.take_shared_mem() {
                    sm.write_back(&mut ctx.cmem);
                }

                // Clear shared memory reference from context
                ctx.shared_memory = None;
            }
            // Workers (thread_id > 0): merged=true causes run_spmd_thread to exit

            Ok(false)
        }

        Instruction::JmpF { flag, target } => {
            let cond = ctx.psw.get_flag(u8::from(*flag));
            ctx.psw.update_from_predicate(cond);

            if cond {
                ctx.jump_to_label(target)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }

        Instruction::JmpFN { flag, target } => {
            let cond = !ctx.psw.get_flag(u8::from(*flag));
            ctx.psw.update_from_predicate(cond);

            if cond {
                ctx.jump_to_label(target)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }

        Instruction::Jgt { target } => {
            // Signed greater-than: ZF=0 AND NF==OF
            let cond = !ctx.psw.zf && (ctx.psw.nf == ctx.psw.of);
            ctx.psw.update_from_predicate(cond);

            if cond {
                ctx.jump_to_label(target)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }

        Instruction::Jle { target } => {
            // Signed less-or-equal: ZF=1 OR NF!=OF
            let cond = ctx.psw.zf || (ctx.psw.nf != ctx.psw.of);
            ctx.psw.update_from_predicate(cond);

            if cond {
                ctx.jump_to_label(target)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }

        Instruction::HReduce { src, dst, func } => {
            // Read in place: a distribution can hold 2^24 entries.
            let hybrid_val = ctx.hregs.get(*src)?;

            macro_rules! hreduce_float_to_int {
                ($val:expr, $name:expr, $body:expr, $ctx:expr, $dst:expr) => {
                    match *$val {
                        HybridValue::Float(x) => {
                            $ctx.iregs.set($dst, ($body)(x))?;
                        }
                        HybridValue::Complex(C64(re, _im)) => {
                            $ctx.iregs.set($dst, ($body)(re))?;
                        }
                        HybridValue::Dist(ref entries) => {
                            let mean: f64 = if entries.len() >= PAR_THRESHOLD {
                                ordered_sum(entries.len(), 0.0, |i| {
                                    let (val, prob) = entries[i];
                                    val as f64 * prob
                                })
                            } else {
                                entries.iter().map(|(val, prob)| *val as f64 * prob).sum()
                            };
                            $ctx.iregs.set($dst, ($body)(mean))?;
                        }
                        HybridValue::Hist(ref hist) => {
                            let entries = hist.to_dist();
                            let mean: f64 =
                                entries.iter().map(|(val, prob)| *val as f64 * prob).sum();
                            $ctx.iregs.set($dst, ($body)(mean))?;
                        }
                        HybridValue::Int(v) => {
                            $ctx.iregs.set($dst, ($body)(v as f64))?;
                        }
                        HybridValue::DeviceDist(ref dist) => {
                            $ctx.iregs.set($dst, ($body)(dist.0.mean()?))?;
                        }
                        _ => {
                            return Err(CqamError::TypeMismatch {
                                instruction: concat!("HREDUCE/", $name).to_string(),
                                detail: format!(
                                    "expected Float, Complex, Dist, or Int, got {:?}",
                                    $val
                                ),
                            });
                        }
                    }
                };
            }

            macro_rules! hreduce_complex_to_float {
                ($val:expr, $name:expr, $body:expr, $ctx:expr, $dst:expr) => {
                    match *$val {
                        HybridValue::Complex(C64(re, im)) => {
                            $ctx.fregs.set($dst, ($body)(re, im))?;
                        }
                        HybridValue::Float(v) => {
                            // Float is a real value — treat as Complex(v, 0.0)
                            $ctx.fregs.set($dst, ($body)(v, 0.0))?;
                        }
                        _ => {
                            return Err(CqamError::TypeMismatch {
                                instruction: concat!("HREDUCE/", $name).to_string(),
                                detail: format!("expected Complex or Float, got {:?}", $val),
                            });
                        }
                    }
                };
            }

            macro_rules! hreduce_dist_to_float {
                ($val:expr, $name:expr, $body:expr, $device:expr, $ctx:expr, $dst:expr) => {
                    match *$val {
                        HybridValue::Dist(ref entries) => {
                            $ctx.fregs.set($dst, ($body)(entries))?;
                        }
                        HybridValue::DeviceDist(ref dist) => {
                            $ctx.fregs.set($dst, ($device)(dist)?)?;
                        }
                        HybridValue::Hist(ref hist) => {
                            let entries = hist.to_dist();
                            $ctx.fregs.set($dst, ($body)(&entries))?;
                        }
                        HybridValue::Int(v) => {
                            $ctx.fregs.set($dst, v as f64)?;
                        }
                        HybridValue::Float(v) => {
                            $ctx.fregs.set($dst, v)?;
                        }
                        _ => {
                            return Err(CqamError::TypeMismatch {
                                instruction: concat!("HREDUCE/", $name).to_string(),
                                detail: format!("expected Dist, Int, or Float, got {:?}", $val),
                            });
                        }
                    }
                };
            }

            macro_rules! hreduce_dist_to_int {
                ($val:expr, $name:expr, $body:expr, $ctx:expr, $dst:expr) => {
                    match *$val {
                        HybridValue::Dist(ref entries) => {
                            $ctx.iregs.set($dst, ($body)(entries))?;
                        }
                        // Mode and argmax: the most probable outcome.
                        HybridValue::DeviceDist(ref dist) => {
                            $ctx.iregs.set($dst, dist.0.mode()? as i64)?;
                        }
                        HybridValue::Hist(ref hist) => {
                            let entries = hist.to_dist();
                            $ctx.iregs.set($dst, ($body)(&entries))?;
                        }
                        HybridValue::Int(v) => {
                            $ctx.iregs.set($dst, v)?;
                        }
                        _ => {
                            return Err(CqamError::TypeMismatch {
                                instruction: concat!("HREDUCE/", $name).to_string(),
                                detail: format!("expected Dist or Int, got {:?}", $val),
                            });
                        }
                    }
                };
            }

            match *func {
                ReduceFn::Round => {
                    hreduce_float_to_int!(hybrid_val, "ROUND", |x: f64| x.round() as i64, ctx, *dst)
                }
                ReduceFn::Floor => {
                    hreduce_float_to_int!(hybrid_val, "FLOOR", |x: f64| x.floor() as i64, ctx, *dst)
                }
                ReduceFn::Ceil => {
                    hreduce_float_to_int!(hybrid_val, "CEIL", |x: f64| x.ceil() as i64, ctx, *dst)
                }
                ReduceFn::Trunc => {
                    hreduce_float_to_int!(hybrid_val, "TRUNC", |x: f64| x.trunc() as i64, ctx, *dst)
                }
                ReduceFn::Abs => {
                    hreduce_float_to_int!(hybrid_val, "ABS", |x: f64| x.abs() as i64, ctx, *dst)
                }
                ReduceFn::Negate => {
                    hreduce_float_to_int!(hybrid_val, "NEGATE", |x: f64| (-x) as i64, ctx, *dst)
                }

                ReduceFn::Magnitude => hreduce_complex_to_float!(
                    hybrid_val,
                    "MAGNITUDE",
                    |re: f64, im: f64| (re * re + im * im).sqrt(),
                    ctx,
                    *dst
                ),
                ReduceFn::Phase => hreduce_complex_to_float!(
                    hybrid_val,
                    "PHASE",
                    |re: f64, im: f64| im.atan2(re),
                    ctx,
                    *dst
                ),
                ReduceFn::Real => {
                    hreduce_complex_to_float!(hybrid_val, "REAL", |re: f64, _im: f64| re, ctx, *dst)
                }
                ReduceFn::Imag => {
                    hreduce_complex_to_float!(hybrid_val, "IMAG", |_re: f64, im: f64| im, ctx, *dst)
                }

                ReduceFn::Mean => hreduce_dist_to_float!(
                    hybrid_val,
                    "MEAN",
                    |e: &[(u64, f64)]| {
                        if e.len() >= PAR_THRESHOLD {
                            ordered_sum(e.len(), 0.0, |i| e[i].0 as f64 * e[i].1)
                        } else {
                            e.iter().map(|(val, prob)| *val as f64 * prob).sum::<f64>()
                        }
                    },
                    |d: &DeviceDist| d.0.mean(),
                    ctx,
                    *dst
                ),

                ReduceFn::Variance => hreduce_dist_to_float!(
                    hybrid_val,
                    "VARIANCE",
                    |e: &[(u64, f64)]| {
                        if e.len() >= PAR_THRESHOLD {
                            let mean = ordered_sum(e.len(), 0.0, |i| e[i].0 as f64 * e[i].1);
                            ordered_sum(e.len(), 0.0, |i| {
                                let d = e[i].0 as f64 - mean;
                                d * d * e[i].1
                            })
                        } else {
                            let mean: f64 = e.iter().map(|(val, prob)| *val as f64 * prob).sum();
                            e.iter()
                                .map(|(val, prob)| {
                                    let d = *val as f64 - mean;
                                    d * d * prob
                                })
                                .sum::<f64>()
                        }
                    },
                    |d: &DeviceDist| d.0.variance(d.0.mean()?),
                    ctx,
                    *dst
                ),

                ReduceFn::Mode => hreduce_dist_to_int!(
                    hybrid_val,
                    "MODE",
                    |e: &[(u64, f64)]| {
                        if e.len() >= PAR_THRESHOLD {
                            e.par_iter()
                                .max_by(|a, b| {
                                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(val, _)| *val as i64)
                                .unwrap_or(0)
                        } else {
                            e.iter()
                                .max_by(|a, b| {
                                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(val, _)| *val as i64)
                                .unwrap_or(0)
                        }
                    },
                    ctx,
                    *dst
                ),

                ReduceFn::Argmax => hreduce_dist_to_int!(
                    hybrid_val,
                    "ARGMAX",
                    |e: &[(u64, f64)]| {
                        if e.len() >= PAR_THRESHOLD {
                            e.par_iter()
                                .max_by(|a, b| {
                                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(val, _)| *val as i64)
                                .unwrap_or(0)
                        } else {
                            e.iter()
                                .max_by(|a, b| {
                                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(val, _)| *val as i64)
                                .unwrap_or(0)
                        }
                    },
                    ctx,
                    *dst
                ),

                ReduceFn::ConjZ => match *hybrid_val {
                    HybridValue::Complex(C64(re, im)) => ctx.zregs.set(*dst, C64(re, -im))?,
                    HybridValue::Float(v) => ctx.zregs.set(*dst, C64(v, 0.0))?,
                    _ => {
                        return Err(CqamError::TypeMismatch {
                            instruction: "HREDUCE/CONJ_Z".to_string(),
                            detail: format!("expected Complex or Float, got {:?}", hybrid_val),
                        });
                    }
                },

                ReduceFn::NegateZ => match *hybrid_val {
                    HybridValue::Complex(C64(re, im)) => ctx.zregs.set(*dst, C64(-re, -im))?,
                    HybridValue::Float(v) => ctx.zregs.set(*dst, C64(-v, 0.0))?,
                    _ => {
                        return Err(CqamError::TypeMismatch {
                            instruction: "HREDUCE/NEGATE_Z".to_string(),
                            detail: format!("expected Complex or Float, got {:?}", hybrid_val),
                        });
                    }
                },

                ReduceFn::Expect => {
                    // Eigenvalues come from CMEM per outcome: read it back.
                    let host = hybrid_val.to_host()?;
                    let hybrid_val = &*host;
                    let entries: Vec<(u64, f64)>;
                    let entries_ref: &[(u64, f64)] = if let HybridValue::Dist(ref e) = *hybrid_val {
                        e
                    } else if let HybridValue::Hist(ref hist) = *hybrid_val {
                        entries = hist.to_dist();
                        &entries
                    } else {
                        return Err(CqamError::TypeMismatch {
                            instruction: "HREDUCE/EXPECT".to_string(),
                            detail: format!("expected Dist or Hist, got {:?}", hybrid_val),
                        });
                    };

                    // Eigenvalue k is at CMEM[R[dst] + k]; every one read
                    // must be inside CMEM.
                    let base = ctx.iregs.get(*dst)?;
                    let keys = entries_ref.iter().map(|&(k, _)| k as usize);
                    if let (Some(lo), Some(hi)) = (keys.clone().min(), keys.max()) {
                        cmem_addr("HREDUCE/EXPECT", base, lo)?;
                        cmem_addr("HREDUCE/EXPECT", base, hi)?;
                    }
                    let eigenvalue_addr = |k: u64| (base as usize + k as usize) as u16;

                    let expectation = if entries_ref.len() >= PAR_THRESHOLD {
                        let cmem = &ctx.cmem;
                        ordered_sum(entries_ref.len(), 0.0, |i| {
                            let (val, prob) = entries_ref[i];
                            let eigenvalue = f64::from_bits(cmem.load(eigenvalue_addr(val)) as u64);
                            eigenvalue * prob
                        })
                    } else {
                        let mut exp = 0.0f64;
                        for (val, prob) in entries_ref {
                            let eigenvalue =
                                f64::from_bits(ctx.cmem.load(eigenvalue_addr(*val)) as u64);
                            exp += eigenvalue * prob;
                        }
                        exp
                    };

                    ctx.fregs.set(*dst, expectation)?;
                }
            }

            // Consuming a measurement result clears the collapsed signal.
            ctx.psw.clear_collapsed();

            // Update PSW flags from the reduction result
            match *func {
                ReduceFn::Round
                | ReduceFn::Floor
                | ReduceFn::Ceil
                | ReduceFn::Trunc
                | ReduceFn::Abs
                | ReduceFn::Negate
                | ReduceFn::Mode
                | ReduceFn::Argmax => {
                    if let Ok(val) = ctx.iregs.get(*dst) {
                        ctx.psw.zf = val == 0;
                        ctx.psw.nf = val < 0;
                    }
                }
                ReduceFn::Magnitude
                | ReduceFn::Phase
                | ReduceFn::Real
                | ReduceFn::Imag
                | ReduceFn::Mean
                | ReduceFn::Variance
                | ReduceFn::Expect => {
                    if let Ok(val) = ctx.fregs.get(*dst) {
                        ctx.psw.zf = val == 0.0;
                        ctx.psw.nf = val < 0.0;
                    }
                }
                ReduceFn::ConjZ | ReduceFn::NegateZ => {
                    if let Ok(C64(re, im)) = ctx.zregs.get(*dst) {
                        ctx.psw.zf = re == 0.0 && im == 0.0;
                    }
                }
            }

            Ok(false)
        }

        Instruction::HAtmS => {
            if !ctx.psw.forked {
                return Err(CqamError::ForkError("HATMS outside parallel region".into()));
            }
            if ctx.thread_count <= 1 {
                // Single-threaded: trivially enter atomic section
                ctx.in_atomic_section = true;
                ctx.psw.af = true;
                return Ok(false);
            }

            // Full barrier: wait for all threads
            let barrier = fork_mgr.get_barrier().expect("barrier must exist in forked region");
            let result = barrier
                .wait(ctx.thread_id)
                .map_err(|reason| CqamError::ForkError(format!("HATMS: {}", reason)))?;

            if result.is_leader {
                ctx.in_atomic_section = true;
                ctx.psw.af = true;
                // Leader proceeds to execute the atomic section
            } else {
                ctx.in_atomic_section = false;
                ctx.psw.af = false;
                ctx.skip_to_hatme = true;
                // Non-leaders will skip instructions until HATME
            }
            Ok(false)
        }

        Instruction::HAtmE => {
            if ctx.thread_count <= 1 {
                ctx.in_atomic_section = false;
                ctx.psw.af = false;
                return Ok(false);
            }

            // Leader: commit shared memory snapshot
            if ctx.in_atomic_section {
                if let Some(sm) = fork_mgr.get_shared_mem() {
                    sm.commit_snapshot();
                }
                ctx.in_atomic_section = false;
                ctx.psw.af = false;
            }

            // Full barrier: all threads synchronize here
            let barrier = fork_mgr.get_barrier().expect("barrier must exist in forked region");
            barrier
                .wait(ctx.thread_id)
                .map_err(|reason| CqamError::ForkError(format!("HATME: {}", reason)))?;

            // All threads resume normal execution
            Ok(false)
        }

        _ => Err(CqamError::TypeMismatch {
            instruction: format!("{:?}", instr),
            detail: "Invalid instruction passed to execute_hybrid".to_string(),
        }),
    }
}

/// Run an SPMD worker thread until it reaches HMERGE.
///
/// Similar to `run_program` but stops when `merged` is set (at HMERGE)
/// rather than only on HALT. Worker threads exit their loop when HMERGE
/// sets `psw.merged = true`.
pub fn run_spmd_thread<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    fork_mgr: &mut ForkManager,
    backend: &mut B,
) -> Result<(), CqamError> {
    use crate::executor::execute_instruction;
    use std::sync::Arc;

    let program = Arc::clone(&ctx.program);
    let monitor = fork_mgr.monitor().cloned();
    while ctx.pc < program.len() {
        if fork_mgr.get_barrier().is_some_and(|b| b.is_cancelled()) {
            return Err(CqamError::ForkError(crate::fork::WORKER_CANCELLED.into()));
        }
        // Debugger: wait here while the region is paused; stop at breakpoints.
        if let Some(m) = &monitor
            && !m.checkpoint(ctx, &*backend)
        {
            return Err(CqamError::ForkError(crate::fork::WORKER_CANCELLED.into()));
        }
        let pc = ctx.pc;
        if let Some(limit) = ctx.config.max_cycles
            && ctx.cycle_count >= limit
        {
            return Err(CqamError::CycleLimitExceeded { thread_id: ctx.thread_id, pc, limit });
        }
        if let Some(m) = &monitor
            && let Some(name) = barrier_wait(ctx, &program[pc])
        {
            m.at_barrier(ctx, name);
        }
        execute_instruction(ctx, &program[pc], fork_mgr, backend)?;
        // Workers are subject to the same trap rules as thread 0.
        crate::isr::dispatch_pending_traps(ctx, pc);

        if ctx.psw.trap_halt || ctx.psw.merged {
            break;
        }
    }
    Ok(())
}

/// If executing `instr` makes this thread wait at the HATMS/HATME barrier,
/// that instruction's name.
pub fn barrier_wait(ctx: &ExecutionContext, instr: &Instruction) -> Option<&'static str> {
    if ctx.thread_count <= 1 || !ctx.psw.forked {
        return None;
    }
    match instr {
        // Non-leaders skip ahead to HATME without stopping at anything else.
        Instruction::HAtmS if !ctx.skip_to_hatme => Some("HATMS"),
        Instruction::HAtmE => Some("HATME"),
        _ => None,
    }
}

/// The first live Q register of this thread, if any.
fn live_qreg(ctx: &ExecutionContext) -> Option<usize> {
    ctx.qregs.iter().position(Option::is_some)
}

/// Why a worker left the parallel region before HMERGE, for the threads
/// still waiting at a barrier.
fn early_exit_reason(ctx: &ExecutionContext, result: &Result<(), CqamError>) -> String {
    match (result, ctx.unhandled_traps.last()) {
        (Err(e), _) => format!("thread {} failed: {}", ctx.thread_id, e),
        (Ok(()), Some(t)) => format!(
            "thread {} halted by an unhandled {} trap at PC {} before HMERGE",
            t.thread_id, t.trap, t.pc
        ),
        (Ok(()), None) => format!("thread {} halted at PC {} before HMERGE", ctx.thread_id, ctx.pc),
    }
}
