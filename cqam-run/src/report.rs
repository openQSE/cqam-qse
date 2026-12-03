//! Post-execution report formatting for the CQAM runner.
//!
//! Prints the final state of classical registers, quantum registers,
//! and classical memory after a program completes.

use cqam_core::register::HybridValue;
use cqam_vm::isr::{MaskableTrap, UnhandledTrap};
use crate::shot::{EarlyStop, RunResult};

/// Exit status of `cqam-run` when an unhandled trap halted the program.
pub const EXIT_UNHANDLED_TRAP: i32 = 3;

/// Exit status of `cqam-run` when the run reached the cycle limit.
pub const EXIT_CYCLE_LIMIT: i32 = 4;

/// One line describing an early stop, e.g. "cycle limit (50) reached at
/// PC 2; raise it with --max-cycles (max_cycles in --config)".
pub fn describe_early_stop(stop: &EarlyStop) -> String {
    match stop {
        EarlyStop::CycleLimit { thread, pc, limit, shot } => {
            let who = if *thread == 0 { String::new() } else { format!("thread {}: ", thread) };
            let when = shot.map_or(String::new(), |s| format!(" in shot {}", s + 1));
            format!(
                "{}cycle limit ({}) reached at PC {}{}; raise it with --max-cycles \
                 (max_cycles in --config)",
                who, limit, pc, when
            )
        }
        EarlyStop::ShotHalted { shot, shots, pc, trap: None } => format!(
            "shot {} of {} halted at PC {} before its quantum section ended; the run stops there",
            shot + 1,
            shots,
            pc
        ),
        EarlyStop::ShotHalted { shot, shots, trap: Some(trap), .. } => {
            format!("shot {} of {}: {}", shot + 1, shots, describe_unhandled_trap(trap))
        }
    }
}

/// One line saying which unhandled trap halted which thread, and where.
pub fn describe_unhandled_trap(trap: &UnhandledTrap) -> String {
    format!(
        "unhandled {} trap at PC {} halted thread {}",
        trap.trap, trap.pc, trap.thread_id
    )
}

/// How to avoid the halt: the SETIV trap ID to handle, and for
/// QuantumError the threshold that was crossed.
pub fn unhandled_trap_hint(trap: &MaskableTrap, min_purity: f64) -> String {
    let setiv = match trap {
        MaskableTrap::Arithmetic => 0,
        MaskableTrap::QuantumError => 1,
        MaskableTrap::SyncFailure => 2,
    };
    match trap {
        MaskableTrap::QuantumError => format!(
            "a register's purity fell below fidelity_threshold ({}); install a handler \
             with SETIV {}, <label>, or lower fidelity_threshold",
            min_purity, setiv
        ),
        _ => format!("install a handler with SETIV {}, <label> to recover", setiv),
    }
}

/// Print execution results based on selected report options.
///
/// - `print_state`: Print all non-zero register values, non-zero memory cells,
///   and active quantum/hybrid registers.
/// - `print_psw`: Print the full Program State Word.
/// - `print_resources`: Print cumulative resource usage.
pub fn print_report(
    result: &RunResult,
    print_state: bool,
    print_psw: bool,
    print_resources: bool,
) {
    let ctx = result.ctx();
    let is_shots = result.is_shots();

    if print_state {
        // -- Integer registers (R0-R15) --
        println!("\n=== Integer Registers (non-zero) ===");
        for i in 0..16u8 {
            let val = ctx.iregs.get(i).unwrap_or(0);
            if val != 0 {
                println!("  R{:2} = {}", i, val);
            }
        }

        // -- Float registers (F0-F15) --
        println!("\n=== Float Registers (non-zero) ===");
        for i in 0..16u8 {
            let val = ctx.fregs.get(i).unwrap_or(0.0);
            if val != 0.0 {
                println!("  F{:2} = {:.6}", i, val);
            }
        }

        // -- Complex registers (Z0-Z15) --
        println!("\n=== Complex Registers (non-zero) ===");
        for i in 0..16u8 {
            let (re, im) = ctx.zregs.get(i).unwrap_or((0.0, 0.0));
            if re != 0.0 || im != 0.0 {
                println!("  Z{:2} = ({:.6}, {:.6}i)", i, re, im);
            }
        }

        // -- Hybrid registers (H0-H7) --
        if is_shots {
            println!("\n=== Hybrid Registers (shot histograms) ===");
        } else {
            println!("\n=== Hybrid Registers (non-empty) ===");
        }
        for i in 0..8u8 {
            if let Ok(val) = ctx.hregs.get(i) {
                match val {
                    HybridValue::Empty => {}
                    HybridValue::Hist(hist) => {
                        println!("  H{} = ShotHistogram ({} shots, {} outcomes):", i, hist.total_shots, hist.num_outcomes());
                        let max_state = hist.counts.keys().last().copied().unwrap_or(0);
                        let width = if max_state == 0 {
                            1
                        } else {
                            1 + (max_state as f64).log2().ceil() as usize
                        };
                        for (&state, &count) in &hist.counts {
                            let prob = count as f64 / hist.total_shots as f64;
                            println!("    |{:0>width$}> : {} ({:.4})",
                                state,
                                count,
                                prob,
                                width = width,
                            );
                        }
                    }
                    _ => {
                        println!("  H{} = {:?}", i, val);
                    }
                }
            }
        }

        // -- Quantum registers (Q0-Q7) --
        println!("\n=== Quantum Registers (active) ===");
        for i in 0..8usize {
            if let Some(handle) = ctx.qregs[i] {
                println!("  Q{} = QRegHandle({})", i, handle.0);
            }
        }

        // -- Classical memory (non-zero cells) --
        println!("\n=== Classical Memory (non-zero) ===");
        for (addr, val) in ctx.cmem.non_zero_entries() {
            println!("  CMEM[{:5}] = {}", addr, val);
        }

        // -- Quantum memory (occupied slots) --
        println!("\n=== Quantum Memory (occupied slots) ===");
        for addr in 0..=255u8 {
            if let Some(handle) = ctx.qmem.load(addr) {
                println!("  QMEM[{:3}] = QRegHandle({})", addr, handle.0);
            }
        }
    }

    if print_psw {
        println!("\n=== Program State Word ===");
        println!("{:?}", ctx.psw);
    }

    if print_resources {
        println!("\n=== Resource Tracker ===");
        println!("{:?}", ctx.resource_tracker);
    }
}
