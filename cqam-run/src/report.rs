//! Post-execution report formatting for the CQAM runner.
//!
//! Prints the final state of classical registers, quantum registers,
//! and classical memory after a program completes.

use crate::shot::{EarlyStop, RunResult};
use cqam_core::complex::C64;
use cqam_core::config::DecoherenceMonitor;
use cqam_core::register::HybridValue;
use cqam_vm::context::ExecutionContext;
use cqam_vm::isr::{MaskableTrap, UnhandledTrap};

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
    format!("unhandled {} trap at PC {} halted thread {}", trap.trap, trap.pc, trap.thread_id)
}

/// How to avoid the halt: the SETIV trap ID to handle, and for
/// QuantumError the threshold that was crossed and what crossed it (the
/// `monitor`'s reading).
pub fn unhandled_trap_hint(
    trap: &MaskableTrap,
    min_purity: f64,
    monitor: DecoherenceMonitor,
) -> String {
    let setiv = match trap {
        MaskableTrap::Arithmetic => 0,
        MaskableTrap::QuantumError => 1,
        MaskableTrap::SyncFailure => 2,
    };
    match trap {
        MaskableTrap::QuantumError => format!(
            "{} fell below fidelity_threshold ({}); install a handler with SETIV {}, \
             <label>, or lower fidelity_threshold",
            match monitor {
                DecoherenceMonitor::Ideal => {
                    "a register's purity (0 once a trajectory has a quantum jump)"
                }
                DecoherenceMonitor::Predicted => "a register's estimated success probability",
            },
            min_purity,
            setiv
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
pub fn print_report(result: &RunResult, print_state: bool, print_psw: bool, print_resources: bool) {
    // Stdout's errors (a closed pipe) are those println! would ignore.
    let _ = write_report(&mut std::io::stdout(), result, print_state, print_psw, print_resources);
}

/// [`print_report`], to `out`.
///
/// # Errors
///
/// `out`'s write errors.
pub fn write_report(
    out: &mut dyn std::io::Write,
    result: &RunResult,
    print_state: bool,
    print_psw: bool,
    print_resources: bool,
) -> std::io::Result<()> {
    let ctx = result.ctx();
    let is_shots = result.is_shots();

    if print_state {
        // -- Integer registers (R0-R15) --
        writeln!(out, "\n=== Integer Registers (non-zero) ===")?;
        for i in 0..16u8 {
            let val = ctx.iregs.get(i).unwrap_or(0);
            if val != 0 {
                writeln!(out, "  R{:2} = {}", i, val)?;
            }
        }

        // -- Float registers (F0-F15) --
        writeln!(out, "\n=== Float Registers (non-zero) ===")?;
        for i in 0..16u8 {
            let val = ctx.fregs.get(i).unwrap_or(0.0);
            if val != 0.0 {
                writeln!(out, "  F{:2} = {:.6}", i, val)?;
            }
        }

        // -- Complex registers (Z0-Z15) --
        writeln!(out, "\n=== Complex Registers (non-zero) ===")?;
        for i in 0..16u8 {
            let C64(re, im) = ctx.zregs.get(i).unwrap_or(C64(0.0, 0.0));
            if re != 0.0 || im != 0.0 {
                writeln!(out, "  Z{:2} = ({:.6}, {:.6}i)", i, re, im)?;
            }
        }

        // -- Hybrid registers (H0-H7) --
        if is_shots {
            writeln!(out, "\n=== Hybrid Registers (shot histograms) ===")?;
        } else {
            writeln!(out, "\n=== Hybrid Registers (non-empty) ===")?;
        }
        for i in 0..8u8 {
            if let Ok(val) = ctx.hregs.get(i) {
                match val {
                    HybridValue::Empty => {}
                    HybridValue::Hist(hist) => {
                        writeln!(
                            out,
                            "  H{} = ShotHistogram ({} shots, {} outcomes):",
                            i,
                            hist.total_shots,
                            hist.num_outcomes()
                        )?;
                        for line in shot_histogram_lines(hist, ctx.config.default_qubits) {
                            writeln!(out, "{}", line)?;
                        }
                    }
                    _ => {
                        writeln!(out, "  H{} = {:?}", i, val)?;
                    }
                }
            }
        }

        // -- Quantum registers (Q0-Q7) --
        writeln!(out, "\n=== Quantum Registers (active) ===")?;
        for i in 0..8usize {
            if let Some(handle) = ctx.qregs[i] {
                writeln!(out, "  Q{} = QRegHandle({})", i, handle.0)?;
            }
        }

        // -- Classical memory (non-zero cells) --
        writeln!(out, "\n=== Classical Memory (non-zero) ===")?;
        for (addr, val) in ctx.cmem.non_zero_entries() {
            writeln!(out, "  CMEM[{:7}] = {}", addr, val)?;
        }

        // -- Quantum memory (occupied slots) --
        writeln!(out, "\n=== Quantum Memory (occupied slots) ===")?;
        for addr in 0..=255u8 {
            if let Some(handle) = ctx.qmem.load(addr) {
                writeln!(out, "  QMEM[{:3}] = QRegHandle({})", addr, handle.0)?;
            }
        }
    }

    if print_psw {
        writeln!(out, "\n=== Program State Word ===")?;
        writeln!(out, "{:?}", ctx.psw)?;
    }

    if print_resources {
        writeln!(out, "\n=== Resource Tracker ===")?;
        writeln!(out, "{:?}", ctx.resource_tracker)?;
    }
    Ok(())
}

/// The hardware-gap report printed with the resources (`--resources`): one
/// line per architectural feature, saying which tier served it (ideal: the
/// simulator's reference behaviour; emulated: software standing in for
/// hardware; none) and how much the program relied on it. `feedback` is
/// whether the backend feeds mid-circuit outcomes back while the circuit
/// runs: the simulator does (ideal); the QPU backends do not, and a run
/// there stops at the first use of an outcome.
pub fn gap_lines(ctx: &ExecutionContext, feedback: bool) -> Vec<String> {
    let uses = &ctx.outcome_uses;
    let tier = if feedback {
        "ideal, each outcome known at once"
    } else {
        "emulated or native, per use as the lines below say"
    };
    let detail = match uses.total() {
        0 => "no mid-circuit outcome used while its circuit runs".to_string(),
        n => format!(
            "{} use{} of mid-circuit outcomes while their circuit runs: {} branch{}, {} quantum \
             operand{}, {} output{}, {} address{}",
            n,
            plural(n, "s"),
            uses.branches,
            plural(uses.branches, "es"),
            uses.quantum,
            plural(uses.quantum, "s"),
            uses.outputs,
            plural(uses.outputs, "s"),
            uses.addresses,
            plural(uses.addresses, "es"),
        ),
    };
    let mut lines = vec![format!("  measurement feedback ({}): {}", tier, detail)];
    lines.extend(conditioned_line(ctx));
    lines.extend(deferral_line(ctx));
    lines.extend(postselection_line(ctx));
    lines.push(monitor_line(ctx));
    lines.extend(agreement_line(ctx));
    lines.extend(feedforward_line(ctx));
    lines.extend(parity_line(ctx, feedback));
    lines.extend(structure_line(ctx, feedback));
    lines.extend(frame_line(ctx));
    lines.extend(bell_pair_line(ctx));
    lines
}

/// The gap report's line on Bell pairs, if the run teleported: the pairs
/// its `qstore` and `qload` spent between the processor and QMEM (its one
/// link), of the budget if there is one, and those failed attempts to
/// share one (heralded, as photonic fusion is) spent.
fn bell_pair_line(ctx: &ExecutionContext) -> Option<String> {
    let b = &ctx.bell_pairs;
    (b.transfers > 0).then(|| {
        let budget = match ctx.config.bell_pair_budget {
            0 => String::new(),
            total => format!(" of a budget of {total}"),
        };
        let failed = match b.pairs - b.transfers {
            0 => String::new(),
            n => format!("; {n} on failed attempts (heralded)"),
        };
        format!(
            "  Bell pairs (processor to QMEM): {} spent{} on {} teleportation{} (qstore, qload){}",
            b.pairs,
            budget,
            b.transfers,
            plural(b.transfers, "s"),
            failed
        )
    })
}

/// The gap report's line on dynamic circuits, if the run used them: the
/// uses of outcomes it turned into gates conditioned on them inside the
/// circuit, and those gates.
fn conditioned_line(ctx: &ExecutionContext) -> Option<String> {
    let d = &ctx.deferral;
    (d.conditioned_uses > 0).then(|| {
        format!(
            "  dynamic circuit (native feedback): {} use{} of outcomes made {} gate{} \
             conditioned on them inside the circuit",
            d.conditioned_uses,
            plural(d.conditioned_uses, "s"),
            d.conditioned_gates,
            plural(d.conditioned_gates, "s")
        )
    })
}

/// The gap report's line on deferred measurement, if the run used it:
/// the uses of outcomes it turned into gates controlled by the measured
/// qubits, and those gates (its cost; no shot is discarded).
fn deferral_line(ctx: &ExecutionContext) -> Option<String> {
    let d = &ctx.deferral;
    (d.uses > 0).then(|| {
        format!(
            "  deferred measurement (emulated feedback): {} use{} of outcomes made {} \
             controlled gate{} from the measured qubits; no shot discarded",
            d.uses,
            plural(d.uses, "s"),
            d.gates,
            plural(d.gates, "s")
        )
    })
}

/// The gap report's line on postselection, if the run fixed outcomes by
/// it: how many, for how many uses, and the shots it kept (its cost:
/// 1 / P(path) shots for the ones the program needs).
fn postselection_line(ctx: &ExecutionContext) -> Option<String> {
    let p = &ctx.postselection;
    if p.outcomes == 0 {
        return None;
    }
    let shots = if p.shots_run == 0 {
        "no circuit of theirs ran".to_string()
    } else {
        format!(
            "{} of {} shots kept ({:.1}%, the probability of the path)",
            p.shots_kept,
            p.shots_run,
            100.0 * p.shots_kept as f64 / p.shots_run as f64
        )
    };
    Some(format!(
        "  postselection (emulated feedback): {} outcome{} fixed at 0 for {} use{}; {}",
        p.outcomes,
        plural(p.outcomes, "s"),
        p.uses,
        plural(p.uses, "s"),
        shots
    ))
}

/// The gap report's line on the Pauli frame, if the run recorded any
/// correction in it: the corrections kept as bits, the results they
/// changed, and the reactions the frame could not avoid.
fn frame_line(ctx: &ExecutionContext) -> Option<String> {
    let f = &ctx.structures.frame_stats;
    if f.corrections == 0 {
        return None;
    }
    let reactions = if f.flushes + f.rotations == 0 {
        "nothing it could not pass".to_string()
    } else {
        format!(
            "{} flush{} before operations it cannot pass ({} Pauli gate{}; {} waiting for \
             outcomes), {} rotation{} whose angle waits for outcomes",
            f.flushes,
            plural(f.flushes, "es"),
            f.paulis,
            plural(f.paulis, "s"),
            f.waiting_flushes,
            f.rotations,
            plural(f.rotations, "s")
        )
    };
    Some(format!(
        "  pauli frame (emulated, corrections kept as bits): {} correction{} recorded, {} \
         measurement result{} corrected; {}",
        f.corrections,
        plural(f.corrections, "s"),
        f.outcomes,
        plural(f.outcomes, "s"),
        reactions
    ))
}

/// The gap report's line on structure tracking, if the run traced qubits
/// out: how many partial traces the tracked blocks certified lossless and,
/// on the simulator (`exact`), how many of the others were lossless after
/// all (where the tracking is coarser than the state).
fn structure_line(ctx: &ExecutionContext, exact: bool) -> Option<String> {
    let t = &ctx.structures.stats;
    if t.traces == 0 {
        return None;
    }
    let uncertified = t.traces - t.certified;
    let rest = if uncertified == 0 {
        String::new()
    } else if exact {
        format!(
            "; of the other {}, {} lossless after all (the blocks were coarser than the state), \
             {} not",
            uncertified, t.lossless_uncertified, t.lossy
        )
    } else {
        format!("; the other {} unchecked (no state to read)", uncertified)
    };
    Some(format!(
        "  structure tracking (emulated, from the program alone): {} partial trace{}, {} \
         certified lossless by the tracked blocks{}",
        t.traces,
        plural(t.traces, "s"),
        t.certified,
        rest
    ))
}

/// The gap report's line on feedforward latency, if the run reacted to
/// mid-circuit outcomes (branched on them, or used them as quantum
/// operands; on a QPU the first such use stops the run): the latency, how
/// many reactions stalled and for how long, what the waits cost, and the
/// reaction depth.
fn feedforward_line(ctx: &ExecutionContext) -> Option<String> {
    let f = &ctx.feedforward.stats;
    if f.reactions == 0 {
        return None;
    }
    let reactions = format!(
        "{} reaction{} to mid-circuit outcomes, reaction depth {}",
        f.reactions,
        plural(f.reactions, "s"),
        f.depth
    );
    if f.latency <= 0.0 {
        return Some(format!(
            "  feedforward latency (ideal, each outcome ready at once): {}",
            reactions
        ));
    }
    Some(format!(
        "  feedforward latency (emulated, {} from the noise profile): {}; {} stalled, {} in all, \
         with {:.6} probability of no quantum jump while waiting",
        seconds(f.latency),
        reactions,
        f.stalls,
        seconds(f.stalled),
        f.stall_success
    ))
}

/// `s` seconds in the unit that suits it: 500 ns, 1.25 us, 3 ms, 2 s.
fn seconds(s: f64) -> String {
    let x = s.abs();
    let (value, unit) = if x == 0.0 || x >= 1.0 {
        (s, "s")
    } else if x < 1e-6 {
        (s * 1e9, "ns")
    } else if x < 1e-3 {
        (s * 1e6, "us")
    } else {
        (s * 1e3, "ms")
    };
    let text = format!("{:.3}", value);
    let text = text.trim_end_matches('0').trim_end_matches('.');
    format!("{} {}", text, unit)
}

/// The gap report's line on parity measurements (`qmeasp`), if the run
/// made any: on the simulator (`ideal`) the projector itself, on a QPU a
/// CNOT ladder around one readout, and the CNOTs the ladders take.
fn parity_line(ctx: &ExecutionContext, ideal: bool) -> Option<String> {
    let p = &ctx.parity_stats;
    if p.measurements == 0 {
        return None;
    }
    let (tier, cost) = if ideal {
        ("ideal, a projector", "without native parity measurement, a device's ladders take")
    } else {
        ("emulated, a CNOT ladder around one readout", "the ladders take")
    };
    Some(format!(
        "  parity measurement ({}): {} parity measurement{} of up to {} qubits; {} {} CNOT{}",
        tier,
        p.measurements,
        plural(p.measurements, "s"),
        p.widest,
        cost,
        p.ladder_cnots,
        plural(p.ladder_cnots, "s")
    ))
}

/// The gap report's line on how the predicted monitor's alarms matched the
/// ideal one's, where both read the states (a simulator, with a threshold).
fn agreement_line(ctx: &ExecutionContext) -> Option<String> {
    let a = &ctx.monitor_stats.agreement;
    if a.total() == 0 {
        return None;
    }
    let first =
        |cycle: Option<usize>| cycle.map_or("never".to_string(), |c| format!("cycle {}", c));
    Some(format!(
        "  monitor agreement (predicted vs ideal, below {}): {} operation{}: {} true alarm{}, \
         {} false alarm{}, {} missed, {} quiet; first alarm: ideal {}, predicted {}",
        ctx.config.min_purity,
        a.total(),
        plural(a.total(), "s"),
        a.true_alarms,
        plural(a.true_alarms, "s"),
        a.false_alarms,
        plural(a.false_alarms, "s"),
        a.missed,
        a.quiet,
        first(a.first_ideal),
        first(a.first_predicted)
    ))
}

/// The gap report's line on the decoherence monitor: which one the
/// threshold applied to, and how many quantum operations it read (and
/// found below the threshold), or could not read.
fn monitor_line(ctx: &ExecutionContext) -> String {
    let stats = &ctx.monitor_stats;
    let monitor = ctx.config.monitor;
    if stats.unread > 0 {
        return format!(
            "  decoherence monitor (none: the {} monitor has no reading on this backend): {} \
             quantum operation{} unmonitored, so the QuantumError trap could not fire",
            monitor.name(),
            stats.unread,
            plural(stats.unread, "s")
        );
    }
    let tier = match monitor {
        DecoherenceMonitor::Ideal => "ideal, purity or quantum jumps",
        DecoherenceMonitor::Predicted => "emulated, success probability from calibration",
    };
    format!(
        "  decoherence monitor ({}): {} quantum operation{} read, {} below the threshold",
        tier,
        stats.read,
        plural(stats.read, "s"),
        stats.below
    )
}

/// `suffix` unless `n` is 1.
fn plural(n: u64, suffix: &str) -> &str {
    if n == 1 { "" } else { suffix }
}

/// One line per outcome of a shot histogram: the basis state in binary, its
/// count and its frequency. States have at least `min_qubits` bits (the
/// default register size, as `ecall print_hist` uses), more if an outcome
/// needs them.
fn shot_histogram_lines(hist: &cqam_core::shot::ShotHistogram, min_qubits: u8) -> Vec<String> {
    let max_state = hist.counts.keys().last().copied().unwrap_or(0);
    let needed = (u64::BITS - max_state.leading_zeros()).max(1) as usize;
    let width = needed.max(min_qubits as usize);
    hist.counts
        .iter()
        .map(|(&state, &count)| {
            let prob = count as f64 / hist.total_shots as f64;
            format!("    |{:0width$b}> : {} ({:.4})", state, count, prob, width = width)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::shot_histogram_lines;
    use cqam_core::shot::ShotHistogram;

    #[test]
    fn shot_histogram_states_are_binary() {
        // They used to be printed in decimal, padded with zeros: |002>.
        let mut hist = ShotHistogram::new(10);
        hist.counts.insert(0, 5);
        hist.counts.insert(2, 3);
        hist.counts.insert(3, 2);
        let lines = shot_histogram_lines(&hist, 2);
        assert_eq!(
            lines,
            vec!["    |00> : 5 (0.5000)", "    |10> : 3 (0.3000)", "    |11> : 2 (0.2000)",]
        );
        // A state wider than the default register gets all its bits.
        let mut wide = ShotHistogram::new(1);
        wide.counts.insert(9, 1);
        assert_eq!(shot_histogram_lines(&wide, 2), vec!["    |1001> : 1 (1.0000)"]);
    }
}
