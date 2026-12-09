//! Feedforward latency: a reaction to a mid-circuit outcome (a branch on
//! it, or a quantum operand from it) waits until the controller has it, and
//! every live register idles meanwhile.

use std::sync::Arc;

use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;

const LATENCY: f64 = 1e-6;
const READOUT: f64 = 0.4e-6;
const GATE: f64 = 0.1e-6;

fn noise() -> SuperconductingNoise {
    SuperconductingNoise {
        feedforward_latency: LATENCY,
        readout_time: READOUT,
        single_gate_time: GATE,
        thermal_population: 0.0,
        ..Default::default()
    }
}

/// Run `source` with the threshold off; `noisy` under [`noise`].
fn run(source: &str, noisy: bool) -> (ExecutionContext, SimulationBackend) {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.config.min_purity = 0.0;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(7);
    if noisy {
        backend.set_noise_model(Some(Arc::new(noise())), NoiseMethod::DensityMatrix);
    }
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).expect("run");
    (ctx, backend)
}

/// A measurement, `gates` Hadamards on the other register, then a branch on
/// the outcome.
fn branch_after(gates: usize) -> String {
    format!(
        "#! qubits 1\nildi r1, 0\nildi r2, 1\nqprep q0, zero\nqprep q1, zero\n\
         qmeas r0, q0, r1\n{}jmpf zf, next\nnext:\nqobserve h0, q0\nqobserve h1, q1\nhalt\n",
        "qhadm q1, q1, r2\n".repeat(gates)
    )
}

#[test]
fn a_branch_on_a_fresh_outcome_stalls_and_the_registers_idle() {
    let (ctx, backend) = run(&branch_after(0), true);
    let f = ctx.feedforward.stats;
    assert_eq!((f.reactions, f.stalls, f.depth), (1, 1, 1));
    assert!((f.stalled - LATENCY).abs() < 1e-15, "{}", f.stalled);
    assert_eq!(f.latency, LATENCY);
    // Both registers decayed for the microsecond.
    assert!(f.stall_success < 1.0 && f.stall_success > 0.98, "{}", f.stall_success);
    assert!((backend.clock() - (READOUT + LATENCY)).abs() < 1e-15, "{}", backend.clock());
}

#[test]
fn gates_after_the_readout_overlap_the_latency() {
    // Four 0.1 us gates leave 0.6 us to wait; eleven leave none.
    let (ctx, backend) = run(&branch_after(4), true);
    let f = ctx.feedforward.stats;
    assert_eq!(f.stalls, 1);
    assert!((f.stalled - (LATENCY - 4.0 * GATE)).abs() < 1e-15, "{}", f.stalled);
    assert!((backend.clock() - (READOUT + LATENCY)).abs() < 1e-15);
    let (ctx, _) = run(&branch_after(11), true);
    let f = ctx.feedforward.stats;
    assert_eq!((f.reactions, f.stalls, f.stalled), (1, 0, 0.0));
    assert_eq!(f.stall_success, 1.0);
}

#[test]
fn without_noise_outcomes_are_ready_at_once() {
    let (ctx, backend) = run(&branch_after(0), false);
    let f = ctx.feedforward.stats;
    assert_eq!((f.reactions, f.stalls, f.latency), (1, 0, 0.0));
    assert_eq!(backend.clock(), 0.0);
}

/// A correction applied with the outcome as its mask is a reaction too.
#[test]
fn a_quantum_operand_from_an_outcome_is_a_reaction() {
    let source = "#! qubits 2\nildi r1, 0\nqprep q0, bell\nqmeas r0, q0, r1\n\
                  qflip q0, q0, r0\nqobserve h0, q0\nhalt\n";
    let (ctx, _) = run(source, true);
    let f = ctx.feedforward.stats;
    assert_eq!((f.reactions, f.stalls, f.depth), (1, 1, 1));
}

/// Reactions in a chain, each on an outcome measured after the one before,
/// are as deep as the chain; reactions to outcomes measured together are
/// not.
#[test]
fn the_reaction_depth_follows_dependent_reactions() {
    let steps: String =
        (0..3).map(|i| format!("qmeas r0, q0, r1\njmpf zf, next{i}\nnext{i}:\n")).collect();
    let chain = format!("#! qubits 2\nildi r1, 0\nqprep q0, zero\n{steps}qobserve h0, q0\nhalt\n");
    let (ctx, _) = run(&chain, false);
    assert_eq!((ctx.feedforward.stats.reactions, ctx.feedforward.stats.depth), (3, 3));
    let together = "#! qubits 2\nildi r1, 0\nildi r2, 1\nqprep q0, zero\nqmeas r3, q0, r1\n\
                    qmeas r4, q0, r2\nicmp r3, r1\njeq a\na:\nicmp r4, r1\njeq b\nb:\n\
                    qobserve h0, q0\nhalt\n";
    let (ctx, _) = run(together, false);
    assert_eq!((ctx.feedforward.stats.reactions, ctx.feedforward.stats.depth), (2, 1));
}
