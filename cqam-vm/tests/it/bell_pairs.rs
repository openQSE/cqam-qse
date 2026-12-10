//! Bell pairs for `qstore` and `qload`: one per attempt to share one, from
//! the budget.

use std::sync::Arc;

use cqam_core::parser::parse_program;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, PhotonicNoise};
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;

/// `transfers` / 2 round trips through QMEM.
fn round_trips(transfers: u32) -> String {
    format!(
        "ildi r1, {}\nqprep q0, zero\nloop:\nqstore q0, 0\nqload q0, 0\nidec r1\njif r1, loop\n\
         qobserve h0, q0\nhalt\n",
        transfers / 2
    )
}

/// One round trip of a register of `qubits` qubits.
fn round_trip_of(qubits: u32) -> String {
    format!(
        "ildi r1, {qubits}\nqprepn q0, zero, r1\nqstore q0, 0\nqload q0, 0\nqobserve h0, q0\n\
         halt\n"
    )
}

/// Run `source` under the photonic profile with fusions that succeed with
/// probability `p`, and a budget of `budget` pairs.
fn run(source: &str, p: f64, budget: u32) -> (ExecutionContext, Result<(), String>) {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.config.min_purity = 0.0;
    ctx.config.default_qubits = 1;
    ctx.config.bell_pair_budget = budget;
    ctx.bell_pair_budget = budget;
    let mut backend = SimulationBackend::new();
    cqam_core::quantum_backend::QuantumBackend::set_rng_seed(&mut backend, 4);
    let noise = PhotonicNoise { fusion_success_prob: p, ..Default::default() };
    backend.set_noise_model(Some(Arc::new(noise)), NoiseMethod::DensityMatrix);
    let result = cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend)
        .map(|_| ())
        .map_err(|e| e.to_string());
    (ctx, result)
}

#[test]
fn failed_fusions_cost_pairs_too() {
    let (ctx, result) = run(&round_trips(200), 0.5, 100_000);
    result.unwrap();
    let spent = 100_000 - ctx.bell_pair_budget;
    // 200 transfers at two attempts each, on average.
    assert!((340..=460).contains(&spent), "{spent}");
    // The gap report's counts agree.
    assert_eq!((ctx.bell_pairs.transfers, ctx.bell_pairs.pairs), (200, u64::from(spent)));
    // Certain pairs: one each.
    let (ctx, result) = run(&round_trips(200), 1.0, 100_000);
    result.unwrap();
    assert_eq!(100_000 - ctx.bell_pair_budget, 200);
}

#[test]
fn a_register_takes_a_pair_a_qubit() {
    // Teleportation sends each qubit on its own pair: 3 qubits there and
    // back take 6.
    let (ctx, result) = run(&round_trip_of(3), 1.0, 100);
    result.unwrap();
    assert_eq!(100 - ctx.bell_pair_budget, 6);
    assert_eq!((ctx.bell_pairs.transfers, ctx.bell_pairs.pairs), (2, 6));
    // A budget for one qubit's worth does not move three.
    let (_, result) = run(&round_trip_of(3), 1.0, 2);
    let err = result.expect_err("exhausted");
    assert!(err.contains("Bell pair budget exhausted during QSTORE"), "{err}");
}

#[test]
fn a_budget_that_cannot_pay_for_the_attempts_is_exhausted() {
    let (ctx, result) = run(&round_trips(2), 0.001, 3);
    let err = result.expect_err("exhausted");
    assert!(err.contains("Bell pair budget exhausted during QSTORE"), "{err}");
    assert!(ctx.psw.int_quantum_err);
}
