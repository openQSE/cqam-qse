//! Measurement feedback emulated by deferred measurement on a QPU without
//! it: `qflip`, `qphase` and `qhadm` with a mask that is exactly outcomes
//! become gates controlled by the measured qubits, and no shot is
//! discarded.

use cqam_core::register::HybridValue;
use cqam_qpu::traits::ConvergenceCriterion;
use cqam_run::runner::run_program_with_config;
use cqam_run::shot::RunResult;
use cqam_run::simconfig::{BackendChoice, SimConfig};

fn on_mock(source: &str, qubits: u8) -> RunResult {
    let config = SimConfig {
        default_qubits: Some(qubits),
        rng_seed: Some(7),
        backend: Some(BackendChoice::Qpu {
            provider: "mock".to_string(),
            device: None,
            shot_budget: 8192,
            convergence: ConvergenceCriterion::default(),
        }),
        ..SimConfig::default()
    };
    let program = cqam_core::parser::parse_program(source).expect("parse").instructions;
    run_program_with_config(program, &config).expect("run")
}

/// H0's distribution, as (outcome, probability) pairs.
fn dist(result: &RunResult) -> Vec<(u64, f64)> {
    match result.ctx.hregs.get(0).unwrap() {
        HybridValue::Dist(entries) => entries.clone(),
        other => panic!("expected a distribution, got {other:?}"),
    }
}

/// P(outcome) in H0, 0 if absent.
fn p(result: &RunResult, outcome: u64) -> f64 {
    dist(result).iter().find(|e| e.0 == outcome).map_or(0.0, |e| e.1)
}

/// Teleportation with its corrections as qflip and qphase operands: the
/// masks are the outcomes shifted to Bob's qubit (bit 1), so each becomes
/// a gate controlled by the measured qubit, and Bob's qubit reads 0 on
/// every shot, whatever Alice read.
#[test]
fn operand_corrections_become_controlled_gates() {
    // qhadm, qflip and qphase take qubit masks; qcnot, qrot and qmeas take
    // qubit indices.
    let result = on_mock(
        "ildi r0, 0\nildi r1, 1\nildi r2, 2\nildi r5, 4\nfldi f0, 1\nfldi f1, -1\n\
         qprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\nqrot q0, q0, r2, y, f0\n\
         qcnot q0, q0, r2, r0\nqhadm q0, q0, r5\nqmeas r3, q0, r0\nqmeas r4, q0, r2\n\
         ishl r6, r3, 1\nishl r7, r4, 1\nqflip q0, q0, r6\nqphase q0, q0, r7\n\
         qrot q0, q0, r1, y, f1\nqobserve h0, q0\nhalt\n",
        3,
    );
    // Alice's qubits (values 4 and 1) read anything; Bob's (2) reads 0.
    for (outcome, prob) in dist(&result) {
        assert!(outcome & 2 == 0 || prob < 1e-9, "{outcome}: {prob}");
    }
    for outcome in [0, 1, 4, 5] {
        assert!((p(&result, outcome) - 0.25).abs() < 0.05, "{:?}", dist(&result));
    }
    assert_eq!((result.ctx.deferral.uses, result.ctx.deferral.gates), (2, 2));
    assert_eq!(result.ctx.postselection.outcomes, 0, "no shot discarded");
    assert!(result.notes.iter().all(|n| !n.contains("postselection")), "{:?}", result.notes);
}

/// qhadm by an outcome: H on qubit 1 when qubit 0 read 1. Over all shots
/// qubit 1 then reads 1 with probability 1/4, which postselection at 0
/// would make 0.
#[test]
fn a_hadamard_by_an_outcome_is_a_controlled_hadamard() {
    let result = on_mock(
        "ildi r0, 0\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqmeas r2, q0, r0\n\
         ishl r3, r2, 1\nqhadm q0, q0, r3\nqobserve h0, q0\nhalt\n",
        2,
    );
    // Qubit 0 is value 2, qubit 1 value 1.
    assert!((p(&result, 0) - 0.5).abs() < 0.05, "{:?}", dist(&result));
    assert!((p(&result, 2) - 0.25).abs() < 0.05, "{:?}", dist(&result));
    assert!((p(&result, 3) - 0.25).abs() < 0.05, "{:?}", dist(&result));
    assert_eq!(result.ctx.deferral.gates, 1);
}

/// Two outcomes in one mask (ior of disjoint bits): one controlled gate
/// each.
#[test]
fn a_mask_of_two_outcomes_makes_two_controlled_gates() {
    // Qubits 0 and 1 in |+>, measured; X on qubit 2 by qubit 0's outcome
    // and on qubit 3 by qubit 1's: qubits 2, 3 copy qubits 0, 1.
    let result = on_mock(
        "ildi r0, 0\nildi r1, 1\nildi r2, 3\nqprep q0, zero\nqhadm q0, q0, r2\n\
         qmeas r3, q0, r0\nqmeas r4, q0, r1\nishl r5, r3, 2\nishl r6, r4, 3\nior r7, r5, r6\n\
         qflip q0, q0, r7\nqobserve h0, q0\nhalt\n",
        4,
    );
    // Qubits 0..3 are values 8, 4, 2, 1: only 0000, 0101, 1010, 1111.
    for (outcome, prob) in dist(&result) {
        let (a, b) = (outcome >> 2, outcome & 3);
        assert!(a == b || prob < 1e-9, "{outcome:04b}: {prob}");
    }
    assert_eq!((result.ctx.deferral.uses, result.ctx.deferral.gates), (1, 2));
    assert_eq!(result.ctx.postselection.outcomes, 0);
}

/// A measured qubit that a gate has since taken out of its basis state
/// no longer holds the outcome: the use is postselected instead.
#[test]
fn a_disturbed_measured_qubit_falls_back_to_postselection() {
    let result = on_mock(
        "ildi r0, 0\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqmeas r2, q0, r0\n\
         qhadm q0, q0, r1\nishl r3, r2, 1\nqflip q0, q0, r3\nqobserve h0, q0\nhalt\n",
        2,
    );
    assert_eq!(result.ctx.deferral.uses, 0);
    assert_eq!(result.ctx.postselection.outcomes, 1);
    // On the path qubit 0 read 0, qubit 1 is not flipped.
    assert!(dist(&result).iter().all(|e| e.0 & 1 == 0 || e.1 < 1e-9), "{:?}", dist(&result));
}

/// A mask computed otherwise from an outcome (here doubled by imul) is not
/// known exactly: postselection.
#[test]
fn an_inexact_mask_is_postselected() {
    let result = on_mock(
        "ildi r0, 0\nildi r1, 1\nildi r4, 2\nqprep q0, zero\nqhadm q0, q0, r1\n\
         qmeas r2, q0, r0\nimul r3, r2, r4\nqflip q0, q0, r3\nqobserve h0, q0\nhalt\n",
        2,
    );
    assert_eq!(result.ctx.deferral.uses, 0);
    assert_eq!(result.ctx.postselection.outcomes, 1);
}

/// The gap report names the gates.
#[test]
fn the_gap_report_counts_controlled_gates() {
    let lines = cqam_run::report::gap_lines(
        &on_mock(
            "ildi r0, 0\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqmeas r2, q0, r0\n\
             ishl r3, r2, 1\nqflip q0, q0, r3\nqobserve h0, q0\nhalt\n",
            2,
        )
        .ctx,
        false,
    );
    assert!(
        lines.iter().any(|l| l
            == "  deferred measurement (emulated feedback): 1 use of outcomes made 1 controlled \
                gate from the measured qubits; no shot discarded"),
        "{lines:#?}"
    );
}
