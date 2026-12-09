//! Measurement feedback emulated by postselection on a QPU without it: a
//! use of a mid-circuit outcome fixes it at the placeholder 0, and the
//! observation of its circuit keeps only the shots where it read 0.

use cqam_core::error::{CqamError, NoPostselection};
use cqam_core::register::HybridValue;
use cqam_qpu::traits::ConvergenceCriterion;
use cqam_run::runner::run_program_with_data;
use cqam_run::shot::RunResult;
use cqam_run::simconfig::{BackendChoice, SimConfig};

fn on_mock(source: &str, qubits: u8) -> RunResult {
    try_on_mock(source, qubits).expect("run")
}

fn try_on_mock(source: &str, qubits: u8) -> Result<RunResult, CqamError> {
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
    let parsed = cqam_core::parser::parse_program(source).expect("parse");
    run_program_with_data(
        parsed.instructions,
        &config,
        &parsed.metadata,
        &parsed.data_section,
        &parsed.shared_section,
    )
}

/// H0's distribution, as (outcome, probability) pairs.
fn dist(result: &RunResult) -> Vec<(u64, f64)> {
    match result.ctx.hregs.get(0).unwrap() {
        HybridValue::Dist(entries) => entries.clone(),
        other => panic!("expected a distribution, got {other:?}"),
    }
}

const BELL: &str = "qprep q0, bell\nildi r0, 0\nqmeas r1, q0, r0\n";

/// A branch on qubit 0 of a bell pair keeps the shots where it read 0:
/// qubit 1 then reads 0 too, and half the shots are kept.
#[test]
fn a_branch_keeps_the_shots_of_the_path_it_took() {
    let result = on_mock(&format!("{BELL}jif r1, one\nqobserve h0, q0\nhalt\none:\nhalt\n"), 2);
    let d = dist(&result);
    assert_eq!(d.len(), 1, "{d:?}");
    assert_eq!(d[0].0, 0);
    let p = &result.ctx.postselection;
    assert_eq!((p.uses, p.outcomes), (1, 1));
    let kept = p.shots_kept as f64 / p.shots_run as f64;
    assert!((kept - 0.5).abs() < 0.05, "{} of {}", p.shots_kept, p.shots_run);
    assert!(
        result.notes.iter().any(|n| n.contains("1 mid-circuit outcome(s)")),
        "{:?}",
        result.notes
    );
}

/// An outcome nothing uses is not fixed: both halves of the pair remain.
#[test]
fn an_unused_outcome_filters_nothing() {
    let result = on_mock(&format!("{BELL}qobserve h0, q0\nhalt\n"), 2);
    assert_eq!(dist(&result).len(), 2, "{:?}", dist(&result));
    assert_eq!(result.ctx.postselection.outcomes, 0);
    assert!(result.notes.iter().all(|n| !n.contains("postselection")), "{:?}", result.notes);
}

/// The outcome as a gate operand: qflip with the qubit mask r1 is the
/// identity on the path 0 picks, so the pair reads |00>.
#[test]
fn a_quantum_operand_is_fixed_too() {
    let result = on_mock(&format!("{BELL}qflip q0, q0, r1\nqobserve h0, q0\nhalt\n"), 2);
    let d = dist(&result);
    assert_eq!(d.iter().map(|e| e.0).collect::<Vec<_>>(), vec![0], "{d:?}");
}

/// Two outcomes joined in one value are both fixed by its one use.
#[test]
fn a_joined_value_fixes_every_outcome_it_depends_on() {
    let result = on_mock(
        "qprep q0, uniform\nildi r0, 0\nildi r6, 1\nqmeas r1, q0, r0\nqmeas r2, q0, r6\n\
         ior r3, r1, r2\njif r3, out\nqobserve h0, q0\nout:\nhalt\n",
        2,
    );
    assert_eq!(dist(&result).iter().map(|e| e.0).collect::<Vec<_>>(), vec![0]);
    let p = &result.ctx.postselection;
    assert_eq!((p.uses, p.outcomes), (1, 2));
    let kept = p.shots_kept as f64 / p.shots_run as f64;
    assert!((kept - 0.25).abs() < 0.05, "{} of {}", p.shots_kept, p.shots_run);
}

/// A sample-mode observation draws from the kept shots.
#[test]
fn a_sample_draws_from_the_kept_shots() {
    let result = on_mock(&format!("{BELL}jif r1, out\nqobserve h0, q0, sample\nout:\nhalt\n"), 2);
    match result.ctx.hregs.get(0).unwrap() {
        HybridValue::Int(k) => assert_eq!(*k, 0),
        other => panic!("expected a sample, got {other:?}"),
    }
}

/// Branch-driven teleportation (protocols/teleportation.cqam's shape):
/// Bob's corrections are skipped on the path 0, 0, and Ry(-theta) returns
/// his qubit to |0> on every kept shot.
#[test]
fn branch_driven_teleportation_runs_on_a_qpu_by_postselection() {
    // qhadm, qflip and qphase take qubit masks; qcnot, qrot and qmeas take
    // qubit indices.
    let result = on_mock(
        "ildi r0, 0\nildi r1, 1\nildi r2, 2\nildi r5, 4\nfldi f0, 1\nfldi f1, -1\n\
         qprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\nqrot q0, q0, r2, y, f0\n\
         qcnot q0, q0, r2, r0\nqhadm q0, q0, r5\nqmeas r3, q0, r0\nqmeas r4, q0, r2\n\
         jif r3, dox\njmp nox\ndox:\nqflip q0, q0, r2\nnox:\njif r4, doz\njmp noz\ndoz:\n\
         qphase q0, q0, r2\nnoz:\nqrot q0, q0, r1, y, f1\nqobserve h0, q0\nhalt\n",
        3,
    );
    // Qubit 1 (value 2) reads 0 on every kept outcome.
    for (outcome, p) in dist(&result) {
        assert!(outcome & 2 == 0 || p < 1e-9, "{outcome}: {p}");
    }
    assert_eq!(result.ctx.postselection.outcomes, 2);
}

/// An outcome fixed before its circuit ran stays fixed: a use after the
/// observation agrees with the shots kept.
#[test]
fn a_fixed_outcome_can_be_used_after_its_circuit_ran() {
    let result = on_mock(
        &format!(
            "{BELL}imov r0, r1\necall print_int\nqobserve h0, q0\njif r1, out\nildi r5, 7\n\
             out:\nhalt\n"
        ),
        2,
    );
    assert_eq!(dist(&result).iter().map(|e| e.0).collect::<Vec<_>>(), vec![0]);
    assert_eq!(result.ctx.iregs.get(5).unwrap(), 7);
    let p = &result.ctx.postselection;
    assert_eq!((p.uses, p.outcomes), (2, 1));
}

/// A run has 64 postselection slots: the 65th mid-circuit measurement
/// gets none, and a use of its outcome stops the program.
#[test]
fn the_sixty_fifth_outcome_has_no_slot() {
    let program = |count: u32| {
        format!(
            "qprep q0, zero\nildi r0, 0\nildi r2, {count}\nagain:\nqmeas r1, q0, r0\nidec r2\n\
             jnz again\njif r1, out\nout:\nhalt\n"
        )
    };
    assert!(try_on_mock(&program(64), 2).is_ok());
    match try_on_mock(&program(65), 2) {
        Err(CqamError::OutcomeUnavailable { why, .. }) => assert_eq!(why, NoPostselection::NoSlot),
        other => panic!("expected OutcomeUnavailable, got {:?}", other.err()),
    }
}

/// A store of an unavailable outcome to shared memory is not
/// postselected: another thread would act on it.
#[test]
fn a_store_to_shared_memory_is_not_postselected() {
    let err = try_on_mock(
        "#! threads 2\n.shared\nv:\n    .i64 0\n.code\nhfork\nqprep q0, zero\nildi r0, 0\n\
         qmeas r1, q0, r0\nhatms\nistr r1, @v\nhatme\nhmerge\nhalt\n",
        2,
    );
    match err {
        Err(CqamError::OutcomeUnavailable { why, ref instruction, .. }) => {
            assert_eq!(why, NoPostselection::SharedStore);
            assert_eq!(instruction, "a store to shared memory");
        }
        other => panic!("expected OutcomeUnavailable, got {:?}", other.err()),
    }
}
