//! Measurement feedback in its native tier: on a QPU that runs dynamic
//! circuits (the mock's `dynamic` device), `qflip`, `qphase` and `qhadm`
//! with a mask that is exactly outcomes become gates conditioned on them
//! inside the circuit. That also serves a measured qubit reset since, or
//! the measured qubit itself (an active reset), which deferred
//! measurement cannot.

use cqam_core::circuit_ir::{ApplyGate1q, Conditioned, Gate1q, MicroProgram, Observe, Op, QWire};
use cqam_core::error::CqamError;
use cqam_core::instruction::ObserveMode;
use cqam_core::register::HybridValue;
use cqam_qpu::mock::MockQpuBackend;
use cqam_qpu::traits::{ConvergenceCriterion, QpuBackend};
use cqam_run::runner::run_program_with_config;
use cqam_run::shot::RunResult;
use cqam_run::simconfig::{BackendChoice, SimConfig};

fn try_on_mock(source: &str, qubits: u8, device: Option<&str>) -> Result<RunResult, CqamError> {
    let config = SimConfig {
        default_qubits: Some(qubits),
        rng_seed: Some(7),
        backend: Some(BackendChoice::Qpu {
            provider: "mock".to_string(),
            device: device.map(str::to_string),
            shot_budget: 8192,
            convergence: ConvergenceCriterion::default(),
        }),
        ..SimConfig::default()
    };
    let program = cqam_core::parser::parse_program(source).expect("parse").instructions;
    run_program_with_config(program, &config)
}

fn on_dynamic(source: &str, qubits: u8) -> RunResult {
    try_on_mock(source, qubits, Some("dynamic")).expect("run")
}

/// H0's distribution, as (outcome, probability) pairs.
fn dist(result: &RunResult) -> Vec<(u64, f64)> {
    match result.ctx.hregs.get(0).unwrap() {
        HybridValue::Dist(entries) => entries.clone(),
        other => panic!("expected a distribution, got {other:?}"),
    }
}

/// The mock runs a dynamic circuit exactly: H, a measurement, X on
/// another qubit when it read 1, and the final reading.
#[test]
fn the_mock_runs_a_conditioned_gate() {
    let mut program = MicroProgram::new(2);
    program.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
    program.push(Op::MeasQubit { wire: QWire(0) });
    program.push(Op::Conditioned(Conditioned {
        control: QWire(0),
        nth: 0,
        target: QWire(1),
        gate: Gate1q::X,
    }));
    program.push(Op::Measure(Observe {
        wires: vec![QWire(0), QWire(1)],
        mode: ObserveMode::Dist,
        ctx0: 0,
        ctx1: 0,
    }));
    let mut qpu = MockQpuBackend::new();
    let criterion = ConvergenceCriterion::default();
    assert!(qpu.submit_dynamic(&program, &criterion, 1000).is_err(), "off by default");
    qpu.set_dynamic_circuits(true);
    qpu.set_seed(3);
    let raw = qpu.submit_dynamic(&program, &criterion, 4000).unwrap();
    // Bit 0: the mid-circuit outcome; bits 2 and 1: wires 0 and 1. Only
    // 000 and 111 occur, about equally.
    let outcomes: Vec<u64> = raw.counts.keys().copied().collect();
    assert_eq!(outcomes, vec![0, 7], "{:?}", raw.counts);
    let zeros = f64::from(raw.counts[&0]) / f64::from(raw.total_shots);
    assert!((zeros - 0.5).abs() < 0.05, "{:?}", raw.counts);
}

/// An active reset: X on the measured qubit when it read 1 leaves it in
/// |0> on every shot. Without dynamic circuits it is postselected.
#[test]
fn an_active_reset_is_a_conditioned_gate() {
    let source = "ildi r0, 0\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqmeas r2, q0, r0\n\
                  qflip q0, q0, r2\nqobserve h0, q0\nhalt\n";
    let result = on_dynamic(source, 2);
    assert_eq!(dist(&result), vec![(0, 1.0)]);
    let d = &result.ctx.deferral;
    assert_eq!((d.conditioned_uses, d.conditioned_gates, d.uses), (1, 1, 0));
    assert_eq!(result.ctx.postselection.outcomes, 0, "every shot kept");
    let static_run = try_on_mock(source, 2, None).unwrap();
    assert_eq!(static_run.ctx.postselection.outcomes, 1);
}

/// A correction after the measured qubit was reset: the qubit no longer
/// holds the outcome, but its classical bit does.
#[test]
fn a_correction_after_a_reset_is_a_conditioned_gate() {
    let source = "ildi r0, 0\nqprep q0, bell\nqmeas r2, q0, r0\nqreset q0, q0, r0\n\
                  ishl r3, r2, 1\nqflip q0, q0, r3\nqobserve h0, q0\nhalt\n";
    let result = on_dynamic(source, 2);
    assert_eq!(dist(&result), vec![(0, 1.0)], "qubit 1 corrected to 0 on every shot");
    assert_eq!(result.ctx.deferral.conditioned_gates, 1);
    let static_run = try_on_mock(source, 2, None).unwrap();
    assert_eq!(static_run.ctx.deferral.uses, 0, "the reset qubit holds no outcome");
    assert_eq!(static_run.ctx.postselection.outcomes, 1);
}

/// Operand-corrected teleportation: conditioned gates, every shot kept,
/// Bob's qubit reads 0.
#[test]
fn teleportation_corrections_are_conditioned_gates() {
    let result = on_dynamic(
        "ildi r0, 0\nildi r1, 1\nildi r2, 2\nildi r5, 4\nfldi f0, 1\nfldi f1, -1\n\
         qprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\nqrot q0, q0, r2, y, f0\n\
         qcnot q0, q0, r2, r0\nqhadm q0, q0, r5\nqmeas r3, q0, r0\nqmeas r4, q0, r2\n\
         ishl r6, r3, 1\nishl r7, r4, 1\nqflip q0, q0, r6\nqphase q0, q0, r7\n\
         qrot q0, q0, r1, y, f1\nqobserve h0, q0\nhalt\n",
        3,
    );
    let d = dist(&result);
    for &(outcome, prob) in &d {
        assert!(outcome & 2 == 0 || prob < 1e-9, "{outcome}: {prob}");
    }
    assert_eq!(d.len(), 4, "{d:?}");
    let deferral = &result.ctx.deferral;
    assert_eq!((deferral.conditioned_uses, deferral.uses), (2, 0));
    assert_eq!(result.ctx.postselection.outcomes, 0);
}

/// A branch is not a gate: the VM runs one path, so it is postselected
/// even on a device with dynamic circuits.
#[test]
fn a_branch_is_still_postselected() {
    let result = on_dynamic(
        "ildi r0, 0\nqprep q0, bell\nqmeas r1, q0, r0\njif r1, out\nqobserve h0, q0\nout:\nhalt\n",
        2,
    );
    assert_eq!(dist(&result), vec![(0, 1.0)]);
    assert_eq!(result.ctx.postselection.outcomes, 1);
    // The note says why the device's feedback did not serve.
    let note = result.notes.iter().find(|n| n.contains("postselection")).expect("a note");
    assert!(note.contains("only a qflip, qphase or qhadm whose mask is outcomes"), "{note}");
    assert!(!note.contains("no mid-circuit feedback"), "{note}");
    // Without dynamic circuits, the device has none.
    let source =
        "ildi r0, 0\nqprep q0, bell\nqmeas r1, q0, r0\njif r1, out\nqobserve h0, q0\nout:\nhalt\n";
    let plain = try_on_mock(source, 2, None).expect("run");
    let note = plain.notes.iter().find(|n| n.contains("postselection")).expect("a note");
    assert!(note.contains("no mid-circuit feedback"), "{note}");
}

/// The mock has one named device.
#[test]
fn an_unknown_mock_device_is_refused() {
    let err = try_on_mock("halt\n", 2, Some("fast")).err().expect("refused");
    assert!(err.to_string().contains("unknown mock device 'fast'"), "{err}");
}

/// The gap report names the conditioned gates.
#[test]
fn the_gap_report_counts_conditioned_gates() {
    let result = on_dynamic(
        "ildi r0, 0\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqmeas r2, q0, r0\n\
         qflip q0, q0, r2\nqobserve h0, q0\nhalt\n",
        2,
    );
    let lines = cqam_run::report::gap_lines(&result.ctx, false);
    assert!(
        lines.iter().any(|l| l
            == "  dynamic circuit (native feedback): 1 use of outcomes made 1 gate conditioned \
                on them inside the circuit"),
        "{lines:#?}"
    );
}

/// What the tracker knows after a correction the device conditions on an
/// outcome does not depend on the outcome: a Z changes nothing it reads,
/// and an X forgets its target either way. So qinfo's result does not owe
/// the outcome, and a branch on it is not postselected. A rotation of the
/// qubit an outcome chose does depend on it.
#[test]
fn qinfo_owes_nothing_to_a_conditioned_correction() {
    let corrected = |correction: &str| {
        format!(
            "ildi r0, 0\nildi r3, 3\nfldi f0, 1\nqprep q0, zero\nqhadm q0, q0, r3\n\
             qmeas r1, q0, r0\n{correction}\nqinfo r5, q0, known, r0\nqinfo r6, q0, values, r0\n\
             jif r6, out\nqobserve h0, q0\nout:\nhalt\n"
        )
    };
    // Z on qubit 2 (known), X on qubit 1 (not known), X on qubit 2 (known).
    for correction in ["ishl r2, r1, 2\nqphase q0, q0, r2", "ishl r2, r1, 1\nqflip q0, q0, r2"] {
        let result = on_dynamic(&corrected(correction), 3);
        assert_eq!(result.ctx.deferral.conditioned_uses, 1, "{correction}");
        assert!(!result.ctx.iregs.tag(5).is_measured(), "{correction}");
        assert_eq!(result.ctx.postselection.outcomes, 0, "{correction}");
    }
    let result = on_dynamic(&corrected("ishl r2, r1, 2\nqflip q0, q0, r2"), 3);
    assert!(!result.ctx.iregs.tag(6).is_measured());
    assert_eq!(result.ctx.iregs.get(5).unwrap() & 4, 0, "qubit 2 forgotten");
    // A rotation of the qubit the outcome chose: qubit 0 or 1 forgotten.
    let result = on_dynamic(&corrected("qrot q0, q0, r1, x, f0"), 3);
    assert!(result.ctx.iregs.tag(5).is_measured());
}

/// A mask kept in CMEM and read back is still exactly the outcome: a
/// conditioned gate on a dynamic device, a controlled one on a device
/// without feedback. Through an address an outcome chose, it is not.
#[test]
fn a_mask_copied_through_cmem_stays_exact() {
    let copied = |store: &str, load: &str| {
        format!(
            "ildi r0, 0\nildi r5, 300\nqprep q0, bell\nqmeas r1, q0, r0\nishl r1, r1, 1\n\
             {store}\n{load}\nqflip q0, q0, r2\nqobserve h0, q0\nhalt\n"
        )
    };
    for (store, load) in [("istr r1, 300", "ildm r2, 300"), ("istrx r1, r5", "ildx r2, r5")] {
        let source = copied(store, load);
        let result = on_dynamic(&source, 2);
        let d = dist(&result);
        assert!(d.iter().all(|&(k, p)| k & 1 == 0 || p < 1e-9), "{store}, {load}: {d:?}");
        assert_eq!(result.ctx.deferral.conditioned_uses, 1, "{store}, {load}");
        assert_eq!(result.ctx.postselection.outcomes, 0, "{store}, {load}");
        let deferred = try_on_mock(&source, 2, None).expect("run");
        assert_eq!(deferred.ctx.deferral.uses, 1, "{store}, {load}");
    }
    // The outcome picks the cell: the value loaded is not the outcome.
    let chosen = copied("iadd r6, r5, r1\nistrx r1, r6", "ildx r2, r6");
    let result = on_dynamic(&chosen, 2);
    assert_eq!(result.ctx.deferral.conditioned_uses, 0);
    assert!(result.ctx.postselection.outcomes > 0);
}
