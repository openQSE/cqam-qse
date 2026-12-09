//! The decoherence monitor on a QPU: there is no purity to read, so the
//! ideal monitor leaves df unknown; the predicted one estimates each
//! register's success probability from the device's calibration.

use cqam_circuit::CircuitBackend;
use cqam_core::complex::C64;
use cqam_core::config::DecoherenceMonitor;
use cqam_core::error::CqamError;
use cqam_core::instruction::DistId;
use cqam_core::native_ir::NativeGateSet;
use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_qpu::mock::{MockCalibrationData, MockQpuBackend};
use cqam_qpu::traits::{ConnectivityGraph, ConvergenceCriterion};
use cqam_run::runner::run_program_with_config;
use cqam_run::shot::RunResult;
use cqam_run::simconfig::{BackendChoice, SimConfig};

const H: [C64; 4] = {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [C64(s, 0.0), C64(s, 0.0), C64(s, 0.0), C64(-s, 0.0)]
};

fn backend(predicted: bool) -> CircuitBackend<MockQpuBackend> {
    let qpu = MockQpuBackend::with_config(
        ConnectivityGraph::all_to_all(8),
        NativeGateSet::Superconducting,
        8,
        MockCalibrationData::default(),
        Some(42),
    );
    let mut backend = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 8192);
    backend.set_predicted_monitor(predicted);
    backend
}

#[test]
fn a_qpu_reports_no_purity_and_no_estimate_unless_asked() {
    let mut b = backend(false);
    assert!(!b.reports_purity());
    let (h, r) = b.prep(DistId::Zero, 2, false).unwrap();
    assert_eq!(r.esp, None);
    let (_, r) = b.apply_single_gate(h, 0, &H).unwrap();
    assert_eq!(r.esp, None);
}

#[test]
fn the_estimate_follows_the_register_through_its_operations() {
    let mut b = backend(true);
    // |00> needs no gate.
    let (h, r) = b.prep(DistId::Zero, 2, false).unwrap();
    assert_eq!(r.esp, Some(1.0));
    // H: a few single-qubit native gates at error 1e-3.
    let (h, r) = b.apply_single_gate(h, 0, &H).unwrap();
    let after_h = r.esp.unwrap();
    assert!(after_h < 1.0 && after_h > 0.99, "{}", after_h);
    assert_eq!(b.esp(h), Some(after_h));
    // A mid-circuit readout at error 1e-2.
    let (h, m) = b.measure_qubit(h, 0).unwrap();
    let after_m = m.esp.unwrap();
    assert!((after_m - after_h * 0.99).abs() < 1e-12, "{} vs {}", after_m, after_h * 0.99);
    // qtensor multiplies the two registers' estimates; qptrace keeps them.
    let (g, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (g, r) = b.apply_single_gate(g, 0, &H).unwrap();
    let other = r.esp.unwrap();
    let (t, r) = b.tensor_product(h, g).unwrap();
    assert!((r.esp.unwrap() - after_m * other).abs() < 1e-12);
    let (_, r) = b.partial_trace(t, 2).unwrap();
    assert!((r.esp.unwrap() - after_m * other).abs() < 1e-12);
}

/// The mock QPU, with `monitor` and the fidelity check at `threshold`.
fn mock(monitor: DecoherenceMonitor, threshold: f64) -> SimConfig {
    SimConfig {
        fidelity_threshold: Some(threshold),
        monitor: Some(monitor),
        rng_seed: Some(42),
        backend: Some(BackendChoice::Qpu {
            provider: "mock".to_string(),
            device: None,
            shot_budget: 8192,
            convergence: ConvergenceCriterion::default(),
        }),
        ..SimConfig::default()
    }
}

fn run(source: &str, config: &SimConfig) -> Result<RunResult, CqamError> {
    run_program_with_config(parse_program(source).expect("parse").instructions, config)
}

/// A gate, then a branch on df.
const DF_AFTER_A_GATE: &str = "#! qubits 2\nqprep q0, zero\nildi r0, 1\nqhadm q0, q0, r0\n\
                               jmpf df, decohered\ndecohered:\nqobserve h0, q0\nhalt\n";

#[test]
fn branching_on_an_unknown_df_stops_the_run() {
    let err = run(DF_AFTER_A_GATE, &mock(DecoherenceMonitor::Ideal, 0.95)).err();
    match err {
        Some(CqamError::MonitorUnavailable { ref instruction, ref monitor }) => {
            assert!(instruction.starts_with("jmpf df"), "{}", instruction);
            assert_eq!(monitor, "ideal");
        }
        other => panic!("expected MonitorUnavailable, got {:?}", other),
    }
    // Right after a preparation df is known to be 0, and after an
    // observation, 1.
    let known =
        "#! qubits 2\nqprep q0, zero\njmpf df, a\na:\nqobserve h0, q0\njmpf df, b\nb:\nhalt\n";
    assert!(run(known, &mock(DecoherenceMonitor::Ideal, 0.95)).is_ok());
}

#[test]
fn the_predicted_monitor_reads_a_qpu_register() {
    // The estimate is below 1 after the gate, so df is set; at threshold 0
    // nothing traps.
    let result = run(DF_AFTER_A_GATE, &mock(DecoherenceMonitor::Predicted, 0.0)).unwrap();
    let stats = result.ctx().monitor_stats;
    assert_eq!((stats.read, stats.unread), (1, 0));
    assert!(result.ctx().psw.df);
    // At a threshold above the estimate the trap fires and, unhandled,
    // halts the run.
    let result = run(DF_AFTER_A_GATE, &mock(DecoherenceMonitor::Predicted, 0.9999)).unwrap();
    assert_eq!(result.ctx().monitor_stats.below, 1);
    assert_eq!(result.ctx().unhandled_traps.len(), 1);
}

#[test]
fn a_handler_that_cannot_fire_is_noted() {
    let source = "#! qubits 2\nsetiv quantum_error, on_error\nqprep q0, zero\nildi r0, 1\n\
                  qhadm q0, q0, r0\nqobserve h0, q0\nhalt\non_error:\nreti\n";
    let result = run(source, &mock(DecoherenceMonitor::Ideal, 0.95)).unwrap();
    assert_eq!(result.ctx().monitor_stats.unread, 1);
    assert!(
        result.notes.iter().any(|n| n.starts_with("the program handles QuantumError")),
        "{:?}",
        result.notes
    );
    let result = run(source, &mock(DecoherenceMonitor::Predicted, 0.95)).unwrap();
    assert!(result.notes.is_empty(), "{:?}", result.notes);
}
