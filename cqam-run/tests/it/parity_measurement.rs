//! `qmeasp` on the mock QPU, which runs the trait's default: a CNOT ladder
//! around one readout.

use cqam_circuit::CircuitBackend;
use cqam_core::instruction::DistId;
use cqam_core::native_ir::NativeGateSet;
use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::register::HybridValue;
use cqam_qpu::mock::{MockCalibrationData, MockQpuBackend};
use cqam_qpu::traits::{ConnectivityGraph, ConvergenceCriterion};
use cqam_run::runner::run_program_with_config;
use cqam_run::simconfig::{BackendChoice, SimConfig};

/// |++>, its parity, then H on both: each parity sector's superposition
/// maps to |00> +- |11>, so only 00 and 11 appear; had the measurement
/// read both qubits, all four would.
const SECTORS: &str = "#! qubits 2\nqprep q0, uniform\nildi r1, 3\nqmeasp r0, q0, r1\n\
                       qhadm q0, q0, r1\nqobserve h0, q0\nhalt\n";

fn config(backend: Option<BackendChoice>) -> SimConfig {
    SimConfig { rng_seed: Some(3), backend, ..SimConfig::default() }
}

fn mock() -> Option<BackendChoice> {
    Some(BackendChoice::Qpu {
        provider: "mock".to_string(),
        device: None,
        shot_budget: 8192,
        convergence: ConvergenceCriterion::default(),
    })
}

/// The probability H0 gives each outcome.
fn distribution(choice: Option<BackendChoice>) -> [f64; 4] {
    let program = parse_program(SECTORS).expect("parse").instructions;
    let result = run_program_with_config(program, &config(choice)).expect("run");
    let HybridValue::Dist(entries) = result.ctx().hregs.get(0).unwrap() else {
        panic!("H0 is not a distribution");
    };
    let mut p = [0.0; 4];
    for (outcome, prob) in entries {
        p[*outcome as usize] += prob;
    }
    p
}

#[test]
fn the_ladder_keeps_each_parity_sector_coherent() {
    for choice in [None, mock()] {
        let p = distribution(choice.clone());
        assert!(p[1] + p[2] < 0.05, "{:?} on {:?}", p, choice);
        assert!((p[0] - 0.5).abs() < 0.05 && (p[3] - 0.5).abs() < 0.05, "{:?}", p);
    }
}

#[test]
fn the_ladders_cnots_count_in_the_estimate() {
    let qpu = MockQpuBackend::with_config(
        ConnectivityGraph::all_to_all(4),
        NativeGateSet::Superconducting,
        4,
        MockCalibrationData::default(),
        Some(42),
    );
    let mut b = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 8192);
    b.set_predicted_monitor(true);
    let (h, _) = b.prep(DistId::Zero, 3, false).unwrap();
    let (h, meas) = b.measure_qubit(h, 2).unwrap();
    let readout = meas.esp.unwrap();
    // Four CNOTs (two qubits onto the third, twice), each at least one
    // native two-qubit gate at error 1e-2, and a readout.
    let (_, parity) = b.measure_parity(h, 0b111).unwrap();
    let after = parity.esp.unwrap() / readout;
    assert!(after < readout * 0.99f64.powi(4) + 1e-12, "{} vs {}", after, readout);
    assert!(after > readout * 0.9, "{}", after);
}
