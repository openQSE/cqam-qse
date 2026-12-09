//! The predicted decoherence monitor (`VmConfig::monitor`): the trap fires
//! when a register's estimated success probability falls below the
//! threshold, at a gate calibration alone determines.

use std::sync::Arc;

use cqam_core::complex::C64;
use cqam_core::config::DecoherenceMonitor;
use cqam_core::instruction::DistId;
use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::MaskableTrap;

fn noise() -> SuperconductingNoise {
    SuperconductingNoise { single_gate_error: 0.01, thermal_population: 0.0, ..Default::default() }
}

/// 30 Hadamards on one qubit: qprep at 0, ildi at 1, gate k at k + 1.
fn hadamards() -> String {
    format!("#! qubits 1\nqprep q0, zero\nildi r0, 1\n{}halt\n", "qhadm q0, q0, r0\n".repeat(30))
}

/// The pc of the instruction whose unhandled trap halted the run, if any.
fn trap_pc(monitor: DecoherenceMonitor, method: NoiseMethod, seed: u64) -> Option<usize> {
    let parsed = parse_program(&hadamards()).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.config.min_purity = 0.9;
    ctx.config.monitor = monitor;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(seed);
    backend.set_noise_model(Some(Arc::new(noise())), method);
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).expect("run");
    ctx.unhandled_traps
        .iter()
        .inspect(|t| assert_eq!(t.trap, MaskableTrap::QuantumError))
        .map(|t| t.pc)
        .next()
}

#[test]
fn the_predicted_monitor_traps_where_calibration_says() {
    // One gate's predicted chance of no error (the backend's own figure,
    // tested in cqam-sim).
    let mut b = SimulationBackend::new();
    b.set_noise_model(Some(Arc::new(noise())), NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let identity = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];
    let f = b.apply_single_gate(h, 0, &identity).unwrap().1.esp.unwrap();
    assert!(f < 0.99, "{}", f);
    // The first gate after which the estimated success probability is
    // below 0.9.
    let k = (1..=30).find(|&k| f.powi(k) < 0.9).unwrap() as usize;
    for method in [NoiseMethod::DensityMatrix, NoiseMethod::Trajectory] {
        for seed in [1, 2, 3] {
            let pc = trap_pc(DecoherenceMonitor::Predicted, method, seed);
            assert_eq!(pc, Some(k + 1), "{:?}, seed {}", method, seed);
        }
    }
}

#[test]
fn the_ideal_monitor_is_still_the_default() {
    assert_eq!(cqam_core::config::VmConfig::default().monitor, DecoherenceMonitor::Ideal);
    // Trajectories trap at their first jump, which depends on the draw.
    let pcs: Vec<_> = (1..=8)
        .map(|seed| trap_pc(DecoherenceMonitor::Ideal, NoiseMethod::Trajectory, seed))
        .collect();
    assert!(pcs.windows(2).any(|w| w[0] != w[1]), "{:?}", pcs);
}

#[test]
fn the_simulator_compares_the_predicted_monitor_with_the_ideal_one() {
    // One gate's predicted success, and the first gate whose estimate is
    // below 0.9.
    let mut b = SimulationBackend::new();
    b.set_noise_model(Some(Arc::new(noise())), NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let identity = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];
    let f = b.apply_single_gate(h, 0, &identity).unwrap().1.esp.unwrap();
    let k = (1..=30).find(|&k| f.powi(k) < 0.9).unwrap() as u64;

    // Interrupts off, so all 30 gates run, each read by both monitors.
    let run = |seed: u64| {
        let parsed = parse_program(&hadamards()).expect("parse");
        let mut ctx = ExecutionContext::new(parsed.instructions);
        ctx.config.min_purity = 0.9;
        ctx.config.enable_interrupts = false;
        let mut backend = SimulationBackend::new();
        backend.set_rng_seed(seed);
        backend.set_noise_model(Some(Arc::new(noise())), NoiseMethod::Trajectory);
        cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).expect("run");
        assert_eq!(ctx.monitor_stats.read, 30);
        ctx.monitor_stats.agreement
    };
    let runs: Vec<_> = (1..=40).map(run).collect();
    for a in &runs {
        assert_eq!(a.total(), 30);
        // The estimate only falls: the predicted monitor alarms from gate k
        // on, whatever the draw.
        assert_eq!(a.true_alarms + a.false_alarms, 31 - k, "{:?}", a);
        assert_eq!(a.first_predicted, runs[0].first_predicted);
        // A trajectory's record only grows: the ideal monitor alarms from
        // its first jump on, if it has one.
        assert_eq!(a.first_ideal.is_some(), a.true_alarms + a.missed > 0, "{:?}", a);
    }
    // At about 1% per gate, most of 30-gate runs have no jump (false
    // alarms only), and some do.
    let jumped = runs.iter().filter(|a| a.first_ideal.is_some()).count();
    assert!(jumped > 0 && jumped < 40, "{} of 40 runs jumped", jumped);
}
