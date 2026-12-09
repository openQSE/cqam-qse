//! `qinfo ..., erased` reads the qubits whose erasure the device heralded
//! since the register's preparation.

use std::sync::Arc;

use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;

/// Run `source` on 3 qubits where every gate erases each qubit it touches
/// and the device heralds every erasure.
fn run(source: &str, method: NoiseMethod) -> Result<ExecutionContext, String> {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.config.min_purity = 0.0;
    ctx.config.default_qubits = 3;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(5);
    let noise = SuperconductingNoise {
        leakage_rate: 1.0,
        erasure_herald_efficiency: 1.0,
        ..Default::default()
    };
    backend.set_noise_model(Some(Arc::new(noise)), method);
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend)
        .map(|_| ctx)
        .map_err(|e| e.to_string())
}

const PROGRAM: &str = "ildi r0, 0\nildi r1, 2\nqprep q0, zero\nqflip q0, q0, r1\n\
                       qinfo r2, q0, erased, r0\nqobserve h0, q0\nhalt\n";

#[test]
fn qinfo_reads_the_heralded_qubits() {
    let ctx = run(PROGRAM, NoiseMethod::Trajectory).unwrap();
    // qflip's mask 2 is qubit 1, the only one a gate touched.
    assert_eq!(ctx.iregs.get(2).unwrap(), 0b010);
}

#[test]
fn the_density_matrix_method_has_no_heralds_to_read() {
    let err = run(PROGRAM, NoiseMethod::DensityMatrix).err().expect("an error");
    assert!(err.contains("trajectory method"), "{err}");
}

#[test]
fn a_backend_without_noise_heralds_nothing() {
    let parsed = parse_program(PROGRAM).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    let mut backend = SimulationBackend::new();
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).unwrap();
    assert_eq!(ctx.iregs.get(2).unwrap(), 0);
}
