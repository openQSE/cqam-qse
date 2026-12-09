//! The trajectory noise method's decoherence monitor: a register stays a
//! pure state there, so its first quantum jump since its preparation sets DF
//! and, under a fidelity threshold, raises the quantum-error trap.

use std::sync::Arc;

use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::MaskableTrap;

/// 30 Hadamards on one qubit (an even number: the state returns to |0>).
fn hadamards() -> String {
    format!("#! qubits 1\nqprep q0, zero\nildi r0, 1\n{}halt\n", "qhadm q0, q0, r0\n".repeat(30))
}

/// Run `source` with `min_purity`, under depolarizing noise of 3/4 per gate
/// (none at preparation) by `method`, or noiseless.
fn run(source: &str, min_purity: f64, method: Option<NoiseMethod>) -> ExecutionContext {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.config.min_purity = min_purity;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(2);
    if let Some(method) = method {
        let noise = SuperconductingNoise {
            single_gate_error: 0.75,
            thermal_population: 0.0,
            ..SuperconductingNoise::default()
        };
        backend.set_noise_model(Some(Arc::new(noise)), method);
    }
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).expect("run");
    ctx
}

#[test]
fn a_jump_sets_df_under_the_trajectory_method() {
    let ctx = run(&hadamards(), 0.0, Some(NoiseMethod::Trajectory));
    assert!(ctx.psw.df, "30 gates of depolarizing 3/4 and no jump: 4^-30");
    assert!(ctx.unhandled_traps.is_empty());
    // Without noise there is nothing to see.
    assert!(!run(&hadamards(), 0.0, None).psw.df);
}

#[test]
fn a_jump_raises_the_quantum_error_trap() {
    let ctx = run(&hadamards(), 0.6, Some(NoiseMethod::Trajectory));
    let [trap] = ctx.unhandled_traps.as_slice() else {
        panic!("one unhandled trap expected: {:?}", ctx.unhandled_traps)
    };
    assert_eq!(trap.trap, MaskableTrap::QuantumError);
    // The first jump, not the end of the program, halted it.
    assert!(trap.pc < 32, "pc {}", trap.pc);
    // The density-matrix method traps on the purity, as before (one gate
    // leaves the maximally mixed state, purity 1/2).
    let ctx = run(&hadamards(), 0.6, Some(NoiseMethod::DensityMatrix));
    assert_eq!(ctx.unhandled_traps.len(), 1);
    assert_eq!(ctx.unhandled_traps[0].trap, MaskableTrap::QuantumError);
}

#[test]
fn a_handler_sees_each_jump_after_its_return() {
    // The handler counts the trap's firings in r5 and returns. The record
    // only grows, so after the first jump every operation raises it again,
    // as a register below the purity threshold does.
    let source = format!(
        "#! qubits 1\nsetiv quantum_error, on_error\nildi r5, 0\nildi r6, 1\nqprep q0, zero\n\
         ildi r0, 1\n{}jmp end\non_error:\niadd r5, r5, r6\nreti\nend:\nhalt\n",
        "qhadm q0, q0, r0\n".repeat(30)
    );
    let ctx = run(&source, 0.5, Some(NoiseMethod::Trajectory));
    assert!(ctx.unhandled_traps.is_empty());
    let firings = ctx.iregs.get(5).unwrap();
    assert!(firings > 1 && firings <= 30, "{} firings", firings);
}
