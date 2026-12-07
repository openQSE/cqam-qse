//! Full test suite for example programs running through `CircuitBackend<MockQpuBackend>`.
//!
//! Each test loads a `.cqam` example file, runs it via `run_program_with_data()`
//! with `BackendChoice::Qpu { provider: "mock", .. }`, and asserts correctness.
//!
//! Tests are organized into three tiers:
//!   - Tier 1: Deterministic outcomes — exact register assertions.
//!   - Tier 2: Statistical outcomes — structural correctness (finite, non-zero, etc.)
//!   - Tier 3: Smoke tests — just verify no crash and halt flag is set.

use cqam_qpu::traits::ConvergenceCriterion;
use cqam_run::loader::load_program;
use cqam_run::runner::run_program_with_data;
use cqam_run::simconfig::{BackendChoice, SimConfig};

// =============================================================================
// Helpers
// =============================================================================

/// Resolve an example file path relative to the workspace root.
fn example_path(name: &str) -> String {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    format!("{manifest_dir}/../examples/{name}")
}

/// Mock QPU config. Uses None for default_qubits so the `#! qubits N` pragma
/// controls the register size. The MockQpuBackend supports up to 27 qubits.
fn mock_config() -> SimConfig {
    SimConfig {
        fidelity_threshold: None,
        max_cycles: Some(50_000),
        enable_interrupts: Some(true),
        default_qubits: None, // let pragma decide
        force_density_matrix: false,
        default_threads: None,
        file_qubits: None,
        file_threads: None,
        rng_seed: Some(42),
        shots: None,
        noise_model: None,
        noise_method: None,
        idle_noise: false,
        engine: None,
        precision: None,
        bell_pair_budget: None,
        backend: Some(BackendChoice::Qpu {
            provider: "mock".to_string(),
            device: None,
            shot_budget: 8192,
            convergence: ConvergenceCriterion::default(),
        }),
        ibm_token: None,
        ibm_optimization_level: None,
        qpu_timeout: None,
        max_density_matrix_gib: None,
        ionq_api_key: None,
        iqm_server_url: None,
        iqm_token: None,
    }
}

/// Load and run a program through the mock QPU backend.
///
/// Panics with a helpful message if the program errors.
fn run_mock(name: &str) -> cqam_run::shot::RunResult {
    let path = example_path(name);
    let parsed =
        load_program(&path).unwrap_or_else(|e| panic!("Failed to load '{}': {:?}", name, e));
    run_program_with_data(
        parsed.instructions,
        &mock_config(),
        &parsed.metadata,
        &parsed.data_section,
        &parsed.shared_section,
    )
    .unwrap_or_else(|e| panic!("Program '{}' returned error: {:?}", name, e))
}

// =============================================================================
// Tier 1: Deterministic assertions
// =============================================================================

/// Error detection: inject a bit-flip on qubit 1, detect, correct, verify.
///
/// The circuit is deterministic: error on qubit 1 -> syndrome = state 2 ->
/// correction -> final state = 0. Check R12 == 1 (correction succeeded).
#[test]
fn test_mock_error_detection() {
    let result = run_mock("basic/error_detection.cqam");
    let ctx = result.ctx();

    assert!(ctx.psw.trap_halt, "Program should halt cleanly");

    // R12 = (final_state == 0) ? 1 : 0  (program stores result of IEQ)
    // The program computes: R12 = IEQ(R11, R0) where R0=0 and R11=final measured state.
    // After correction, the state should be |000> = 0.
    // Due to mock QPU statistical sampling, the mode should still be 0.
    let success = ctx.iregs.get(12).unwrap();
    assert_eq!(success, 1, "Error correction should succeed (R12==1); got {}", success);
}

/// Reversible adder: PERMUTATION kernel on basis states.
///
/// Four tests exercise: basis state adder, modular addition, superposition
/// adder, and add-then-subtract identity. Expect at least 3 of 4 pass
/// (generous due to statistical sampling in the superposition test).
#[test]
fn test_mock_reversible_adder() {
    let result = run_mock("basic/reversible_adder.cqam");
    let ctx = result.ctx();

    assert!(ctx.psw.trap_halt, "Program should halt cleanly");

    // R14 = pass counter (counts how many of 4 tests passed)
    let passes = ctx.iregs.get(14).unwrap();
    assert_eq!(passes, 4, "All 4 reversible adder tests should pass; got R14={}", passes);
}

// =============================================================================
// Tier 2: Statistical assertions
// =============================================================================

/// QAOA: alternating cost/mixer unitaries, observe distribution, compute cost.
///
/// F7 = expected cost (mean of distribution) must be finite.
/// The program runs 3 QAOA rounds then measures.
#[test]
fn test_mock_qaoa() {
    let result = run_mock("intermediate/qaoa.cqam");
    let ctx = result.ctx();

    assert!(ctx.psw.trap_halt, "Program should halt cleanly");

    // F7 = expected cost (mean), should be finite
    let cost = ctx.fregs.get(7).unwrap();
    assert!(cost.is_finite(), "Expected cost F7 should be finite; got {}", cost);
}

/// VQE loop: variational eigensolver with classical optimization.
///
/// R2 = iteration count; must be > 0 (at least one VQE iteration ran).
#[test]
fn test_mock_vqe() {
    let result = run_mock("intermediate/vqe_loop.cqam");
    let ctx = result.ctx();

    assert!(ctx.psw.trap_halt, "Program should halt cleanly");

    // R2 = iteration counter
    let iters = ctx.iregs.get(2).unwrap();
    assert!(iters > 0, "VQE should complete at least 1 iteration; got R2={}", iters);
}

/// Phase estimation: QPE on 16 qubits, observe phase distribution.
///
/// F4 = mean phase index; must be finite.
#[test]
fn test_mock_phase_estimation() {
    let result = run_mock("intermediate/phase_estimation.cqam");
    let ctx = result.ctx();

    assert!(ctx.psw.trap_halt, "Program should halt cleanly");

    // F4 = mean phase index
    let mean_phase = ctx.fregs.get(4).unwrap();
    assert!(mean_phase.is_finite(), "Mean phase F4 should be finite; got {}", mean_phase);
}

// =============================================================================
// Tier 3: Smoke tests (just verify no crash)
// =============================================================================

/// Shor period-finding: QFT + phase oracle + classical post-processing.
#[test]
fn test_mock_shor_period() {
    let result = run_mock("intermediate/shor_period.cqam");
    let ctx = result.ctx();
    assert!(ctx.psw.trap_halt, "shor_period should halt cleanly");
}

/// Simon's algorithm (advanced): SAMPLE mode in a loop to collect equations.
#[test]
fn test_mock_simon_adv() {
    let result = run_mock("advanced_nothreads/simon.cqam");
    let ctx = result.ctx();
    assert!(ctx.psw.trap_halt, "simon (advanced) should halt cleanly");
}

/// Adaptive Grover: uses JMPF CF flag after QOBSERVE, 4 qubits.
#[test]
fn test_mock_adaptive_grover() {
    let result = run_mock("advanced_nothreads/adaptive_grover.cqam");
    let ctx = result.ctx();
    assert!(ctx.psw.trap_halt, "adaptive_grover should halt cleanly");
}
