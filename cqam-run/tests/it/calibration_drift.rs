//! `--calibration`: the predicted monitor estimates from another profile
//! than the noise the run simulates, as a calibration that has drifted
//! from the device does.

use cqam_core::config::DecoherenceMonitor;
use cqam_core::error::CqamError;
use cqam_run::runner::run_program_with_config;
use cqam_run::simconfig::SimConfig;

/// The predicted monitor's reading after ten gates, under superconducting
/// noise, with `calibration`.
fn estimate(calibration: Option<&str>, noise: Option<&str>) -> Result<f64, CqamError> {
    let source = format!(
        "ildi r1, 1\nqprep q0, zero\n{}qinfof f0, q0\nqobserve h0, q0\nhalt\n",
        "qflip q0, q0, r1\n".repeat(10)
    );
    let config = SimConfig {
        default_qubits: Some(1),
        rng_seed: Some(1),
        noise_model: noise.map(str::to_string),
        monitor: Some(DecoherenceMonitor::Predicted),
        calibration: calibration.map(str::to_string),
        fidelity_threshold: Some(0.0),
        ..SimConfig::default()
    };
    let program = cqam_core::parser::parse_program(&source).expect("parse").instructions;
    let result = run_program_with_config(program, &config)?;
    Ok(result.ctx.fregs.get(0).unwrap())
}

#[test]
fn the_estimate_follows_the_calibration() {
    let own = estimate(None, Some("superconducting")).unwrap();
    let same = estimate(Some("superconducting"), Some("superconducting")).unwrap();
    assert!((own - same).abs() < 1e-12, "{own} vs {same}");
    // Trapped-ion gates are better: a calibration from them is optimistic.
    let drifted = estimate(Some("trapped-ion"), Some("superconducting")).unwrap();
    assert!(drifted > own, "{drifted} vs {own}");
}

#[test]
fn a_calibration_needs_noise() {
    let err = estimate(Some("trapped-ion"), None).unwrap_err().to_string();
    assert!(err.contains("it needs --noise"), "{err}");
}
