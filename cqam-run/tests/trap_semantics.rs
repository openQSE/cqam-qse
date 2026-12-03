//! CQAM trap semantics in cqam-run: an unhandled trap halts the program and
//! is reported; a handler keeps it running; the binary exits with status 3.

use std::process::Command;

use cqam_core::parser::{parse_program, ProgramMetadata, PrivateSection, SharedSection};
use cqam_run::report::EXIT_UNHANDLED_TRAP;
use cqam_run::runner::run_program_with_data;
use cqam_run::simconfig::SimConfig;
use cqam_vm::isr::{MaskableTrap, UnhandledTrap};

const BELL: &str = "#! qubits 2
ILDI R1, 1
QPREP Q0, ZERO
QHADM Q0, Q0, R1
QCNOT Q0, Q0, R0, R1
QOBSERVE H0, Q0
HALT
";

fn noisy(method: &str) -> SimConfig {
    SimConfig {
        noise_model: Some("superconducting".into()),
        noise_method: Some(method.into()),
        rng_seed: Some(1),
        ..SimConfig::default()
    }
}

fn run(src: &str, config: &SimConfig) -> Vec<UnhandledTrap> {
    let parsed = parse_program(src).unwrap();
    let result = run_program_with_data(
        parsed.instructions,
        config,
        &ProgramMetadata { qubits: parsed.metadata.qubits, ..ProgramMetadata::default() },
        &parsed.data_section,
        &SharedSection::default(),
        &PrivateSection::default(),
    )
    .unwrap();
    result.ctx().unhandled_traps.clone()
}

#[test]
fn noise_below_the_fidelity_threshold_halts_at_the_cnot() {
    assert_eq!(
        run(BELL, &noisy("density-matrix")),
        vec![UnhandledTrap { trap: MaskableTrap::QuantumError, pc: 3, thread_id: 0 }]
    );
}

#[test]
fn a_handler_or_a_lower_threshold_avoids_the_halt() {
    let with_handler = format!("SETIV 1, recover\n{}LABEL: recover\nRETI\n", BELL);
    assert!(run(&with_handler, &noisy("density-matrix")).is_empty());

    let off = SimConfig { fidelity_threshold: Some(0.0), ..noisy("density-matrix") };
    assert!(run(BELL, &off).is_empty());
}

#[test]
fn trajectories_are_pure_so_the_check_cannot_fire() {
    assert!(run(BELL, &noisy("trajectory")).is_empty());
}

#[test]
fn config_files_keep_the_default_threshold_unless_they_set_it() {
    let omitted: SimConfig = toml::from_str("max_cycles = 50\n").unwrap();
    assert_eq!(omitted.fidelity_threshold, Some(0.95));
    let disabled: SimConfig = toml::from_str("fidelity_threshold = 0.0\n").unwrap();
    assert_eq!(disabled.fidelity_threshold, Some(0.0));
}

#[test]
fn idle_noise_is_off_unless_the_config_turns_it_on() {
    assert!(!SimConfig::default().idle_noise);
    let omitted: SimConfig = toml::from_str("max_cycles = 50\n").unwrap();
    assert!(!omitted.idle_noise);
    let on: SimConfig = toml::from_str("idle_noise = true\n").unwrap();
    assert!(on.idle_noise);
}

#[test]
fn density_matrix_limit_setting() {
    let default = SimConfig::default();
    assert_eq!(default.density_matrix_limit(), Some(8 << 30));
    let half: SimConfig = toml::from_str("max_density_matrix_gib = 0.5\n").unwrap();
    assert_eq!(half.density_matrix_limit(), Some(1 << 29));
    let unlimited = SimConfig { max_density_matrix_gib: Some(0.0), ..SimConfig::default() };
    assert_eq!(unlimited.density_matrix_limit(), None);

    // 1 GiB limit: a 14-qubit density matrix (4 GiB) is refused before allocation.
    let parsed = parse_program("#! qubits 14\nQPREP Q0, ZERO\nHALT\n").unwrap();
    let config = SimConfig {
        force_density_matrix: true,
        max_density_matrix_gib: Some(1.0),
        ..SimConfig::default()
    };
    let err = run_program_with_data(
        parsed.instructions,
        &config,
        &parsed.metadata,
        &parsed.data_section,
        &SharedSection::default(),
        &PrivateSection::default(),
    )
    .err()
    .expect("QPREP over the limit must fail");
    assert!(err.to_string().contains("14-qubit density matrix"), "{}", err);
}

#[test]
fn binary_reports_unhandled_traps_and_exits_with_status_3() {
    let dir = std::env::temp_dir().join(format!("cqam-run-traps-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bell.cqam");
    std::fs::write(&path, BELL).unwrap();
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_cqam-run"))
            .arg(&path)
            .args(extra)
            .output()
            .unwrap()
    };

    let clean = run(&[]);
    assert_eq!(clean.status.code(), Some(0));

    let halted = run(&["--noise", "superconducting", "--noise-method", "density-matrix"]);
    assert_eq!(halted.status.code(), Some(EXIT_UNHANDLED_TRAP));
    let stderr = String::from_utf8_lossy(&halted.stderr);
    assert!(stderr.contains("unhandled QuantumError trap at PC 3 halted thread 0"), "{}", stderr);
    assert!(stderr.contains("SETIV 1"), "{}", stderr);
}
