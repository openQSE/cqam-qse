//! cqam-run's command line and configuration.

use std::process::Command;

use cqam_run::simconfig::SimConfig;

const PROGRAM: &str = "qprep q0, uniform\nqobserve h0, q0\nhalt\n";

/// Run the binary on `PROGRAM` with `args`: (exit status, stdout, stderr).
fn cli(args: &[&str]) -> (Option<i32>, String, String) {
    let dir = std::env::temp_dir().join(format!("cqam-run-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("uniform.cqam");
    std::fs::write(&path, PROGRAM).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run")).arg(&path).args(args).output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn a_config_shows_its_credentials_as_stars() {
    let config = SimConfig {
        ibm_token: Some("ibm-SECRET".into()),
        ionq_api_key: Some("ionq-SECRET".into()),
        iqm_token: Some("iqm-SECRET".into()),
        ..SimConfig::default()
    };
    let shown = format!("{:?}", config);
    assert!(!shown.contains("SECRET"), "{}", shown);
    assert_eq!(shown.matches("\"***\"").count(), 3, "{}", shown);
}

#[test]
fn verbose_output_shows_no_credential() {
    let (status, _, stderr) = cli(&[
        "--verbose",
        "--ibm-token",
        "ibm-SECRET",
        "--ionq-api-key",
        "ionq-SECRET",
        "--iqm-token",
        "iqm-SECRET",
    ]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(stderr.contains("Config: "), "{}", stderr);
    assert!(!stderr.contains("SECRET"), "{}", stderr);
}

/// Load `content` as a config file.
fn load_config(name: &str, content: &str) -> Result<SimConfig, String> {
    let dir = std::env::temp_dir().join(format!("cqam-run-config-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    SimConfig::load(path.to_str().unwrap()).map_err(|e| e.to_string())
}

#[test]
fn a_misspelt_config_key_is_an_error() {
    let err = load_config("typo.toml", "max_cycle = 5\n").unwrap_err();
    assert!(err.contains("unknown field `max_cycle`"), "{}", err);
    // Credentials are not read from files.
    let err = load_config("token.toml", "ibm_token = \"abc\"\n").unwrap_err();
    assert!(err.contains("unknown field `ibm_token`"), "{}", err);
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/example_config.toml");
    assert_eq!(SimConfig::load(example).unwrap().max_cycles, Some(500));
}

#[test]
fn the_help_gives_the_shot_budgets_in_use() {
    use cqam_run::simconfig::{DEFAULT_MOCK_QPU_SHOTS, DEFAULT_QPU_SHOTS};
    let (_, _, help) = cli(&["--help"]);
    let shown = format!("(default: {}; mock: {})", DEFAULT_QPU_SHOTS, DEFAULT_MOCK_QPU_SHOTS);
    assert!(help.contains(&shown), "{}", help);
    // `--verbose` prints the configuration before the run starts (or fails,
    // for a provider this build does not include).
    for (backend, budget) in [("mock", DEFAULT_MOCK_QPU_SHOTS), ("ionq", DEFAULT_QPU_SHOTS)] {
        let (_, _, stderr) = cli(&["--backend", backend, "--verbose"]);
        assert!(stderr.contains(&format!("shot_budget: {},", budget)), "{}", stderr);
    }
}

#[test]
fn a_seeded_run_repeats() {
    let dir = std::env::temp_dir().join(format!("cqam-run-seed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sample.cqam");
    std::fs::write(&path, "#! qubits 16\nqprep q0, uniform\nqobserve h0, q0, sample\nhalt\n")
        .unwrap();
    let h0 = |seed: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
            .arg(&path)
            .args(["--print-final-state", "--seed", seed])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        stdout.lines().find(|l| l.trim_start().starts_with("H0 =")).unwrap().to_string()
    };
    assert_eq!(h0("7"), h0("7"));
    assert_ne!(h0("7"), h0("8"));
    let (status, _, stderr) = cli(&["--seed", "x"]);
    assert_eq!(status, Some(1));
    assert!(stderr.contains("--seed"), "{}", stderr);
}
