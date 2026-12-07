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
