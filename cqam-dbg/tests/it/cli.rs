//! cqam-dbg's command line. The options it shares with cqam-run
//! (`cqam_run::cli::SimArgs`) are tested in cqam-run; these check that the
//! debugger takes them. None of them gets as far as the terminal UI.

use std::process::Command;

/// Run the binary with `args`: (exit status, stdout, stderr).
fn dbg(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-dbg")).args(args).output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn the_debugger_takes_the_shared_options() {
    let (status, help, _) = dbg(&["--help"]);
    assert_eq!(status, Some(0));
    for option in [
        "--config",
        "--qubits",
        "--max-cycles",
        "--density-matrix",
        "--max-dm-gib",
        "--noise",
        "--noise-method",
        "--seed",
    ] {
        assert!(help.contains(option), "{} is not in the help:\n{}", option, help);
    }
    assert!(help.contains("'help trap'"), "{}", help);
}

#[test]
fn a_bad_command_line_stops_before_the_debugger_starts() {
    let (status, _, stderr) = dbg(&["prog.cqam", "--noise-method", "trajectry"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("Unknown noise method 'trajectry'"), "{}", stderr);
    let (status, _, stderr) = dbg(&[]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("<FILE>"), "{}", stderr);
    let (status, _, stderr) = dbg(&["prog.cqam", "--config", "/nonexistent.toml"]);
    assert_eq!(status, Some(1));
    assert!(stderr.contains("Could not load config '/nonexistent.toml'"), "{}", stderr);
}
