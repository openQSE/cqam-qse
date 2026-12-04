//! CLI integration tests for `cqam2qasm`: verifies end-to-end QASM output.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// `cqam2qasm tests/data/sample.cqam` writes `tests/data/expected.qasm`.
/// The test runs the binary cargo built for it, and writes outside the
/// source tree.
#[test]
fn test_cqam2qasm_cli_output() {
    let test_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let input_path = test_dir.join("sample.cqam");
    let expected = fs::read_to_string(test_dir.join("expected.qasm")).unwrap();

    let out_dir = std::env::temp_dir().join(format!("cqam2qasm-cli-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let output_path = out_dir.join("output.qasm");

    let status = Command::new(env!("CARGO_BIN_EXE_cqam2qasm"))
        .arg(&input_path)
        .arg("--out")
        .arg(&output_path)
        .status()
        .expect("Failed to execute cqam2qasm CLI");
    assert!(status.success(), "CLI execution failed");

    let output = fs::read_to_string(&output_path).expect("Failed to read output.qasm");
    fs::remove_dir_all(&out_dir).unwrap();
    assert_eq!(output, expected);
}
