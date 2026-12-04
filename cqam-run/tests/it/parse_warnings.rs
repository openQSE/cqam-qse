//! cqam-run prints the parser's warnings and runs the program anyway.

use std::process::Command;

#[test]
fn binary_prints_parse_warnings() {
    let dir = std::env::temp_dir().join(format!("cqam-run-warnings-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("self_swap.cqam");
    std::fs::write(&path, "qprep q0, zero\nqxch q0, q0\nhalt\n").unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run")).arg(&path).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(&format!(
            "warning: {}: line 2: qxch q0, q0 swaps a register with itself; it is a nop",
            path.display()
        )),
        "{stderr}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
