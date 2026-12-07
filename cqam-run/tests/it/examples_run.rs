//! Every example program runs to completion on the simulator.

use std::path::PathBuf;
use std::process::Command;

/// The `.cqam` files of `examples/<dir>`, sorted.
fn programs(dir: &str) -> Vec<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples").join(dir);
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {}", dir.display(), e))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "cqam"))
        .collect();
    paths.sort();
    paths
}

#[test]
fn every_example_runs_on_the_simulator() {
    let mut failures = Vec::new();
    let mut ran = 0;
    for dir in ["basic", "intermediate", "advanced_nothreads", "threaded"] {
        for path in programs(dir) {
            let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
                .arg(&path)
                .args(["--seed", "1"])
                .output()
                .unwrap();
            ran += 1;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                failures.push(format!("{}: {}", path.display(), stderr.trim()));
            }
        }
    }
    assert!(ran > 60, "{ran} programs");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
