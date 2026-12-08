//! Every example program runs on the simulator and prints what the
//! `# expect:` lines of its source say; so does every program under
//! `tests/programs` (see [`crate::program_checks`]).

use std::path::PathBuf;

use crate::program_checks::{check_all, header, programs};

/// The programs that say nothing of their output.
fn without_expectations(paths: &[PathBuf]) -> Vec<String> {
    paths
        .iter()
        .filter(|path| header(&std::fs::read_to_string(path).unwrap()).expect.is_empty())
        .map(|path| format!("{}: no `# expect:` line", path.display()))
        .collect()
}

#[test]
fn every_example_runs_and_prints_what_it_expects() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let paths = programs(&root);
    assert!(paths.len() >= 40, "{} programs", paths.len());
    let mut failures = without_expectations(&paths);
    failures.extend(check_all(&paths));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_test_program_passes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/programs");
    let paths = programs(&root);
    assert!(!paths.is_empty());
    let mut failures = without_expectations(&paths);
    failures.extend(check_all(&paths));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
