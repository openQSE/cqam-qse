//! Every example program runs on the simulator and prints what the
//! `# expect:` lines of its source say; so does every program under
//! `tests/programs` (see [`crate::program_checks`]).

use std::path::{Path, PathBuf};

use crate::program_checks::{check_all, header, programs};

/// The example directories written before `# expect:` lines: their
/// programs need none. They empty as their programs are rewritten.
const LEGACY: [&str; 4] = ["basic", "intermediate", "advanced_nothreads", "threaded"];

/// The programs under `root` that say nothing of their output, but for
/// those in the `exempt` directories.
fn without_expectations(root: &Path, paths: &[PathBuf], exempt: &[&str]) -> Vec<String> {
    paths
        .iter()
        .filter(|path| {
            let relative = path.strip_prefix(root).unwrap();
            let top = relative.components().next().unwrap().as_os_str().to_string_lossy();
            !exempt.contains(&top.as_ref())
        })
        .filter(|path| header(&std::fs::read_to_string(path).unwrap()).expect.is_empty())
        .map(|path| format!("{}: no `# expect:` line", path.display()))
        .collect()
}

#[test]
fn every_example_runs_and_prints_what_it_expects() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let paths = programs(&root);
    assert!(paths.len() >= 40, "{} programs", paths.len());
    let mut failures = without_expectations(&root, &paths, &LEGACY);
    failures.extend(check_all(&paths));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_test_program_passes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/programs");
    let paths = programs(&root);
    assert!(!paths.is_empty());
    let mut failures = without_expectations(&root, &paths, &[]);
    failures.extend(check_all(&paths));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
