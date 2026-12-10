//! Running `.cqam` programs and checking their output against the lines of
//! their source that say what they print:
//!
//! - `# expect: TEXT`: an output line contains TEXT. The lines are found in
//!   the order of the `# expect:` lines.
//! - `# args: ARGS`: the command-line arguments of the run (after
//!   `--seed 1`), such as `--noise depolarizing`.
//! - `# also: ARGS`: one more run, with these arguments instead (after
//!   `--seed 1`), such as `--qubits 6`. It must print `check: ok`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What a program's source says about its runs.
#[derive(Debug, Default, PartialEq)]
pub struct Header {
    /// Text the output contains, in order.
    pub expect: Vec<String>,
    /// The arguments of the run.
    pub args: Vec<String>,
    /// The arguments of each further run.
    pub also: Vec<Vec<String>>,
}

/// The `# expect:`, `# args:` and `# also:` lines of `source`.
pub fn header(source: &str) -> Header {
    let mut header = Header::default();
    let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    for line in source.lines().map(str::trim) {
        if let Some(text) = line.strip_prefix("# expect:") {
            header.expect.push(text.trim().to_string());
        } else if let Some(args) = line.strip_prefix("# args:") {
            header.args.extend(words(args));
        } else if let Some(args) = line.strip_prefix("# also:") {
            header.also.push(words(args));
        }
    }
    header
}

/// The `.cqam` files under `dir`, recursively, sorted.
pub fn programs(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {}", dir.display(), e)) {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(programs(&path));
        } else if path.extension().is_some_and(|x| x == "cqam") {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// The standard output of cqam-run on `path` with `--seed 1` and `args`,
/// or why the run failed. It runs in the repository root, where a
/// program's profile paths (`--noise examples/noise_profiles/...`) start.
fn run(path: &Path, args: &[String]) -> Result<String, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .arg(path)
        .args(["--seed", "1"])
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{:?} failed: {}", args, stderr.trim()));
    }
    Ok(stdout)
}

/// The first of `expected` that `output` lacks, each looked for after the
/// line where the one before it was found.
fn missing<'a>(output: &str, expected: &'a [String]) -> Option<&'a str> {
    let mut lines = output.lines();
    expected.iter().find(|text| !lines.any(|line| line.contains(text.as_str()))).map(String::as_str)
}

/// Run `path` as its header says and check what it prints.
pub fn check(path: &Path) -> Result<(), String> {
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let header = header(&source);
    let output = run(path, &header.args)?;
    if let Some(text) = missing(&output, &header.expect) {
        return Err(format!("no line with {:?} in:\n{}", text, output));
    }
    for args in &header.also {
        let output = run(path, args)?;
        if missing(&output, &["check: ok".to_string()]).is_some() {
            return Err(format!("{:?}: no \"check: ok\" in:\n{}", args, output));
        }
    }
    Ok(())
}

/// Check every program in `paths`, several at a time: each failure as
/// "path: reason".
pub fn check_all(paths: &[PathBuf]) -> Vec<String> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = paths.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = paths
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .filter_map(|p| check(p).err().map(|e| format!("{}: {}", p.display(), e)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

#[test]
fn headers_and_ordered_expectations() {
    let source = "# t.cqam\n# expect: a = 1\n# args: --noise x\n  # expect: check: ok\n\
                  # also: --qubits 6\n# also: --backend mock\nhalt\n";
    let h = header(source);
    assert_eq!(h.expect, ["a = 1", "check: ok"]);
    assert_eq!(h.args, ["--noise", "x"]);
    assert_eq!(h.also, [vec!["--qubits", "6"], vec!["--backend", "mock"]]);
    let expected = h.expect;
    assert_eq!(missing("x\na = 1\ncheck: ok\n", &expected), None);
    // In order: "check: ok" before "a = 1" does not count.
    assert_eq!(missing("check: ok\na = 1\n", &expected), Some("check: ok"));
}
