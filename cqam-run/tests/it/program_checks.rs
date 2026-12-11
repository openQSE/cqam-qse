//! Running `.cqam` programs and checking their output against the lines of
//! their source that say what they print:
//!
//! - `# expect: TEXT`: an output line contains TEXT. The lines are found in
//!   the order of the `# expect:` lines.
//! - `# args: ARGS`: the command-line arguments of the run (after
//!   `--seed 1`), such as `--noise depolarizing`.
//! - `# also: ARGS`: one more run, with these arguments instead (after
//!   `--seed 1`), such as `--qubits 6`. It must print `check: ok`.
//!
//! A run a cache changed (`--verbose` says) runs again with `--no-cache`,
//! and must print the same: no cache changes a result.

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
/// or why the run failed; if a cache changed the run, the same with
/// `--no-cache`, or why it differs. It runs in the repository root, where
/// a program's profile paths (`--noise examples/noise_profiles/...`)
/// start.
fn run(path: &Path, args: &[String]) -> Result<String, String> {
    let (stdout, stderr) = run_once(path, args, false)?;
    if stderr.lines().any(changed_the_run) {
        let (uncached, _) = run_once(path, args, true)?;
        if uncached != stdout {
            return Err(format!(
                "{args:?}: the output differs with --no-cache:\n{stdout}\n---\n{uncached}"
            ));
        }
    }
    Ok(stdout)
}

/// Whether a `--verbose` line says its cache changed what the run did: a
/// hit, or a second template miss (the miss that compiles a template).
/// A run whose caches only missed computed what it computes without them.
fn changed_the_run(line: &str) -> bool {
    let Some(counts) = line.strip_prefix("Cache of ").and_then(|l| l.split_once(": ")) else {
        return false;
    };
    let number = |word: &str| -> u64 {
        let words: Vec<&str> = counts.1.split([' ', ',', ';']).filter(|w| !w.is_empty()).collect();
        words
            .iter()
            .position(|w| w.starts_with(word))
            .map_or(0, |at| words[at - 1].parse().unwrap())
    };
    number("hit") > 0 || (counts.0 == "circuit templates" && number("miss") > 1)
}

/// The standard output and error of one verbose run of `path`.
fn run_once(path: &Path, args: &[String], no_cache: bool) -> Result<(String, String), String> {
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .arg(path)
        .args(["--seed", "1", "--verbose"])
        .args(no_cache.then_some("--no-cache"))
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    if !out.status.success() {
        return Err(format!("{:?} failed: {}", args, text(&out.stderr).trim()));
    }
    Ok((text(&out.stdout), text(&out.stderr)))
}

/// The first of `expected` that `output` lacks, each looked for after the
/// line where the one before it was found.
fn missing<'a>(output: &str, expected: &'a [String]) -> Option<&'a str> {
    let mut lines = output.lines();
    expected.iter().find(|text| !lines.any(|line| line.contains(text.as_str()))).map(String::as_str)
}

/// One run of a program: its main run (`None`), or its `# also:` run
/// `Some(i)`. Each must print what the header says.
fn check_run(path: &Path, also: Option<usize>) -> Result<(), String> {
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let header = header(&source);
    match also {
        None => {
            let output = run(path, &header.args)?;
            if let Some(text) = missing(&output, &header.expect) {
                return Err(format!("no line with {:?} in:\n{}", text, output));
            }
        }
        Some(i) => {
            let args = &header.also[i];
            let output = run(path, args)?;
            if missing(&output, &["check: ok".to_string()]).is_some() {
                return Err(format!("{:?}: no \"check: ok\" in:\n{}", args, output));
            }
        }
    }
    Ok(())
}

/// Check every run of every program in `paths`, several at a time, each
/// thread taking the next run when it is done with one: each failure as
/// "path: reason". The `# also:` runs go first: the slow ones are among
/// them (larger sizes, the mock QPU).
pub fn check_all(paths: &[PathBuf]) -> Vec<String> {
    let mut runs: Vec<(&Path, Option<usize>)> = Vec::new();
    let mut mains = Vec::new();
    for path in paths {
        let source = std::fs::read_to_string(path).unwrap_or_default();
        runs.extend((0..header(&source).also.len()).map(|i| (path.as_path(), Some(i))));
        mains.push((path.as_path(), None));
    }
    runs.extend(mains);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut failures: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut failures = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(path, also)) = runs.get(at) else { break failures };
                        if let Err(e) = check_run(path, also) {
                            failures.push(format!("{}: {}", path.display(), e));
                        }
                    }
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    failures.sort();
    failures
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
