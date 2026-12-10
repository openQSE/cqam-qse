//! Every example that checks itself runs under the debugger engine, one
//! step at a time, to the verdict it reaches under cqam-run: a line
//! `check: ok`. cqam-run's `examples_run` test checks the rest of what
//! each program prints, and its other runs (`# also:`).

use std::path::{Path, PathBuf};

use cqam_as::loader::load_program;
use cqam_core::config::DecoherenceMonitor;
use cqam_dbg::engine::{DebuggerEngine, StopReason};
use cqam_dbg::simconfig::SimConfig;

/// The `.cqam` files under `dir`, recursively.
fn programs(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            programs(&path, found);
        } else if name.ends_with(".cqam") {
            found.push(path);
        }
    }
}

/// The arguments of the program's run (its `# args:` lines).
fn run_args(source: &str) -> Vec<String> {
    source
        .lines()
        .filter_map(|line| line.trim().strip_prefix("# args:"))
        .flat_map(|args| args.split_whitespace().map(str::to_string))
        .collect()
}

/// A profile path in a program's arguments starts at the repository root;
/// a profile's name is itself.
fn from_root(value: &str) -> String {
    if value.ends_with(".toml") {
        format!("{}/../{}", env!("CARGO_MANIFEST_DIR"), value)
    } else {
        value.to_string()
    }
}

/// Run `path` to its end in the debugger, as cqam-run does with
/// `--seed 1` and the program's arguments (`--noise`, `--noise-method`,
/// `--monitor` and `--calibration`, each with its value); what it
/// printed, or why it stopped.
fn debug_run(path: &Path) -> Result<String, String> {
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let parsed = load_program(path.to_str().unwrap()).map_err(|e| e.to_string())?;
    let mut config = SimConfig { rng_seed: Some(1), ..SimConfig::default() };
    for pair in run_args(&source).chunks(2) {
        match pair {
            [flag, value] if flag == "--noise" => config.noise_model = Some(from_root(value)),
            [flag, value] if flag == "--noise-method" => config.noise_method = Some(value.clone()),
            [flag, value] if flag == "--calibration" => config.calibration = Some(value.clone()),
            [flag, value] if flag == "--monitor" => {
                config.monitor = Some(DecoherenceMonitor::parse(value)?);
            }
            other => return Err(format!("arguments the test does not apply: {:?}", other)),
        }
    }
    let mut engine = DebuggerEngine::from_parsed(parsed, path.to_path_buf(), config)?;
    let mut output = String::new();
    loop {
        let stop = engine.step_one().stopped_reason;
        for line in engine.take_output() {
            output.push_str(&line.text);
            output.push('\n');
        }
        match stop {
            None => continue,
            Some(StopReason::Halted | StopReason::EndOfProgram) => return Ok(output),
            Some(other) => return Err(format!("stopped: {:?}\n{}", other, output)),
        }
    }
}

#[test]
fn every_checked_example_passes_in_the_debugger() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let mut paths = Vec::new();
    programs(&root, &mut paths);
    paths.sort();
    assert!(paths.len() >= 10, "{} programs", paths.len());

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = paths.len().div_ceil(threads);
    let failures: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = paths
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .filter_map(|path| {
                            let verdict = match debug_run(path) {
                                Ok(out) if out.lines().any(|l| l == "check: ok") => return None,
                                Ok(out) => format!("no \"check: ok\" in:\n{}", out),
                                Err(e) => e,
                            };
                            Some(format!("{}: {}", path.display(), verdict))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
