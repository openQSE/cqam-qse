//! Integration tests: source-line breakpoints on real programs, for both
//! `.cqam` sources (real line numbers) and `.cqb` binaries (synthesized
//! listing lines).

use std::path::PathBuf;

use cqam_as::loader::load_program;
use cqam_dbg::engine::{DebuggerEngine, StopReason};
use cqam_dbg::simconfig::SimConfig;

fn workspace_path(name: &str) -> String {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let workspace = std::path::Path::new(manifest).parent().unwrap();
    workspace.join(name).to_string_lossy().into_owned()
}

fn load(path: &str) -> DebuggerEngine {
    let parsed = load_program(path).unwrap_or_else(|e| panic!("Failed to load {}: {}", path, e));
    let config = SimConfig { max_cycles: Some(500_000), ..SimConfig::default() };
    DebuggerEngine::from_parsed(parsed, PathBuf::from(path), config).unwrap()
}

/// Step until something stops execution; return the stop reason.
fn run_until_stop(engine: &mut DebuggerEngine) -> StopReason {
    loop {
        if let Some(reason) = engine.step_one().stopped_reason {
            return reason;
        }
    }
}

#[test]
fn source_line_breakpoint_stops_on_that_line() {
    let path = workspace_path("examples/basic/ghz_verify.cqam");
    let source = std::fs::read_to_string(&path).unwrap();
    let mut engine = load(&path);
    assert!(!engine.synthetic_lines());

    // Pick the 5th code line (well past PC 0) and break on it.
    let target_line = engine.source_lines()[4];
    let (addr, line) = engine.resolve_line(target_line).unwrap();
    assert_eq!((addr, line), (4, target_line));
    let text = source.lines().nth(line - 1).unwrap().trim();
    assert!(!text.is_empty() && !text.starts_with('#'), "line {} is code: {:?}", line, text);

    let id = engine.breakpoints.add_line(line, addr, None);
    assert!(matches!(run_until_stop(&mut engine), StopReason::Breakpoint(hit) if hit == id));
    assert_eq!(engine.ctx().pc, addr);
}

#[test]
fn comment_line_slides_to_next_code_line() {
    let path = workspace_path("examples/basic/ghz_verify.cqam");
    let source = std::fs::read_to_string(&path).unwrap();
    let engine = load(&path);

    // Line 37 is a comment directly after `.code`.
    assert!(source.lines().nth(36).unwrap().trim_start().starts_with('#'));
    let (addr, line) = engine.resolve_line(37).unwrap();
    assert_eq!(addr, 0, "first code entry");
    assert!(line > 37);
    assert_eq!(line, engine.source_lines()[0]);
}

#[test]
fn binary_program_uses_listing_lines() {
    let path = workspace_path("ghz.cqb");
    let mut engine = load(&path);
    assert!(engine.synthetic_lines());
    let n = engine.ctx().program.len();
    assert_eq!(engine.source_lines(), (1..=n).collect::<Vec<_>>());

    // Listing line 3 is the third program entry (address 2).
    let (addr, line) = engine.resolve_line(3).unwrap();
    assert_eq!((addr, line), (2, 3));
    assert_eq!(engine.resolve_line(n + 1), None);

    let id = engine.breakpoints.add_line(line, addr, None);
    assert!(matches!(run_until_stop(&mut engine), StopReason::Breakpoint(hit) if hit == id));
    assert_eq!(engine.ctx().pc, 2);
}
