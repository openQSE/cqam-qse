//! Integration tests: source-line breakpoints on programs loaded from
//! files, both `.cqam` sources (real line numbers) and `.cqb` binaries
//! (synthesized listing lines).

use std::path::PathBuf;

use cqam_as::assembler::assemble_source;
use cqam_as::binary::write_cqb;
use cqam_as::loader::load_program;
use cqam_dbg::engine::{DebuggerEngine, StopReason};
use cqam_dbg::simconfig::SimConfig;

/// A GHZ program whose `.code` section starts with a comment (line 9).
const GHZ: &str = "\
# ghz.cqam: a GHZ state on 4 qubits
#! qubits 4

.data
fmt:
    .ascii \"mode = %d\\n\"

.code
# prepare, then observe
    qprep q0, ghzs
    qobserve h0, q0
    hreduce modev, h0, r2
    ildi r0, @fmt
    ildi r1, @fmt.strlen
    ecall print_str
    halt
";

/// Write `bytes` to `name` in a directory of this test process's own.
fn write_file(name: &str, bytes: &[u8]) -> String {
    let dir = std::env::temp_dir().join(format!("cqam-dbg-lines-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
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
    let path = write_file("ghz_lines.cqam", GHZ.as_bytes());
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
    let path = write_file("ghz_comment.cqam", GHZ.as_bytes());
    let engine = load(&path);

    // Line 9 is a comment directly after `.code`.
    assert!(GHZ.lines().nth(8).unwrap().starts_with('#'));
    let (addr, line) = engine.resolve_line(9).unwrap();
    assert_eq!(addr, 0, "first code entry");
    assert_eq!(line, 10);
    assert_eq!(line, engine.source_lines()[0]);
}

#[test]
fn binary_program_uses_listing_lines() {
    let mut bytes = Vec::new();
    write_cqb(&mut bytes, &assemble_source(GHZ).unwrap(), false).unwrap();
    let path = write_file("ghz.cqb", &bytes);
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
