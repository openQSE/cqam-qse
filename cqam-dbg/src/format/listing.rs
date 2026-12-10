//! Lines of the program listing, for line mode's location line and `list`.

use std::ops::Range;

use crate::engine::DebuggerEngine;

/// The nearest label at or before `addr`, and how far past it `addr` is:
/// `loop+2`, `loop` at the label itself. `None` before the first label.
pub fn label_offset(engine: &DebuggerEngine, addr: usize) -> Option<String> {
    let (name, at) = engine
        .ctx()
        .labels
        .iter()
        .filter(|(_, at)| **at <= addr)
        // The nearest; of labels at one address, the first by name.
        .max_by(|(a, x), (b, y)| x.cmp(y).then_with(|| b.cmp(a)))?;
    Some(match addr - at {
        0 => name.clone(),
        offset => format!("{}+{}", name, offset),
    })
}

/// The instructions at `addrs` (those in the program) as the CODE pane
/// shows them, each after its `marker`, the label and line columns aligned:
///
/// ```text
///  => 0005 <loop+2>  line 14  ildi r0, 0
/// b   0006 <loop+3>  line 15  ildi r1, 7
/// ```
pub fn code_lines(
    engine: &DebuggerEngine,
    addrs: Range<usize>,
    marker: impl Fn(usize) -> String,
) -> Vec<String> {
    let program = &engine.ctx().program;
    let addrs = addrs.start.min(program.len())..addrs.end.min(program.len());
    let labels: Vec<Option<String>> =
        addrs.clone().map(|a| label_offset(engine, a).map(|l| format!("<{}>", l))).collect();
    let label_width = labels.iter().flatten().map(|l| l.chars().count()).max().unwrap_or(0);
    let lines = engine.source_lines();
    let line_width =
        addrs.clone().filter_map(|a| lines.get(a)).map(|l| l.to_string().len()).max().unwrap_or(0);
    addrs
        .zip(labels)
        .map(|(addr, label)| {
            let mut text = format!("{} {:04X}", marker(addr), addr);
            if label_width > 0 {
                text.push_str(&format!(" {:<w$}", label.unwrap_or_default(), w = label_width));
            }
            if let Some(line) = lines.get(addr) {
                text.push_str(&format!("  line {:>w$}", line, w = line_width));
            }
            text.push_str(&format!("  {}", program[addr]));
            text
        })
        .collect()
}

/// The instruction at `addr` after `marker` (`=>` at the PC):
/// `=> 0013 <loop+1>  line 42  iadd r1, r1, r9`. `None` past the end of
/// the program.
pub fn code_line(engine: &DebuggerEngine, addr: usize, marker: &str) -> Option<String> {
    code_lines(engine, addr..addr + 1, |_| marker.to_string()).pop()
}
