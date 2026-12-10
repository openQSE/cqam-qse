//! Lines of the program listing, for line mode's location line and `list`.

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

/// The instruction at `addr` as the CODE pane shows it, after `marker`
/// (`=>` at the PC): `=> 0013 <loop+1>  line 42  iadd r1, r1, r9`.
/// `None` past the end of the program.
pub fn code_line(engine: &DebuggerEngine, addr: usize, marker: &str) -> Option<String> {
    let instr = engine.ctx().program.get(addr)?;
    let mut text = format!("{:<2} {:04X}", marker, addr);
    if let Some(label) = label_offset(engine, addr) {
        text.push_str(&format!(" <{}>", label));
    }
    if let Some(line) = engine.source_lines().get(addr) {
        text.push_str(&format!("  line {}", line));
    }
    text.push_str(&format!("  {}", instr));
    Some(text)
}
