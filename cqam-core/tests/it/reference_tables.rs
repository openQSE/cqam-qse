//! The reference tables list every opcode of the opcode table, and nothing
//! else: reference/opcodes.md by byte and mnemonic, reference/isa.md by
//! mnemonic.

use std::path::PathBuf;

use cqam_core::opcode::OPCODES;

fn reference(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../reference").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The first two cells of each table row whose second cell is a mnemonic
/// in backticks: `| 0x01 | `iadd` | ...` gives ("0x01", "iadd").
fn opcode_rows(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| {
            let mut cells = line.strip_prefix('|')?.split('|').map(str::trim);
            let code = cells.next()?.strip_prefix("0x")?;
            let name = cells.next()?.strip_prefix('`')?.strip_suffix('`')?;
            Some((format!("0x{code}"), name.to_string()))
        })
        .collect()
}

#[test]
fn opcodes_md_lists_each_opcode_once() {
    let mut rows = opcode_rows(&reference("opcodes.md"));
    rows.sort();
    let mut table: Vec<(String, String)> = OPCODES
        .iter()
        .map(|&(code, name)| (format!("0x{code:02X}"), name.to_ascii_lowercase()))
        .collect();
    table.sort();
    assert_eq!(rows, table);
}

#[test]
fn isa_md_has_a_row_for_each_mnemonic() {
    let isa = reference("isa.md");
    let missing: Vec<String> = OPCODES
        .iter()
        .map(|&(_, name)| name.to_ascii_lowercase())
        .filter(|name| {
            // A label has the row "| name`:` / `label:` name |".
            let row =
                if name == "label" { "`label:`".to_string() } else { format!("| `{name}` |") };
            !isa.lines().any(|line| line.starts_with('|') && line.contains(&row))
        })
        .collect();
    assert!(missing.is_empty(), "isa.md has no row for {missing:?}");
}
