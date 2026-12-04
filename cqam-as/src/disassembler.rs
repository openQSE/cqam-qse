//! Disassembler: converts binary instruction words back to human-readable CQAM assembly text.

use std::collections::HashMap;

use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, address_target};

use crate::binary::CqbImage;
use cqam_core::opcode;

// =============================================================================
// Public API
// =============================================================================

/// Disassemble a sequence of binary instruction words into assembly text.
///
/// Each instruction is decoded and formatted as one line. The output is
/// suitable for re-assembly (round-trip property).
///
/// A jump, call or `setiv` target is an address. When a label word is at
/// that address, the target is written as the label's name (unless another
/// label has the same name); otherwise as `@{addr}`.
///
/// # Arguments
///
/// * `code` - The encoded instruction words.
/// * `debug_map` - Optional debug symbol table mapping label IDs to names.
///   If `None`, labels are given synthetic names `_L{id}`.
///
/// # Output format
///
/// One instruction per line, as `Instruction`'s `Display` writes it:
///
/// ```text
/// start:
/// ildi r0, 42
/// jmp start
/// halt
/// ```
///
/// When debug symbols are unavailable:
///
/// ```text
/// _L0:
/// ildi r0, 42
/// jmp _L0
/// halt
/// ```
///
/// A stripped binary has no label words, so its targets stay `@{addr}`.
///
/// # Errors
///
/// Returns `CqamError::InvalidOpcode` for unrecognized opcode bytes.
pub fn disassemble(
    code: &[u32],
    debug_map: Option<&HashMap<u16, String>>,
) -> Result<String, CqamError> {
    let mut text = String::new();
    for instr in decode_program(code, debug_map)? {
        text.push_str(&instr.to_string());
        text.push('\n'); // every line, the last included, ends with a newline
    }
    Ok(text)
}

/// Decode a program's words, as [`disassemble`] writes them: labels named
/// from `debug_map` (or `_L{id}`), and each jump, call or `setiv` target
/// that lands on a label word written as that label's name, unless another
/// label has the same name (it stays `@{addr}`, which the VM reads as the
/// address).
///
/// # Errors
///
/// A word that does not decode: [`CqamError::DecodeError`] with its index
/// as `pc`, or [`CqamError::InvalidOpcode`].
pub fn decode_program(
    code: &[u32],
    debug_map: Option<&HashMap<u16, String>>,
) -> Result<Vec<Instruction>, CqamError> {
    let empty = HashMap::new();
    let dmap = debug_map.unwrap_or(&empty);
    let mut instructions = code
        .iter()
        .enumerate()
        .map(|(pc, &word)| {
            opcode::decode_with_debug(word, dmap).map_err(|e| match e {
                CqamError::DecodeError { message, .. } => CqamError::DecodeError { pc, message },
                other => other,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // The label at each address, if its name is used once.
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for instr in &instructions {
        if let Instruction::Label(name) = instr {
            *uses.entry(name).or_default() += 1;
        }
    }
    let label_at: HashMap<usize, String> = instructions
        .iter()
        .enumerate()
        .filter_map(|(addr, instr)| match instr {
            Instruction::Label(name) if uses[name.as_str()] == 1 => Some((addr, name.clone())),
            _ => None,
        })
        .collect();
    for instr in &mut instructions {
        if let Some(target) = instr.target_mut()
            && let Some(name) = address_target(target).and_then(|addr| label_at.get(&addr))
        {
            *target = name.clone();
        }
    }
    Ok(instructions)
}

/// Disassemble a whole `.cqb` image: `#!` pragmas for its metadata, its
/// `.data`, `.shared` and `.private` sections, then the code (under `.code`
/// when a section precedes it). The text assembles to the same code,
/// cells and metadata.
///
/// A binary holds cells, not the directives or labels that made them, so
/// each section is written as `.i64` lists, with `.org` for a run of zero
/// cells (except at the start of `.shared`, whose first data sets its base).
///
/// # Errors
///
/// As [`disassemble`].
pub fn disassemble_image(image: &CqbImage) -> Result<String, CqamError> {
    let mut text = String::new();
    if let Some(qubits) = image.metadata.qubits {
        text.push_str(&format!("#! qubits {}\n", qubits));
    }
    if let Some(threads) = image.metadata.threads {
        text.push_str(&format!("#! threads {}\n", threads));
    }
    if !image.data_cells.is_empty() {
        text.push_str(".data\n");
        cell_lines(&image.data_cells, 0, false, &mut text);
    }
    if !image.shared_cells.is_empty() {
        text.push_str(&format!(".shared\n    .org {}\n", image.shared_base));
        cell_lines(&image.shared_cells, image.shared_base as usize, true, &mut text);
    }
    if image.private_size > 0 {
        text.push_str(&format!(".private\n    .size {}\n", image.private_size));
    }
    if !text.is_empty() {
        text.push_str(".code\n");
    }
    text.push_str(&disassemble(&image.code, image.debug_symbols.as_ref())?);
    Ok(text)
}

/// Shortest run of zero cells written as `.org` rather than as values.
const ZERO_RUN: usize = 4;

/// Write `cells`, the first at address `start`, as `.i64` lines of up to 8
/// values, and each run of `ZERO_RUN` or more zeros as `.org` past it.
/// With `values_first`, the cells start with values, zeros included: in
/// `.shared` the first data directive is the base.
fn cell_lines(cells: &[i64], start: usize, values_first: bool, text: &mut String) {
    let zero_run_at = |i: usize| cells[i..].iter().take_while(|&&c| c == 0).count();
    let mut i = 0;
    while i < cells.len() {
        let run = zero_run_at(i);
        if run >= ZERO_RUN && !(values_first && i == 0) {
            i += run;
            text.push_str(&format!("    .org {}\n", start + i));
            continue;
        }
        let mut line = Vec::new();
        while i < cells.len() && line.len() < 8 && (line.is_empty() || zero_run_at(i) < ZERO_RUN) {
            line.push(cells[i].to_string());
            i += 1;
        }
        text.push_str(&format!("    .i64 {}\n", line.join(", ")));
    }
}

/// Disassemble a single instruction word into its text representation.
///
/// # Arguments
///
/// * `word` - The 32-bit encoded instruction.
/// * `debug_map` - Optional debug symbol table for label name resolution.
///
/// # Errors
///
/// Returns `CqamError::InvalidOpcode` for unrecognized opcode bytes.
pub fn disassemble_one(
    word: u32,
    debug_map: Option<&HashMap<u16, String>>,
) -> Result<String, CqamError> {
    let empty = HashMap::new();
    let dmap = debug_map.unwrap_or(&empty);

    let instr = opcode::decode_with_debug(word, dmap)?;
    Ok(instr.to_string())
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// A target on a label word is written as the label's name; a target
    /// elsewhere, or on a label whose name repeats, as `@N`.
    #[test]
    fn test_disassemble_names_targets_on_labels() {
        let labels = HashMap::from([("top".to_string(), 0), ("mid".to_string(), 2)]);
        let code: Vec<u32> = [
            opcode::encode_label(0),
            opcode::encode(&Instruction::Jmp { target: "top".into() }, &labels).unwrap(),
            opcode::encode_label(1),
            opcode::encode(&Instruction::Call { target: "mid".into() }, &labels).unwrap(),
            opcode::encode(&Instruction::Jmp { target: "@1".into() }, &labels).unwrap(),
        ]
        .into();
        let named = HashMap::from([(0, "top".to_string()), (1, "mid".to_string())]);
        assert_eq!(
            disassemble(&code, Some(&named)).unwrap(),
            "top:\njmp top\nmid:\ncall mid\njmp @1\n"
        );
        assert_eq!(disassemble(&code, None).unwrap(), "_L0:\njmp _L0\n_L1:\ncall _L1\njmp @1\n");
        let same = HashMap::from([(0, "x".to_string()), (1, "x".to_string())]);
        assert_eq!(disassemble(&code, Some(&same)).unwrap(), "x:\njmp @0\nx:\ncall @2\njmp @1\n");
    }

    #[test]
    fn test_disassemble_empty() {
        let text = disassemble(&[], None).unwrap();
        assert_eq!(text, "");
    }

    #[test]
    fn test_disassemble_ends_every_line_with_a_newline() {
        let code = [
            opcode::encode(&Instruction::ILdi { dst: 0, imm: 1 }, &HashMap::new()).unwrap(),
            opcode::encode(&Instruction::Halt, &HashMap::new()).unwrap(),
        ];
        assert_eq!(disassemble(&code, None).unwrap(), "ildi r0, 1\nhalt\n");
    }
}
