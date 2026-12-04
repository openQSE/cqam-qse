//! Disassembler: converts binary instruction words back to human-readable CQAM assembly text.

use std::collections::HashMap;

use cqam_core::error::CqamError;
use cqam_core::opcode;

// =============================================================================
// Public API
// =============================================================================

/// Disassemble a sequence of binary instruction words into assembly text.
///
/// Each instruction is decoded and formatted as one line. The output is
/// suitable for re-assembly (round-trip property).
///
/// # Arguments
///
/// * `code` - The encoded instruction words.
/// * `debug_map` - Optional debug symbol table mapping label IDs to names.
///   If `None`, labels are given synthetic names `_L{id}` and jump targets
///   are formatted as `@{addr}`.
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
/// jmp @0
/// halt
/// ```
///
/// # Errors
///
/// Returns `CqamError::InvalidOpcode` for unrecognized opcode bytes.
pub fn disassemble(
    code: &[u32],
    debug_map: Option<&HashMap<u16, String>>,
) -> Result<String, CqamError> {
    let empty = HashMap::new();
    let dmap = debug_map.unwrap_or(&empty);

    let mut text = String::new();
    for &word in code {
        text.push_str(&disassemble_one(word, Some(dmap))?);
        text.push('\n'); // every line, the last included, ends with a newline
    }
    Ok(text)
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
    use cqam_core::instruction::Instruction;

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
