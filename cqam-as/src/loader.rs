//! Program loader shared by the runner and debugger.
//!
//! Provides [`load_program`], which reads either a `.cqam` text-format source
//! file or a `.cqb` binary file from disk and returns a [`ParsedProgram`].

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::binary::read_cqb_file;
use crate::disassembler::decode_program;
use cqam_core::error::CqamError;
use cqam_core::parser::{DataSection, ParsedProgram, PrivateSection, SharedSection};

/// Load a CQAM program from a text (`.cqam`) or binary (`.cqb`) file.
///
/// The format is determined by file extension:
/// - `.cqb` — decoded from binary using the opcode decoder
/// - anything else — parsed as text assembly
pub fn load_program(path: &str) -> Result<ParsedProgram, CqamError> {
    let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("");

    if ext == "cqb" { load_binary(path) } else { load_text(path) }
}

/// Load a `.cqam` text source file.
fn load_text(path: &str) -> Result<ParsedProgram, CqamError> {
    let content = fs::read_to_string(path)?;
    cqam_core::parser::parse_program(&content)
}

/// Load a `.cqb` binary file: its words decoded as
/// [`decode_program`] does, jump targets on uniquely named labels written
/// as the names.
fn load_binary(path: &str) -> Result<ParsedProgram, CqamError> {
    let image = read_cqb_file(Path::new(path))?;
    let instructions = decode_program(&image.code, image.debug_symbols.as_ref())?;

    Ok(ParsedProgram {
        instructions,
        source_lines: Vec::new(), // .cqb carries no source line information
        metadata: image.metadata,
        data_section: DataSection {
            cells: image.data_cells,
            labels: HashMap::new(), // labels are resolved at assembly time
        },
        shared_section: SharedSection {
            base: image.shared_base,
            cells: image.shared_cells,
            labels: HashMap::new(), // labels are resolved at assembly time
        },
        private_section: PrivateSection { size: image.private_size },
        warnings: Vec::new(),
    })
}
