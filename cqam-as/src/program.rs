//! The program a `.cqb` file holds, one type from assembly to execution.

use std::collections::HashMap;

use cqam_core::error::CqamError;
use cqam_core::parser::{
    DataSection, ParsedProgram, PrivateSection, ProgramMetadata, SharedSection,
};

use crate::disassembler::decode_program;

/// A program in binary form: what the assembler produces, [`write_cqb`]
/// writes and [`read_cqb`] returns.
///
/// [`write_cqb`]: crate::binary::write_cqb
/// [`read_cqb`]: crate::binary::read_cqb
///
/// When assembled with `strip_labels`:
/// - `code` contains only non-label instruction words.
/// - `labels` maps label names to their *stripped* word addresses.
/// - `debug_symbols` is still populated for debug section output.
/// - `entry_point` is always 0.
#[derive(Debug, Clone)]
pub struct Program {
    /// The encoded instruction words.
    ///
    /// When assembled without stripping, includes label pseudo-instruction
    /// words (one u32 per instruction, including labels).
    /// When assembled with stripping, contains only non-label words.
    pub code: Vec<u32>,

    /// Map from label name to word address (0-based), as the assembler
    /// placed them.
    ///
    /// When assembled without stripping, addresses are original indices.
    /// When assembled with stripping, addresses are stripped (recomputed)
    /// indices that account for removed label words. Empty in a program
    /// read from a file, which keeps label ids and names, not addresses.
    pub labels: HashMap<String, u32>,

    /// Debug symbol table: (numeric_id, label_name) pairs.
    ///
    /// The numeric ID is assigned sequentially during pass 1 (0, 1, 2, ...).
    /// Written to the optional debug section of `.cqb` files (empty when a
    /// file without one is read). Populated regardless of strip_labels
    /// setting.
    pub debug_symbols: Vec<(u16, String)>,

    /// Word offset of the first executable instruction.
    ///
    /// When assembled without stripping: index of first non-label instruction.
    /// When assembled with stripping: always 0 (labels are removed, so the
    /// first word is always a non-label instruction). Informational:
    /// execution starts at word 0, and labels do nothing.
    pub entry_point: u16,

    /// Pre-loaded data cells from the `.data` section (empty if none).
    pub data_cells: Vec<i64>,

    /// Program metadata from `#!` pragma directives.
    pub metadata: ProgramMetadata,

    /// Pre-loaded data cells from the `.shared` section (empty if none).
    pub shared_cells: Vec<i64>,

    /// Base address of the shared section in CMEM.
    pub shared_base: u32,

    /// Per-thread private memory size in cells (0 if no `.private` section).
    pub private_size: u32,
}

impl Program {
    /// The debug symbols as a map from label id to name, for decoding.
    pub fn debug_map(&self) -> HashMap<u16, String> {
        self.debug_symbols.iter().cloned().collect()
    }

    /// The program as instructions and sections, as the runner and debugger
    /// load it: the words decoded by [`decode_program`], with no source
    /// lines or warnings. Data labels were resolved at assembly time.
    ///
    /// # Errors
    ///
    /// As [`decode_program`]: a word that does not decode.
    pub fn into_parsed(self) -> Result<ParsedProgram, CqamError> {
        let instructions = decode_program(&self.code, Some(&self.debug_map()))?;
        Ok(ParsedProgram {
            instructions,
            source_lines: Vec::new(),
            metadata: self.metadata,
            data_section: DataSection { cells: self.data_cells, labels: HashMap::new() },
            shared_section: SharedSection {
                base: self.shared_base,
                cells: self.shared_cells,
                labels: HashMap::new(),
            },
            private_section: PrivateSection { size: self.private_size },
            warnings: Vec::new(),
        })
    }
}
