//! Text-format parser for the CQAM ISA.
//!
//! Parses flat-prefix assembly syntax with numeric operands into `Instruction`
//! values. All parse functions return `Result<Instruction, CqamError>` and
//! report errors with 1-based line numbers.

pub mod helpers;
pub mod sections;
mod symbols;
pub mod text;
pub mod types;

pub use crate::register::RegFile;
pub use helpers::{parse_i8, parse_reg, parse_reg_of, parse_u8};
pub use text::{parse_instruction, parse_instruction_at, parse_line_at, parse_program};
pub use types::{
    DataSection, ParseResult, ParseWarning, ParsedProgram, PrivateSection, ProgramMetadata,
    SharedSection,
};
