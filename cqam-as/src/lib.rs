//! Assembler and disassembler for the CQAM binary (`.cqb`) format.
//!
//! `cqam-as` converts between three representations:
//!
//! 1. **Text source** (`.cqam`) — parsed by `cqam-core` into `Vec<Instruction>`.
//! 2. **Binary image** (`.cqb`) — 32-bit little-endian instruction words after
//!    a 12-byte header, then the data, metadata and debug sections
//!    (reference/isa.md §6). In memory it is a [`Program`], from assembly to
//!    the file and back.
//! 3. **Disassembled text** — lowercase assembly that reassembles to the
//!    same program.
//!
//! # Key types
//!
//! | Module | Key type / function | Purpose |
//! |--------|---------------------|---------|
//! | [`assembler`] | [`assemble_source`] | Parse + assemble in one step |
//! | [`assembler`] | [`assemble`] | Assemble a `Vec<Instruction>` |
//! | [`assembler`] | [`AssemblyOptions`] | Toggle label stripping |
//! | [`program`] | [`Program`] | Encoded words, sections, labels, debug symbols |
//! | [`binary`] | [`write_cqb`] / [`read_cqb`] | Serialise / deserialise `.cqb` |
//! | [`disassembler`] | [`disassemble_image`] | A whole program as text |
//! | [`disassembler`] | [`disassemble`] | Decode `Vec<u32>` to text |
//! | [`loader`] | [`loader::load_program`] | Load text or binary programs from disk |
//!
//! # Usage
//!
//! ```
//! use cqam_as::{assemble_source, write_cqb};
//!
//! let result = assemble_source("ildi r0, 42\nhalt\n").unwrap();
//! assert_eq!(result.code.len(), 2);
//!
//! let mut buf: Vec<u8> = Vec::new();
//! write_cqb(&mut buf, &result, false).unwrap();
//! assert!(buf.starts_with(b"CQAM"));
//! ```

pub mod assembler;
pub mod binary;
pub mod disassembler;
pub mod loader;
pub mod program;

// Re-export primary types and functions for convenience.
pub use assembler::{
    AssemblyOptions, assemble, assemble_source, assemble_source_with_options, assemble_with_options,
};
pub use binary::{read_cqb, read_cqb_file, write_cqb, write_cqb_file};
pub use disassembler::{decode_program, disassemble, disassemble_image, disassemble_one};
pub use program::Program;
