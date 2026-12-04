//! Any text parses or is refused. What parses assembles or is refused, and
//! every word it assembles to decodes.

#![no_main]

use cqam_as::assembler::{AssemblyOptions, assemble_parsed};
use cqam_core::opcode::decode;
use cqam_core::parser::parse_program;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(source) = std::str::from_utf8(data) else { return };
    let Ok(parsed) = parse_program(source) else { return };
    let Ok(result) = assemble_parsed(parsed, &AssemblyOptions::default()) else { return };
    for &word in &result.code {
        if let Err(e) = decode(word) {
            panic!("assembled word {word:#010x} does not decode: {e}");
        }
    }
});
