//! `decode` and `parse_program` return on any input, never panic: arbitrary
//! words, arbitrary text, and text made of CQAM's own tokens, which reaches
//! further into the parser than random characters do.

use cqam_core::opcode::{decode, mnemonic};
use cqam_core::parser::parse_program;
use proptest::prelude::*;

/// Mnemonics, registers, operands, directives and punctuation.
fn vocabulary() -> Vec<String> {
    const WORDS: &str = "\
        jz jnz jeq jne jlt jge jqact jnrm label: loop: loop @loop @12 @ @v @v.len @msg.strlen \
        .data .code .shared .private .org .i64 .f64 .c64 .ascii .asciiz .qstate .equ #! qubits \
        threads v: msg: r0 r15 r16 f3 z7 z15 q0 q7 q8 h0 h7 h8 zero uniform bell ghz unit entg \
        grov zf qf nw prob sample round argmax expct arithmetic x y print_str 0 1 -1 7 255 256 \
        65535 65536 0x1F 0x 1.5 -2.5e3 nan 1J2 0.5J-0.5 J \"hi\" \" \\ , : # // ;";
    (0..=255u8)
        .filter_map(mnemonic)
        .map(str::to_ascii_lowercase)
        .chain(WORDS.split_whitespace().map(String::from))
        .chain([" ".to_string(), "\t".to_string()])
        .collect()
}

/// A line of 0-7 tokens, separated by spaces or commas.
fn line() -> impl Strategy<Value = String> {
    let token = prop::sample::select(vocabulary());
    prop::collection::vec((token, prop::sample::select(vec![" ", ", ", ""])), 0..8)
        .prop_map(|parts| parts.into_iter().map(|(token, sep)| token + sep).collect::<String>())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// Every 32-bit word decodes or is refused.
    #[test]
    fn decode_returns_on_any_word(word in any::<u32>()) {
        let _ = decode(word);
    }

    /// Arbitrary text parses or is refused.
    #[test]
    fn parse_program_returns_on_any_text(source in "\\PC{0,300}") {
        let _ = parse_program(&source);
    }

    /// So does text made of CQAM's own tokens.
    #[test]
    fn parse_program_returns_on_cqam_tokens(lines in prop::collection::vec(line(), 0..30)) {
        let _ = parse_program(&lines.join("\n"));
    }
}
