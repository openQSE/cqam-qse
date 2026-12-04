//! Integration tests for `.cqb` binary file I/O.

use std::io::Cursor;

use cqam_as::assembler::assemble_source;
use cqam_as::binary::{read_cqb, read_cqb_file, write_cqb, write_cqb_file};
use cqam_as::disassembler::disassemble;

// =============================================================================
// Round-trip tests: write -> read -> verify
// =============================================================================

#[test]
fn test_roundtrip_minimal_program() {
    let source = "ILDI R0, 42\nHALT\n";
    let result = assemble_source(source).unwrap();

    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, false).unwrap();

    let image = read_cqb(&mut Cursor::new(&buf)).unwrap();
    assert_eq!(image.entry_point, result.entry_point);
    assert_eq!(image.code, result.code);
    assert!(image.debug_symbols.is_empty());
}

#[test]
fn test_roundtrip_with_debug_symbols() {
    let source = "\
LABEL: main
ILDI R0, 1
LABEL: loop
ISUB R0, R0, R0
JIF R0, loop
HALT
";
    let result = assemble_source(source).unwrap();
    assert!(!result.debug_symbols.is_empty());

    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, true).unwrap();

    let image = read_cqb(&mut Cursor::new(&buf)).unwrap();
    let debug = image.debug_map();
    assert_eq!(debug.get(&0), Some(&"main".to_string()));
    assert_eq!(debug.get(&1), Some(&"loop".to_string()));
}

#[test]
fn test_roundtrip_no_debug_when_disabled() {
    let source = "LABEL: start\nHALT\n";
    let result = assemble_source(source).unwrap();

    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, false).unwrap();

    let image = read_cqb(&mut Cursor::new(&buf)).unwrap();
    assert!(image.debug_symbols.is_empty());
}

// =============================================================================
// Full pipeline: assemble -> write -> read -> disassemble -> reassemble
// =============================================================================

#[test]
fn test_full_pipeline_roundtrip() {
    let source = "\
ILDI R0, 10
ILDI R1, 20
IADD R2, R0, R1
ISTR R2, 100
HALT
";
    // Assemble
    let result1 = assemble_source(source).unwrap();

    // Write binary
    let mut buf = Vec::new();
    write_cqb(&mut buf, &result1, false).unwrap();

    // Read binary
    let image = read_cqb(&mut Cursor::new(&buf)).unwrap();
    assert_eq!(image.code, result1.code);

    // Disassemble
    let text = disassemble(&image.code, Some(&image.debug_map())).unwrap();

    // Reassemble from disassembled text
    let result2 = assemble_source(&text).unwrap();

    // Binary should be identical
    assert_eq!(result1.code, result2.code, "Round-trip binary mismatch");
}

// =============================================================================
// File I/O tests (using tempfile)
// =============================================================================

#[test]
fn test_file_roundtrip() {
    let source = "ILDI R0, 99\nHALT\n";
    let result = assemble_source(source).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.cqb");

    write_cqb_file(&path, &result, true).unwrap();
    let image = read_cqb_file(&path).unwrap();

    assert_eq!(image.code, result.code);
    assert_eq!(image.entry_point, result.entry_point);
}

// =============================================================================
// Error handling tests
// =============================================================================

/// A binary whose third word has a reserved bit set does not load, and the
/// A loaded binary's jump goes where the word says. Its target is written
/// as a label name only when that name is unique: with two labels named x,
/// the VM would resolve `x` to the last one.
#[test]
fn test_load_keeps_targets_on_repeated_label_names_as_addresses() {
    use cqam_core::instruction::Instruction;
    let mut result = assemble_source("a:\n    nop\nb:\n    jmp a\n    jmp b\n").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let load = |result: &cqam_as::Program, name: &str| {
        let path = dir.path().join(name);
        write_cqb_file(&path, result, true).unwrap();
        cqam_as::loader::load_program(path.to_str().unwrap()).unwrap().instructions
    };
    let jumps = |instructions: Vec<Instruction>| -> Vec<String> {
        instructions.iter().filter_map(|i| i.target().map(str::to_string)).collect()
    };
    assert_eq!(jumps(load(&result, "named.cqb")), ["a", "b"]);

    result.debug_symbols = vec![(0, "x".to_string()), (1, "x".to_string())];
    assert_eq!(jumps(load(&result, "repeated.cqb")), ["@0", "@2"]);
}

/// error names that word's position.
#[test]
fn test_load_rejects_reserved_bits_and_says_where() {
    let source = "ildi r0, 99\nnop\nhalt\n";
    let mut result = assemble_source(source).unwrap();
    let halt = result.code.len() - 1;
    result.code[halt] |= 1;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reserved.cqb");
    write_cqb_file(&path, &result, false).unwrap();
    match cqam_as::loader::load_program(path.to_str().unwrap()) {
        Err(cqam_core::error::CqamError::DecodeError { pc, message }) => {
            assert_eq!(pc, halt);
            assert!(message.contains("reserved"), "{message}");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn test_read_bad_magic() {
    let buf = b"BADM\x01\x00\x00\x00\x00\x00\x00\x00";
    let result = read_cqb(&mut Cursor::new(&buf[..]));
    assert!(result.is_err());
}

#[test]
fn test_read_truncated_header() {
    // Only 6 bytes, header needs 12
    let buf = b"CQAM\x01\x00";
    let result = read_cqb(&mut Cursor::new(&buf[..]));
    assert!(result.is_err());
}

#[test]
fn test_read_unsupported_version() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CQAM");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    let result = read_cqb(&mut Cursor::new(&buf));
    assert!(result.is_err());
}

#[test]
fn test_read_truncated_code_section() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CQAM");
    buf.extend_from_slice(&1u16.to_le_bytes()); // version
    buf.extend_from_slice(&0u16.to_le_bytes()); // entry_point
    buf.extend_from_slice(&100u32.to_le_bytes()); // claims 100 words
    // but provides zero
    let result = read_cqb(&mut Cursor::new(&buf));
    assert!(result.is_err());
}

#[test]
fn test_read_empty_program() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CQAM");
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // 0 words
    let image = read_cqb(&mut Cursor::new(&buf)).unwrap();
    assert!(image.code.is_empty());
    assert!(image.debug_symbols.is_empty());
}

// =============================================================================
// Header field validation
// =============================================================================

#[test]
fn test_header_fields_correct() {
    let source = "\
LABEL: start
ILDI R0, 1
HALT
";
    let result = assemble_source(source).unwrap();
    assert_eq!(result.entry_point, 1); // first non-label at word 1

    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, false).unwrap();

    // Verify header bytes directly
    assert_eq!(&buf[0..4], b"CQAM");
    assert_eq!(u16::from_le_bytes([buf[4], buf[5]]), 2); // version
    assert_eq!(u16::from_le_bytes([buf[6], buf[7]]), 1); // entry_point
    assert_eq!(
        u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        3 // 3 instruction words (LABEL + ILDI + HALT)
    );
}

// =============================================================================
// Binary size validation
// =============================================================================

#[test]
fn test_binary_size_no_debug() {
    let result = assemble_source("HALT\n").unwrap();
    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, false).unwrap();
    // Header (12) + 1 word (4) + CQMD magic (4) + qubits (1) + threads (2) = 23 bytes
    assert_eq!(buf.len(), 23);
}

#[test]
fn test_binary_size_with_debug() {
    let source = "LABEL: x\nHALT\n";
    let result = assemble_source(source).unwrap();
    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, true).unwrap();
    // Header (12) + 2 words (8) + CQMD (4+1+2=7) + CQDB magic (4) + num_entries (2)
    //   + entry: id (2) + len (2) + "x" (1) = 12 + 8 + 7 + 4 + 2 + 5 = 38 bytes
    assert_eq!(buf.len(), 38);
}

/// Each section after the code appears at most once, in the order the
/// writer puts them; a version 1 file has only CQDB there; versions 1 and
/// 2 are the ones there are.
#[test]
fn test_read_refuses_repeated_and_misordered_sections() {
    use cqam_core::error::CqamError;
    let invalid = |buf: &[u8]| match read_cqb(&mut Cursor::new(buf)) {
        Err(CqamError::InvalidBinary(message)) => message,
        other => panic!("expected InvalidBinary, got {:?}", other.map(|image| image.code.len())),
    };
    // An empty program's header: version, entry 0, no code.
    let header = |version: u16| {
        let mut buf = b"CQAM".to_vec();
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&[0; 6]);
        buf
    };
    let data = [b"CQDT".as_slice(), &1u32.to_le_bytes(), &5i64.to_le_bytes()].concat();
    let meta = [b"CQMD".as_slice(), &[3], &0u16.to_le_bytes()].concat();
    let private = [b"CQPV".as_slice(), &4u16.to_le_bytes()].concat();
    let debug = [b"CQDB".as_slice(), &0u16.to_le_bytes()].concat();

    let in_order = [header(2), data.clone(), meta.clone(), private.clone(), debug.clone()].concat();
    let image = read_cqb(&mut Cursor::new(&in_order)).unwrap();
    assert_eq!((image.data_cells, image.private_size), (vec![5], 4));

    let twice = [header(2), data.clone(), data.clone()].concat();
    assert_eq!(invalid(&twice), "CQDT section appears twice");
    let after_debug = [header(2), debug.clone(), meta.clone()].concat();
    assert!(invalid(&after_debug).starts_with("CQMD section after CQDB"));
    let swapped = [header(2), private, meta].concat();
    assert!(invalid(&swapped).starts_with("CQMD section after CQPV"));

    assert!(read_cqb(&mut Cursor::new([header(1), debug].concat())).is_ok());
    assert!(invalid(&[header(1), data].concat()).starts_with("CQDT section in a version 1 file"));
    assert!(invalid(&header(0)).starts_with("Unsupported version: 0"));
}

/// A debug symbol longer than its u16 length field, or more symbols than
/// the u16 count, is an error before anything is written; without debug
/// symbols the same program is written.
#[test]
fn test_write_refuses_counts_past_their_fields() {
    use cqam_core::error::CqamError;
    let mut result = assemble_source("halt\n").unwrap();

    result.debug_symbols = vec![(0, "x".repeat(1 << 16))];
    let mut buf = Vec::new();
    let err = write_cqb(&mut buf, &result, true).unwrap_err();
    assert!(matches!(err, CqamError::OperandOverflow { value: 65536, max: 65535, .. }), "{err}");
    assert!(buf.is_empty());
    write_cqb(&mut buf, &result, false).unwrap();

    result.debug_symbols = (0..=u16::MAX as u32).map(|i| (i as u16, "x".to_string())).collect();
    result.debug_symbols.push((0, "y".to_string()));
    let mut buf = Vec::new();
    let err = write_cqb(&mut buf, &result, true).unwrap_err();
    assert!(
        matches!(err, CqamError::OperandOverflow { ref field, value: 65537, .. } if field == "CQDB entry count")
    );
    assert!(buf.is_empty());
}

/// A whole image disassembles to its pragmas, sections and code; runs of
/// four or more zero cells are `.org`, except where `.shared` begins.
#[test]
fn test_disassemble_image_writes_every_section() {
    let source = "\
#! qubits 3
#! threads 2
.data
    .org 10
    .i64 5, 0, 0, 0, 6
.shared
    .org 100
    .i64 0, 0, 0, 0, 7
.private
    .size 4
.code
start:
    ildi r0, 1
    jmp start
";
    let result = assemble_source(source).unwrap();
    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, true).unwrap();
    let image = read_cqb(&mut Cursor::new(&buf)).unwrap();
    let text = cqam_as::disassemble_image(&image).unwrap();
    assert_eq!(
        text,
        "\
#! qubits 3
#! threads 2
.data
    .org 10
    .i64 5, 0, 0, 0, 6
.shared
    .org 100
    .i64 0, 0, 0, 0, 7
.private
    .size 4
.code
start:
ildi r0, 1
jmp start
"
    );
    let again = assemble_source(&text).unwrap();
    let mut rebuilt = Vec::new();
    write_cqb(&mut rebuilt, &again, true).unwrap();
    assert_eq!(rebuilt, buf);
}

/// A program read from a file is the type the writer takes: written
/// again, it gives the same bytes; written without its debug section, the
/// bytes of a build without --debug.
#[test]
fn test_read_program_writes_back() {
    let source =
        "#! qubits 2\n.data\n    .i64 4, 5\n.code\nstart:\n    ildi r0, 1\n    jmp start\n";
    let result = assemble_source(source).unwrap();
    let (mut with_debug, mut without) = (Vec::new(), Vec::new());
    write_cqb(&mut with_debug, &result, true).unwrap();
    write_cqb(&mut without, &result, false).unwrap();

    let read = read_cqb(&mut Cursor::new(&with_debug)).unwrap();
    let (mut again, mut stripped) = (Vec::new(), Vec::new());
    write_cqb(&mut again, &read, true).unwrap();
    write_cqb(&mut stripped, &read, false).unwrap();
    assert_eq!(again, with_debug);
    assert_eq!(stripped, without);
}
