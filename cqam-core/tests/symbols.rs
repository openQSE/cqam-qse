//! `.equ` constants, plain `name:` labels and `@` references.

use cqam_core::error::CqamError;
use cqam_core::instruction::Instruction;
use cqam_core::parser::{parse_instruction, parse_program};

fn parse_error(src: &str) -> (usize, String) {
    match parse_program(src) {
        Err(CqamError::ParseError { line, message }) => (line, message),
        other => panic!("expected a parse error, got {:?}", other.map(|p| p.instructions)),
    }
}

#[test]
fn equ_constants_in_code() {
    let src = "\
.equ N, 12
.equ neg, -3
.code
    ildi r0, @N
    ildi r1, @neg
    icmpi r0, @N
    halt
";
    let p = parse_program(src).unwrap();
    assert_eq!(p.instructions[0], Instruction::ILdi { dst: 0, imm: 12 });
    assert_eq!(p.instructions[1], Instruction::ILdi { dst: 1, imm: -3 });
    assert_eq!(p.instructions[2], parse_instruction("ICMPI R0, 12").unwrap());
}

#[test]
fn equ_constants_in_data_directives() {
    let src = "\
.data
    .equ BASE, 100
    .equ STEPS, 0x10
    .equ HALF, 0.5
    .org @BASE
table:
    .i64 @STEPS, 2
half:
    .f64 @HALF
.code
    ildi r0, @table
    halt
";
    let p = parse_program(src).unwrap();
    assert_eq!(p.data_section.labels["table"], (100, 2));
    assert_eq!(&p.data_section.cells[100..102], &[16, 2]);
    assert_eq!(p.data_section.cells[102], 0.5f64.to_bits() as i64);
    assert_eq!(p.instructions[0], Instruction::ILdi { dst: 0, imm: 100 });
}

#[test]
fn equ_errors() {
    assert_eq!(parse_error(".equ N, 1\n.equ N, 2\n").0, 2);
    assert!(parse_error(".equ N, 1\n.equ N, 2\n").1.contains("already defined on line 1"));
    assert!(parse_error(".equ 2N, 1\n").1.contains("not a valid name"));
    assert!(parse_error(".equ N, r3\n").1.contains("not a number"));
    assert!(parse_error(".equ N\n").1.contains("expected '.equ NAME, value'"));
    let (line, msg) = parse_error(".equ msg, 1\n.data\nmsg:\n    .i64 5\n");
    assert_eq!(line, 1);
    assert!(msg.contains("also a data label"), "{}", msg);
    // A data directive can use labels defined above it, not below.
    let (line, msg) = parse_error(".data\nb:\n    .i64 @a\na:\n    .i64 1\n");
    assert_eq!(line, 3);
    assert!(msg.contains("labels defined above it"), "{}", msg);
    // Constants have no length.
    assert!(parse_error(".equ N, 3\n.code\n    ildi r0, @N.len\n").1.contains("is a constant"));
}

#[test]
fn unknown_reference_is_an_error_with_its_line() {
    let (line, msg) = parse_error(".code\n    ildi r0, 1\n    ildi r1, @nowhere\n");
    assert_eq!(line, 3);
    assert!(msg.contains("unknown name '@nowhere'"), "{}", msg);
    assert!(parse_error(".code\n    ildi r1, @\n").1.contains("expected a name after '@'"));
}

#[test]
fn names_that_share_a_prefix_resolve_separately() {
    let src = "\
.data
msg:
    .ascii \"ab\"
msg2:
    .ascii \"cdef\"
.code
    ildi r0, @msg2
    ildi r1, @msg2.len
    ildi r2, @msg
    ildi r3, @msg.len
";
    let p = parse_program(src).unwrap();
    let imms: Vec<_> = p
        .instructions
        .iter()
        .map(|i| match i {
            Instruction::ILdi { imm, .. } => *imm,
            other => panic!("{:?}", other),
        })
        .collect();
    assert_eq!(imms, vec![3, 5, 0, 3]);
}

#[test]
fn strlen_excludes_the_nul() {
    let src = "\
.data
    .org 40
greeting:
    .ascii \"Hello\\n\"
empty:
    .ascii \"\"
.shared
    .org 900
banner:
    .ascii \"ok\"
.code
    ildi r1, @greeting.strlen
    ildi r2, @greeting.len
    ildi r3, @empty.strlen
    ildi r4, @banner.strlen
    ildi r5, @greeting.STRLEN
";
    let p = parse_program(src).unwrap();
    let imms: Vec<_> = p
        .instructions
        .iter()
        .map(|i| match i {
            Instruction::ILdi { imm, .. } => *imm,
            other => panic!("{:?}", other),
        })
        .collect();
    assert_eq!(imms, vec![6, 7, 0, 2, 6]);
}

#[test]
fn references_in_comments_and_strings_are_left_alone() {
    let src = "\
.data
at:
    .ascii \"mail@host\"   # @nothing here
.code
    ildi r0, @at.strlen    # length of @at
";
    let p = parse_program(src).unwrap();
    assert_eq!(p.instructions[0], Instruction::ILdi { dst: 0, imm: 9 });
    assert_eq!(p.data_section.cells[4], '@' as i64);
}

#[test]
fn numeric_jump_addresses_pass_through() {
    // Disassembled stripped binaries write jump targets as `@N`.
    let p = parse_program("    ildi r0, 1\n    jmp @0\n").unwrap();
    assert_eq!(p.instructions[1], Instruction::Jmp { target: "@0".into() });
}

#[test]
fn plain_labels_in_code() {
    let src = "\
.code
start:
    ildi r0, 0
loop: iinc r0, r0
    jmp loop
Done:
    halt
";
    let p = parse_program(src).unwrap();
    assert_eq!(p.instructions[0], Instruction::Label("start".into()));
    assert_eq!(p.instructions[2], Instruction::Label("loop".into()));
    assert_eq!(p.instructions[3], parse_instruction("IINC R0, R0").unwrap());
    assert_eq!(p.instructions[5], Instruction::Label("Done".into()));
    // The label and the instruction on one line share its line number.
    assert_eq!(p.source_lines[2], 4);
    assert_eq!(p.source_lines[3], 4);
    // `label: name` is still the LABEL keyword form.
    assert_eq!(parse_instruction("label: x").unwrap(), Instruction::Label("x".into()));
    assert_eq!(parse_instruction("x:").unwrap(), Instruction::Label("x".into()));
}

#[test]
fn plain_label_then_directive_on_one_line_in_data() {
    let src = "\
.data
msg: .ascii \"hi\"
nums: .i64 1, 2,
           3
.code
    ildi r0, @nums
    ildi r1, @nums.len
";
    let p = parse_program(src).unwrap();
    assert_eq!(p.data_section.labels["msg"], (0, 3));
    assert_eq!(p.data_section.labels["nums"], (3, 3));
    assert_eq!(&p.data_section.cells[3..6], &[1, 2, 3]);
}

#[test]
fn data_directives_use_labels_defined_above() {
    let src = "\
.equ PERM, 10
.data
    .org 100
cycle:
    .i64 1, 2, 3, 0
    .org 200
params:                 # sub-kernel, power, table address, unused, qubits
    .i64 @PERM, 0, @cycle, 0, @cycle.len
greeting:
    .ascii \"hey\"
lengths:
    .i64 @greeting.strlen, @greeting.len
.shared
    .org 900
pointers:
    .i64 @params, @cycle
.code
    ildi r9, @params
";
    let p = parse_program(src).unwrap();
    assert_eq!(&p.data_section.cells[200..205], &[10, 0, 100, 0, 4]);
    let lengths = p.data_section.labels["lengths"].0 as usize;
    assert_eq!(&p.data_section.cells[lengths..lengths + 2], &[3, 4]);
    assert_eq!(p.shared_section.cells, vec![200, 100]);
    assert_eq!(p.instructions[0], Instruction::ILdi { dst: 9, imm: 200 });
}
