//! Mnemonics, registers and keywords are case-insensitive; names (labels,
//! data labels) keep their case.

use cqam_core::instruction::*;
use cqam_core::parser::{parse_instruction, parse_program};

/// Lowercase everything outside double-quoted strings.
fn lowercase_outside_strings(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut in_string = false;
    let mut escaped = false;
    for c in src.chars() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
        } else {
            if c == '"' {
                in_string = true;
            }
            out.push(c.to_ascii_lowercase());
        }
    }
    out
}

/// Every example still assembles to the same program when written in
/// lowercase (labels lowercased consistently).
#[test]
fn every_example_parses_the_same_in_lowercase() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
    let mut checked = 0;
    let mut stack = vec![std::path::PathBuf::from(root)];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().is_none_or(|e| e != "cqam") {
                continue;
            }
            let src = std::fs::read_to_string(&path).unwrap();
            let upper = parse_program(&src).unwrap_or_else(|e| panic!("{}: {}", path.display(), e));
            let lower = parse_program(&lowercase_outside_strings(&src))
                .unwrap_or_else(|e| panic!("{} in lowercase: {}", path.display(), e));
            let show = |p: &cqam_core::parser::ParsedProgram| {
                format!("{:?}", p.instructions).to_lowercase()
            };
            assert_eq!(show(&upper), show(&lower), "{}", path.display());
            assert_eq!(upper.data_section.cells, lower.data_section.cells, "{}", path.display());
            assert_eq!(upper.metadata.qubits, lower.metadata.qubits, "{}", path.display());
            checked += 1;
        }
    }
    assert!(checked >= 40, "found {} examples", checked);
}

#[test]
fn keywords_in_any_case() {
    let cases: &[(&str, Instruction)] = &[
        ("qprep q0, zero", Instruction::QPrep { dst: 0, dist: DistId::Zero }),
        ("QPrep Q1, Ghz", Instruction::QPrep { dst: 1, dist: DistId::Ghz }),
        ("jmpf zf, done", Instruction::JmpF { flag: FlagId::Zf, target: "done".into() }),
        ("ecall print_str", Instruction::Ecall { proc_id: ProcId::PrintStr }),
        ("hreduce meant, h0, f1", Instruction::HReduce { func: ReduceFn::Mean, src: 0, dst: 1 }),
        ("label: Loop", Instruction::Label("Loop".into())),
        ("Label: loop", Instruction::Label("loop".into())),
    ];
    for (src, expected) in cases {
        assert_eq!(&parse_instruction(src).unwrap(), expected, "{}", src);
    }
    assert_eq!(
        parse_instruction("qkernel perm, q0, q0, r8, r9").unwrap(),
        parse_instruction("QKERNEL PERM, Q0, Q0, R8, R9").unwrap()
    );
    assert_eq!(
        parse_instruction("qobserve h0, q0, Prob, r3").unwrap(),
        parse_instruction("QOBSERVE H0, Q0, PROB, R3").unwrap()
    );
    assert_eq!(
        parse_instruction("qrot q0, q0, r1, y, f0").unwrap(),
        parse_instruction("QROT Q0, Q0, R1, Y, F0").unwrap()
    );
}

#[test]
fn directives_and_pragmas_in_any_case() {
    let src = "#! QUBITS 3\n.DATA\nmsg:\n    .ASCIIZ \"Hi\"\nvals:\n    .I64 1, 2\n.CODE\n    ildi r0, @msg\n    halt\n";
    let parsed = parse_program(src).unwrap();
    assert_eq!(parsed.metadata.qubits, Some(3));
    assert_eq!(parsed.data_section.cells, vec![72, 105, 0, 1, 2]);
}

/// Label names are case-sensitive: `Loop` and `loop` are different labels.
#[test]
fn label_names_keep_their_case() {
    let parsed = parse_program("LABEL: Loop\nJMP loop\n").unwrap();
    assert_eq!(parsed.instructions[0], Instruction::Label("Loop".into()));
    assert_eq!(parsed.instructions[1], Instruction::Jmp { target: "loop".into() });
}
