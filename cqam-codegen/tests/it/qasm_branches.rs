//! Forward branches in QASM: a `jif` over straight code is an OpenQASM 3
//! `if` on the predicate register; other jumps stay comments
//! (reference/qasm.md §4.9).

use cqam_codegen::qasm::{EmitConfig, emit_qasm};
use cqam_core::parser::parse_program;

/// `source`'s QASM program body, and the reasons of what it does not
/// implement.
fn emit(source: &str) -> (String, Vec<String>) {
    let emitted = emit_qasm(&parse_program(source).unwrap(), &EmitConfig::standalone());
    let start = emitted.qasm.find("// === Program Body ===").expect("a standalone program");
    let end = emitted.qasm.find("// === End CQAM").expect("a footer");
    let body = emitted.qasm[start..end].trim_end().to_string();
    (body, emitted.unsupported.into_iter().map(|gap| gap.reason).collect())
}

const PREAMBLE: &str = "ildi r0, 0\nildi r2, 2\nqprep q0, bell\nqmeas r3, q0, r0\n";

/// A correction by an outcome: `jif`, `jmp` over the correction.
#[test]
fn a_correction_is_an_if_on_the_outcome() {
    let (body, gaps) = emit(&format!(
        "{PREAMBLE}jif r3, fix\njmp done\nfix:\nqflip q0, q0, r2\ndone:\nqobserve h0, q0\nhalt\n"
    ));
    assert!(
        body.contains(
            "R3 = int[64](measure_at(q0, R0));\nif (R3 != 0) {\n    x_mask(q0, R2);\n}\n\
             // @cqam.label done\nH0 = measure q0;"
        ),
        "{body}"
    );
    assert!(!body.contains("@cqam.jif") && !body.contains("@cqam.jmp"), "{body}");
    assert!(!gaps.iter().any(|gap| gap.contains("jump")), "{gaps:?}");
}

/// A skip: the block runs when the predicate is 0.
#[test]
fn a_skip_is_an_if_on_zero() {
    let (body, _) = emit(&format!("{PREAMBLE}jif r3, done\nqflip q0, q0, r2\ndone:\nhalt\n"));
    assert!(body.contains("if (R3 == 0) {\n    x_mask(q0, R2);\n}\n// @cqam.label done"), "{body}");
}

/// Both blocks: an `if` with an `else`.
#[test]
fn both_blocks_are_an_if_else() {
    let (body, _) = emit(&format!(
        "{PREAMBLE}jif r3, one\nqflip q0, q0, r2\njmp done\none:\nqphase q0, q0, r2\ndone:\nhalt\n"
    ));
    assert!(
        body.contains(
            "if (R3 == 0) {\n    x_mask(q0, R2);\n} else {\n    z_mask(q0, R2);\n}\n\
             // @cqam.label done"
        ),
        "{body}"
    );
}

/// What stays comments: a backward jump, a block with a label or a jump in
/// it, a label between the blocks that another jump targets, and a block
/// that declares qubits.
#[test]
fn other_jumps_stay_comments() {
    let cases = [
        "back:\nqflip q0, q0, r2\njif r3, back\nhalt\n",
        "jif r3, done\nqflip q0, q0, r2\nmid:\nqflip q0, q0, r2\ndone:\nhalt\n",
        "jif r3, done\nqflip q0, q0, r2\ncall sub\ndone:\nhalt\nsub:\nret\n",
        "jif r3, one\njmp done\none:\nqflip q0, q0, r2\ndone:\njmp one\n",
        "jif r3, done\nqprep q1, zero\nqtensor q2, q0, q1\ndone:\nhalt\n",
    ];
    for case in cases {
        let (body, gaps) = emit(&format!("{PREAMBLE}{case}"));
        assert!(!body.contains("if (R3"), "{case}:\n{body}");
        assert!(body.contains("// @cqam.jif R3"), "{case}:\n{body}");
        assert!(gaps.iter().any(|gap| gap.starts_with("jif")), "{case}: {gaps:?}");
    }
}

/// Branches one after another are `if`s one after another, and the QASM
/// stays well-formed.
#[test]
fn consecutive_branches_are_consecutive_ifs() {
    let (body, gaps) = emit(&format!(
        "{PREAMBLE}qmeas r4, q0, r2\njif r3, a\njmp b\na:\nqflip q0, q0, r2\nb:\njif r4, c\n\
         jmp d\nc:\nqphase q0, q0, r2\nd:\nhalt\n"
    ));
    assert_eq!(body.matches("if (R").count(), 2, "{body}");
    assert_eq!(body.matches('{').count(), body.matches('}').count(), "{body}");
    assert!(gaps.iter().all(|gap| !gap.contains("jump")), "{gaps:?}");
}
