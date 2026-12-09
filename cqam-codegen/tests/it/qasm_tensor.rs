//! `qtensor` in QASM: the product is an alias of its sources' qubits, and
//! the emitter follows each register's QASM name and size (reference/qasm.md
//! §3.1).

use cqam_codegen::qasm::{EmitConfig, EmitMode, emit_qasm};
use cqam_core::instruction::Instruction;
use cqam_core::parser::{ParsedProgram, parse_program};

/// `source`'s QASM, and the reasons of what it does not implement.
fn emit(source: &str, config: &EmitConfig) -> (String, Vec<String>) {
    let emitted = emit_qasm(&parse_program(source).unwrap(), config);
    (emitted.qasm, emitted.unsupported.into_iter().map(|gap| gap.reason).collect())
}

/// The lines of `qasm` before the program body: its declarations and
/// subroutines.
fn head(qasm: &str) -> &str {
    &qasm[..qasm.find("// === Program Body ===").expect("a standalone program")]
}

/// Gates, a kernel and a measurement on a product of two 2-qubit registers
/// go to the alias, through subroutines and a hybrid register for 4 qubits.
#[test]
fn a_product_is_an_alias_of_its_sources_qubits() {
    let source = "\
#! qubits 2
qprep q0, bell
qprep q1, uniform
qtensor q2, q0, q1
ildi r0, 0
ildi r1, 3
qcnot q2, q2, r0, r1
qkernel entg, q2, q2, r0, r0
qobserve h0, q2
";
    let (qasm, unsupported) = emit(source, &EmitConfig::standalone());
    assert!(unsupported.is_empty(), "{unsupported:?}");
    let declarations = head(&qasm);
    for line in ["qubit[2] q0;", "qubit[2] q1;", "bit[2] H0;", "bit[4] H0_4q;"] {
        assert!(declarations.contains(line), "{line}:\n{qasm}");
    }
    for line in [
        "def cx_at_4q(qubit[4] q, int[64] a, int[64] b) {",
        "    if (a < 0 || a >= 4 || b < 0 || b >= 4 || a == b) { end; }",
        "    if (a == 0 && b == 3) { cx q[0], q[3]; }",
    ] {
        assert!(declarations.lines().any(|l| l == line), "{line}:\n{qasm}");
    }
    let body = &qasm[declarations.len()..];
    for line in [
        "let q2_1 = q0 ++ q1;",
        "cx_at_4q(q2_1, R0, R1);",
        "cx q2_1[0], q2_1[1];",
        "H0_4q = measure q2_1;",
    ] {
        assert!(body.lines().any(|l| l == line), "{line}:\n{qasm}");
    }
    // The sources are prepared on their own qubits, before the alias.
    assert!(body.find("h q0[0];").unwrap() < body.find("let q2_1").unwrap());
    assert!(!qasm.contains("def cx_at("), "no gate on a 2-qubit register");

    // Kernels as subroutines: one for 4 qubits.
    let config = EmitConfig { mode: EmitMode::Standalone, expand_kernels: false, qubits: None };
    let (qasm, _) = emit(source, &config);
    assert!(head(&qasm).contains("def entangle_4q(qubit[4] q) {"), "{qasm}");
    assert!(qasm.lines().any(|l| l == "entangle_4q(q2_1);"), "{qasm}");
}

/// A product of a product is an alias of an alias. A register whose qubits
/// went into a product gets fresh ones for its next state, and so does a
/// product given a state of the registers' size.
#[test]
fn registers_get_fresh_qubits_once_theirs_are_taken() {
    let source = "\
#! qubits 1
qprep q0, uniform
qprep q1, zero
qtensor q2, q0, q1
qprep q3, uniform
qtensor q2, q2, q3
qprep q0, zero
qprep q2, uniform
qobserve h1, q2
qprep q1, zero
qobserve h2, q1
";
    let (qasm, unsupported) = emit(source, &EmitConfig::standalone());
    assert!(unsupported.is_empty(), "{unsupported:?}");
    let declarations = head(&qasm);
    for line in ["qubit[1] q0_1;", "qubit[1] q2_3;", "qubit[1] q1_1;"] {
        assert!(declarations.lines().any(|l| l == line), "{line}:\n{qasm}");
    }
    let body = &qasm[declarations.len()..];
    for line in [
        "let q2_1 = q0 ++ q1;",
        "let q2_2 = q2_1 ++ q3;",
        "reset q0_1;",
        "h q2_3[0];",
        "H1 = measure q2_3;",
        "reset q1_1;",
        "H2 = measure q1_1;",
    ] {
        assert!(body.lines().any(|l| l == line), "{line}:\n{qasm}");
    }
    assert!(!body.contains("qubit["), "a standalone program declares them first:\n{qasm}");

    // A fragment declares each where it is needed.
    let (fragment, _) = emit(source, &EmitConfig::fragment());
    let lines: Vec<&str> = fragment.lines().collect();
    let at = lines.iter().position(|&l| l == "qubit[1] q0_1;").expect("declared");
    assert!(lines[at + 1].starts_with("// QPrep: initialize q0"), "{fragment}");
    assert!(lines.iter().position(|&l| l == "reset q0_1;").unwrap() > at);
}

/// A register with itself is refused, as the VM refuses it, and `++`
/// refuses `q1 ++ q1`: a comment, listed as not implemented.
#[test]
fn a_register_with_itself_is_not_aliased() {
    let instr = Instruction::QTensor { dst: 2, src0: 1, src1: 1 };
    let parsed = ParsedProgram { instructions: vec![instr], ..Default::default() };
    let emitted = emit_qasm(&parsed, &EmitConfig::standalone());
    assert!(!emitted.qasm.contains("let "), "{}", emitted.qasm);
    assert_eq!(emitted.unsupported.len(), 1);
    assert!(emitted.unsupported[0].reason.contains("copy its state"));
}
