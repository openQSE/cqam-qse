//! Tests for the CQAM assembly text parser.
//!
//! Covers successful parsing of every instruction variant, comment stripping,
//! register range validation, error propagation, and `parse_program`.

use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::CqamError;
use cqam_core::instruction::*;
use cqam_core::parser::{
    ParseWarning, parse_instruction, parse_instruction_at, parse_line_at, parse_program,
};

// ===========================================================================
// Blank lines and comments
// ===========================================================================

#[test]
fn test_parse_nop_blank_line() {
    assert_eq!(parse_instruction("").unwrap(), Instruction::Nop);
    assert_eq!(parse_instruction("   ").unwrap(), Instruction::Nop);
    assert_eq!(parse_instruction("\t").unwrap(), Instruction::Nop);
}

#[test]
fn test_parse_comment_hash() {
    assert_eq!(parse_instruction("# comment").unwrap(), Instruction::Nop);
    assert_eq!(parse_instruction("  # indented").unwrap(), Instruction::Nop);
}

#[test]
fn test_parse_comment_double_slash() {
    assert_eq!(parse_instruction("// comment").unwrap(), Instruction::Nop);
}

#[test]
fn test_parse_inline_comment() {
    assert_eq!(
        parse_instruction("IADD R3, R1, R2 # sum").unwrap(),
        Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_inline_comment_double_slash() {
    assert_eq!(
        parse_instruction("ILDI R0, 42 // load immediate").unwrap(),
        Instruction::ILdi { dst: 0, imm: 42 }
    );
}

#[test]
fn test_comment_markers_inside_strings_are_text() {
    let src = "\
.data
s:
    .ascii \"#1 // \\\"#\\\" \"   # comment
t:  .ascii \"a#b\" // comment
.code
    ildi r0, @s.strlen  # 10
    ildi r1, @t.strlen
    halt
";
    let p = parse_program(src).unwrap();
    let text: String = p.data_section.cells[..10].iter().map(|&c| c as u8 as char).collect();
    assert_eq!(text, "#1 // \"#\" ");
    assert_eq!(p.instructions[0], Instruction::ILdi { dst: 0, imm: 10 });
    assert_eq!(p.instructions[1], Instruction::ILdi { dst: 1, imm: 3 });
}

// ===========================================================================
// NOP
// ===========================================================================

#[test]
fn test_parse_nop_explicit() {
    assert_eq!(parse_instruction("NOP").unwrap(), Instruction::Nop);
}

// ===========================================================================
// Integer arithmetic
// ===========================================================================

#[test]
fn test_parse_iadd() {
    assert_eq!(
        parse_instruction("IADD R3, R1, R2").unwrap(),
        Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_isub() {
    assert_eq!(
        parse_instruction("ISUB R4, R3, R1").unwrap(),
        Instruction::ISub { dst: 4, lhs: 3, rhs: 1 }
    );
}

#[test]
fn test_parse_imul() {
    assert_eq!(
        parse_instruction("IMUL R5, R0, R1").unwrap(),
        Instruction::IMul { dst: 5, lhs: 0, rhs: 1 }
    );
}

#[test]
fn test_parse_idiv() {
    assert_eq!(
        parse_instruction("IDIV R6, R2, R3").unwrap(),
        Instruction::IDiv { dst: 6, lhs: 2, rhs: 3 }
    );
}

#[test]
fn test_parse_imod() {
    assert_eq!(
        parse_instruction("IMOD R7, R5, R1").unwrap(),
        Instruction::IMod { dst: 7, lhs: 5, rhs: 1 }
    );
}

// ===========================================================================
// Integer bitwise
// ===========================================================================

#[test]
fn test_parse_iand() {
    assert_eq!(
        parse_instruction("IAND R0, R1, R2").unwrap(),
        Instruction::IAnd { dst: 0, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_ior() {
    assert_eq!(
        parse_instruction("IOR R3, R4, R5").unwrap(),
        Instruction::IOr { dst: 3, lhs: 4, rhs: 5 }
    );
}

#[test]
fn test_parse_ixor() {
    assert_eq!(
        parse_instruction("IXOR R6, R7, R8").unwrap(),
        Instruction::IXor { dst: 6, lhs: 7, rhs: 8 }
    );
}

#[test]
fn test_parse_inot() {
    assert_eq!(parse_instruction("INOT R3, R1").unwrap(), Instruction::INot { dst: 3, src: 1 });
}

#[test]
fn test_parse_ishl() {
    assert_eq!(
        parse_instruction("ISHL R4, R1, 3").unwrap(),
        Instruction::IShl { dst: 4, src: 1, amt: 3 }
    );
}

#[test]
fn test_parse_ishr() {
    assert_eq!(
        parse_instruction("ISHR R5, R2, 8").unwrap(),
        Instruction::IShr { dst: 5, src: 2, amt: 8 }
    );
}

// ===========================================================================
// Integer memory
// ===========================================================================

#[test]
fn test_parse_ildi() {
    assert_eq!(parse_instruction("ILDI R0, 42").unwrap(), Instruction::ILdi { dst: 0, imm: 42 });
}

#[test]
fn test_parse_ildi_negative() {
    assert_eq!(
        parse_instruction("ILDI R1, -100").unwrap(),
        Instruction::ILdi { dst: 1, imm: -100 }
    );
}

#[test]
fn test_parse_ildi_zero() {
    assert_eq!(parse_instruction("ILDI R0, 0").unwrap(), Instruction::ILdi { dst: 0, imm: 0 });
}

#[test]
fn test_parse_ildm() {
    assert_eq!(
        parse_instruction("ILDM R5, 1000").unwrap(),
        Instruction::ILdm { dst: 5, addr: 1000 }
    );
}

#[test]
fn test_parse_ildm_hex() {
    assert_eq!(
        parse_instruction("ILDM R5, 0x1000").unwrap(),
        Instruction::ILdm { dst: 5, addr: 4096 }
    );
}

#[test]
fn test_parse_istr() {
    assert_eq!(parse_instruction("ISTR R1, 100").unwrap(), Instruction::IStr { src: 1, addr: 100 });
}

// ===========================================================================
// Integer comparison
// ===========================================================================

#[test]
fn test_parse_ieq() {
    assert_eq!(
        parse_instruction("IEQ R0, R1, R2").unwrap(),
        Instruction::IEq { dst: 0, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_ilt() {
    assert_eq!(
        parse_instruction("ILT R3, R4, R5").unwrap(),
        Instruction::ILt { dst: 3, lhs: 4, rhs: 5 }
    );
}

#[test]
fn test_parse_igt() {
    assert_eq!(
        parse_instruction("IGT R6, R7, R8").unwrap(),
        Instruction::IGt { dst: 6, lhs: 7, rhs: 8 }
    );
}

// ===========================================================================
// Float arithmetic
// ===========================================================================

#[test]
fn test_parse_fadd() {
    assert_eq!(
        parse_instruction("FADD F2, F0, F1").unwrap(),
        Instruction::FAdd { dst: 2, lhs: 0, rhs: 1 }
    );
}

#[test]
fn test_parse_fsub() {
    assert_eq!(
        parse_instruction("FSUB F3, F1, F2").unwrap(),
        Instruction::FSub { dst: 3, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_fmul() {
    assert_eq!(
        parse_instruction("FMUL F4, F0, F1").unwrap(),
        Instruction::FMul { dst: 4, lhs: 0, rhs: 1 }
    );
}

#[test]
fn test_parse_fdiv() {
    assert_eq!(
        parse_instruction("FDIV F5, F2, F3").unwrap(),
        Instruction::FDiv { dst: 5, lhs: 2, rhs: 3 }
    );
}

#[test]
fn test_parse_fldi() {
    assert_eq!(parse_instruction("FLDI F0, 314").unwrap(), Instruction::FLdi { dst: 0, imm: 314 });
}

#[test]
fn test_parse_fldm() {
    assert_eq!(parse_instruction("FLDM F1, 200").unwrap(), Instruction::FLdm { dst: 1, addr: 200 });
}

#[test]
fn test_parse_fstr() {
    assert_eq!(parse_instruction("FSTR F2, 300").unwrap(), Instruction::FStr { src: 2, addr: 300 });
}

#[test]
fn test_parse_feq() {
    assert_eq!(
        parse_instruction("FEQ R0, F1, F2").unwrap(),
        Instruction::FEq { dst: 0, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_flt() {
    assert_eq!(
        parse_instruction("FLT R1, F3, F4").unwrap(),
        Instruction::FLt { dst: 1, lhs: 3, rhs: 4 }
    );
}

#[test]
fn test_parse_fgt() {
    assert_eq!(
        parse_instruction("FGT R2, F5, F6").unwrap(),
        Instruction::FGt { dst: 2, lhs: 5, rhs: 6 }
    );
}

// ===========================================================================
// Complex
// ===========================================================================

#[test]
fn test_parse_zadd() {
    assert_eq!(
        parse_instruction("ZADD Z1, Z0, Z2").unwrap(),
        Instruction::ZAdd { dst: 1, lhs: 0, rhs: 2 }
    );
}

#[test]
fn test_parse_zsub() {
    assert_eq!(
        parse_instruction("ZSUB Z3, Z1, Z2").unwrap(),
        Instruction::ZSub { dst: 3, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_zmul() {
    assert_eq!(
        parse_instruction("ZMUL Z4, Z0, Z1").unwrap(),
        Instruction::ZMul { dst: 4, lhs: 0, rhs: 1 }
    );
}

#[test]
fn test_parse_zdiv() {
    assert_eq!(
        parse_instruction("ZDIV Z5, Z2, Z3").unwrap(),
        Instruction::ZDiv { dst: 5, lhs: 2, rhs: 3 }
    );
}

#[test]
fn test_parse_zldi() {
    assert_eq!(
        parse_instruction("ZLDI Z0, 1, -1").unwrap(),
        Instruction::ZLdi { dst: 0, imm_re: 1, imm_im: -1 }
    );
}

#[test]
fn test_parse_zldm() {
    assert_eq!(parse_instruction("ZLDM Z1, 400").unwrap(), Instruction::ZLdm { dst: 1, addr: 400 });
}

#[test]
fn test_parse_zstr() {
    assert_eq!(parse_instruction("ZSTR Z2, 500").unwrap(), Instruction::ZStr { src: 2, addr: 500 });
}

// ===========================================================================
// Register-indirect memory
// ===========================================================================

#[test]
fn test_parse_ildx() {
    assert_eq!(
        parse_instruction("ILDX R3, R5").unwrap(),
        Instruction::ILdx { dst: 3, addr_reg: 5 }
    );
}

#[test]
fn test_parse_istrx() {
    assert_eq!(
        parse_instruction("ISTRX R0, R1").unwrap(),
        Instruction::IStrx { src: 0, addr_reg: 1 }
    );
}

#[test]
fn test_parse_fldx() {
    assert_eq!(
        parse_instruction("FLDX F2, R4").unwrap(),
        Instruction::FLdx { dst: 2, addr_reg: 4 }
    );
}

#[test]
fn test_parse_fstrx() {
    assert_eq!(
        parse_instruction("FSTRX F7, R3").unwrap(),
        Instruction::FStrx { src: 7, addr_reg: 3 }
    );
}

#[test]
fn test_parse_zldx() {
    assert_eq!(
        parse_instruction("ZLDX Z1, R6").unwrap(),
        Instruction::ZLdx { dst: 1, addr_reg: 6 }
    );
}

#[test]
fn test_parse_zstrx() {
    assert_eq!(
        parse_instruction("ZSTRX Z5, R2").unwrap(),
        Instruction::ZStrx { src: 5, addr_reg: 2 }
    );
}

#[test]
fn test_parse_ildx_missing_operand() {
    assert!(parse_instruction("ILDX R3").is_err());
}

#[test]
fn test_parse_istrx_too_many_operands() {
    assert!(parse_instruction("ISTRX R0, R1, R2").is_err());
}

#[test]
fn test_parse_fldx_invalid_register() {
    assert!(parse_instruction("FLDX F2, 100").is_err());
}

#[test]
fn test_parse_zstrx_max_regs() {
    assert_eq!(
        parse_instruction("ZSTRX Z15, R15").unwrap(),
        Instruction::ZStrx { src: 15, addr_reg: 15 }
    );
}

#[test]
fn test_parse_indirect_in_program() {
    let source = "\
ILDI R1, 100
ILDI R0, 42
ISTRX R0, R1
ILDX R2, R1
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 5);
    assert_eq!(program[2], Instruction::IStrx { src: 0, addr_reg: 1 });
    assert_eq!(program[3], Instruction::ILdx { dst: 2, addr_reg: 1 });
}

// ===========================================================================
// Type conversion
// ===========================================================================

#[test]
fn test_parse_cvtif() {
    assert_eq!(
        parse_instruction("CVTIF F0, R1").unwrap(),
        Instruction::CvtIF { dst_f: 0, src_i: 1 }
    );
}

#[test]
fn test_parse_cvtfi() {
    assert_eq!(
        parse_instruction("CVTFI R0, F1").unwrap(),
        Instruction::CvtFI { dst_i: 0, src_f: 1 }
    );
}

#[test]
fn test_parse_cvtfz() {
    assert_eq!(
        parse_instruction("CVTFZ Z0, F1").unwrap(),
        Instruction::CvtFZ { dst_z: 0, src_f: 1 }
    );
}

#[test]
fn test_parse_cvtzf() {
    assert_eq!(
        parse_instruction("CVTZF F0, Z1").unwrap(),
        Instruction::CvtZF { dst_f: 0, src_z: 1 }
    );
}

// ===========================================================================
// Configuration query
// ===========================================================================

#[test]
fn test_parse_iqcfg() {
    assert_eq!(parse_instruction("IQCFG R5").unwrap(), Instruction::IQCfg { dst: 5 });
}

#[test]
fn test_parse_iqcfg_no_operand() {
    assert!(parse_instruction("IQCFG").is_err());
}

#[test]
fn test_parse_iqcfg_too_many_operands() {
    assert!(parse_instruction("IQCFG R5, R6").is_err());
}

// ===========================================================================
// Control flow
// ===========================================================================

#[test]
fn test_parse_jmp() {
    assert_eq!(parse_instruction("JMP LOOP").unwrap(), Instruction::Jmp { target: "LOOP".into() });
}

#[test]
fn test_parse_jif() {
    assert_eq!(
        parse_instruction("JIF R0, THEN").unwrap(),
        Instruction::Jif { pred: 0, target: "THEN".into() }
    );
}

#[test]
fn test_parse_call() {
    assert_eq!(
        parse_instruction("CALL FUNC").unwrap(),
        Instruction::Call { target: "FUNC".into() }
    );
}

#[test]
fn test_parse_ret() {
    assert_eq!(parse_instruction("RET").unwrap(), Instruction::Ret);
}

#[test]
fn test_parse_halt() {
    assert_eq!(parse_instruction("HALT").unwrap(), Instruction::Halt);
}

#[test]
fn test_parse_label() {
    assert_eq!(parse_instruction("LABEL: LOOP").unwrap(), Instruction::Label("LOOP".into()));
}

// ===========================================================================
// Quantum
// ===========================================================================

#[test]
fn test_parse_qprep() {
    assert_eq!(
        parse_instruction("QPREP Q0, 0").unwrap(),
        Instruction::QPrep { dst: 0, dist: DistId::Zero }
    );
}

#[test]
fn test_parse_qprep_bell() {
    assert_eq!(
        parse_instruction("QPREP Q1, 2").unwrap(),
        Instruction::QPrep { dst: 1, dist: DistId::Bell }
    );
}

#[test]
fn test_parse_qkernel() {
    assert_eq!(
        parse_instruction("QKERNEL ENTG, Q1, Q0, R2, R3").unwrap(),
        Instruction::QKernel {
            dst: 1,
            src: 0,
            kernel: KernelId::Entangle,
            ctx0: 2,
            ctx1: 3,
            ctx2: None
        }
    );
}

#[test]
fn test_parse_qobserve() {
    assert_eq!(
        parse_instruction("QOBSERVE H0, Q1").unwrap(),
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 }
    );
}

// (QSAMPLE parse tests removed: QSAMPLE was removed from the ISA.)

#[test]
fn test_parse_qload() {
    assert_eq!(
        parse_instruction("QLOAD Q2, 10").unwrap(),
        Instruction::QLoad { dst_q: 2, addr: 10 }
    );
}

#[test]
fn test_parse_qstore() {
    assert_eq!(
        parse_instruction("QSTORE Q2, 10").unwrap(),
        Instruction::QStore { src_q: 2, addr: 10 }
    );
}

// ===========================================================================
// Hybrid
// ===========================================================================

#[test]
fn test_parse_hfork() {
    assert_eq!(parse_instruction("HFORK").unwrap(), Instruction::HFork);
}

#[test]
fn test_parse_hmerge() {
    assert_eq!(parse_instruction("HMERGE").unwrap(), Instruction::HMerge);
}

#[test]
fn test_parse_jmpf_by_name() {
    assert_eq!(
        parse_instruction("JMPF QF, THEN").unwrap(),
        Instruction::JmpF { flag: FlagId::Qf, target: "THEN".into() }
    );
    assert_eq!(
        parse_instruction("JMPF EF, LABEL").unwrap(),
        Instruction::JmpF { flag: FlagId::Ef, target: "LABEL".into() }
    );
    assert_eq!(
        parse_instruction("JMPF IF, DONE").unwrap(),
        Instruction::JmpF { flag: FlagId::If, target: "DONE".into() }
    );
}

#[test]
fn test_parse_jmpf_by_number() {
    // Numeric IDs still accepted for backward compatibility
    assert_eq!(
        parse_instruction("JMPF 4, THEN").unwrap(),
        Instruction::JmpF { flag: FlagId::Qf, target: "THEN".into() }
    );
}

#[test]
fn test_parse_hreduce() {
    assert_eq!(
        parse_instruction("HREDUCE ROUND, H0, R1").unwrap(),
        Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Round }
    );
}

// ===========================================================================
// Register range tests
// ===========================================================================

#[test]
fn test_parse_max_int_register() {
    assert_eq!(
        parse_instruction("IADD R15, R14, R13").unwrap(),
        Instruction::IAdd { dst: 15, lhs: 14, rhs: 13 }
    );
}

#[test]
fn test_parse_max_float_register() {
    assert_eq!(
        parse_instruction("FADD F15, F14, F13").unwrap(),
        Instruction::FAdd { dst: 15, lhs: 14, rhs: 13 }
    );
}

#[test]
fn test_parse_max_complex_register() {
    assert_eq!(
        parse_instruction("ZADD Z15, Z14, Z13").unwrap(),
        Instruction::ZAdd { dst: 15, lhs: 14, rhs: 13 }
    );
}

#[test]
fn test_parse_max_quantum_register() {
    assert_eq!(
        parse_instruction("QPREP Q7, 0").unwrap(),
        Instruction::QPrep { dst: 7, dist: DistId::Zero }
    );
}

#[test]
fn test_parse_max_hybrid_register() {
    assert_eq!(
        parse_instruction("QOBSERVE H7, Q7").unwrap(),
        Instruction::QObserve { dst_h: 7, src_q: 7, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 }
    );
}

// --- Error cases -------------------------------------------------------------

#[test]
fn test_parse_unknown_returns_error() {
    assert!(parse_instruction("FOOBAR x, y").is_err());
    assert!(parse_instruction("UNKNOWN").is_err());
}

#[test]
fn test_parse_missing_operands_returns_error() {
    assert!(parse_instruction("IADD R3, R1").is_err());
    assert!(parse_instruction("ILDI R0").is_err());
    assert!(parse_instruction("JMP").is_err());
    assert!(parse_instruction("LABEL:").is_err());
}

#[test]
fn test_parse_whitespace_tolerance() {
    assert_eq!(
        parse_instruction("  IADD   R3 ,  R1  ,  R2  ").unwrap(),
        Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_out_of_range_register_returns_error() {
    // R16 is out of range (only R0-R15)
    assert!(parse_instruction("IADD R16, R0, R1").is_err());
    // Q8 is out of range (only Q0-Q7)
    assert!(parse_instruction("QPREP Q8, 0").is_err());
}

// ===========================================================================
// parse_program integration
// ===========================================================================

#[test]
fn test_parse_program_multiline() {
    let source = "\
# This is a comment
ILDI R1, 42
ILDI R2, 8

// Another comment
IADD R3, R1, R2
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 4);
    assert_eq!(program[0], Instruction::ILdi { dst: 1, imm: 42 });
    assert_eq!(program[1], Instruction::ILdi { dst: 2, imm: 8 });
    assert_eq!(program[2], Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 });
    assert_eq!(program[3], Instruction::Halt);
}

#[test]
fn test_parse_program_filters_nops() {
    let source = "\
# comment

// another comment
ILDI R1, 10
HALT
";
    let program = parse_program(source).unwrap().instructions;
    for instr in &program {
        assert!(!matches!(instr, Instruction::Nop));
    }
    assert_eq!(program.len(), 2);
}

#[test]
fn test_parse_program_keeps_explicit_nops() {
    let program = parse_program("nop\nnop\nhalt\n").unwrap().instructions;
    assert_eq!(program, vec![Instruction::Nop, Instruction::Nop, Instruction::Halt]);
}

#[test]
fn test_parse_program_explicit_nops_take_addresses() {
    // Blank and comment lines take no address; each `nop` takes one, so the
    // label after them is instruction 3 and the jump after it is 4.
    let source = "\
ildi r0, 1
# padding
nop

NOP    // second
target:
jmp target
";
    let parsed = parse_program(source).unwrap();
    assert_eq!(
        parsed.instructions,
        vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::Nop,
            Instruction::Nop,
            Instruction::Label("target".to_string()),
            Instruction::Jmp { target: "target".to_string() },
        ]
    );
    assert_eq!(parsed.source_lines, vec![1, 3, 5, 6, 7]);
}

#[test]
fn test_parse_program_labelled_nop() {
    let program = parse_program("spin: nop\njmp spin\n").unwrap().instructions;
    assert_eq!(
        program,
        vec![
            Instruction::Label("spin".to_string()),
            Instruction::Nop,
            Instruction::Jmp { target: "spin".to_string() },
        ]
    );
}

#[test]
fn test_parse_program_keeps_qxch_self_swap_as_nop() {
    // isa.md: a self-swap encodes as `nop`; it still takes its address.
    let program = parse_program("qxch q2, q2\nhalt\n").unwrap().instructions;
    assert_eq!(program, vec![Instruction::Nop, Instruction::Halt]);
}

/// The parser returns its warnings, with their lines, instead of printing
/// them.
#[test]
fn test_parse_program_returns_warnings() {
    let parsed = parse_program("# swap\nqxch q1, q2\n\nqxch q3, q3\nhalt\n").unwrap();
    assert_eq!(
        parsed.warnings,
        vec![ParseWarning {
            line: 4,
            message: "qxch q3, q3 swaps a register with itself; it is a nop".to_string(),
        }]
    );
    assert_eq!(
        parsed.warnings[0].to_string(),
        "line 4: qxch q3, q3 swaps a register with itself; it is a nop"
    );
    assert!(parse_program("qxch q1, q2\nhalt\n").unwrap().warnings.is_empty());
}

#[test]
fn test_parse_line_at_tells_blank_from_nop() {
    assert_eq!(parse_line_at("", 1).unwrap(), None);
    assert_eq!(parse_line_at("   # just a comment", 1).unwrap(), None);
    assert_eq!(parse_line_at("// another", 1).unwrap(), None);
    assert_eq!(parse_line_at("nop", 1).unwrap(), Some(Instruction::Nop));
    assert_eq!(parse_line_at("  nop # with comment", 1).unwrap(), Some(Instruction::Nop));
}

#[test]
fn test_parse_program_records_source_lines() {
    let source = "\
#! qubits 2
# comment

LABEL: start
ILDI R1, 10
.data
    .i64 1, 2, 3
.code
HALT
";
    let parsed = parse_program(source).unwrap();
    assert_eq!(parsed.instructions.len(), parsed.source_lines.len());
    // Comments, blanks, pragmas, and data-section lines are skipped.
    assert_eq!(parsed.source_lines, vec![4, 5, 9]);
}

#[test]
fn test_parse_program_propagates_error() {
    let source = "\
ILDI R1, 10
FOOBAR x, y
HALT
";
    assert!(parse_program(source).is_err());
}

#[test]
fn test_parse_program_with_labels() {
    let source = "\
LABEL: START
ILDI R0, 1
ILDI R1, 10
LABEL: LOOP
IADD R0, R0, R1
JMP LOOP
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 6);
    assert_eq!(program[0], Instruction::Label("START".into()));
    assert_eq!(program[1], Instruction::ILdi { dst: 0, imm: 1 });
    assert_eq!(program[2], Instruction::ILdi { dst: 1, imm: 10 });
    assert_eq!(program[3], Instruction::Label("LOOP".into()));
    assert_eq!(program[4], Instruction::IAdd { dst: 0, lhs: 0, rhs: 1 });
    assert_eq!(program[5], Instruction::Jmp { target: "LOOP".into() });
}

#[test]
fn test_parse_program_quantum_workflow() {
    let source = "\
QPREP Q0, ZERO
QKERNEL ENTG, Q1, Q0, R0, R1
QOBSERVE H0, Q1
HREDUCE ARGMX, H0, R2
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 5);
    assert_eq!(program[0], Instruction::QPrep { dst: 0, dist: DistId::Zero });
    assert_eq!(
        program[1],
        Instruction::QKernel {
            dst: 1,
            src: 0,
            kernel: KernelId::Entangle,
            ctx0: 0,
            ctx1: 1,
            ctx2: None
        }
    );
    assert_eq!(
        program[2],
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 }
    );
    assert_eq!(program[3], Instruction::HReduce { src: 0, dst: 2, func: ReduceFn::Argmax });
    assert_eq!(program[4], Instruction::Halt);
}

#[test]
fn test_parse_program_empty_source() {
    let program = parse_program("").unwrap().instructions;
    assert!(program.is_empty());
}

#[test]
fn test_parse_program_only_comments() {
    let source = "\
# comment 1
// comment 2
# comment 3
";
    let program = parse_program(source).unwrap().instructions;
    assert!(program.is_empty());
}

// --- Additional error case tests ---

#[test]
fn test_parse_error_contains_line_info() {
    let source = "ILDI R0, 42\nFOOBAR\nHALT";
    let err = parse_program(source).unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("line 2"), "Error message should contain line number: {}", msg);
}

/// A single line parsed alone is line 1 of its text, not line 0.
#[test]
fn test_parse_instruction_errors_are_at_line_1() {
    for text in ["foobar", "iadd r0", "ildi r16, 1"] {
        match parse_instruction(text) {
            Err(CqamError::ParseError { line, .. }) => assert_eq!(line, 1, "{text}"),
            other => panic!("{text}: {other:?}"),
        }
    }
}

#[test]
fn test_parse_error_missing_operands_message() {
    let err = parse_instruction("IADD R0").unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("IADD"), "Error should mention instruction: {}", msg);
}

#[test]
fn test_parse_error_invalid_register() {
    let err = parse_instruction("IADD R0, R1, X2").unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("invalid register"), "Error should mention invalid register: {}", msg);
}

// --- Edge cases --------------------------------------------------------------

#[test]
fn test_parse_ildi_hex_immediate() {
    assert_eq!(parse_instruction("ILDI R0, 0xFF").unwrap(), Instruction::ILdi { dst: 0, imm: 255 });
}

#[test]
fn test_parse_ildi_min_negative() {
    assert_eq!(
        parse_instruction("ILDI R0, -32768").unwrap(),
        Instruction::ILdi { dst: 0, imm: -32768 }
    );
}

#[test]
fn test_parse_ildi_max_positive() {
    assert_eq!(
        parse_instruction("ILDI R0, 32767").unwrap(),
        Instruction::ILdi { dst: 0, imm: 32767 }
    );
}

#[test]
fn test_parse_lowercase_opcode_accepted() {
    let add = Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 };
    assert_eq!(parse_instruction("iadd r0, r1, r2").unwrap(), add);
}

#[test]
fn test_parse_mixed_case_opcode_accepted() {
    let add = Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 };
    assert_eq!(parse_instruction("Iadd R0, r1, R2").unwrap(), add);
}

#[test]
fn test_parse_unknown_lowercase_opcode_names_it_as_written() {
    let err = parse_instruction("iaddd r0, r1, r2").unwrap_err().to_string();
    assert!(err.contains("Unknown instruction: 'iaddd'"), "{}", err);
}

#[test]
fn test_parse_trailing_whitespace_line() {
    assert_eq!(parse_instruction("   \t  ").unwrap(), Instruction::Nop);
}

#[test]
fn test_parse_program_multiple_empty_lines() {
    let source = "\
ILDI R0, 1



ILDI R1, 2
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 3);
    assert_eq!(program[0], Instruction::ILdi { dst: 0, imm: 1 });
    assert_eq!(program[1], Instruction::ILdi { dst: 1, imm: 2 });
    assert_eq!(program[2], Instruction::Halt);
}

// --- Additional edge cases ---------------------------------------------------

#[test]
fn test_parse_ildi_out_of_range_positive() {
    // 32768 exceeds i16::MAX (32767), should fail
    assert!(parse_instruction("ILDI R0, 32768").is_err());
}

#[test]
fn test_parse_ildi_out_of_range_negative() {
    // -32769 is below i16::MIN (-32768), should fail
    assert!(parse_instruction("ILDI R0, -32769").is_err());
}

#[test]
fn test_parse_ildi_hex_out_of_range() {
    // 0x8000 = 32768, exceeds i16::MAX
    assert!(parse_instruction("ILDI R0, 0x8000").is_err());
}

#[test]
fn test_parse_ildi_hex_max_valid() {
    // 0x7FFF = 32767, should succeed
    assert_eq!(
        parse_instruction("ILDI R0, 0x7FFF").unwrap(),
        Instruction::ILdi { dst: 0, imm: 32767 }
    );
}

#[test]
fn test_parse_fldi_negative() {
    // FLDI uses i16 immediate just like ILDI
    assert_eq!(
        parse_instruction("FLDI F0, -100").unwrap(),
        Instruction::FLdi { dst: 0, imm: -100 }
    );
}

#[test]
fn test_parse_label_with_underscore() {
    assert_eq!(
        parse_instruction("LABEL: MY_LABEL_123").unwrap(),
        Instruction::Label("MY_LABEL_123".into())
    );
}

#[test]
fn test_parse_jmp_to_label_with_digits() {
    assert_eq!(
        parse_instruction("JMP LOOP_42").unwrap(),
        Instruction::Jmp { target: "LOOP_42".into() }
    );
}

// ===========================================================================
// QKERNELF / QKERNELZ parse tests
// ===========================================================================

#[test]
fn test_parse_qkernelf() {
    assert_eq!(
        parse_instruction("QKERNELF DROT, Q1, Q0, F3, F4").unwrap(),
        Instruction::QKernelF { dst: 1, src: 0, kernel: KernelId::Rotate, fctx0: 3, fctx1: 4 }
    );
}

#[test]
fn test_parse_qkernelf_max_regs() {
    assert_eq!(
        parse_instruction("QKERNELF PERM, Q7, Q7, F15, F15").unwrap(),
        Instruction::QKernelF {
            dst: 7,
            src: 7,
            kernel: KernelId::Permutation,
            fctx0: 15,
            fctx1: 15
        }
    );
}

#[test]
fn test_parse_qkernelf_zero_values() {
    assert_eq!(
        parse_instruction("QKERNELF UNIT, Q0, Q0, F0, F0").unwrap(),
        Instruction::QKernelF { dst: 0, src: 0, kernel: KernelId::Init, fctx0: 0, fctx1: 0 }
    );
}

#[test]
fn test_parse_qkernelf_missing_operand() {
    assert!(parse_instruction("QKERNELF DROT, Q1, Q0, F3").is_err());
}

#[test]
fn test_parse_qkernelf_too_many_operands() {
    assert!(parse_instruction("QKERNELF DROT, Q1, Q0, F3, F4, F5").is_err());
}

#[test]
fn test_parse_qkernelf_invalid_register() {
    // "99" is not a valid register token (no R/F/Z/Q/H prefix)
    assert!(parse_instruction("QKERNELF DROT, Q1, Q0, 99, F4").is_err());
}

#[test]
fn test_parse_qkernelz() {
    assert_eq!(
        parse_instruction("QKERNELZ PHSH, Q1, Q0, Z2, Z3").unwrap(),
        Instruction::QKernelZ { dst: 1, src: 0, kernel: KernelId::PhaseShift, zctx0: 2, zctx1: 3 }
    );
}

#[test]
fn test_parse_qkernelz_max_regs() {
    assert_eq!(
        parse_instruction("QKERNELZ PERM, Q7, Q7, Z15, Z15").unwrap(),
        Instruction::QKernelZ {
            dst: 7,
            src: 7,
            kernel: KernelId::Permutation,
            zctx0: 15,
            zctx1: 15
        }
    );
}

#[test]
fn test_parse_qkernelz_zero_values() {
    assert_eq!(
        parse_instruction("QKERNELZ UNIT, Q0, Q0, Z0, Z0").unwrap(),
        Instruction::QKernelZ { dst: 0, src: 0, kernel: KernelId::Init, zctx0: 0, zctx1: 0 }
    );
}

#[test]
fn test_parse_qkernelz_missing_operand() {
    assert!(parse_instruction("QKERNELZ PHSH, Q1, Q0, Z2").is_err());
}

#[test]
fn test_parse_qkernelz_too_many_operands() {
    assert!(parse_instruction("QKERNELZ PHSH, Q1, Q0, Z2, Z3, Z4").is_err());
}

#[test]
fn test_parse_qkernelz_invalid_register() {
    // "abc" is not a valid register token
    assert!(parse_instruction("QKERNELZ PHSH, Q1, Q0, abc, Z3").is_err());
}

#[test]
fn test_parse_program_qkernelf_workflow() {
    let source = "\
QPREP Q0, ZERO
FLDI F0, 1
FLDI F1, 0
QKERNELF DROT, Q1, Q0, F0, F1
QOBSERVE H0, Q1
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 6);
    assert_eq!(
        program[3],
        Instruction::QKernelF { dst: 1, src: 0, kernel: KernelId::Rotate, fctx0: 0, fctx1: 1 }
    );
}

#[test]
fn test_parse_program_qkernelz_workflow() {
    let source = "\
QPREP Q0, ZERO
ZLDI Z0, 1, 2
ZLDI Z1, 0, 0
QKERNELZ PHSH, Q1, Q0, Z0, Z1
QOBSERVE H0, Q1
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 6);
    assert_eq!(
        program[3],
        Instruction::QKernelZ { dst: 1, src: 0, kernel: KernelId::PhaseShift, zctx0: 0, zctx1: 1 }
    );
}

// ===========================================================================
// QPREPR / QENCODE parse tests
// ===========================================================================

#[test]
fn test_parse_qprepr() {
    assert_eq!(
        parse_instruction("QPREPR Q0, R3").unwrap(),
        Instruction::QPrepR { dst: 0, dist_reg: 3 }
    );
}

#[test]
fn test_parse_qprepr_max_regs() {
    assert_eq!(
        parse_instruction("QPREPR Q7, R15").unwrap(),
        Instruction::QPrepR { dst: 7, dist_reg: 15 }
    );
}

#[test]
fn test_parse_qprepr_missing_operand() {
    assert!(parse_instruction("QPREPR Q0").is_err());
}

#[test]
fn test_parse_qprepr_too_many_operands() {
    assert!(parse_instruction("QPREPR Q0, R3, R4").is_err());
}

#[test]
fn test_parse_qprepr_invalid_register() {
    assert!(parse_instruction("QPREPR Q0, 5").is_err());
}

#[test]
fn test_parse_qencode_r_file() {
    assert_eq!(
        parse_instruction("QENCODE Q0, R0, 4, 0").unwrap(),
        Instruction::QEncode { dst: 0, src_base: 0, count: 4, file_sel: FileSel::RFile }
    );
}

#[test]
fn test_parse_qencode_f_file() {
    assert_eq!(
        parse_instruction("QENCODE Q1, F2, 2, 1").unwrap(),
        Instruction::QEncode { dst: 1, src_base: 2, count: 2, file_sel: FileSel::FFile }
    );
}

#[test]
fn test_parse_qencode_z_file() {
    assert_eq!(
        parse_instruction("QENCODE Q3, Z0, 8, 2").unwrap(),
        Instruction::QEncode { dst: 3, src_base: 0, count: 8, file_sel: FileSel::ZFile }
    );
}

#[test]
fn test_parse_qencode_invalid_file_sel() {
    assert!(parse_instruction("QENCODE Q0, R0, 4, 5").is_err());
}

#[test]
fn test_parse_qencode_missing_operand() {
    assert!(parse_instruction("QENCODE Q0, R0, 4").is_err());
}

#[test]
fn test_parse_qencode_too_many_operands() {
    assert!(parse_instruction("QENCODE Q0, R0, 4, 0, extra").is_err());
}

#[test]
fn test_parse_program_qprepr_workflow() {
    let source = "\
ILDI R0, 0
QPREPR Q0, R0
QOBSERVE H0, Q0
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 4);
    assert_eq!(program[1], Instruction::QPrepR { dst: 0, dist_reg: 0 });
}

#[test]
fn test_parse_program_qencode_workflow() {
    let source = "\
FLDI F0, 1
FLDI F1, 0
QENCODE Q0, F0, 2, 1
QOBSERVE H0, Q0
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 5);
    assert_eq!(
        program[2],
        Instruction::QEncode { dst: 0, src_base: 0, count: 2, file_sel: FileSel::FFile }
    );
}

// =============================================================================
// QHADM, QFLIP, QPHASE parse tests
// =============================================================================

#[test]
fn test_parse_qhadm() {
    let instr = parse_instruction("QHADM Q0, Q0, R0").unwrap();
    assert_eq!(instr, Instruction::QHadM { dst: 0, src: 0, mask_reg: 0 });
}

#[test]
fn test_parse_qhadm_typical() {
    let instr = parse_instruction("QHADM Q1, Q2, R5").unwrap();
    assert_eq!(instr, Instruction::QHadM { dst: 1, src: 2, mask_reg: 5 });
}

#[test]
fn test_parse_qhadm_wrong_operand_count() {
    assert!(parse_instruction("QHADM Q0, Q0").is_err());
    assert!(parse_instruction("QHADM Q0, Q0, R0, R1").is_err());
}

#[test]
fn test_parse_qflip() {
    let instr = parse_instruction("QFLIP Q0, Q0, R0").unwrap();
    assert_eq!(instr, Instruction::QFlip { dst: 0, src: 0, mask_reg: 0 });
}

#[test]
fn test_parse_qflip_typical() {
    let instr = parse_instruction("QFLIP Q3, Q1, R7").unwrap();
    assert_eq!(instr, Instruction::QFlip { dst: 3, src: 1, mask_reg: 7 });
}

#[test]
fn test_parse_qflip_wrong_operand_count() {
    assert!(parse_instruction("QFLIP Q0, Q0").is_err());
}

#[test]
fn test_parse_qphase() {
    let instr = parse_instruction("QPHASE Q0, Q0, R0").unwrap();
    assert_eq!(instr, Instruction::QPhase { dst: 0, src: 0, mask_reg: 0 });
}

#[test]
fn test_parse_qphase_typical() {
    let instr = parse_instruction("QPHASE Q2, Q0, R3").unwrap();
    assert_eq!(instr, Instruction::QPhase { dst: 2, src: 0, mask_reg: 3 });
}

#[test]
fn test_parse_qphase_wrong_operand_count() {
    assert!(parse_instruction("QPHASE Q0, Q0").is_err());
    assert!(parse_instruction("QPHASE Q0, Q0, R0, R1").is_err());
}

#[test]
fn test_parse_program_masked_workflow() {
    let source = "\
QPREP Q0, UNIF
ILDI R0, 3
QHADM Q0, Q0, R0
QOBSERVE H0, Q0
HALT
";
    let program = parse_program(source).unwrap().instructions;
    assert_eq!(program.len(), 5);
    assert_eq!(program[2], Instruction::QHadM { dst: 0, src: 0, mask_reg: 0 });
    assert_eq!(
        program[3],
        Instruction::QObserve { dst_h: 0, src_q: 0, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 }
    );
}

// ===========================================================================
// Example file parsing integration tests
// ===========================================================================

#[test]
fn test_parse_all_example_files() {
    let examples_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("examples");

    let mut count = 0;
    let mut dirs = vec![examples_dir.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "cqam") {
                let source = std::fs::read_to_string(&path).unwrap();
                let result = parse_program(&source);
                assert!(
                    result.is_ok(),
                    "Failed to parse {}: {:?}",
                    path.display(),
                    result.unwrap_err()
                );
                let instrs = result.unwrap().instructions;
                assert!(!instrs.is_empty(), "{} parsed to zero instructions", path.display());
                count += 1;
            }
        }
    }
    // Ensure we found and parsed a reasonable number of examples
    assert!(count >= 15, "Expected at least 15 example files, found {}", count);
}

// =============================================================================
// QCNOT, QROT, QMEAS parse tests
// =============================================================================

#[test]
fn test_parse_qcnot() {
    assert_eq!(
        parse_instruction("QCNOT Q0, Q1, R2, R3").unwrap(),
        Instruction::QCnot { dst: 0, src: 1, ctrl_qubit_reg: 2, tgt_qubit_reg: 3 }
    );
}

#[test]
fn test_parse_qcnot_max_regs() {
    assert_eq!(
        parse_instruction("QCNOT Q7, Q7, R15, R15").unwrap(),
        Instruction::QCnot { dst: 7, src: 7, ctrl_qubit_reg: 15, tgt_qubit_reg: 15 }
    );
}

#[test]
fn test_parse_qcnot_missing_operand() {
    assert!(parse_instruction("QCNOT Q0, Q1, R2").is_err());
}

#[test]
fn test_parse_qcnot_too_many_operands() {
    assert!(parse_instruction("QCNOT Q0, Q1, R2, R3, R4").is_err());
}

#[test]
fn test_parse_qrot_x_axis() {
    assert_eq!(
        parse_instruction("QROT Q0, Q1, R2, X, F3").unwrap(),
        Instruction::QRot { dst: 0, src: 1, qubit_reg: 2, axis: RotAxis::X, angle_freg: 3 }
    );
}

#[test]
fn test_parse_qrot_y_axis() {
    assert_eq!(
        parse_instruction("QROT Q0, Q1, R2, Y, F3").unwrap(),
        Instruction::QRot { dst: 0, src: 1, qubit_reg: 2, axis: RotAxis::Y, angle_freg: 3 }
    );
}

#[test]
fn test_parse_qrot_z_axis() {
    assert_eq!(
        parse_instruction("QROT Q0, Q1, R2, Z, F3").unwrap(),
        Instruction::QRot { dst: 0, src: 1, qubit_reg: 2, axis: RotAxis::Z, angle_freg: 3 }
    );
}

#[test]
fn test_parse_qrot_numeric_axis() {
    assert_eq!(
        parse_instruction("QROT Q0, Q1, R2, 0, F3").unwrap(),
        Instruction::QRot { dst: 0, src: 1, qubit_reg: 2, axis: RotAxis::X, angle_freg: 3 }
    );
}

#[test]
fn test_parse_qrot_missing_operand() {
    assert!(parse_instruction("QROT Q0, Q1, R2, X").is_err());
}

#[test]
fn test_parse_qrot_invalid_axis() {
    assert!(parse_instruction("QROT Q0, Q1, R2, W, F3").is_err());
}

#[test]
fn test_parse_qmeas() {
    assert_eq!(
        parse_instruction("QMEAS R0, Q1, R2").unwrap(),
        Instruction::QMeas { dst_r: 0, src_q: 1, qubit_reg: 2 }
    );
}

#[test]
fn test_parse_qmeas_max_regs() {
    assert_eq!(
        parse_instruction("QMEAS R15, Q7, R15").unwrap(),
        Instruction::QMeas { dst_r: 15, src_q: 7, qubit_reg: 15 }
    );
}

#[test]
fn test_parse_qinfo() {
    let instr = parse_instruction("qinfo r1, q2, block, r3").unwrap();
    assert_eq!(instr, Instruction::QInfo { dst_r: 1, src_q: 2, sel: InfoSel::Block, arg_reg: 3 });
    assert_eq!(instr.to_string(), "qinfo r1, q2, block, r3");
    for (text, sel) in
        [("KNOWN", InfoSel::Known), ("values", InfoSel::Values), ("1", InfoSel::Known)]
    {
        let instr = parse_instruction(&format!("qinfo r0, q0, {text}, r0")).unwrap();
        assert_eq!(instr, Instruction::QInfo { dst_r: 0, src_q: 0, sel, arg_reg: 0 });
    }
    assert!(parse_instruction("qinfo r0, q0, frame, r0").is_err());
    for (text, sel) in
        [("xframe", InfoSel::XFrame), ("ZFRAME", InfoSel::ZFrame), ("4", InfoSel::ZFrame)]
    {
        let instr = parse_instruction(&format!("qinfo r0, q0, {text}, r0")).unwrap();
        assert_eq!(instr, Instruction::QInfo { dst_r: 0, src_q: 0, sel, arg_reg: 0 });
    }
    for (text, sel) in [("erased", InfoSel::Erased), ("5", InfoSel::Erased)] {
        let instr = parse_instruction(&format!("qinfo r0, q0, {text}, r0")).unwrap();
        assert_eq!(instr, Instruction::QInfo { dst_r: 0, src_q: 0, sel, arg_reg: 0 });
    }
    assert!(parse_instruction("qinfo r0, q0, 6, r0").is_err());
    let instr = parse_instruction("qframe q3, r1, r2").unwrap();
    assert_eq!(instr, Instruction::QFrame { src_q: 3, x_reg: 1, z_reg: 2 });
    assert_eq!(instr.to_string(), "qframe q3, r1, r2");
    assert!(parse_instruction("qframe q3, r1").is_err());
    assert!(parse_instruction("qframe r3, r1, r2").is_err());
    assert!(parse_instruction("qinfo r0, q0, known").is_err());
    let instr = parse_instruction("qinfof f2, q1").unwrap();
    assert_eq!(instr, Instruction::QInfoF { dst_f: 2, src_q: 1 });
    assert_eq!(instr.to_string(), "qinfof f2, q1");
    assert!(parse_instruction("qinfof r2, q1").is_err());
}

#[test]
fn test_parse_qmeasp() {
    let instr = parse_instruction("qmeasp r4, q2, r5").unwrap();
    assert_eq!(instr, Instruction::QMeasP { dst_r: 4, src_q: 2, mask_reg: 5 });
    assert_eq!(instr.to_string(), "qmeasp r4, q2, r5");
    assert!(parse_instruction("qmeasp r4, q2").is_err());
    assert!(parse_instruction("qmeasp r4, r2, r5").is_err());
}

#[test]
fn test_parse_qmeas_missing_operand() {
    assert!(parse_instruction("QMEAS R0, Q1").is_err());
}

#[test]
fn test_parse_qmeas_too_many_operands() {
    assert!(parse_instruction("QMEAS R0, Q1, R2, R3").is_err());
}

// ===========================================================================
// QTENSOR, QCUSTOM, QCZ, QSWAP parse tests
// ===========================================================================

#[test]
fn test_parse_qtensor() {
    assert_eq!(
        parse_instruction("QTENSOR Q0, Q1, Q2").unwrap(),
        Instruction::QTensor { dst: 0, src0: 1, src1: 2 }
    );
}

/// A register tensored with itself would copy its state: refused, with a
/// message that says so (the VM said "Uninitialized register").
#[test]
fn test_parse_qtensor_of_one_register_is_refused() {
    let err = parse_instruction("qtensor q2, q0, q0").unwrap_err();
    assert!(err.to_string().contains("no-cloning"), "{err}");
    // The destination may be a source.
    assert!(parse_instruction("qtensor q0, q0, q1").is_ok());
}

#[test]
fn test_parse_qtensor_error() {
    assert!(parse_instruction("QTENSOR Q0, Q1").is_err());
    assert!(parse_instruction("QTENSOR Q0, Q1, Q2, Q3").is_err());
}

#[test]
fn test_parse_qcustom() {
    assert_eq!(
        parse_instruction("QCUSTOM Q0, Q1, R2, R3").unwrap(),
        Instruction::QCustom { dst: 0, src: 1, base_addr_reg: 2, dim_reg: 3 }
    );
}

#[test]
fn test_parse_qcustom_error() {
    assert!(parse_instruction("QCUSTOM Q0, Q1, R2").is_err());
}

#[test]
fn test_parse_qcz() {
    assert_eq!(
        parse_instruction("QCZ Q0, Q1, R2, R3").unwrap(),
        Instruction::QCz { dst: 0, src: 1, ctrl_qubit_reg: 2, tgt_qubit_reg: 3 }
    );
}

#[test]
fn test_parse_qcz_error() {
    assert!(parse_instruction("QCZ Q0, Q1").is_err());
}

#[test]
fn test_parse_qswap() {
    assert_eq!(
        parse_instruction("QSWAP Q0, Q1, R2, R3").unwrap(),
        Instruction::QSwap { dst: 0, src: 1, qubit_a_reg: 2, qubit_b_reg: 3 }
    );
}

#[test]
fn test_parse_qswap_error() {
    assert!(parse_instruction("QSWAP Q0").is_err());
}

// ===========================================================================
// Mixed-state, partial-trace, reset, and float math parse tests
// ===========================================================================

#[test]
fn test_parse_qmixed() {
    assert_eq!(
        parse_instruction("QMIXED Q0, R1, R2").unwrap(),
        Instruction::QMixed { dst: 0, base_addr_reg: 1, count_reg: 2 }
    );
}

#[test]
fn test_parse_qmixed_error() {
    assert!(parse_instruction("QMIXED Q0").is_err());
    assert!(parse_instruction("QMIXED Q0, R1").is_err());
}

#[test]
fn test_parse_qprepn() {
    assert_eq!(
        parse_instruction("QPREPN Q0, 1, R2").unwrap(),
        Instruction::QPrepN { dst: 0, dist: DistId::Uniform, qubit_count_reg: 2 }
    );
}

#[test]
fn test_parse_qprepn_error() {
    assert!(parse_instruction("QPREPN Q0, 1").is_err());
}

#[test]
fn test_parse_fsin() {
    assert_eq!(parse_instruction("FSIN F0, F1").unwrap(), Instruction::FSin { dst: 0, src: 1 });
}

#[test]
fn test_parse_fcos() {
    assert_eq!(parse_instruction("FCOS F3, F4").unwrap(), Instruction::FCos { dst: 3, src: 4 });
}

#[test]
fn test_parse_fatan2() {
    assert_eq!(
        parse_instruction("FATAN2 F0, F1, F2").unwrap(),
        Instruction::FAtan2 { dst: 0, lhs: 1, rhs: 2 }
    );
}

#[test]
fn test_parse_fsqrt() {
    assert_eq!(parse_instruction("FSQRT F5, F6").unwrap(), Instruction::FSqrt { dst: 5, src: 6 });
}

#[test]
fn test_parse_qptrace() {
    assert_eq!(
        parse_instruction("QPTRACE Q0, Q1, R2").unwrap(),
        Instruction::QPtrace { dst: 0, src: 1, num_qubits_a_reg: 2 }
    );
}

#[test]
fn test_parse_qreset() {
    assert_eq!(
        parse_instruction("QRESET Q0, Q1, R2").unwrap(),
        Instruction::QReset { dst: 0, src: 1, qubit_reg: 2 }
    );
}

#[test]
fn test_parse_fsin_error() {
    assert!(parse_instruction("FSIN F0").is_err());
}

#[test]
fn test_parse_fatan2_error() {
    assert!(parse_instruction("FATAN2 F0, F1").is_err());
}

// ===========================================================================
// Pragma directive tests (#! qubits N)
// ===========================================================================

#[test]
fn test_parse_qubits_pragma() {
    let parsed = parse_program("#! qubits 4\nILDI R0, 1\nHALT\n").unwrap();
    assert_eq!(parsed.metadata.qubits, Some(4));
    assert_eq!(parsed.instructions.len(), 2);
    assert_eq!(parsed.instructions[0], Instruction::ILdi { dst: 0, imm: 1 });
    assert_eq!(parsed.instructions[1], Instruction::Halt);
}

#[test]
fn test_parse_qubits_pragma_16() {
    let parsed = parse_program("#! qubits 16\nHALT\n").unwrap();
    assert_eq!(parsed.metadata.qubits, Some(16));
    assert_eq!(parsed.instructions.len(), 1);
}

#[test]
fn test_parse_no_pragma() {
    let parsed = parse_program("HALT\n").unwrap();
    assert_eq!(parsed.metadata.qubits, None);
}

#[test]
fn test_parse_invalid_pragma_value() {
    let result = parse_program("#! qubits abc\nHALT\n");
    assert!(result.is_err(), "Invalid pragma value should produce an error");
}

#[test]
fn test_parse_qubits_out_of_range_zero() {
    let result = parse_program("#! qubits 0\nHALT\n");
    assert!(result.is_err(), "qubits = 0 should be out of range");
}

#[test]
fn test_parse_qubits_out_of_range_32() {
    let result = parse_program("#! qubits 32\nHALT\n");
    assert!(result.is_err(), "qubits = 32 should be out of range");
}

#[test]
fn test_pragma_not_stripped_as_comment() {
    let parsed = parse_program("#! qubits 8\n# this is a comment\nHALT\n").unwrap();
    assert_eq!(parsed.metadata.qubits, Some(8));
    assert_eq!(parsed.instructions.len(), 1);
    assert_eq!(parsed.instructions[0], Instruction::Halt);
}

#[test]
fn test_unknown_pragma_ignored() {
    let parsed = parse_program("#! noise_model depolarizing\nHALT\n").unwrap();
    assert_eq!(parsed.metadata.qubits, None);
    assert_eq!(parsed.instructions.len(), 1);
}

// ===========================================================================
// .c64 directive — complex number literals in .data section
// ===========================================================================

/// Helper: interpret a CMEM cell (i64) as an f64 by reversing the to_bits() cast.
fn cell_as_f64(cell: i64) -> f64 {
    f64::from_bits(cell as u64)
}

#[test]
fn test_c64_basic_single_value() {
    // A single complex value should occupy 2 cells, and @label.len should be 1.
    let src = "\
.data
val:
    .c64 3.0J4.0

.code
    ILDI R0, @val
    ILDI R1, @val.len
    HALT
";
    let parsed = parse_program(src).unwrap();
    // Check that the label was registered with len = 1 (one complex entry)
    let (base, len) = parsed.data_section.labels["val"];
    assert_eq!(len, 1, "@val.len should be 1 (one complex entry)");
    // The entry occupies 2 cells: re at base, im at base+1
    let re = cell_as_f64(parsed.data_section.cells[base as usize]);
    let im = cell_as_f64(parsed.data_section.cells[base as usize + 1]);
    assert_eq!(re, 3.0);
    assert_eq!(im, 4.0);
}

#[test]
fn test_c64_multiple_values() {
    // Four complex entries = 8 cells, but @label.len = 4.
    let src = "\
.data
diag:
    .c64 1.0J0.0, -1.0J0.0, 1.0J0.0, 1.0J0.0

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (base, len) = parsed.data_section.labels["diag"];
    assert_eq!(len, 4, "@diag.len should be 4 complex entries");
    // Total cells consumed should be 8
    assert!(parsed.data_section.cells.len() >= base as usize + 8);
    // Verify each complex entry
    let b = base as usize;
    assert_eq!(cell_as_f64(parsed.data_section.cells[b]), 1.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 1]), 0.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 2]), -1.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 3]), 0.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 4]), 1.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 5]), 0.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 6]), 1.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 7]), 0.0);
}

#[test]
fn test_c64_scientific_notation() {
    let src = "\
.data
sci:
    .c64 1.5e-3J-2.0e1, 0.0e0J0.0e0

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (base, len) = parsed.data_section.labels["sci"];
    assert_eq!(len, 2);
    let b = base as usize;
    assert_eq!(cell_as_f64(parsed.data_section.cells[b]), 1.5e-3);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 1]), -2.0e1);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 2]), 0.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[b + 3]), 0.0);
}

#[test]
fn test_c64_edge_pure_imaginary() {
    let src = "\
.data
pimag:
    .c64 0J1.0

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (base, len) = parsed.data_section.labels["pimag"];
    assert_eq!(len, 1);
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize]), 0.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize + 1]), 1.0);
}

#[test]
fn test_c64_edge_pure_real() {
    let src = "\
.data
preal:
    .c64 2.5J0

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (base, _) = parsed.data_section.labels["preal"];
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize]), 2.5);
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize + 1]), 0.0);
}

#[test]
fn test_c64_edge_negative_both_parts() {
    let src = "\
.data
neg:
    .c64 -1.5J-2.5

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (base, _) = parsed.data_section.labels["neg"];
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize]), -1.5);
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize + 1]), -2.5);
}

#[test]
fn test_c64_lowercase_j_separator() {
    let src = "\
.data
low:
    .c64 1.0j0.0

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (base, _) = parsed.data_section.labels["low"];
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize]), 1.0);
    assert_eq!(cell_as_f64(parsed.data_section.cells[base as usize + 1]), 0.0);
}

#[test]
fn test_c64_len_vs_f64_len() {
    // .c64 with 4 entries: @label.len = 4, but 8 cells consumed.
    // .f64 with 4 entries: @label.len = 4, and 4 cells consumed.
    let src = "\
.data
cpx:
    .c64 1.0J0.0, 0.0J1.0, -1.0J0.0, 0.0J-1.0
flt:
    .f64 1.0, 2.0, 3.0, 4.0

.code
    HALT
";
    let parsed = parse_program(src).unwrap();
    let (cpx_base, cpx_len) = parsed.data_section.labels["cpx"];
    let (flt_base, flt_len) = parsed.data_section.labels["flt"];
    // Both report 4 logical entries
    assert_eq!(cpx_len, 4, ".c64 with 4 entries: @cpx.len = 4");
    assert_eq!(flt_len, 4, ".f64 with 4 entries: @flt.len = 4");
    // But .c64 uses 8 cells while .f64 uses 4.
    // flt_base should start right after the 8 cells of cpx.
    assert_eq!(
        flt_base,
        cpx_base + 8,
        ".c64 with 4 entries occupies 8 cells, so .f64 starts 8 cells after .c64 base"
    );
}

#[test]
fn test_c64_label_ref_substitution() {
    // Verify @label and @label.len are substituted correctly in instructions.
    let src = "\
.data
    .org 200
diag:
    .c64 1.0J0.0, -1.0J0.0

.code
    ILDI R0, @diag
    ILDI R1, @diag.len
    HALT
";
    let parsed = parse_program(src).unwrap();
    // @diag should resolve to 200
    assert_eq!(parsed.instructions[0], Instruction::ILdi { dst: 0, imm: 200 });
    // @diag.len should resolve to 2 (two complex entries)
    assert_eq!(parsed.instructions[1], Instruction::ILdi { dst: 1, imm: 2 });
}

#[test]
fn test_c64_error_missing_separator() {
    let src = "\
.data
bad:
    .c64 1.0_0.0

.code
    HALT
";
    assert!(parse_program(src).is_err(), "Missing J separator should produce a parse error");
}

#[test]
fn test_c64_error_missing_real_part() {
    let src = "\
.data
bad:
    .c64 J1.0

.code
    HALT
";
    assert!(parse_program(src).is_err(), "Missing real part should produce a parse error");
}

#[test]
fn test_c64_error_missing_imaginary_part() {
    let src = "\
.data
bad:
    .c64 1.0J

.code
    HALT
";
    assert!(parse_program(src).is_err(), "Missing imaginary part should produce a parse error");
}

#[test]
fn test_c64_error_invalid_real_part() {
    let src = "\
.data
bad:
    .c64 abcJ1.0

.code
    HALT
";
    assert!(parse_program(src).is_err(), "Non-numeric real part should produce a parse error");
}

#[test]
fn test_c64_error_invalid_imaginary_part() {
    let src = "\
.data
bad:
    .c64 1.0Jabc

.code
    HALT
";
    assert!(parse_program(src).is_err(), "Non-numeric imaginary part should produce a parse error");
}

#[test]
fn test_c64_line_continuation() {
    // Trailing comma allows continuation on next line
    let src = "\
.data
vals:
    .c64 1.0J2.0,
         3.0J4.0,
         5.0J6.0

.code
    ILDI R0, @vals.len
    HALT
";
    let parsed = parse_program(src).expect("continuation should parse");
    // 3 complex entries -> @vals.len = 3
    assert_eq!(
        parsed.instructions[0],
        Instruction::ILdi { dst: 0, imm: 3 },
        "continuation: @vals.len should be 3 (complex entries)"
    );
    // 6 CMEM cells total (3 entries × 2 cells each)
    let (_, len) = parsed.data_section.labels["vals"];
    assert_eq!(len, 3, "continuation: logical count should be 3");
}

#[test]
fn test_c64_no_continuation_without_trailing_comma() {
    // Without trailing comma, next line is NOT a continuation (will error as unknown directive)
    let src = "\
.data
vals:
    .c64 1.0J2.0
         3.0J4.0

.code
    HALT
";
    assert!(
        parse_program(src).is_err(),
        "without trailing comma, indented line should not be consumed as continuation"
    );
}

#[test]
fn test_c64_continuation_skips_blank_lines() {
    let src = "\
.data
vals:
    .c64 1.0J0.0,

         -1.0J0.0

.code
    ILDI R0, @vals.len
    HALT
";
    let parsed = parse_program(src).expect("continuation should skip blank lines");
    assert_eq!(parsed.instructions[0], Instruction::ILdi { dst: 0, imm: 2 });
}

#[test]
fn test_c64_continuation_stops_at_label() {
    // Continuation must stop when a label is encountered
    let src = "\
.data
a:
    .c64 1.0J0.0,
b:
    .c64 2.0J0.0

.code
    ILDI R0, @a.len
    ILDI R1, @b.len
    HALT
";
    let parsed = parse_program(src).expect("continuation stops at label");
    // a has 1 entry (trailing comma but next line is a label)
    assert_eq!(parsed.instructions[0], Instruction::ILdi { dst: 0, imm: 1 });
    assert_eq!(parsed.instructions[1], Instruction::ILdi { dst: 1, imm: 1 });
}

/// `.i64` and `.f64` lists continue after a trailing comma as `.c64` lists
/// do: past blank and comment-only lines, up to a directive or a label.
#[test]
fn test_i64_and_f64_line_continuation() {
    let src = "\
.data
ints:
    .i64 1, 2,   # two so far
         # a comment line

         3,
         4
floats:
    .f64 0.5,
         -2.0
tail:
    .i64 9,
    .i64 10
end:
    .f64 1.5,
last:
    .i64 7

.code
    ildi r0, @ints.len
    ildi r1, @floats.len
    ildi r2, @tail.len
    ildi r3, @end.len
    halt
";
    let parsed = parse_program(src).expect("continued lists parse");
    let lens: Vec<_> = parsed.instructions[..4]
        .iter()
        .map(|i| match i {
            Instruction::ILdi { imm, .. } => *imm,
            other => panic!("{other:?}"),
        })
        .collect();
    // tail's list stops before the next `.i64`, a directive of its own.
    assert_eq!(lens, vec![4, 2, 1, 1]);
    let f = |x: f64| x.to_bits() as i64;
    assert_eq!(parsed.data_section.cells, vec![1, 2, 3, 4, f(0.5), f(-2.0), 9, 10, f(1.5), 7]);
}

/// Operand errors name the instruction, and the count errors say how many
/// operands it takes and how many it got.
#[test]
fn test_operand_errors_name_the_instruction() {
    let error = |line: &str| match parse_instruction_at(line, 7) {
        Err(CqamError::ParseError { line: 7, message }) => message,
        other => panic!("`{line}` should be rejected at line 7, got {other:?}"),
    };
    assert_eq!(error("iadd r0, r1"), "IADD requires 3 operands, got 2");
    assert_eq!(error("iccfg"), "ICCFG requires 1 operand, got 0");
    assert_eq!(error("itid r0, r1"), "ITID requires 1 operand, got 2");
    assert_eq!(error("qkernel unit, q0, q1, r0"), "QKERNEL requires 5 operands, got 4");
    assert_eq!(error("jmpfn zf"), "JMPFN requires 2 operands, got 1");
    assert_eq!(error("qload q0, x"), "QLOAD: invalid address 'x'");
    assert_eq!(error("zldi z0, 1, y"), "ZLDI: invalid imaginary immediate 'y'");
    assert_eq!(error("ishl r0, r1, -1"), "ISHL: invalid value '-1'");
    assert_eq!(error("ildi r0, 70000"), "ILDI: invalid immediate '70000'");
    assert!(
        error("qcnot q0, q1, r0, f1").starts_with("QCNOT: invalid register 'f1' (expected "),
        "{}",
        error("qcnot q0, q1, r0, f1")
    );
}

// ===========================================================================
// IINC / IDEC parser tests
// ===========================================================================

#[test]
fn test_parse_iinc_one_operand() {
    // Single-operand form: IINC R0 -> IInc { dst: 0, src: 0 }
    assert_eq!(parse_instruction("IINC R0").unwrap(), Instruction::IInc { dst: 0, src: 0 });
}

#[test]
fn test_parse_iinc_two_operands() {
    // Two-operand form: IINC R1, R0 -> IInc { dst: 1, src: 0 }
    assert_eq!(parse_instruction("IINC R1, R0").unwrap(), Instruction::IInc { dst: 1, src: 0 });
}

#[test]
fn test_parse_idec_one_operand() {
    assert_eq!(parse_instruction("IDEC R3").unwrap(), Instruction::IDec { dst: 3, src: 3 });
}

#[test]
fn test_parse_idec_two_operands() {
    assert_eq!(parse_instruction("IDEC R4, R3").unwrap(), Instruction::IDec { dst: 4, src: 3 });
}

#[test]
fn test_parse_iinc_no_operands_err() {
    assert!(parse_instruction("IINC").is_err());
}

#[test]
fn test_parse_iinc_three_operands_err() {
    assert!(parse_instruction("IINC R0, R1, R2").is_err());
}

#[test]
fn test_parse_idec_no_operands_err() {
    assert!(parse_instruction("IDEC").is_err());
}

#[test]
fn test_parse_iinc_high_reg() {
    // R15 is legal
    assert_eq!(parse_instruction("IINC R15").unwrap(), Instruction::IInc { dst: 15, src: 15 });
}

// ===========================================================================
// IMOV / FMOV / ZMOV
// ===========================================================================

#[test]
fn test_parse_imov() {
    assert_eq!(parse_instruction("IMOV R3, R5").unwrap(), Instruction::IMov { dst: 3, src: 5 });
}

#[test]
fn test_parse_imov_same_reg() {
    assert_eq!(parse_instruction("IMOV R0, R0").unwrap(), Instruction::IMov { dst: 0, src: 0 });
}

#[test]
fn test_parse_fmov() {
    assert_eq!(parse_instruction("FMOV F2, F14").unwrap(), Instruction::FMov { dst: 2, src: 14 });
}

#[test]
fn test_parse_zmov() {
    assert_eq!(parse_instruction("ZMOV Z0, Z7").unwrap(), Instruction::ZMov { dst: 0, src: 7 });
}

#[test]
fn test_parse_imov_wrong_operand_count() {
    assert!(parse_instruction("IMOV R3").is_err());
    assert!(parse_instruction("IMOV R3, R5, R7").is_err());
}

#[test]
fn test_parse_fmov_wrong_operand_count() {
    assert!(parse_instruction("FMOV F3").is_err());
}

#[test]
fn test_parse_zmov_wrong_operand_count() {
    assert!(parse_instruction("ZMOV Z0").is_err());
}

// ===========================================================================
// QXCH parser tests
// ===========================================================================

#[test]
fn test_parse_qxch_normal() {
    let instr = parse_instruction("QXCH Q0, Q1").unwrap();
    assert_eq!(instr, Instruction::QXch { qa: 0, qb: 1 });
}

#[test]
fn test_parse_qxch_reversed_operands() {
    // QXCH is symmetric in effect; both orderings parse fine
    let instr = parse_instruction("QXCH Q3, Q5").unwrap();
    assert_eq!(instr, Instruction::QXch { qa: 3, qb: 5 });
}

#[test]
fn test_parse_qxch_max_regs() {
    let instr = parse_instruction("QXCH Q7, Q6").unwrap();
    assert_eq!(instr, Instruction::QXch { qa: 7, qb: 6 });
}

#[test]
fn test_parse_qxch_self_swap_becomes_nop() {
    // A self-swap is a nop; parse_program warns about it.
    let instr = parse_instruction("QXCH Q2, Q2").unwrap();
    assert_eq!(instr, Instruction::Nop);
}

#[test]
fn test_parse_qxch_wrong_operand_count() {
    assert!(parse_instruction("QXCH Q0").is_err());
    assert!(parse_instruction("QXCH Q0, Q1, Q2").is_err());
}

#[test]
fn test_parse_qxch_invalid_register() {
    // Q8 is out of range (Q-file is Q0-Q7)
    assert!(parse_instruction("QXCH Q0, Q8").is_err());
    // Q9 is also out of range
    assert!(parse_instruction("QXCH Q9, Q1").is_err());
}

// =============================================================================
// .shared section layout
// =============================================================================

#[test]
fn test_shared_section_without_org_starts_at_zero() {
    let parsed = parse_program(".shared\n    .i64 0, 0, 7\n.code\nHALT\n").unwrap();
    assert_eq!(parsed.shared_section.base, 0);
    // Explicit leading zeros are data, not padding.
    assert_eq!(parsed.shared_section.cells, vec![0, 0, 7]);
}

#[test]
fn test_shared_section_leading_org_sets_base() {
    let source = "\
.data
    .i64 11, 22
.shared
    .org 4000
flag:
    .i64 7
total:
    .i64 0
.code
    ILDM R1, @total
    HALT
";
    let parsed = parse_program(source).unwrap();
    let shared = &parsed.shared_section;
    assert_eq!(shared.base, 4000);
    // Cells start at the base: no zero padding from address 0 that would
    // overwrite .data when preloaded.
    assert_eq!(shared.cells, vec![7, 0]);
    // Labels stay absolute CMEM addresses.
    assert_eq!(shared.labels["flag"], (4000, 1));
    assert_eq!(shared.labels["total"], (4001, 1));
    assert_eq!(parsed.instructions[0], Instruction::ILdm { dst: 1, addr: 4001 });
    // .data is unaffected.
    assert_eq!(parsed.data_section.cells, vec![11, 22]);
}

#[test]
fn test_shared_section_label_before_leading_org() {
    let parsed = parse_program(".shared\nflag:\n    .org 300\n    .i64 5\n.code\nHALT\n").unwrap();
    assert_eq!(parsed.shared_section.base, 300);
    assert_eq!(parsed.shared_section.cells, vec![5]);
    assert_eq!(parsed.shared_section.labels["flag"], (300, 1));
}

#[test]
fn test_shared_section_interior_org_reserves_cells() {
    let source = ".shared\n    .org 100\n    .i64 1\n    .org 104\n    .i64 2\n.code\nHALT\n";
    let parsed = parse_program(source).unwrap();
    assert_eq!(parsed.shared_section.base, 100);
    assert_eq!(parsed.shared_section.cells, vec![1, 0, 0, 0, 2]);
}

#[test]
fn shared_cells_may_not_overlap_data() {
    // Without an .org both sections start at 0: the shared cell would
    // overwrite the string's first character.
    let source = ".data\nmsg:\n    .ascii \"total\"\n.shared\ncount:\n    .i64 0\n.code\nHALT\n";
    let err = parse_program(source).unwrap_err().to_string();
    assert!(
        err.contains("line 6")
            && err.contains(".shared cells 0..1 overlap the .data cells 0..6 of line 3"),
        "{err}"
    );
    // A reserved cell of the region counts; a gap in .data does not.
    let reserved = ".data\n    .i64 1\n    .org 10\n    .i64 2\n.shared\n    .org 4\n    .i64 7\n    .org 11\n    .i64 8\n.code\nHALT\n";
    assert!(
        parse_program(reserved)
            .unwrap_err()
            .to_string()
            .contains("overlap the .data cells 10..11 of line 4")
    );
    let gap = ".data\n    .i64 1\n    .org 10\n    .i64 2\n.shared\n    .org 4\n    .i64 7\n.code\nHALT\n";
    assert_eq!(parse_program(gap).unwrap().shared_section.base, 4);
}

#[test]
fn test_shared_section_org_only_is_empty() {
    let parsed = parse_program(".shared\n    .org 50\n.code\nHALT\n").unwrap();
    assert_eq!(parsed.shared_section.base, 50);
    assert!(parsed.shared_section.cells.is_empty());
}

// =============================================================================
// .data / .shared must fit in CMEM (2^20 cells)
// =============================================================================

/// The (line, message) of the parse error `source` must give.
fn data_error(source: &str) -> (usize, String) {
    match parse_program(source) {
        Err(CqamError::ParseError { line, message }) => (line, message),
        other => {
            panic!("expected a parse error, got {:?}", other.map(|p| p.data_section.cells.len()))
        }
    }
}

/// `template` with `{end}` replaced by CMEM's size plus `offset`.
fn at_end(template: &str, offset: i64) -> String {
    template.replace("{end}", &(CMEM_SIZE as i64 + offset).to_string())
}

#[test]
fn test_data_org_past_cmem_is_rejected_before_allocating() {
    // Zero-filling to 400000000 cells would take 3.2 GB.
    let (line, message) = data_error(".data\n    .org 400000000\n.code\nhalt\n");
    assert_eq!(line, 2);
    assert!(message.contains("past the end of CMEM"), "{}", message);
    let (line, _) = data_error(&at_end(".data\n    .org {end}\n.code\nhalt\n", 1));
    assert_eq!(line, 2);
}

#[test]
fn test_data_may_fill_cmem_exactly() {
    let source = at_end(".data\n    .org {end}\nlast:\n    .i64 7\n.code\nhalt\n", -1);
    let parsed = parse_program(&source).unwrap();
    assert_eq!(parsed.data_section.cells.len(), CMEM_SIZE);
    assert_eq!(parsed.data_section.labels["last"], (CMEM_SIZE as u32 - 1, 1));
    let parsed = parse_program(&at_end(".data\n    .org {end}\n.code\nhalt\n", 0)).unwrap();
    assert_eq!(parsed.data_section.cells.len(), CMEM_SIZE);
}

#[test]
fn test_data_past_64k_keeps_its_addresses() {
    // Before CMEM had 2^20 cells, these cells went past its end.
    let source = ".data\n    .org 65535\n    .i64 1, 2, 3\nnext:\n    .i64 4\n.code\nhalt\n";
    let parsed = parse_program(source).unwrap();
    assert_eq!(parsed.data_section.labels["next"], (65538, 1));
    assert_eq!(parsed.data_section.cells[65538], 4);
}

#[test]
fn test_data_past_cmem_end_is_rejected() {
    let source =
        at_end(".data\n    .org {end}\n    .i64 1, 2, 3\nnext:\n    .i64 4\n.code\nhalt\n", -1);
    let (line, message) = data_error(&source);
    assert_eq!(line, 3);
    assert!(message.contains("past the end of CMEM"), "{}", message);

    let (line, _) =
        data_error(&at_end(".data\n    .org {end}\ntext: .ascii \"abc\"\n.code\nhalt\n", -2));
    assert_eq!(line, 3);
    let (line, _) =
        data_error(&at_end(".data\n    .org {end}\n    .c64 1.0J0.0\n.code\nhalt\n", -1));
    assert_eq!(line, 3);
}

#[test]
fn test_data_label_at_cmem_end_is_rejected() {
    // An empty directive one past the last cell: a label naming no cell.
    let (line, message) = data_error(&at_end(".data\n    .org {end}\nend: .i64\n.code\nhalt\n", 0));
    assert_eq!(line, 3);
    assert!(message.contains("'end'"), "{}", message);
}

#[test]
fn test_shared_past_cmem_end_is_rejected() {
    let source = at_end(".shared\n    .org {end}\n    .i64 1, 2, 3, 4, 5, 6, 7\n.code\nhalt\n", -6);
    let (line, message) = data_error(&source);
    assert_eq!(line, 3);
    assert!(message.contains("past the end of CMEM"), "{}", message);
    let (line, _) = data_error(&at_end(".shared\n    .org {end}\n.code\nhalt\n", 4464));
    assert_eq!(line, 2);
}

#[test]
fn test_memory_operands_take_20_bit_addresses() {
    let last = CMEM_SIZE as u32 - 1;
    assert_eq!(
        parse_instruction(&format!("istr r1, {last}")).unwrap(),
        Instruction::IStr { src: 1, addr: last }
    );
    assert_eq!(
        parse_instruction("zldm z2, 0xFFFFE").unwrap(),
        Instruction::ZLdm { dst: 2, addr: 0xFFFFE }
    );
    for text in [
        format!("ildm r0, {}", CMEM_SIZE),
        "fstr f0, 0x100000".to_string(),
        "ildm r0, -1".to_string(),
    ] {
        assert!(parse_instruction(&text).is_err(), "{text}");
    }
}

/// A jump, call or handler target is one label name or `@` and a word
/// address; `jmp foo bar` used to jump to a label called "foo bar".
#[test]
fn test_jump_targets_are_one_label() {
    for line in [
        "jmp foo bar",
        "jmp foo, bar",
        "jmp 12",
        "jmp loop:",
        "jmp @",
        "jmp @1x",
        "call a b",
        "jgt a b",
        "jle a b",
        "jz x y",
        "jnrm x y",
        "jif r0, foo bar",
        "jmpf zf, foo bar",
        "jmpfn zf, x y",
        "setiv arithmetic, foo bar",
        "label: foo bar",
        "label: 3d",
    ] {
        match parse_instruction(line) {
            Err(CqamError::ParseError { message, .. }) => {
                assert!(message.contains("is not a"), "`{line}`: {message}")
            }
            other => panic!("`{line}` should be rejected, got {other:?}"),
        }
    }

    let target = |line: &str| match parse_instruction(line).unwrap() {
        Instruction::Jmp { target }
        | Instruction::Call { target }
        | Instruction::Jif { target, .. }
        | Instruction::JmpF { target, .. }
        | Instruction::JmpFN { target, .. }
        | Instruction::SetIV { target, .. } => target,
        Instruction::Label(name) => name,
        other => panic!("`{line}`: {other:?}"),
    };
    assert_eq!(target("jmp loop"), "loop");
    assert_eq!(target("call _L3"), "_L3");
    assert_eq!(target("jmp @12"), "@12");
    assert_eq!(target("jif r0, Done_2"), "Done_2");
    assert_eq!(target("jmpfn zf, @0"), "@0");
    assert_eq!(target("jz  end  # spaces and a comment"), "end");
    assert_eq!(target("setiv arithmetic, handler"), "handler");
    assert_eq!(target("label: Loop_2"), "Loop_2");
}
