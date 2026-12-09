//! Each register operand must name a register of the file the instruction
//! reads or writes: `iadd f0, q1, h2` and `qprep r12, zero` are errors.

use cqam_core::error::CqamError;
use cqam_core::instruction::*;
use cqam_core::parser::{RegFile, parse_instruction, parse_program, parse_reg_of};

fn ok(line: &str) -> Instruction {
    parse_instruction(line).unwrap_or_else(|e| panic!("`{}` should parse: {}", line, e))
}

/// The error message for `line`, which must not parse.
fn rejected(line: &str) -> String {
    match parse_instruction(line) {
        Err(CqamError::ParseError { message, .. }) => message,
        other => panic!("`{}` should be rejected, got {:?}", line, other),
    }
}

#[test]
fn parse_reg_of_checks_prefix_and_range() {
    assert_eq!(parse_reg_of("r15", RegFile::R), Some(15));
    assert_eq!(parse_reg_of("F3", RegFile::F), Some(3));
    assert_eq!(parse_reg_of("z0", RegFile::Z), Some(0));
    assert_eq!(parse_reg_of("q7", RegFile::Q), Some(7));
    assert_eq!(parse_reg_of("h7", RegFile::H), Some(7));
    assert_eq!(parse_reg_of("r3", RegFile::F), None);
    assert_eq!(parse_reg_of("f3", RegFile::R), None);
    assert_eq!(parse_reg_of("r16", RegFile::R), None);
    assert_eq!(parse_reg_of("q8", RegFile::Q), None);
    assert_eq!(parse_reg_of("h8", RegFile::H), None);
    assert_eq!(parse_reg_of("r", RegFile::R), None);
    assert_eq!(parse_reg_of("r+1", RegFile::R), None);
    assert_eq!(parse_reg_of("", RegFile::R), None);
}

#[test]
fn accepts_operands_of_the_right_file() {
    assert_eq!(ok("iadd r0, r1, r2"), Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 });
    assert_eq!(ok("fadd f0, f1, f2"), Instruction::FAdd { dst: 0, lhs: 1, rhs: 2 });
    assert_eq!(ok("zmul z0, z1, z2"), Instruction::ZMul { dst: 0, lhs: 1, rhs: 2 });
    assert_eq!(ok("feq r1, f2, f3"), Instruction::FEq { dst: 1, lhs: 2, rhs: 3 });
    assert_eq!(ok("cvtif f1, r2"), Instruction::CvtIF { dst_f: 1, src_i: 2 });
    assert_eq!(ok("cvtfi r1, f2"), Instruction::CvtFI { dst_i: 1, src_f: 2 });
    assert_eq!(ok("cvtfz z1, f2"), Instruction::CvtFZ { dst_z: 1, src_f: 2 });
    assert_eq!(ok("cvtzf f1, z2"), Instruction::CvtZF { dst_f: 1, src_z: 2 });
    assert_eq!(ok("fldx f1, r2"), Instruction::FLdx { dst: 1, addr_reg: 2 });
    assert_eq!(ok("zstrx z3, r4"), Instruction::ZStrx { src: 3, addr_reg: 4 });
    assert_eq!(ok("fldi f1, 3"), Instruction::FLdi { dst: 1, imm: 3 });
    assert_eq!(ok("zldm z1, 100"), Instruction::ZLdm { dst: 1, addr: 100 });
    assert_eq!(ok("zldi z1, 1, -1"), Instruction::ZLdi { dst: 1, imm_re: 1, imm_im: -1 });
    assert_eq!(ok("jif r3, done"), Instruction::Jif { pred: 3, target: "done".into() });
    // Flag names are not registers.
    assert_eq!(ok("jmpf qf, done"), Instruction::JmpF { flag: FlagId::Qf, target: "done".into() });
    assert_eq!(
        ok("jmpfn zf, done"),
        Instruction::JmpFN { flag: FlagId::Zf, target: "done".into() }
    );
}

#[test]
fn accepts_mixed_file_quantum_operands() {
    assert_eq!(ok("qprep q0, zero"), Instruction::QPrep { dst: 0, dist: DistId::Zero });
    assert_eq!(ok("qhadm q0, q0, r1"), Instruction::QHadM { dst: 0, src: 0, mask_reg: 1 });
    assert_eq!(ok("qtensor q2, q0, q1"), Instruction::QTensor { dst: 2, src0: 0, src1: 1 });
    assert_eq!(
        ok("qkernel unit, q0, q1, r2, r3"),
        Instruction::QKernel {
            dst: 0,
            src: 1,
            kernel: KernelId::Init,
            ctx0: 2,
            ctx1: 3,
            ctx2: None
        }
    );
    assert_eq!(
        ok("qkernelf drot, q0, q0, f1, f2"),
        Instruction::QKernelF { dst: 0, src: 0, kernel: KernelId::Rotate, fctx0: 1, fctx1: 2 }
    );
    assert_eq!(
        ok("qkernelz phsh, q0, q0, z1, z2"),
        Instruction::QKernelZ { dst: 0, src: 0, kernel: KernelId::PhaseShift, zctx0: 1, zctx1: 2 }
    );
    assert_eq!(
        ok("qobserve h1, q2, prob, r3"),
        Instruction::QObserve { dst_h: 1, src_q: 2, mode: ObserveMode::Prob, ctx0: 3, ctx1: 0 }
    );
    assert_eq!(
        ok("qrot q0, q1, r2, y, f3"),
        Instruction::QRot { dst: 0, src: 1, qubit_reg: 2, axis: RotAxis::Y, angle_freg: 3 }
    );
    assert_eq!(ok("qmeas r1, q0, r2"), Instruction::QMeas { dst_r: 1, src_q: 0, qubit_reg: 2 });
    assert_eq!(ok("qmeasp r1, q0, r2"), Instruction::QMeasP { dst_r: 1, src_q: 0, mask_reg: 2 });
    assert_eq!(
        ok("qinfo r1, q0, block, r2"),
        Instruction::QInfo { dst_r: 1, src_q: 0, sel: InfoSel::Block, arg_reg: 2 }
    );
    assert_eq!(ok("qinfof f1, q0"), Instruction::QInfoF { dst_f: 1, src_q: 0 });
    assert_eq!(ok("qframe q1, r2, r3"), Instruction::QFrame { src_q: 1, x_reg: 2, z_reg: 3 });
    assert_eq!(ok("qpreps q0, z2, 2"), Instruction::QPreps { dst: 0, z_start: 2, count: 2 });
    assert_eq!(
        ok("qprepn q1, bell, r4"),
        Instruction::QPrepN { dst: 1, dist: DistId::Bell, qubit_count_reg: 4 }
    );
}

#[test]
fn qencode_source_register_follows_file_sel() {
    assert_eq!(
        ok("qencode q0, r2, 4, 0"),
        Instruction::QEncode { dst: 0, src_base: 2, count: 4, file_sel: FileSel::RFile }
    );
    assert_eq!(
        ok("qencode q0, f2, 4, 1"),
        Instruction::QEncode { dst: 0, src_base: 2, count: 4, file_sel: FileSel::FFile }
    );
    assert_eq!(
        ok("qencode q0, z2, 2, 2"),
        Instruction::QEncode { dst: 0, src_base: 2, count: 2, file_sel: FileSel::ZFile }
    );
    assert!(rejected("qencode q0, r2, 4, 1").contains("float register"));
    assert!(rejected("qencode q0, f2, 4, 2").contains("complex register"));
    assert!(rejected("qencode q0, z2, 4, 0").contains("integer register"));
}

#[test]
fn hreduce_destination_follows_the_function() {
    assert_eq!(
        ok("hreduce round, h0, r1"),
        Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Round }
    );
    assert_eq!(
        ok("hreduce argmx, h0, r1"),
        Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Argmax }
    );
    assert_eq!(
        ok("hreduce meant, h0, f1"),
        Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Mean }
    );
    assert_eq!(
        ok("hreduce expct, h0, f2"),
        Instruction::HReduce { src: 0, dst: 2, func: ReduceFn::Expect }
    );
    assert_eq!(
        ok("hreduce conjz, h3, z1"),
        Instruction::HReduce { src: 3, dst: 1, func: ReduceFn::ConjZ }
    );
    assert!(rejected("hreduce meant, h0, r1").contains("float register"));
    assert!(rejected("hreduce round, h0, f1").contains("integer register"));
    assert!(rejected("hreduce conjz, h0, f1").contains("complex register"));
    assert!(rejected("hreduce round, q0, r1").contains("hybrid register"));
}

#[test]
fn rejects_operands_of_another_file() {
    for line in [
        "iadd f0, q1, h2",
        "iadd r0, r1, f2",
        "fadd r0, f1, f2",
        "zadd z0, f1, z2",
        "feq f0, f1, f2",
        "cvtif r1, f2",
        "fldx f1, f2",
        "ildi f0, 1",
        "fldm r0, 5",
        "zstr f0, 5",
        "inot r0, f1",
        "iinc f0",
        "icmp r0, z1",
        "jif f0, done",
        "qprep r12, zero",
        "qhadm q0, q0, q1",
        "qtensor q0, q1, r2",
        "qkernel unit, q0, q0, f0, f1",
        "qkernelf drot, q0, q0, r0, r1",
        "qkernelz phsh, q0, q0, f0, f1",
        "qobserve r0, q0",
        "qobserve h0, h0",
        "qobserve h0, q0, prob, f1",
        "qrot q0, q0, r1, x, r2",
        "qmeas q1, q0, r2",
        "qcnot q0, q0, q1, r2",
        "qpreps q0, r0, 1",
        "qprepsm q0, z0, r1",
        "qxch q0, r1",
        "qload r0, 3",
    ] {
        let message = rejected(line);
        assert!(message.contains("invalid register"), "`{}`: {}", line, message);
        assert!(message.contains("expected a"), "`{}`: {}", line, message);
    }
}

#[test]
fn rejects_registers_out_of_their_file_range() {
    assert!(rejected("qprep q8, zero").contains("quantum register q0-q7"));
    assert!(rejected("qobserve h8, q0").contains("hybrid register h0-h7"));
    assert!(rejected("iadd r16, r0, r0").contains("integer register r0-r15"));
}

#[test]
fn wrong_file_error_names_line_and_expected_file() {
    let err = parse_program("ildi r0, 1\nqprep r12, zero\nhalt\n").unwrap_err();
    match err {
        CqamError::ParseError { line, message } => {
            assert_eq!(line, 2);
            assert!(message.contains("QPREP"), "{}", message);
            assert!(message.contains("'r12'"), "{}", message);
            assert!(message.contains("quantum register"), "{}", message);
        }
        other => panic!("expected a parse error, got {:?}", other),
    }

    let err = parse_program("iadd f0, q1, h2\n").unwrap_err();
    match err {
        CqamError::ParseError { line, message } => {
            assert_eq!(line, 1);
            assert!(message.contains("'f0'"), "{}", message);
            assert!(message.contains("integer register"), "{}", message);
        }
        other => panic!("expected a parse error, got {:?}", other),
    }
}
