//! Tests for the QASM code generator: instruction-level emit correctness.

use cqam_codegen::qasm::{
    EmitConfig, QasmFormat, UsedRegisters, emit_declarations, emit_qasm_program, scan_registers,
};
use cqam_core::instruction::*;
use cqam_core::parser::{ParsedProgram, parse_program};

// ===========================================================================
// Section 1: scan_registers tests
// ===========================================================================

#[test]
fn test_scan_empty_program() {
    let program: Vec<Instruction> = vec![];
    let used = scan_registers(&program);
    assert!(used.int_regs.is_empty());
    assert!(used.float_regs.is_empty());
    assert!(used.complex_regs.is_empty());
    assert!(used.quantum_regs.is_empty());
    assert!(used.hybrid_regs.is_empty());
    assert!(!used.uses_cmem);
    assert!(!used.uses_qmem);
    assert!(used.kernel_ids.is_empty());
    assert!(used.labels.is_empty());
}

#[test]
fn test_scan_int_regs() {
    let program = vec![Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&1));
    assert!(used.int_regs.contains(&2));
    assert!(used.int_regs.contains(&3));
    assert_eq!(used.int_regs.len(), 3);
}

#[test]
fn test_scan_int_regs_deduplicated() {
    let program =
        vec![Instruction::ILdi { dst: 0, imm: 42 }, Instruction::IAdd { dst: 1, lhs: 0, rhs: 0 }];
    let used = scan_registers(&program);
    assert_eq!(used.int_regs.len(), 2);
    assert!(used.int_regs.contains(&0));
    assert!(used.int_regs.contains(&1));
}

#[test]
fn test_scan_float_regs() {
    let program = vec![Instruction::FAdd { dst: 2, lhs: 0, rhs: 1 }];
    let used = scan_registers(&program);
    assert!(used.float_regs.contains(&0));
    assert!(used.float_regs.contains(&1));
    assert!(used.float_regs.contains(&2));
    assert_eq!(used.float_regs.len(), 3);
}

#[test]
fn test_scan_complex_regs() {
    let program = vec![Instruction::ZAdd { dst: 3, lhs: 1, rhs: 2 }];
    let used = scan_registers(&program);
    assert!(used.complex_regs.contains(&1));
    assert!(used.complex_regs.contains(&2));
    assert!(used.complex_regs.contains(&3));
    assert_eq!(used.complex_regs.len(), 3);
}

#[test]
fn test_scan_quantum_regs() {
    let program = vec![
        Instruction::QPrep { dst: 0, dist: DistId::Uniform },
        Instruction::QKernel {
            dst: 1,
            src: 0,
            kernel: KernelId::Fourier,
            ctx0: 2,
            ctx1: 3,
            ctx2: None,
        },
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 },
    ];
    let used = scan_registers(&program);
    assert!(used.quantum_regs.contains(&0));
    assert!(used.quantum_regs.contains(&1));
    assert_eq!(used.quantum_regs.len(), 2);
}

#[test]
fn test_scan_hybrid_regs() {
    let program = vec![Instruction::QObserve {
        dst_h: 0,
        src_q: 1,
        mode: ObserveMode::Dist,
        ctx0: 0,
        ctx1: 0,
    }];
    let used = scan_registers(&program);
    assert!(used.hybrid_regs.contains(&0));
    assert_eq!(used.hybrid_regs.len(), 1);
}

#[test]
fn test_scan_cmem_flag() {
    let program_with = vec![Instruction::ILdm { dst: 0, addr: 100 }];
    let program_without = vec![Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 }];
    let used_with = scan_registers(&program_with);
    let used_without = scan_registers(&program_without);
    assert!(used_with.uses_cmem);
    assert!(!used_without.uses_cmem);
}

#[test]
fn test_scan_cmem_flag_from_fldm() {
    let program = vec![Instruction::FLdm { dst: 0, addr: 100 }];
    let used = scan_registers(&program);
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_cmem_flag_from_zstr() {
    let program = vec![Instruction::ZStr { src: 0, addr: 100 }];
    let used = scan_registers(&program);
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_qmem_flag() {
    let program = vec![Instruction::QLoad { dst_q: 0, addr: 10 }];
    let used = scan_registers(&program);
    assert!(used.uses_qmem);
}

#[test]
fn test_scan_qmem_flag_from_qstore() {
    let program = vec![Instruction::QStore { src_q: 0, addr: 10 }];
    let used = scan_registers(&program);
    assert!(used.uses_qmem);
}

#[test]
fn test_scan_kernel_ids() {
    let program = vec![
        Instruction::QKernel {
            dst: 0,
            src: 1,
            kernel: KernelId::Entangle,
            ctx0: 0,
            ctx1: 0,
            ctx2: None,
        },
        Instruction::QKernel {
            dst: 2,
            src: 3,
            kernel: KernelId::Fourier,
            ctx0: 0,
            ctx1: 0,
            ctx2: None,
        },
    ];
    let used = scan_registers(&program);
    assert!(used.kernel_ids.contains(&KernelId::Entangle));
    assert!(used.kernel_ids.contains(&KernelId::Fourier));
    assert_eq!(used.kernel_ids.len(), 2);
}

// -- Register-indirect scan tests --

#[test]
fn test_scan_ildx_regs() {
    let program = vec![Instruction::ILdx { dst: 0, addr_reg: 3 }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&0));
    assert!(used.int_regs.contains(&3));
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_istrx_regs() {
    let program = vec![Instruction::IStrx { src: 5, addr_reg: 2 }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&5));
    assert!(used.int_regs.contains(&2));
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_fldx_regs() {
    let program = vec![Instruction::FLdx { dst: 1, addr_reg: 4 }];
    let used = scan_registers(&program);
    assert!(used.float_regs.contains(&1));
    assert!(used.int_regs.contains(&4));
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_fstrx_regs() {
    let program = vec![Instruction::FStrx { src: 7, addr_reg: 6 }];
    let used = scan_registers(&program);
    assert!(used.float_regs.contains(&7));
    assert!(used.int_regs.contains(&6));
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_zldx_regs() {
    let program = vec![Instruction::ZLdx { dst: 2, addr_reg: 8 }];
    let used = scan_registers(&program);
    assert!(used.complex_regs.contains(&2));
    assert!(used.int_regs.contains(&8));
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_zstrx_regs() {
    let program = vec![Instruction::ZStrx { src: 3, addr_reg: 9 }];
    let used = scan_registers(&program);
    assert!(used.complex_regs.contains(&3));
    assert!(used.int_regs.contains(&9));
    assert!(used.uses_cmem);
}

#[test]
fn test_scan_indirect_no_qmem() {
    // Indirect memory uses CMEM, not QMEM
    let program = vec![
        Instruction::ILdx { dst: 0, addr_reg: 1 },
        Instruction::FStrx { src: 2, addr_reg: 3 },
        Instruction::ZLdx { dst: 4, addr_reg: 5 },
    ];
    let used = scan_registers(&program);
    assert!(used.uses_cmem);
    assert!(!used.uses_qmem);
}

#[test]
fn test_scan_cross_file_ops() {
    let program = vec![Instruction::FEq { dst: 5, lhs: 0, rhs: 1 }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&5));
    assert!(used.float_regs.contains(&0));
    assert!(used.float_regs.contains(&1));
}

#[test]
fn test_scan_hreduce_int_target() {
    let program = vec![Instruction::HReduce { src: 0, dst: 3, func: ReduceFn::Round }];
    let used = scan_registers(&program);
    assert!(used.hybrid_regs.contains(&0));
    assert!(used.int_regs.contains(&3));
}

#[test]
fn test_scan_hreduce_float_target() {
    let program = vec![Instruction::HReduce { src: 1, dst: 4, func: ReduceFn::Magnitude }];
    let used = scan_registers(&program);
    assert!(used.hybrid_regs.contains(&1));
    assert!(used.float_regs.contains(&4));
}

#[test]
fn test_scan_conversion_ops() {
    let program = vec![Instruction::CvtIF { dst_f: 0, src_i: 1 }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&1));
    assert!(used.float_regs.contains(&0));
}

#[test]
fn test_scan_conversion_fi() {
    let program = vec![Instruction::CvtFI { dst_i: 2, src_f: 3 }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&2));
    assert!(used.float_regs.contains(&3));
}

#[test]
fn test_scan_conversion_fz() {
    let program = vec![Instruction::CvtFZ { dst_z: 0, src_f: 1 }];
    let used = scan_registers(&program);
    assert!(used.complex_regs.contains(&0));
    assert!(used.float_regs.contains(&1));
}

#[test]
fn test_scan_conversion_zf() {
    let program = vec![Instruction::CvtZF { dst_f: 2, src_z: 3 }];
    let used = scan_registers(&program);
    assert!(used.float_regs.contains(&2));
    assert!(used.complex_regs.contains(&3));
}

#[test]
fn test_scan_labels() {
    let program = vec![
        Instruction::Label("START".into()),
        Instruction::ILdi { dst: 0, imm: 1 },
        Instruction::Label("END".into()),
    ];
    let used = scan_registers(&program);
    assert_eq!(used.labels, vec!["START".to_string(), "END".to_string()]);
}

#[test]
fn test_scan_jif_registers_pred() {
    let program = vec![Instruction::Jif { pred: 5, target: "LBL".into() }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&5));
}

#[test]
fn test_scan_qkernel_registers_ctx() {
    let program = vec![Instruction::QKernel {
        dst: 0,
        src: 1,
        kernel: KernelId::Fourier,
        ctx0: 7,
        ctx1: 8,
        ctx2: None,
    }];
    let used = scan_registers(&program);
    assert!(used.int_regs.contains(&7));
    assert!(used.int_regs.contains(&8));
    assert!(used.quantum_regs.contains(&0));
    assert!(used.quantum_regs.contains(&1));
}

// ===========================================================================
// Section 2: emit_declarations tests
// ===========================================================================

#[test]
fn test_decl_int_regs() {
    let mut used = UsedRegisters::default();
    used.int_regs.insert(0);
    used.int_regs.insert(3);
    let decls = emit_declarations(&used, 5);
    assert!(decls.contains("int[64] R0;"));
    assert!(decls.contains("int[64] R3;"));
}

#[test]
fn test_decl_float_regs() {
    let mut used = UsedRegisters::default();
    used.float_regs.insert(0);
    used.float_regs.insert(2);
    let decls = emit_declarations(&used, 5);
    assert!(decls.contains("float[64] F0;"));
    assert!(decls.contains("float[64] F2;"));
}

#[test]
fn test_decl_complex_regs() {
    let mut used = UsedRegisters::default();
    used.complex_regs.insert(1);
    let decls = emit_declarations(&used, 5);
    assert!(decls.contains("float[64] Z1_re;"));
    assert!(decls.contains("float[64] Z1_im;"));
}

#[test]
fn test_decl_quantum_regs() {
    let mut used = UsedRegisters::default();
    used.quantum_regs.insert(0);
    used.quantum_regs.insert(1);
    let decls = emit_declarations(&used, 5);
    assert!(decls.contains("qubit[5] q0;"));
    assert!(decls.contains("qubit[5] q1;"));
}

#[test]
fn test_decl_hybrid_regs() {
    let mut used = UsedRegisters::default();
    used.hybrid_regs.insert(0);
    let decls = emit_declarations(&used, 5);
    assert!(decls.contains("bit[5] H0;"));
}

#[test]
fn test_decl_cmem() {
    let used = UsedRegisters { uses_cmem: true, ..Default::default() };
    let decls = emit_declarations(&used, 5);
    assert!(
        decls.contains("// @cqam.cmem: classical memory (1048576 x int[64]) -- no QASM equivalent")
    );
}

#[test]
fn test_decl_no_cmem() {
    let used = UsedRegisters::default();
    let decls = emit_declarations(&used, 5);
    assert!(!decls.contains("CMEM"));
}

#[test]
fn test_decl_empty() {
    let used = UsedRegisters::default();
    let decls = emit_declarations(&used, 5);
    assert!(decls.is_empty());
}

#[test]
fn test_decl_ordering() {
    // Declarations should be emitted in order: int, float, complex, quantum, hybrid, cmem
    let mut used = UsedRegisters::default();
    used.int_regs.insert(0);
    used.float_regs.insert(0);
    used.complex_regs.insert(0);
    used.quantum_regs.insert(0);
    used.hybrid_regs.insert(0);
    used.uses_cmem = true;
    let decls = emit_declarations(&used, 5);

    let int_pos = decls.find("int[64] R0;").unwrap();
    let float_pos = decls.find("float[64] F0;").unwrap();
    let complex_pos = decls.find("float[64] Z0_re;").unwrap();
    let quantum_pos = decls.find("qubit[5] q0;").unwrap();
    let hybrid_pos = decls.find("bit[5] H0;").unwrap();
    let cmem_pos = decls.find("@cqam.cmem").unwrap();

    assert!(int_pos < float_pos);
    assert!(float_pos < complex_pos);
    assert!(complex_pos < quantum_pos);
    assert!(quantum_pos < hybrid_pos);
    assert!(hybrid_pos < cmem_pos);
}

// ===========================================================================
// Section 3: Individual instruction emission tests
// ===========================================================================

fn fragment_config() -> EmitConfig {
    EmitConfig::fragment()
}

// -- Integer arithmetic --

#[test]
fn test_emit_iadd() {
    let instr = Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0], "R3 = R1 + R2;");
}

#[test]
fn test_emit_iadd_no_type_prefix() {
    let instr = Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert!(!lines[0].contains("int[64]"));
}

#[test]
fn test_emit_isub() {
    let instr = Instruction::ISub { dst: 4, lhs: 3, rhs: 1 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R4 = R3 - R1;");
}

#[test]
fn test_emit_imul() {
    let instr = Instruction::IMul { dst: 5, lhs: 3, rhs: 4 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R5 = R3 * R4;");
}

#[test]
fn test_emit_idiv() {
    let instr = Instruction::IDiv { dst: 6, lhs: 5, rhs: 3 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R6 = R5 / R3;");
}

#[test]
fn test_emit_imod() {
    let instr = Instruction::IMod { dst: 7, lhs: 5, rhs: 4 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R7 = R5 % R4;");
}

#[test]
fn test_emit_iand() {
    let instr = Instruction::IAnd { dst: 0, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R0 = R1 & R2;");
}

#[test]
fn test_emit_ior() {
    let instr = Instruction::IOr { dst: 3, lhs: 4, rhs: 5 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R3 = R4 | R5;");
}

#[test]
fn test_emit_ixor() {
    let instr = Instruction::IXor { dst: 6, lhs: 7, rhs: 8 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R6 = R7 ^ R8;");
}

#[test]
fn test_emit_inot() {
    let instr = Instruction::INot { dst: 9, src: 10 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R9 = R10 ^ -1;");
}

#[test]
fn test_emit_ishl() {
    let instr = Instruction::IShl { dst: 11, src: 12, amt: 4 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R11 = R12 << 4;");
}

#[test]
fn test_emit_ishr() {
    let instr = Instruction::IShr { dst: 13, src: 14, amt: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R13 = R14 >> 2;");
}

#[test]
fn test_emit_ildi() {
    let instr = Instruction::ILdi { dst: 0, imm: 42 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R0 = 42;");
}

#[test]
fn test_emit_ildi_negative() {
    let instr = Instruction::ILdi { dst: 5, imm: -100 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R5 = -100;");
}

#[test]
fn test_emit_ildm() {
    let instr = Instruction::ILdm { dst: 0, addr: 256 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "// @cqam.ldm R0, CMEM[256]");
}

#[test]
fn test_emit_istr() {
    let instr = Instruction::IStr { src: 3, addr: 100 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "// @cqam.str CMEM[100], R3");
}

#[test]
fn test_emit_ieq() {
    let instr = Instruction::IEq { dst: 0, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "if (R1 == R2) { R0 = 1; } else { R0 = 0; }");
}

#[test]
fn test_emit_ilt() {
    let instr = Instruction::ILt { dst: 3, lhs: 4, rhs: 5 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "if (R4 < R5) { R3 = 1; } else { R3 = 0; }");
}

#[test]
fn test_emit_igt() {
    let instr = Instruction::IGt { dst: 6, lhs: 7, rhs: 8 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "if (R7 > R8) { R6 = 1; } else { R6 = 0; }");
}

// -- Float arithmetic --

#[test]
fn test_emit_fadd() {
    let instr = Instruction::FAdd { dst: 2, lhs: 0, rhs: 1 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F2 = F0 + F1;");
}

#[test]
fn test_emit_fsub() {
    let instr = Instruction::FSub { dst: 3, lhs: 2, rhs: 0 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F3 = F2 - F0;");
}

#[test]
fn test_emit_fmul() {
    let instr = Instruction::FMul { dst: 4, lhs: 2, rhs: 3 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F4 = F2 * F3;");
}

#[test]
fn test_emit_fdiv() {
    let instr = Instruction::FDiv { dst: 5, lhs: 4, rhs: 3 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F5 = F4 / F3;");
}

#[test]
fn test_emit_fldi() {
    let instr = Instruction::FLdi { dst: 0, imm: 314 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F0 = 314.0;");
}

#[test]
fn test_emit_fldm() {
    let instr = Instruction::FLdm { dst: 1, addr: 200 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "// @cqam.ldm F1, CMEM[200]");
}

#[test]
fn test_emit_fstr() {
    let instr = Instruction::FStr { src: 2, addr: 300 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "// @cqam.str CMEM[300], F2");
}

#[test]
fn test_emit_feq() {
    let instr = Instruction::FEq { dst: 0, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "if (F1 == F2) { R0 = 1; } else { R0 = 0; }");
}

#[test]
fn test_emit_flt() {
    let instr = Instruction::FLt { dst: 3, lhs: 4, rhs: 5 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "if (F4 < F5) { R3 = 1; } else { R3 = 0; }");
}

#[test]
fn test_emit_fgt() {
    let instr = Instruction::FGt { dst: 6, lhs: 7, rhs: 8 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "if (F7 > F8) { R6 = 1; } else { R6 = 0; }");
}

// -- Complex arithmetic (lowered to paired floats) --

#[test]
fn test_emit_zadd() {
    let instr = Instruction::ZAdd { dst: 0, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "Z0_re = Z1_re + Z2_re;");
    assert_eq!(lines[1], "Z0_im = Z1_im + Z2_im;");
}

#[test]
fn test_emit_zsub() {
    let instr = Instruction::ZSub { dst: 3, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "Z3_re = Z1_re - Z2_re;");
    assert_eq!(lines[1], "Z3_im = Z1_im - Z2_im;");
}

#[test]
fn test_emit_zmul() {
    let instr = Instruction::ZMul { dst: 0, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 5);
    assert!(lines[0].starts_with("// ZMUL:"));
    assert!(lines[1].contains("_tmp_re"));
    assert!(lines[1].contains("Z1_re * Z2_re"));
    assert!(lines[1].contains("Z1_im * Z2_im"));
    assert!(lines[2].contains("_tmp_im"));
    assert!(lines[2].contains("Z1_re * Z2_im"));
    assert!(lines[2].contains("Z1_im * Z2_re"));
    assert_eq!(lines[3], "Z0_re = _tmp_re;");
    assert_eq!(lines[4], "Z0_im = _tmp_im;");
}

#[test]
fn test_emit_zdiv() {
    let instr = Instruction::ZDiv { dst: 3, lhs: 1, rhs: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 6);
    assert!(lines[0].starts_with("// ZDIV:"));
    assert!(lines[1].contains("_denom"));
    assert!(lines[2].contains("_tmp_re"));
    assert!(lines[3].contains("_tmp_im"));
    assert_eq!(lines[4], "Z3_re = _tmp_re;");
    assert_eq!(lines[5], "Z3_im = _tmp_im;");
}

#[test]
fn test_emit_zldi() {
    let instr = Instruction::ZLdi { dst: 0, imm_re: 3, imm_im: -2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "Z0_re = 3.0;");
    assert_eq!(lines[1], "Z0_im = -2.0;");
}

#[test]
fn test_emit_zldm() {
    let instr = Instruction::ZLdm { dst: 1, addr: 100 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "// @cqam.ldm Z1_re, CMEM[100]");
    assert_eq!(lines[1], "// @cqam.ldm Z1_im, CMEM[101]");
}

#[test]
fn test_emit_zstr() {
    let instr = Instruction::ZStr { src: 2, addr: 200 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "// @cqam.str CMEM[200], Z2_re");
    assert_eq!(lines[1], "// @cqam.str CMEM[201], Z2_im");
}

// -- Register-indirect memory --

#[test]
fn test_emit_ildx() {
    let instr = Instruction::ILdx { dst: 0, addr_reg: 3 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0], "// @cqam.ldx R0, CMEM[R3]");
}

#[test]
fn test_emit_istrx() {
    let instr = Instruction::IStrx { src: 5, addr_reg: 2 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0], "// @cqam.strx CMEM[R2], R5");
}

#[test]
fn test_emit_fldx() {
    let instr = Instruction::FLdx { dst: 1, addr_reg: 4 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0], "// @cqam.ldx F1, CMEM[R4]");
}

#[test]
fn test_emit_fstrx() {
    let instr = Instruction::FStrx { src: 7, addr_reg: 6 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0], "// @cqam.strx CMEM[R6], F7");
}

#[test]
fn test_emit_zldx() {
    let instr = Instruction::ZLdx { dst: 2, addr_reg: 8 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "// @cqam.ldx Z2_re, CMEM[R8]");
    assert_eq!(lines[1], "// @cqam.ldx Z2_im, CMEM[R8 + 1]");
}

#[test]
fn test_emit_zstrx() {
    let instr = Instruction::ZStrx { src: 3, addr_reg: 9 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "// @cqam.strx CMEM[R9], Z3_re");
    assert_eq!(lines[1], "// @cqam.strx CMEM[R9 + 1], Z3_im");
}

// -- Type conversion --

#[test]
fn test_emit_cvtif() {
    let instr = Instruction::CvtIF { dst_f: 0, src_i: 1 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F0 = float[64](R1);");
}

#[test]
fn test_emit_cvtfi() {
    let instr = Instruction::CvtFI { dst_i: 0, src_f: 1 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "R0 = int[64](F1);");
}

#[test]
fn test_emit_cvtfz() {
    let instr = Instruction::CvtFZ { dst_z: 0, src_f: 1 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], "Z0_re = F1;");
    assert_eq!(lines[1], "Z0_im = 0.0;");
}

#[test]
fn test_emit_cvtzf() {
    let instr = Instruction::CvtZF { dst_f: 0, src_z: 1 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "F0 = Z1_re;");
}

// -- Control flow --

#[test]
fn test_emit_jmp() {
    let instr = Instruction::Jmp { target: "LOOP".into() };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "// @cqam.jmp LOOP");
}

#[test]
fn test_emit_jif() {
    let instr = Instruction::Jif { pred: 0, target: "THEN".into() };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "// @cqam.jif R0, THEN");
}

#[test]
fn test_emit_call() {
    let instr = Instruction::Call { target: "FUNC".into() };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("//"));
    assert!(lines[0].contains("CALL FUNC"));
}

#[test]
fn test_emit_ret() {
    let instr = Instruction::Ret;
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("//"));
    assert!(lines[0].contains("RET"));
}

#[test]
fn test_emit_halt() {
    let instr = Instruction::Halt;
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("HALT"));
}

// -- Quantum operations --

#[test]
fn test_emit_qprep() {
    let instr = Instruction::QPrep { dst: 0, dist: DistId::Uniform };
    let lines = instr.to_qasm(&fragment_config());
    assert!(lines[0].contains("uniform"));
    assert_eq!(lines[1..], ["reset q0;", "h q0[0];", "h q0[1];"]);
}

#[test]
fn test_emit_qprep_zero_dist() {
    let instr = Instruction::QPrep { dst: 1, dist: DistId::Zero };
    let lines = instr.to_qasm(&fragment_config());
    assert!(lines[0].contains("zero"));
    assert_eq!(lines[1..], ["reset q1;"]);
}

/// bell and ghz are their circuits; bell entangles qubits 0 and 1 of a
/// register of any size.
#[test]
fn test_emit_qprep_entangled() {
    let three = EmitConfig { qubits: Some(3), ..fragment_config() };
    let ghz = Instruction::QPrep { dst: 2, dist: DistId::Ghz };
    assert_eq!(
        ghz.to_qasm(&three)[1..],
        ["reset q2;", "h q2[0];", "cx q2[0], q2[1];", "cx q2[0], q2[2];"]
    );
    let bell = Instruction::QPrep { dst: 0, dist: DistId::Bell };
    assert_eq!(
        bell.to_qasm(&fragment_config())[1..],
        ["reset q0;", "h q0[0];", "cx q0[0], q0[1];"]
    );
    assert_eq!(bell.to_qasm(&three)[1..], ["reset q0;", "h q0[0];", "cx q0[0], q0[1];"]);
}

#[test]
fn test_emit_qkernel_no_expand() {
    let config = EmitConfig { expand_kernels: false, ..EmitConfig::default() };
    let instr = Instruction::QKernel {
        dst: 0,
        src: 1,
        kernel: KernelId::Fourier,
        ctx0: 2,
        ctx1: 3,
        ctx2: None,
    };
    let lines = instr.to_qasm(&config);
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("QKernel:"));
    assert!(lines[0].contains("fourier"));
    assert_eq!(lines[1], "fourier(q0, R2, R3);");
}

/// An expanded kernel is its circuit on the destination register, sized by
/// the configuration; a kernel without a circuit is a comment saying why.
#[test]
fn test_emit_qkernel_expanded() {
    let config = EmitConfig { expand_kernels: true, qubits: Some(3), ..EmitConfig::fragment() };
    // qkernelf qfft transforms the whole register.
    let fourier =
        Instruction::QKernelF { dst: 1, src: 1, kernel: KernelId::Fourier, fctx0: 0, fctx1: 0 };
    assert_eq!(
        fourier.to_qasm(&config)[1..],
        [
            "h q1[0];",
            "cp(pi / 2.0) q1[1], q1[0];",
            "cp(pi / 4.0) q1[2], q1[0];",
            "h q1[1];",
            "cp(pi / 2.0) q1[2], q1[1];",
            "h q1[2];",
            "swap q1[0], q1[2];",
        ]
    );
    let diffuse = Instruction::QKernel {
        dst: 0,
        src: 0,
        kernel: KernelId::Diffuse,
        ctx0: 0,
        ctx1: 0,
        ctx2: None,
    };
    assert!(diffuse.to_qasm(&config).contains(&"ctrl(2) @ z q0[0], q0[1], q0[2];".to_string()));
    let grover = Instruction::QKernel {
        dst: 0,
        src: 0,
        kernel: KernelId::GroverIter,
        ctx0: 0,
        ctx1: 0,
        ctx2: None,
    };
    assert_eq!(
        grover.to_qasm(&config)[1],
        "// no QASM circuit: grover_iter takes its targets at run time"
    );
}

/// rotate's angle is F[fctx0] or Z[zctx0].re; phase_shift's is the
/// modulus of either. The VM refuses both with integer parameters.
#[test]
fn test_emit_angle_kernels() {
    let config = EmitConfig { expand_kernels: true, qubits: Some(2), ..EmitConfig::fragment() };
    let rotate_f =
        Instruction::QKernelF { dst: 0, src: 0, kernel: KernelId::Rotate, fctx0: 3, fctx1: 0 };
    assert_eq!(rotate_f.to_qasm(&config)[1..], ["p(F3 * 2.0) q0[0];", "p(F3 * 1.0) q0[1];"]);
    let phase_f =
        Instruction::QKernelF { dst: 0, src: 0, kernel: KernelId::PhaseShift, fctx0: 3, fctx1: 0 };
    assert_eq!(phase_f.to_qasm(&config)[1], "p(sqrt(F3 * F3) * 2.0) q0[0];");
    let rotate_z =
        Instruction::QKernelZ { dst: 0, src: 0, kernel: KernelId::Rotate, zctx0: 1, zctx1: 0 };
    assert_eq!(rotate_z.to_qasm(&config)[1], "p(Z1_re * 2.0) q0[0];");
    let phase_z =
        Instruction::QKernelZ { dst: 0, src: 0, kernel: KernelId::PhaseShift, zctx0: 1, zctx1: 0 };
    assert_eq!(phase_z.to_qasm(&config)[1], "p(sqrt(Z1_re * Z1_re + Z1_im * Z1_im) * 2.0) q0[0];");
    let called = EmitConfig { expand_kernels: false, ..config.clone() };
    assert_eq!(
        phase_z.to_qasm(&called)[1],
        "phase_shift(q0, sqrt(Z1_re * Z1_re + Z1_im * Z1_im));"
    );
    let rotate_r = Instruction::QKernel {
        dst: 0,
        src: 0,
        kernel: KernelId::Rotate,
        ctx0: 0,
        ctx1: 0,
        ctx2: None,
    };
    assert!(rotate_r.to_qasm(&config)[1].starts_with("// no QASM circuit: rotate takes a float"));
}

#[test]
fn test_emit_qobserve() {
    let instr =
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines[0], "H0 = measure q1;");
}

#[test]
fn test_emit_qload() {
    let instr = Instruction::QLoad { dst_q: 2, addr: 10 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("//"));
    assert!(lines[0].contains("QLOAD q2 from QMEM[10]"));
}

#[test]
fn test_emit_qstore() {
    let instr = Instruction::QStore { src_q: 3, addr: 20 };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("//"));
    assert!(lines[0].contains("QSTORE q3 to QMEM[20]"));
}

// -- Hybrid operations --

#[test]
fn test_emit_hfork() {
    let instr = Instruction::HFork;
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("@cqam.hfork"));
}

#[test]
fn test_emit_hmerge() {
    let instr = Instruction::HMerge;
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("@cqam.hmerge"));
}

#[test]
fn test_emit_jmpf() {
    let instr = Instruction::JmpF { flag: FlagId::Qf, target: "LBL".into() };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("@cqam.jmpf"));
    assert!(lines[0].contains("QF"));
    assert!(lines[0].contains("LBL"));
}

#[test]
fn test_emit_hreduce_int() {
    let instr = Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Round };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("@cqam.hreduce"));
    assert!(lines[0].contains("R1"));
    assert!(lines[0].contains("round"));
}

#[test]
fn test_emit_hreduce_float() {
    let instr = Instruction::HReduce { src: 0, dst: 2, func: ReduceFn::Magnitude };
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("@cqam.hreduce"));
    assert!(lines[0].contains("F2"));
    assert!(lines[0].contains("magnitude"));
}

// -- Pseudo-instructions --

#[test]
fn test_emit_nop() {
    let instr = Instruction::Nop;
    let lines = instr.to_qasm(&fragment_config());
    assert!(lines.is_empty());
}

#[test]
fn test_emit_label() {
    let instr = Instruction::Label("LOOP".into());
    let lines = instr.to_qasm(&fragment_config());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0], "// @cqam.label LOOP");
}

// ===========================================================================
// Section 4: emit_qasm_program integration tests
// ===========================================================================

#[test]
fn test_standalone_has_header() {
    let program = vec![Instruction::ILdi { dst: 0, imm: 1 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.starts_with("OPENQASM 3.0;"));
}

#[test]
fn test_standalone_has_include() {
    let program = vec![Instruction::ILdi { dst: 0, imm: 1 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("include \"stdgates.inc\";"));
}

#[test]
fn test_standalone_has_declarations() {
    let program =
        vec![Instruction::ILdi { dst: 0, imm: 42 }, Instruction::IAdd { dst: 1, lhs: 0, rhs: 0 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("int[64] R0;"));
    assert!(output.contains("int[64] R1;"));
}

#[test]
fn test_standalone_declarations_before_body() {
    let program = vec![Instruction::ILdi { dst: 0, imm: 42 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    let decl_pos = output.find("int[64] R0;").unwrap();
    let body_pos = output.find("R0 = 42;").unwrap();
    assert!(decl_pos < body_pos);
}

#[test]
fn test_standalone_no_repeated_declarations() {
    let program = vec![
        Instruction::ILdi { dst: 3, imm: 1 },
        Instruction::IAdd { dst: 3, lhs: 3, rhs: 3 },
        Instruction::IMul { dst: 3, lhs: 3, rhs: 3 },
    ];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    let decl_count = output.matches("int[64] R3;").count();
    assert_eq!(decl_count, 1);
}

#[test]
fn test_fragment_no_header() {
    let program = vec![Instruction::ILdi { dst: 0, imm: 42 }];
    let config = EmitConfig::fragment();
    let output = emit_qasm_program(&program, &config);
    assert!(!output.contains("OPENQASM"));
    assert!(!output.contains("include"));
}

#[test]
fn test_fragment_no_declarations() {
    let program =
        vec![Instruction::ILdi { dst: 0, imm: 42 }, Instruction::FAdd { dst: 0, lhs: 1, rhs: 2 }];
    let config = EmitConfig::fragment();
    let output = emit_qasm_program(&program, &config);
    assert!(!output.contains("int[64] R0;"));
    assert!(!output.contains("float[64]"));
}

#[test]
fn test_fragment_body_only() {
    let program =
        vec![Instruction::ILdi { dst: 0, imm: 42 }, Instruction::IAdd { dst: 1, lhs: 0, rhs: 0 }];
    let config = EmitConfig::fragment();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("R0 = 42;"));
    assert!(output.contains("R1 = R0 + R0;"));
    assert!(!output.contains("OPENQASM"));
    assert!(!output.contains("==="));
}

#[test]
fn test_kernel_stubs_emitted() {
    let program = vec![
        Instruction::QKernel {
            dst: 0,
            src: 0,
            kernel: KernelId::Entangle,
            ctx0: 0,
            ctx1: 0,
            ctx2: None,
        },
        Instruction::QKernelF { dst: 0, src: 0, kernel: KernelId::Rotate, fctx0: 1, fctx1: 0 },
        Instruction::QKernel {
            dst: 0,
            src: 0,
            kernel: KernelId::Permutation,
            ctx0: 0,
            ctx1: 0,
            ctx2: None,
        },
    ];
    let config = EmitConfig { expand_kernels: false, ..EmitConfig::standalone() };
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("def entangle(qubit[2] q) {\n    cx q[0], q[1];\n}"), "{output}");
    assert!(
        output.contains(
            "def rotate(qubit[2] q, float[64] theta) {\n    p(theta * 2.0) q[0];\n    p(theta * 1.0) q[1];\n}"
        ),
        "{output}"
    );
    assert!(output.contains("entangle(q0);") && output.contains("rotate(q0, F1);"), "{output}");
    // permutation has no circuit: no definition, and no call.
    assert!(!output.contains("def permutation") && !output.contains("permutation(q0)"), "{output}");
}

#[test]
fn test_kernel_stubs_deduplicated() {
    let program = vec![
        Instruction::QKernel {
            dst: 0,
            src: 1,
            kernel: KernelId::Entangle,
            ctx0: 0,
            ctx1: 0,
            ctx2: None,
        },
        Instruction::QKernel {
            dst: 2,
            src: 3,
            kernel: KernelId::Entangle,
            ctx0: 0,
            ctx1: 0,
            ctx2: None,
        },
    ];
    let config = EmitConfig { expand_kernels: false, ..EmitConfig::standalone() };
    let output = emit_qasm_program(&program, &config);
    let gate_count = output.matches("def entangle").count();
    assert_eq!(gate_count, 1);
}

/// qkernel qfft transforms the qubits R[ctx0].. (R[ctx1] of them, or to the
/// last if 0): each gate of the transform on any range, under the condition
/// that it belongs to the range the registers give.
#[test]
fn test_emit_qkernel_fourier_on_a_range() {
    let two = EmitConfig { expand_kernels: true, qubits: Some(2), ..EmitConfig::fragment() };
    let fourier = Instruction::QKernel {
        dst: 1,
        src: 1,
        kernel: KernelId::Fourier,
        ctx0: 2,
        ctx1: 3,
        ctx2: None,
    };
    assert_eq!(
        fourier.to_qasm(&two)[1..],
        [
            "if (R2 < 0 || R2 >= 2 || R3 < 0 || R3 > 2 - R2) { end; }",
            "if (R2 <= 0 && (R3 == 0 || 0 < R2 + R3)) { h q1[0]; }",
            "if (R2 <= 0 && (R3 == 0 || 1 < R2 + R3)) { cp(pi / 2.0) q1[1], q1[0]; }",
            "if (R2 <= 1 && (R3 == 0 || 1 < R2 + R3)) { h q1[1]; }",
            "if (R2 <= 0 && ((R3 == 0 && R2 + 2 == 2) || (R3 != 0 && R2 + R3 == 2))) { swap q1[0], q1[1]; }",
        ]
    );
    // The inverse runs the gates backwards, the phases negated.
    let inverse = Instruction::QKernel {
        dst: 1,
        src: 1,
        kernel: KernelId::FourierInv,
        ctx0: 2,
        ctx1: 3,
        ctx2: None,
    };
    let lines = inverse.to_qasm(&two);
    assert!(lines[2].ends_with("{ swap q1[0], q1[1]; }"), "{:?}", lines);
    assert!(lines[4].ends_with("{ cp(-pi / 2.0) q1[1], q1[0]; }"), "{:?}", lines);

    // As a subroutine, the range is its argument; qkernelf passes 0, 0.
    let program = vec![
        Instruction::QPrep { dst: 0, dist: DistId::Zero },
        fourier,
        Instruction::QKernelF { dst: 0, src: 0, kernel: KernelId::Fourier, fctx0: 0, fctx1: 0 },
    ];
    let config = EmitConfig { expand_kernels: false, qubits: Some(2), ..EmitConfig::standalone() };
    let output = emit_qasm_program(&program, &config);
    assert_eq!(output.matches("def fourier(").count(), 1, "{}", output);
    for line in [
        "def fourier(qubit[2] q, int[64] first, int[64] count) {",
        "    if (first < 0 || first >= 2 || count < 0 || count > 2 - first) { end; }",
        "    if (first <= 1 && (count == 0 || 1 < first + count)) { h q[1]; }",
        "fourier(q1, R2, R3);",
        "fourier(q0, 0, 0);",
    ] {
        assert!(output.lines().any(|l| l == line), "{}\n{}", line, output);
    }
}

#[test]
fn test_kernel_stubs_not_emitted_when_expanding() {
    let program = vec![Instruction::QKernel {
        dst: 0,
        src: 1,
        kernel: KernelId::Fourier,
        ctx0: 0,
        ctx1: 0,
        ctx2: None,
    }];
    let config = EmitConfig::standalone(); // expand_kernels = true
    let output = emit_qasm_program(&program, &config);
    // No definitions when kernels are expanded
    assert!(!output.contains("def fourier"));
}

#[test]
fn test_mixed_program() {
    let program = vec![
        Instruction::ILdi { dst: 0, imm: 5 },
        Instruction::FLdi { dst: 0, imm: 314 },
        Instruction::QPrep { dst: 0, dist: DistId::Uniform },
        Instruction::QObserve { dst_h: 0, src_q: 0, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 },
    ];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("int[64] R0;"));
    assert!(output.contains("float[64] F0;"));
    assert!(output.contains("qubit[2] q0;"));
    assert!(output.contains("bit[2] H0;"));
}

#[test]
fn test_empty_program() {
    let program: Vec<Instruction> = vec![];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("OPENQASM 3.0;"));
}

#[test]
fn test_complex_ops_produce_paired_floats() {
    let program = vec![Instruction::ZAdd { dst: 0, lhs: 1, rhs: 2 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("Z0_re ="));
    assert!(output.contains("Z0_im ="));
    assert!(output.contains("float[64] Z0_re;"));
    assert!(output.contains("float[64] Z0_im;"));
}

#[test]
fn test_label_emitted_in_body() {
    let program = vec![Instruction::Label("START".into()), Instruction::ILdi { dst: 0, imm: 1 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("// @cqam.label START"));
}

#[test]
fn test_standalone_has_footer() {
    let program = vec![Instruction::ILdi { dst: 0, imm: 1 }];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    assert!(output.contains("// === End CQAM Generated QASM ==="));
}

#[test]
fn test_standalone_indirect_declarations() {
    let program = vec![
        Instruction::ILdx { dst: 0, addr_reg: 1 },
        Instruction::FStrx { src: 2, addr_reg: 3 },
        Instruction::ZLdx { dst: 4, addr_reg: 5 },
    ];
    let config = EmitConfig::standalone();
    let output = emit_qasm_program(&program, &config);
    // Should declare integer regs for addr_reg operands
    assert!(output.contains("int[64] R1;"));
    assert!(output.contains("int[64] R3;"));
    assert!(output.contains("int[64] R5;"));
    // Should declare data regs
    assert!(output.contains("int[64] R0;"));
    assert!(output.contains("float[64] F2;"));
    assert!(output.contains("float[64] Z4_re;"));
    assert!(output.contains("float[64] Z4_im;"));
    // Should declare CMEM
    assert!(output.contains("CMEM"));
    // Body should contain pragma comments for indirect memory access
    assert!(output.contains("@cqam.ldx"));
    assert!(output.contains("@cqam.strx"));
}

#[test]
fn test_fragment_no_footer() {
    let program = vec![Instruction::ILdi { dst: 0, imm: 1 }];
    let config = EmitConfig::fragment();
    let output = emit_qasm_program(&program, &config);
    assert!(!output.contains("End CQAM"));
}

/// The scan declares what the VM reads: the mask register of qhadm, qflip
/// and qphase, qpreps' Z registers, and no context register for a sample
/// observe; and it sees CMEM read by qcustom, qmixed, qprepsm and expect.
#[test]
fn test_scan_follows_instruction_registers() {
    let used = scan_registers(&[
        Instruction::QHadM { dst: 0, src: 0, mask_reg: 5 },
        Instruction::QFlip { dst: 0, src: 0, mask_reg: 6 },
        Instruction::QPhase { dst: 0, src: 0, mask_reg: 7 },
        Instruction::QPreps { dst: 1, z_start: 2, count: 2 },
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Sample, ctx0: 9, ctx1: 10 },
    ]);
    assert_eq!(used.int_regs.iter().copied().collect::<Vec<_>>(), [5, 6, 7]);
    assert_eq!(used.complex_regs.iter().copied().collect::<Vec<_>>(), [2, 3, 4, 5]);
    assert!(!used.uses_cmem);

    for instr in [
        Instruction::QCustom { dst: 0, src: 0, base_addr_reg: 1, dim_reg: 2 },
        Instruction::QMixed { dst: 0, base_addr_reg: 1, count_reg: 2 },
        Instruction::QPrepsm { dst: 0, r_base: 1, r_count: 2 },
        Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Expect },
    ] {
        assert!(scan_registers(std::slice::from_ref(&instr)).uses_cmem, "{instr:?}");
    }
    let mean = Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Mean };
    assert!(!scan_registers(&[mean]).uses_cmem);
}

/// emit_qasm lists the instructions the QASM does not carry out, by index,
/// with a reason that starts with the mnemonic; the rest are not listed.
#[test]
fn test_emit_qasm_lists_what_it_does_not_implement() {
    use cqam_codegen::qasm::emit_qasm;
    let program = vec![
        Instruction::ILdi { dst: 0, imm: 3 },
        Instruction::ILdm { dst: 1, addr: 4 },
        Instruction::QPrep { dst: 0, dist: DistId::Zero },
        Instruction::QPrep { dst: 0, dist: DistId::Bell },
        Instruction::QCnot { dst: 0, src: 0, ctrl_qubit_reg: 0, tgt_qubit_reg: 1 },
        Instruction::QCnot { dst: 1, src: 0, ctrl_qubit_reg: 0, tgt_qubit_reg: 1 },
        Instruction::Jif { pred: 0, target: "end".into() },
        Instruction::Label("end".into()),
        Instruction::QObserve { dst_h: 0, src_q: 0, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 },
        Instruction::Halt,
    ];
    let parsed = ParsedProgram { instructions: program.clone(), ..Default::default() };
    let three = EmitConfig { qubits: Some(3), ..EmitConfig::fragment() };
    let emitted = emit_qasm(&parsed, &three);
    let listed: Vec<(usize, &str)> = emitted
        .unsupported
        .iter()
        .map(|u| (u.index, u.reason.split(':').next().unwrap()))
        .collect();
    assert_eq!(listed, [(1, "ildm"), (5, "qcnot"), (6, "jif")]);
    assert!(emitted.unsupported[1].reason.contains("moves the state"), "{:?}", emitted.unsupported);
    assert_eq!(emitted.qasm, emit_qasm_program(&program, &three));
}

/// Every instruction whose QASM is only comments is listed as unsupported:
/// the table and the emitter agree, opcode by opcode.
#[test]
fn test_comment_only_instructions_are_listed() {
    use cqam_codegen::qasm::emit_qasm;
    for config in [EmitConfig::standalone(), EmitConfig::fragment()] {
        for &(code, name) in cqam_core::opcode::OPCODES {
            let instr = cqam_core::opcode::decode(u32::from(code) << 24).unwrap();
            if matches!(instr, Instruction::Nop | Instruction::Label(_) | Instruction::Halt) {
                continue;
            }
            let code_lines = instr
                .to_qasm(&config)
                .into_iter()
                .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with("//"))
                .count();
            let parsed = ParsedProgram { instructions: vec![instr.clone()], ..Default::default() };
            let listed = !emit_qasm(&parsed, &config).unsupported.is_empty();
            assert!(code_lines > 0 || listed, "{name}: only comments, not listed");
        }
    }
}

/// Quantum and hybrid registers are as wide as the `#! qubits` pragma says,
/// or 2 qubits, the VM's default, without one; the configuration overrides
/// both. Kernel circuits are sized to match.
#[test]
fn test_registers_have_the_pragma_qubit_count() {
    use cqam_codegen::qasm::emit_qasm;
    let source = |pragma: &str| {
        format!("{pragma}qprep q0, zero\nqkernel qfft, q0, q0, r0, r0\nqobserve h0, q0\n")
    };
    let config = EmitConfig::standalone();

    let five = emit_qasm(&parse_program(&source("#! qubits 5\n")).unwrap(), &config);
    assert!(
        five.qasm.contains("qubit[5] q0;") && five.qasm.contains("bit[5] H0;"),
        "{}",
        five.qasm
    );
    assert!(!five.qasm.contains("[16]"), "{}", five.qasm);
    assert!(five.qasm.contains("swap q0[1], q0[3];"), "{}", five.qasm);
    assert!(five.unsupported.is_empty(), "{:?}", five.unsupported);

    let default = emit_qasm(&parse_program(&source("")).unwrap(), &config);
    assert!(default.qasm.contains("qubit[2] q0;") && default.qasm.contains("bit[2] H0;"));

    let three = EmitConfig { qubits: Some(3), ..config };
    let three = emit_qasm(&parse_program(&source("#! qubits 4\n")).unwrap(), &three);
    assert!(three.qasm.contains("qubit[3] q0;") && three.qasm.contains("swap q0[0], q0[2];"));
}

/// zmul and zdiv compute through temporaries, which may not be declared
/// twice: a program with several declares each once, before the body.
#[test]
fn test_complex_temporaries_are_declared_once() {
    let source = "zmul z0, z0, z1\nzmul z2, z0, z1\nzdiv z1, z1, z2\n";
    let program = parse_program(source).unwrap().instructions;
    let output = emit_qasm_program(&program, &EmitConfig::standalone());
    let body = output.find("=== Program Body ===").unwrap();
    for temp in ["_tmp_re", "_tmp_im", "_denom"] {
        let declaration = format!("float[64] {temp};");
        assert_eq!(output.matches(&declaration).count(), 1, "{output}");
        assert!(output.find(&declaration).unwrap() < body, "{output}");
    }
    assert_eq!(output.matches("float[64] _").count(), 3, "{output}");
    assert!(output.contains("_tmp_re = Z0_re * Z1_re - Z0_im * Z1_im;"), "{output}");
}

/// A gate on qubits that registers name is a call of its subroutine; qmeas
/// casts the measured bit to the integer register.
#[test]
fn test_indexed_gates_are_calls() {
    let config = fragment_config();
    let cases = [
        (
            Instruction::QCnot { dst: 1, src: 1, ctrl_qubit_reg: 2, tgt_qubit_reg: 3 },
            "cx_at(q1, R2, R3);",
        ),
        (
            Instruction::QCz { dst: 1, src: 1, ctrl_qubit_reg: 2, tgt_qubit_reg: 3 },
            "cz_at(q1, R2, R3);",
        ),
        (
            Instruction::QSwap { dst: 1, src: 1, qubit_a_reg: 2, qubit_b_reg: 3 },
            "swap_at(q1, R2, R3);",
        ),
        (
            Instruction::QRot { dst: 0, src: 0, qubit_reg: 4, axis: RotAxis::Y, angle_freg: 5 },
            "ry_at(q0, R4, F5);",
        ),
        (Instruction::QReset { dst: 2, src: 2, qubit_reg: 1 }, "reset_at(q2, R1);"),
        (
            Instruction::QMeas { dst_r: 7, src_q: 2, qubit_reg: 1 },
            "R7 = int[64](measure_at(q2, R1));",
        ),
        (
            Instruction::QMeasP { dst_r: 7, src_q: 2, mask_reg: 1 },
            "R7 = int[64](measure_parity(q2, R1));",
        ),
        (Instruction::QFrame { src_q: 1, x_reg: 4, z_reg: 5 }, "pauli_frame(q1, R4, R5);"),
        (Instruction::QHadM { dst: 0, src: 0, mask_reg: 6 }, "h_mask(q0, R6);"),
        (Instruction::QFlip { dst: 0, src: 0, mask_reg: 6 }, "x_mask(q0, R6);"),
        (Instruction::QPhase { dst: 0, src: 0, mask_reg: 6 }, "z_mask(q0, R6);"),
    ];
    for (instr, line) in cases {
        assert_eq!(instr.to_qasm(&config), [line]);
    }
}

/// Each subroutine compares its registers with every valid constant index:
/// two distinct qubits for two-qubit gates, one bit of the mask per qubit.
/// An index the VM refuses, out of range or the same qubit twice, ends the
/// program, as it stops the VM; a mask the VM accepts whatever its bits.
/// A standalone program defines each once; a fragment defines none.
#[test]
fn test_gate_subroutines() {
    use cqam_codegen::qasm::emit_gate_definitions;
    let program = parse_program(
        "qcnot q0, q0, r0, r1\nqcnot q1, q1, r1, r0\nqmeas r2, q0, r0\nqflip q0, q0, r3\n",
    )
    .unwrap()
    .instructions;
    let config = EmitConfig { qubits: Some(3), ..EmitConfig::standalone() };
    let definitions = emit_gate_definitions(&program, &config);
    let mut cx_cases = Vec::new();
    for a in 0..3 {
        for b in (0..3).filter(|&b| b != a) {
            cx_cases.push(format!("    if (a == {a} && b == {b}) {{ cx q[{a}], q[{b}]; }}"));
        }
    }
    let expected_cx = format!(
        "def cx_at(qubit[3] q, int[64] a, int[64] b) {{\n{}\n{}\n}}",
        "    if (a < 0 || a >= 3 || b < 0 || b >= 3 || a == b) { end; }",
        cx_cases.join("\n")
    );
    assert!(definitions.contains(&expected_cx), "{definitions}");
    assert_eq!(definitions.matches("def cx_at").count(), 1);
    assert!(definitions.contains(
        "def measure_at(qubit[3] q, int[64] i) -> bit {\n    if (i < 0 || i >= 3) { end; }\n    bit b;\n    if (i == 0) { b = measure q[0]; }"
    ));
    let x_mask = &definitions[definitions.find("def x_mask").unwrap()..];
    assert!(!x_mask.contains("end;"), "{x_mask}");
    assert!(definitions.contains("    if (((m >> 2) & 1) == 1) { x q[2]; }\n}"), "{definitions}");
    assert!(!definitions.contains("cz_at") && !definitions.contains("h_mask"));
    assert_eq!(emit_gate_definitions(&program, &EmitConfig::fragment()), "");
}

/// A Pauli frame's corrections are applied at once: the same results, as
/// the frame stands for them. A mask past the register ends the program,
/// as it stops the VM.
#[test]
fn test_pauli_frame_subroutine() {
    use cqam_codegen::qasm::emit_gate_definitions;
    let program = parse_program("qframe q0, r1, r2\n").unwrap().instructions;
    let config = EmitConfig { qubits: Some(2), ..EmitConfig::standalone() };
    let expected = "\
def pauli_frame(qubit[2] q, int[64] x, int[64] z) {
    if (x < 0 || x >= 4 || z < 0 || z >= 4) { end; }
    if (((z >> 0) & 1) == 1) { z q[0]; }
    if (((x >> 0) & 1) == 1) { x q[0]; }
    if (((z >> 1) & 1) == 1) { z q[1]; }
    if (((x >> 1) & 1) == 1) { x q[1]; }
}";
    let definitions = emit_gate_definitions(&program, &config);
    assert!(definitions.contains(expected), "{definitions}");
}

/// A parity is measured as on a device without native parity measurement:
/// a CNOT ladder onto the highest selected qubit, its measurement, and the
/// ladder again. A mask selecting nothing, or a qubit past the register,
/// ends the program, as it stops the VM.
#[test]
fn test_parity_subroutine() {
    use cqam_codegen::qasm::emit_gate_definitions;
    let program = parse_program("qmeasp r2, q0, r0\n").unwrap().instructions;
    let config = EmitConfig { qubits: Some(3), ..EmitConfig::standalone() };
    let expected = "\
def measure_parity(qubit[3] q, int[64] m) -> bit {
    if (m <= 0 || m >= 8) { end; }
    bit b;
    if ((m >> 0) == 1) { b = measure q[0]; }
    if ((m >> 1) == 1) {
        if (((m >> 0) & 1) == 1) { cx q[0], q[1]; }
        b = measure q[1];
        if (((m >> 0) & 1) == 1) { cx q[0], q[1]; }
    }
    if ((m >> 2) == 1) {
        if (((m >> 0) & 1) == 1) { cx q[0], q[2]; }
        if (((m >> 1) & 1) == 1) { cx q[1], q[2]; }
        b = measure q[2];
        if (((m >> 0) & 1) == 1) { cx q[0], q[2]; }
        if (((m >> 1) & 1) == 1) { cx q[1], q[2]; }
    }
    return b;
}";
    let definitions = emit_gate_definitions(&program, &config);
    assert!(definitions.contains(expected), "{definitions}");
}

/// No example's QASM indexes a register with anything but a constant, which
/// is all OpenQASM 3 requires implementations to accept, and none assigns a
/// measurement to an integer without a cast.
#[test]
fn test_examples_index_qubits_with_constants() {
    use cqam_codegen::qasm::emit_qasm;
    let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let mut files = Vec::new();
    let mut dirs = vec![examples];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "cqam") {
                files.push(path);
            }
        }
    }
    assert!(files.len() >= 40, "{} examples", files.len());
    for path in files {
        let parsed = parse_program(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for config in [EmitConfig::standalone(), EmitConfig::fragment()] {
            let qasm = emit_qasm(&parsed, &config).qasm;
            for line in qasm.lines() {
                let code = line.split("//").next().unwrap();
                for (at, _) in code.match_indices('[') {
                    let next = code[at + 1..].chars().next();
                    assert!(next.is_some_and(|c| c.is_ascii_digit()), "{}: {line}", path.display());
                }
                assert!(
                    !code.contains("= measure q")
                        || code.trim_start().starts_with('H')
                        || code.contains("b = measure"),
                    "{}: {line}",
                    path.display()
                );
            }
        }
    }
}

/// fatan2 is atan2(F[lhs], F[rhs]) by quadrant, through one-argument
/// arctan, the only one QASM has.
#[test]
fn test_fatan2_uses_one_argument_arctan() {
    let instr = Instruction::FAtan2 { dst: 0, lhs: 1, rhs: 2 };
    assert_eq!(
        instr.to_qasm(&fragment_config()),
        [
            "if (F2 > 0.0) { F0 = arctan(F1 / F2); }",
            "else if (F2 < 0.0 && F1 >= 0.0) { F0 = arctan(F1 / F2) + pi; }",
            "else if (F2 < 0.0) { F0 = arctan(F1 / F2) - pi; }",
            "else if (F1 > 0.0) { F0 = pi / 2.0; }",
            "else if (F1 < 0.0) { F0 = -pi / 2.0; }",
            "else { F0 = 0.0; }",
        ]
    );
    // The same branches, in Rust, are atan2 at points in every quadrant
    // and on the axes.
    let by_quadrant = |y: f64, x: f64| {
        use std::f64::consts::PI;
        if x > 0.0 {
            (y / x).atan()
        } else if x < 0.0 && y >= 0.0 {
            (y / x).atan() + PI
        } else if x < 0.0 {
            (y / x).atan() - PI
        } else if y > 0.0 {
            PI / 2.0
        } else if y < 0.0 {
            -PI / 2.0
        } else {
            0.0
        }
    };
    for y in [-2.5, -1.0, 0.0, 0.5, 3.0] {
        for x in [-4.0, -0.5, 0.0, 1.0, 2.0] {
            assert!((by_quadrant(y, x) - f64::atan2(y, x)).abs() < 1e-12, "atan2({y}, {x})");
        }
    }
}

/// Each row of reference/qasm.md §4 whose first cell is a CQAM instruction
/// names QASM the emitter writes: the first code span of its second cell
/// is in the instruction's fragment output.
#[test]
fn test_reference_tables_match_the_emitter() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../reference/qasm.md");
    let reference = std::fs::read_to_string(path).unwrap();
    let start = reference.find("## 4. Instruction Translation").unwrap();
    let end = reference.find("## 5. Kernel Circuits").unwrap();
    // A table cell escapes `|` as `\|`.
    let span = |cell: &str| cell.split('`').nth(1).map(|code| code.replace("\\|", "|"));
    let mut checked = 0;
    for row in reference[start..end].lines().filter(|line| line.starts_with("| `")) {
        let cells: Vec<&str> = row.split(" | ").collect();
        let (Some(source), Some(qasm)) = (span(cells[0]), span(cells[1])) else {
            continue;
        };
        let program = parse_program(&format!("{source}\n"))
            .unwrap_or_else(|e| panic!("{row}: {e}"))
            .instructions;
        let output = emit_qasm_program(&program, &fragment_config());
        assert!(output.contains(&qasm), "{row}\nwrites:\n{output}");
        checked += 1;
    }
    assert!(checked >= 60, "{checked} rows");
}
