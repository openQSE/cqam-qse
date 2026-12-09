//! Tests for the `Instruction` enum, its named constant sub-modules,
//! and the helper name-lookup functions.

use cqam_core::instruction::*;

#[test]
fn test_iadd_debug_format() {
    let instr = Instruction::IAdd { dst: 3, lhs: 1, rhs: 2 };
    assert_eq!(format!("{:?}", instr), "IAdd { dst: 3, lhs: 1, rhs: 2 }");
}

#[test]
fn test_ildi_construction() {
    let instr = Instruction::ILdi { dst: 0, imm: -42 };
    assert_eq!(instr, Instruction::ILdi { dst: 0, imm: -42 });
}

#[test]
fn test_instruction_clone_and_eq() {
    let instr = Instruction::QKernel {
        dst: 1,
        src: 0,
        kernel: KernelId::Entangle,
        ctx0: 2,
        ctx1: 3,
        ctx2: None,
    };
    let cloned = instr.clone();
    assert_eq!(instr, cloned);
}

#[test]
fn test_label_variant() {
    let label = Instruction::Label("LOOP".to_string());
    assert!(matches!(label, Instruction::Label(ref s) if s == "LOOP"));
}

#[test]
fn test_nop_variant() {
    let nop = Instruction::Nop;
    assert_eq!(nop, Instruction::Nop);
}

#[test]
fn test_all_integer_arithmetic_variants() {
    let _add = Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 };
    let _sub = Instruction::ISub { dst: 0, lhs: 1, rhs: 2 };
    let _mul = Instruction::IMul { dst: 0, lhs: 1, rhs: 2 };
    let _div = Instruction::IDiv { dst: 0, lhs: 1, rhs: 2 };
    let _modv = Instruction::IMod { dst: 0, lhs: 1, rhs: 2 };
}

#[test]
fn test_all_integer_bitwise_variants() {
    let _and = Instruction::IAnd { dst: 0, lhs: 1, rhs: 2 };
    let _or = Instruction::IOr { dst: 0, lhs: 1, rhs: 2 };
    let _xor = Instruction::IXor { dst: 0, lhs: 1, rhs: 2 };
    let _not = Instruction::INot { dst: 0, src: 1 };
    let _shl = Instruction::IShl { dst: 0, src: 1, amt: 4 };
    let _shr = Instruction::IShr { dst: 0, src: 1, amt: 4 };
}

#[test]
fn test_all_integer_memory_variants() {
    let _ldi = Instruction::ILdi { dst: 0, imm: 42 };
    let _ldm = Instruction::ILdm { dst: 0, addr: 1000 };
    let _str = Instruction::IStr { src: 0, addr: 1000 };
}

#[test]
fn test_all_integer_comparison_variants() {
    let _eq = Instruction::IEq { dst: 0, lhs: 1, rhs: 2 };
    let _lt = Instruction::ILt { dst: 0, lhs: 1, rhs: 2 };
    let _gt = Instruction::IGt { dst: 0, lhs: 1, rhs: 2 };
}

#[test]
fn test_all_float_variants() {
    let _add = Instruction::FAdd { dst: 0, lhs: 1, rhs: 2 };
    let _sub = Instruction::FSub { dst: 0, lhs: 1, rhs: 2 };
    let _mul = Instruction::FMul { dst: 0, lhs: 1, rhs: 2 };
    let _div = Instruction::FDiv { dst: 0, lhs: 1, rhs: 2 };
    let _ldi = Instruction::FLdi { dst: 0, imm: 314 };
    let _ldm = Instruction::FLdm { dst: 0, addr: 100 };
    let _str = Instruction::FStr { src: 0, addr: 100 };
    let _eq = Instruction::FEq { dst: 0, lhs: 1, rhs: 2 };
    let _lt = Instruction::FLt { dst: 0, lhs: 1, rhs: 2 };
    let _gt = Instruction::FGt { dst: 0, lhs: 1, rhs: 2 };
}

#[test]
fn test_all_complex_variants() {
    let _add = Instruction::ZAdd { dst: 0, lhs: 1, rhs: 2 };
    let _sub = Instruction::ZSub { dst: 0, lhs: 1, rhs: 2 };
    let _mul = Instruction::ZMul { dst: 0, lhs: 1, rhs: 2 };
    let _div = Instruction::ZDiv { dst: 0, lhs: 1, rhs: 2 };
    let _ldi = Instruction::ZLdi { dst: 0, imm_re: 1, imm_im: -1 };
    let _ldm = Instruction::ZLdm { dst: 0, addr: 200 };
    let _str = Instruction::ZStr { src: 0, addr: 200 };
}

#[test]
fn test_all_conversion_variants() {
    let _if_ = Instruction::CvtIF { dst_f: 0, src_i: 1 };
    let _fi = Instruction::CvtFI { dst_i: 0, src_f: 1 };
    let _fz = Instruction::CvtFZ { dst_z: 0, src_f: 1 };
    let _zf = Instruction::CvtZF { dst_f: 0, src_z: 1 };
}

#[test]
fn test_iqcfg_variant() {
    let cfg = Instruction::IQCfg { dst: 5 };
    match cfg {
        Instruction::IQCfg { dst } => assert_eq!(dst, 5),
        _ => panic!("Expected IQCfg variant"),
    }
}

#[test]
fn test_all_control_flow_variants() {
    let _jmp = Instruction::Jmp { target: "END".into() };
    let _jif = Instruction::Jif { pred: 0, target: "THEN".into() };
    let _call = Instruction::Call { target: "FUNC".into() };
    let _ret = Instruction::Ret;
    let _halt = Instruction::Halt;
}

#[test]
fn test_all_quantum_variants() {
    let _prep = Instruction::QPrep { dst: 0, dist: DistId::Uniform };
    let _kernel = Instruction::QKernel {
        dst: 1,
        src: 0,
        kernel: KernelId::Entangle,
        ctx0: 2,
        ctx1: 3,
        ctx2: None,
    };
    let _observe =
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 };
    let _load = Instruction::QLoad { dst_q: 2, addr: 10 };
    let _store = Instruction::QStore { src_q: 2, addr: 10 };
}

#[test]
fn test_all_hybrid_variants() {
    let _fork = Instruction::HFork;
    let _merge = Instruction::HMerge;
    let _cexec = Instruction::JmpF { flag: FlagId::Qf, target: "THEN".into() };
    let _reduce = Instruction::HReduce { src: 0, dst: 1, func: ReduceFn::Round };
}

#[test]
fn test_qobserve_replaces_qmeas() {
    // QObserve is the sole measurement instruction.
    let observe =
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 };
    assert!(matches!(
        observe,
        Instruction::QObserve { dst_h: 0, src_q: 1, mode: ObserveMode::Dist, ctx0: 0, ctx1: 0 }
    ));
}

#[test]
fn test_dist_name_lookup() {
    assert_eq!(DistId::Uniform.name(), "uniform");
    assert_eq!(DistId::Zero.name(), "zero");
    assert_eq!(DistId::Bell.name(), "bell");
    assert_eq!(DistId::Ghz.name(), "ghz");
}

#[test]
fn test_kernel_name_lookup() {
    assert_eq!(KernelId::Init.name(), "init");
    assert_eq!(KernelId::Entangle.name(), "entangle");
    assert_eq!(KernelId::Fourier.name(), "fourier");
    assert_eq!(KernelId::Diffuse.name(), "diffuse");
    assert_eq!(KernelId::GroverIter.name(), "grover_iter");
}

#[test]
fn test_flag_name_lookup() {
    assert_eq!(FlagId::Zf.mnemonic(), "ZF");
    assert_eq!(FlagId::Nf.mnemonic(), "NF");
    assert_eq!(FlagId::Of.mnemonic(), "OF");
    assert_eq!(FlagId::Pf.mnemonic(), "PF");
    assert_eq!(FlagId::Qf.mnemonic(), "QF");
    assert_eq!(FlagId::Sf.mnemonic(), "SF");
    assert_eq!(FlagId::Ef.mnemonic(), "EF");
    assert_eq!(FlagId::Hf.mnemonic(), "HF");
}

#[test]
fn test_reduce_fn_name_lookup() {
    assert_eq!(ReduceFn::Round.name(), "round");
    assert_eq!(ReduceFn::Floor.name(), "floor");
    assert_eq!(ReduceFn::Ceil.name(), "ceil");
    assert_eq!(ReduceFn::Trunc.name(), "trunc");
    assert_eq!(ReduceFn::Abs.name(), "abs");
    assert_eq!(ReduceFn::Negate.name(), "negate");
    assert_eq!(ReduceFn::Magnitude.name(), "magnitude");
    assert_eq!(ReduceFn::Phase.name(), "phase");
    assert_eq!(ReduceFn::Real.name(), "real");
    assert_eq!(ReduceFn::Imag.name(), "imag");
    assert_eq!(ReduceFn::Mean.name(), "mean");
    assert_eq!(ReduceFn::Mode.name(), "mode");
    assert_eq!(ReduceFn::Argmax.name(), "argmax");
    assert_eq!(ReduceFn::Variance.name(), "variance");
}

#[test]
fn test_float_comparison_variants() {
    // FEq/FLt/FGt dst is an integer register index (result is boolean as i64)
    let feq = Instruction::FEq { dst: 5, lhs: 0, rhs: 1 };
    assert!(matches!(feq, Instruction::FEq { dst: 5, .. }));
}

#[test]
fn test_complex_instruction_variants() {
    let zldi = Instruction::ZLdi { dst: 0, imm_re: 1, imm_im: -1 };
    assert!(matches!(zldi, Instruction::ZLdi { dst: 0, imm_re: 1, imm_im: -1 }));
}

#[test]
fn test_qload_qstore_variants() {
    let qload = Instruction::QLoad { dst_q: 2, addr: 10 };
    let qstore = Instruction::QStore { src_q: 2, addr: 10 };
    assert!(matches!(qload, Instruction::QLoad { dst_q: 2, addr: 10 }));
    assert!(matches!(qstore, Instruction::QStore { src_q: 2, addr: 10 }));
}

#[test]
fn test_dist_id_constants() {
    assert_eq!(u8::from(DistId::Zero), 0);
    assert_eq!(u8::from(DistId::Uniform), 1);
    assert_eq!(u8::from(DistId::Bell), 2);
    assert_eq!(u8::from(DistId::Ghz), 3);
}

#[test]
fn test_kernel_id_constants() {
    assert_eq!(u8::from(KernelId::Init), 0);
    assert_eq!(u8::from(KernelId::Entangle), 1);
    assert_eq!(u8::from(KernelId::Fourier), 2);
    assert_eq!(u8::from(KernelId::Diffuse), 3);
    assert_eq!(u8::from(KernelId::GroverIter), 4);
}

#[test]
fn test_flag_id_constants() {
    assert_eq!(u8::from(FlagId::Zf), 0);
    assert_eq!(u8::from(FlagId::Nf), 1);
    assert_eq!(u8::from(FlagId::Of), 2);
    assert_eq!(u8::from(FlagId::Pf), 3);
    assert_eq!(u8::from(FlagId::Qf), 4);
    assert_eq!(u8::from(FlagId::Sf), 5);
    assert_eq!(u8::from(FlagId::Ef), 6);
    assert_eq!(u8::from(FlagId::Hf), 7);
}

#[test]
fn test_reduce_fn_constants() {
    assert_eq!(u8::from(ReduceFn::Round), 0);
    assert_eq!(u8::from(ReduceFn::Floor), 1);
    assert_eq!(u8::from(ReduceFn::Ceil), 2);
    assert_eq!(u8::from(ReduceFn::Trunc), 3);
    assert_eq!(u8::from(ReduceFn::Abs), 4);
    assert_eq!(u8::from(ReduceFn::Negate), 5);
    assert_eq!(u8::from(ReduceFn::Magnitude), 6);
    assert_eq!(u8::from(ReduceFn::Phase), 7);
    assert_eq!(u8::from(ReduceFn::Real), 8);
    assert_eq!(u8::from(ReduceFn::Imag), 9);
    assert_eq!(u8::from(ReduceFn::Mean), 10);
    assert_eq!(u8::from(ReduceFn::Mode), 11);
    assert_eq!(u8::from(ReduceFn::Argmax), 12);
    assert_eq!(u8::from(ReduceFn::Variance), 13);
}

#[test]
fn test_instruction_inequality() {
    let a = Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 };
    let b = Instruction::IAdd { dst: 0, lhs: 1, rhs: 3 };
    assert_ne!(a, b);
}

#[test]
fn test_instruction_different_variants_not_equal() {
    let a = Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 };
    let b = Instruction::ISub { dst: 0, lhs: 1, rhs: 2 };
    assert_ne!(a, b);
}

/// Class names are distinct and read back in any case; sample instructions
/// have the class the debugger's `break class` and the VM's atomic-section
/// rule rely on; and every class has an opcode.
#[test]
fn test_instruction_classes() {
    use cqam_core::instruction::InstrClass;
    use cqam_core::opcode::{OPCODES, decode};

    for class in InstrClass::ALL {
        assert_eq!(InstrClass::from_name(class.name()), Some(class));
        assert_eq!(InstrClass::from_name(&class.name().to_uppercase()), Some(class));
    }
    assert_eq!(InstrClass::from_name("unknown"), None);

    let samples = [
        (Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 }, InstrClass::Integer),
        (Instruction::FSqrt { dst: 0, src: 1 }, InstrClass::Float),
        (Instruction::ZMov { dst: 0, src: 1 }, InstrClass::Complex),
        (Instruction::CvtIF { dst_f: 0, src_i: 1 }, InstrClass::Conversion),
        (Instruction::ZLdx { dst: 0, addr_reg: 1 }, InstrClass::Memory),
        (Instruction::Jgt { target: "l".into() }, InstrClass::Branch),
        (Instruction::QXch { qa: 0, qb: 1 }, InstrClass::Quantum),
        (Instruction::QLoad { dst_q: 0, addr: 1 }, InstrClass::Quantum),
        (Instruction::JmpF { flag: FlagId::Zf, target: "l".into() }, InstrClass::Hybrid),
        (Instruction::Reti, InstrClass::Interrupt),
        (Instruction::Ecall { proc_id: ProcId::PrintInt }, InstrClass::Ecall),
        (Instruction::ITid { dst: 0 }, InstrClass::Config),
        (Instruction::Label("l".into()), InstrClass::Nop),
    ];
    for (instr, class) in samples {
        assert_eq!(instr.class(), class, "{instr:?}");
    }

    let used: Vec<InstrClass> =
        OPCODES.iter().map(|&(code, _)| decode((code as u32) << 24).unwrap().class()).collect();
    for class in InstrClass::ALL {
        assert!(used.contains(&class), "no opcode is {}", class.name());
    }
}

/// Instruction::registers lists register operands with their files, the
/// context registers a mode uses, ranges, and calling-convention registers.
#[test]
fn test_instruction_registers() {
    use cqam_core::register::RegFile::{F, H, Q, R, Z};
    let sorted = |instr: Instruction| {
        let mut regs = instr.registers();
        regs.sort_by_key(|&(file, index)| (file.prefix(), index));
        regs.dedup();
        regs
    };
    let observe = |mode| Instruction::QObserve { dst_h: 1, src_q: 2, mode, ctx0: 3, ctx1: 4 };

    assert_eq!(sorted(Instruction::IAdd { dst: 1, lhs: 2, rhs: 3 }), [(R, 1), (R, 2), (R, 3)]);
    assert_eq!(sorted(Instruction::FEq { dst: 1, lhs: 2, rhs: 3 }), [(F, 2), (F, 3), (R, 1)]);
    assert_eq!(sorted(Instruction::CvtFZ { dst_z: 4, src_f: 5 }), [(F, 5), (Z, 4)]);
    // prob reads R[ctx0]; dist and sample read no context register.
    assert_eq!(sorted(observe(ObserveMode::Prob)), [(H, 1), (Q, 2), (R, 3)]);
    assert_eq!(sorted(observe(ObserveMode::Dist)), [(H, 1), (Q, 2)]);
    assert_eq!(sorted(observe(ObserveMode::Sample)), [(H, 1), (Q, 2)]);
    assert_eq!(
        sorted(Instruction::QHadM { dst: 0, src: 1, mask_reg: 7 }),
        [(Q, 0), (Q, 1), (R, 7)]
    );
    // qpreps reads 2 * count Z registers from z_start.
    assert_eq!(
        sorted(Instruction::QPreps { dst: 0, z_start: 2, count: 3 }),
        [(Q, 0), (Z, 2), (Z, 3), (Z, 4), (Z, 5), (Z, 6), (Z, 7)]
    );
    assert_eq!(
        sorted(Instruction::QEncode { dst: 0, src_base: 1, count: 2, file_sel: FileSel::FFile }),
        [(F, 1), (F, 2), (Q, 0)]
    );
    // A run past index 255 stops there instead of overflowing.
    let wide = Instruction::QEncode { dst: 0, src_base: 250, count: 10, file_sel: FileSel::RFile };
    assert_eq!(sorted(wide).len(), 1 + 6);
    // EXPECT reads its CMEM base from R[dst] and writes F[dst].
    let expect = Instruction::HReduce { src: 1, dst: 2, func: ReduceFn::Expect };
    assert_eq!(sorted(expect), [(F, 2), (H, 1), (R, 2)]);
    let mean = Instruction::HReduce { src: 1, dst: 2, func: ReduceFn::Mean };
    assert_eq!(sorted(mean), [(F, 2), (H, 1)]);
    let hist = Instruction::Ecall { proc_id: ProcId::PrintHist };
    assert_eq!(sorted(hist), [(R, 0), (R, 1), (R, 2)]);
    assert!(Instruction::Halt.registers().is_empty());
}

/// Display writes lowercase assembly that parses back to the instruction:
/// keywords lowercased, label names and targets as they are.
#[test]
fn test_instruction_display() {
    let cases = [
        (Instruction::Nop, "nop"),
        (Instruction::IAdd { dst: 0, lhs: 1, rhs: 2 }, "iadd r0, r1, r2"),
        (Instruction::IInc { dst: 2, src: 2 }, "iinc r2, r2"),
        (Instruction::ZLdi { dst: 3, imm_re: 5, imm_im: -2 }, "zldi z3, 5, -2"),
        (Instruction::FEq { dst: 1, lhs: 2, rhs: 3 }, "feq r1, f2, f3"),
        (Instruction::Label("myLoop".into()), "myLoop:"),
        (Instruction::Label("Label".into()), "label: Label"),
        (Instruction::Jmp { target: "myLoop".into() }, "jmp myLoop"),
        (Instruction::Jif { pred: 3, target: "@7".into() }, "jif r3, @7"),
        (
            Instruction::QKernel {
                dst: 1,
                src: 0,
                kernel: KernelId::Fourier,
                ctx0: 3,
                ctx1: 4,
                ctx2: None,
            },
            "qkernel qfft, q1, q0, r3, r4",
        ),
        (
            Instruction::QRot { dst: 0, src: 0, qubit_reg: 4, axis: RotAxis::Y, angle_freg: 2 },
            "qrot q0, q0, r4, y, f2",
        ),
        (
            Instruction::QEncode { dst: 0, src_base: 3, count: 2, file_sel: FileSel::ZFile },
            "qencode q0, z3, 2, 2",
        ),
        (Instruction::HReduce { src: 1, dst: 3, func: ReduceFn::Argmax }, "hreduce argmx, h1, r3"),
        (Instruction::HReduce { src: 1, dst: 3, func: ReduceFn::ConjZ }, "hreduce conjz, h1, z3"),
        (Instruction::JmpF { flag: FlagId::Zf, target: "done".into() }, "jmpf zf, done"),
        (Instruction::Ecall { proc_id: ProcId::PrintInt }, "ecall print_int"),
        (
            Instruction::SetIV { trap_id: TrapId::Arithmetic, target: "h".into() },
            "setiv arithmetic, h",
        ),
    ];
    for (instr, text) in cases {
        assert_eq!(instr.to_string(), text);
        assert_eq!(cqam_core::parser::parse_instruction(text).unwrap(), instr, "{text}");
    }

    // qobserve's short forms appear only when the context registers they
    // leave out are 0; any other value is written.
    let observe = |mode, ctx0, ctx1| Instruction::QObserve { dst_h: 7, src_q: 1, mode, ctx0, ctx1 };
    assert_eq!(observe(ObserveMode::Dist, 0, 0).to_string(), "qobserve h7, q1");
    assert_eq!(observe(ObserveMode::Sample, 0, 0).to_string(), "qobserve h7, q1, sample");
    assert_eq!(observe(ObserveMode::Prob, 4, 0).to_string(), "qobserve h7, q1, 1, r4");
    assert_eq!(observe(ObserveMode::Prob, 0, 1).to_string(), "qobserve h7, q1, 1, r0, r1");
    for mode in [ObserveMode::Dist, ObserveMode::Prob, ObserveMode::Sample] {
        for (ctx0, ctx1) in [(0, 0), (3, 0), (0, 5), (15, 15)] {
            let instr = observe(mode, ctx0, ctx1);
            let text = instr.to_string();
            assert_eq!(cqam_core::parser::parse_instruction(&text).unwrap(), instr, "{text}");
        }
    }
}
