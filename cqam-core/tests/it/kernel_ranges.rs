//! `qkernel diag` and `qkernel perm` with a range: a sixth operand, the
//! register holding the first qubit their table acts on, `R[ctx1]` then the
//! table's size. Parsing, display, the binary encoding and the decoding of
//! the kernel's parameters.

use std::collections::HashMap;

use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, KernelId};
use cqam_core::kernel_spec::{KernelSpec, table_range};
use cqam_core::opcode::{decode, encode};
use cqam_core::parser::parse_instruction;
use cqam_core::quantum_backend::KernelParams;

fn ranged(kernel: KernelId, ctx2: u8) -> Instruction {
    Instruction::QKernel { dst: 1, src: 0, kernel, ctx0: 2, ctx1: 3, ctx2: Some(ctx2) }
}

#[test]
fn diag_and_perm_take_a_sixth_operand() {
    for (text, kernel) in [
        ("qkernel diag, q1, q0, r2, r3, r4", KernelId::DiagonalUnitary),
        ("QKERNEL PERM, Q1, Q0, R2, R3, R15", KernelId::Permutation),
    ] {
        let instr = parse_instruction(text).unwrap();
        let ctx2 = if kernel == KernelId::Permutation { 15 } else { 4 };
        assert_eq!(instr, ranged(kernel, ctx2), "{text}");
        // Display gives back the text, which parses to the same instruction.
        assert_eq!(parse_instruction(&instr.to_string()).unwrap(), instr);
    }
    // Without it, as before.
    let whole = parse_instruction("qkernel diag, q1, q0, r2, r3").unwrap();
    assert!(matches!(whole, Instruction::QKernel { ctx2: None, .. }));
    assert_eq!(whole.to_string(), "qkernel diag, q1, q0, r2, r3");
}

#[test]
fn only_diag_and_perm_take_a_range() {
    for text in [
        "qkernel qfft, q1, q0, r2, r3, r4",
        "qkernel ctlu, q1, q0, r2, r3, r4",
        "qkernel grov, q1, q0, r2, r3, r4",
        "qkernelf diag, q1, q0, f2, f3, f4",
        "qkernelz perm, q1, q0, z2, z3, z4",
        "qkernel diag, q1, q0, r2, r3, r4, r5",
        "qkernel diag, q1, q0, r2, r3, f4",
    ] {
        assert!(
            matches!(parse_instruction(text), Err(CqamError::ParseError { .. })),
            "{text} parsed"
        );
    }
    let err = parse_instruction("qkernel qfft, q1, q0, r2, r3, r4").unwrap_err();
    assert!(err.to_string().contains("only diag and perm"), "{err}");
}

#[test]
fn the_range_round_trips_through_the_binary_encoding() {
    let labels = HashMap::new();
    for kernel in [KernelId::DiagonalUnitary, KernelId::Permutation] {
        for ctx2 in [0, 7, 15] {
            let instr = ranged(kernel, ctx2);
            let word = encode(&instr, &labels).unwrap();
            // The spare bits: bit 4 marks the range, bits 3..0 its register.
            assert_eq!(word & 0x1F, 0x10 | u32::from(ctx2));
            assert_eq!(decode(word).unwrap(), instr);
            // Without the range the spare bits stay clear.
            let whole =
                Instruction::QKernel { dst: 1, src: 0, kernel, ctx0: 2, ctx1: 3, ctx2: None };
            let plain = encode(&whole, &labels).unwrap();
            assert_eq!(plain, word & !0x1F);
            assert_eq!(decode(plain).unwrap(), whole);
        }
    }
}

#[test]
fn a_range_on_another_kernel_does_not_encode_or_decode() {
    let labels = HashMap::new();
    let qfft = ranged(KernelId::Fourier, 4);
    assert!(encode(&qfft, &labels).is_err());
    // A word with the range bit set on qfft is refused, and so is a
    // register in the spare bits without the range bit.
    let mut whole = qfft.clone();
    if let Instruction::QKernel { ctx2, .. } = &mut whole {
        *ctx2 = None;
    }
    let word = encode(&whole, &labels).unwrap();
    assert!(decode(word | 0x14).is_err());
    let diag = ranged(KernelId::DiagonalUnitary, 4);
    let word = encode(&diag, &labels).unwrap();
    assert!(decode(word & !0x10).is_err());
    // qkernelf and qkernelz keep the spare bits reserved.
    let qkernelf = Instruction::QKernelF {
        dst: 1,
        src: 0,
        kernel: KernelId::DiagonalUnitary,
        fctx0: 2,
        fctx1: 3,
    };
    let word = encode(&qkernelf, &labels).unwrap();
    assert!(decode(word | 0x14).is_err());
}

fn int(param0: i64, param1: i64, param2: Option<i64>, cmem_data: Vec<i64>) -> KernelParams {
    KernelParams::Int { param0, param1, param2, cmem_data }
}

fn bits(z: C64) -> [i64; 2] {
    [z.0.to_bits() as i64, z.1.to_bits() as i64]
}

#[test]
fn a_ranged_table_decodes_to_its_qubits() {
    let d = [C64::ONE, C64(0.0, 1.0), C64(-1.0, 0.0), C64(0.0, -1.0)];
    let data: Vec<i64> = d.iter().flat_map(|&z| bits(z)).collect();
    let spec = KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 4, Some(1), data.clone()), 3)
        .unwrap();
    assert_eq!(spec, KernelSpec::DiagonalUnitary { first: 1, diagonal: d.to_vec() });
    let spec = KernelSpec::decode(
        KernelId::Permutation,
        &int(0, 8, Some(2), vec![1, 2, 3, 0, 5, 6, 7, 4]),
        5,
    )
    .unwrap();
    assert_eq!(spec, KernelSpec::Permutation { first: 2, table: vec![1, 2, 3, 0, 5, 6, 7, 4] });
    // A range over the whole register is the table without one.
    let whole = KernelSpec::decode(KernelId::Permutation, &int(0, 0, None, vec![3, 2, 1, 0]), 2);
    let ranged =
        KernelSpec::decode(KernelId::Permutation, &int(0, 4, Some(0), vec![3, 2, 1, 0]), 2);
    assert_eq!(whole.unwrap(), ranged.unwrap());
    let whole = KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 4, None, data.clone()), 2);
    let ranged = KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 4, Some(0), data), 2);
    assert_eq!(whole.unwrap(), ranged.unwrap());
}

#[test]
fn a_range_must_be_a_power_of_two_inside_the_register() {
    assert_eq!(table_range(KernelId::Permutation, 8, 2, 5).unwrap(), (2, 3));
    assert_eq!(table_range(KernelId::DiagonalUnitary, 2, 4, 5).unwrap(), (4, 1));
    assert_eq!(table_range(KernelId::DiagonalUnitary, 32, 0, 5).unwrap(), (0, 5));
    for (size, first) in [
        (0, 0),
        (1, 0),
        (3, 0),
        (6, 1),
        (-4, 0),
        (i64::MIN, 0),
        (64, 0),
        (4, 4),
        (2, 5),
        (2, -1),
        (1 << 40, 0),
    ] {
        for kernel in [KernelId::DiagonalUnitary, KernelId::Permutation] {
            assert!(
                matches!(table_range(kernel, size, first, 5), Err(CqamError::TypeMismatch { .. })),
                "{kernel:?}: size {size} from {first}"
            );
            let params = int(0, size, Some(first), vec![0; 64]);
            assert!(KernelSpec::decode(kernel, &params, 5).is_err());
        }
    }
    // Too little data for the table.
    let short = int(0, 4, Some(0), vec![0, 1, 2]);
    assert!(KernelSpec::decode(KernelId::Permutation, &short, 3).is_err());
}

#[test]
fn other_kernels_take_no_range() {
    for kernel in [
        KernelId::Init,
        KernelId::Entangle,
        KernelId::Fourier,
        KernelId::FourierInv,
        KernelId::Diffuse,
        KernelId::GroverIter,
        KernelId::ControlledU,
    ] {
        let params = int(0, 0, Some(0), vec![0; 16]);
        let err = KernelSpec::decode(kernel, &params, 3).unwrap_err();
        assert!(err.to_string().contains("takes no range"), "{kernel:?}: {err}");
        assert!(!kernel.takes_range());
    }
    assert!(KernelId::DiagonalUnitary.takes_range() && KernelId::Permutation.takes_range());
}
