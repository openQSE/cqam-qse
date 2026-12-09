//! Properties over the whole instruction set, with operands drawn at random:
//! a word's disassembly parses back to the word's instruction, and a program
//! survives writing and reading a `.cqb`. `read_cqb` returns on any bytes,
//! damaged images included, and never panics.

use std::io::Cursor;
use std::sync::OnceLock;

use cqam_as::assembler::{assemble, assemble_source};
use cqam_as::binary::{read_cqb, write_cqb};
use cqam_as::disassembler::{disassemble_image, disassemble_one};
use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, address_target};
use cqam_core::opcode::{OPCODES, decode};
use cqam_core::parser::parse_instruction;
use proptest::prelude::*;
use proptest::sample::Index;

/// Every opcode, with the bits below it that its format uses: a bit is used
/// unless setting it alone makes the word fail as one with reserved bits.
fn formats() -> &'static [(u32, u32)] {
    static FORMATS: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    FORMATS.get_or_init(|| {
        (0u32..=255)
            .filter(|&op| !matches!(decode(op << 24), Err(CqamError::InvalidOpcode(_))))
            .map(|op| {
                let used = (0..24)
                    .filter(|&b| !reserved(decode(op << 24 | 1 << b)))
                    .fold(0, |m, b| m | 1 << b);
                (op, used)
            })
            .collect()
    })
}

fn reserved(decoded: Result<Instruction, CqamError>) -> bool {
    matches!(decoded, Err(CqamError::DecodeError { message, .. }) if message.contains("reserved"))
}

/// A word that decodes, and its instruction: an opcode, with random values
/// in its fields.
fn instruction_word() -> impl Strategy<Value = (u32, Instruction)> {
    (0..formats().len(), any::<u32>()).prop_filter_map("a field value out of range", |(k, bits)| {
        let (op, used) = formats()[k];
        let word = op << 24 | bits & used;
        decode(word).ok().map(|instruction| (word, instruction))
    })
}

/// An image with every section: data, metadata, shared, private and debug.
fn sample_image() -> &'static [u8] {
    static IMAGE: OnceLock<Vec<u8>> = OnceLock::new();
    IMAGE.get_or_init(|| {
        let source = "\
#! qubits 2
#! threads 2
.data
msg: .ascii \"hi\"
v: .i64 1, -2
.shared
    .org 100
s: .i64 5
.code
start:
    ildi r0, @v
    qprep q0, bell
    jif r0, start
    halt
";
        let mut result = assemble_source(source).unwrap();
        result.private_size = 4;
        let mut bytes = Vec::new();
        write_cqb(&mut bytes, &result, true).unwrap();
        bytes
    })
}

#[test]
fn every_opcode_is_drawn() {
    // The opcodes the decoder accepts are exactly those of the opcode table.
    let decoded: Vec<u32> = formats().iter().map(|&(op, _)| op).collect();
    let mut table: Vec<u32> = OPCODES.iter().map(|&(op, _)| op as u32).collect();
    table.sort_unstable();
    assert_eq!(decoded, table);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// The disassembler writes text the parser reads back as the same
    /// instruction, for every format and operand value.
    #[test]
    fn disassembly_parses_back((word, instruction) in instruction_word()) {
        let text = disassemble_one(word, None).unwrap();
        let parsed = parse_instruction(&text).map_err(|e| e.to_string());
        // isa.md: a register tensored with itself decodes (as every
        // opcode's zero word does) but does not assemble: it would copy
        // the state.
        if let Instruction::QTensor { src0, src1, .. } = instruction
            && src0 == src1
        {
            prop_assert!(parsed.is_err_and(|e| e.contains("no-cloning")), "`{}`", text);
            return Ok(());
        }
        // isa.md: the parser writes a self-swap as nop, which the VM treats
        // the same.
        let expected = match instruction {
            Instruction::QXch { qa, qb } if qa == qb => Instruction::Nop,
            other => other,
        };
        prop_assert_eq!(parsed, Ok(expected), "{:#010x} as `{}`", word, text);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// Every register an instruction reads is one of its registers: the
    /// measurement tags' inputs are among the operands.
    #[test]
    fn sources_are_operands((_word, instruction) in instruction_word()) {
        let registers = instruction.registers();
        let mut stray = Vec::new();
        instruction.for_each_source(|file, index| {
            if !registers.contains(&(file, index)) {
                stray.push((file, index));
            }
        });
        prop_assert!(stray.is_empty(), "{:?} reads {:?}", instruction, stray);
    }
}

/// The instructions of decoded words, without labels (decoded labels are
/// `_L<id>`, which may repeat), each `@N` target moved inside the program
/// (its end included).
fn with_targets_inside(words: Vec<(u32, Instruction)>) -> Vec<Instruction> {
    let mut instructions: Vec<Instruction> = words
        .into_iter()
        .map(|(_, instruction)| instruction)
        .filter(|instruction| !matches!(instruction, Instruction::Label(_)))
        .collect();
    let len = instructions.len();
    for instruction in &mut instructions {
        if let Some(target) = instruction.target_mut() {
            let n = address_target(target).expect("decoded targets are @N");
            *target = format!("@{}", n % (len + 1));
        }
    }
    instructions
}

/// A data cell: zero half the time, so that runs of zeros occur.
fn cell() -> impl Strategy<Value = i64> {
    prop_oneof![Just(0i64), any::<i64>()]
}

proptest! {
    /// Code, data, metadata and the shared and private sections survive a
    /// `.cqb` write and read.
    #[test]
    fn binary_round_trip(
        words in prop::collection::vec(instruction_word(), 0..64),
        data in prop::collection::vec(any::<i64>(), 0..32),
        shared in prop::collection::vec(any::<i64>(), 1..32),
        shared_base in 0..=(CMEM_SIZE - 32) as u32,
        private_size in 0..=CMEM_SIZE as u32,
        qubits in prop::option::of(1u8..),
        threads in prop::option::of(1u16..),
        debug in any::<bool>(),
    ) {
        let instructions = with_targets_inside(words);
        let mut result = assemble(&instructions).unwrap();
        result.data_cells = data;
        result.shared_cells = shared;
        result.shared_base = shared_base;
        result.private_size = private_size;
        result.metadata.qubits = qubits;
        result.metadata.threads = threads;

        let mut bytes = Vec::new();
        write_cqb(&mut bytes, &result, debug).unwrap();
        let image = read_cqb(&mut Cursor::new(&bytes)).unwrap();

        let decoded: Vec<Instruction> = image.code.iter().map(|&w| decode(w).unwrap()).collect();
        prop_assert_eq!(decoded, instructions);
        prop_assert_eq!(image.entry_point, result.entry_point);
        prop_assert_eq!(image.data_cells, result.data_cells);
        prop_assert_eq!(image.shared_cells, result.shared_cells);
        prop_assert_eq!(image.shared_base, shared_base);
        prop_assert_eq!(image.private_size, private_size);
        prop_assert_eq!(image.metadata.qubits, qubits);
        prop_assert_eq!(image.metadata.threads, threads);
    }

    /// A whole image's disassembly assembles back to the same code, cells
    /// and metadata: zero runs written as `.org`, `.shared` at its base,
    /// past the data (the two may not overlap).
    #[test]
    fn image_disassembly_reassembles(
        words in prop::collection::vec(instruction_word(), 0..32),
        data in prop::collection::vec(cell(), 0..40),
        shared in prop::collection::vec(cell(), 1..40),
        shared_gap in 0..=(CMEM_SIZE - 80) as u32,
        private_size in 0..=CMEM_SIZE as u32,
        qubits in prop::option::of(1u8..=16),
        threads in prop::option::of(1u16..=256),
    ) {
        // isa.md: text writes a self-swap as nop, which the VM treats the
        // same.
        // A register tensored with itself does not assemble: left out.
        let words: Vec<_> = words
            .into_iter()
            .filter(|(_, i)| !matches!(i, Instruction::QTensor { src0, src1, .. } if src0 == src1))
            .collect();
        let instructions: Vec<Instruction> = with_targets_inside(words)
            .into_iter()
            .map(|instruction| match instruction {
                Instruction::QXch { qa, qb } if qa == qb => Instruction::Nop,
                other => other,
            })
            .collect();
        let mut result = assemble(&instructions).unwrap();
        let shared_base = data.len() as u32 + shared_gap;
        result.data_cells = data;
        result.shared_cells = shared;
        result.shared_base = shared_base;
        result.private_size = private_size;
        result.metadata.qubits = qubits;
        result.metadata.threads = threads;

        let mut bytes = Vec::new();
        write_cqb(&mut bytes, &result, false).unwrap();
        let text = disassemble_image(&read_cqb(&mut Cursor::new(&bytes)).unwrap()).unwrap();
        let again = assemble_source(&text).map_err(|e| TestCaseError::fail(format!("{e}\n{text}")))?;

        prop_assert_eq!(&again.code, &result.code, "{}", text);
        prop_assert_eq!(&again.data_cells, &result.data_cells, "{}", text);
        prop_assert_eq!(&again.shared_cells, &result.shared_cells, "{}", text);
        prop_assert_eq!(again.shared_base, shared_base, "{}", text);
        prop_assert_eq!(again.private_size, private_size);
        prop_assert_eq!(again.metadata.qubits, qubits);
        prop_assert_eq!(again.metadata.threads, threads);
    }

    /// Arbitrary bytes are read or refused.
    #[test]
    fn read_cqb_returns_on_any_bytes(bytes in prop::collection::vec(any::<u8>(), 0..256)) {
        if let Ok(image) = read_cqb(&mut Cursor::new(&bytes)) {
            for word in image.code {
                let _ = decode(word);
            }
        }
    }

    /// So is a valid image with some bytes changed, cut short or both.
    #[test]
    fn read_cqb_returns_on_damaged_images(
        edits in prop::collection::vec((any::<Index>(), any::<u8>()), 0..8),
        keep in any::<Index>(),
    ) {
        let mut bytes = sample_image().to_vec();
        for (at, byte) in edits {
            let i = at.index(bytes.len());
            bytes[i] = byte;
        }
        bytes.truncate(keep.index(bytes.len() + 1));
        if let Ok(image) = read_cqb(&mut Cursor::new(&bytes)) {
            for word in image.code {
                let _ = decode(word);
            }
        }
    }
}

#[test]
fn the_sample_image_reads() {
    let image = read_cqb(&mut Cursor::new(sample_image())).unwrap();
    assert_eq!(image.metadata.qubits, Some(2));
    assert_eq!(image.private_size, 4);
    assert_eq!(image.shared_cells, vec![5]);
    assert!(image.debug_symbols.iter().any(|(_, name)| name == "start"));
}
