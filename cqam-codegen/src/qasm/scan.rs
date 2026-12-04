//! Register-use scanning phase of the QASM code generator.
//!
//! Walks every instruction once, collecting the registers it reads or
//! writes ([`Instruction::registers`]) into the sets of `UsedRegisters`. Also
//! detects CMEM/QMEM usage and collects kernel IDs and label names.

use super::types::UsedRegisters;
use cqam_core::instruction::{InstrClass, Instruction, ReduceFn};
use cqam_core::register::RegFile;

// ---------------------------------------------------------------------------
// Scan phase
// ---------------------------------------------------------------------------

/// Scan a program and collect all register indices that appear as operands.
///
/// Also detects CMEM/QMEM usage and collects kernel IDs and label names.
///
/// Complexity: O(n) where n is the number of instructions.
pub fn scan_registers(program: &[Instruction]) -> UsedRegisters {
    let mut used = UsedRegisters::default();
    for instr in program {
        scan_instruction(instr, &mut used);
    }
    used
}

/// Add one instruction's registers, memory use, kernel and label to `used`.
fn scan_instruction(instr: &Instruction, used: &mut UsedRegisters) {
    for (file, index) in instr.registers() {
        let set = match file {
            RegFile::R => &mut used.int_regs,
            RegFile::F => &mut used.float_regs,
            RegFile::Z => &mut used.complex_regs,
            RegFile::Q => &mut used.quantum_regs,
            RegFile::H => &mut used.hybrid_regs,
        };
        set.insert(index);
    }
    if instr.class() == InstrClass::Memory {
        used.uses_cmem = true;
    }
    match instr {
        // Quantum instructions that read their parameters from CMEM, and
        // EXPECT, which reads its eigenvalues there.
        Instruction::QCustom { .. }
        | Instruction::QMixed { .. }
        | Instruction::QPrepsm { .. }
        | Instruction::HReduce { func: ReduceFn::Expect, .. } => used.uses_cmem = true,
        Instruction::QLoad { .. } | Instruction::QStore { .. } => used.uses_qmem = true,
        Instruction::ZMul { .. } | Instruction::ZDiv { .. } => used.uses_complex_temps = true,
        Instruction::QKernel { kernel, .. }
        | Instruction::QKernelF { kernel, .. }
        | Instruction::QKernelZ { kernel, .. } => {
            used.kernel_ids.insert(*kernel);
        }
        Instruction::Label(name) => used.labels.push(name.clone()),
        _ => {}
    }
}
