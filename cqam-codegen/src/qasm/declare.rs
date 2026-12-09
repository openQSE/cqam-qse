//! Declaration phase of the QASM code generator.
//!
//! Emits register declarations and kernel subroutine definitions for the
//! OpenQASM 3.0 output.

use super::circuits::{fourier_range_lines, is_fourier, kernel_call, render};
use super::indexed::Indexed;
use super::layout::{Layout, sized};
use super::types::{EmitConfig, EmitMode, UsedRegisters};
use cqam_core::instruction::Instruction;
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// Declaration phase
// ---------------------------------------------------------------------------

/// Emit the declaration block for all used registers.
///
/// Returns a string containing one declaration per line, in the order:
/// 1. Integer registers (`int[64]`)
/// 2. Float registers (`float[64]`)
/// 3. Complex register pairs (`float[64]` for _re and _im), and the
///    temporaries of `zmul` and `zdiv`
/// 4. Quantum registers (`qubit[qubits]`), then the fresh ones of
///    [`UsedRegisters::fresh_quantum`]
/// 5. Hybrid/measurement registers (`bit[qubits]`), one bit per qubit,
///    then those of [`UsedRegisters::sized_hybrid`]
/// 6. CMEM array (if used)
///
/// Returns an empty string if no registers are used.
pub fn emit_declarations(used: &UsedRegisters, qubits: u8) -> String {
    let mut lines: Vec<String> = Vec::new();

    // Integer registers
    for &r in &used.int_regs {
        lines.push(format!("int[64] R{};", r));
    }

    // Float registers
    for &r in &used.float_regs {
        lines.push(format!("float[64] F{};", r));
    }

    // Complex registers (lowered to paired floats)
    for &r in &used.complex_regs {
        lines.push(format!("float[64] Z{}_re;", r));
        lines.push(format!("float[64] Z{}_im;", r));
    }

    // The temporaries of zmul and zdiv, which may write an operand
    if used.uses_complex_temps {
        for temp in ["_tmp_re", "_tmp_im", "_denom"] {
            lines.push(format!("float[64] {};", temp));
        }
    }

    // Quantum registers
    for &r in &used.quantum_regs {
        lines.push(format!("qubit[{}] q{};", qubits, r));
    }
    for (name, size) in &used.fresh_quantum {
        lines.push(format!("qubit[{}] {};", size, name));
    }

    // Hybrid/measurement registers
    for &r in &used.hybrid_regs {
        lines.push(format!("bit[{}] H{};", qubits, r));
    }
    for &(r, size) in &used.sized_hybrid {
        lines.push(format!("bit[{}] {};", size, sized(&format!("H{}", r), size, qubits)));
    }

    // CMEM (no QASM 3.0 equivalent — emit as pragma comment)
    if used.uses_cmem {
        lines.push(format!(
            "// @cqam.cmem: classical memory ({} x int[64]) -- no QASM equivalent",
            cqam_core::constants::CMEM_SIZE
        ));
    }

    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Gate subroutines
// ---------------------------------------------------------------------------

/// Define the subroutine of each gate kind the program applies to qubits
/// that registers name (`cx_at`, `rx_at`, `measure_at`, `h_mask`, ...), for
/// registers of the configured size, and for each other size it applies
/// them to (a `qtensor` product's: `cx_at_4q`). See the `indexed` module.
///
/// Returns an empty string in fragment mode, or when there is none; an
/// embedding program can take the definitions from a standalone
/// configuration.
pub fn emit_gate_definitions(program: &[Instruction], config: &EmitConfig) -> String {
    if config.mode == EmitMode::Fragment {
        return String::new();
    }
    let qubits = config.register_qubits();
    let layout = Layout::of(program, qubits);
    let kinds: BTreeSet<(Indexed, u8)> = program
        .iter()
        .zip(&layout.steps)
        .filter_map(|(instr, step)| {
            let kind = Indexed::of(instr)?;
            Some((kind, step.regs[usize::from(Indexed::register(instr))].qubits))
        })
        .collect();
    kinds
        .into_iter()
        .flat_map(|(kind, size)| kind.definition(size, qubits))
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Kernel subroutines
// ---------------------------------------------------------------------------

/// Define each kernel the program calls, if it has a circuit, as a
/// subroutine on a register of the configured size: `def entangle(qubit[n]
/// q) { ... }`, with a `float[64] theta` angle parameter for `rotate` and
/// `phase_shift`, and the range `int[64] first, int[64] count` for
/// `fourier` and `fourier_inv`. A kernel called on a register of another
/// size (a `qtensor` product) is defined for that size too, named with it:
/// `def entangle_4q(qubit[4] q)`.
///
/// Returns an empty string in fragment mode, when kernels are expanded
/// inline, or when no kernel with a circuit is called.
pub fn emit_kernel_definitions(program: &[Instruction], config: &EmitConfig) -> String {
    if config.mode == EmitMode::Fragment || config.expand_kernels {
        return String::new();
    }
    let configured = config.register_qubits();
    let layout = Layout::of(program, configured);
    let mut defined = BTreeSet::new();
    let mut lines: Vec<String> = Vec::new();
    for (instr, step) in program.iter().zip(&layout.steps) {
        let (Instruction::QKernel { dst, .. }
        | Instruction::QKernelF { dst, .. }
        | Instruction::QKernelZ { dst, .. }) = *instr
        else {
            continue;
        };
        let qubits = step.regs[usize::from(dst)].qubits;
        let Some(Ok(call)) = kernel_call(instr, qubits) else {
            continue;
        };
        if !defined.insert((call.kernel, qubits)) {
            continue;
        }
        let name = sized(call.kernel.name(), qubits, configured);
        if is_fourier(call.kernel) {
            lines.push(format!("def {name}(qubit[{qubits}] q, int[64] first, int[64] count) {{"));
            let body = fourier_range_lines(call.kernel, "q", ("first", "count"), qubits);
            lines.extend(body.into_iter().map(|line| format!("    {}", line)));
            lines.push("}".to_string());
            continue;
        }
        let angle = if call.angle.is_some() { ", float[64] theta" } else { "" };
        lines.push(format!("def {}(qubit[{}] q{}) {{", name, qubits, angle));
        lines.extend(call.gates.iter().map(|gate| format!("    {}", render(gate, "q", "theta"))));
        lines.push("}".to_string());
    }
    lines.join("\n")
}
