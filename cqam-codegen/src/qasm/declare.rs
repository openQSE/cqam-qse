//! Declaration phase of the QASM code generator.
//!
//! Emits register declarations and kernel subroutine definitions for the
//! OpenQASM 3.0 output.

use super::circuits::{fourier_range_lines, is_fourier, kernel_call, render};
use super::indexed::Indexed;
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
/// 4. Quantum registers (`qubit[qubits]`)
/// 5. Hybrid/measurement registers (`bit[qubits]`), one bit per qubit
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

    // Hybrid/measurement registers
    for &r in &used.hybrid_regs {
        lines.push(format!("bit[{}] H{};", qubits, r));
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
/// registers of the configured size. See the `indexed` module.
///
/// Returns an empty string in fragment mode, or when there is none; an
/// embedding program can take the definitions from a standalone
/// configuration.
pub fn emit_gate_definitions(program: &[Instruction], config: &EmitConfig) -> String {
    if config.mode == EmitMode::Fragment {
        return String::new();
    }
    let kinds: BTreeSet<Indexed> = program.iter().filter_map(Indexed::of).collect();
    let qubits = config.register_qubits();
    kinds.into_iter().flat_map(|kind| kind.definition(qubits)).collect::<Vec<_>>().join("\n")
}

// ---------------------------------------------------------------------------
// Kernel subroutines
// ---------------------------------------------------------------------------

/// Define each kernel the program calls, if it has a circuit, as a
/// subroutine on a register of the configured size: `def entangle(qubit[n]
/// q) { ... }`, with a `float[64] theta` angle parameter for `rotate` and
/// `phase_shift`, and the range `int[64] first, int[64] count` for
/// `fourier` and `fourier_inv`.
///
/// Returns an empty string in fragment mode, when kernels are expanded
/// inline, or when no kernel with a circuit is called.
pub fn emit_kernel_definitions(program: &[Instruction], config: &EmitConfig) -> String {
    if config.mode == EmitMode::Fragment || config.expand_kernels {
        return String::new();
    }
    let qubits = config.register_qubits();
    let mut defined = BTreeSet::new();
    let mut lines: Vec<String> = Vec::new();
    for instr in program {
        let Some(Ok(call)) = kernel_call(instr, qubits) else {
            continue;
        };
        if !defined.insert(call.kernel) {
            continue;
        }
        if is_fourier(call.kernel) {
            let name = call.kernel.name();
            lines.push(format!("def {name}(qubit[{qubits}] q, int[64] first, int[64] count) {{"));
            let body = fourier_range_lines(call.kernel, "q", ("first", "count"), qubits);
            lines.extend(body.into_iter().map(|line| format!("    {}", line)));
            lines.push("}".to_string());
            continue;
        }
        let angle = if call.angle.is_some() { ", float[64] theta" } else { "" };
        lines.push(format!("def {}(qubit[{}] q{}) {{", call.kernel.name(), qubits, angle));
        lines.extend(call.gates.iter().map(|gate| format!("    {}", render(gate, "q", "theta"))));
        lines.push("}".to_string());
    }
    lines.join("\n")
}
