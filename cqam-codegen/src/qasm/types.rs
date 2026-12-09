//! Types and traits for QASM code generation.
//!
//! Defines the configuration types (`EmitMode`, `EmitConfig`), the register
//! census struct (`UsedRegisters`), and the `QasmFormat` trait for converting
//! CQAM instructions into OpenQASM 3.0 strings.

use cqam_core::config::VmConfig;
use cqam_core::instruction::KernelId;
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Controls how QASM output is structured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitMode {
    /// Full program: OPENQASM header, includes, declarations, body, footer.
    Standalone,
    /// Body only: no header, no includes, no declarations, no kernel
    /// definitions.
    /// Suitable for embedding in a larger QASM program.
    Fragment,
}

/// Configuration for QASM emission.
#[derive(Debug, Clone)]
pub struct EmitConfig {
    /// Standalone or fragment mode.
    pub mode: EmitMode,
    /// Write each kernel's circuit inline. Otherwise a kernel is called
    /// as a subroutine (`fourier(q0);`), which standalone output defines.
    pub expand_kernels: bool,
    /// The size of the quantum registers, in qubits. `None`: the program's
    /// `#! qubits` pragma, or the VM's default of 2 without one.
    pub qubits: Option<u8>,
}

/// The default is [`EmitConfig::standalone`], as for `cqam2qasm` without
/// options.
impl Default for EmitConfig {
    fn default() -> Self {
        EmitConfig::standalone()
    }
}

impl EmitConfig {
    /// A standalone program, kernels written inline: `cqam2qasm`'s default.
    pub fn standalone() -> Self {
        EmitConfig { mode: EmitMode::Standalone, expand_kernels: true, qubits: None }
    }

    /// A fragment, kernels called as subroutines the embedding program
    /// defines: `cqam2qasm --fragment`.
    pub fn fragment() -> Self {
        EmitConfig { mode: EmitMode::Fragment, expand_kernels: false, qubits: None }
    }

    /// The size of the quantum registers: [`EmitConfig::qubits`], or the
    /// VM's default of 2.
    pub fn register_qubits(&self) -> u8 {
        self.qubits.unwrap_or(VmConfig::default().default_qubits)
    }
}

/// Tracks which registers are used across a program.
///
/// Populated by `scan_registers()` during the scan phase. Each field is a
/// sorted set of register indices that appear as operands (read or write)
/// in at least one instruction.
#[derive(Debug, Clone, Default)]
pub struct UsedRegisters {
    /// Integer registers R0-R15 that appear in instructions.
    pub int_regs: BTreeSet<u8>,
    /// Float registers F0-F15 that appear in instructions.
    pub float_regs: BTreeSet<u8>,
    /// Complex registers Z0-Z15 that appear in instructions.
    /// Each entry generates two float declarations (re + im).
    pub complex_regs: BTreeSet<u8>,
    /// Quantum registers Q0-Q7 that appear in instructions.
    pub quantum_regs: BTreeSet<u8>,
    /// The QASM registers declared besides `q0` to `q7`, as (name, qubits):
    /// fresh qubits for a state prepared in a register whose qubits went
    /// into a `qtensor` (`qubit[2] q0_1;`). Filled by the emitter, which
    /// follows the registers' sizes; empty from `scan_registers`.
    pub fresh_quantum: Vec<(String, u8)>,
    /// Hybrid registers H0-H7 that appear in instructions.
    pub hybrid_regs: BTreeSet<u8>,
    /// The hybrid registers that measure a register of another size than
    /// the program's (a `qtensor` product), as (index, qubits): each is
    /// declared `bit[qubits] H{index}_{qubits}q;`. Filled by the emitter;
    /// empty from `scan_registers`.
    pub sized_hybrid: BTreeSet<(u8, u8)>,
    /// Whether any instruction accesses CMEM (ILdm, IStr, FLdm, FStr, ZLdm, ZStr).
    pub uses_cmem: bool,
    /// Whether any instruction accesses QMEM (QLoad, QStore).
    pub uses_qmem: bool,
    /// Whether `zmul` or `zdiv` is used: they compute through the
    /// temporaries `_tmp_re`, `_tmp_im` and `_denom`, declared once.
    pub uses_complex_temps: bool,
    /// Set of kernel IDs referenced by QKernel instructions.
    pub kernel_ids: BTreeSet<KernelId>,
    /// Label names in program order (from Label instructions).
    pub labels: Vec<String>,
}

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// Trait for converting CQAM instructions into OpenQASM 3.0 strings.
pub trait QasmFormat {
    /// Convert a single instruction to its QASM body representation.
    ///
    /// Returns a Vec of QASM lines (possibly empty for Nop). Each line is
    /// a complete QASM statement without trailing newline.
    ///
    /// Body lines do NOT include type declarations -- those are emitted
    /// separately by `emit_declarations()`.
    fn to_qasm(&self, config: &EmitConfig) -> Vec<String>;
}
