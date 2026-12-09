//! QASM code generator: emits valid OpenQASM 3.0 from a CQAM instruction sequence.
//!
//! The emitter follows a three-stage pipeline:
//!   1. Scan    -- walk all instructions, collect used register indices
//!   2. Declare -- emit one declaration per used register (standalone only)
//!   3. Emit    -- translate each instruction to QASM body lines

mod circuits;
mod declare;
mod emit;
mod helpers;
mod indexed;
mod layout;
mod scan;
mod structured;
mod support;
mod types;

pub use circuits::{Gate, Guard, fourier_range_circuit, kernel_circuit, prep_circuit, takes_angle};
pub use declare::{emit_declarations, emit_gate_definitions, emit_kernel_definitions};
pub use emit::{Emitted, emit_qasm, emit_qasm_program};
pub use scan::scan_registers;
pub use support::Unsupported;
pub use types::{EmitConfig, EmitMode, QasmFormat, UsedRegisters};
