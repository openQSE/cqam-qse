//! QASM code generator: emits valid OpenQASM 3.0 from a CQAM instruction sequence.
//!
//! The emitter follows a three-stage pipeline:
//!   1. Scan    -- walk all instructions, collect used register indices
//!   2. Declare -- emit one declaration per used register (standalone only)
//!   3. Emit    -- translate each instruction to QASM body lines

mod declare;
mod emit;
mod helpers;
mod kernels;
mod scan;
mod support;
mod types;

pub use declare::{emit_declarations, emit_kernel_definitions};
pub use emit::{Emitted, emit_qasm, emit_qasm_program};
pub use kernels::{Gate, kernel_circuit, takes_angle};
pub use scan::scan_registers;
pub use support::Unsupported;
pub use types::{EmitConfig, EmitMode, QasmFormat, UsedRegisters};
