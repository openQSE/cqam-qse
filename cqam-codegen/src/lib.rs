//! CQAM code generation: translates CQAM IR to OpenQASM 3.0.
//!
//! `cqam-codegen` implements a three-phase emission pipeline:
//!
//! 1. **Scan** — walk all instructions, collect used register indices and
//!    kernel IDs via [`qasm::scan_registers`].
//! 2. **Declare** — emit one QASM variable declaration per used register
//!    via [`qasm::emit_declarations`] (standalone mode only).
//! 3. **Emit** — translate each instruction to QASM body lines via the
//!    [`qasm::QasmFormat`] trait.
//!
//! The top-level entry point is [`qasm::emit_qasm`], which orchestrates
//! all three phases and returns the QASM with the instructions it does not
//! implement: those with no QASM equivalent are written as `// @cqam...`
//! comments, so the QASM then does not do what the program does.
//! [`qasm::emit_qasm_program`] returns the QASM alone.
//!
//! # Key types
//!
//! | Module | Type / function | Purpose |
//! |--------|-----------------|---------|
//! | [`qasm`] | [`EmitMode`](qasm::EmitMode) | Standalone vs. fragment output |
//! | [`qasm`] | [`EmitConfig`](qasm::EmitConfig) | Mode, kernel expansion, register size |
//! | [`qasm`] | [`UsedRegisters`](qasm::UsedRegisters) | Per-program register census |
//! | [`qasm`] | [`emit_qasm`](qasm::emit_qasm) | Full pipeline: QASM and what it does not implement |
//! | [`qasm`] | [`emit_qasm_program`](qasm::emit_qasm_program) | Full pipeline: QASM only |
//! | [`qasm`] | [`Unsupported`](qasm::Unsupported) | An instruction the QASM does not implement |
//! | [`qasm`] | [`QasmFormat`](qasm::QasmFormat) | Per-instruction QASM trait |
//!
//! # Usage
//!
//! ```
//! use cqam_core::parser::parse_program;
//! use cqam_codegen::qasm::{emit_qasm, EmitConfig};
//!
//! let program = parse_program("#! qubits 3\nildi r0, 5\nistr r0, 7\nqprep q0, zero\n").unwrap();
//! let emitted = emit_qasm(&program, &EmitConfig::default());
//! assert!(emitted.qasm.contains("OPENQASM 3.0"));
//! assert!(emitted.qasm.contains("R0 = 5;"));
//! assert!(emitted.qasm.contains("qubit[3] q0;"));
//! // istr is written as a comment: classical memory has no QASM equivalent.
//! assert_eq!(emitted.unsupported.len(), 1);
//! assert_eq!(emitted.unsupported[0].index, 1);
//! ```

pub mod qasm;
