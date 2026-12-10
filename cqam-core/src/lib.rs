//! Core ISA definitions for the CQAM virtual machine.
//!
//! `cqam-core` is the foundational crate depended upon by every other crate in
//! the workspace. It does no I/O and holds no simulator: it is the in-memory
//! definition layer, with one small reference for applying gate matrices
//! ([`gate_sim`]).
//!
//! # Key types
//!
//! | Module | Key type | Purpose |
//! |--------|----------|---------|
//! | [`instruction`] | [`Instruction`](instruction::Instruction) | Complete ISA enum |
//! | [`kernel_spec`] | [`KernelSpec`](kernel_spec::KernelSpec) | Kernel parameters, decoded and validated |
//! | [`opcode`] | [`encode`](fn@opcode::encode) / [`decode`](fn@opcode::decode) | 32-bit binary encoding |
//! | [`parser`] | [`parse_program`](parser::parse_program) | Text-format parser |
//! | [`register`] | `IntRegFile`, `FloatRegFile`, `ComplexRegFile`, `HybridRegFile` | Register files |
//! | [`sampling`] | [`pick`](sampling::pick), [`Cdf`](sampling::Cdf) | Drawing outcomes from weights |
//! | [`lru`] | [`Lru`](lru::Lru) | The bounded cache the toolchain's caches share |
//! | [`memory`] | [`CMem`](memory::CMem), [`QMem`](memory::QMem) | Classical and quantum memory |
//! | [`quantum_state`] | [`QuantumState`](quantum_state::QuantumState) | Common interface of simulated states |
//! | [`quantum_backend`] | [`QuantumBackend`](quantum_backend::QuantumBackend) | What the VM runs quantum instructions on |
//! | [`circuit_ir`] | [`MicroProgram`](circuit_ir::MicroProgram) | Circuit IR that QPU programs are buffered in |
//! | [`native_ir`] | [`Circuit`](native_ir::Circuit) | A device's native gates on physical qubits |
//! | [`gate_sim`] | [`apply_1q`](gate_sim::apply_1q), [`apply_2q`](gate_sim::apply_2q) | Gate matrices on a statevector |
//! | [`complex`] | [`C64`](complex::C64) | Complex numbers |
//! | [`shot`] | [`ShotHistogram`](shot::ShotHistogram) | Outcome counts |
//! | [`config`] | [`VmConfig`](config::VmConfig) | Machine configuration |
//! | [`constants`] | | Register and memory sizes |
//! | [`error`] | [`CqamError`](error::CqamError) | Unified error type |
//!
//! # Usage patterns
//!
//! Parse a program from text:
//! ```
//! use cqam_core::parser::parse_program;
//! let parsed = parse_program("ildi r0, 42\nhalt\n").unwrap();
//! assert_eq!(parsed.instructions.len(), 2);
//! ```
//!
//! Encode a single instruction to a 32-bit word:
//! ```
//! use std::collections::HashMap;
//! use cqam_core::instruction::Instruction;
//! use cqam_core::opcode::encode;
//! let word = encode(&Instruction::Halt, &HashMap::new()).unwrap();
//! assert_eq!(word, 0x2B000000);
//! ```

pub mod circuit_ir;
pub mod complex;
pub mod config;
pub mod constants;
pub mod error;
pub mod gate_sim;
pub mod instruction;
pub mod kernel_spec;
pub mod lru;
pub mod memory;
pub mod native_ir;
pub mod opcode;
pub mod parser;
pub mod quantum_backend;
pub mod quantum_state;
pub mod register;
pub mod sampling;
pub mod shot;
pub mod tag;
