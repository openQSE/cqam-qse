# CQAM Reference Documentation

This directory contains the reference documentation for the Classical-Quantum
Abstract Machine (CQAM).

## Contents

- [ISA Reference Card](./isa.md) — Every instruction mnemonic, operand
  signature, operation description, and encoding format. Includes tables of all
  named constants (distribution IDs, kernel IDs, PSW flag IDs, trap IDs,
  reduction function IDs, observation mode IDs, file selector IDs), the memory
  map and the binary `.cqb` file format.

- [Machine Specification](./spec.md) — Formal machine model: register files,
  memory banks, program status word, interrupt model, quantum simulation model
  (dual Statevector/DensityMatrix backends, QuantumRegister enum, fidelity
  metrics from eigenvalues), hybrid execution model, and formal
  operational semantics.

- [Binary Opcode Reference](./opcodes.md) — 32-bit instruction word encoding
  formats and the complete opcode table with hex assignments for all 101
  instructions and `nop`.

- [QASM Generation Semantics](./qasm.md) — How the `cqam-codegen` crate
  translates CQAM instructions into OpenQASM 3.0 output, including the
  scan-declare-emit pipeline, register declaration mapping, kernels as
  circuits, gate and kernel subroutine definitions, annotation comment
  conventions for instructions without direct QASM equivalents, and the list
  of what the QASM does not implement.

- [Instruction Examples](./examples.md) — Syntax reference and usage examples
  for every CQAM instruction type, including qubit-level gates, mixed-state
  operations, partial trace, float math, interrupt handling, and pragma
  directives.

- [IBM QPU Backend](./IBM_integration.md) — How to build, configure, and
  run CQAM programs on IBM Quantum hardware. Covers the Qiskit C API
  prerequisite, IAM authentication flow, all CLI flags (including
  `--qpu-timeout`), the 12-step execution pipeline, `qpreps`/`qprepsm` product
  state instructions, decompositions (multi-controlled Z with one ancilla
  qubit, cyclic shift recognition), and troubleshooting.

- [Printing Reference](./printing.md) — The `ecall` procedures: `print_str`
  format strings, `print_hist` display modes, the debug dumps, `exit`, and
  where output goes (parallel regions, JSON Lines).

---

For build instructions and a project overview, see the top-level
[README.md](../README.md). API documentation is generated from inline Rust doc
comments via `cargo doc --no-deps`.
