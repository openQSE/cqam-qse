//! cqam-codegen's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.

mod kernel_circuits;
mod qasm_branches;
mod qasm_emit_tests;
mod qasm_tensor;
mod qasm_validation_test;
