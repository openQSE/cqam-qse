//! cqam-vm's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.

mod bell_pairs;
mod cond_jump_tests;
mod context_tests;
mod dataflow_e2e_tests;
mod device_dist;
mod erasure_heralds;
mod executor_tests;
mod feedforward;
mod flag_semantics;
mod histogram_fmt;
mod hybrid_tests;
mod interrupt_tests;
mod jump_monitor;
mod measurement_tags;
mod parity_measurement;
mod pauli_frame;
mod predicted_monitor;
mod printing;
mod psw_tests;
mod qop_tests;
mod qpreps_tests;
mod resource_tests;
mod spmd_monitor;
mod spmd_traps;
mod structure_tracking;
