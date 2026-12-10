//! cqam-sim's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.

mod backend_in_place;
mod backend_kernel_params;
mod backend_noise;
mod backend_reads;
mod backend_rng_and_limits;
mod backend_tensor;
mod checked_unitaries;
mod common;
mod density_matrix_tests;
mod engine_lowering;
mod entanglement_detection;
mod erasure;
mod feedforward_clock;
mod gpu_engine;
mod grover_correctness_tests;
mod heralded_fusion;
mod jump_record;
mod kernel_tests;
mod measurable_tests;
mod noise_profiles;
mod predicted_monitor;
mod qdist_tests;
mod qmem_decay;
mod statevector_tests;
