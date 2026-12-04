//! cqam-as's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.
//!
//! binary_untrusted_input.rs stays a binary of its own: it installs a
//! global allocator that records the largest allocation in its process.

mod assembler_tests;
mod binary_execution_tests;
mod binary_tests;
mod cli_tests;
mod examples_round_trip;
mod props;
