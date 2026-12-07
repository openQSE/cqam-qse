//! cqam-run's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.

mod cli;
mod engine_choice;
mod error_cases;
mod examples_run;
mod integration_tests;
mod mock_qpu_tests;
mod parse_warnings;
mod program_checks;
mod qpreps_integration_tests;
mod qpu_integration;
mod run_tests;
mod shared_section_tests;
mod shots_and_limits;
mod trap_semantics;
