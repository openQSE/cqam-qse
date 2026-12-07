//! CQAM program runner: loading, execution, reporting, and simulation configuration.
//!
//! `cqam-run` exposes a library API used by the `cqam-run` binary and by
//! integration tests. It layers on top of `cqam-core` (parsing) and
//! `cqam-vm` (execution) and adds file I/O, configuration loading, and
//! human-readable report printing.
//!
//! # Key functions
//!
//! | Module | Function | Purpose |
//! |--------|----------|---------|
//! | [`loader`] | [`load_program`](loader::load_program) | Read a `.cqam` file from disk |
//! | [`runner`] | [`run_program`](runner::run_program) | Execute with default config |
//! | [`runner`] | [`run_program_with_config`](runner::run_program_with_config) | Execute with custom [`SimConfig`](simconfig::SimConfig) |
//! | [`runner`] | [`run_program_with_data`](runner::run_program_with_data) | Execute a loaded program: its pragmas, `.data` and `.shared` sections |
//! | [`report`] | [`print_report`](report::print_report) | Print final state, PSW, resources |
//! | [`simconfig`] | [`SimConfig`](simconfig::SimConfig) | TOML-based simulator config |
//! | [`cli`] | [`SimArgs`](cli::SimArgs) | The options `cqam-run` and `cqam-dbg` share |
//!
//! # Typical workflow
//!
//! Load a program, run it as the `cqam-run` binary does, and print its final
//! state:
//!
//! ```no_run
//! use cqam_run::loader::load_program;
//! use cqam_run::report::print_report;
//! use cqam_run::runner::run_program_with_data;
//! use cqam_run::simconfig::SimConfig;
//!
//! let parsed = load_program("program.cqam").unwrap();
//! let result = run_program_with_data(
//!     parsed.instructions,
//!     &SimConfig::default(),
//!     &parsed.metadata,
//!     &parsed.data_section,
//!     &parsed.shared_section,
//! )
//! .unwrap();
//! print_report(&result, true, false, false);
//! ```

pub mod cli;
pub mod loader;
pub mod report;
pub mod runner;
pub mod shot;
pub mod simconfig;
