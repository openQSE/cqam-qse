//! cqam-dbg's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.

mod cli;
mod examples_debugged;
mod line_breakpoints;
mod line_editor;
mod line_mode;
mod quantum_algorithms;
mod tui_render;
