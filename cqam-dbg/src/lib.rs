//! `cqam-dbg` library: the debugger engine, command language, and TUI.
//!
//! The `cqam-dbg` binary is a thin wrapper around [`app::AppState`]; keeping
//! everything here lets integration tests drive the engine and the command
//! layer exactly as the TUI does.

pub mod app;
pub mod command;
pub mod ecall;
pub mod engine;
pub mod simconfig;
pub mod ui;

mod format;
