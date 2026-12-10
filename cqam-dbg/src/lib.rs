//! `cqam-dbg` library: the debugger engine, command language, TUI and
//! line mode.
//!
//! The `cqam-dbg` binary is a thin wrapper around [`app::AppState`]; keeping
//! everything here lets integration tests drive the engine and the command
//! layer exactly as the TUI does.

pub mod app;
pub mod command;
pub mod ecall;
pub mod engine;
pub mod line_editor;
pub mod line_mode;
pub mod simconfig;
pub mod ui;

mod format;
