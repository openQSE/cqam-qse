//! Line mode (`--no-tui`): the debugger at a prompt, as gdb is.
//!
//! The commands, the engine and the messages are the TUI's: a command line
//! goes through [`AppState::run_command`], a run it starts goes on until it
//! stops, and what the command added to the output buffer is printed: the
//! program's output to the stream it wrote, the debugger's messages to
//! stdout and its errors to stderr. When the PC has moved, a line says
//! where execution stands:
//!
//! ```text
//! ** Breakpoint 1 hit at PC 0x0004 **
//! => 0004 <loop+1>  line 12  iadd r2, r2, r3
//! ```

use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::app::{AppState, ExecState};
use crate::command::Command;
use crate::command::parse::parse_command;
use crate::ecall::OutputSource;
use crate::format::listing::code_line;
use crate::line_editor::{Input, LineEditor};

/// What asks for a command.
const PROMPT: &str = "(cqam-dbg) ";

/// How a script ([`Session::script`]) ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptEnd {
    /// Every command ran.
    Done,
    /// A command failed; the rest did not run.
    Failed,
    /// `quit`.
    Quit,
}

/// A line-mode session: the debugger's state, and where its text goes.
pub struct Session<O: Write, E: Write> {
    app: AppState,
    out: O,
    err: E,
    /// The output buffer's lines printed so far.
    shown: usize,
    /// Set to interrupt a run (by SIGINT, in the binary).
    interrupt: Arc<AtomicBool>,
    /// What an empty line runs: the last command, if it steps, runs or
    /// lists.
    repeat: Option<String>,
    /// Whether the last command failed.
    failed: bool,
}

impl<O: Write, E: Write> Session<O, E> {
    /// A session over `app`, printing to `out` and `err`.
    pub fn new(mut app: AppState, out: O, err: E) -> Self {
        app.line_mode = true;
        let interrupt = Arc::new(AtomicBool::new(false));
        Self { app, out, err, shown: 0, interrupt, repeat: None, failed: false }
    }

    /// The debugger's state.
    pub fn app(&self) -> &AppState {
        &self.app
    }

    /// The debugger's state, to change.
    pub fn app_mut(&mut self) -> &mut AppState {
        &mut self.app
    }

    /// The flag that interrupts a run: set it (from a signal handler or
    /// another thread) and the run stops before its next batch.
    pub fn interrupt_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.interrupt)
    }

    /// The streams the session printed to.
    pub fn into_outputs(self) -> (O, E) {
        (self.out, self.err)
    }

    /// Print what the debugger has said so far (the welcome lines) and
    /// where execution stands.
    pub fn start(&mut self) -> io::Result<()> {
        self.show_output()?;
        self.show_location()
    }

    /// Run `commands` (`-x` files, `-e` commands, `--batch` input), one a
    /// line, until one fails or quits. Blank lines and `#` comments are
    /// skipped.
    pub fn script(&mut self, commands: impl IntoIterator<Item = String>) -> io::Result<ScriptEnd> {
        self.show_output()?;
        for command in commands {
            let command = command.trim();
            if command.is_empty() || command.starts_with('#') {
                continue;
            }
            if !self.command(command)? {
                return Ok(ScriptEnd::Quit);
            }
            if self.failed {
                return Ok(ScriptEnd::Failed);
            }
        }
        Ok(ScriptEnd::Done)
    }

    /// `--batch`'s exit status after a script that ended so: 1 if a
    /// command failed, else the status the program exited with (`ecall
    /// exit`), else 0.
    pub fn batch_status(&self, end: ScriptEnd) -> i32 {
        match end {
            ScriptEnd::Failed => 1,
            ScriptEnd::Done | ScriptEnd::Quit => {
                self.app.engine.ctx().exit_status.map_or(0, i32::from)
            }
        }
    }

    /// Read and run commands until `quit` or the end of `input`. With
    /// `prompt` (stdin is a terminal), `(cqam-dbg) ` asks for each line.
    pub fn run(&mut self, mut input: impl BufRead, prompt: bool) -> io::Result<()> {
        self.show_output()?;
        let mut line = String::new();
        loop {
            if prompt {
                write!(self.out, "{}", PROMPT)?;
                self.out.flush()?;
            }
            line.clear();
            if input.read_line(&mut line)? == 0 {
                if prompt {
                    // End the prompt's line, as the shell would after Ctrl+D.
                    writeln!(self.out)?;
                }
                return Ok(());
            }
            if !self.typed(&line)? {
                return Ok(());
            }
        }
    }

    /// Read and run commands typed at the terminal, through `editor`, until
    /// `quit` or Ctrl+D.
    pub fn run_editor(&mut self, editor: &mut LineEditor) -> io::Result<()> {
        self.show_output()?;
        loop {
            match editor.read_line(PROMPT)? {
                Input::Line(line) => {
                    if !self.typed(&line)? {
                        return Ok(());
                    }
                }
                Input::Cancelled => {}
                Input::Eof => return Ok(()),
            }
        }
    }

    /// A line typed at the prompt. An empty line repeats a step, a run or
    /// a list, as in gdb; `#` comments are skipped. `Ok(false)` once the
    /// session should end.
    fn typed(&mut self, line: &str) -> io::Result<bool> {
        // A Ctrl+C typed at the prompt interrupts nothing.
        self.interrupt.store(false, Ordering::Relaxed);
        let command = match (line.trim(), &self.repeat) {
            ("", Some(last)) => last.clone(),
            ("", None) => return Ok(true),
            (text, _) if text.starts_with('#') => return Ok(true),
            (text, _) => text.to_string(),
        };
        self.repeat = repeatable(&command);
        self.command(&command)
    }

    /// Run one command line, and the run it starts until that stops.
    /// `Ok(false)` once the session should end (`quit`).
    pub fn command(&mut self, line: &str) -> io::Result<bool> {
        let before = self.position();
        self.failed = !self.app.run_command(line);
        self.show_output()?;
        while matches!(self.app.execution_state, ExecState::Running) {
            if self.interrupt.swap(false, Ordering::Relaxed) {
                self.app.interrupt();
            } else {
                self.app.tick();
            }
            self.show_output()?;
        }
        if self.position() != before {
            self.app.end_output_line();
            self.show_output()?;
            self.show_location()?;
            self.app.show_displays();
            self.show_output()?;
        }
        Ok(!self.app.should_quit)
    }

    /// Where execution stands: the cycle, the shown thread and its PC. A
    /// command that changes it gets a location line.
    fn position(&self) -> (usize, u16, usize) {
        let engine = &self.app.engine;
        (engine.cycle_count(), engine.selected_thread(), engine.view_pc())
    }

    /// Print what the output buffer gained since the last call. A line for
    /// stderr first sends what stdout holds, so the two keep their order
    /// on a terminal.
    fn show_output(&mut self) -> io::Result<()> {
        for line in &self.app.output_buffer[self.shown..] {
            match line.source {
                OutputSource::Ecall | OutputSource::Debugger => {
                    writeln!(self.out, "{}", line.text)?
                }
                OutputSource::EcallStderr | OutputSource::Error => {
                    self.out.flush()?;
                    writeln!(self.err, "{}", line.text)?;
                    self.err.flush()?;
                }
            }
        }
        self.shown = self.app.output_buffer.len();
        self.out.flush()
    }

    /// The instruction at the PC of the shown thread, while execution is
    /// stopped (not once the program has ended).
    fn show_location(&mut self) -> io::Result<()> {
        if !matches!(self.app.execution_state, ExecState::Stopped) {
            return Ok(());
        }
        let engine = &self.app.engine;
        if let Some(line) = code_line(engine, engine.view_pc(), "=>") {
            match engine.selected_thread() {
                0 => writeln!(self.out, "{}", line)?,
                thread => writeln!(self.out, "[thread {}] {}", thread, line)?,
            }
        }
        self.out.flush()
    }
}

/// What an empty line after `command` runs: `command` again if it steps
/// or runs, `list` (the next lines) after a list; nothing after others.
fn repeatable(command: &str) -> Option<String> {
    match parse_command(command) {
        Ok(Command::Step(_) | Command::Next | Command::Finish | Command::Continue) => {
            Some(command.to_string())
        }
        Ok(Command::List(_)) => Some("list".to_string()),
        _ => None,
    }
}
