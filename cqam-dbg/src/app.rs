//! Application state and top-level event loop for the debugger TUI.

use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::Terminal;
use ratatui::backend::Backend;

use crate::command::parse::parse_command;
use crate::command::exec::execute_command;
use crate::ecall::{OutputLine, OutputSource};
use crate::engine::DebuggerEngine;
use crate::engine::StopReason;

/// Which pane currently has visual focus (for scrolling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneFocus {
    Code,
    State,
    Quantum,
    Output,
    Cmd,
}

/// Execution state of the debugger.
#[derive(Debug, Clone)]
pub enum ExecState {
    Stopped,
    Running,
    Halted,
    Error(String),
}

/// Display settings for the QUANTUM pane.
#[derive(Debug, Clone)]
pub struct DisplaySettings {
    /// Maximum entries to show in the quantum display.
    pub topk: usize,
    /// Minimum probability threshold for quantum display.
    pub threshold: f64,
    /// Selected Q register index for the QUANTUM pane.
    pub selected_qreg: u8,
}

impl Default for DisplaySettings {
    fn default() -> Self {
        Self {
            topk: 16,
            threshold: 0.01,
            selected_qreg: 0,
        }
    }
}

/// Root application state for the debugger TUI.
pub struct AppState {
    /// The debugger engine (owns the VM context).
    pub engine: DebuggerEngine,
    /// Which pane has visual focus.
    pub focus: PaneFocus,
    /// CODE pane scroll offset.
    pub code_scroll: usize,
    /// STATE pane scroll offset.
    pub state_scroll: usize,
    /// QUANTUM pane scroll offset.
    pub quantum_scroll: usize,
    /// OUTPUT pane: lines scrolled back from the newest output. 0 follows
    /// new output as it arrives.
    pub output_scroll: usize,
    /// Current command line text.
    pub command_line: String,
    /// Command history.
    pub command_history: Vec<String>,
    /// Current position in command history (for Up/Down navigation).
    pub history_cursor: Option<usize>,
    /// Output buffer (ECALL output + debugger diagnostics).
    pub output_buffer: Vec<OutputLine>,
    /// Display settings.
    pub display: DisplaySettings,
    /// Current execution state.
    pub execution_state: ExecState,
    /// Whether the application should quit.
    pub should_quit: bool,
    /// Number of instructions to execute per batch in Running mode.
    pub run_batch_size: usize,
}

impl AppState {
    /// Create a new AppState from a debugger engine.
    pub fn new(engine: DebuggerEngine) -> Self {
        Self {
            engine,
            focus: PaneFocus::Cmd,
            code_scroll: 0,
            state_scroll: 0,
            quantum_scroll: 0,
            output_scroll: 0,
            command_line: String::new(),
            command_history: Vec::new(),
            history_cursor: None,
            output_buffer: Vec::new(),
            display: DisplaySettings::default(),
            execution_state: ExecState::Stopped,
            should_quit: false,
            run_batch_size: 100,
        }
    }

    /// Append a line to the OUTPUT pane. If the user has scrolled back, the
    /// view stays on the lines they are reading.
    fn push_output(&mut self, line: OutputLine) {
        if self.output_scroll > 0 {
            self.output_scroll += 1;
        }
        self.output_buffer.push(line);
    }

    /// Add a debugger diagnostic message to the output buffer.
    pub fn add_diagnostic(&mut self, text: String) {
        self.push_output(OutputLine {
            cycle: self.engine.cycle_count,
            source: OutputSource::Debugger,
            text,
        });
    }

    /// Add an error message to the output buffer.
    pub fn add_error(&mut self, text: String) {
        self.push_output(OutputLine {
            cycle: self.engine.cycle_count,
            source: OutputSource::Error,
            text,
        });
    }

    /// Move new program output from the engine into the output buffer.
    pub fn drain_ecall_output(&mut self) {
        for line in self.engine.take_output() {
            self.push_output(line);
        }
    }

    /// Cycle focus to the next pane (Tab).
    pub fn cycle_focus_forward(&mut self) {
        self.focus = match self.focus {
            PaneFocus::Code => PaneFocus::State,
            PaneFocus::State => PaneFocus::Quantum,
            PaneFocus::Quantum => PaneFocus::Output,
            PaneFocus::Output => PaneFocus::Code,
            PaneFocus::Cmd => PaneFocus::Code,
        };
    }

    /// Cycle focus to the previous pane (Shift+Tab).
    pub fn cycle_focus_backward(&mut self) {
        self.focus = match self.focus {
            PaneFocus::Code => PaneFocus::Output,
            PaneFocus::State => PaneFocus::Code,
            PaneFocus::Quantum => PaneFocus::State,
            PaneFocus::Output => PaneFocus::Quantum,
            PaneFocus::Cmd => PaneFocus::Output,
        };
    }

    /// Return focus to the CMD pane.
    pub fn focus_cmd(&mut self) {
        self.focus = PaneFocus::Cmd;
    }

    /// Scroll the currently focused pane up by `n` lines.
    pub fn scroll_up(&mut self, n: usize) {
        match self.focus {
            PaneFocus::Code => self.code_scroll = self.code_scroll.saturating_sub(n),
            PaneFocus::State => self.state_scroll = self.state_scroll.saturating_sub(n),
            PaneFocus::Quantum => self.quantum_scroll = self.quantum_scroll.saturating_sub(n),
            PaneFocus::Output => {
                let max = self.output_buffer.len().saturating_sub(1);
                self.output_scroll = (self.output_scroll + n).min(max);
            }
            PaneFocus::Cmd => {
                // Navigate command history upward.
                if !self.command_history.is_empty() {
                    self.history_cursor = Some(match self.history_cursor {
                        None => self.command_history.len() - 1,
                        Some(c) => c.saturating_sub(1),
                    });
                    if let Some(c) = self.history_cursor {
                        self.command_line = self.command_history[c].clone();
                    }
                }
            }
        }
    }

    /// Scroll the currently focused pane down by `n` lines.
    pub fn scroll_down(&mut self, n: usize) {
        match self.focus {
            PaneFocus::Code => {
                let max = self.engine.ctx.program.len().saturating_sub(1);
                self.code_scroll = (self.code_scroll + n).min(max);
            }
            PaneFocus::State => self.state_scroll += n,
            PaneFocus::Quantum => self.quantum_scroll += n,
            PaneFocus::Output => self.output_scroll = self.output_scroll.saturating_sub(n),
            PaneFocus::Cmd => {
                // Navigate command history downward.
                if let Some(c) = self.history_cursor {
                    if c + 1 >= self.command_history.len() {
                        self.history_cursor = None;
                        self.command_line.clear();
                    } else {
                        self.history_cursor = Some(c + 1);
                        self.command_line = self.command_history[c + 1].clone();
                    }
                }
            }
        }
    }

    /// Scroll the focused pane to its start (Home).
    fn scroll_home(&mut self) {
        match self.focus {
            PaneFocus::Code => self.code_scroll = 0,
            PaneFocus::State => self.state_scroll = 0,
            PaneFocus::Quantum => self.quantum_scroll = 0,
            PaneFocus::Output => self.output_scroll = self.output_buffer.len(),
            PaneFocus::Cmd => {}
        }
    }

    /// Scroll the focused pane to its end (End).
    fn scroll_end(&mut self) {
        match self.focus {
            PaneFocus::Code => {
                self.code_scroll = self.engine.ctx.program.len().saturating_sub(1);
            }
            PaneFocus::Output => self.output_scroll = 0,
            _ => {}
        }
    }

    /// Execute one instruction and report why execution stopped, if it did.
    /// Returns `true` if execution stopped. Every way of running the program
    /// (step, continue, next, finish, run to) goes through here.
    pub fn step_and_report(&mut self) -> bool {
        let result = self.engine.step_one();
        self.drain_ecall_output();
        match result.stopped_reason {
            Some(reason) => {
                self.handle_stop_reason(reason);
                true
            }
            None => false,
        }
    }

    /// Execute a single step and handle the result.
    pub fn do_step(&mut self) {
        self.step_and_report();
    }

    /// Execute N steps, stopping early on breakpoint/halt/error.
    pub fn do_step_n(&mut self, n: usize) {
        for _ in 0..n {
            if self.step_and_report() {
                return;
            }
        }
    }

    /// Enter "Running" mode (continue execution).
    pub fn do_continue(&mut self) {
        self.execution_state = ExecState::Running;
    }

    /// Handle a stop reason from the engine.
    pub fn handle_stop_reason(&mut self, reason: StopReason) {
        match reason {
            StopReason::Breakpoint(id) => {
                let pc = self.engine.ctx.pc;
                self.add_diagnostic(format!(
                    "** Breakpoint {} hit at PC 0x{:04X} **",
                    id, pc
                ));
                self.execution_state = ExecState::Stopped;
            }
            StopReason::Watchpoint(regs) => {
                self.add_diagnostic(format!(
                    "** Watchpoint triggered: {} changed **",
                    regs.join(", ")
                ));
                self.execution_state = ExecState::Stopped;
            }
            StopReason::Halted => {
                self.add_diagnostic("** Program halted **".to_string());
                self.execution_state = ExecState::Halted;
            }
            StopReason::TrapHalt(trap) => {
                self.add_error(format!(
                    "** Program halted by unhandled {} trap at PC 0x{:04X} **",
                    trap, self.engine.ctx.pc
                ));
                let hint = if trap == "QuantumError" {
                    format!(
                        "   A register's purity fell below fidelity_threshold ({}). Install a \
                         handler with SETIV, or lower fidelity_threshold in --config.",
                        self.engine.ctx.config.min_purity
                    )
                } else {
                    "   Install a handler with SETIV to recover from it.".to_string()
                };
                self.add_diagnostic(hint);
                self.execution_state = ExecState::Halted;
            }
            StopReason::Error(msg) => {
                self.add_error(format!("** Runtime error: {} **", msg));
                self.execution_state = ExecState::Error(msg);
            }
            StopReason::EndOfProgram => {
                self.add_diagnostic("** Reached end of program **".to_string());
                self.execution_state = ExecState::Halted;
            }
            StopReason::MaxCycles => {
                self.add_diagnostic(format!(
                    "** Max cycle limit ({}) reached **",
                    self.engine.max_cycles
                ));
                self.execution_state = ExecState::Halted;
            }
        }
    }

    /// Execute a batch of instructions in Running mode.
    fn run_batch(&mut self) {
        for _ in 0..self.run_batch_size {
            if self.step_and_report() {
                return;
            }
        }
    }

    /// Submit the current command line: parse and execute.
    fn submit_command(&mut self) {
        let input = self.command_line.trim().to_string();
        if input.is_empty() {
            return;
        }

        // Save to history.
        self.command_history.push(input.clone());
        self.history_cursor = None;
        self.command_line.clear();

        self.run_command(&input);
    }

    /// Parse and execute one command line, reporting errors in the OUTPUT
    /// pane.
    pub fn run_command(&mut self, input: &str) {
        let result = parse_command(input).and_then(|cmd| execute_command(&cmd, self));
        if let Err(e) = result {
            self.add_error(e);
        }
    }

    /// Toggle a breakpoint at the current PC.
    fn toggle_breakpoint_at_pc(&mut self) {
        let pc = self.engine.ctx.pc;
        if let Some(bp) = self.engine.breakpoints.has_breakpoint_at(pc) {
            let id = bp.id;
            self.engine.breakpoints.remove(id);
            self.add_diagnostic(format!("Breakpoint removed at PC 0x{:04X}", pc));
        } else {
            let id = self.engine.breakpoints.add_address(pc);
            self.add_diagnostic(format!("Breakpoint {} set at PC 0x{:04X}", id, pc));
        }
    }

    /// Run the main event loop.
    ///
    /// Returns Ok(Some(message)) with a final message to print, or Ok(None) on
    /// clean exit. Returns Err on I/O errors.
    pub fn run<B: Backend>(&mut self, terminal: &mut Terminal<B>) -> io::Result<Option<String>> {
        // Redraw only when something may have changed: drawing the QUANTUM
        // pane reads the whole state (a full density matrix for mixed states).
        let mut dirty = true;
        loop {
            if dirty {
                terminal.draw(|frame| crate::ui::render(frame, self))?;
                dirty = false;
            }

            if self.should_quit {
                return Ok(Some(format!(
                    "cqam-dbg: exited after {} cycles.",
                    self.engine.cycle_count
                )));
            }

            if matches!(self.execution_state, ExecState::Running) {
                // Ctrl+C interrupts; anything else typed while running is ignored.
                if event::poll(Duration::from_millis(1))?
                    && let Event::Key(key) = event::read()?
                    && key.kind == KeyEventKind::Press
                    && key.code == KeyCode::Char('c')
                    && key.modifiers.contains(KeyModifiers::CONTROL)
                {
                    self.execution_state = ExecState::Stopped;
                    self.add_diagnostic(format!(
                        "** Interrupted at PC 0x{:04X} **",
                        self.engine.ctx.pc
                    ));
                    dirty = true;
                    continue;
                }
                self.run_batch();
                dirty = true;
            } else if event::poll(Duration::from_millis(50))? {
                match event::read()? {
                    // Windows also reports key releases; act on presses only.
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        self.handle_key(key);
                        dirty = true;
                    }
                    Event::Resize(..) => dirty = true,
                    _ => {}
                }
            }
        }
    }

    /// Handle a key press while the program is not running.
    pub fn handle_key(&mut self, key: KeyEvent) {
        if self.handle_global_key(&key) {
            return;
        }

        let can_run = matches!(self.execution_state, ExecState::Stopped);
        let line_empty = self.command_line.is_empty();

        match key.code {
            // Execution shortcuts (only while no command is being typed).
            KeyCode::F(5) if can_run && line_empty => self.do_continue(),
            KeyCode::F(10) | KeyCode::F(11) if can_run && line_empty => self.do_step(),
            KeyCode::F(9) if line_empty => self.toggle_breakpoint_at_pc(),
            KeyCode::Char(' ') if line_empty => {
                if can_run {
                    self.do_step();
                }
            }

            // Navigation.
            KeyCode::Tab if key.modifiers.contains(KeyModifiers::SHIFT) => {
                self.cycle_focus_backward()
            }
            KeyCode::Tab => self.cycle_focus_forward(),
            KeyCode::BackTab => self.cycle_focus_backward(),
            KeyCode::Up => self.scroll_up(1),
            KeyCode::Down => self.scroll_down(1),
            KeyCode::PageUp => self.scroll_up(10),
            KeyCode::PageDown => self.scroll_down(10),
            KeyCode::Home => self.scroll_home(),
            KeyCode::End => self.scroll_end(),
            KeyCode::Esc => self.focus_cmd(),

            // Command input: typing from any pane goes to the command line.
            KeyCode::Char(c) => {
                self.command_line.push(c);
                self.focus = PaneFocus::Cmd;
            }
            KeyCode::Backspace => {
                self.command_line.pop();
            }
            KeyCode::Enter => self.submit_command(),

            _ => {}
        }
    }

    /// Handle global key shortcuts (Ctrl+C, Ctrl+Q, Ctrl+R, Ctrl+L).
    /// Returns true if the key was consumed.
    fn handle_global_key(&mut self, key: &KeyEvent) -> bool {
        if !key.modifiers.contains(KeyModifiers::CONTROL) {
            return false;
        }
        match key.code {
            KeyCode::Char('q') | KeyCode::Char('c') => {
                // Ctrl+C quits when the program is not running.
                self.should_quit = true;
                true
            }
            KeyCode::Char('r') => {
                if let Err(e) = self.do_restart() {
                    self.add_error(e);
                }
                true
            }
            // Force redraw: every handled key redraws.
            KeyCode::Char('l') => true,
            _ => false,
        }
    }

    /// Restart the program, reloading it from disk. Current backend settings
    /// (representation, noise, seed) take effect.
    pub fn do_restart(&mut self) -> Result<(), String> {
        let path = self.engine.program_path.to_string_lossy().to_string();
        let parsed = cqam_as::loader::load_program(&path)
            .map_err(|e| format!("Failed to reload program: {}", e))?;
        let unresolved = self.engine.restart(parsed);
        self.execution_state = ExecState::Stopped;
        self.code_scroll = 0;
        self.add_diagnostic("** Program restarted **".to_string());
        self.report_unresolved_breakpoints(&unresolved);
        self.report_density_matrix_warning();
        Ok(())
    }

    /// Explain listing line numbers when the program has no source.
    pub fn note_synthetic_lines(&mut self) {
        if self.engine.synthetic_lines {
            self.add_diagnostic(
                "No source line info: using listing lines (line N = Nth entry in CODE pane)"
                    .to_string(),
            );
        }
    }

    /// Describe the quantum backend in the OUTPUT pane.
    pub fn report_backend(&mut self) {
        let summary = self.engine.backend_info().summary();
        self.add_diagnostic(format!("Backend: {}", summary));
        self.report_density_matrix_warning();
    }

    fn report_density_matrix_warning(&mut self) {
        if let Some(warning) = self.engine.density_matrix_warning() {
            self.add_error(warning);
        }
    }

    /// Report line and label breakpoints that were disabled after a reload
    /// because their line or label no longer has code.
    pub fn report_unresolved_breakpoints(&mut self, ids: &[usize]) {
        for id in ids {
            self.add_diagnostic(format!(
                "Breakpoint {} disabled: its line or label no longer has code",
                id
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simconfig::SimConfig;
    use cqam_core::instruction::Instruction;

    fn app(program: Vec<Instruction>) -> AppState {
        let engine = DebuggerEngine::new(program, "t.cqam".into(), SimConfig::default()).unwrap();
        AppState::new(engine)
    }

    fn press(app: &mut AppState, code: KeyCode) {
        app.handle_key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    #[test]
    fn space_steps_from_the_command_pane() {
        let mut app = app(vec![Instruction::ILdi { dst: 0, imm: 5 }, Instruction::Halt]);
        assert_eq!(app.focus, PaneFocus::Cmd, "CMD has focus at startup");
        press(&mut app, KeyCode::Char(' '));
        assert_eq!(app.engine.ctx.pc, 1, "Space steps");
        assert!(app.command_line.is_empty(), "and types nothing");
        // F10 still works afterwards.
        press(&mut app, KeyCode::F(10));
        assert!(matches!(app.execution_state, ExecState::Halted));
    }

    #[test]
    fn space_inside_a_command_is_text() {
        let mut app = app(vec![Instruction::Halt]);
        for c in "p R0".chars() {
            press(&mut app, KeyCode::Char(c));
        }
        assert_eq!(app.command_line, "p R0");
        assert_eq!(app.engine.ctx.pc, 0);
    }

    #[test]
    fn typing_from_another_pane_goes_to_the_command_line() {
        let mut app = app(vec![Instruction::Halt]);
        app.focus = PaneFocus::Code;
        press(&mut app, KeyCode::Char('s'));
        assert_eq!(app.command_line, "s");
        assert_eq!(app.focus, PaneFocus::Cmd);
    }

    #[test]
    fn output_scrolls_back_and_follows() {
        let mut app = app(vec![Instruction::Halt]);
        for i in 0..30 {
            app.add_diagnostic(format!("line {}", i));
        }
        app.focus = PaneFocus::Output;
        assert_eq!(app.output_scroll, 0, "follows new output");
        press(&mut app, KeyCode::Up);
        press(&mut app, KeyCode::Up);
        assert_eq!(app.output_scroll, 2, "Up scrolls back");
        app.add_diagnostic("new".into());
        assert_eq!(app.output_scroll, 3, "view stays on the same lines");
        press(&mut app, KeyCode::Down);
        assert_eq!(app.output_scroll, 2, "Down scrolls forward");
        press(&mut app, KeyCode::End);
        assert_eq!(app.output_scroll, 0, "End follows again");
        press(&mut app, KeyCode::Home);
        assert!(app.output_scroll >= 30, "Home goes to the oldest line");
    }
}
